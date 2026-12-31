#[allow(unused_imports)]
use super::*;

/// Fed textures found changed after their event at a use, since the start: video planes, other texture objects.
#[cfg(feature = "diagnostics")]
pub(super) static CHANGED_ALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Per-frame hash check at use of a fed texture: counts writes after its last event, skipping open Maps and capping non-video bytes per frame.
#[cfg(feature = "diagnostics")]
pub(super) fn fed_check(resource: crate::object::This) {
    const OBJECT_BYTES: u64 = 64 << 20;
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static SPENT: AtomicU64 = AtomicU64::new(0);
    let Some((memory, _)) = crate::resource::texture_memory(resource) else { return };
    if crate::resource::left_its_address(resource) {
        return;
    }
    let address = memory as u64;
    let frame = crate::frame::current();
    if FRAME.swap(frame, Relaxed) != frame {
        SPENT.store(0, Relaxed);
    }
    let Some((size, runs, hash, events, fill)) = with_objects(|o| {
        if o.open.get(&(resource as usize)).is_some_and(|e| e.recent(frame)) {
            add(CHECK_MAPPED, 1);
            return None;
        }
        let p = o.filled.get_mut(&address)?;
        if p.checked == frame {
            return None;
        }
        let video = matches!(p.fill, Fill::Video { .. });
        if !video && SPENT.load(Relaxed) + p.size as u64 > OBJECT_BYTES {
            add(CHECK_OVER, 1);
            return None;
        }
        p.checked = frame;
        let runs = if p.runs.is_empty() { vec![(0, p.size as u64)] } else { p.runs.clone() };
        Some((p.size, runs, p.hash?, p.events, p.fill))
    }) else {
        return;
    };
    let video = matches!(fill, Fill::Video { .. });
    if !video {
        SPENT.fetch_add(size as u64, Relaxed);
    }
    let began = std::time::Instant::now();
    let Some((now, _)) = with_runs(address, size, &runs, Reader::Check, |b| hash_runs(b, &runs)) else { return };
    add(CHECK_BYTES, runs.iter().map(|r| r.1).sum());
    add(if video { VIDEO_CHECKED } else { OBJECT_CHECKED }, 1);
    if now != hash {
        // Counted once per change: the hash now stands for the event's.
        let since = with_objects(|o| {
            let p = o.filled.get_mut(&address)?;
            (p.events == events).then(|| {
                p.hash = Some(now);
                frame.saturating_sub(p.frame)
            })
        });
        if let Some(since) = since {
            add(if video { VIDEO_CHANGED } else { OBJECT_CHANGED }, 1);
            CHANGED_ALL[usize::from(!video)].fetch_add(1, Relaxed);
            static SAID: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
            if SAID[usize::from(!video)].fetch_add(1, Relaxed) < 16 {
                match fill {
                    Fill::Video { plane, set } => tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        plane,
                        set,
                        frames_since_event = since,
                        "texture events: a video plane changed after its event (its bytes at a use differ from those \
                         its last write-back uploaded, and no write-back came since)"
                    ),
                    _ => tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        event = ?fill,
                        frames_since_event = since,
                        texture = %crate::resource::describe_at(address, Some(resource)),
                        "texture events: a texture object changed after its event (its bytes at a use differ from \
                         those its last event uploaded, and no event came since: a writer with no event)"
                    ),
                }
            }
        }
    }
    add(CHECK_US, began.elapsed().as_micros() as u64);
}

/// Pending title-texture host uploads (`Host::object_send`, ahead of the submission's lists), coalesced to the last write of each subresource per host texture.
pub(crate) fn take_objects() -> Vec<ObjectUpload> {
    let queued = with_queue(|q| std::mem::take(&mut q.objects));
    let (kept, superseded) = coalesce_object_uploads(queued);
    drop(superseded);
    kept
}

/// Prepends failed or deferred object uploads ahead of newer queued writes so event order is preserved for retry.
pub(crate) fn requeue_objects(mut uploads: Vec<ObjectUpload>) {
    if uploads.is_empty() {
        return;
    }
    with_queue(|q| {
        if !q.objects.is_empty() {
            uploads.append(&mut q.objects);
        }
        q.objects = uploads;
    });
}

/// An upload a drain records.
pub(crate) struct Upload {
    pub(crate) hosted: Arc<Hosted>,
    pub(super) address: u64,
    /// The upload memory and offset of its bytes with the shape that lays them out; none: no copy.
    pub(super) from: Option<(HostBuffer, u64, Arc<Shape>)>,
    pub(crate) retile: Option<crate::retile::RetileJob>,
    /// Its place in event order, which a retry keeps.
    pub(super) seq: u64,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Upload {}

impl Upload {
    /// The upload memory it copies from, to hold until its submission finished.
    pub(crate) fn buffer(&self) -> Option<HostBuffer> {
        self.from.as_ref().map(|(buffer, _, _)| buffer.clone())
    }

    /// Replaces the upload source buffer and offset in place while keeping the layout shape.
    pub(crate) fn replace_source(&mut self, buffer: HostBuffer, offset: u64) {
        if let Some((buf, off, _)) = self.from.as_mut() {
            *buf = buffer;
            *off = offset;
        }
    }

    /// Its place in event order.
    #[cfg(test)]
    pub(crate) fn seq(&self) -> u64 {
        self.seq
    }

    /// Requeues this upload with the bytes it read (and its retile job, if any) at its place in event order, its drain's reservation kept, if its registry entry is still live.
    pub(crate) fn requeue(&mut self, claim: &mut DrainClaim) {
        self.back(claim, true);
    }

    /// Requeues this upload to be read again (its bytes are not fit to copy), its drain's reservation kept for the read.
    pub(crate) fn reread(&mut self, claim: &mut DrainClaim) {
        self.back(claim, false);
    }

    fn back(&mut self, claim: &mut DrainClaim, keep_bytes: bool) {
        let Some((buffer, offset, shape)) = self.from.take() else {
            return;
        };
        let retile = self.retile.take();
        if self.hosted.has_left() {
            return;
        }
        let frame = crate::frame::current();
        {
            let bucket = registry().addr_bucket(self.address);
            let shard = bucket.lock.read().unwrap_or_else(|e| e.into_inner());
            let still_current =
                shard.entries.get(&self.address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &self.hosted));
            if !still_current {
                return;
            }
            self.hosted.queued.fetch_add(1, Relaxed);
            let held = claim.take(self.seq);
            let bytes = held.map_or(0, |c| c.bytes);
            let state = if keep_bytes { Bytes::Read(Some((buffer, offset)), bytes, retile) } else { Bytes::Waiting(bytes) };
            let late = Late::with(self.hosted.clone(), shape, self.address, state);
            with_queue(|q| {
                q.requeue_claimed(Pending { late, frame, seq: self.seq }, held);
                bucket.queued_uploads.fetch_add(1, Ordering::Release);
            });
        }
        wake_reader();
    }

    /// The upload buffer, and per subresource of the host texture the footprint of its bytes in it.
    pub(crate) fn copies(&self) -> Option<(&HostBuffer, Vec<(u32, HostFootprint)>)> {
        let (buffer, offset, shape) = self.from.as_ref()?;
        let f = shape.footprints.get()?.as_ref()?;
        let copies = f
            .parts
            .iter()
            .zip(&f.subresources)
            .map(|(p, &sub)| {
                let mut footprint = p.footprint;
                footprint.offset += offset;
                (sub, footprint)
            })
            .collect();
        Some((buffer, copies))
    }
}

/// The card's side refused the textures of `uploads`, `why`: one refused in [`REFUSALS`] frames is given up, a named fault, and its uploads do not go again.
pub(crate) fn refused<'a>(uploads: impl Iterator<Item = &'a Upload>, why: &str) {
    let mut counted = BTreeSet::new();
    for u in uploads.filter(|u| counted.insert(Arc::as_ptr(&u.hosted) as usize)) {
        u.hosted.refuse();
        if u.hosted.given_up() {
            lost(Loss::GivenUp, || format!("{}: {why}", u.hosted.said()));
            give_up(u.address, &u.hosted);
        }
    }
}

/// What a submission puts ahead of its lists ([`take`]).
pub(crate) struct Drained {
    pub(crate) uploads: Vec<Upload>,
    /// The uploads' textures and bytes, held in the queue until each is sent or requeued.
    pub(crate) claim: DrainClaim,
}

/// The uploads of a drain still claimed: ended on drop (sent or dropped), their textures admitted again and their bytes off the bound; [`Upload::requeue`] moves one back to the queue instead.
#[must_use]
#[derive(Default)]
pub(crate) struct DrainClaim(Vec<Claimed>);

impl DrainClaim {
    fn take(&mut self, seq: u64) -> Option<Claimed> {
        let at = self.0.iter().position(|c| c.seq == seq)?;
        Some(self.0.swap_remove(at))
    }
}

impl Drop for DrainClaim {
    fn drop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        let ended = std::mem::take(&mut self.0);
        with_queue(|q| ended.into_iter().for_each(|c| q.end_claim(c)));
        nudge_reader();
    }
}

/// Whether every upload queued is read, as a drain takes it.
#[cfg(test)]
pub(crate) fn test_all_read() -> bool {
    with_queue(|q| q.uploads.iter().all(|p| matches!(*p.late.state(), Bytes::Read(..) | Bytes::Dropped)))
}

/// A texture of the registry; dropped, its entry leaves.
#[cfg(test)]
pub(crate) struct TestRefill {
    hosted: Arc<Hosted>,
    address: u64,
}

#[cfg(test)]
impl TestRefill {
    /// The texture at `address`, with `image` and no copy sent yet, and a placed view of it.
    pub(crate) fn unsent(address: u64, _slot: u64, image: ImageId) -> (TestRefill, View) {
        let (view, key) = super::tests::test_view(address, 0, 0);
        let hosted = super::tests::test_hosted(0);
        assert!(hosted.made.set(Some((image, 0))).is_ok());
        super::tests::insert_test_entry(registry(), address, key, 64, hosted.clone());
        (TestRefill { hosted, address }, view)
    }

    pub(crate) fn hosted(&self) -> &Hosted {
        &self.hosted
    }

    /// Whether anything holds the texture, and its image with it, once this is dropped.
    pub(crate) fn lives(&self) -> impl Fn() -> bool + use<> {
        let hosted = Arc::downgrade(&self.hosted);
        move || hosted.strong_count() != 0
    }

    /// The handle at its address shows another texture, with `image` and no copy sent yet, from its next exchange on. What sends it, as a drain does.
    pub(crate) fn next(&self, image: ImageId) -> impl Fn() + Send + use<> {
        let (_, key) = super::tests::test_view(self.address, 0, 0);
        let hosted = super::tests::test_hosted(0);
        assert!(hosted.made.set(Some((image, 0))).is_ok());
        let address = self.address;
        handle_shows(address, key, 0, super::tests::test_shape(64), hosted.clone());
        move || {
            hosted.set_sent(1);
            handle_sent(address, &hosted);
        }
    }

    /// Its copy will never be sent ([`give_up`]).
    pub(crate) fn given_up(&self) {
        give_up(self.address, &self.hosted);
    }

    /// The handle at `address` shows its texture as well; a view of it there.
    pub(crate) fn also_at(&self, address: u64) -> View {
        let (view, key) = super::tests::test_view(address, 0, 0);
        handle_shows(address, key, 0, super::tests::test_shape(64), self.hosted.clone());
        view
    }

    /// The title places another texture of the same description at its address, with `image` and its copy sent.
    pub(crate) fn placed_again(&self, image: ImageId) {
        let (_, key) = super::tests::test_view(self.address, 0, 0);
        let hosted = super::tests::test_hosted(1);
        assert!(hosted.made.set(Some((image, 0))).is_ok());
        super::tests::insert_test_entry(registry(), self.address, key, 64, hosted);
        told(self.address);
    }
}

#[cfg(test)]
impl Drop for TestRefill {
    fn drop(&mut self) {
        registry().unplace(self.address);
    }
}

/// Per upload `(texture, ready)` in event order, whether a drain takes it: ready and behind no unready upload of the same texture.
pub(super) fn plan_take(entries: &[(usize, bool)]) -> Vec<bool> {
    let mut blocked = BTreeSet::new();
    entries
        .iter()
        .map(|&(texture, ready)| {
            if !ready {
                blocked.insert(texture);
            }
            ready && !blocked.contains(&texture)
        })
        .collect()
}

/// Moves out of `q` the uploads [`plan_take`] takes (read or dropped), claimed with their counted bytes still on the bound ([`Queue::claim`]), and ends a stall; the others stay in event order for the texture thread.
pub(super) fn take_ready(q: &mut Queue) -> (Vec<Pending>, Vec<Claimed>) {
    let states: Vec<(usize, bool)> = q
        .uploads
        .iter()
        .map(|p| {
            let texture = Arc::as_ptr(&p.late.hosted) as usize;
            match &*p.late.state() {
                Bytes::Read(..) | Bytes::Dropped => (texture, true),
                Bytes::Waiting(_) | Bytes::Reading(_) => (texture, false),
            }
        })
        .collect();
    let plan = plan_take(&states);
    let (mut taken, mut left) = (Vec::new(), Vec::new());
    for (p, now) in std::mem::take(&mut q.uploads).into_iter().zip(plan) {
        if now {
            taken.push(p);
        } else {
            left.push(p);
        }
    }
    if !left.is_empty() {
        add(LEFT_FOR_NEXT_DRAIN, left.len() as u64);
    }
    q.uploads = left;
    q.stalled = false;
    let claimed = q.claim(&taken);
    (taken, claimed)
}

/// The uploads a drain takes, claimed.
type Taken = (Vec<Pending>, DrainClaim);

/// With the texture thread: the read uploads, never reading or waiting on the calling thread.
fn take_read() -> Option<Taken> {
    let (pending, claimed) = with_queue(take_ready);
    nudge_reader();
    (!pending.is_empty()).then_some((pending, DrainClaim(claimed)))
}

/// Without the texture thread: every upload, the unread ones read and detiled here.
fn take_all() -> Option<Taken> {
    // Every upload must read its bytes while still in the queue so a release can drop it.
    loop {
        let unread: Vec<Arc<Late>> = with_queue(|q| {
            let unread = |p: &&Pending| matches!(*p.late.state(), Bytes::Waiting(_) | Bytes::Reading(_));
            q.uploads.iter().filter(unread).map(|p| p.late.clone()).collect()
        });
        for late in &unread {
            read_late(late, true);
        }
        let taken = with_queue(|q| {
            if q.uploads.iter().any(|p| matches!(*p.late.state(), Bytes::Waiting(_) | Bytes::Reading(_))) {
                return None;
            }
            if q.uploads.is_empty() {
                return Some(None);
            }
            let uploads = std::mem::take(&mut q.uploads);
            let claim = DrainClaim(q.claim(&uploads));
            Some(Some((uploads, claim)))
        });
        if let Some(taken) = taken {
            return taken;
        }
    }
}

/// Of the textures of `uploads`, all taken from the queue, those never sent that have no bytes here and no upload on the way are given up ([`give_up`]): their reads failed, and the records that name them would wait for ever.
fn leave_uncopied(uploads: &[Upload]) {
    for u in uploads.iter().filter(|u| u.from.is_none() && !copy_sent(&u.hosted) && !u.hosted.has_left()) {
        let filled = uploads.iter().any(|o| o.from.is_some() && Arc::ptr_eq(&o.hosted, &u.hosted));
        if !filled && u.hosted.queued.load(Relaxed) == 0 {
            lost(Loss::GivenUp, || format!("{}: none of its bytes came", u.hosted.said()));
            give_up(u.address, &u.hosted);
        }
    }
}

/// What waits for the submission about to start (`Host::texture_send`): uploads in event order, the read ones (all, detiled now, without the texture thread), or none.
pub(crate) fn take() -> Option<Drained> {
    let _zone = vesuvite_tracy::zone!("texture events: take for a submission");
    #[cfg(feature = "diagnostics")]
    {
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Relaxed) != frame {
            settle(frame);
            check(frame);
            mips::frame();
        }
    }
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let (pending, claim) = if texture_thread_running() { take_read()? } else { take_all()? };
    add(DRAINS, 1);
    let mut uploads = Vec::with_capacity(pending.len());
    #[cfg(feature = "diagnostics")]
    let now = crate::frame::current();
    let reg = registry();
    for p in pending {
        let late = p.late;
        reg.addr_bucket(late.address).queued_uploads.fetch_sub(1, Ordering::AcqRel);
        late.hosted.queued.fetch_sub(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        shows::waited(now.saturating_sub(p.frame), late.hosted.ready());
        let mut retile = None;
        let from = match std::mem::replace(&mut *late.state(), Bytes::Dropped) {
            Bytes::Read(Some((buffer, offset)), _, job) => {
                retile = job;
                Some((buffer, offset, late.shape.clone()))
            }
            _ => None,
        };
        if let Some((_, _, shape)) = &from
            && let Some(Some(f)) = shape.footprints.get()
        {
            add(COPIES, f.parts.len() as u64);
        }
        uploads.push(Upload {
            hosted: late.hosted.clone(),
            address: late.address,
            from,
            retile,
            seq: p.seq,
        });
    }
    leave_uncopied(&uploads);
    #[cfg(feature = "diagnostics")]
    add(DRAIN_US, began.elapsed().as_micros() as u64);
    Some(Drained { uploads, claim })
}
