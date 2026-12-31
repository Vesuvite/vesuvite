#[allow(unused_imports)]
use super::*;
use crate::oneblock::{Blocks, Cuts, Lacks, Making};

/// An upload waiting for a drain.
pub(super) struct Pending {
    pub(super) late: Arc<Late>,
    /// The frame its event came in.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
    /// Its place in event order ([`Queue::push_upload`]), kept by a retry.
    pub(super) seq: u64,
}

/// An upload a drain took: its texture stays claimed (no later upload of it is admitted) and its counted bytes stay on [`BOUND`] until it is sent or requeued ([`DrainClaim`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Claimed {
    pub(super) seq: u64,
    pub(super) texture: usize,
    pub(super) bytes: u64,
}

/// A queued upload's bytes, left by the title as they are until its release ([`release`] marks it: a read ending after is thrown away), read and detiled by the texture thread in [`Queue::admit`] order ([`read_late`]) or, without it, by the drain.
pub(super) struct Late {
    pub(super) hosted: Arc<Hosted>,
    pub(super) shape: Arc<Shape>,
    pub(super) address: u64,
    pub(super) state: Mutex<Bytes>,
    /// Told when a read ends or the upload is dropped (a drain waits for a read another drain is in).
    pub(super) settled: std::sync::Condvar,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Late {}
// SAFETY: as above.
unsafe impl Sync for Late {}

pub(crate) type Retile = Option<crate::retile::RetileJob>;

pub(super) enum Bytes {
    /// Not read yet, with the bytes a retry kept reserved against [`BOUND`] from its drain (0 for a new upload).
    Waiting(u64),
    /// One thread is reading them, with the bytes reserved against [`BOUND`] (0 for a drain's read).
    Reading(u64),
    /// In upload memory (the buffer and the offset in it; none: no copy, never published: not detiled, unreadable or released while read), with the bytes counted against [`BOUND`].
    Read(Option<(HostBuffer, u64)>, u64, Retile),
    /// Their memory was released first: no copy, only the move to the
    /// shader-read state.
    Dropped,
}

impl Late {
    pub(super) fn new(hosted: Arc<Hosted>, shape: Arc<Shape>, address: u64) -> Arc<Late> {
        Late::with(hosted, shape, address, Bytes::Waiting(0))
    }

    pub(super) fn with(hosted: Arc<Hosted>, shape: Arc<Shape>, address: u64, state: Bytes) -> Arc<Late> {
        Arc::new(Late { hosted, shape, address, state: Mutex::new(state), settled: std::sync::Condvar::new() })
    }

    pub(super) fn state(&self) -> std::sync::MutexGuard<'_, Bytes> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The upload bytes its read takes from [`BOUND`].
    pub(super) fn wants(&self) -> u64 {
        self.shape.footprints(&self.hosted.desc).map_or(0, |f| f.total)
    }
}

/// Ends `late`'s read with `to` unless a release dropped it meanwhile ([`Queue::settle`]), and wakes whoever waits on it; whether it was kept.
fn end_read(late: &Late, to: Bytes) -> bool {
    let kept = with_queue(|q| q.settle(late, to));
    late.settled.notify_all();
    nudge_reader();
    kept
}

/// Reads and detiles `late`'s bytes: on the texture thread one [`Queue::admit`] made `Reading`; `by_drain` (only without the texture thread) one still `Waiting`, after any read another drain is in.
pub(super) fn read_late(late: &Late, by_drain: bool) {
    if by_drain {
        let mut state = late.state();
        while matches!(*state, Bytes::Reading(_)) {
            state = late.settled.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let Bytes::Waiting(held) = *state else { return };
        *state = Bytes::Reading(held);
    } else if !matches!(*late.state(), Bytes::Reading(_)) {
        return;
    }
    let _zone = vesuvite_tracy::zone!("texture events: detile");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // No lock is held over the read: a release marks the upload, refunds its reservation and goes on.
    let no_copy = || Bytes::Read(None, 0, Default::default());
    // The host texture is made here for nearly every one; one the host has no memory for has no copy and its entry leaves.
    if late.hosted.texture(if by_drain { Maker::Drain } else { Maker::Thread }).is_none() {
        if end_read(late, no_copy()) {
            add(REFUSED, 1);
            lost(Loss::UploadSkipped, || format!("{}: its image was not made, so its entry leaves", late.hosted.said()));
        }
        return;
    }
    let Some(f) = late.shape.footprints(&late.hosted.desc) else {
        lost(Loss::NotDescribed, || format!("{}: no footprints for its upload", late.hosted.said()));
        end_read(late, no_copy());
        return;
    };
    // No upload memory: the thread's upload waits for the next drain to be admitted again; a drain's goes without the copy.
    let out_of_memory = || {
        if by_drain {
            lost(Loss::NoUploadMemory, || format!("{}: {} bytes asked for by a drain", late.hosted.said(), f.total));
            no_copy()
        } else {
            Bytes::Waiting(0)
        }
    };
    let cut = || cut_upload(f.total);
    let gpu = crate::retile::wanted(f.total);
    let mut memory = if gpu { None } else { cut() };
    if !gpu && memory.is_none() {
        end_read(late, out_of_memory());
        return;
    }
    let mut hash = None;
    let mut placed: Option<(HostBuffer, u64)> = None;
    #[allow(unused_mut)]
    let mut retile: Retile = Default::default();
    let mut cut_failed = false;
    let reader = if by_drain { Reader::Drain } else { Reader::Thread };
    let read = with_runs(late.address, late.shape.size, &late.shape.runs, reader, |tiled| {
        if check_on() {
            hash = Some(hash_runs(tiled, &late.shape.runs));
        }
        source_seen(&late.hosted, tiled);
        if crate::texprobe::on()
            && let Some(level) = late.shape.layout.desc.mips.checked_sub(1)
            && let Some(sample) = sample_of(&late.shape.layout, tiled, level, level, 0)
        {
            late.hosted.book.sampled(sample);
        }
        if gpu {
            if let Some(r) = crate::retile::prepare_parts(&late.shape.layout, tiled, f.total, &f.parts) {
                placed = Some((r.buffer, r.at));
                retile = Some(r.job);
                return true;
            }
            memory = cut();
        }
        let Some((buffer, offset, at)) = memory.take() else {
            cut_failed = true;
            return false;
        };
        placed = Some((buffer, offset));
        crate::texture::detile_into(&late.shape.layout, tiled, at, &f.parts)
    });
    // Unreadable, discarded or released while read: no copy, so the drain neither transitions nor publishes its texture.
    let Some((detiled, missing)) = read else {
        if end_read(late, no_copy()) {
            lost(Loss::ReadFailed, || format!("{}: its bytes could not be read, it gets no copy", late.hosted.said()));
        } else {
            lost(Loss::ReadReleased, || format!("{}: released while it was read", late.hosted.said()));
        }
        return;
    };
    if cut_failed {
        end_read(late, out_of_memory());
        return;
    }
    if !end_read(late, Bytes::Read(placed.filter(|_| detiled), 0, retile)) {
        // Released while it was read: the bytes may be anything.
        add(READ_RELEASED, 1);
        lost(Loss::ReadReleased, || format!("{}: released while it was read", late.hosted.said()));
        return;
    }
    #[cfg(feature = "diagnostics")]
    add(if by_drain { DRAIN_READ_US } else { LATE_US }, began.elapsed().as_micros() as u64);
    if !detiled {
        add(NOT_DETILED, 1);
        lost(Loss::NotDetiled, || format!("{}: its levels could not be detiled, it gets no copy", late.hosted.said()));
        return;
    }
    if missing > 0 {
        lost(Loss::PagesMissing, || format!("{}: {missing} of its {} bytes were not there", late.hosted.said(), late.shape.len));
    }
    add(if by_drain { BYTES_AT_DRAIN } else { BYTES_AT_EVENT }, f.total);
    if by_drain {
        add(DEFERRED, 1);
    }
    #[cfg(feature = "diagnostics")]
    late.hosted.read_for_copy(late.address, &late.shape, missing);
    if hash.is_some() || missing > 0 {
        let mut shard = registry().addr_bucket(late.address).lock.write().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = shard.entries.get_mut(&late.address)
            && Arc::ptr_eq(&e.hosted, &late.hosted)
        {
            if hash.is_some() {
                e.hash = hash;
            }
            #[cfg(feature = "diagnostics")]
            {
                let serial = e.serial;
                not_there(&shard, (late.address, serial), &late.shape, missing, by_drain, crate::frame::current());
            }
        }
    }
}

/// Notes in `hosted`'s books whether the title's `bytes` for it hold anything, and counts those that hold nothing.
pub(crate) fn source_seen(hosted: &Hosted, bytes: &[u8]) {
    let zero = losses::all_zero(bytes);
    hosted.book.source(zero);
    if zero {
        lost(Loss::SourceZero, || format!("{}: all {} bytes from the title are zero", hosted.said(), bytes.len()));
    }
}

/// Whether the texture thread was spawned, set at the first [`wake_reader`].
static THREAD: OnceLock<bool> = OnceLock::new();
/// Told under `QUEUE` when the texture thread may have an upload to admit: one queued, bytes off the bound, a read ended.
static WORK: std::sync::Condvar = std::sync::Condvar::new();

/// False only once the texture thread's spawn failed: then the drains read the textures' bytes.
pub(super) fn texture_thread_running() -> bool {
    THREAD.get().is_none_or(|&up| up)
}

/// The texture thread: reads, one at a time, the uploads [`Queue::admit`] gives, sleeping on [`WORK`] while there is none.
fn reader() {
    crate::host::frame_thread();
    loop {
        let late = {
            let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(late) = g.get_or_insert_with(Queue::default).admit() {
                    break late;
                }
                g = WORK.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        };
        read_late(&late, false);
    }
}

/// An upload was queued: the texture thread, started at the first one, looks at the queue. Without the thread the drain reads it.
pub(super) fn wake_reader() {
    let up = *THREAD.get_or_init(|| match std::thread::Builder::new().name("vesuvite-textures".into()).spawn(reader) {
        Ok(_) => true,
        Err(e) => {
            tracing::warn!("texture events: no texture thread, the drains read the textures' bytes: {e}");
            false
        }
    });
    if up {
        WORK.notify_one();
    }
}

/// Bytes went off the bound or a read ended: the texture thread, if any, looks at the queue again; never starts it.
pub(super) fn nudge_reader() {
    WORK.notify_one();
}

pub(super) struct Arena {
    pub(super) buffer: HostBuffer,
    pub(super) data: *mut u8,
    pub(super) used: u64,
}

#[derive(Default)]
pub(super) struct Queue {
    /// In `seq` order.
    pub(super) uploads: Vec<Pending>,
    /// Upload bytes reserved by reads and held by read uploads, of the uploads in `uploads` and those a drain claims.
    pub(super) bytes: u64,
    /// Textures with uploads a drain took and has not sent or requeued yet ([`Claimed`]), by how many: none of theirs is admitted meanwhile.
    pub(super) claimed: BTreeMap<usize, u32>,
    /// Uploads queued since the start: the next one's `seq`.
    pub(super) enqueued: u64,
    /// A read of the texture thread found no upload memory: none is admitted until the next drain.
    pub(super) stalled: bool,
    pub(super) arena: Option<Arena>,
    /// A thread makes the next one ([`crate::oneblock`]).
    pub(super) arena_making: Option<Making>,
    /// Uploads into title texture objects' host copies (the video planes), in event order, their bytes taken at the event; [`take_objects`] keeps the last write of each subresource.
    pub(super) objects: Vec<ObjectUpload>,
}
// SAFETY: D3D12 objects are free-threaded; the arena's mapping is written
// only by the thread that cut the piece.
unsafe impl Send for Queue {}

impl Queue {
    /// Queues an upload at the end of event order.
    pub(super) fn push_upload(&mut self, late: Arc<Late>, frame: u64) {
        let seq = self.enqueued;
        self.enqueued += 1;
        self.uploads.push(Pending { late, frame, seq });
    }

    /// Puts a retried upload back at its place in event order, ahead of every upload queued after it.
    pub(super) fn requeue_upload(&mut self, pending: Pending) {
        let at = self.uploads.partition_point(|p| p.seq < pending.seq);
        self.uploads.insert(at, pending);
    }

    /// Claims the textures of the uploads a drain took, their counted bytes staying on the bound.
    pub(super) fn claim(&mut self, taken: &[Pending]) -> Vec<Claimed> {
        taken
            .iter()
            .map(|p| {
                let texture = Arc::as_ptr(&p.late.hosted) as usize;
                let bytes = match &*p.late.state() {
                    Bytes::Read(_, counted, _) => *counted,
                    _ => 0,
                };
                *self.claimed.entry(texture).or_default() += 1;
                Claimed { seq: p.seq, texture, bytes }
            })
            .collect()
    }

    fn unclaim(&mut self, texture: usize) {
        if let std::collections::btree_map::Entry::Occupied(mut n) = self.claimed.entry(texture) {
            *n.get_mut() -= 1;
            if *n.get() == 0 {
                n.remove();
            }
        }
    }

    /// A claimed upload was sent or dropped: its texture may be admitted again and its bytes go off the bound.
    pub(super) fn end_claim(&mut self, c: Claimed) {
        self.unclaim(c.texture);
        self.bytes = self.bytes.saturating_sub(c.bytes);
    }

    /// A claimed upload goes back at its place in event order, its bytes kept on the bound by `pending`'s state.
    pub(super) fn requeue_claimed(&mut self, pending: Pending, c: Option<Claimed>) {
        self.requeue_upload(pending);
        if let Some(c) = c {
            self.unclaim(c.texture);
        }
    }

    /// The next upload for the texture thread, made `Reading` with its bytes reserved: the first `Waiting` one in event order behind no `Waiting` or `Reading` upload of the same texture and of no texture a drain claims, if it fits the bound (or nothing else is reserved; a retry's kept reservation counts as its own); none while one does not fit, or while stalled.
    pub(super) fn admit(&mut self) -> Option<Arc<Late>> {
        if self.stalled {
            return None;
        }
        let mut busy = BTreeSet::new();
        for p in &self.uploads {
            let texture = Arc::as_ptr(&p.late.hosted) as usize;
            let mut state = p.late.state();
            match *state {
                Bytes::Reading(_) => {
                    busy.insert(texture);
                }
                Bytes::Waiting(held) => {
                    if !busy.insert(texture) || self.claimed.contains_key(&texture) {
                        continue;
                    }
                    let extra = p.late.wants().saturating_sub(held);
                    if extra > 0 && self.bytes > held && self.bytes + extra > BOUND {
                        return None;
                    }
                    self.bytes += extra;
                    *state = Bytes::Reading(held + extra);
                    return Some(p.late.clone());
                }
                Bytes::Read(..) | Bytes::Dropped => {}
            }
        }
        None
    }

    /// Ends `late`'s read with `to` if it is still `Reading`: its reservation stays counted for a read with a copy and goes back otherwise; back to `Waiting` (out of upload memory) stalls admission until the next drain. False if a release dropped it (and refunded the reservation) first.
    pub(super) fn settle(&mut self, late: &Late, to: Bytes) -> bool {
        let mut state = late.state();
        let Bytes::Reading(reserved) = *state else { return false };
        self.bytes = self.bytes.saturating_sub(reserved);
        *state = match to {
            Bytes::Read(Some(at), _, retile) => {
                self.bytes += reserved;
                Bytes::Read(Some(at), reserved, retile)
            }
            Bytes::Read(None, _, retile) => Bytes::Read(None, 0, retile),
            Bytes::Waiting(_) => {
                self.stalled = true;
                Bytes::Waiting(0)
            }
            Bytes::Reading(_) | Bytes::Dropped => Bytes::Dropped,
        };
        true
    }

    /// Drops the uploads at the addresses `hit` takes (their memory released): none is read from here on, and their reserved or counted bytes go back.
    pub(super) fn drop_uploads(&mut self, hit: impl Fn(u64) -> bool) {
        let mut freed = 0;
        for p in self.uploads.iter().filter(|p| hit(p.late.address)) {
            let mut state = p.late.state();
            match std::mem::replace(&mut *state, Bytes::Dropped) {
                Bytes::Dropped => continue,
                Bytes::Read(_, bytes, _) | Bytes::Reading(bytes) | Bytes::Waiting(bytes) => freed += bytes,
            }
            drop(state);
            p.late.settled.notify_all();
            add(DROPPED, 1);
        }
        self.bytes = self.bytes.saturating_sub(freed);
    }
}

/// Upload memory made for a [`Lacks`], with no lock held ([`make_upload`]).
pub(super) enum Made {
    Own(HostBuffer, *mut u8),
    Arena(Arena),
}

/// A cut of upload memory: the buffer, the offset in it, where the CPU
/// writes the bytes.
pub(super) type Cut = (HostBuffer, u64, *mut u8);

/// The upload memory a cut lacks. Called with no lock of the queue's held: a creation
/// is a driver call.
pub(super) fn make_upload(lacks: Lacks) -> Option<Made> {
    let backend = crate::backend::backend()?;
    let (bytes, own) = match lacks {
        Lacks::Own(len) => (len, true),
        Lacks::Block => (ARENA, false),
    };
    let buffer = backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, bytes, false, false).ok()?;
    let Some(data) = backend.buffer_mapped_ptr(buffer) else {
        backend.destroy_buffer(buffer);
        return None;
    };
    let buffer = crate::host::OwnedBuffer::new(buffer);
    crate::uploadheld::made(backend, "upload memory of texture events and streamed mips", &buffer, bytes);
    if own {
        return Some(Made::Own(buffer, data));
    }
    backend.set_buffer_debug_name(buffer.id(), "texture events' upload memory");
    Some(Made::Arena(Arena { buffer, data, used: 0 }))
}

impl Cuts for Queue {
    type Made = Made;
    type Cut = Cut;

    fn making(&mut self) -> &mut Option<Making> {
        &mut self.arena_making
    }

    /// `len` bytes of upload memory on [`PLACEMENT`], cut from the arena, or
    /// what must be made first. `made`, memory made for an earlier [`Lacks`] of
    /// the same `len`: an arena replaces the current one only if that still
    /// lacks room. What is not used any more
    /// (the made arena, or the one it replaced) is handed back, to be let go
    /// after the lock.
    fn cut(&mut self, len: u64, made: Option<Made>) -> Result<(Cut, Option<Made>), Lacks> {
        if len > OWN_UPLOAD {
            return Err(Lacks::Own(len));
        }
        let len = len.next_multiple_of(PLACEMENT);
        let spare = if self.arena.as_ref().is_none_or(|a| a.used + len > ARENA) {
            match made {
                Some(Made::Arena(a)) => self.arena.replace(a).map(Made::Arena),
                _ => return Err(Lacks::Block),
            }
        } else {
            made
        };
        let a = self.arena.as_mut().ok_or(Lacks::Block)?;
        let at = a.used;
        a.used += len;
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Ok(((a.buffer.clone(), at, unsafe { a.data.add(at as usize) }), spare))
    }

    fn own(made: Made) -> Option<Cut> {
        match made {
            Made::Own(buffer, data) => Some((buffer, 0, data)),
            Made::Arena(_) => None,
        }
    }

    fn unused(made: &Made) -> bool {
        matches!(made, Made::Arena(a) if a.used == 0)
    }
}

/// Who waits for the arena.
pub(crate) static ARENAS: Blocks = Blocks::new("texture events and streamed mips");

/// `len` bytes of upload memory, cut under `QUEUE`; `None` if none can be had.
///
/// `QUEUE` protects the queue only: memory to be made (a new arena, or a
/// buffer of its own over [`OWN_UPLOAD`]) is made with the lock let go
/// ([`make_upload`]), so that the drains are not held up by a creation.
/// One thread makes an arena, and the others that lack room wait for it
/// ([`crate::oneblock`]). A caller holds neither `QUEUE` nor `crate::uploadheld`'s list.
#[track_caller]
pub(super) fn cut_upload(len: u64) -> Option<Cut> {
    ARENAS.cut(&QUEUE, len, |lacks| make_upload(lacks).ok_or(())).ok()
}

/// Lock order: `QUEUE` before an upload's [`Late::state`], never the other way.
pub(super) static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);

pub(super) fn with_queue<R>(f: impl FnOnce(&mut Queue) -> R) -> R {
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Queue::default))
}

/// One event at a time: its registry decision, host texture and upload.
pub(super) static EVENT: Mutex<()> = Mutex::new(());

thread_local! {
    pub(super) static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Who reads title memory through [`with_runs`] (counted apart where pages
/// are not there): an entry's read by the texture thread, by a drain (one
/// it reached first, over the upload bound, or again after a write of
/// ours), a texture object's host copy at its event or making, the check's
/// hash.
#[derive(Clone, Copy)]
pub(super) enum Reader {
    Thread,
    Drain,
    Object,
    #[cfg(feature = "diagnostics")]
    Check,
}
