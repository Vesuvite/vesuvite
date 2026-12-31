#[allow(unused_imports)]
use super::*;
use crate::titleread::Readout;

/// What one read of title memory into a copy came to ([`Shadow::copy`]); only `Copied` notes its pages copied.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Landed {
    Copied(usize),
    /// Released or not committed: nothing there to copy, the copy keeps its old bytes and the pages stay stale.
    Skipped,
    /// Committed memory that could not be read, or discarded memory: the copy keeps its old bytes, which no list may be submitted over.
    Faulted,
}

impl Landed {
    /// What a read of `bytes` bytes that came to `read` lands as.
    pub(crate) fn of(read: Readout, bytes: usize) -> Self {
        match read {
            Readout::Read => Self::Copied(bytes),
            Readout::NotCommitted | Readout::Released => Self::Skipped,
            Readout::Unreadable | Readout::Discarded => Self::Faulted,
        }
    }

    pub(crate) fn bytes(self) -> Option<usize> {
        match self {
            Self::Copied(bytes) => Some(bytes),
            Self::Skipped | Self::Faulted => None,
        }
    }

    /// Both pieces of one copy: copied only if both were, else the worse refusal.
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Faulted, _) | (_, Self::Faulted) => Self::Faulted,
            (Self::Skipped, _) | (_, Self::Skipped) => Self::Skipped,
            (Self::Copied(a), Self::Copied(b)) => Self::Copied(a + b),
        }
    }
}

/// What bringing ranges of a copy up to date came to: the bytes copied, and whether a read of them faulted ([`Landed::Faulted`]), which refuses the lists reading them, and whether one found memory that is not there ([`Landed::Skipped`]): the whole run it is in was left out.
#[must_use]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Refreshed {
    pub(crate) bytes: usize,
    pub(crate) faulted: bool,
    pub(crate) skipped: bool,
}

impl From<Landed> for Refreshed {
    fn from(landed: Landed) -> Self {
        Self { bytes: landed.bytes().unwrap_or(0), faulted: landed == Landed::Faulted, skipped: landed == Landed::Skipped }
    }
}

impl std::ops::AddAssign for Refreshed {
    fn add_assign(&mut self, other: Self) {
        self.bytes += other.bytes;
        self.faulted |= other.faulted;
        self.skipped |= other.skipped;
    }
}

impl std::ops::AddAssign<Landed> for Refreshed {
    fn add_assign(&mut self, landed: Landed) {
        *self += Self::from(landed);
    }
}

impl Shadow {
    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    pub(super) fn update_free(&self, from: usize, to: usize) -> Result<Refreshed, StagingOom> {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            #[cfg(feature = "diagnostics")]
            let asking = std::time::Instant::now();
            if let Some((now, written)) = crate::watch::writes(from, to) {
                self.watched.store(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                {
                    crate::watch::observe(from, to);
                    let us = asking.elapsed().as_micros() as u64;
                    crate::regions::asked(from, us);
                    crate::askwhy::asked(from, to, us);
                }
                let copied = self.copy_stale(from, to, now, &written)?;
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied.bytes) as u64);
                }
                return Ok(copied);
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        crate::askwhy::whole(to - from);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::regions::why(from, to, crate::regions::Why::Unwatched);
        let copied = Refreshed::from(self.copy(from, to)?);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        Ok(copied)
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    pub(super) fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> Result<Refreshed, StagingOom> {
        let base = self.start as usize / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut writes = written.iter().peekable();
        let (mut bytes, mut run) = (Refreshed::default(), None);
        let last = (to - 1) / PAGE;
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = copied[page - base];
            if at == 0 || write > at {
                #[cfg(feature = "diagnostics")]
                {
                    let (x, y) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
                    crate::regions::why(x, y, if at == 0 { crate::regions::Why::First } else { crate::regions::Why::Written });
                    crate::askwhy::said(y - x);
                }
                run.get_or_insert(page);
            } else if let Some(first) = run.take() {
                bytes += self.copy_noting(&mut copied, (first, page), (from, to), now)?;
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some(first) = run {
            bytes += self.copy_noting(&mut copied, (first, last + 1), (from, to), now)?;
        }
        Ok(bytes)
    }

    /// [`Shadow::copy`] of the stale pages `pages` cut to `[from, to)`, each page wholly inside it noted copied at `now` in `copied` only if its read landed.
    fn copy_noting(&self, copied: &mut [u64], pages: (usize, usize), (from, to): (usize, usize), now: u64) -> Result<Landed, StagingOom> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let base = start / PAGE;
        let landed = self.copy((pages.0 * PAGE).max(from), (pages.1 * PAGE).min(to))?;
        if landed.bytes().is_some() {
            for p in pages.0..pages.1 {
                if (p * PAGE).max(start) >= from && ((p + 1) * PAGE).min(end) <= to {
                    copied[p - base] = now;
                }
            }
        }
        Ok(landed)
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy; a refused read (`crate::titleread`) writes none of it, and the caller must not note it copied.
    pub(super) fn copy(&self, from: usize, to: usize) -> Result<Landed, StagingOom> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return Ok(Landed::Copied(0));
        }
        #[cfg(feature = "diagnostics")]
        crate::regions::read(from, to);
        if self.card.is_none() && !self.owned {
            if crate::titleslab::enabled() {
                if self.can_zero_copy_refresh() {
                    return self.copy_from_slabs(from, to);
                }
                crate::titleslab::record_fallback((to - from) as u64);
            }
            return self.cpu_write(from - start, to - start, from as *const u8);
        }
        debug_assert!(!self.data.is_null(), "a copy without a mapping is owned, and its refreshes copy nothing");
        // SAFETY: inside the mapping (`from` and `to` are within the buffer), which is ours and not title memory.
        let into = unsafe { std::slice::from_raw_parts_mut(self.data.add(from - start), to - from) };
        let landed = Landed::of(super::staging::read_published(from, into), to - from);
        if landed.bytes().is_some() {
            self.war_cpu_write(from - start, to - start);
            self.card_changed(from - start, to - start);
        }
        Ok(landed)
    }

    /// [`Shadow::copy`] as slab [`ShadowCopyOp`]s, read when they run; a snapshot over one stages its bytes first ([`Shadow::stage_slab_reads`]). Pieces no slab holds go through [`Shadow::cpu_write`]; the worst refusal of them if any.
    fn copy_from_slabs(&self, from: usize, to: usize) -> Result<Landed, StagingOom> {
        use crate::titleslab::{CopyPiece, split_copy_range};
        let start = self.start as usize;
        let mut landed = Landed::Copied(0);
        for piece in split_copy_range(from, from - start, to - from) {
            match piece {
                CopyPiece::Fallback { title_addr, dst_offset, len } => {
                    landed = landed.join(self.cpu_write(dst_offset, dst_offset + len, title_addr as *const u8)?);
                }
                CopyPiece::Slab { src, src_offset, dst_offset, len, slab } => {
                    self.queue_slab(dst_offset, len, src, src_offset, slab);
                    landed = landed.join(Landed::Copied(len));
                }
            }
        }
        Ok(landed)
    }

    /// At submission, the ranges of title memory a submission's lists read through views of the engine's size (`crate::rootsize`), in any order, each copied whole but where shaders of a submission not yet copied back may be writing (left as [`Shadow::update`] leaves them) and where final ranges the copy holds lie (`crate::finals`); the ranges after joining, what the copy came to and the bytes left alone under shader writes.
    pub(crate) fn take_exact(&self, ranges: &[(usize, usize)]) -> Result<(usize, Refreshed, usize), StagingOom> {
        if self.owned {
            return Ok((0, Refreshed::default(), 0));
        }
        self.staged_settle();
        let ranges = self.cut(ranges);
        let (Some(&(from, _)), Some(&(_, to))) = (ranges.first(), ranges.last()) else {
            return Ok((0, Refreshed::default(), 0));
        };
        let busy = self.busy(from, to);
        let free: Vec<(usize, usize)> = ranges.iter().flat_map(|&(lo, hi)| outside(lo, hi, busy.clone())).collect();
        let mut copied = Refreshed::default();
        for &(lo, hi) in &free {
            let mut came = Refreshed::default();
            let once = |a: usize, b: usize| {
                #[cfg(feature = "diagnostics")]
                crate::regions::why(a, b, crate::regions::Why::Final);
                self.copy(a, b).map(|landed| {
                    came += landed;
                    landed.bytes()
                })
            };
            let plain = match crate::finals::refresh(&self.held, lo, hi, crate::finals::Path::BySize, once)? {
                Some((plain, _)) => plain,
                None => vec![(lo, hi)],
            };
            copied += came;
            for (a, b) in plain {
                #[cfg(feature = "diagnostics")]
                crate::regions::why(a, b, crate::regions::Why::BySize);
                copied += self.copy(a, b)?;
            }
        }
        let asked: usize = ranges.iter().map(|r| r.1 - r.0).sum();
        let free_bytes: usize = free.iter().map(|r| r.1 - r.0).sum();
        Ok((ranges.len(), copied, asked - free_bytes))
    }

    /// `ranges` of title memory cut to the buffer, in order, those that
    /// overlap or touch as one.
    pub(super) fn cut(&self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        joined(ranges.iter().map(|&(a, b)| (a.max(start), b.min(end))).filter(|r| r.0 < r.1).collect())
    }

    /// The ranges shaders of a submission not yet copied back may be
    /// writing, cut to title memory `[from, to)`: what a refresh leaves
    /// alone, as [`Shadow::update`] does.
    pub(super) fn busy(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect()
    }

    /// A view slot names the copy (false), or the last one that did went back to the title's pool after its free.
    pub(crate) fn set_last_slot_freed(&self, freed: bool) {
        if self.last_slot_freed.load(Ordering::Relaxed) != freed {
            self.last_slot_freed.store(freed, Ordering::Relaxed);
        }
    }

    pub(crate) fn last_slot_freed(&self) -> bool {
        self.last_slot_freed.load(Ordering::Relaxed)
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// The CPU wrote offsets `[from, to)` of the mapping `data` (the card copy's CPU side, else the copy).
    pub(super) fn war_cpu_write(&self, from: usize, to: usize) {
        let buf = self.card.as_ref().map_or(self.buffer, |c| c.staging);
        crate::host::note_war_write(crate::host::WarKind::MappedWrite, buf, from as u64, to as u64);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    pub(super) fn card_changed(&self, from: usize, to: usize) {
        let Some(card) = &self.card else {
            return;
        };
        if from >= to {
            return;
        }
        {
            let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        if !card.dirty_queued.swap(true, Ordering::AcqRel) {
            if let Some(weak) = card.self_weak.get() {
                let mut q = CARD_DIRTY_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                q.push(weak.clone());
                CARD_DIRTY_PENDING.store(true, Ordering::Release);
            } else {
                card.dirty_queued.store(false, Ordering::Release);
            }
        }
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&HostBuffer, Option<HostBuffer>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((&card.staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<HostBuffer>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// Before a copy-back puts `pieces` (offset in the copy, bytes) into
    /// title memory: their guards opened together
    /// (`crate::watch::opening`).
    pub(crate) fn opening(&self, pieces: impl Iterator<Item = (usize, usize)>) {
        let start = self.start as usize;
        crate::watch::opening(pieces.map(|(at, n)| (start + at, n)));
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, those bytes only, as
    /// [`Shadow::copy_back_with`] puts them; the CPU's side takes the
    /// stretch from the first to the last of them merged (the title's
    /// bytes as read between them) and sends it up before the next
    /// submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // As in `copy_back_with`: the card's byte where it is not what
            // it was before the submission, else the title's as read; the
            // CPU's side takes that, and only the card's runs are stored.
            let mut runs = Vec::new();
            merge_piece(gpu, old, title, 0, &mut runs);
            old.copy_from_slice(title);
            written = store_runs(start + at, title, &runs);
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.war_cpu_write(at, at + n);
        self.card_changed(at, at + n);
        written
    }

    /// The relay, for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, those bytes
    /// only ([`merge_piece`]), and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            dirty
                .iter()
                .copied()
                .chain(sent.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)))
                .filter(|&(a, b)| a < at + n && b > at)
                .collect()
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let mut runs = Vec::new();
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            merge_piece(&gpu[a..b], &held[a..b], &mut title[a..b], a, &mut runs);
            held[a..b].copy_from_slice(&gpu[a..b]);
            self.war_cpu_write(at + a, at + b);
        }
        if !mapped && !runs.is_empty() {
            let id = self.id;
            race(5, || format!("copy {id} (card): merge of {:#x}+{n:#x} into its CPU side only, title memory not there", start + at));
        }
        if !mapped {
            return 0;
        }
        store_runs(start + at, title, &runs)
    }
}

#[cfg(test)]
impl Shadow {
    /// An unwatched copy of title memory `[start, start + len)` mapped at `data`, for tests outside `shadow`.
    pub(crate) fn mapped_for_test(buffer: BufferId, data: *mut u8, start: u64, len: u64) -> Shadow {
        let mut shadow = Shadow::new(buffer, data, 0, start, len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow
    }
}

#[cfg(test)]
mod zero_copy_tests {
    use super::*;
    use crate::host::CopyRegionBatcher;
    use vesuvite_gpu_abi::CopyBufferRegion;

    fn prefix_then_fault(_: usize, into: &mut [u8]) -> Readout {
        into[..2].copy_from_slice(&[0xDE, 0xAD]);
        Readout::Unreadable
    }

    #[test]
    fn a_refused_card_side_read_leaves_its_mapping_whole_and_reports_the_fault() {
        let title: Vec<u8> = (0..64u8).collect();
        let mut held = vec![0xAAu8; 64];
        let mut s = Shadow::new(BufferId::from_parts(0x7303, 1), held.as_mut_ptr(), 0, title.as_ptr() as u64, 64);
        s.card = Some(Card {
            staging: BufferId::from_parts(0x7304, 1),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            size: 64,
            dirty_queued: AtomicBool::new(false),
            self_weak: std::sync::OnceLock::new(),
        });
        let start = s.start as usize;
        let faulted = super::super::staging::with_test_read(prefix_then_fault, || s.copy(start, start + 64));
        assert_eq!(faulted, Ok(Landed::Faulted));
        assert!(held.iter().all(|&b| b == 0xAA), "no prefix of the faulted read reached the mapping the GPU reads");
        assert!(s.card.as_ref().unwrap().dirty.lock().unwrap().is_empty(), "nothing to send up to the card");
        assert_eq!(Refreshed::from(Landed::Faulted), Refreshed { bytes: 0, faulted: true, skipped: false });
        assert_eq!(Refreshed::from(Landed::Skipped), Refreshed { skipped: true, ..Default::default() }, "a release is skipped, not a fault");
        assert_eq!(s.copy(start, start + 64), Ok(Landed::Copied(64)));
        assert_eq!(held, title);
    }

    fn plain() -> Shadow {
        Shadow::new(BufferId::from_parts(1, 1), std::ptr::null_mut(), 0, 0x10_0000, 0x2_0000)
    }

    #[test]
    fn a_pending_copy_back_ticket_gates_and_its_copy_back_releases_at_once() {
        let s = plain();
        let (a, b) = ((0x10_0000, 0x10_1000), (0x10_4000, 0x10_5000));
        s.closing(a.0, a.1 - a.0);
        s.closing(b.0, b.1 - b.0);
        assert!(s.writes_pending());
        assert!(!s.can_zero_copy_refresh());
        s.copy_back_done(&[a]);
        assert!(!s.can_zero_copy_refresh(), "b's submission is not copied back yet");
        s.copy_back_done(&[b]);
        assert!(!s.writes_pending());
        assert_eq!(s.can_zero_copy_refresh(), crate::titleslab::enabled(), "no frame count holds it after the copy-back");
    }

    #[test]
    fn eligibility_follows_cards_pending_writes_and_the_switch() {
        let s = plain();
        assert_eq!(s.can_zero_copy_refresh(), crate::titleslab::enabled());
        s.pending.lock().unwrap().push((0x10_0000, 0x10_1000));
        s.has_pending_writes.store(true, Ordering::Release);
        assert!(s.writes_pending());
        assert!(!s.can_zero_copy_refresh());

        let mut carded = plain();
        carded.card = Some(Card {
            staging: BufferId::from_parts(2, 1),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            size: 0x2_0000,
            dirty_queued: AtomicBool::new(false),
            self_weak: std::sync::OnceLock::new(),
        });
        assert!(!carded.can_zero_copy_refresh());
    }

    #[test]
    fn slab_copies_to_one_pair_batch_into_one_emit() {
        let (dst, src, other) = (BufferId::from_parts(1, 1), BufferId::from_parts(2, 1), BufferId::from_parts(3, 1));
        let region = |at| CopyBufferRegion { dst_offset: at, src_offset: at + 8, size: 16 };
        let mut emitted: Vec<(BufferId, BufferId, usize)> = Vec::new();
        let mut emit = |d, s, r: &[CopyBufferRegion]| emitted.push((d, s, r.len()));
        let mut batcher = CopyRegionBatcher::new();
        batcher.push(dst, src, region(0), &mut emit);
        batcher.push(dst, src, region(64), &mut emit);
        batcher.push(dst, other, region(128), &mut emit);
        batcher.flush(&mut emit);
        assert_eq!(emitted, [(dst, src, 2), (dst, other, 1)]);
    }

    #[test]
    fn copy_stale_and_copy_stale_pieces_keep_failed_pages_dirty_and_succeed_after_settle() {
        let len = 3 * PAGE;
        let title: Vec<u8> = (0..len).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        let mut held = vec![0u8; len];
        let s = Shadow::new(
            BufferId::from_parts(0x7301, 1),
            held.as_mut_ptr(),
            0,
            title.as_ptr() as u64,
            len as u64,
        );
        let start = s.start as usize;
        let base = start / PAGE;
        let p0 = (start + PAGE - 1) & !(PAGE - 1);
        let page0 = p0 / PAGE;
        let page1 = page0 + 1;

        s.read_in.store(crate::host::finished() + 1000, Ordering::Release);
        let err = super::staging::with_forced_oom_after(0, || {
            s.copy_stale(p0, p0 + 2 * PAGE, 42, &[(page0, 42), (page1, 42)])
        });
        assert_eq!(err, Err(StagingOom));
        assert!(held.iter().all(|&b| b == 0), "OOM must not direct-write held buffer");
        assert_eq!(s.copied.lock().unwrap()[page0 - base], 0);
        assert_eq!(s.copied.lock().unwrap()[page1 - base], 0);

        s.read_in.store(0, Ordering::Release);
        let bytes = super::staging::with_forced_oom_after(0, || {
            s.copy_stale(p0, p0 + 2 * PAGE, 42, &[(page0, 42), (page1, 42)])
        });
        assert_eq!(bytes, Ok(Refreshed { bytes: 2 * PAGE, ..Default::default() }));
        assert_eq!(s.copied.lock().unwrap()[page0 - base], 42);
        assert_eq!(s.copied.lock().unwrap()[page1 - base], 42);
        assert_eq!(&held[p0 - start..p0 - start + 2 * PAGE], &title[p0 - start..p0 - start + 2 * PAGE]);

        let mut held2 = vec![0u8; len];
        let s2 = Shadow::new(
            BufferId::from_parts(0x7302, 1),
            held2.as_mut_ptr(),
            0,
            title.as_ptr() as u64,
            len as u64,
        );
        s2.read_in.store(crate::host::finished() + 1000, Ordering::Release);
        let pieces = [(p0, p0 + 0x400), (p0 + 0x800, p0 + PAGE)];
        let err = super::staging::with_forced_oom_after(0, || {
            s2.copy_stale_pieces(&pieces, (p0, p0 + PAGE), 99, &[(page0, 99)])
        });
        assert_eq!(err, Err(StagingOom));
        assert!(held2.iter().all(|&b| b == 0), "OOM must not direct-write held2 buffer");
        assert_eq!(s2.copied.lock().unwrap()[page0 - base], 0);

        s2.read_in.store(0, Ordering::Release);
        let bytes = super::staging::with_forced_oom_after(0, || {
            s2.copy_stale_pieces(&pieces, (p0, p0 + PAGE), 99, &[(page0, 99)])
        });
        assert_eq!(bytes, Ok(Refreshed { bytes: 0x400 + (PAGE - 0x800), ..Default::default() }));
        assert_eq!(s2.copied.lock().unwrap()[page0 - base], 99);
        assert_eq!(&held2[p0 - start..p0 - start + 0x400], &title[p0 - start..p0 - start + 0x400]);
        assert_eq!(&held2[p0 - start + 0x800..p0 - start + PAGE], &title[p0 - start + 0x800..p0 - start + PAGE]);
    }
}
