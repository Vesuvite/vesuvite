#[allow(unused_imports)]
use super::*;

/// Diagnostics: the frame line of [`view_extent`] and of the windows
/// outside buffers in the two heaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn padded_report(frames: f64) {
    padded::report(frames);
}

/// Diagnostics: the windows outside buffers alive whose lowest ask lies in
/// the two heaps, and their bytes.
#[cfg(feature = "diagnostics")]
pub(super) fn windows_in_heaps() -> (u64, u64) {
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    loose
        .values()
        .filter(|s| crate::bufobj::counts_miss(s.asked[0].load(Ordering::Relaxed) as usize))
        .fold((0, 0), |(n, bytes), s| (n + 1, bytes + s.len))
}

/// Small copies asked for this frame, by placement ([`SMALL`]).
pub(super) fn note_small(shadow: &Shadow) {
    if !shadow.owned && !shadow.mapped && shadow.len.next_multiple_of(1 << 16) < CARD_LEAST {
        // Read first: most asks find it noted (a store each time made
        // every binding thread write the copy's line).
        let frame = crate::frame::current();
        if shadow.seen.load(Ordering::Relaxed) != frame && shadow.seen.swap(frame, Ordering::Relaxed) != frame {
            SMALL[if shadow.card.is_some() { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// How [`lookup`] makes a title buffer's copy: decided under the table's
/// read lock, made with no lock held.
pub(super) enum Plan {
    /// A buffer object in its class (`crate::bufobj`): its copy
    /// ([`Shadow::uploaded_copy`]), to which title memory's bytes go up
    /// ahead of the next submission.
    Uploaded(Arc<crate::bufobj::Object>),
    /// Memory the GPU owns (`crate::regions::owned`): a copy in the card's
    /// memory and nothing else ([`Shadow::owned_copy`]).
    Owned,
    /// The title's graphics heap while it is fed (`crate::heapfeed`): the
    /// fed heap's copy, which the heap's title buffer `[.0, .1)` is made
    /// and filled as if it is not yet ([`fed_for`]).
    Fed(u64, u64),
    /// Any other title memory: a copy of its own ([`mirrored`]).
    Mirrored,
}

/// What [`lookup`] read of a table entry when it decided its [`Plan`]:
/// the copy made is stored only in an entry that is still so.
pub(super) struct Seen {
    pub(super) end: u64,
    pub(super) taken: bool,
    pub(super) object: Option<Arc<crate::bufobj::Object>>,
    pub(super) in_class: bool,
}

impl Seen {
    pub(super) fn of(entry: &Entry) -> Seen {
        Seen {
            end: entry.end,
            taken: entry.taken,
            object: entry.object.clone(),
            in_class: entry.object.as_ref().is_some_and(|o| o.in_class()),
        }
    }

    pub(super) fn holds(&self, entry: &Entry) -> bool {
        entry.end == self.end
            && entry.taken == self.taken
            && match (&entry.object, &self.object) {
                (None, None) => true,
                (Some(now), Some(then)) => Arc::ptr_eq(now, then) && now.in_class() == self.in_class,
                _ => false,
            }
    }
}

/// Copies [`lookup`] made and let go because another thread stored one
/// first, or the entry changed meanwhile (diagnostics builds, for
/// [`kept_report`]).
#[cfg(feature = "diagnostics")]
pub(super) static LOST: AtomicU64 = AtomicU64::new(0);

/// [`found`] by the table of title buffers.
///
/// The table's lock protects the table; the host's calls that make a copy
/// are made with no lock of the table held, since every recording thread's
/// find waits for its write lock. So an ask that finds no copy decides what
/// to make under the read lock ([`Plan`], [`Seen`]), makes it with no lock
/// held, and stores it under the write lock with the entry looked up again:
/// if the buffer that holds the ask, its end or its class changed
/// meanwhile, it starts over; if another thread stored a usable copy
/// first, that one is the answer. A copy made and not stored is dropped
/// with the table let go; no submission named it, so it is not retired.
/// What its making counted (the host's account of its memory, the copies
/// alive, the bytes of copies in the card's memory, the small copies) its
/// drop takes back (`impl Drop for Shadow`).
#[track_caller]
pub(super) fn lookup(address: u64, len: u64, end: u64) -> Option<Arc<Shadow>> {
    // Upload memory made for a copy's first upload ([`first_sends`]),
    // carried to the next try. Declared before the table's guards: what is
    // left of it is dropped after they are let go.
    let mut upload: Option<crate::staging::Made> = None;
    'ask: loop {
        // Most asks find the buffer's copy made and its class as it was:
        // under the read lock, which all recording threads share. Else what
        // to make is decided there.
        let (key, seen, plan) = {
            let map = buffers();
            let Some((key, from, until)) = holding_span(&map, address, end) else {
                return missed(map, address, end, len);
            };
            let entry = &map[&key];
            if let Some(shadow) = &entry.shadow {
                // The fed heap, which is no buffer object's: its copy stands
                // until the table is opened, and the thread keeps the answer
                // (under the read lock: the count is the table's as read).
                if entry.object.is_none() && shadow.fed {
                    #[cfg(feature = "diagnostics")]
                    KEPT_ASKS[1].fetch_add(1, Ordering::Relaxed);
                    keep(Kept {
                        opened: OPENED.load(Ordering::Acquire),
                        from,
                        until,
                        end: entry.end,
                        copy: std::rc::Rc::new(shadow.clone()),
                    });
                }
                match &entry.object {
                    // A buffer object in its class: its copy as made.
                    Some(object) if object.in_class() => return Some(shadow.clone()),
                    // One that left its class: once its uploaded copy is
                    // replaced (below), the mirrored copy.
                    Some(_) if shadow.uploaded.is_some() => {}
                    _ => {
                        note_small(shadow);
                        return Some(shadow.clone());
                    }
                }
            }
            if refused_at_plan(entry) {
                return None;
            }
            let bytes = entry.end - key.0;
            let plan = match &entry.object {
                // A buffer object in its class: its copy is made at its first
                // use, and title memory's bytes go up to it ahead of the next
                // submission. Once it has left the class: its copy goes (the
                // lists and views holding it keep it) and another is made as
                // for any title buffer.
                Some(object) if object.in_class() => Plan::Uploaded(object.clone()),
                _ if crate::regions::owned(key.0 as usize, bytes as usize) => Plan::Owned,
                // The title's graphics heap, whatever the size: fed in the
                // card's memory, another title buffer inside it sharing its
                // copy. While the card buffer is not yet made, the heap's own
                // title buffer is what is fed, whichever buffer of the heap is
                // asked for first ([`heap_buffer`]).
                _ if crate::regions::in_graphics_heap(key.0 as usize, (key.0 + bytes) as usize)
                    && crate::heapfeed::feeding(key.0, bytes) =>
                {
                    let heap = if !crate::heapfeed::made() { heap_buffer(&map, key) } else { None };
                    let (from, to) = heap.unwrap_or((key.0, key.0 + bytes));
                    Plan::Fed(from, to)
                }
                _ => Plan::Mirrored,
            };
            (key, Seen::of(entry), plan)
        };
        let bytes = seen.end - key.0;
        // Made with no lock held.
        let copy = match plan {
            Plan::Uploaded(object) => Arc::new(Shadow::uploaded_copy(object)?),
            Plan::Owned => Arc::new(Shadow::owned_copy(key.0, bytes, false)?),
            Plan::Fed(from, to) => fed_for(key.0, bytes, from, to),
            Plan::Mirrored => Arc::new(mirrored(key.0, bytes)?),
        };
        if let Some(card) = &copy.card {
            let _ = card.self_weak.set(Arc::downgrade(&copy));
        }
        // Whether no upload memory could be made for its first upload: then nothing is stored.
        let mut no_memory = false;
        // Stored under the write lock, the entry found again.
        loop {
            let mut map = buffers_mut();
            let entry = match holding(&map, address, end) {
                Some(k) if k == key => map.get_mut(&key).filter(|e| seen.holds(e)),
                _ => None,
            };
            let Some(entry) = entry else {
                drop(map);
                lost(copy);
                continue 'ask;
            };
            // An uploaded copy of a buffer object that left its class is
            // replaced; any other copy another thread stored is the answer.
            let stale = !seen.in_class && entry.shadow.as_ref().is_some_and(|s| s.uploaded.is_some());
            if !stale && let Some(shadow) = &entry.shadow {
                let shadow = shadow.clone();
                drop(map);
                lost(copy);
                note_small(&shadow);
                return Some(shadow);
            }
            // A taken buffer whose title memory holds bytes the CPU wrote
            // (read here: a close may have said so since the plan) and a
            // buffer object: their bytes go up once, ahead of the next
            // submission, queued before another thread can find the copy
            // ([`first_sends`]).
            // A placed arena filled with the object's bytes, none written since, sends nothing: it is placed once stored.
            let placing = copy.arena.clone().filter(|a| copy.uploaded.as_ref().is_some_and(|o| a.fresh(o)));
            let filled = placing.is_some();
            let first = (copy.uploaded.is_some() && !filled) || (entry.taken && entry.upload && copy.taken);
            if first {
                let tried = first_try(entry, &copy, no_memory, || {
                    first_sends(copy.len, &mut upload).map(|(sends, piece)| first_upload(sends, piece, &copy))
                });
                let (outcome, unused) = match tried {
                    FirstTry::Tried(outcome, unused) => (outcome, unused),
                    FirstTry::Barred => {
                        drop(map);
                        lost(copy);
                        return None;
                    }
                    FirstTry::Want(want) => {
                        // Nothing stored: both locks let go while it is made.
                        drop(map);
                        drop(upload.take());
                        match want.make() {
                            Some(made) => upload = Some(made),
                            None => no_memory = true,
                        }
                        continue;
                    }
                };
                if !publishes_first(outcome) {
                    // Nothing stored: the table let go first, then the upload buffer, then the copy.
                    drop(map);
                    drop(unused);
                    if outcome == UploadOutcome::NoMemory {
                        no_upload(&copy);
                    }
                    lost(copy);
                    return None;
                }
            }
            if let Some(object) = &copy.uploaded {
                object.first_use();
            }
            if let Some(rb) = &copy.readback {
                rb.copy_made(&copy);
            }
            if first && copy.uploaded.is_none() {
                entry.upload = false;
            }
            let old = if stale { entry.shadow.take() } else { None };
            if old.is_some() {
                crate::descriptor::stage::changed(key.0, entry.end);
            }
            entry.shadow = Some(copy.clone());
            crate::fixed::copies::stored(key, entry.end, &copy);
            drop(map);
            // A write of the title's since the fill: the arena stays a copy, and the object's bytes go up.
            if let Some(arena) = placing
                && let Some(object) = &copy.uploaded
                && !arena.place(object)
                && !arena.fresh(object)
            {
                let _: UploadOutcome = owned_upload(&copy, Upload::Written);
            }
            if let Some(old) = old {
                super::leaving::leave(old, crate::host::retire);
            }
            if copy.card.is_some() {
                let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
                carded.retain(|w| w.strong_count() > 0);
                carded.push(Arc::downgrade(&copy));
            }
            note_small(&copy);
            return Some(copy);
        }
    }
}

/// Whether a copy whose first upload came to `outcome` is stored: only one whose bytes were queued, never one holding uninitialised card bytes.
fn publishes_first(outcome: UploadOutcome) -> bool {
    outcome == UploadOutcome::Queued
}

/// Whether a buffer object gets no copy made now: it left the registry, or its first upload was refused since its last lock event (no copy made and lost again at every ask).
fn refuses_first(object: &crate::bufobj::Object) -> bool {
    object.gone() || object.first_refused()
}

/// Whether [`lookup`] makes no copy for `entry` (under the table's read lock, before any is made): a buffer object in its class it [`refuses_first`], or a taken buffer whose first upload was refused unreadable and which was not written since.
pub(super) fn refused_at_plan(entry: &Entry) -> bool {
    match &entry.object {
        Some(object) => object.in_class() && refuses_first(object),
        None => entry.taken && entry.upload && entry.first_refused,
    }
}

/// What [`first_try`] came to under the table's write lock.
enum FirstTry {
    /// Refused since the plan (another attempt's refusal, recorded under this lock): nothing tried.
    Barred,
    /// Upload memory must be made first, with both locks let go.
    Want(crate::staging::Want),
    /// What the upload came to, with the piece's buffer where it was not queued.
    Tried(UploadOutcome, Option<crate::staging::HostBuffer>),
}

/// The first upload of `copy` for `entry`, under the table's write lock: barred where a refusal was recorded since the plan; else the object's generation is taken before `upload` reads, and an `Unreadable` read is recorded against that generation (a taken buffer: on its entry) before the lock is let go, so a competing attempt finds it and a lock event meanwhile leaves the newer generation free. `Released` and `NoMemory` stay retryable, `Gone` needs no record.
fn first_try(
    entry: &mut Entry,
    copy: &Shadow,
    no_memory: bool,
    upload: impl FnOnce() -> Result<(UploadOutcome, Option<crate::staging::HostBuffer>), crate::staging::Want>,
) -> FirstTry {
    let barred = match &copy.uploaded {
        Some(object) => refuses_first(object),
        None => entry.first_refused,
    };
    if barred {
        return FirstTry::Barred;
    }
    if no_memory {
        return FirstTry::Tried(UploadOutcome::NoMemory, None);
    }
    let attempt = copy.uploaded.as_ref().map_or(0, |o| o.lock_epoch());
    let (outcome, unused) = match upload() {
        Ok(tried) => tried,
        Err(want) => return FirstTry::Want(want),
    };
    if outcome == UploadOutcome::Unreadable {
        match &copy.uploaded {
            Some(object) => object.refuse_first(attempt),
            None => entry.first_refused = true,
        }
    }
    FirstTry::Tried(outcome, unused)
}

/// A copy [`lookup`] made and did not store, let go with no lock of the
/// table held (counted, diagnostics builds). The fed heap's copy is not
/// lost: the feed holds it.
pub(super) fn lost(copy: Arc<Shadow>) {
    #[cfg(feature = "diagnostics")]
    if !copy.fed {
        LOST.fetch_add(1, Ordering::Relaxed);
    }
    drop(copy);
}

/// The fed heap's copy for the title buffer `[start, start + len)` of the
/// graphics heap, made and filled if it is not yet (`crate::heapfeed`
/// [`fill`](crate::heapfeed::fill)) as the copy of the heap's title buffer
/// `[from, to)`. Where that cannot be, the process ends ([`feeding`](crate::heapfeed::feeding)).
///
/// Made with no lock of the table held, under a lock of its own: it is made
/// once a run, and two threads would each make the upload memory of its first fill.
pub(super) fn fed_for(start: u64, len: u64, from: u64, to: u64) -> Arc<Shadow> {
    static MAKING: Mutex<()> = Mutex::new(());
    let _making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
    let stop = |why: &str| -> ! { crate::fixed::stop(&format!("the title's graphics heap, asked for at {start:#x}+{len:#x}: {why}")) };
    if let Some(fed) = crate::heapfeed::holding(start, len) {
        return fed;
    }
    if crate::heapfeed::made() {
        stop("this buffer is outside the one that is fed");
    }
    let fed = Arc::new(Shadow::fed_copy(from, to - from).unwrap_or_else(|why| stop(&why)));
    if !crate::heapfeed::fill(&fed) {
        stop("upload memory for its first fill could not be made, or its memory not be read");
    }
    crate::heapfeed::holding(start, len).unwrap_or_else(|| stop("this buffer is outside the one that is fed"))
}

/// A mirrored copy of the title buffer `[start, start + len)`: a buffer in
/// the PC's memory of its size on 64 KiB (views ending in the buffer's last
/// 256 bytes fit; shaders write some buffers, so not upload memory), and,
/// for a big one with `cards`, a buffer in the card's memory that shaders
/// see, the one in the PC's memory then the CPU's side ([`card_for`]).
pub(super) fn mirrored(start: u64, len: u64) -> Option<Shadow> {
    let size = len.next_multiple_of(1 << 16);
    let (buffer, data) = {
        let backend = crate::backend::backend()?;
        let buffer = backend.create_buffer(MemoryKind::Shared, MemoryPool::Copies, size, true, false).ok()?;
        let Some(data) = backend.buffer_mapped_ptr(buffer) else {
            backend.destroy_buffer(buffer);
            return None;
        };
        backend.set_buffer_debug_name(buffer, &format!("title buffer {start:#x}+{len:#x}"));
        (buffer, data)
    };
    let (buffer, card) = match card_for(size) {
        Some(on_card) => {
            if let Some(backend) = crate::backend::backend() {
                backend.set_buffer_debug_name(on_card, &format!("title buffer {start:#x}+{len:#x} on the card"));
            }
            tracing::debug!(start = format_args!("{start:#x}"), len, "host copy: a buffer's is in the card's memory");
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                size,
                dirty_queued: AtomicBool::new(false),
                self_weak: std::sync::OnceLock::new(),
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    let gpu = crate::backend::backend().map_or(0, |b| b.buffer_gpu_address(buffer));
    if len >= 16 << 20 {
        tracing::debug!(start = format_args!("{start:#x}"), len, "host copy: a large buffer's made");
    } else {
        tracing::trace!(start = format_args!("{start:#x}"), len, "host copy: a buffer's made");
    }
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    // A small one in the PC's memory alone: counted alive until its drop.
    if card.is_none() && size < CARD_LEAST {
        SMALL[0].fetch_add(1, Ordering::Relaxed);
    }
    shadow.card = card;
    Some(shadow)
}

/// An ask that no registered title buffer holds (`map`, the table as the
/// lookup read it, is let go first): no copy in the first 64 KiB, else the
/// window outside buffers ([`loose`]).
#[track_caller]
pub(super) fn missed<M: std::ops::Deref<Target = Buffers>>(map: M, address: u64, end: u64, len: u64) -> Option<Arc<Shadow>> {
    // The miss count (`crate::bufobj`): an ask in the two heaps that
    // finds no registered object, and whether it begins inside a
    // registered buffer and ends beyond it.
    #[cfg(feature = "diagnostics")]
    let crossing = crate::bufobj::counts_miss(address as usize)
        .then(|| address.checked_add(1).is_some_and(|e| holding(&map, address, e).is_some()));
    drop(map);
    // An ask in the first 64 KiB, which nothing maps (one run: a window
    // at 0 refreshed 2.2 times a frame, 15 ms, reaching a thread's
    // stack at 0x10000; a refresh of 0x0+0x20).
    if address < NULL_PAGE {
        #[cfg(feature = "diagnostics")]
        say_null_ask(address, len, std::panic::Location::caller());
        NULL_ASKS.hit();
        return None;
    }
    // In the title's graphics heap, in no title buffer yet known: the fed
    // heap all the same. A window over it would hold bytes of its own, with
    // the 12-byte views on them off their elements.
    if let Some(len) = heap_ask(address, end) {
        crate::heapfeed::feeding(address, len);
        let fed = vesuvite_gpu_abi::graphics_heap::FED;
        return Some(fed_for(address, len, fed.at, fed.end()));
    }
    if vesuvite_gpu_abi::graphics_heap::HELD.holds(address, 1) && crate::regions::in_graphics_heap(address as usize, address as usize + 1) {
        crate::fixed::front_asked(address);
    }
    #[cfg(feature = "diagnostics")]
    if let Some(crossing) = crossing {
        use crate::bufobj::Miss;
        let what = if crossing { Miss::Crossing } else { Miss::Unknown };
        crate::bufobj::missed(address as usize, (end - address) as usize, std::panic::Location::caller(), what);
    }
    loose(address, end, len <= 1)
}

/// The bytes of the ask `[address, end)` that the fed heap answers for, if it begins in the title's graphics heap and the heap is the title's (`crate::regions`).
pub(crate) fn heap_ask(address: u64, end: u64) -> Option<u64> {
    let fed = vesuvite_gpu_abi::graphics_heap::FED;
    let to = end.min(fed.end());
    (fed.at <= address && address < to && crate::regions::in_graphics_heap(address as usize, to as usize)).then(|| to - address)
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied):
/// 803 windows held 3.3 GB in one run's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB; of one run's 3,236 MB of windows,
/// 1,988 MB were ever copied, and 513 of its 782 windows (2,052 MB) were
/// asked for without a length, a root view that reads from its address to
/// the window's end. Cut on a 256 KiB grid, windows of draws that
/// bound different ranges of the same memory each copied their range: 350
/// MB copied per frame against 120 MB, 7,087 write-watch askings against
/// 2,600, and 5,263 windows (4.5 GB) let go in two minutes against 393 in
/// a whole run.
pub(super) const WINDOW: u64 = 4 << 20;

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
pub(super) fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(super) fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Copies of title memory outside buffers, by (start, length).
pub(super) static LOOSE: Mutex<LooseMap> = Mutex::new(LooseMap::new());

/// [`LOOSE`]'s table, with a max-end index so that [`LooseMap::overlaps`] needs no scan; read through `Deref`, changed only by `insert` and `remove`.
pub(super) struct LooseMap {
    map: BTreeMap<(u64, u64), Arc<Shadow>>,
    index: super::interval::IntervalTree,
}

impl LooseMap {
    pub(super) const fn new() -> Self {
        Self { map: BTreeMap::new(), index: super::interval::IntervalTree::new() }
    }

    // The index's key length is a usize: the same width as u64 on every target this builds for.
    fn index_key(key: (u64, u64)) -> (u64, usize) {
        (key.0, key.1 as usize)
    }

    pub(super) fn insert(&mut self, key: (u64, u64), value: Arc<Shadow>) -> Option<Arc<Shadow>> {
        self.index.insert(Self::index_key(key), key.0.saturating_add(key.1));
        self.map.insert(key, value)
    }

    pub(super) fn remove(&mut self, key: &(u64, u64)) -> Option<Arc<Shadow>> {
        let removed = self.map.remove(key);
        if removed.is_some() {
            self.index.remove(Self::index_key(*key));
        }
        removed
    }

    /// Whether a window `(s, n)` with `s < end` and `s + n > start` is held (the keys below `(end, 0)`, as a scan of them would tell).
    pub(super) fn overlaps(&self, start: u64, end: u64) -> bool {
        let mut below = self.map.range(..(end, 0)).map(|(&key, _)| key);
        let Some(first) = below.next() else {
            return false;
        };
        let last = below.next_back().unwrap_or(first);
        let first_end = first.0.saturating_add(first.1);
        first_end.max(self.index.range_max_end(Self::index_key(first), Self::index_key(last))) > start
    }
}

impl std::ops::Deref for LooseMap {
    type Target = BTreeMap<(u64, u64), Arc<Shadow>>;

    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

/// The title memory an ask through a window reads, as (address, bytes):
/// its own range `[address, end)`, or, for an ask without a length (a root
/// view, which reads on to its copy's end), from its address to the
/// window's end.
pub(super) fn window_reach(address: u64, end: u64, window_end: u64, unsized_ask: bool) -> (u64, u64) {
    let until = if unsized_ask { window_end } else { end };
    (address, until.max(address.saturating_add(1)) - address)
}

#[track_caller]
pub(super) fn loose(address: u64, end: u64, unsized_ask: bool) -> Option<Arc<Shadow>> {
    let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    let (start, len) = window_of(address, end, WINDOW);
    // A window that would begin in the first 64 KiB, for an ask above it
    // ([`NULL_PAGE`]): none either. One run refused every ask below
    // 0x10000 and still had the window at 0 (1.3 refreshes a frame, 5.6 MB,
    // 4.6 ms): an ask at 0x10000 or a little above, outside every buffer,
    // makes the 4 MiB window from 0 all the same. Such asks come from the
    // directory of title memory by address (`crate::memory`), which makes
    // a copy for a 64 KiB page a shader reached by a raw address (the
    // structure builder's stages reached page 0x10000) and asks for the page's start
    // without a length; on Wine 0x10000 holds a thread's stack ("a copy of
    // title memory spans a guard page ... copy=0x0+0x400000 region=0x11000").
    if start < NULL_PAGE {
        drop(map);
        #[cfg(feature = "diagnostics")]
        say_null_ask(address, end - address, std::panic::Location::caller());
        NULL_ASKS.hit();
        return None;
    }
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        crate::host::note_used(&shadow.used);
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    if let Some(shadow) = map.get(&(start, len)) {
        // Every ask is checked here as when a window is made: a buffer
        // taken since the window was made may lie in its reach (an ask
        // without a length reads on to the window's end; a sized ask may
        // start below the buffer and run into it).
        let (at, bytes) = window_reach(address, end, start + len, unsized_ask);
        if crate::regions::touches_taken(at as usize, bytes as usize) {
            crate::regions::ask_reaches_taken(
                address as usize,
                bytes as usize,
                start as usize,
                len as usize,
                std::panic::Location::caller(),
            );
        }
        note(shadow);
        return Some(shadow.clone());
    }
    // Memory the GPU owns: a window of its own in the card's memory, kept
    // for the run. Outside buffers there it shows bytes no buffer's copy
    // shares (said once: no such ask is expected, the title's pool holds
    // buffer and texture objects only).
    if crate::regions::owned(start as usize, len as usize) {
        crate::regions::refused(crate::regions::Refused::Window, address as usize, (end - address) as usize);
        let shadow = Arc::new(Shadow::owned_copy(start, len, true)?);
        note(&shadow);
        map.insert((start, len), shadow.clone());
        crate::descriptor::stage::changed(start, start + len);
        drop(map);
        return Some(shadow);
    }
    // Partly over a taken buffer (`crate::wcheap`): mirrored as any window,
    // its bytes there title memory's (counted). That is wrong only for an
    // ask that reads them: an ask inside a buffer gets the buffer's copy
    // (`lookup`), and a view through the window reads its own range alone,
    // so only an ask whose reach meets the taken buffer is said as an error.
    if crate::regions::touches_taken(start as usize, len as usize) {
        crate::regions::window_over_taken(
            address as usize,
            (end - address) as usize,
            start as usize,
            len as usize,
            std::panic::Location::caller(),
        );
        let (at, bytes) = window_reach(address, end, start + len, unsized_ask);
        if crate::regions::touches_taken(at as usize, bytes as usize) {
            crate::regions::ask_reaches_taken(
                address as usize,
                bytes as usize,
                start as usize,
                len as usize,
                std::panic::Location::caller(),
            );
        }
    }
    // On the card while the windows' block has room, else in RAM (said by the backend).
    let backend = crate::backend::backend()?;
    let buffer = backend.create_buffer(MemoryKind::CardMapped, MemoryPool::Copies, len, true, false).ok()?;
    let Some(data) = backend.buffer_mapped_ptr(buffer) else {
        backend.destroy_buffer(buffer);
        return None;
    };
    let gpu = {
        let backend = crate::backend::backend()?;
        backend.set_buffer_debug_name(buffer, &format!("title memory {start:#x}+{len:#x}"));
        backend.buffer_gpu_address(buffer)
    };
    tracing::trace!(
        start = format_args!("{start:#x}"),
        len,
        "host copy: of loose memory, made"
    );
    #[cfg(feature = "diagnostics")]
    if crate::bufobj::counts_miss(address as usize) {
        padded::window_made();
    }
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.mapped = backend.buffer_on_card(buffer);
    if shadow.mapped {
        MAPPED[0].fetch_add(len, Ordering::Relaxed);
    }
    let shadow = Arc::new(shadow);
    note(&shadow);
    map.insert((start, len), shadow.clone());
    crate::descriptor::stage::changed(start, start + len);
    drop(map);
    Some(shadow)
}

/// Whether `[start, start + len)` answers to a copy (made or to be made) rather than a title slab; makes none.
pub(crate) fn page_uses_shadow(start: u64, len: u64) -> bool {
    let end = start.saturating_add(len);
    let (at, n) = (start as usize, len as usize);
    if crate::pieces::holds(start, len)
        || crate::fixed::holds(start, 1)
        || crate::regions::owned(at, n)
        || crate::regions::in_graphics_heap(at, end as usize)
        || crate::regions::touches_taken(at, n)
    {
        return true;
    }
    let in_buffer = {
        let map = buffers();
        let mut below = map.range(..(end, 0));
        match (below.next(), below.next_back()) {
            (Some((&first, e)), last) => e.end.max(map.index.range_max_end(first, last.map_or(first, |(&k, _)| k))) > start,
            (None, _) => false,
        }
    };
    in_buffer || LOOSE.lock().unwrap_or_else(|e| e.into_inner()).overlaps(start, end)
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
#[path = "resolve_tests.rs"]
mod tests;

#[cfg(test)]
mod first_publish_tests {
    use super::*;

    use vesuvite_gpu_abi::BufferId;
    use std::sync::RwLock;

    fn object_at(start: usize) -> Arc<crate::bufobj::Object> {
        crate::bufobj::Object::new(start, 0x100, 0, 0, crate::bufobj::Heap::WcHeap, true, false)
    }

    /// A copy [`lookup`] made for `entry`'s first upload: a buffer object's, or a taken buffer's.
    fn planned_copy(start: u64, object: Option<&Arc<crate::bufobj::Object>>) -> Arc<Shadow> {
        let mut copy = Shadow::new(BufferId::from_parts(0x7470, 1), std::ptr::null_mut(), 0, start, 0x100);
        copy.owned = true;
        copy.uploaded = object.cloned();
        copy.taken = object.is_none();
        Arc::new(copy)
    }

    /// A table holding one entry at `start`: a buffer object's, or (`None`) a taken buffer's with bytes to upload.
    fn one_entry(start: u64, object: Option<&Arc<crate::bufobj::Object>>) -> RwLock<Buffers> {
        let mut map = Buffers::new();
        let taken = object.is_none();
        map.insert((start, 0), Entry { end: start + 0x100, shadow: None, taken, upload: taken, first_refused: false, object: object.cloned() });
        RwLock::new(map)
    }

    /// [`first_try`] of `copy` under `table`'s write lock, as [`lookup`] makes it, with `upload` standing for the read: whether it was barred, else its outcome, the copy stored only if queued.
    fn attempt(
        table: &RwLock<Buffers>,
        start: u64,
        copy: &Arc<Shadow>,
        upload: impl FnOnce() -> UploadOutcome,
    ) -> Option<UploadOutcome> {
        let mut map = table.write().unwrap();
        let entry = map.get_mut(&(start, 0)).unwrap();
        match first_try(entry, copy, false, || Ok((upload(), None))) {
            FirstTry::Barred => None,
            FirstTry::Want(_) => unreachable!("no upload memory is asked for"),
            FirstTry::Tried(outcome, _) => {
                if publishes_first(outcome) {
                    entry.upload = false;
                    entry.shadow = Some(copy.clone());
                }
                Some(outcome)
            }
        }
    }

    fn plan_refused(table: &RwLock<Buffers>, start: u64) -> bool {
        refused_at_plan(&table.read().unwrap()[&(start, 0)])
    }

    #[test]
    fn only_a_queued_first_upload_publishes_its_copy() {
        assert!(publishes_first(UploadOutcome::Queued));
        for outcome in [UploadOutcome::Gone, UploadOutcome::Released, UploadOutcome::Unreadable, UploadOutcome::NoMemory] {
            assert!(!publishes_first(outcome), "{outcome:?}: never a copy with uninitialised card bytes");
        }
    }

    #[test]
    fn competing_first_attempts_revalidate_refusal_under_table_lock() {
        let start = 0x7471_0000;
        let object = object_at(start as usize);
        let table = one_entry(start, Some(&object));
        assert!(!plan_refused(&table, start));
        let (first, second) = (planned_copy(start, Some(&object)), planned_copy(start, Some(&object)));
        assert_eq!(attempt(&table, start, &first, || UploadOutcome::Unreadable), Some(UploadOutcome::Unreadable));
        assert!(object.first_refused(), "recorded before the table was let go");
        assert_eq!(attempt(&table, start, &second, || panic!("a refused generation is never read again")), None, "the second bails under the lock");
        assert!(table.read().unwrap()[&(start, 0)].shadow.is_none(), "no copy stored");
        assert!(plan_refused(&table, start), "later asks bail before making a copy");
    }

    #[test]
    fn concurrent_lock_event_during_first_read_does_not_suppress_newer_generation() {
        let start = 0x7472_0000;
        let object = object_at(start as usize);
        let table = one_entry(start, Some(&object));
        let copy = planned_copy(start, Some(&object));
        let outcome = attempt(&table, start, &copy, || {
            crate::bufobj::lock_event(&object);
            UploadOutcome::Unreadable
        });
        assert_eq!(outcome, Some(UploadOutcome::Unreadable));
        assert!(!object.first_refused(), "the refusal is the older generation's");
        assert!(!plan_refused(&table, start), "the newer generation is planned");
        let copy = planned_copy(start, Some(&object));
        assert_eq!(attempt(&table, start, &copy, || UploadOutcome::Queued), Some(UploadOutcome::Queued));
        assert!(table.read().unwrap()[&(start, 0)].shadow.as_ref().is_some_and(|s| Arc::ptr_eq(s, &copy)), "published");
    }

    #[test]
    fn transient_first_refusals_stay_retryable() {
        for outcome in [UploadOutcome::Released, UploadOutcome::NoMemory, UploadOutcome::Gone] {
            let start = 0x7473_0000;
            let object = object_at(start as usize);
            let table = one_entry(start, Some(&object));
            assert_eq!(attempt(&table, start, &planned_copy(start, Some(&object)), || outcome), Some(outcome));
            assert!(!object.first_refused(), "{outcome:?}: no refusal recorded");
            let taken = one_entry(start, None);
            assert_eq!(attempt(&taken, start, &planned_copy(start, None), || outcome), Some(outcome));
            assert!(!taken.read().unwrap()[&(start, 0)].first_refused, "{outcome:?}: a taken buffer tries again");
        }
    }

    #[test]
    fn taken_buffer_unreadable_first_upload_latches_refusal_until_rewritten() {
        let start = 0x7E20_0000_0000u64;
        let table = one_entry(start, None);
        let copy = planned_copy(start, None);
        assert_eq!(attempt(&table, start, &copy, || UploadOutcome::Unreadable), Some(UploadOutcome::Unreadable));
        assert!(table.read().unwrap()[&(start, 0)].first_refused && table.read().unwrap()[&(start, 0)].shadow.is_none());
        assert!(plan_refused(&table, start), "the next ask bails before making a copy");
        assert_eq!(attempt(&table, start, &planned_copy(start, None), || panic!("never read again")), None);

        let entry = table.into_inner().unwrap().remove(&(start, 0)).unwrap();
        buffers_mut().insert((start, 0), entry);
        assert_eq!(taken_written(start), Some(false), "a write before its copy is made re-arms its upload");
        {
            let map = buffers();
            let entry = &map[&(start, 0)];
            assert!(entry.upload && !entry.first_refused && !refused_at_plan(entry));
        }
        let rearmed = RwLock::new(Buffers::new());
        let entry = buffers_mut().remove(&(start, 0)).unwrap();
        rearmed.write().unwrap().insert((start, 0), entry);
        let copy = planned_copy(start, None);
        assert_eq!(attempt(&rearmed, start, &copy, || UploadOutcome::Queued), Some(UploadOutcome::Queued));
        let map = rearmed.read().unwrap();
        assert!(map[&(start, 0)].shadow.as_ref().is_some_and(|s| Arc::ptr_eq(s, &copy)) && !map[&(start, 0)].upload, "published");
    }

    #[test]
    fn a_gone_or_refused_object_gets_no_copy_until_its_next_lock_event() {
        let object = crate::bufobj::Object::new(0x7460_0000, 0x100, 0, 0, crate::bufobj::Heap::WcHeap, true, false);
        assert!(!refuses_first(&object), "a fresh object gets its copy");
        object.refuse_first(object.lock_epoch());
        assert!(refuses_first(&object), "refused: no copy made and lost at every ask");
        crate::bufobj::lock_event(&object);
        assert!(!refuses_first(&object), "its next lock event tries again");
        object.mark_gone();
        assert!(refuses_first(&object), "gone: never again");
        crate::bufobj::lock_event(&object);
        assert!(refuses_first(&object));
    }
}
