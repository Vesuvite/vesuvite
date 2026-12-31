//! Buffer objects of the write-combined and coherent heaps that the CPU
//! writes and the GPU only reads ("uploaded").
//!
//! **The class**, decided at `gbuf_create_resource` 0x14006DC20
//! (`crate::wcheap`): the creation allocated the object's memory, all of it
//! lies in the write-combined heap or in a reservation labelled GPU
//! coherent (`crate::regions`), it has no GPU-write bind (0x80, 0x104,
//! 0x108; a member of a ring made inside `crate::wcheap::object_rings_making`'s
//! functions is judged without its copy-destination bit) and no "the CPU
//! reads this" mark (bit 2 of the GPU's kind).
//! Whether the API makes a resource for it does not enter. A creation on
//! borrowed memory (its memory field set by the caller) starting in one of
//! the two heaps is a candidate by the same rule and two more: the API made
//! no resource for it inside the creation, and no registered buffer or
//! object holds a byte of it (an alias over a live owner); registered at
//! the return, its release is seen at `gbuf_release` 0x144FAFDB0, which
//! names it (`gbuf_release_parts` is passed only memory a buffer owned).
//!
//! **What is done with it.** The object is registered once
//! (`crate::shadow`): by the API's creation inside the title's call when
//! there is one, else at the call's return with count x stride. Its host
//! copy is made at its first use (a bind, view or copy that finds it by
//! address), in the card's memory, shaped as the copy of memory the GPU
//! owns, and title memory's bytes go up to it ahead of the next
//! submission; the whole object goes up again at each close of a write
//! lock on it (`tex_unlock` at entry, mode other than read), seen opened or
//! not, and, where its memory is write-watched, whenever the watch finds a page of it written since its copy took it (below). Nothing refreshes, snapshots, compares or
//! writes back for it. Its range is not the GPU's: title memory stays the
//! truth, for the title and for the layer's own readers of it. A list
//! that reads it while a write lock on it is open is noted
//! (`crate::host::HostList::note_open_use`), and the object's bytes as
//! they are then go up ahead of that list's submission. A table's entry of
//! its copy is asked at the list's first take of it and again after any
//! write lock on an object opens ([`opened`]): a read under an open lock
//! follows an ask made while that lock was open. Its release
//! (`gbuf_release_parts` at entry) takes its entry out however it was
//! registered; lists and waiting uploads keep its copy.
//!
//! **Leaving the class** ([`Leave`]): a read lock on it, shader writes a
//! list declares on its copy, a copy of the title's into it, a write of the
//! layer's into its title memory. The object is mirrored from then on: its
//! entry gets a mirrored copy at the next lookup (`crate::shadow::lookup`).
//! Shader writes a list declared on the uploaded copy are in neither title memory nor that mirrored copy (counted as stranded, [`Object::stranded`], said in every build, expected 0); a copy into it and a write of the layer's lose nothing. **The write watch** (`crate::shadow::owned_sends_waiting`): where the object's memory is write-watched (`crate::watch`), its first upload takes the baseline asking and every later submission asks which of its pages the title wrote since the copy took them ([`mark_dirty`]); the runs of its dirty pages go up ahead of that submission, at their offsets in the copy, whatever the title announced. The close of a write lock is then an ordering point only ([`Closed::Ordered`]); where the memory cannot be watched ([`Object::set_watched`]) the close uploads it, counted.
//!
//! **Counts** ([`report`], diagnostics builds): objects alive and the card's
//! memory their copies hold, creations by heap, candidates left out by
//! reason, uploads, objects that left by reason (each said once per reason
//! and creation chain), the miss count (asks in the two heaps that find no
//! registered object, by who asked and what the address is), the open-lock
//! count (lists that used an object while a write lock on it was open, and
//! of them those submitted with it still open) and, in diagnostics builds,
//! the check: a hash of each object's
//! title bytes at each event, taken again where no write lock is open; a
//! difference is a write with no event.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release, SeqCst}};
use std::sync::{Arc, RwLock};

use vesuvite_core::{FaultCounter, FaultKind};

/// Every creation seen in the two heaps and the misses named by them.
#[cfg(feature = "diagnostics")]
pub(crate) mod seen;
/// The open-lock diagnostic of the two rings locked across the render frame.
#[cfg(feature = "diagnostics")]
pub(crate) mod rings;

/// The heap an object of the class lies in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub(crate) enum Heap {
    WcHeap = 0,
    Coherent = 1,
}

/// Why a candidate (a creation that allocated its memory, or one on
/// borrowed memory in the two heaps) is not in the class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum Out {
    /// A GPU-write bind (0x80, 0x104, 0x108).
    GpuWrite = 0,
    /// Marked "the CPU reads this" (a readback ring).
    Readback = 1,
    /// Memory outside the two heaps, or partly outside.
    Elsewhere = 2,
    /// Borrowed memory another registered buffer or object holds (an
    /// alias: the bytes are that one's, its events say when they change).
    Over = 3,
    /// Borrowed memory the API made a resource for inside the creation
    /// (registered as a mirrored buffer, as before).
    Api = 4,
    /// A readback object (`crate::copyback::readbacks`): the readback mark
    /// and a GPU-write bind, the GPU's from its creation.
    ReadbackObject = 5,
}

const OUTS: usize = 6;

#[cfg(feature = "diagnostics")]
const OUT_WORDS: [&str; OUTS] = [
    "a GPU-write bind",
    "the readback mark",
    "memory partly outside the two heaps",
    "over memory another registered buffer holds",
    "an API resource made for it",
    "a readback object (the GPU's, copied back behind its writers)",
];

/// Why an object left the class.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Leave {
    /// A read lock on it (the CPU reads GPU output there).
    ReadLock = 1,
    /// A list declares shader writes to its copy.
    ShaderWrites = 2,
    /// A copy of the title's (buffer copy, read back) names it as the
    /// destination, or a bottom-of-pipe write lands in it.
    CopyDest = 3,
    /// A write of the layer's into its title memory (a copy-back of a
    /// mirrored copy over it, a title copy done in title memory).
    LayerWrite = 4,
}

const LEAVES: usize = 4;

#[cfg(feature = "diagnostics")]
const LEAVE_WORDS: [&str; LEAVES] = [
    "a read lock",
    "shader writes declared",
    "a copy's destination",
    "a write of the layer's",
];

/// A buffer object of the class (or one that left it).
pub(crate) struct Object {
    pub(crate) start: usize,
    pub(crate) len: usize,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    bind: u16,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    mem_flags: u16,
    heap: Heap,
    /// 0 while in the class, else the [`Leave`] it left by.
    left: AtomicU8,
    /// Write locks open on it now.
    open: AtomicU32,
    /// Lock openings, closes and uploads so far (the check's generation).
    events: AtomicU64,
    /// Registered by the API's creation inside the title's call.
    by_api: bool,
    /// Its memory is the caller's (the creation's memory field), not
    /// allocated by the creation: its release is seen at `gbuf_release`,
    /// which names it, not at `gbuf_release_parts`.
    borrowed: bool,
    /// Its copy was made (its first use).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    used: AtomicBool,
    /// Write-watch state in bits 0..2 ([`WATCH_UNKNOWN`] / [`WATCH_YES`] / [`WATCH_NO`]) and delegated close count in bits 2..64, updated atomically in one word.
    watch: AtomicU64,
    /// Shader writes to its copy were said ([`Object::stranded`]).
    stranded_said: AtomicBool,
    /// It left the registry (released or let go as stale); set once, never cleared.
    gone: AtomicBool,
    /// The event epoch (`events() + 1`) its first upload was refused at; 0 if never.
    first_refused: AtomicU64,
    /// The title's frames above the creation.
    #[cfg(feature = "diagnostics")]
    chain: [u64; crate::writers::DEPTH],
    /// The check's hash of its title bytes and the events it was taken at;
    /// `None` inside when its bytes could not be read.
    #[cfg(feature = "diagnostics")]
    check: std::sync::Mutex<Option<(u64, Option<u64>)>>,
    /// The census (`VSV_DIAG_CENSUS=1`): the submission taken to carry its latest bytes (0: none went up), and its whole pages while armed (`crate::droptrap`).
    #[cfg(feature = "diagnostics")]
    carried: AtomicU64,
    #[cfg(feature = "diagnostics")]
    trap: std::sync::Mutex<Option<crate::droptrap::Armed>>,
    /// Its placed arena (`crate::shadow::placed`), if one was placed; the lock a placement and a write lock's opening both take, so no write of the title's lands between the read of its bytes and the arena's mapping.
    placement: std::sync::Mutex<Option<std::sync::Weak<crate::shadow::Arena>>>,
}

impl Object {
    /// A new object over `[start, start + len)` of `heap`, with the
    /// creator's bind and mem_flags; `by_api`: the API's creation inside
    /// the title's call registers it; `borrowed`: its memory is the
    /// caller's.
    pub(crate) fn new(
        start: usize,
        len: usize,
        bind: u16,
        mem_flags: u16,
        heap: Heap,
        by_api: bool,
        borrowed: bool,
    ) -> Arc<Object> {
        Arc::new(Object {
            start,
            len,
            bind,
            mem_flags,
            heap,
            left: AtomicU8::new(0),
            open: AtomicU32::new(0),
            events: AtomicU64::new(0),
            by_api,
            borrowed,
            used: AtomicBool::new(false),
            watch: AtomicU64::new(WATCH_UNKNOWN),
            stranded_said: AtomicBool::new(false),
            gone: AtomicBool::new(false),
            first_refused: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            chain: crate::writers::title_chain(),
            #[cfg(feature = "diagnostics")]
            check: std::sync::Mutex::new(None),
            #[cfg(feature = "diagnostics")]
            carried: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            trap: std::sync::Mutex::new(None),
            placement: std::sync::Mutex::new(None),
        })
    }

    /// Lock openings, closes and uploads so far: unchanged since a read of its bytes, none of the title's wrote it.
    pub(crate) fn events(&self) -> u64 {
        self.events.load(Relaxed)
    }

    /// Whether it left the registry (released, or let go as stale), even while an `Arc` of it is still held.
    pub(crate) fn gone(&self) -> bool {
        self.gone.load(Acquire)
    }

    /// It left the registry.
    pub(crate) fn mark_gone(&self) {
        self.gone.store(true, Release);
    }

    /// The generation of its bytes a first upload attempt reads (taken before the read): `events() + 1`, never 0 (the "never refused" value).
    pub(crate) fn lock_epoch(&self) -> u64 {
        self.events().saturating_add(1)
    }

    /// Its first upload, attempted at `attempt_epoch` ([`Object::lock_epoch`]), was refused: remembered until its next lock event, counted; an attempt older than a lock event since suppresses nothing.
    pub(crate) fn refuse_first(&self, attempt_epoch: u64) {
        self.first_refused.fetch_max(attempt_epoch, Release);
        FIRST_UPLOAD_REFUSED.hit();
    }

    /// Whether its first upload was refused since its last lock event.
    pub(crate) fn first_refused(&self) -> bool {
        self.first_refused.load(Acquire) == self.lock_epoch()
    }

    /// Whether it may have a placed arena (`crate::shadow::placed`): memory its creation allocated in the write-combined heap.
    pub(crate) fn placeable(&self) -> bool {
        self.heap == Heap::WcHeap && !self.borrowed
    }

    /// The lock over its placed arena (the field of the same name).
    pub(crate) fn placement(&self) -> std::sync::MutexGuard<'_, Option<std::sync::Weak<crate::shadow::Arena>>> {
        self.placement.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether it is in the class still.
    pub(crate) fn in_class(&self) -> bool {
        self.left.load(Relaxed) == 0
    }

    /// Whether a write lock on it is open now.
    pub(crate) fn lock_open(&self) -> bool {
        self.open.load(Relaxed) > 0
    }

    /// It leaves the class for `why` (the first reason only): counted, said
    /// once per reason and creation chain, and the change is told
    /// (`crate::descriptor::stage`): the next lookup gives its mirrored copy.
    pub(crate) fn leave(&self, why: Leave) {
        if self.left.compare_exchange(0, why as u8, Relaxed, Relaxed).is_err() {
            return;
        }
        add(LEFT + why as usize - 1, 1);
        crate::shadow::placed::left(self);
        crate::fixed::copies::left(self, self.start as u64, (self.start + self.len) as u64);
        crate::descriptor::stage::changed(self.start as u64, (self.start + self.len) as u64);
        #[cfg(feature = "diagnostics")]
        {
            check::census_let_go(self);
            static SAID: std::sync::Mutex<Vec<(u8, [u64; crate::writers::DEPTH])>> = std::sync::Mutex::new(Vec::new());
            let first = {
                let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                let key = (why as u8, self.chain);
                let first = !said.contains(&key);
                if first {
                    said.push(key);
                }
                first
            };
            if first {
                tracing::warn!(
                    address = format_args!("{:#x}", self.start),
                    size = self.len,
                    bind = format_args!("{:#x}", self.bind),
                    mem_flags = format_args!("{:#x}", self.mem_flags),
                    heap = ?self.heap,
                    used = self.used.load(Relaxed),
                    created_by = crate::writers::chain_text(&self.chain),
                    "buffer objects: an object left the class ({}), mirrored from now on (said once per reason and \
                     creation chain; counted)",
                    LEAVE_WORDS[why as usize - 1]
                );
            }
        }
    }

    /// Diagnostics: why it left the class, in words (`None`: in it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn left_words(&self) -> Option<&'static str> {
        let why = self.left.load(Relaxed);
        (why != 0).then(|| LEAVE_WORDS[why as usize - 1])
    }

    /// Diagnostics: the title's frames above its creation.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn chain(&self) -> [u64; crate::writers::DEPTH] {
        self.chain
    }

    /// Its copy is made: the first use.
    pub(crate) fn first_use(&self) {
        self.used.store(true, Relaxed);
    }

    /// Whether its memory is write-watched and its copy follows the watch's pages (false until the first upload said so).
    pub(crate) fn watched(&self) -> bool {
        (self.watch.load(SeqCst) & WATCH_MASK) == WATCH_YES
    }

    /// The first upload (or a later asking) found its memory write-watched or not; an unwatched object is uploaded at each close of a write lock (counted).
    pub(crate) fn set_watched(&self, watched: bool) {
        let now = if watched { WATCH_YES } else { WATCH_NO };
        let prev = self.watch.fetch_update(SeqCst, SeqCst, |v| Some((v & !WATCH_MASK) | now)).unwrap();
        if (prev & WATCH_MASK) != now && !watched {
            add(UNWATCHED, 1);
        }
    }

    /// How many write-lock closes have delegated their upload to the dirty scan so far ([`Object::delegate_close`]).
    pub(crate) fn delegated_closes(&self) -> u64 {
        self.watch.load(SeqCst) >> WATCH_SHIFT
    }

    /// A write-lock close checks whether this object is watched and, if so, atomically records the delegation in the same word so an unwatching scan ([`Object::unwatch`]) never misses it; returns `true` when delegated.
    pub(crate) fn delegate_close(&self) -> bool {
        let mut delegated = false;
        let _ = self.watch.fetch_update(SeqCst, SeqCst, |v| {
            if (v & WATCH_MASK) == WATCH_YES {
                delegated = true;
                Some(v.wrapping_add(CLOSE_STEP))
            } else {
                delegated = false;
                None
            }
        });
        delegated
    }

    /// Disables the write watch and atomically returns the exact [`Object::delegated_closes`] count as of the transition, so every close either uploaded itself or is reflected in the returned count.
    pub(crate) fn unwatch(&self) -> u64 {
        let prev = self.watch.fetch_update(SeqCst, SeqCst, |v| Some((v & !WATCH_MASK) | WATCH_NO)).unwrap();
        if (prev & WATCH_MASK) != WATCH_NO {
            add(UNWATCHED, 1);
        }
        prev >> WATCH_SHIFT
    }

    /// A list declares shader writes of `bytes` bytes to its copy: they stay in the uploaded copy and reach neither title memory nor the mirrored copy made after the leave. Counted, and said once per object in every build.
    pub(crate) fn stranded(&self, bytes: u64) {
        add(STRANDED, 1);
        add(STRANDED_BYTES, bytes);
        if !self.stranded_said.swap(true, Relaxed) {
            tracing::error!(
                address = format_args!("{:#x}", self.start),
                size = self.len,
                bytes,
                "buffer objects: shaders write the uploaded copy of an object, and what they write is not put back                  into title memory (said once per object; counted)"
            );
        }
    }
}

/// [`Object::watch`] bit layout: bits 0..2 hold state, bits 2..64 hold delegated close count.
const WATCH_UNKNOWN: u64 = 0;
const WATCH_YES: u64 = 1;
const WATCH_NO: u64 = 2;
const WATCH_MASK: u64 = 3;
const WATCH_SHIFT: u32 = 2;
const CLOSE_STEP: u64 = 1 << WATCH_SHIFT;

/// The pages of `written` (`crate::watch::writes`: last write by page number, in page order) the copy has not taken since: `copied` is the copy's asking per page from page `base`, 0 never; each page found is marked taken at `now` and added to `runs` as `[first, end)` page runs of contiguous dirty pages; returns how many pages.
pub(crate) fn mark_dirty(
    copied: &mut [u64],
    base: usize,
    written: &[(usize, u64)],
    now: u64,
    runs: &mut Vec<(usize, usize)>,
) -> usize {
    let mut dirty = 0;
    for &(page, asking) in written {
        let Some(taken) = page.checked_sub(base).and_then(|i| copied.get_mut(i)) else {
            continue;
        };
        if *taken == 0 || asking > *taken {
            *taken = now;
            dirty += 1;
            match runs.last_mut() {
                Some(run) if run.1 == page => run.1 = page + 1,
                _ => runs.push((page, page + 1)),
            }
        }
    }
    dirty
}

static FIRST_UPLOAD_REFUSED: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.bufobj", "first_upload_refused")
    .what("first uploads of a buffer object refused until its next lock event");

/// The objects by start; they do not overlap.
static OBJECTS: RwLock<BTreeMap<usize, Arc<Object>>> = RwLock::new(BTreeMap::new());
/// Whether any object was registered (asked first by the hot paths).
static ANY: AtomicBool = AtomicBool::new(false);

fn objects() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, Arc<Object>>> {
    OBJECTS.read().unwrap_or_else(|e| e.into_inner())
}

fn objects_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, Arc<Object>>> {
    OBJECTS.write().unwrap_or_else(|e| e.into_inner())
}

/// Whether any object was registered.
#[inline]
pub(crate) fn any() -> bool {
    ANY.load(Relaxed)
}

/// Another title buffer is registered over `[start, start + len)`, which
/// an object of the class's entry covers: two entries answer for its bytes
/// (counted, must be 0; said once).
pub(crate) fn registered_over(start: usize, len: usize) {
    if EVER[OVERLAID].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            len,
            "buffer objects: another buffer was registered over an object of the class, whose copy is not its own \
             (said once; counted)"
        );
    }
}

/// The objects of `map` sharing a byte with `[at, end)`.
fn meeting(map: &BTreeMap<usize, Arc<Object>>, at: usize, end: usize) -> impl Iterator<Item = &Arc<Object>> {
    map.range(..end).rev().take_while(move |(_, o)| o.start + o.len > at).map(|(_, o)| o)
}

/// The class's rule for a creation that allocated `[start, start + len)`
/// with these bind flags and mem_flags: the heap it lies in, or why it is
/// left out.
pub(crate) fn decide(bind: u16, mem_flags: u16, start: usize, len: usize) -> Result<Heap, Out> {
    if bind & 0x80 != 0 || bind == 0x104 || bind == 0x108 {
        return Err(Out::GpuWrite);
    }
    if (mem_flags >> 3) & 2 != 0 {
        return Err(Out::Readback);
    }
    if crate::regions::in_wc_heap(start, len) {
        Ok(Heap::WcHeap)
    } else if crate::regions::in_coherent(start, len) {
        Ok(Heap::Coherent)
    } else {
        Err(Out::Elsewhere)
    }
}

/// A candidate of the class was left out for `why` (counted).
pub(crate) fn left_out(why: Out) {
    add(OUT + why as usize, 1);
}

/// The title's creation of `object` returned true: it is in the registry
/// from now on, in place of any other object over its bytes (one whose
/// release was not seen: counted, must be 0), which are returned for the
/// caller to let their entries go. The check takes its first hash.
pub(crate) fn created(object: &Arc<Object>) -> Vec<Arc<Object>> {
    let stale: Vec<Arc<Object>> = {
        let mut map = objects_mut();
        let over: Vec<usize> = meeting(&map, object.start, object.start + object.len)
            .filter(|o| !Arc::ptr_eq(o, object))
            .map(|o| o.start)
            .collect();
        let stale: Vec<Arc<Object>> = over.into_iter().filter_map(|s| map.remove(&s)).collect();
        stale.iter().for_each(|o| o.mark_gone());
        map.insert(object.start, object.clone());
        ANY.store(true, Relaxed);
        stale
    };
    add(CREATED + object.heap as usize, 1);
    add(CREATED_BYTES + object.heap as usize, object.len as u64);
    add(if object.by_api { BY_API } else { AT_RETURN }, 1);
    add(STALE, stale.len() as u64);
    // (An object used inside its creation keeps the hash of what went up.)
    #[cfg(feature = "diagnostics")]
    {
        if !object.used.load(Relaxed) {
            check::now(object);
        }
        check::census_created(object);
        stale.iter().for_each(|o| check::census_let_go(o));
    }
    stale
}

/// Another creation that allocated `[start, start + len)` and is not of the
/// class: objects still registered over it (releases not seen) are taken
/// out (counted with [`created`]'s) and returned.
pub(crate) fn allocated_over(start: usize, len: usize) -> Vec<Arc<Object>> {
    if !ANY.load(Relaxed) || len == 0 {
        return Vec::new();
    }
    let mut map = objects_mut();
    let over: Vec<usize> = meeting(&map, start, start + len).map(|o| o.start).collect();
    let stale: Vec<Arc<Object>> = over.into_iter().filter_map(|s| map.remove(&s)).collect();
    stale.iter().for_each(|o| o.mark_gone());
    drop(map);
    add(STALE, stale.len() as u64);
    #[cfg(feature = "diagnostics")]
    stale.iter().for_each(|o| check::census_let_go(o));
    stale
}

/// Whether a registered object, in the class or not, shares a byte with
/// `[start, start + len)`.
pub(crate) fn meets(start: usize, len: usize) -> bool {
    ANY.load(Relaxed) && meeting(&objects(), start, start.saturating_add(len.max(1))).next().is_some()
}

/// The title's creation of `object` on borrowed memory returned true: it is
/// in the registry from now on, unless another object holds a byte of its
/// memory (false: nothing is let go, the memory has a live owner). The
/// check takes its first hash.
pub(crate) fn created_borrowed(object: &Arc<Object>) -> bool {
    {
        let mut map = objects_mut();
        if meeting(&map, object.start, object.start + object.len).next().is_some() {
            return false;
        }
        map.insert(object.start, object.clone());
        ANY.store(true, Relaxed);
    }
    add(BORROWED_IN + object.heap as usize, 1);
    add(BORROWED_IN_BYTES + object.heap as usize, object.len as u64);
    #[cfg(feature = "diagnostics")]
    {
        check::now(object);
        check::census_created(object);
    }
    true
}

/// A creation on borrowed memory in the two heaps was left out for `why`
/// (counted).
pub(crate) fn borrowed_out(why: Out) {
    add(BORROWED_OUT + why as usize, 1);
}

/// Whether an object stands at `start` for its release to take out: [`released`], or `borrowed`, [`released_borrowed`].
pub(crate) fn stands(start: usize, borrowed: bool) -> bool {
    ANY.load(Relaxed) && objects().get(&start).is_some_and(|o| o.borrowed == borrowed)
}

/// The release of the object at `start` (`gbuf_release_parts`, memory the
/// buffer owned): out of the registry (returned). An object on borrowed
/// memory there stays (its own release is [`released_borrowed`]).
pub(crate) fn released(start: usize) -> Option<Arc<Object>> {
    if !ANY.load(Relaxed) {
        return None;
    }
    let mut map = objects_mut();
    if map.get(&start).is_none_or(|o| o.borrowed) {
        return None;
    }
    let gone = map.remove(&start)?;
    gone.mark_gone();
    drop(map);
    add(RELEASED, 1);
    #[cfg(feature = "diagnostics")]
    check::census_let_go(&gone);
    Some(gone)
}

/// The release of a buffer on borrowed memory at `start` (`gbuf_release`):
/// the object on borrowed memory there, if any, out of the registry
/// (returned).
pub(crate) fn released_borrowed(start: usize) -> Option<Arc<Object>> {
    if !ANY.load(Relaxed) {
        return None;
    }
    let mut map = objects_mut();
    if !map.get(&start).is_some_and(|o| o.borrowed) {
        return None;
    }
    let gone = map.remove(&start)?;
    gone.mark_gone();
    drop(map);
    add(BORROWED_RELEASED, 1);
    #[cfg(feature = "diagnostics")]
    check::census_let_go(&gone);
    Some(gone)
}

/// The object at `start`, in the class or not.
pub(crate) fn at(start: usize) -> Option<Arc<Object>> {
    if !ANY.load(Relaxed) {
        return None;
    }
    objects().get(&start).cloned()
}

/// The object holding `address`, in the class or not.
pub(crate) fn holding(address: usize) -> Option<Arc<Object>> {
    if !ANY.load(Relaxed) {
        return None;
    }
    let map = objects();
    map.range(..=address).next_back().map(|(_, o)| o).filter(|o| address < o.start + o.len).cloned()
}

/// Whether all of `[at, at + len)` lies in one object of the class.
pub(crate) fn in_one(at: usize, len: usize) -> bool {
    holding(at).is_some_and(|o| o.in_class() && at + len.max(1) <= o.start + o.len)
}

/// The objects of the class sharing a byte with `[at, at + len)` leave it
/// for `why`.
pub(crate) fn leave_over(at: usize, len: usize, why: Leave) {
    if !ANY.load(Relaxed) || len == 0 {
        return;
    }
    let hit: Vec<Arc<Object>> =
        meeting(&objects(), at, at.saturating_add(len)).filter(|o| o.in_class()).cloned().collect();
    for o in hit {
        o.leave(why);
    }
}

/// The layer is about to write title memory `[at, at + len)` (a copy-back,
/// a title copy carried out in title memory): the objects of the class
/// there leave it.
#[inline]
pub(crate) fn layer_writes(at: usize, len: usize) {
    if ANY.load(Relaxed) {
        leave_over(at, len, Leave::LayerWrite);
    }
}

/// A list of the title's names `[at, at + len)` as a copy's destination,
/// or a bottom-of-pipe write lands there: the objects of the class there
/// leave it before the copy is recorded, so the copy finds their mirrored
/// copies.
#[inline]
pub(crate) fn destination(at: usize, len: usize) {
    if ANY.load(Relaxed) {
        leave_over(at, len, Leave::CopyDest);
    }
}

/// Write locks opened on objects so far, counted after the object's own
/// count ([`opened`]).
static OPENED: AtomicU64 = AtomicU64::new(0);

/// A write lock (any mode but read) was opened on `object` (`tex_lock`
/// returned true).
pub(crate) fn lock_opened(object: &Object) {
    object.open.fetch_add(1, Relaxed);
    OPENED.fetch_add(1, std::sync::atomic::Ordering::Release);
    object.events.fetch_add(1, Relaxed);
    add(LOCKS, 1);
    #[cfg(feature = "diagnostics")]
    check::census_lock_opened(object);
    crate::shadow::placed::lock_opened(object);
}

/// Write locks opened on objects so far. Read before an object's
/// [`Object::lock_open`]: that shows every lock this count includes. While
/// it stands, no lock on any object opened, so one open now was open since
/// the count was read: a list's ask of an object's copy since then saw it
/// open and noted the use (`crate::host::HostList::note_open_use`). This
/// is how a table's entry of an object's copy is asked once per list and
/// again only after a lock opens (`crate::draw`'s `Seen`).
pub(crate) fn opened() -> u64 {
    OPENED.load(std::sync::atomic::Ordering::Acquire)
}

/// A write lock on `object` closes (`tex_unlock` at entry): whether one
/// was seen open.
pub(crate) fn lock_closing(object: &Object) -> bool {
    let seen = object.open.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_ok();
    object.events.fetch_add(1, Relaxed);
    if !seen {
        add(CLOSES_UNSEEN, 1);
    }
    crate::shadow::placed::lock_closing(object);
    seen
}

/// What a close of a write lock did with the object's bytes.
#[derive(Clone, Copy)]
pub(crate) enum Closed {
    /// They went up to its copy.
    Sent,
    /// Nothing went up: its memory is write-watched (the pages written before the close go up with the next submission), or its placed arena is its title memory (`crate::shadow::placed`).
    Ordered,
    /// No copy yet: its first use reads title memory.
    BeforeUse,
}

/// A close of a write lock on `object` was handled.
pub(crate) fn closed(object: &Object, how: Closed) {
    match how {
        Closed::Sent => {}
        Closed::Ordered => add(CLOSES_ORDERED, 1),
        Closed::BeforeUse => {
            add(CLOSES_BEFORE_USE, 1);
            #[cfg(feature = "diagnostics")]
            check::now(object);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = object;
}

/// Why an object's bytes went up.
#[derive(Clone, Copy)]
pub(crate) enum Sent {
    /// Its first use.
    First,
    /// A write lock closed.
    Close,
    /// The write watch found pages of it written since its copy took them.
    Dirty,
}

/// `len` bytes of `object`, read from title memory now, go up to its copy for `why` (counted); diagnostics builds' check takes the hash of the whole object's bytes read with them, `whole`.
pub(crate) fn sent(object: &Object, why: Sent, len: u64, #[cfg(feature = "diagnostics")] whole: &[u8]) {
    let (n, b) = match why {
        Sent::First => (FIRST_USES, FIRST_BYTES),
        Sent::Close => (CLOSES, CLOSE_BYTES),
        Sent::Dirty => (DIRTY_SENDS, DIRTY_BYTES),
    };
    add(n, 1);
    add(b, len);
    #[cfg(feature = "diagnostics")]
    {
        check::sent(object, whole);
        check::census_sent(object, why);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = object;
}

/// An upload of `object` at a submission is an event of its bytes (the
/// check's generation moves with it).
pub(crate) fn lock_event(object: &Object) {
    object.events.fetch_add(1, Relaxed);
}

/// An object's bytes went up at the submission of a list that used it
/// under an open write lock (counted).
pub(crate) fn sent_at_submission(bytes: u64) {
    add(AT_SUBMIT, 1);
    add(AT_SUBMIT_BYTES, bytes);
}

/// An upload of an object's bytes found no upload memory (counted).
pub(crate) fn no_upload() {
    add(NO_UPLOAD, 1);
}

/// An upload arena was made (`crate::shadow`'s upload memory), or an
/// upload over an arena's piece got a buffer of its own (counted).
pub(crate) fn upload_memory(arena: bool, bytes: u64) {
    if arena {
        add(ARENAS, 1);
        add(ARENA_BYTES, bytes);
    } else {
        add(OWN_UPLOADS, 1);
        add(OWN_UPLOAD_BYTES, bytes);
    }
}

// ----- Counts -----

const CREATED: usize = 0;
const CREATED_BYTES: usize = CREATED + 2;
const BY_API: usize = CREATED_BYTES + 2;
const AT_RETURN: usize = BY_API + 1;
const OUT: usize = AT_RETURN + 1;
const RELEASED: usize = OUT + OUTS;
const STALE: usize = RELEASED + 1;
const FIRST_USES: usize = STALE + 1;
const FIRST_BYTES: usize = FIRST_USES + 1;
const CLOSES: usize = FIRST_BYTES + 1;
const CLOSE_BYTES: usize = CLOSES + 1;
const CLOSES_BEFORE_USE: usize = CLOSE_BYTES + 1;
const CLOSES_UNSEEN: usize = CLOSES_BEFORE_USE + 1;
const LOCKS: usize = CLOSES_UNSEEN + 1;
const LEFT: usize = LOCKS + 1;
const USES_OPEN: usize = LEFT + LEAVES;
const SUBMITTED_OPEN: usize = USES_OPEN + 1;
/// By [`Miss`] ([`MISSES`]).
const MISS: usize = SUBMITTED_OPEN + 1;
const NO_UPLOAD: usize = MISS + MISSES;
const ARENAS: usize = NO_UPLOAD + 1;
const ARENA_BYTES: usize = ARENAS + 1;
const OWN_UPLOADS: usize = ARENA_BYTES + 1;
const OWN_UPLOAD_BYTES: usize = OWN_UPLOADS + 1;
const CHECKS: usize = OWN_UPLOAD_BYTES + 1;
const CHECK_BYTES: usize = CHECKS + 1;
const CHANGED: usize = CHECK_BYTES + 1;
const UNREADABLE: usize = CHANGED + 1;
const OVERLAID: usize = UNREADABLE + 1;
const AT_SUBMIT: usize = OVERLAID + 1;
const AT_SUBMIT_BYTES: usize = AT_SUBMIT + 1;
/// Creations on borrowed memory in the two heaps: in the class by heap
/// (count, bytes), left out by [`Out`], objects of them released.
const BORROWED_IN: usize = AT_SUBMIT_BYTES + 1;
const BORROWED_IN_BYTES: usize = BORROWED_IN + 2;
const BORROWED_OUT: usize = BORROWED_IN_BYTES + 2;
const BORROWED_RELEASED: usize = BORROWED_OUT + OUTS;
/// Uploads the write watch asked for (count, bytes), objects found unwatched, closes that were ordering points only, shader writes to an uploaded copy (count, bytes).
const DIRTY_SENDS: usize = BORROWED_RELEASED + 1;
const DIRTY_BYTES: usize = DIRTY_SENDS + 1;
const UNWATCHED: usize = DIRTY_BYTES + 1;
const CLOSES_ORDERED: usize = UNWATCHED + 1;
const STRANDED: usize = CLOSES_ORDERED + 1;
const STRANDED_BYTES: usize = STRANDED + 1;
const N: usize = STRANDED_BYTES + 1;

/// Since the start.
static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

#[inline]
fn add(what: usize, n: u64) {
    EVER[what].fetch_add(n, Relaxed);
}

// ----- The miss count -----

/// What an address the miss count found is.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[derive(Clone, Copy)]
#[repr(u8)]
pub(crate) enum Miss {
    /// Begun inside a registered buffer and ending beyond it.
    Crossing = 0,
    /// Nothing known.
    Unknown = 1,
}

const MISSES: usize = 2;

#[cfg(feature = "diagnostics")]
const MISS_WORDS: [&str; MISSES] = ["begun inside a registered buffer and ending beyond it", "nothing known"];

/// The misses since the start by who asked and what the address was.
#[cfg(feature = "diagnostics")]
static MISSED: std::sync::Mutex<Vec<(&'static std::panic::Location<'static>, [u64; MISSES])>> =
    std::sync::Mutex::new(Vec::new());

/// Whether `[address, address + len)` is an ask the miss count takes: the
/// address in one of the two heaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn counts_miss(address: usize) -> bool {
    crate::regions::in_wc_heap(address, 0) || crate::regions::in_coherent(address, 0)
}

/// An ask for `[address, address + len)` made at `who` found no registered
/// object; `what` the address is. Counted; the first of each pair said
/// with its address.
#[cfg(feature = "diagnostics")]
pub(crate) fn missed(address: usize, len: usize, who: &'static std::panic::Location<'static>, what: Miss) {
    add(MISS + what as usize, 1);
    seen::missed(address, address.saturating_add(len.max(1)));
    let first = {
        let mut by = MISSED.lock().unwrap_or_else(|e| e.into_inner());
        match by.iter_mut().find(|e| std::ptr::eq(e.0, who)) {
            Some(e) => {
                e.1[what as usize] += 1;
                e.1[what as usize] == 1
            }
            None => {
                let mut n = [0; MISSES];
                n[what as usize] = 1;
                by.push((who, n));
                true
            }
        }
    };
    if first {
        tracing::debug!(
            address = format_args!("{address:#x}"),
            len,
            asked_at = %who,
            reservation = crate::regions::describe(crate::regions::base_of(address)),
            "buffer objects: an ask in the two heaps found no registered object ({}; said once per asker and kind; \
             counted)",
            MISS_WORDS[what as usize]
        );
    }
}

// ----- The open-lock count -----

/// The objects used under an open lock, by start: (bytes, bind, lists that
/// used it recorded while a write lock on it was open, of them submitted
/// with it still open, its creation chain).
#[cfg(feature = "diagnostics")]
static OPEN_USES: std::sync::Mutex<BTreeMap<usize, (usize, u16, u64, u64, [u64; crate::writers::DEPTH])>> =
    std::sync::Mutex::new(BTreeMap::new());

/// A list used `object` while a write lock on it was open (once per list
/// and object: `crate::host::HostList::note_open_use`).
#[cfg(feature = "diagnostics")]
pub(crate) fn used_open(object: &Object) {
    add(USES_OPEN, 1);
    let mut map = OPEN_USES.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.entry(object.start).or_insert((object.len, object.bind, 0, 0, object.chain));
    e.2 += 1;
}

/// A list that used `objects` under open locks is being submitted: those
/// whose lock is open still are counted (must be 0).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitting(objects: Vec<Arc<Object>>) {
    for o in objects.iter().filter(|o| o.lock_open() && o.in_class()) {
        add(SUBMITTED_OPEN, 1);
        let first = {
            let mut map = OPEN_USES.lock().unwrap_or_else(|e| e.into_inner());
            let e = map.entry(o.start).or_insert((o.len, o.bind, 0, 0, o.chain));
            e.3 += 1;
            e.3 == 1
        };
        if first {
            tracing::debug!(
                address = format_args!("{:#x}", o.start),
                size = o.len,
                bind = format_args!("{:#x}", o.bind),
                created_by = crate::writers::chain_text(&o.chain),
                "buffer objects: a list that uses an object was submitted while a write lock on it was open (said once \
                 per object; counted)"
            );
        }
    }
}

// ----- The check -----

/// Diagnostics builds: whether each object's title bytes change only at its events: each is hashed at its
/// creation, its uploads and the closes before its first use, and up to 16 MiB a frame hashed again where no
/// write lock is open; a difference is a write with no event.
#[cfg(feature = "diagnostics")]
pub(crate) mod check;

// ----- The report -----

/// The frame lines (diagnostics; `crate::wcheap::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    use std::sync::Mutex;
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let d: [u64; N] = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = std::array::from_fn(|i| ever[i] - last[i]);
        *last = ever;
        d
    };
    let per = |i: usize| d[i] as f64 / frames;
    let mb = |i: usize| d[i] as f64 / 1e6 / frames;
    let (alive, alive_bytes, left, left_bytes, used) = {
        let map = objects();
        let mut v = (0u64, 0u64, 0u64, 0u64, 0u64);
        for o in map.values() {
            if o.in_class() {
                v.0 += 1;
                v.1 += o.len as u64;
                v.4 += u64::from(o.used.load(Relaxed));
            } else {
                v.2 += 1;
                v.3 += o.len as u64;
            }
        }
        v
    };
    let [copies, copy_bytes] = crate::shadow::uploaded_copies();
    tracing::debug!(
        "  buffer objects: now {alive} in the class ({:.1} MB), {used} of them used, {copies} \
         copies holding {:.1} MB of the card's memory (each on 64 KiB); {left} registered that left the class ({:.1} \
         MB); per frame created in the write-combined heap {:.1} ({:.2} MB), in the coherent heap {:.1} ({:.2} MB); \
         registered by the API's creation {:.1}, at the creation's return {:.1}; candidates left out: a GPU-write bind \
         {:.1}, the readback mark {:.1}, memory elsewhere {:.1}, readback objects (the GPU's) {:.1}; released {:.1}; since \
         the start {} objects let go at a creation over them (release not seen; expected 0), {} other buffers registered over an object (expected 0)",
        alive_bytes as f64 / 1e6,
        copy_bytes as f64 / 1e6,
        left_bytes as f64 / 1e6,
        per(CREATED + Heap::WcHeap as usize),
        mb(CREATED_BYTES + Heap::WcHeap as usize),
        per(CREATED + Heap::Coherent as usize),
        mb(CREATED_BYTES + Heap::Coherent as usize),
        per(BY_API),
        per(AT_RETURN),
        per(OUT + Out::GpuWrite as usize),
        per(OUT + Out::Readback as usize),
        per(OUT + Out::Elsewhere as usize),
        per(OUT + Out::ReadbackObject as usize),
        per(RELEASED),
        ever[STALE],
        ever[OVERLAID],
    );
    let (borrowed, borrowed_bytes) = {
        let map = objects();
        map.values().filter(|o| o.borrowed).fold((0u64, 0u64), |(n, b), o| (n + 1, b + o.len as u64))
    };
    let outs: Vec<String> = (0..OUTS)
        .map(|i| format!("{} {:.2} ({} since the start)", OUT_WORDS[i], per(BORROWED_OUT + i), ever[BORROWED_OUT + i]))
        .collect();
    tracing::debug!(
        "  buffer objects on borrowed memory (a creation's memory field set by its caller, in the two heaps): now \
         {borrowed} registered ({:.3} MB); per frame in the class in the write-combined heap {:.2} ({:.3} MB), in the \
         coherent heap {:.2} ({:.3} MB), since the start {}; left out: {}; released {:.2} ({} since the start)",
        borrowed_bytes as f64 / 1e6,
        per(BORROWED_IN + Heap::WcHeap as usize),
        mb(BORROWED_IN_BYTES + Heap::WcHeap as usize),
        per(BORROWED_IN + Heap::Coherent as usize),
        mb(BORROWED_IN_BYTES + Heap::Coherent as usize),
        ever[BORROWED_IN] + ever[BORROWED_IN + 1],
        outs.join(", "),
        per(BORROWED_RELEASED),
        ever[BORROWED_RELEASED],
    );
    tracing::debug!(
        "  buffer objects per frame, uploads from title memory: first uses {:.1} ({:.2} MB), at a write lock's close \
         {:.1} ({:.2} MB); closes before the first use (nothing sent) {:.1}; write locks opened {:.1}, closes with no \
         lock seen open {:.1}; uploads with no upload memory {:.1}; upload arenas made {:.2} ({:.2} MB), uploads with \
         a buffer of their own {:.2} ({:.2} MB); since the start {} first uses, {} closes sent up; sent at the \
         submission of a list that used the object under an open lock {:.1} ({:.2} MB)",
        per(FIRST_USES),
        mb(FIRST_BYTES),
        per(CLOSES),
        mb(CLOSE_BYTES),
        per(CLOSES_BEFORE_USE),
        per(LOCKS),
        per(CLOSES_UNSEEN),
        per(NO_UPLOAD),
        per(ARENAS),
        mb(ARENA_BYTES),
        per(OWN_UPLOADS),
        mb(OWN_UPLOAD_BYTES),
        ever[FIRST_USES],
        ever[CLOSES],
        per(AT_SUBMIT),
        mb(AT_SUBMIT_BYTES),
    );
    tracing::debug!(
        "  buffer objects per frame, the write watch: uploads of pages written since the copy took them {:.2} ({:.2} \
         MB), closes that were ordering points only {:.1}; since the start {} objects found unwatched (closed \
         with an upload), {} shader writes to an uploaded copy stranded ({} bytes; expected 0)",
        per(DIRTY_SENDS),
        mb(DIRTY_BYTES),
        per(CLOSES_ORDERED),
        ever[UNWATCHED],
        ever[STRANDED],
        ever[STRANDED_BYTES],
    );
    let leaves: Vec<String> = (0..LEAVES)
        .map(|i| format!("{} {:.2} ({} since the start)", LEAVE_WORDS[i], per(LEFT + i), ever[LEFT + i]))
        .collect();
    tracing::debug!(
        "  buffer objects that left the class, per frame by reason (expected 0): {}",
        leaves.join(", "),
    );
    let misses: Vec<String> = (0..MISSES)
        .map(|i| format!("{} {:.1} ({} since the start)", MISS_WORDS[i], per(MISS + i), ever[MISS + i]))
        .collect();
    let by: Vec<String> = {
        let missed = MISSED.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows: Vec<(&'static std::panic::Location<'static>, [u64; MISSES])> = missed.clone();
        rows.sort_by_key(|r| std::cmp::Reverse(r.1.iter().sum::<u64>()));
        rows.iter()
            .take(12)
            .map(|(at, n)| format!("{at} {}/{}", n[0], n[1]))
            .collect()
    };
    tracing::debug!(
        "  buffer objects, the miss count (asks in the two heaps that found no registered object) per frame: {}; by who \
         asked since the start (crossing/unknown): {}",
        misses.join(", "),
        if by.is_empty() { "none".to_owned() } else { by.join(", ") },
    );
    seen::report();
    let objects: Vec<String> = {
        let map = OPEN_USES.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows: Vec<(usize, &(usize, u16, u64, u64, [u64; crate::writers::DEPTH]))> =
            map.iter().map(|(&s, v)| (s, v)).collect();
        rows.sort_by_key(|r| std::cmp::Reverse((r.1.3, r.1.2)));
        rows.iter()
            .take(10)
            .map(|(s, v)| {
                format!(
                    "{s:#x} {} bytes bind {:#x}: {} lists, {} submitted open, created by {}",
                    v.0,
                    v.1,
                    v.2,
                    v.3,
                    crate::writers::chain_text(&v.4)
                )
            })
            .collect()
    };
    tracing::debug!(
        "  buffer objects, the open-lock count: lists recorded using an object while a write lock on it was open, per \
         frame {:.2}, since the start {}; of them submitted with it still open since the start {} (their objects go up at that submission); by \
         object: {}",
        per(USES_OPEN),
        ever[USES_OPEN],
        ever[SUBMITTED_OPEN],
        if objects.is_empty() { "none".to_owned() } else { objects.join("; ") },
    );
    rings::report();
    tracing::debug!(
        "  buffer objects checked per frame: {:.0} objects hashed again ({:.1} MB \
         read for hashes in all); since the start {} objects whose title bytes changed with no event (expected 0), \
         {} hashes not taken (bytes not readable)",
        per(CHECKS),
        mb(CHECK_BYTES),
        ever[CHANGED],
        ever[UNREADABLE],
    );
    check::census_report(frames);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_is_dirty_when_written_after_the_copy_took_it_or_never_taken() {
        let mut copied = [5, 5, 0, 5];
        let mut runs = Vec::new();
        let dirty = mark_dirty(&mut copied, 10, &[(10, 5), (11, 6), (12, 1), (13, 4), (9, 9), (20, 9)], 7, &mut runs);
        assert_eq!(dirty, 2);
        assert_eq!(copied, [5, 7, 7, 5], "a page outside the copy is ignored");
        assert_eq!(runs, [(11, 13)], "contiguous dirty pages are one run");
        runs.clear();
        assert_eq!(mark_dirty(&mut copied, 10, &[(11, 7)], 8, &mut runs), 0);
        assert!(runs.is_empty());
    }

    #[test]
    fn dirty_pages_apart_are_runs_of_their_own() {
        let mut copied = [1; 6];
        let mut runs = Vec::new();
        let dirty = mark_dirty(&mut copied, 0, &[(0, 2), (1, 1), (2, 2), (3, 2), (5, 2)], 3, &mut runs);
        assert_eq!(dirty, 4);
        assert_eq!(runs, [(0, 1), (2, 4), (5, 6)], "a clean page splits the runs");
    }

    #[test]
    fn an_unwatched_object_is_counted_once_and_a_new_object_is_not_watched() {
        let object = Object::new(0x1000, 0x100, 0, 0, Heap::WcHeap, true, false);
        assert!(!object.watched());
        let before = EVER[UNWATCHED].load(Relaxed);
        object.set_watched(false);
        object.set_watched(false);
        assert_eq!(EVER[UNWATCHED].load(Relaxed), before + 1);
        object.set_watched(true);
        assert!(object.watched());
    }

    #[test]
    fn shader_writes_to_an_uploaded_copy_are_counted_as_stranded() {
        let object = Object::new(0x2000, 0x100, 0, 0, Heap::Coherent, true, false);
        let (n, bytes) = (EVER[STRANDED].load(Relaxed), EVER[STRANDED_BYTES].load(Relaxed));
        object.stranded(64);
        object.stranded(32);
        assert_eq!(EVER[STRANDED].load(Relaxed), n + 2);
        assert_eq!(EVER[STRANDED_BYTES].load(Relaxed), bytes + 96);
    }

    #[test]
    fn a_close_that_was_an_ordering_point_is_counted() {
        let object = Object::new(0x3000, 0x100, 0, 0, Heap::WcHeap, true, false);
        let before = EVER[CLOSES_ORDERED].load(Relaxed);
        closed(&object, Closed::Ordered);
        assert_eq!(EVER[CLOSES_ORDERED].load(Relaxed), before + 1);
    }

    #[test]
    fn released_and_stale_objects_are_marked_gone() {
        let fresh = Object::new(0x7000_0000, 0x100, 0, 0, Heap::WcHeap, true, false);
        assert!(!fresh.gone());
        created(&fresh);
        assert!(!fresh.gone(), "a registered object is not gone");
        let held = released(0x7000_0000).expect("owned object released");
        assert!(Arc::ptr_eq(&held, &fresh) && fresh.gone(), "released marks the object while an Arc is held");

        let borrowed = Object::new(0x7010_0000, 0x100, 0, 0, Heap::Coherent, false, true);
        assert!(created_borrowed(&borrowed));
        assert!(!borrowed.gone());
        let held = released_borrowed(0x7010_0000).expect("borrowed object released");
        assert!(Arc::ptr_eq(&held, &borrowed) && borrowed.gone(), "released_borrowed marks the object");

        let old = Object::new(0x7020_0000, 0x100, 0, 0, Heap::WcHeap, true, false);
        created(&old);
        let newer = Object::new(0x7020_0000, 0x100, 0, 0, Heap::WcHeap, true, false);
        let stale = created(&newer);
        assert!(stale.iter().any(|o| Arc::ptr_eq(o, &old)) && old.gone(), "created marks the evicted object");
        assert!(!newer.gone());
        released(0x7020_0000);

        let over = Object::new(0x7030_0000, 0x100, 0, 0, Heap::WcHeap, true, false);
        created(&over);
        let stale = allocated_over(0x7030_0000, 0x100);
        assert!(stale.iter().any(|o| Arc::ptr_eq(o, &over)) && over.gone(), "allocated_over marks the evicted object");
    }

    #[test]
    fn first_refusal_lasts_until_the_next_lock_event() {
        let object = Object::new(0x7040_0000, 0x100, 0, 0, Heap::WcHeap, true, false);
        assert!(!object.first_refused(), "a fresh object was never refused");
        let before = FIRST_UPLOAD_REFUSED.get();
        object.refuse_first(object.lock_epoch());
        assert!(object.first_refused());
        assert!(FIRST_UPLOAD_REFUSED.get() > before);
        assert!(object.first_refused(), "asking does not clear it");
        lock_event(&object);
        assert!(!object.first_refused(), "the next lock event ends it");
    }

    #[test]
    fn stale_attempt_refusal_does_not_suppress_newer_lock_generation() {
        let object = Object::new(0x7041_0000, 0x100, 0, 0, Heap::WcHeap, true, false);
        let attempt = object.lock_epoch();
        lock_event(&object);
        object.refuse_first(attempt);
        assert!(!object.first_refused(), "a refusal of the older generation leaves the newer one free");
        let newer = object.lock_epoch();
        object.refuse_first(newer);
        assert!(object.first_refused());
        object.refuse_first(attempt);
        assert!(object.first_refused(), "a late stale refusal never rolls the newer one back");
    }
}
