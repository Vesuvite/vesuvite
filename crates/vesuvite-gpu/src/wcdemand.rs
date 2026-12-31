//! The title's write-combined heap, committed as it is used.
//!
//! The title commits the whole heap at start (`xmem_init_memtype_heaps`,
//! the console's size for it) and its allocator hands out ranges of it;
//! an allocation that finds no room stops the title at a break. The
//! allocator keeps its books beside the heap, not in it, and takes and
//! frees through two entries of its class (`xmem_extheap_alloc_vfn`,
//! `xmem_extheap_free_vfn`).
//! Nothing of the title's needs a byte of the heap
//! outside a live allocation, and none relies on an allocation's memory
//! being cleared.
//!
//! So the heap is only reserved here ([`on_demand`], asked by
//! `XMemVirtualAlloc`), at a size no quality option reaches, and the two
//! entries are detoured: an allocation's pages are committed when the
//! allocator hands it out ([`allocated`]), and when it is freed the pages
//! no neighbour shares are given back ([`freeing`]). The process then
//! holds what the title has allocated, not the console's worst case.
//!
//! The pages are given back before the allocator hears of the free: until
//! then no other allocation can be handed their range, and one handed a
//! neighbouring range meanwhile commits its own pages again before its
//! caller has the address. The pages no neighbour shares when the free begins have their registered runs ended, and the textures placed over the allocation (`crate::resource::evict_placed`) go, with no lock of ours held; once no backing held over those pages is left (`crate::titlepages::when_unheld`), those no allocation was handed since the free are given back under the lock.
//!
//! On the console a freed range stays readable. A read or write of the
//! heap outside a live allocation (the title's after a free, or one of
//! ours of a buffer just released) faults here; the handler commits the
//! page and has the instruction run again, and the count is in the memory
//! line ([`figures`]). The handler does atomic stores and the page's commit alone; the first faults are said later from the title's thread ([`Faults`]).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Mutex, OnceLock, TryLockError};

use crate::pager::CommitMap;
use crate::reclaim::{ReclaimEpoch, Reclaimed};
use crate::titlepages::Registry;

#[cfg(windows)]
use windows_sys::Win32::System::Memory::{MEM_COMMIT, VirtualAlloc};

/// The host's page.
const PAGE: usize = 4096;

/// The title's allocator object for the heap, 0 until [`arm`].
static ALLOCATOR: AtomicUsize = AtomicUsize::new(0);
/// The heap's reservation and the protection its pages are committed with,
/// zeros until [`reserved`].
static RANGE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static PROTECT: AtomicUsize = AtomicUsize::new(0);
/// Live allocations and the deferred give-backs of freed ones.
static LIVE: Allocations = Mutex::new(Live::new());
/// The heap's committed pages, made at [`reserved`] and tracked by title reads (`crate::titleread::track`); each commit, the handler's included, and each decommit ([`give_back`]) holds its pages busy until marked.
static WC_MAP: OnceLock<CommitMap> = OnceLock::new();
/// Bytes committed now and at most, pages committed by the handler, and
/// commits the host refused; then, since [`figures`] last took them, the
/// commits of [`allocated`], nanoseconds in them, the decommits of
/// [`freeing`] and nanoseconds in them (each under the live allocations'
/// lock, in every build).
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const COMMITS: usize = 4;
const COMMIT_NS: usize = 5;
const DECOMMITS: usize = 6;
const DECOMMIT_NS: usize = 7;
/// Frames presented when [`figures`] last took the per-frame counts.
static FIGURES_FRAME: AtomicU64 = AtomicU64::new(0);
/// Diagnostics: the handler's commits for an access outside a live allocation, by read and write.
#[cfg(feature = "diagnostics")]
static OUTSIDE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Diagnostics: the faults outside a live allocation since the start, reads and writes (the census, `crate::droptrap::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn outside_faults() -> [u64; 2] {
    OUTSIDE.each_ref().map(|c| c.load(Relaxed))
}

/// The handler's classification of an access of the heap's range, `what` 0 a read and 1 a write: a touch of a page the drop trap keeps (diagnostics, `crate::droptrap`) has its access back and goes on (true); else the page is committed by `commit` and the fault counted. Atomic stores and protection calls only.
fn classify(at: usize, what: usize, code: usize, commit: impl FnOnce(usize) -> bool) -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::droptrap::touched(at, what == 1, code) {
        return true;
    }
    let page = at & !(PAGE - 1);
    let committed = match WC_MAP.get() {
        Some(map) => map.commit_page(page, || commit(page)),
        None => commit(page),
    };
    if !committed {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    OUTSIDE[what.min(1)].fetch_add(1, Relaxed);
    FAULTS.record(COUNTS[2].fetch_add(1, Relaxed), at, code, what == 1);
    true
}

/// The detours on the allocator's entries are in place for the allocator
/// object at `allocator`: from now on the heap's reservation is not
/// committed. Call before the title runs.
pub fn arm(allocator: usize) {
    ALLOCATOR.store(allocator, Relaxed);
}

/// Whether `allocator` is the heap's own ([`arm`]).
pub(crate) fn is_the_heaps(allocator: usize) -> bool {
    allocator != 0 && allocator == ALLOCATOR.load(Relaxed)
}

/// Whether a reservation with these arguments of `XMemVirtualAlloc` is the
/// heap's and is to be made without its commit.
pub fn on_demand(kind: u32, flags: u64, protect: u32) -> bool {
    ALLOCATOR.load(Relaxed) != 0 && crate::regions::is_wc_heap(kind, flags, protect)
}

/// The heap was reserved at `[base, base + len)`, its pages to be
/// committed with the host protection `protect`.
pub fn reserved(base: usize, len: usize, protect: u32) {
    PROTECT.store(protect as usize, Relaxed);
    RANGE[1].store(base + len, Relaxed);
    RANGE[0].store(base, Relaxed);
    map_heap(base, len);
    install();
}

/// Makes the map of the heap at `[base, base + len)` and has title reads track it; a heap reserved again over another range disables it (said).
fn map_heap(base: usize, len: usize) {
    let Ok(pages) = u32::try_from(len.div_ceil(PAGE)) else {
        tracing::error!(base = format_args!("{base:#x}"), len = format_args!("{len:#x}"), "write-combined heap: too large to map its commits; its reads are untracked");
        return;
    };
    let mut made = false;
    let map = WC_MAP.get_or_init(|| {
        made = true;
        CommitMap::new(base, PAGE, pages)
    });
    if made {
        crate::titleread::track(map);
    } else if map.span() != (base, base + pages as usize * PAGE) {
        map.disable();
        tracing::error!(
            base = format_args!("{base:#x}"),
            len = format_args!("{len:#x}"),
            "write-combined heap: reserved again over another range; its commit map no longer answers"
        );
    }
}

fn in_range(at: usize) -> bool {
    let base = RANGE[0].load(Relaxed);
    base != 0 && base <= at && at < RANGE[1].load(Relaxed)
}

/// The live allocations by address, and the page runs each deferred give-back ([`free`]) still owns.
struct Live {
    /// Live allocations by address: their lengths.
    at: BTreeMap<usize, usize>,
    next_free: u64,
    /// By give-back: the runs `[from, to)` of its freed pages no allocation was handed since its free; one handed out again belongs to that allocation's own free from then on.
    pending: BTreeMap<u64, Vec<(usize, usize)>>,
}

impl Live {
    const fn new() -> Live {
        Live { at: BTreeMap::new(), next_free: 0, pending: BTreeMap::new() }
    }

    /// `[at, at + len)` is handed out: its pages leave every pending give-back.
    fn insert(&mut self, at: usize, len: usize) {
        self.at.insert(at, len);
        let (from, to) = (at & !(PAGE - 1), (at + len.max(1)).next_multiple_of(PAGE));
        self.pending.retain(|_, runs| {
            *runs = runs.iter().flat_map(|&(a, b)| [(a, b.min(from)), (a.max(to), b)]).filter(|&(a, b)| a < b).collect();
            !runs.is_empty()
        });
    }

    /// A give-back of the freed pages `[from, to)`, its id.
    fn defer(&mut self, from: usize, to: usize) -> u64 {
        let id = self.next_free;
        self.next_free += 1;
        self.pending.insert(id, vec![(from, to)]);
        id
    }
}

type Allocations = Mutex<Live>;

fn locked(live: &Allocations) -> std::sync::MutexGuard<'_, Live> {
    live.lock().unwrap_or_else(|e| e.into_inner())
}

/// The faults the handler says at most.
const FAULTS_SAID: usize = 8;

/// The first faults of the handler, kept by atomic stores alone (the thread it interrupted may hold the logger's or the allocator's lock) and said by [`Faults::drain`] outside it.
struct Faults {
    said: AtomicUsize,
    slots: [[AtomicUsize; 3]; FAULTS_SAID],
    ready: [AtomicBool; FAULTS_SAID],
}

impl Faults {
    const fn new() -> Faults {
        Faults {
            said: AtomicUsize::new(0),
            slots: [const { [const { AtomicUsize::new(0) }; 3] }; FAULTS_SAID],
            ready: [const { AtomicBool::new(false) }; FAULTS_SAID],
        }
    }

    /// The `n`th fault (from 0): the address, the faulting instruction, a write. Atomic stores only.
    fn record(&self, n: u64, at: usize, code: usize, write: bool) {
        let Some(i) = usize::try_from(n).ok().filter(|&i| i < FAULTS_SAID) else {
            return;
        };
        self.slots[i][0].store(at, Relaxed);
        self.slots[i][1].store(code, Relaxed);
        self.slots[i][2].store(usize::from(write), Relaxed);
        self.ready[i].store(true, Release);
    }

    /// Hands `say` each recorded fault not yet said, in order.
    fn drain(&self, mut say: impl FnMut(usize, usize, bool)) {
        loop {
            let i = self.said.load(Acquire);
            if i >= FAULTS_SAID || !self.ready[i].load(Acquire) {
                return;
            }
            if self.said.compare_exchange(i, i + 1, Acquire, Relaxed).is_err() {
                continue;
            }
            say(self.slots[i][0].load(Relaxed), self.slots[i][1].load(Relaxed), self.slots[i][2].load(Relaxed) != 0);
        }
    }
}

static FAULTS: Faults = Faults::new();

/// Says the faults the handler recorded, from a thread that may log.
fn say_faults() {
    FAULTS.drain(|at, code, write| {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            code = format_args!("{code:#x}"),
            write,
            "write-combined heap: an access outside a live allocation, its page committed"
        );
    });
}

/// The allocator object `allocator` handed out `[at, at + len)`: its pages
/// are committed before the caller has the address.
pub fn allocated(allocator: usize, at: usize, len: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return;
    }
    say_faults();
    let len = len.max(1);
    crate::list::releases::make_room(at as u64..(at + len) as u64, crate::list::releases::Made { by: "write_combined_heap", what: "allocation" });
    let (from, to) = (at & !(PAGE - 1), (at + len).next_multiple_of(PAGE));
    crate::shadow::placed::reused(from, to);
    let mut live = locked(&LIVE);
    live.insert(at, len);
    #[cfg(feature = "diagnostics")]
    crate::droptrap::forget(from, to);
    let started = std::time::Instant::now();
    #[cfg(windows)]
    let commit = |at: usize, len: usize| !unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PROTECT.load(Relaxed) as u32) }.is_null();
    #[cfg(target_os = "linux")]
    let commit = |at: usize, len: usize| unsafe { crate::os::commit(at as *mut std::ffi::c_void, len) };
    let ok = match WC_MAP.get() {
        Some(map) => map.commit_range(from, to - from, commit),
        None => commit(from, to - from),
    };
    COUNTS[COMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    COUNTS[COMMITS].fetch_add(1, Relaxed);
    if !ok {
        let error = std::io::Error::last_os_error();
        COUNTS[3].fetch_add(1, Relaxed);
        tracing::error!(at = format_args!("{at:#x}"), len, %error, "write-combined heap: an allocation's pages could not be committed");
        return;
    }
    let now = COUNTS[0].fetch_add((to - from) as u64, Relaxed) + (to - from) as u64;
    COUNTS[1].fetch_max(now, Relaxed);
}

/// The allocator object `allocator` is about to free the allocation at `at`: the textures placed over it are evicted, and the pages no live neighbour shares are given back once no backing is held over them.
pub fn freeing(allocator: usize, at: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return;
    }
    say_faults();
    free(&LIVE, at, crate::titlepages::registry(), &crate::reclaim::HOST, crate::frame::submitted);
}

/// The allocation at `at` of `live` is freed ([`release`]): the placed arenas over it are taken out first, left reserved, so no later end of their runs puts old bytes back; then the runs `pages` registered over its unshared pages end behind `epoch` after the batches `submitted` gives, and once no backing `pages` holds over them is left, those no allocation was handed since go back ([`give_back_unshared`]).
fn free(live: &'static Allocations, at: usize, pages: &'static Registry, epoch: &ReclaimEpoch<Reclaimed>, submitted: fn() -> [u64; 3]) {
    let freed = release(live, at, |at, len, (from, to)| {
        crate::shadow::placed::reused(at, at.saturating_add(len));
        if from < to {
            pages.ended(epoch, submitted, from, to);
        }
        evict_freed(at, len);
    });
    if let Some(((from, to), Some(id))) = freed {
        pages.when_unheld(from, to, Box::new(move || give_back_unshared(live, id, pages, decommit_freed)));
    }
}

/// What is over the freed allocation `[at, at + len)` ends, with no lock of ours held: the watched copies and placed textures over all of it.
fn evict_freed(at: usize, len: usize) {
    let end = at.saturating_add(len);
    crate::shadow::released_range(at, end);
    crate::resource::evict_placed(at as u64, end as u64);
}

/// Gives back the freed pages `[from, from + len)` of the heap, which no live allocation shares.
fn decommit_freed(from: usize, len: usize) {
    #[cfg(feature = "diagnostics")]
    crate::droptrap::forget(from, from + len);
    // SAFETY: pages of the heap's reservation no live allocation shares, under the live allocations' lock.
    give_back(WC_MAP.get(), from, len, || unsafe { crate::os::decommit(from as *mut std::ffi::c_void, len) });
}

/// Gives back `[from, from + len)` by `decommit` under a release in progress, its pages held busy throughout ([`CommitMap::decommit_range`]): a claim taken meanwhile reads as released, never as a hole, and no fault's commit interleaves; a refused decommit leaves each page as it was.
fn give_back(map: Option<&CommitMap>, from: usize, len: usize, decommit: impl FnOnce() -> bool) {
    let _release = crate::titleread::begin_release(from, from + len);
    let done = match map {
        Some(map) => map.decommit_range(from, len, decommit),
        None => decommit(),
    };
    if done {
        return;
    }
    tracing::error!(
        at = format_args!("{from:#x}"),
        len = format_args!("{len:#x}"),
        error = std::io::Error::last_os_error().to_string(),
        "write-combined heap: the host refused to decommit a freed allocation's pages; they stay committed"
    );
}

/// The pages of `[at, at + len)` no allocation of `live` shares, `(from, to)`, `from == to` where there are none.
fn unshared(live: &BTreeMap<usize, usize>, at: usize, len: usize) -> (usize, usize) {
    let below = live.range(..at).next_back().map_or(0, |(&a, &n)| a + n);
    let above = live.range(at..).next().map_or(usize::MAX, |(&a, _)| a);
    let from = (at & !(PAGE - 1)).max(below.next_multiple_of(PAGE));
    (from, (at + len).next_multiple_of(PAGE).min(above & !(PAGE - 1)).max(from))
}

/// Calls `each(start, end)` on the runs of the pages of `[from, to)` (page-aligned) no allocation of `live` meets, in address order.
fn free_runs(live: &BTreeMap<usize, usize>, from: usize, to: usize, mut each: impl FnMut(usize, usize)) {
    let mut at = from;
    for (&a, &n) in live.range(..from).next_back().into_iter().chain(live.range(from..to)) {
        let (lo, hi) = (a & !(PAGE - 1), (a + n).next_multiple_of(PAGE));
        if lo > at {
            each(at, lo.min(to));
        }
        at = at.max(hi);
        if at >= to {
            return;
        }
    }
    if at < to {
        each(at, to);
    }
}

/// The allocation at `at` of `live` is freed: out of `live` first, with the pages no neighbour shares then and their give-back deferred ([`Live::defer`], none where there are none), then `evict(at, len, pages)` with no lock of ours held; those pages and the give-back's id, `None` where no allocation is at `at`.
fn release(live: &Allocations, at: usize, evict: impl FnOnce(usize, usize, (usize, usize))) -> Option<((usize, usize), Option<u64>)> {
    let (len, pages, id) = {
        let mut live = locked(live);
        let len = live.at.remove(&at)?;
        let (from, to) = unshared(&live.at, at, len);
        (len, (from, to), (from < to).then(|| live.defer(from, to)))
    };
    // The figure is pages, not bytes asked for: a page a neighbour shares stays counted with it, as each commit counted it.
    COUNTS[0].fetch_sub(((at + len).next_multiple_of(PAGE) - (at & !(PAGE - 1))) as u64, Relaxed);
    evict(at, len, pages);
    Some((pages, id))
}

/// Under `live`, gives back by `decommit(from, len)` the pages the give-back `id` still owns: one handed out since its free left it then ([`Live::insert`]), and that allocation's own free gives it back. A page a live allocation meets is skipped; one a held backing of `pages` meets by now breaks that protocol and stays committed (counted).
fn give_back_unshared(live: &Allocations, id: u64, pages: &Registry, mut decommit: impl FnMut(usize, usize)) {
    let mut live = locked(live);
    let Some(runs) = live.pending.remove(&id) else { return };
    for (from, to) in runs {
        free_runs(&live.at, from, to, |a, b| {
            if pages.holds(a, b) {
                vesuvite_core::invariant_failed!("gpu.wcdemand", "pending_give_back_held", "freed pages {a:#x}..{b:#x} of give-back {id} are held again; left committed");
                return;
            }
            let started = std::time::Instant::now();
            decommit(a, b - a);
            COUNTS[DECOMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            COUNTS[DECOMMITS].fetch_add(1, Relaxed);
        });
    }
}

/// Whether `[start, start + len)` lies in one live allocation of the heap and no other allocation meets it: the heap is committed as used ([`arm`]), so its live allocations are known; false while it is the title's own commit.
pub(crate) fn exclusive(start: usize, len: usize) -> bool {
    len > 0 && RANGE[0].load(Relaxed) != 0 && in_range(start) && in_range(start + len - 1) && held_alone(&locked(&LIVE).at, start, len)
}

/// Whether a live allocation meets `[at, at + len)` (a `len` of 0 asks about the byte at `at`); `None` where the live allocations' lock is busy, never waiting for it.
pub(crate) fn live_meets(at: usize, len: usize) -> Option<bool> {
    let live = match LIVE.try_lock() {
        Ok(live) => live,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => return None,
    };
    let end = at.saturating_add(len.max(1));
    Some(live.at.range(..end).next_back().is_some_and(|(&a, &n)| a.saturating_add(n.max(1)) > at))
}

/// A placed arena over `[at, at + len)` of the heap is taken out by `take` (`crate::shadow::placed`), leaving the range reserved and inaccessible: under a release in progress with the map's pages of it held decommitting ([`CommitMap::decommit_range`]), so the map never calls it committed after and the heap's next commit of it gives its access back; outside the heap, `take` alone. Whether it was taken out.
pub(crate) fn decommit_placed(at: usize, len: usize, take: impl FnOnce() -> bool) -> bool {
    let Some(map) = WC_MAP.get().filter(|_| in_span(at, len)) else { return take() };
    let _release = crate::titleread::begin_release(at, at.saturating_add(len));
    map.decommit_range(at, len, take)
}

/// A placed arena over `[at, at + len)` of the heap is taken out by `take` and plain title memory made again under it by `restore` (`crate::shadow::placed`): under a release in progress, the map's pages of it held decommitting across both so no claim or fault meets the inaccessible window, then marked committed if `restore` made it; outside the heap, `take` then `restore` alone. `None` where `take` refused (each page left as it was), else whether `restore` made the memory.
pub(crate) fn replace_placed(at: usize, len: usize, take: impl FnOnce() -> bool, restore: impl FnOnce() -> bool) -> Option<bool> {
    let mut restored = None;
    let both = || {
        let taken = take();
        if taken {
            restored = Some(restore());
        }
        taken
    };
    let Some(map) = WC_MAP.get().filter(|_| in_span(at, len)) else {
        both();
        return restored;
    };
    let _release = crate::titleread::begin_release(at, at.saturating_add(len));
    map.decommit_range(at, len, both);
    if restored == Some(true) {
        map.commit_range(at, len, |_, _| true);
    }
    restored
}

/// Whether all of `[at, at + len)` lies in the heap's commit map (a `len` of 0 asks about the byte at `at`); lock-free.
pub(crate) fn in_span(at: usize, len: usize) -> bool {
    WC_MAP.get().is_some_and(|map| {
        let (lo, hi) = map.span();
        at >= lo && at.checked_add(len.max(1)).is_some_and(|end| end <= hi)
    })
}

/// Whether one allocation of `live` holds all of `[start, start + len)` and the next one starts at or after its end.
fn held_alone(live: &BTreeMap<usize, usize>, start: usize, len: usize) -> bool {
    let end = start.saturating_add(len);
    let holds = live.range(..=start).next_back().is_some_and(|(&a, &n)| a + n >= end);
    let next_clear = live.range(start + 1..).next().is_none_or(|(&a, _)| a >= end);
    len > 0 && holds && next_clear
}

/// Bytes of the heap committed for live allocations now and at most (a
/// page two allocations share counted for each), pages the handler
/// committed for an access outside a live allocation, and commits the host
/// refused; then per frame since the last call, commits, milliseconds in
/// them, decommits and milliseconds in them. `None` while the heap is the
/// title's own commit.
pub(crate) fn figures() -> Option<([u64; 4], [f64; 4])> {
    if RANGE[0].load(Relaxed) == 0 {
        return None;
    }
    say_faults();
    let now = crate::queue::presented();
    let frames = now.saturating_sub(FIGURES_FRAME.swap(now, Relaxed)).max(1) as f64;
    let per_frame = [COMMITS, COMMIT_NS, DECOMMITS, DECOMMIT_NS].map(|i| {
        let n = COUNTS[i].swap(0, Relaxed) as f64 / frames;
        if i == COMMIT_NS || i == DECOMMIT_NS { n / 1e6 } else { n }
    });
    Some((std::array::from_fn(|i| COUNTS[i].load(Relaxed)), per_frame))
}

/// Installs the handler for an access of the heap outside a live
/// allocation, once.
#[cfg(windows)]
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn outside(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (what, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
        if what > 1 || !in_range(at) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let commit = |page: usize| !unsafe { VirtualAlloc(page as *const _, PAGE, MEM_COMMIT, PROTECT.load(Relaxed) as u32) }.is_null();
        if !classify(at, what, r.ExceptionAddress as usize, commit) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(outside));
    });
}

#[cfg(target_os = "linux")]
fn install() {
    use vesuvite_loader::linux::seh::ExceptionPointers;
    use vesuvite_loader::linux::signal::{EXCEPTION_ACCESS_VIOLATION, add_vectored_exception_handler};
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    unsafe extern "win64" fn outside(info: *mut ExceptionPointers) -> i32 {
        let r = unsafe { &*(*info).exception_record };
        if r.exception_code != EXCEPTION_ACCESS_VIOLATION || r.number_parameters < 2 {
            return CONTINUE_SEARCH;
        }
        let (what, at) = (r.exception_information[0], r.exception_information[1]);
        if what > 1 || !in_range(at) {
            return CONTINUE_SEARCH;
        }
        let commit = |page: usize| unsafe { crate::os::commit(page as *mut std::ffi::c_void, PAGE) };
        if !classify(at, what, r.exception_address as usize, commit) {
            return CONTINUE_SEARCH;
        }
        CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        add_vectored_exception_handler(1, outside);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn allocations(of: &[(usize, usize)]) -> Allocations {
        let mut live = Live::new();
        live.at = of.iter().copied().collect();
        Mutex::new(live)
    }

    /// A registry that holds nothing: the give-backs of test allocations meet no backing.
    static UNHELD: Registry = Registry::new();

    /// [`release`] then [`give_back_unshared`] of test allocations never counted as committed, in turn with the heap's tests and its uncount of the process's committed bytes undone.
    fn release_uncounted(live: &Allocations, at: usize, evict: impl FnOnce(usize, usize, (usize, usize)), decommit: impl FnMut(usize, usize)) {
        let _turn = serial();
        let counted = COUNTS[0].load(Relaxed);
        if let Some((_, Some(id))) = release(live, at, evict) {
            give_back_unshared(live, id, &UNHELD, decommit);
        }
        COUNTS[0].store(counted, Relaxed);
    }

    #[test]
    fn a_free_evicts_the_whole_allocation_with_no_lock_held_then_decommits() {
        let live = allocations(&[(0x10000, 0x1800)]);
        let order = std::cell::RefCell::new(Vec::new());
        release_uncounted(
            &live,
            0x10000,
            |at, len, pages| {
                assert!(live.try_lock().is_ok(), "the eviction runs with the live allocations' lock let go");
                assert!(!live.lock().unwrap().at.contains_key(&0x10000), "dropped from the live allocations first");
                assert_eq!(pages, (0x10000, 0x12000), "both pages, the partial last one too: no neighbour shares it");
                order.borrow_mut().push(("evict", at, len));
            },
            |from, len| order.borrow_mut().push(("decommit", from, len)),
        );
        assert_eq!(*order.borrow(), vec![("evict", 0x10000, 0x1800), ("decommit", 0x10000, 0x2000)]);
    }

    #[test]
    fn an_allocation_made_during_the_eviction_keeps_its_page() {
        let live = allocations(&[(0x10000, 0x1800)]);
        let given_back = std::cell::Cell::new(None);
        release_uncounted(
            &live,
            0x10000,
            |_, _, _| {
                live.lock().unwrap().insert(0x11900, 0x100);
            },
            |from, len| given_back.set(Some((from, len))),
        );
        assert_eq!(given_back.get(), Some((0x10000, 0x1000)));
    }

    #[test]
    fn the_pages_whose_runs_end_are_the_pages_given_back() {
        let ended_and_given = |of: &[(usize, usize)], at: usize| {
            let (ended, given) = (std::cell::Cell::new(None), std::cell::Cell::new(None));
            release_uncounted(&allocations(of), at, |_, _, pages| ended.set(Some(pages)), |from, len| given.set(Some((from, from + len))));
            (ended.get(), given.get())
        };
        assert_eq!(ended_and_given(&[(0x10040, 0x200)], 0x10040), (Some((0x10000, 0x11000)), Some((0x10000, 0x11000))), "a sole allocation inside one page: its page");
        let shared = ended_and_given(&[(0x10000, 0x100), (0x10800, 0x1a00), (0x12400, 0x10)], 0x10800);
        assert_eq!(shared, (Some((0x11000, 0x12000)), Some((0x11000, 0x12000))), "both edge pages shared: only the page between");
        let below = ended_and_given(&[(0x10000, 0x100), (0x10800, 0x1a00)], 0x10800);
        assert_eq!(below, (Some((0x11000, 0x13000)), Some((0x11000, 0x13000))), "the unshared last page with the rest");
        let none = ended_and_given(&[(0x10000, 0x100), (0x10200, 0x100), (0x10400, 0x100)], 0x10200);
        assert_eq!(none, (Some((0x11000, 0x11000)), None), "a page both neighbours share: nothing ends, nothing goes back");
    }

    #[test]
    fn a_neighbour_freed_during_the_eviction_leaves_the_edge_to_its_own_free() {
        let live = allocations(&[(0x10000, 0x100), (0x10800, 0x1000)]);
        let given_back = std::cell::Cell::new(None);
        release_uncounted(
            &live,
            0x10800,
            |_, _, pages| {
                assert_eq!(pages, (0x11000, 0x12000));
                live.lock().unwrap().at.remove(&0x10000);
            },
            |from, len| given_back.set(Some((from, len))),
        );
        assert_eq!(given_back.get(), Some((0x11000, 0x1000)), "the first page's runs did not end here: it is not given back here");
    }

    #[test]
    fn a_free_of_an_unknown_address_evicts_and_decommits_nothing() {
        let live = allocations(&[(0x10000, 0x100)]);
        assert_eq!(release(&live, 0x20000, |_, _, _| panic!("evicted")), None);
        assert_eq!(live.lock().unwrap().at.len(), 1);
    }

    #[test]
    fn free_runs_are_the_pages_no_allocation_meets() {
        let runs = |of: &[(usize, usize)], from: usize, to: usize| {
            let live: BTreeMap<usize, usize> = of.iter().copied().collect();
            let mut got = Vec::new();
            free_runs(&live, from, to, |a, b| got.push((a, b)));
            got
        };
        assert_eq!(runs(&[], 0x10000, 0x13000), [(0x10000, 0x13000)], "nothing live: the whole range");
        assert_eq!(runs(&[(0xf800, 0x900)], 0x10000, 0x12000), [(0x11000, 0x12000)], "one from below reaching into the first page");
        assert_eq!(runs(&[(0x11900, 0x100)], 0x10000, 0x13000), [(0x10000, 0x11000), (0x12000, 0x13000)], "one inside splits the range");
        assert_eq!(runs(&[(0x12ff0, 0x20)], 0x10000, 0x13000), [(0x10000, 0x12000)], "one reaching past the end");
        assert!(runs(&[(0x10000, 0x3000)], 0x10000, 0x13000).is_empty(), "all held");
        assert!(runs(&[], 0x10000, 0x10000).is_empty(), "an empty range");
    }

    #[test]
    fn a_handed_out_page_leaves_every_pending_give_back() {
        let mut live = Live::new();
        let (split, whole) = (live.defer(0x10000, 0x14000), live.defer(0x20000, 0x21000));
        live.insert(0x11800, 0x1000);
        live.insert(0x20040, 0x10);
        assert_eq!(live.pending.get(&split).map(Vec::as_slice), Some(&[(0x10000, 0x11000), (0x13000, 0x14000)][..]), "split around the pages handed out");
        assert!(!live.pending.contains_key(&whole), "all of it handed out: nothing left to give back");
        assert_eq!(live.defer(0x30000, 0x31000), whole + 1, "each give-back its own id");
    }

    #[test]
    fn the_handler_records_by_atomic_stores_and_the_first_faults_are_said_later_in_order() {
        let faults = Faults::new();
        let counter = AtomicU64::new(0);
        for i in 0..FAULTS_SAID + 4 {
            faults.record(counter.fetch_add(1, Relaxed), 0x1000 * (i + 1), 0x40 + i, i % 2 == 1);
        }
        let mut said = Vec::new();
        faults.drain(|at, code, write| said.push((at, code, write)));
        assert_eq!(said.len(), FAULTS_SAID);
        assert_eq!(said[0], (0x1000, 0x40, false));
        assert_eq!(said[7], (0x8000, 0x47, true));
        faults.drain(|_, _, _| panic!("said twice"));
        assert_eq!(counter.load(Relaxed), (FAULTS_SAID + 4) as u64);
    }

    #[test]
    fn an_access_outside_a_live_allocation_commits_its_page_and_is_counted_by_read_and_write() {
        let _turn = serial();
        let before = COUNTS[2].load(Relaxed);
        #[cfg(feature = "diagnostics")]
        let [reads, writes] = outside_faults();
        let page = std::cell::Cell::new(0);
        assert!(classify(0x12345, 1, 0x40, |p| {
            page.set(p);
            true
        }));
        assert_eq!(page.get(), 0x12000);
        assert!(!classify(0x12345, 0, 0x40, |_| false), "a page that could not be committed is not ours");
        assert_eq!(COUNTS[2].load(Relaxed), before + 1);
        #[cfg(feature = "diagnostics")]
        assert_eq!(outside_faults(), [reads, writes + 1]);
    }

    #[test]
    fn a_range_is_held_alone_only_inside_one_allocation_with_no_neighbour_in_it() {
        const B: usize = 0x1_0000;
        let live: BTreeMap<usize, usize> = [(B, 2 * B), (3 * B + 0x100, 0x200), (5 * B, B + 0x40)].into_iter().collect();
        assert!(held_alone(&live, B, 2 * B), "the whole allocation");
        assert!(held_alone(&live, 2 * B, B), "a block inside it");
        assert!(!held_alone(&live, 3 * B, B), "a block another allocation shares an edge of");
        assert!(!held_alone(&live, 2 * B, 2 * B), "past the allocation's end");
        assert!(held_alone(&live, 5 * B, B));
        assert!(!held_alone(&live, 5 * B, 2 * B), "the partial block at its end");
        assert!(!held_alone(&live, 7 * B, B), "no allocation there");
        assert!(!held_alone(&live, B, 0));
    }

    /// The tests' heap: a `PROT_NONE` reservation of the test process's own, its range and map made as [`reserved`] makes them (without the handler).
    #[cfg(target_os = "linux")]
    fn heap() -> usize {
        static BASE: OnceLock<usize> = OnceLock::new();
        *BASE.get_or_init(|| {
            // SAFETY: an anonymous mapping of the test process's own, never unmapped.
            let at = unsafe {
                libc::mmap(std::ptr::null_mut(), HEAP_PAGES * PAGE, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0)
            };
            assert_ne!(at, libc::MAP_FAILED);
            let base = at as usize;
            RANGE[1].store(base + HEAP_PAGES * PAGE, Relaxed);
            RANGE[0].store(base, Relaxed);
            ALLOCATOR.store(TEST_ALLOCATOR, Relaxed);
            map_heap(base, HEAP_PAGES * PAGE);
            base
        })
    }

    #[cfg(target_os = "linux")]
    const HEAP_PAGES: usize = 64;
    #[cfg(target_os = "linux")]
    const TEST_ALLOCATOR: usize = 0xA110_C000;

    /// The tests of the one heap and the handler's counts take turns: each asserts what the live allocations, the map or the counts say.
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static TURN: Mutex<()> = Mutex::new(());
        TURN.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(target_os = "linux")]
    fn map() -> &'static CommitMap {
        heap();
        WC_MAP.get().expect("the heap's map")
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn allocation_sets_and_free_clears_the_wc_map_only_for_unshared_pages() {
        use crate::titleread::{Readout, Site, read_resident};
        let _turn = serial();
        let (base, map) = (heap(), map());
        assert!(in_span(base, HEAP_PAGES * PAGE) && !in_span(base + HEAP_PAGES * PAGE, 1));
        let (a, b) = (base + 0x1800, base + 0x3200);
        allocated(TEST_ALLOCATOR, a, 0x1a00);
        allocated(TEST_ALLOCATOR, b, 0x200);
        assert_eq!(map.committed(base + 0x1000, 0x3000), Some(true), "the pages of both allocations");
        assert_eq!(map.committed(base, 0x1000), Some(false), "the page below");
        // SAFETY: inside the live allocation at `a`, committed just now.
        unsafe { (a as *mut u8).write(1) };
        freeing(TEST_ALLOCATOR, a);
        assert_eq!(map.committed(base + 0x1000, 0x2000), Some(false), "the pages only `a` held went back");
        assert_eq!(map.committed(base + 0x3000, 0x1000), Some(true), "the edge page `b` shares stays");
        let mut buf = [0xA5u8; 8];
        assert_eq!(read_resident(a, &mut buf, Site::OwnedUpload), Readout::NotCommitted, "a freed page is sparse absence, never read");
        assert_eq!(buf, [0xA5; 8]);
        assert_eq!(read_resident(b, &mut buf, Site::OwnedUpload), Readout::Read, "the live neighbour reads");
        freeing(TEST_ALLOCATOR, b);
        assert_eq!(map.committed(base + 0x1000, 0x3000), Some(false));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_claim_during_a_wc_decommit_reads_released_not_a_hole() {
        use crate::titleread::{Readout, Site, begin_release, read_resident, read_resident_since, release_epoch};
        let _turn = serial();
        let (base, map) = (heap(), map());
        let at = base + 8 * PAGE;
        allocated(TEST_ALLOCATOR, at, PAGE);
        let guard = begin_release(at, at + PAGE);
        let mut buf = [0xA5u8; 8];
        let epoch = release_epoch();
        assert!(!map.decommit_range(at, PAGE, || {
            assert_eq!(map.committed(at, PAGE), Some(false), "being decommitted: a bare residency check would call it a hole");
            assert_eq!(read_resident_since(epoch, at, &mut buf, Site::TextureRuns), Readout::Released, "a claim begun between the two notes");
            false
        }));
        drop(guard);
        assert_eq!(read_resident_since(epoch, at, &mut buf, Site::TextureRuns), Readout::Released, "the second note postdates that claim");
        assert_eq!(map.committed(at, PAGE), Some(true), "the decommit never happened: still committed");
        let seen = std::cell::Cell::new(None);
        give_back(Some(map), at, PAGE, || {
            seen.set(Some((map.committed(at, PAGE), read_resident(at, &mut buf, Site::TextureRuns))));
            // SAFETY: the tests' heap, the page the allocation at `at` alone holds.
            unsafe { crate::os::decommit(at as *mut std::ffi::c_void, PAGE) }
        });
        assert_eq!(seen.get(), Some((Some(false), Readout::Released)), "a claim taken inside the decommit is released, not a hole");
        assert_eq!(read_resident(at, &mut buf, Site::TextureRuns), Readout::NotCommitted, "a claim taken after the decommit is sparse absence");
        assert_eq!(buf, [0xA5; 8], "nothing was read");
        locked(&LIVE).at.remove(&at);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_refused_decommit_over_mixed_residency_leaves_each_page_as_it_was() {
        let _turn = serial();
        let (base, map) = (heap(), map());
        let at = base + 12 * PAGE;
        assert!(map.commit_range(at, PAGE, |_, _| true) && map.commit_range(at + 2 * PAGE, PAGE, |_, _| true));
        give_back(Some(map), at, 3 * PAGE, || {
            assert_eq!(map.committed(at, PAGE), Some(false), "being decommitted");
            false
        });
        assert_eq!(map.committed(at, PAGE), Some(true), "committed before the refused decommit: still committed");
        assert_eq!(map.committed(at + PAGE, PAGE), Some(false), "not committed before: never marked committed");
        assert_eq!(map.committed(at + 2 * PAGE, PAGE), Some(true));
        give_back(Some(map), at, 3 * PAGE, || true);
        assert_eq!(map.committed(at, 3 * PAGE), Some(false));
    }

    /// [`free`] over a registry and an epoch of the test's own, after no batch.
    #[cfg(target_os = "linux")]
    fn free_in(pages: &'static Registry, epoch: &ReclaimEpoch<Reclaimed>, at: usize) {
        free(&LIVE, at, pages, epoch, || [0; 3]);
    }

    #[cfg(target_os = "linux")]
    fn held(pages: &Registry, page: usize) -> crate::titlepages::RunId {
        pages.register(page, page + PAGE, crate::titlepages::Held::HostImport, Box::new(())).ok().expect("free pages")
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_free_ends_and_gives_back_its_unshared_pages_and_keeps_a_shared_edge() {
        static PAGES: Registry = Registry::new();
        static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
        let _turn = serial();
        let (base, map) = (heap(), map());
        let sole = base + 40 * PAGE + 0x40;
        allocated(TEST_ALLOCATOR, sole, 0x200);
        let sole_run = held(&PAGES, base + 40 * PAGE);
        free_in(&PAGES, &EPOCH, sole);
        assert!(!PAGES.retire(&EPOCH, [0; 3], sole_run), "a sole unaligned allocation's page: its run ended");
        assert_eq!(map.committed(base + 40 * PAGE, PAGE), Some(false), "and, its backing released, the page given back");
        let (a, b) = (base + 44 * PAGE + 0x800, base + 45 * PAGE + 0x900);
        allocated(TEST_ALLOCATOR, a, 0x1000);
        allocated(TEST_ALLOCATOR, b, 0x100);
        let (own, shared) = (held(&PAGES, base + 44 * PAGE), held(&PAGES, base + 45 * PAGE));
        free_in(&PAGES, &EPOCH, a);
        assert!(!PAGES.retire(&EPOCH, [0; 3], own), "the page only `a` held: its run ended");
        assert_eq!(map.committed(base + 44 * PAGE, PAGE), Some(false), "and the page given back");
        assert!(PAGES.retire(&EPOCH, [0; 3], shared), "the edge page `b` shares: its run lives");
        assert_eq!(map.committed(base + 45 * PAGE, PAGE), Some(true), "and the page stays");
        free_in(&PAGES, &EPOCH, b);
        assert_eq!(map.committed(base + 44 * PAGE, 2 * PAGE), Some(false));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_freed_page_stays_committed_until_its_held_backing_is_released() {
        static PAGES: Registry = Registry::new();
        static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
        let _turn = serial();
        let (base, map) = (heap(), map());
        let page = base + 48 * PAGE;
        let sole = page + 0x40;
        allocated(TEST_ALLOCATOR, sole, 0x200);
        held(&PAGES, page);
        // SAFETY: inside the live allocation at `sole`, committed just now.
        unsafe { (sole as *mut u8).write(0x5A) };
        let pinned = EPOCH.begin();
        free_in(&PAGES, &EPOCH, sole);
        assert!(PAGES.holds(page, page + PAGE), "the run ended, its backing waits for the list live at the free");
        assert_eq!(map.committed(page, PAGE), Some(true), "so the page stays committed");
        // SAFETY: the page the map says is committed, which the held backing still reads.
        assert_eq!(unsafe { (sole as *const u8).read() }, 0x5A, "its content with it");
        crate::reclaim::release(EPOCH.end(pinned).ready);
        assert!(!PAGES.holds(page, page + PAGE), "the backing released");
        assert_eq!(map.committed(page, PAGE), Some(false), "then the deferred decommit gave the page back");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_page_allocated_again_while_its_decommit_waits_stays_committed() {
        static PAGES: Registry = Registry::new();
        static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
        let _turn = serial();
        let (base, map) = (heap(), map());
        let page = base + 52 * PAGE;
        let sole = page + 0x40;
        allocated(TEST_ALLOCATOR, sole, 0x200);
        held(&PAGES, page);
        let pinned = EPOCH.begin();
        free_in(&PAGES, &EPOCH, sole);
        let again = page + 0x800;
        allocated(TEST_ALLOCATOR, again, 0x100);
        crate::reclaim::release(EPOCH.end(pinned).ready);
        assert!(!PAGES.holds(page, page + PAGE), "the backing released");
        assert_eq!(map.committed(page, PAGE), Some(true), "the deferred decommit found the page live again and left it");
        // SAFETY: inside the live allocation at `again`.
        unsafe { (again as *mut u8).write(1) };
        free_in(&PAGES, &EPOCH, again);
        assert_eq!(map.committed(page, PAGE), Some(false), "its own free gives it back");
    }

    /// Whether the page holding `at` is readable and writable now, from the kernel's maps (no access is tried: the tests' heap has no handler).
    #[cfg(target_os = "linux")]
    fn accessible(at: usize) -> bool {
        std::fs::read_to_string("/proc/self/maps").expect("the process's maps").lines().any(|line| {
            let mut it = line.split_whitespace();
            let (Some((lo, hi)), Some(perms)) = (it.next().and_then(|r| r.split_once('-')), it.next()) else { return false };
            let (lo, hi) = (usize::from_str_radix(lo, 16).unwrap_or(0), usize::from_str_radix(hi, 16).unwrap_or(0));
            lo <= at && at < hi && perms.starts_with("rw")
        })
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn an_allocation_over_a_page_whose_access_was_taken_behind_the_map_has_it_back_at_once() {
        let _turn = serial();
        let (base, map) = (heap(), map());
        let page = base + 56 * PAGE;
        let first = page + 0x40;
        allocated(TEST_ALLOCATOR, first, 0x100);
        // SAFETY: the tests' heap, the page `first` holds; inaccessible as a drop trap's forget leaves it.
        assert_eq!(unsafe { libc::mprotect(page as *mut libc::c_void, PAGE, libc::PROT_NONE) }, 0);
        assert_eq!(map.committed(page, PAGE), Some(true), "the map was not told");
        let second = page + 0x800;
        allocated(TEST_ALLOCATOR, second, 0x100);
        assert!(accessible(second), "the allocation's commit gave the page its access back before returning");
        assert_eq!(map.committed(page, PAGE), Some(true));
        // SAFETY: inside the live allocation at `second`, accessible as checked above.
        unsafe { (second as *mut u8).write(0x3C) };
        // SAFETY: as above.
        assert_eq!(unsafe { (second as *const u8).read() }, 0x3C);
        freeing(TEST_ALLOCATOR, first);
        freeing(TEST_ALLOCATOR, second);
        assert_eq!(map.committed(page, PAGE), Some(false));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_placed_arena_taken_out_is_decommitted_in_the_map_and_its_next_allocation_is_accessible() {
        let _turn = serial();
        let (base, map) = (heap(), map());
        let page = base + 58 * PAGE;
        let old = page + 0x40;
        allocated(TEST_ALLOCATOR, old, 0x100);
        let seen = std::cell::Cell::new(None);
        assert!(decommit_placed(page, PAGE, || {
            seen.set(Some(map.committed(page, PAGE)));
            // SAFETY: the tests' heap, the page `old` holds; replaced by a reserved, inaccessible one as an arena's unmapping leaves it.
            let p = unsafe {
                libc::mmap(page as *mut libc::c_void, PAGE, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE, -1, 0)
            };
            p as usize == page
        }));
        assert_eq!(seen.get(), Some(Some(false)), "being taken out: not committed");
        assert_eq!(map.committed(page, PAGE), Some(false), "taken out: the map says so");
        assert!(!accessible(page));
        assert!(!decommit_placed(page, PAGE, || false), "a refused take-out");
        assert_eq!(map.committed(page, PAGE), Some(false), "leaves the page as it was");
        freeing(TEST_ALLOCATOR, old);
        let new = page + 0x800;
        allocated(TEST_ALLOCATOR, new, 0x100);
        assert!(accessible(new), "the next allocation's commit gave the page its access back");
        assert_eq!(map.committed(page, PAGE), Some(true));
        // SAFETY: inside the live allocation at `new`, accessible as checked above.
        unsafe { (new as *mut u8).write(0x4D) };
        freeing(TEST_ALLOCATOR, new);
        assert_eq!(map.committed(page, PAGE), Some(false));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_placed_arena_replaced_by_title_memory_is_never_a_hole_and_ends_committed() {
        use crate::titleread::{Readout, Site, read_resident};
        let _turn = serial();
        let (base, map) = (heap(), map());
        let page = base + 59 * PAGE;
        let old = page + 0x40;
        allocated(TEST_ALLOCATOR, old, 0x100);
        let mut buf = [0xA5u8; 8];
        let seen = std::cell::RefCell::new(Vec::new());
        let unplace = || {
            seen.borrow_mut().push((map.committed(page, PAGE), read_resident(old, &mut [0u8; 8], Site::TextureRuns)));
            // SAFETY: the tests' heap, the page `old` holds; replaced by a reserved, inaccessible one as an arena's unmapping leaves it.
            let p = unsafe {
                libc::mmap(page as *mut libc::c_void, PAGE, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE, -1, 0)
            };
            p as usize == page
        };
        let restore = || {
            seen.borrow_mut().push((map.committed(page, PAGE), read_resident(old, &mut [0u8; 8], Site::TextureRuns)));
            // SAFETY: the page reserved just now by `unplace`.
            unsafe { crate::os::commit(page as *mut std::ffi::c_void, PAGE) }
        };
        assert_eq!(replace_placed(page, PAGE, unplace, restore), Some(true));
        assert_eq!(*seen.borrow(), [(Some(false), Readout::Released); 2], "busy decommitting across the unmapping and the commit: a claim reads released, never a hole");
        assert_eq!(map.committed(page, PAGE), Some(true), "made again: committed");
        assert!(accessible(old));
        assert_eq!(read_resident(old, &mut buf, Site::TextureRuns), Readout::Read);
        assert_eq!(replace_placed(page, PAGE, || false, || unreachable!("never restored after a refused take-out")), None);
        assert_eq!(map.committed(page, PAGE), Some(true), "a refused take-out leaves the page as it was");
        assert_eq!(replace_placed(page, PAGE, || true, || false), Some(false));
        assert_eq!(map.committed(page, PAGE), Some(false), "not made again: not committed");
        freeing(TEST_ALLOCATOR, old);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn an_older_deferred_free_does_not_decommit_a_page_held_by_a_later_allocation() {
        static OLD: Registry = Registry::new();
        static NEW: Registry = Registry::new();
        static OLD_EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
        static NEW_EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
        let _turn = serial();
        let (base, map) = (heap(), map());
        let page = base + 60 * PAGE;
        let first = page + 0x40;
        allocated(TEST_ALLOCATOR, first, 0x200);
        held(&OLD, page);
        let old_pin = OLD_EPOCH.begin();
        free_in(&OLD, &OLD_EPOCH, first);
        assert!(OLD.holds(page, page + PAGE), "the first free's give-back waits behind the old backing");
        let second = page + 0x800;
        allocated(TEST_ALLOCATOR, second, 0x100);
        // The old backing still retires in its registry: the new one is registered in a second, as the page gains a backing once the old is gone and before the old give-back runs.
        held(&NEW, page);
        // SAFETY: inside the live allocation at `second`.
        unsafe { (second as *mut u8).write(0x6B) };
        let new_pin = NEW_EPOCH.begin();
        free_in(&NEW, &NEW_EPOCH, second);
        assert!(NEW.holds(page, page + PAGE), "the second free's give-back waits behind the new backing");
        crate::reclaim::release(OLD_EPOCH.end(old_pin).ready);
        assert!(!OLD.holds(page, page + PAGE), "the old backing released: the first free's give-back ran");
        assert_eq!(map.committed(page, PAGE), Some(true), "it lost the page to the later allocation, and the new backing still holds it");
        // SAFETY: the page the map says is committed, which the new backing still reads.
        assert_eq!(unsafe { (second as *const u8).read() }, 0x6B, "its content with it");
        crate::reclaim::release(NEW_EPOCH.end(new_pin).ready);
        assert!(!NEW.holds(page, page + PAGE), "the new backing released");
        assert_eq!(map.committed(page, PAGE), Some(false), "then the second free's give-back gave the page back");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_handler_commit_sets_the_map_bit() {
        let _turn = serial();
        let (base, map) = (heap(), map());
        let at = base + 20 * PAGE;
        assert_eq!(map.committed(at, PAGE), Some(false));
        // SAFETY: the tests' heap, a page no allocation holds.
        assert!(classify(at + 0x10, 0, 0x40, |page| unsafe { crate::os::commit(page as *mut std::ffi::c_void, PAGE) }));
        assert_eq!(map.committed(at, PAGE), Some(true), "the handler's commit is in the map");
        assert_eq!(map.committed(at + PAGE, PAGE), Some(false), "only the faulting page");
        assert!(!classify(at + PAGE, 0, 0x40, |_| false));
        assert_eq!(map.committed(at + PAGE, PAGE), Some(false), "a refused commit sets nothing");
        // SAFETY: the page committed above.
        give_back(Some(map), at, PAGE, || unsafe { crate::os::decommit(at as *mut std::ffi::c_void, PAGE) });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn live_meets_is_none_while_live_is_held() {
        let _turn = serial();
        let at = heap() + 30 * PAGE;
        allocated(TEST_ALLOCATOR, at, 0x100);
        assert_eq!(live_meets(at + 0x80, 4), Some(true));
        assert_eq!(live_meets(at - 4, 5), Some(true), "reaching its first byte");
        assert_eq!(live_meets(at + 0x100, 4), Some(false), "past its end");
        assert_eq!(live_meets(at - 4, 4), Some(false), "ending where it starts");
        {
            let _held = locked(&LIVE);
            assert_eq!(live_meets(at + 0x80, 4), None, "the lock is busy: not waited for");
        }
        freeing(TEST_ALLOCATOR, at);
        assert_eq!(live_meets(at + 0x80, 4), Some(false));
    }

    #[test]
    fn a_fault_not_yet_recorded_is_not_said() {
        let faults = Faults::new();
        faults.drain(|_, _, _| panic!("nothing was recorded"));
        faults.record(0, 0x2000, 0x50, true);
        let mut said = 0;
        faults.drain(|_, _, _| said += 1);
        assert_eq!(said, 1);
    }
}
