#[allow(unused_imports)]
use super::*;

use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Release, SeqCst}};

/// A page's cell is `(epoch << EPOCH_SHIFT) | CELL_DECOMMITTING | CELL_BUSY | CELL_COMMITTED`: its last release epoch (`crate::titleread`) above its state.
const CELL_COMMITTED: u64 = 1;
/// Held across a page's host commit or decommit and its mark, so the two never disagree; its holders touch no title memory meanwhile, so a fault handler may wait for it.
const CELL_BUSY: u64 = 2;
/// Set with [`CELL_BUSY`] by a decommit: the page reads as not committed from then on, while a commit's hold leaves a committed page readable.
const CELL_DECOMMITTING: u64 = 4;
const CELL_STATE: u64 = CELL_COMMITTED | CELL_BUSY | CELL_DECOMMITTING;
const EPOCH_SHIFT: u32 = 3;

/// Each page of a range of title memory: whether it is committed, whether a commit or decommit of it is in flight, and its last release epoch, in one atomic per page.
pub(crate) struct CommitMap {
    base: usize,
    shift: u32,
    pages: u32,
    disabled: AtomicBool,
    cells: Box<[AtomicU64]>,
}

impl CommitMap {
    /// A map of `pages` pages of `page` bytes (a power of two) from `base`, none committed.
    pub(crate) fn new(base: usize, page: usize, pages: u32) -> Self {
        assert!(page.is_power_of_two(), "a commit map's page is a power of two, not {page:#x}");
        // SAFETY: an all-zero AtomicU64 is a valid 0, an uncommitted page never released; left to the system's zero pages until touched.
        let cells = unsafe { Box::<[AtomicU64]>::new_zeroed_slice(pages as usize).assume_init() };
        Self { base, shift: page.trailing_zeros(), pages, disabled: AtomicBool::new(false), cells }
    }

    pub(crate) fn page(&self) -> usize {
        1 << self.shift
    }

    /// The addresses the map covers, `[start, end)`.
    pub(crate) fn span(&self) -> (usize, usize) {
        (self.base, self.base.saturating_add(self.pages as usize * self.page()))
    }

    /// The cells of `[page, page + pages)`; `None` if the range leaves the map.
    fn cells(&self, page: u32, pages: u32) -> Option<&[AtomicU64]> {
        let end = page.checked_add(pages).filter(|&end| end <= self.pages)?;
        Some(&self.cells[page as usize..end as usize])
    }

    /// The pages meeting `[start, end)` clipped to the map, as `(first, count)`; `None` where none do.
    fn pages_meeting(&self, start: usize, end: usize) -> Option<(u32, u32)> {
        let (lo, hi) = self.span();
        let (start, end) = (start.max(lo), end.min(hi));
        if start >= end {
            return None;
        }
        let first = (start - lo) >> self.shift;
        let last = (end - 1 - lo) >> self.shift;
        Some((first as u32, (last - first + 1) as u32))
    }

    /// The cells of the pages meeting `[start, end)`, clipped to the map.
    fn meeting(&self, start: usize, end: usize) -> &[AtomicU64] {
        self.pages_meeting(start, end).and_then(|(page, pages)| self.cells(page, pages)).unwrap_or(&[])
    }

    /// [`Self::meeting`] while the map describes its range; none once it is disabled.
    fn tracked(&self, start: usize, end: usize) -> &[AtomicU64] {
        if self.disabled.load(Acquire) { &[] } else { self.meeting(start, end) }
    }

    /// Whether every page of `[page, page + pages)` is committed with no decommit of it in flight (a commit of a committed page keeps it readable); an empty range is, one outside the map is not.
    fn all(&self, page: u32, pages: u32) -> bool {
        self.cells(page, pages).is_some_and(|cells| cells.iter().all(|c| c.load(SeqCst) & (CELL_COMMITTED | CELL_DECOMMITTING) == CELL_COMMITTED))
    }

    /// Whether every page of `[at, at + len)` is committed (one being decommitted, or committed for the first time, is not); `None` when the map is disabled, the range empty or not wholly inside the map.
    pub(crate) fn committed(&self, at: usize, len: usize) -> Option<bool> {
        if self.disabled.load(Acquire) {
            return None;
        }
        let end = at.checked_add(len).filter(|_| len != 0)?;
        let (lo, hi) = self.span();
        if at < lo || end > hi {
            return None;
        }
        let (page, pages) = self.pages_meeting(at, end)?;
        Some(self.all(page, pages))
    }

    /// The map no longer describes its range: [`Self::committed`] answers `None` from now on and commits and decommits mark nothing (its generations stay exact).
    pub(crate) fn disable(&self) {
        self.disabled.store(true, Release);
    }

    /// Takes `cell`'s [`CELL_BUSY`], with [`CELL_DECOMMITTING`] for a decommit, calling `wait` while another holder has it.
    fn lock(cell: &AtomicU64, decommitting: bool, mut wait: impl FnMut()) {
        let held = CELL_BUSY | if decommitting { CELL_DECOMMITTING } else { 0 };
        let mut v = cell.load(SeqCst);
        loop {
            if v & CELL_BUSY != 0 {
                wait();
                v = cell.load(SeqCst);
                continue;
            }
            match cell.compare_exchange_weak(v, v | held, SeqCst, Relaxed) {
                Ok(_) => return,
                Err(now) => v = now,
            }
        }
    }

    /// Lets go of `cell`'s [`CELL_BUSY`] and [`CELL_DECOMMITTING`], marking it committed or not by `committed` (`None` keeps its mark) and keeping any epoch stamped meanwhile.
    fn unlock(cell: &AtomicU64, committed: Option<bool>) {
        let _ = cell.fetch_update(SeqCst, Relaxed, |v| Some((v & !CELL_STATE) | committed.map_or(v & CELL_COMMITTED, u64::from)));
    }

    /// Commits the page holding `at` by `commit` for a fault, the page busy throughout so no other commit or decommit of it interleaves (a committed page stays readable), and marks it committed if `commit` did; mutex-free and allocation-free (a fault handler calls it).
    pub(crate) fn commit_page(&self, at: usize, commit: impl FnOnce() -> bool) -> bool {
        self.commit_page_waiting(at, commit, std::hint::spin_loop)
    }

    fn commit_page_waiting(&self, at: usize, commit: impl FnOnce() -> bool, wait: impl FnMut()) -> bool {
        let Some(cell) = self.tracked(at, at.saturating_add(1)).first() else { return commit() };
        Self::lock(cell, false, wait);
        let ok = commit();
        Self::unlock(cell, ok.then_some(true));
        ok
    }

    /// Commits all of `[at, at + len)` by one `commit(at, len)`, the map's pages of it busy throughout, and marks them committed if it was made, else leaves each as it was. A page committed before stays readable throughout, and one whose access was taken behind the map's back (a drop trap's, a placed arena's reserve) has it back before this returns. Whether it was made.
    pub(crate) fn commit_range(&self, at: usize, len: usize, commit: impl FnOnce(usize, usize) -> bool) -> bool {
        if len == 0 {
            return true;
        }
        let cells = self.tracked(at, at.saturating_add(len));
        for cell in cells {
            Self::lock(cell, false, std::hint::spin_loop);
        }
        let ok = commit(at, len);
        for cell in cells {
            Self::unlock(cell, ok.then_some(true));
        }
        ok
    }

    /// Decommits `[at, at + len)` by `decommit` with the map's pages of it busy throughout (each reads as not committed, and no fault's commit interleaves), then marks them not committed if it was done, else leaves each as it was; whether it was done.
    pub(crate) fn decommit_range(&self, at: usize, len: usize, decommit: impl FnOnce() -> bool) -> bool {
        self.decommit_range_waiting(at, len, decommit, std::hint::spin_loop)
    }

    fn decommit_range_waiting(&self, at: usize, len: usize, decommit: impl FnOnce() -> bool, mut wait: impl FnMut()) -> bool {
        let cells = self.tracked(at, at.saturating_add(len));
        for cell in cells {
            Self::lock(cell, true, &mut wait);
        }
        let done = decommit();
        for cell in cells {
            Self::unlock(cell, done.then_some(false));
        }
        done
    }

    /// Dates a release of the pages meeting `[start, end)`, clipped to the map, at `epoch`; their states stay, and a busy page is stamped without waiting.
    pub(crate) fn stamp(&self, start: usize, end: usize, epoch: u64) {
        for c in self.meeting(start, end) {
            let _ = c.fetch_update(SeqCst, SeqCst, |v| (v >> EPOCH_SHIFT < epoch).then(|| (epoch << EPOCH_SHIFT) | (v & CELL_STATE)));
        }
    }

    /// Whether a page meeting `[start, end)`, clipped to the map, was released after `epoch`.
    pub(crate) fn stamped_since(&self, start: usize, end: usize, epoch: u64) -> bool {
        self.meeting(start, end).iter().any(|c| c.load(SeqCst) >> EPOCH_SHIFT > epoch)
    }
}

/// The arena's commit map, made by [`open`] and read by [`committed`] from any thread.
static COMMIT_MAP: OnceLock<CommitMap> = OnceLock::new();

/// Sizes the commit map to the arena and has title reads track it; a second open over another range disables it (counted).
pub(super) fn init_commit_map(base: usize, pages: u32) {
    let mut made = false;
    let map = COMMIT_MAP.get_or_init(|| {
        made = true;
        CommitMap::new(base, PAGE, pages)
    });
    if made {
        crate::titleread::track(map);
    }
    if (map.base, map.pages) != (base, pages) && !map.disabled.load(Acquire) {
        map.disable();
        vesuvite_core::invariant_failed!(
            "gpu.pager",
            "reopen_mismatch",
            "arena reopened at {base:#x} with {pages} pages over the commit map of {:#x} with {} pages",
            map.base,
            map.pages
        );
    }
}

/// The map of the arena at `base`, if that is the arena the map describes.
fn map_for(base: usize) -> Option<&'static CommitMap> {
    COMMIT_MAP.get().filter(|map| map.base == base)
}

/// Whether every page of `[at, at + len)` is committed; `None` when the arena's commits are untracked or the range is not inside it.
#[cfg(test)]
pub(crate) fn committed(at: usize, len: usize) -> Option<bool> {
    COMMIT_MAP.get()?.committed(at, len)
}

/// The arena's bytes `[at, at + len)` count as handed out: a test's own memory, which is there.
#[cfg(test)]
pub(crate) fn committed_for_test(at: usize, len: usize) {
    assert!(map_for(at).expect("the arena's map").commit_range(at, len, |_, _| true));
}

impl State {
    /// Commits `pages` pages from `page`, which a hand-out takes from the
    /// free ones (none of them committed); false if the host refused.
    pub(super) fn commit(&self, page: u32, pages: u32) -> bool {
        let _zone = vesuvite_tracy::zone_fine!("streamed: arena pages committed");
        let started = std::time::Instant::now();
        let (at, len) = (self.address(page), pages as usize * PAGE);
        // SAFETY: inside the arena's reservation, which is ours.
        let commit = |at: usize, len: usize| unsafe { crate::os::commit(at as *mut std::ffi::c_void, len) };
        let ok = match map_for(self.base) {
            Some(map) => map.commit_range(at, len, commit),
            None => commit(at, len),
        };
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if !ok {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to commit pages of the arena; the hand-out is refused"
            );
            return false;
        }
        add(COMMITS, 1);
        COMMITTED.fetch_add(len as u64, Relaxed);
        true
    }

    /// The `pages` committed pages from `page`, of a block that goes back
    /// to the free ones, go back to the system. Refused (said): they stay
    /// committed and counted, a later hand-out's commit finds them so, and
    /// the count of committed bytes runs high by them from then on.
    pub(super) fn decommit(&self, page: u32, pages: u32) {
        Self::decommit_at(self.base, page, pages);
    }

    pub(super) fn decommit_at(base: usize, page: u32, pages: u32) {
        let _zone = vesuvite_tracy::zone_fine!("streamed: arena pages decommitted");
        let started = std::time::Instant::now();
        let (at, len) = (base + page as usize * PAGE, pages as usize * PAGE);
        // In progress from before the pages are held busy until the function ends: a claim taken anywhere between reads as released, never as a hole.
        let _release = crate::titleread::begin_release(at, at + len);
        // SAFETY: pages of the arena's reservation that nothing is handed out in and no storage read writes (`give`, `settle`).
        let decommit = || unsafe { crate::os::decommit(at as *mut std::ffi::c_void, len) };
        let done = match map_for(base) {
            Some(map) => map.decommit_range(at, len, decommit),
            None => decommit(),
        };
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if !done {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to decommit pages of the arena; they stay committed"
            );
            return;
        }
        add(DECOMMITS, 1);
        COMMITTED.fetch_sub(len as u64, Relaxed);
    }
}

#[cfg(test)]
mod commit_map_tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;

    /// Marks `[page, page + pages)` of `map` committed by a commit the host made.
    fn mark(map: &CommitMap, page: u32, pages: u32) -> bool {
        map.commit_range(map.base + page as usize * map.page(), pages as usize * map.page(), |_, _| true)
    }

    /// A decommit of `[at, at + len)` the host did.
    fn decommitted(map: &CommitMap, at: usize, len: usize) {
        assert!(map.decommit_range(at, len, || true));
    }

    /// A wait for a busy page that says so once on `tx`, then spins.
    fn waiting(tx: mpsc::Sender<()>) -> impl FnMut() {
        let mut told = false;
        move || {
            if !told {
                told = true;
                tx.send(()).expect("the holder listens");
            }
            std::hint::spin_loop();
        }
    }

    #[test]
    fn commit_map_ranges_span_word_boundaries_and_refuse_overruns() {
        const BASE: usize = 0x10_0000;
        let map = CommitMap::new(BASE, PAGE, 130);
        assert!(map.all(5, 0), "an empty range is vacuously committed");
        assert!(mark(&map, 60, 69));
        assert!(map.all(60, 69) && map.all(63, 2) && map.all(64, 64));
        assert!(!map.all(59, 2) && !map.all(129, 1) && !map.all(60, 70));
        decommitted(&map, BASE + 64 * PAGE, PAGE);
        assert!(!map.all(60, 69) && map.all(60, 4) && map.all(65, 64));
        assert!(!map.all(129, 2) && !map.all(u32::MAX, 2), "a range past the map or past u32 is not committed");
    }

    #[test]
    fn commit_map_generalises_over_page_size() {
        const BASE: usize = 0x40_0000;
        let (small, big) = (CommitMap::new(BASE, 4 << 10, 64), CommitMap::new(BASE, PAGE, 4));
        assert_eq!((small.page(), big.page()), (4 << 10, PAGE));
        assert_eq!(small.span(), big.span(), "64 small pages cover what 4 big ones do");
        assert!(small.commit_range(BASE + 0x1800, 0x1000, |_, _| true));
        assert!(big.commit_range(BASE + 0x1800, 0x1000, |_, _| true));
        assert_eq!(small.committed(BASE + 0x1000, 0x2000), Some(true), "two small pages met");
        assert_eq!(small.committed(BASE, 0x2000), Some(false));
        assert_eq!(big.committed(BASE, PAGE), Some(true), "the one big page met");
        assert_eq!(big.committed(BASE, PAGE + 1), Some(false));
        let mut made = Vec::new();
        assert!(small.commit_range(BASE - 0x1000, 0x2000, |at, len| {
            made.push((at, len));
            true
        }));
        assert_eq!(made, [(BASE - 0x1000, 0x2000)], "one commit of the whole range, the part before the map with it");
        assert_eq!(small.committed(BASE, 0x1000), Some(true), "a range overrunning the map's start marks its part inside");
        assert_eq!(small.committed(BASE - 1, 2), None, "not wholly inside");
        decommitted(&big, BASE + PAGE - 1, 2);
        assert_eq!((big.committed(BASE, 1), big.committed(BASE + PAGE, 1)), (Some(false), Some(false)), "a decommit meeting two pages takes both");
        decommitted(&small, BASE + 0x1fff, 0);
        assert_eq!(small.committed(BASE + 0x1000, 0x1000), Some(true), "an empty range decommits nothing");
    }

    #[test]
    fn a_range_commit_commits_the_whole_range_and_keeps_committed_pages_readable() {
        const BASE: usize = 0x50_0000;
        let map = CommitMap::new(BASE, 4 << 10, 8);
        assert!(map.commit_range(BASE + 0x1000, 0x1000, |_, _| true));
        assert!(map.commit_range(BASE + 0x4000, 0x1000, |_, _| true));
        let mut made = Vec::new();
        assert!(map.commit_range(BASE, 0x6000, |at, len| {
            assert_eq!(map.committed(BASE + 0x1000, 0x1000), Some(true), "a committed page in the range never reads as uncommitted");
            assert_eq!(map.committed(BASE + 0x2000, 0x1000), Some(false), "a page committed for the first time is not yet");
            made.push((at - BASE, len));
            true
        }));
        assert_eq!(made, [(0, 0x6000)], "committed pages too: their access may have been taken behind the map's back");
        assert_eq!(map.committed(BASE, 0x6000), Some(true));
        let mut tried = Vec::new();
        assert!(!map.commit_range(BASE + 0x5000, 0x3000, |at, len| {
            tried.push((at - BASE, len));
            false
        }));
        assert_eq!(tried, [(0x5000, 0x3000)]);
        assert_eq!(map.committed(BASE + 0x5000, 0x1000), Some(true), "a refused commit leaves a committed page committed");
        assert_eq!(map.committed(BASE + 0x6000, 0x1000), Some(false), "and marks nothing");
        assert!(map.commit_range(BASE + 0x6000, 0x1000, |_, _| true), "and holds nothing busy");
    }

    #[test]
    fn a_repeat_commit_keeps_a_committed_page_resident() {
        const BASE: usize = 0x94_0000;
        let map = CommitMap::new(BASE, 4 << 10, 4);
        let at = BASE + 0x1000;
        assert!(map.commit_page(at, || true));
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel::<()>();
        let map = &map;
        std::thread::scope(|s| {
            let second = s.spawn(move || {
                map.commit_page(at + 0x10, || {
                    paused_tx.send(()).expect("the reader listens");
                    resume_rx.recv().expect("the reader resumes the commit");
                    true
                })
            });
            paused_rx.recv().expect("the second commit is paused inside the host's commit");
            assert_eq!(map.committed(at, 0x1000), Some(true), "a committed page being committed again stays readable");
            resume_tx.send(()).expect("the commit waits");
            assert!(second.join().expect("the second commit"));
        });
        assert_eq!(map.committed(at, 0x1000), Some(true));
    }

    #[test]
    fn a_fault_commit_marks_its_page_and_a_refused_one_keeps_its_mark() {
        const BASE: usize = 0x90_0000;
        let map = CommitMap::new(BASE, 4 << 10, 4);
        let at = BASE + 0x1000;
        assert!(map.commit_page(at + 8, || {
            assert_eq!(map.committed(at, 0x1000), Some(false), "busy while the host commits");
            true
        }));
        assert_eq!(map.committed(at, 0x1000), Some(true));
        assert!(!map.commit_page(at, || false));
        assert_eq!(map.committed(at, 0x1000), Some(true), "a refused commit leaves a committed page committed");
        assert!(!map.commit_page(at + 0x1000, || false));
        assert_eq!(map.committed(at + 0x1000, 0x1000), Some(false), "a refused commit marks nothing");
        assert!(map.commit_page(BASE - 1, || true), "outside the map: committed, nothing marked");
    }

    #[test]
    fn a_fault_during_a_decommit_waits_and_commits_after_it() {
        const BASE: usize = 0x91_0000;
        let map = CommitMap::new(BASE, 4 << 10, 4);
        let at = BASE + 0x2000;
        let host = AtomicBool::new(true);
        let order = Mutex::new(Vec::new());
        assert!(map.commit_range(at, 0x1000, |_, _| true));
        let (decommitted_tx, decommitted_rx) = mpsc::channel();
        let (blocked_tx, blocked_rx) = mpsc::channel();
        let (map, host, order) = (&map, &host, &order);
        std::thread::scope(|s| {
            s.spawn(move || {
                decommitted_rx.recv().expect("the decommit ran");
                let commit = || {
                    order.lock().unwrap().push("commit");
                    host.store(true, SeqCst);
                    true
                };
                assert!(map.commit_page_waiting(at + 0x10, commit, waiting(blocked_tx)));
            });
            assert!(map.decommit_range(at, 0x1000, || {
                host.store(false, SeqCst);
                order.lock().unwrap().push("decommit");
                decommitted_tx.send(()).expect("the fault listens");
                blocked_rx.recv().expect("the fault waits for the page");
                true
            }));
        });
        assert_eq!(*order.lock().unwrap(), ["decommit", "commit"], "the fault's commit waited for the decommit's mark");
        assert!(host.load(SeqCst), "the host has the page committed");
        assert_eq!(map.committed(at, 0x1000), Some(true), "and so does the map");
    }

    #[test]
    fn a_release_stamped_during_a_fault_commit_neither_blocks_nor_unmarks_it() {
        const BASE: usize = 0x92_0000;
        let map = CommitMap::new(BASE, 4 << 10, 4);
        let at = BASE + 0x1000;
        assert!(map.commit_page(at, || {
            map.stamp(at, at + 0x1000, 42);
            true
        }));
        assert_eq!(map.committed(at, 0x1000), Some(true), "the stamp left the commit to be marked");
        assert!(map.stamped_since(at, at + 0x1000, 41), "and the commit's mark kept the stamp");
    }

    #[test]
    fn a_decommit_during_a_fault_commit_waits_and_decommits_after_it() {
        const BASE: usize = 0x93_0000;
        let map = CommitMap::new(BASE, 4 << 10, 4);
        let at = BASE + 0x3000;
        let host = AtomicBool::new(false);
        let order = Mutex::new(Vec::new());
        let (committed_tx, committed_rx) = mpsc::channel();
        let (blocked_tx, blocked_rx) = mpsc::channel();
        let (map, host, order) = (&map, &host, &order);
        std::thread::scope(|s| {
            s.spawn(move || {
                committed_rx.recv().expect("the fault's commit ran");
                let decommit = || {
                    order.lock().unwrap().push("decommit");
                    host.store(false, SeqCst);
                    true
                };
                assert!(map.decommit_range_waiting(at, 0x1000, decommit, waiting(blocked_tx)));
            });
            assert!(map.commit_page(at + 0x20, || {
                order.lock().unwrap().push("commit");
                host.store(true, SeqCst);
                committed_tx.send(()).expect("the decommit listens");
                blocked_rx.recv().expect("the decommit waits for the page");
                true
            }));
        });
        assert_eq!(*order.lock().unwrap(), ["commit", "decommit"], "the decommit waited for the fault's mark");
        assert!(!host.load(SeqCst), "the host has the page decommitted");
        assert_eq!(map.committed(at, 0x1000), Some(false), "and so does the map");
    }

    #[test]
    fn a_refused_decommit_over_mixed_residency_restores_each_page() {
        const BASE: usize = 0xA0_0000;
        let map = CommitMap::new(BASE, 4 << 10, 4);
        assert!(map.commit_range(BASE, 0x1000, |_, _| true));
        assert!(map.commit_range(BASE + 0x2000, 0x1000, |_, _| true));
        assert!(!map.decommit_range(BASE, 0x3000, || {
            assert_eq!(map.committed(BASE, 0x1000), Some(false), "a page being decommitted is not committed");
            false
        }));
        assert_eq!(map.committed(BASE, 0x1000), Some(true), "committed before: committed again");
        assert_eq!(map.committed(BASE + 0x1000, 0x1000), Some(false), "not committed before: stays so");
        assert_eq!(map.committed(BASE + 0x2000, 0x1000), Some(true));
        assert_eq!(map.committed(BASE + 0x3000, 0x1000), Some(false), "past the range");
        decommitted(&map, BASE, 0x4000);
        assert_eq!(map.committed(BASE, 0x4000), Some(false));
    }

    #[test]
    fn stamped_since_is_exact_per_page() {
        const BASE: usize = 0x80_0000;
        let map = CommitMap::new(BASE, 4 << 10, 16);
        assert!(!map.stamped_since(BASE, BASE + 16 * 0x1000, 0), "never stamped");
        map.stamp(BASE + 0x2000, BASE + 0x3000, 7);
        assert!(map.stamped_since(BASE + 0x2fff, BASE + 0x3000, 6));
        assert!(!map.stamped_since(BASE + 0x2000, BASE + 0x3000, 7), "stamped at the epoch, not after it");
        assert!(!map.stamped_since(BASE + 0x1000, BASE + 0x2000, 0), "the page below");
        assert!(!map.stamped_since(BASE + 0x3000, BASE + 0x4000, 0), "the page above");
        map.stamp(BASE + 0x2000, BASE + 0x2001, 5);
        assert!(map.stamped_since(BASE + 0x2000, BASE + 0x2001, 6), "an older stamp never lowers a page's generation");
        map.stamp(BASE - 0x1000, BASE + 0x1, 9);
        assert!(map.stamped_since(BASE, BASE + 1, 8), "a stamp overrunning the map dates its part inside");
        assert!(!map.stamped_since(BASE - 0x1000, BASE, 0), "outside the map nothing is stamped");
        map.stamp(BASE + 0x5000, BASE + 0x5000, 11);
        assert!(!map.stamped_since(BASE, BASE + 16 * 0x1000, 9), "an empty stamp dates nothing");
        assert!(map.commit_range(BASE + 0x2000, 0x1000, |_, _| true));
        assert!(map.stamped_since(BASE + 0x2000, BASE + 0x2001, 6) && map.committed(BASE + 0x2000, 0x1000) == Some(true), "a commit keeps the epoch");
    }

    #[test]
    fn a_disabled_map_answers_none_and_marks_nothing() {
        const BASE: usize = 0xC0_0000;
        let map = CommitMap::new(BASE, 4 << 10, 8);
        assert!(map.commit_range(BASE, 0x2000, |_, _| true));
        assert_eq!(map.committed(BASE, 0x1000), Some(true));
        map.disable();
        assert_eq!(map.committed(BASE, 0x1000), None);
        assert_eq!(map.committed(BASE + 0x4000, 0x1000), None);
        let mut made = Vec::new();
        assert!(map.commit_range(BASE, 0x3000, |at, len| {
            made.push((at, len));
            true
        }));
        assert_eq!(made, [(BASE, 0x3000)], "untracked: the whole range in one commit");
        map.stamp(BASE, BASE + 1, 3);
        assert!(map.stamped_since(BASE, BASE + 1, 2), "a disabled map's generations stay exact");
    }

    #[cfg(target_os = "linux")]
    fn arena() -> usize {
        static BASE: OnceLock<usize> = OnceLock::new();
        *BASE.get_or_init(|| {
            // SAFETY: an anonymous mapping of the test process's own, never unmapped.
            let at = unsafe {
                libc::mmap(std::ptr::null_mut(), 4 * PAGE, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
            };
            assert_ne!(at, libc::MAP_FAILED);
            init_commit_map(at as usize, 4);
            at as usize
        })
    }

    /// The tests that commit pages of the one arena take turns: each asserts what the commit map says of ranges the others touch.
    #[cfg(target_os = "linux")]
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static TURN: Mutex<()> = Mutex::new(());
        TURN.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn claim_taken_during_decommit_between_notes_returns_released() {
        use crate::titleread::{Readout, Site, begin_release, read_resident_since, release_epoch};
        let _turn = serial();
        let base = arena();
        let st = State::new(base, 4);
        let (page, at) = (3, base + 3 * PAGE);
        assert!(st.commit(page, 1));
        let guard = begin_release(at, at + PAGE);
        let mut buf = [0xA5u8; 8];
        let epoch = release_epoch();
        let refused = map_for(base).expect("the arena's map").decommit_range(at, PAGE, || {
            assert_eq!(committed(at, PAGE), Some(false), "being decommitted: a bare residency check would call it a hole");
            assert_eq!(read_resident_since(epoch, at, &mut buf, Site::TextureRuns), Readout::Released, "a claim begun between the two notes");
            false
        });
        assert!(!refused);
        assert_eq!(buf, [0xA5; 8], "nothing was read");
        drop(guard);
        assert_eq!(read_resident_since(epoch, at, &mut buf, Site::TextureRuns), Readout::Released, "the second note postdates that claim");
        State::decommit_at(base, page, 1);
        assert_eq!(read_resident_since(release_epoch(), at, &mut buf, Site::TextureRuns), Readout::NotCommitted, "a claim taken after the decommit is sparse absence");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn commit_map_sets_on_commit_and_clears_before_decommit() {
        let _turn = serial();
        let base = arena();
        let st = State::new(base, 4);
        assert_eq!(committed(base, 4 * PAGE), Some(false));
        assert!(st.commit(1, 2));
        assert_eq!(committed(base + PAGE, 2 * PAGE), Some(true));
        assert_eq!(committed(base + PAGE + 5, 1), Some(true));
        assert_eq!(committed(base + 3 * PAGE - 1, 1), Some(true));
        assert_eq!(committed(base, PAGE), Some(false));
        assert_eq!(committed(base, 3 * PAGE), Some(false), "one uncommitted page in the range");
        assert_eq!(committed(base + 2 * PAGE, 2 * PAGE), Some(false));
        let epoch = crate::titleread::release_epoch();
        State::decommit_at(base, 1, 2);
        assert_eq!(committed(base + PAGE, 2 * PAGE), Some(false));
        assert_eq!(committed(base, 4 * PAGE), Some(false));
        assert!(crate::titleread::released_since(epoch, base + 2 * PAGE, base + 2 * PAGE + 1), "a read across the decommit is refused");
        assert!(crate::titleread::release_epoch() >= epoch + 2, "noted before and after the pages went");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn committed_is_none_outside_the_arena() {
        let base = arena();
        assert_eq!(committed(base, 0), None, "an empty range");
        assert_eq!(committed(base - 1, 2), None, "starts before the arena");
        assert_eq!(committed(base + 4 * PAGE, 1), None, "starts at the arena's end");
        assert_eq!(committed(base + 3 * PAGE, PAGE + 1), None, "ends past the arena");
        assert_eq!(committed(usize::MAX, 2), None, "overflows the address space");
        assert_eq!(committed(base, usize::MAX), None);
        assert!(committed(base, 4 * PAGE).is_some(), "the whole arena is inside");
    }
}
