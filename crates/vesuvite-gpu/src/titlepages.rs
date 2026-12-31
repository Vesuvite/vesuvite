//! One owner per page of title memory: the runs not backed by plain title memory, by kind; an import's or a placement's backing is released only behind its `reclaim::HOST` ticket, and the run keeps its pages until then.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::{self, AcqRel}};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::reclaim::{HOST, ReclaimEpoch, Reclaimed, release};

/// Set once any run was discarded, never cleared: until then [`discarded_meets`] answers without the lock.
static EVER_DISCARDED: AtomicBool = AtomicBool::new(false);

/// The smallest page a run is made of.
const PAGE: usize = 0x1000;

/// What backs a page of title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backing {
    /// Plain title memory, copied to the card by upload: every page no run holds.
    Title = 0,
    /// Title pages imported as a host buffer the GPU reads in place.
    HostImport = 1,
    /// Card memory mapped at the title's address.
    Placed = 2,
    /// No system backing: the card holds the only copy, and a touch is an error.
    Discarded = 3,
}

impl Backing {
    pub const ALL: [Self; 4] = [Self::Title, Self::HostImport, Self::Placed, Self::Discarded];

    /// The alignment of a run's ends: whole 4 KiB pages, whole 64 KiB blocks for a placed mapping.
    pub const fn granule(self) -> usize {
        match self {
            Self::Placed => 0x1_0000,
            _ => PAGE,
        }
    }
}

/// A backing held by an object until its release: [`register`]ed, given up through [`retire`] or [`ended`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Held {
    HostImport,
    Placed,
}

impl From<Held> for Backing {
    fn from(held: Held) -> Self {
        match held {
            Held::HostImport => Self::HostImport,
            Held::Placed => Self::Placed,
        }
    }
}

/// The object whose Drop releases a held run's backing (the import, the placed mapping).
pub type Keep = Box<dyn Send>;

/// What waits for the held runs over a range to be released ([`when_unheld`]).
pub type Then = Box<dyn FnOnce() + Send>;

/// Why a run was not registered: its pages stay plain title memory, on the copy path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    Empty,
    /// An end off the backing's [`Backing::granule`].
    Unaligned,
    /// A page already has an owner, of this kind (one that is being released included).
    Overlaps(Backing),
}

/// A registered held run, for its [`retire`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RunId {
    start: usize,
    serial: u64,
}

/// The registry's state, for the report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Runs per [`Backing`] (the `Title` slot stays 0: plain memory is not registered).
    pub runs: [usize; 4],
    /// Their bytes, the same way.
    pub bytes: [u64; 4],
    /// Held runs whose backing waits for its ticket.
    pub retiring: usize,
    /// Bytes not discarded since the start because a held run owns them.
    pub held_back: u64,
}

struct HeldRun {
    kind: Held,
    serial: u64,
    /// `None` once retiring: the backing waits in the epoch.
    keep: Option<Keep>,
    waiters: Vec<Arc<Waiter>>,
}

enum Owner {
    Discarded,
    Held(HeldRun),
}

struct Run {
    end: usize,
    owner: Owner,
}

impl Run {
    fn backing(&self) -> Backing {
        match &self.owner {
            Owner::Discarded => Backing::Discarded,
            Owner::Held(h) => h.kind.into(),
        }
    }

    fn held(&self) -> bool {
        matches!(self.owner, Owner::Held(_))
    }
}

/// A [`when_unheld`] call: `then` runs when the last of the runs it waits for is released.
struct Waiter {
    left: AtomicUsize,
    then: Mutex<Option<Then>>,
}

impl Waiter {
    fn done(&self) {
        if self.left.fetch_sub(1, AcqRel) == 1 {
            let then = self.then.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(then) = then {
                then();
            }
        }
    }
}

struct Inner {
    runs: BTreeMap<usize, Run>,
    serial: u64,
    held_back: u64,
}

impl Inner {
    /// The starts of the runs that meet `[a, b)`, in address order.
    fn meeting(&self, a: usize, b: usize) -> Vec<usize> {
        let before = self.runs.range(..a).next_back().filter(|(_, r)| r.end > a).map(|(&s, _)| s);
        before.into_iter().chain(self.runs.range(a..b).map(|(&s, _)| s)).collect()
    }

    /// The parts of `[a, b)` no discarded run covers, in order.
    fn undiscarded(&self, a: usize, b: usize) -> Vec<(usize, usize)> {
        let mut gaps = Vec::new();
        let mut at = a;
        for s in self.meeting(a, b) {
            let run = &self.runs[&s];
            if !matches!(run.owner, Owner::Discarded) {
                continue;
            }
            if s > at {
                gaps.push((at, s));
            }
            at = at.max(run.end);
        }
        if at < b {
            gaps.push((at, b));
        }
        gaps
    }

    /// The discarded runs on `[a, b)` end there; the parts of them outside it stay discarded.
    fn carve_discarded(&mut self, a: usize, b: usize) {
        for s in self.meeting(a, b) {
            let Some(run) = self.runs.get(&s) else { continue };
            if run.held() {
                continue;
            }
            let e = run.end;
            self.runs.remove(&s);
            if s < a {
                self.runs.insert(s, Run { end: a, owner: Owner::Discarded });
            }
            if e > b {
                self.runs.insert(b, Run { end: e, owner: Owner::Discarded });
            }
        }
    }

    /// `[a, b)`, which meets no held run, is discarded: merged with the discarded runs it meets or touches.
    fn insert_discarded(&mut self, a: usize, b: usize) {
        EVER_DISCARDED.store(true, Ordering::SeqCst);
        let touching: Vec<usize> = self
            .runs
            .range(..=b)
            .rev()
            .take_while(|(_, r)| r.end >= a)
            .filter(|(_, r)| !r.held())
            .map(|(&s, _)| s)
            .collect();
        let (mut lo, mut hi) = (a, b);
        for s in touching {
            if let Some(r) = self.runs.remove(&s) {
                lo = lo.min(s);
                hi = hi.max(r.end);
            }
        }
        self.runs.insert(lo, Run { end: hi, owner: Owner::Discarded });
    }
}

/// The runs of title memory with an owner other than plain title memory; its lock is a leaf: no backing is dropped and no waiter runs under it.
pub(crate) struct Registry {
    inner: Mutex<Inner>,
    /// Told of each range released or discarded before its content goes (`crate::titleread::note_release`).
    note: fn(usize, usize),
}

/// A held run's backing on its way out: its Drop, after the run's ticket, releases the backing, then frees the run's pages, then runs what waited.
struct Retiring {
    registry: &'static Registry,
    start: usize,
    serial: u64,
    keep: Option<Keep>,
}

impl Drop for Retiring {
    fn drop(&mut self) {
        drop(self.keep.take());
        for waiter in self.registry.remove(self.start, self.serial) {
            waiter.done();
        }
    }
}

impl Registry {
    pub(crate) const fn new() -> Self {
        Self::noting(crate::titleread::note_release)
    }

    const fn noting(note: fn(usize, usize)) -> Self {
        Self { inner: Mutex::new(Inner { runs: BTreeMap::new(), serial: 0, held_back: 0 }), note }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `[start, end)` is backed by `kind`, held by `keep`, until its [`Self::retire`] or [`Self::ended`]; refused, with `keep` given back, when a page has an owner already.
    pub(crate) fn register(&self, start: usize, end: usize, kind: Held, keep: Keep) -> Result<RunId, (Refused, Keep)> {
        let granule = Backing::from(kind).granule();
        if start >= end {
            return Err((Refused::Empty, keep));
        }
        if start % granule != 0 || end % granule != 0 {
            return Err((Refused::Unaligned, keep));
        }
        let mut inner = self.lock();
        if let Some(s) = inner.meeting(start, end).first() {
            let owner = inner.runs[s].backing();
            drop(inner);
            return Err((Refused::Overlaps(owner), keep));
        }
        inner.serial += 1;
        let serial = inner.serial;
        let held = HeldRun { kind, serial, keep: Some(keep), waiters: Vec::new() };
        inner.runs.insert(start, Run { end, owner: Owner::Held(held) });
        Ok(RunId { start, serial })
    }

    /// `pages` (sorted, apart) are offered to `give`, which drops their content and says whether the system took it; the pieces a held run owns are kept and never offered. Each piece is a discarded run, and its release noted, before `give` runs, so no read sees its dropped content as bytes; a piece `give` refuses is plain title memory again. `give` runs under the lock, so it takes no lock of its own.
    pub(crate) fn discard(&self, pages: &[(usize, usize)], mut give: impl FnMut(usize, usize) -> bool) {
        let mut inner = self.lock();
        for &(a, b) in pages {
            if a >= b {
                continue;
            }
            let held: Vec<(usize, usize)> = inner
                .meeting(a, b)
                .into_iter()
                .filter_map(|s| inner.runs[&s].held().then(|| (s, inner.runs[&s].end)))
                .collect();
            let mut pieces = Vec::with_capacity(held.len() + 1);
            let mut at = a;
            for (s, e) in held {
                if at < s {
                    pieces.push((at, s));
                }
                inner.held_back += (e.min(b) - s.max(a)) as u64;
                at = at.max(e);
            }
            if at < b {
                pieces.push((at, b));
            }
            for (p, q) in pieces {
                let fresh = inner.undiscarded(p, q);
                inner.insert_discarded(p, q);
                (self.note)(p, q);
                if !give(p, q - p) {
                    for (x, y) in fresh {
                        inner.carve_discarded(x, y);
                    }
                }
            }
        }
    }

    /// The title released, decommitted or handed back `[start, end)`: the discarded runs on its pages end, and every live held run meeting it retires whole behind a ticket of `epoch` after the batches `submitted` gives (asked only then).
    pub(crate) fn ended(&'static self, epoch: &ReclaimEpoch<Reclaimed>, submitted: impl FnOnce() -> [u64; 3], start: usize, end: usize) {
        if start >= end {
            return;
        }
        let (start, end) = (start / PAGE * PAGE, end.checked_next_multiple_of(PAGE).unwrap_or(usize::MAX));
        (self.note)(start, end);
        let mut retiring = Vec::new();
        {
            let mut inner = self.lock();
            for s in inner.meeting(start, end) {
                let Some(Run { owner: Owner::Held(h), .. }) = inner.runs.get_mut(&s) else { continue };
                if let Some(keep) = h.keep.take() {
                    retiring.push(Retiring { registry: self, start: s, serial: h.serial, keep: Some(keep) });
                }
            }
            inner.carve_discarded(start, end);
        }
        if !retiring.is_empty() {
            release(epoch.retire_now(submitted(), retiring.into_iter().map(Reclaimed::boxed)).ready);
        }
    }

    /// `run` gives up its pages: its backing is released, and its pages freed, once the lists live now and the batches of `submitted` are done; false if it is not live.
    pub(crate) fn retire(&'static self, epoch: &ReclaimEpoch<Reclaimed>, submitted: [u64; 3], run: RunId) -> bool {
        let keep = {
            let mut inner = self.lock();
            match inner.runs.get_mut(&run.start).map(|r| &mut r.owner) {
                Some(Owner::Held(h)) if h.serial == run.serial => h.keep.take(),
                _ => None,
            }
        };
        let Some(keep) = keep else { return false };
        let item = Retiring { registry: self, start: run.start, serial: run.serial, keep: Some(keep) };
        release(epoch.retire_now(submitted, [Reclaimed::boxed(item)]).ready);
        true
    }

    /// Runs `then` once no held run meets `[start, end)`: at once if none does, else after the backing of each one meeting it now is released; never blocks.
    pub(crate) fn when_unheld(&self, start: usize, end: usize, then: Then) {
        let then = {
            let mut inner = self.lock();
            let held: Vec<usize> = inner.meeting(start, end).into_iter().filter(|s| inner.runs[s].held()).collect();
            if held.is_empty() {
                Some(then)
            } else {
                let waiter = Arc::new(Waiter { left: AtomicUsize::new(held.len()), then: Mutex::new(Some(then)) });
                for s in held {
                    if let Some(Run { owner: Owner::Held(h), .. }) = inner.runs.get_mut(&s) {
                        h.waiters.push(waiter.clone());
                    }
                }
                None
            }
        };
        if let Some(then) = then {
            then();
        }
    }

    /// The held run at `start` registered as `serial` leaves; what waited for it is given back.
    fn remove(&self, start: usize, serial: u64) -> Vec<Arc<Waiter>> {
        let mut inner = self.lock();
        match inner.runs.get(&start).map(|r| &r.owner) {
            Some(Owner::Held(h)) if h.serial == serial => {}
            _ => return Vec::new(),
        }
        match inner.runs.remove(&start).map(|r| r.owner) {
            Some(Owner::Held(h)) => h.waiters,
            _ => Vec::new(),
        }
    }

    /// What backs the page holding `at`.
    pub(crate) fn backing(&self, at: usize) -> Backing {
        let inner = self.lock();
        inner.runs.range(..=at).next_back().filter(|(_, r)| r.end > at).map_or(Backing::Title, |(_, r)| r.backing())
    }

    /// Whether a discarded run meets `[start, end)`.
    pub(crate) fn discarded_meets(&self, start: usize, end: usize) -> bool {
        if start >= end || !EVER_DISCARDED.load(Ordering::SeqCst) {
            return false;
        }
        let inner = self.lock();
        inner.meeting(start, end).iter().any(|s| matches!(inner.runs[s].owner, Owner::Discarded))
    }

    /// The parts of `[start, end)` that were not given back, in order.
    pub(crate) fn kept(&self, start: usize, end: usize) -> Vec<(usize, usize)> {
        self.lock().undiscarded(start, end)
    }

    /// Whether a held run, live or retiring, meets `[start, end)`.
    pub(crate) fn holds(&self, start: usize, end: usize) -> bool {
        let inner = self.lock();
        inner.meeting(start, end).iter().any(|s| inner.runs[s].held())
    }

    /// Whether every page of `[start, end)` is plain title memory: no run of any kind meets it.
    pub(crate) fn plain(&self, start: usize, end: usize) -> bool {
        self.lock().meeting(start, end).is_empty()
    }

    pub(crate) fn report(&self) -> Report {
        let inner = self.lock();
        let mut report = Report { held_back: inner.held_back, ..Report::default() };
        for (&s, run) in &inner.runs {
            let kind = run.backing() as usize;
            report.runs[kind] += 1;
            report.bytes[kind] += (run.end - s) as u64;
            if matches!(&run.owner, Owner::Held(h) if h.keep.is_none()) {
                report.retiring += 1;
            }
        }
        report
    }
}

static REGISTRY: Registry = Registry::new();

/// The process's registry.
pub(crate) fn registry() -> &'static Registry {
    &REGISTRY
}

/// [`Registry::register`] in the process's registry.
pub fn register(start: usize, end: usize, kind: Held, keep: Keep) -> Result<RunId, (Refused, Keep)> {
    REGISTRY.register(start, end, kind, keep)
}

/// [`Registry::retire`] behind the host-wide epoch, after the batches submitted now.
pub fn retire(run: RunId) -> bool {
    REGISTRY.retire(&HOST, crate::frame::submitted(), run)
}

/// [`Registry::ended`] behind the host-wide epoch, after the batches submitted now.
pub fn ended(start: usize, end: usize) {
    REGISTRY.ended(&HOST, crate::frame::submitted, start, end);
}

/// [`Registry::when_unheld`] in the process's registry; `then` runs where the host-wide epoch's releases run.
pub fn when_unheld(start: usize, end: usize, then: Then) {
    REGISTRY.when_unheld(start, end, then);
}

/// [`Registry::backing`] in the process's registry.
pub fn backing(at: usize) -> Backing {
    REGISTRY.backing(at)
}

/// [`Registry::holds`] in the process's registry.
pub fn holds(start: usize, end: usize) -> bool {
    REGISTRY.holds(start, end)
}

/// [`Registry::kept`] in the process's registry.
pub(crate) fn kept(start: usize, end: usize) -> Vec<(usize, usize)> {
    REGISTRY.kept(start, end)
}

/// [`Registry::discarded_meets`] in the process's registry.
pub(crate) fn discarded_meets(start: usize, end: usize) -> bool {
    REGISTRY.discarded_meets(start, end)
}

/// [`Registry::plain`] in the process's registry.
pub fn plain(start: usize, end: usize) -> bool {
    REGISTRY.plain(start, end)
}

/// [`Registry::report`] of the process's registry.
pub fn report() -> Report {
    REGISTRY.report()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        static LOG: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
        static NOTED: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
    }

    fn noted(start: usize, end: usize) {
        NOTED.with(|n| n.borrow_mut().push((start, end)));
    }

    fn take_noted() -> Vec<(usize, usize)> {
        NOTED.with(|n| std::mem::take(&mut *n.borrow_mut()))
    }

    fn note(what: &'static str) {
        LOG.with(|l| l.borrow_mut().push(what));
    }

    fn log() -> Vec<&'static str> {
        LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }

    struct Backed(&'static str);

    impl Drop for Backed {
        fn drop(&mut self) {
            note(self.0);
        }
    }

    fn keep(what: &'static str) -> Keep {
        Box::new(Backed(what))
    }

    fn fresh() -> &'static Registry {
        Box::leak(Box::new(Registry::noting(noted)))
    }

    fn runs(r: &Registry) -> Vec<(usize, usize, Backing)> {
        r.lock().runs.iter().map(|(&s, run)| (s, run.end, run.backing())).collect()
    }

    fn discard_all(r: &Registry, pages: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut given = Vec::new();
        r.discard(pages, |a, len| {
            given.push((a, a + len));
            true
        });
        given
    }

    const BLOCK: usize = 0x1_0000;

    #[test]
    fn discarded_ranges_merge_when_they_meet_or_touch() {
        let r = fresh();
        discard_all(r, &[(0x10_0000, 0x10_2000), (0x10_4000, 0x10_5000)]);
        assert_eq!(runs(r), [(0x10_0000, 0x10_2000, Backing::Discarded), (0x10_4000, 0x10_5000, Backing::Discarded)]);
        discard_all(r, &[(0x10_2000, 0x10_4000)]);
        assert_eq!(runs(r), [(0x10_0000, 0x10_5000, Backing::Discarded)]);
        discard_all(r, &[(0x10_1000, 0x10_6000)]);
        assert_eq!(runs(r), [(0x10_0000, 0x10_6000, Backing::Discarded)]);
        assert_eq!(r.backing(0x10_5fff), Backing::Discarded);
        assert_eq!(r.backing(0x10_6000), Backing::Title);
        assert_eq!(r.backing(0xf_ffff), Backing::Title);
        let report = r.report();
        assert_eq!((report.runs, report.bytes[Backing::Discarded as usize]), ([0, 0, 0, 1], 0x6000));
    }

    #[test]
    fn an_end_splits_a_discarded_run_and_keeps_both_sides() {
        static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
        let r = fresh();
        discard_all(r, &[(0x20_0000, 0x20_8000)]);
        r.ended(&EPOCH, || [0; 3], 0x20_2000, 0x20_3000);
        assert_eq!(runs(r), [(0x20_0000, 0x20_2000, Backing::Discarded), (0x20_3000, 0x20_8000, Backing::Discarded)]);
        r.ended(&EPOCH, || [0; 3], 0x1f_0000, 0x20_1000);
        r.ended(&EPOCH, || [0; 3], 0x20_7000, 0x30_0000);
        assert_eq!(runs(r), [(0x20_1000, 0x20_2000, Backing::Discarded), (0x20_3000, 0x20_7000, Backing::Discarded)]);
        r.ended(&EPOCH, || [0; 3], 0x20_5000, 0x20_5000);
        r.ended(&EPOCH, || [0; 3], 0x20_4100, 0x20_4180);
        assert_eq!(
            runs(r),
            [(0x20_1000, 0x20_2000, Backing::Discarded), (0x20_3000, 0x20_4000, Backing::Discarded), (0x20_5000, 0x20_7000, Backing::Discarded)],
            "a release inside a page ends the whole page"
        );
        r.ended(&EPOCH, || [0; 3], 0, usize::MAX);
        assert!(runs(r).is_empty());
    }

    #[test]
    fn discarded_meets_fast_path_and_after_discard() {
        let r = fresh();
        assert!(!r.discarded_meets(0x70_0000, 0x70_2000), "an empty registry has nothing discarded");
        assert!(!r.discarded_meets(0x70_1000, 0x70_1000), "an empty range meets nothing");
        discard_all(r, &[(0x70_0000, 0x70_2000)]);
        assert!(EVER_DISCARDED.load(Ordering::Acquire));
        assert!(r.discarded_meets(0x70_0000, 0x70_2000));
        assert!(r.discarded_meets(0x6f_f000, 0x70_0001), "one byte into the run");
        assert!(r.discarded_meets(0x70_1fff, 0x71_0000));
        assert!(!r.discarded_meets(0x6f_0000, 0x70_0000), "ending where the run starts");
        assert!(!r.discarded_meets(0x70_2000, 0x71_0000), "starting where the run ends");
        assert!(!r.discarded_meets(0x70_1000, 0x70_0000), "a reversed range meets nothing");
        r.register(BLOCK * 0x71, BLOCK * 0x72, Held::Placed, keep("placed")).ok().expect("free pages");
        assert!(!r.discarded_meets(BLOCK * 0x71, BLOCK * 0x72), "a held run is not discarded");
        assert!(!discarded_meets(0x70_1000, 0x70_1000), "the process's registry also answers an empty range at once");
    }

    #[test]
    fn a_refused_give_leaves_the_pages_plain_title_memory() {
        let r = fresh();
        r.discard(&[(0x30_0000, 0x30_2000), (0x30_4000, 0x30_5000)], |a, _| a != 0x30_0000);
        assert_eq!(runs(r), [(0x30_4000, 0x30_5000, Backing::Discarded)]);
        assert_eq!(r.backing(0x30_0000), Backing::Title);
    }

    #[test]
    fn a_piece_is_noted_discarded_before_its_content_goes_and_a_refused_give_undoes_only_its_new_pages() {
        let r = fresh();
        discard_all(r, &[(0xb0_1000, 0xb0_2000), (0xb0_4000, 0xb0_5000)]);
        take_noted();
        let mut offered = Vec::new();
        r.discard(&[(0xb0_0000, 0xb0_3000)], |a, len| {
            assert!(EVER_DISCARDED.load(Ordering::SeqCst), "no reader takes the fast path once the content may go");
            assert_eq!(take_noted(), [(a, a + len)], "a read running across the give is refused");
            offered.push((a, a + len));
            false
        });
        assert_eq!(offered, [(0xb0_0000, 0xb0_3000)]);
        assert_eq!(
            runs(r),
            [(0xb0_1000, 0xb0_2000, Backing::Discarded), (0xb0_4000, 0xb0_5000, Backing::Discarded)],
            "the refused piece is plain memory again; what was discarded before stays so"
        );
        discard_all(r, &[(0xb0_2000, 0xb0_4000)]);
        assert_eq!(runs(r), [(0xb0_1000, 0xb0_5000, Backing::Discarded)]);
        take_noted();
        r.ended(&HOST, || [0; 3], 0xb0_3000, 0xb0_3001);
        assert_eq!(take_noted(), [(0xb0_3000, 0xb0_4000)], "an end is noted for the whole page");
        assert_eq!(runs(r), [(0xb0_1000, 0xb0_3000, Backing::Discarded), (0xb0_4000, 0xb0_5000, Backing::Discarded)]);
    }

    #[test]
    fn registration_refuses_overlap_bad_alignment_and_empty_ranges_and_gives_keep_back() {
        let r = fresh();
        log();
        discard_all(r, &[(0x40_0000, 0x40_1000)]);
        let id = r.register(BLOCK * 0x50, BLOCK * 0x52, Held::Placed, keep("placed")).ok().expect("free pages");
        assert_eq!(id.start, BLOCK * 0x50);
        let refuse = |a, b, kind| r.register(a, b, kind, keep("refused")).err().map(|(why, _)| why);
        assert_eq!(refuse(0x40_0000, 0x40_2000, Held::HostImport), Some(Refused::Overlaps(Backing::Discarded)));
        assert_eq!(refuse(BLOCK * 0x51, BLOCK * 0x51 + PAGE, Held::HostImport), Some(Refused::Overlaps(Backing::Placed)));
        assert_eq!(refuse(BLOCK * 0x4f + PAGE, BLOCK * 0x50 + PAGE, Held::HostImport), Some(Refused::Overlaps(Backing::Placed)));
        assert_eq!(refuse(BLOCK * 0x60 + PAGE, BLOCK * 0x61, Held::Placed), Some(Refused::Unaligned));
        assert_eq!(refuse(PAGE * 3 + 1, PAGE * 4, Held::HostImport), Some(Refused::Unaligned));
        assert_eq!(refuse(PAGE * 4, PAGE * 4, Held::HostImport), Some(Refused::Empty));
        assert_eq!(log(), ["refused"; 6], "each refused keep was handed back, then dropped by the caller");
        assert!(r.register(BLOCK * 0x52, BLOCK * 0x52 + PAGE, Held::HostImport, keep("import")).is_ok(), "touching is not meeting");
        assert!(r.holds(BLOCK * 0x51, BLOCK * 0x51 + 1));
        assert!(!r.holds(0x40_0000, 0x40_1000), "discarded runs are not held");
        assert!(!r.plain(0x40_0000, 0x40_1000), "but neither are they plain title memory");
        assert!(!r.plain(BLOCK * 0x4f, BLOCK * 0x50 + 1));
        assert!(r.plain(BLOCK * 0x4f, BLOCK * 0x50), "touching is not meeting");
        assert_eq!(r.backing(BLOCK * 0x52), Backing::HostImport);
    }

    #[test]
    fn discards_skip_the_pages_a_held_run_owns() {
        let r = fresh();
        r.register(0x60_2000, 0x60_3000, Held::HostImport, keep("a")).ok().expect("free");
        r.register(0x60_5000, 0x60_7000, Held::HostImport, keep("b")).ok().expect("free");
        let given = discard_all(r, &[(0x60_0000, 0x60_6000)]);
        assert_eq!(given, [(0x60_0000, 0x60_2000), (0x60_3000, 0x60_5000)]);
        assert_eq!(
            runs(r),
            [
                (0x60_0000, 0x60_2000, Backing::Discarded),
                (0x60_2000, 0x60_3000, Backing::HostImport),
                (0x60_3000, 0x60_5000, Backing::Discarded),
                (0x60_5000, 0x60_7000, Backing::HostImport),
            ]
        );
        assert_eq!(r.report().held_back, 0x2000);
        assert!(discard_all(r, &[(0x60_2000, 0x60_3000)]).is_empty());
        assert_eq!(r.report().held_back, 0x3000);
    }

    #[test]
    fn a_retired_run_keeps_its_pages_till_its_ticket_is_reached_and_releases_its_backing_first() {
        static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
        let r = fresh();
        log();
        let id = r.register(0x70_0000, 0x70_4000, Held::HostImport, keep("backing")).ok().expect("free");
        let live = EPOCH.begin();
        r.when_unheld(0x70_1000, 0x70_2000, Box::new(|| note("decommit")));
        assert!(r.retire(&EPOCH, [3, 0, 1], id));
        assert!(!r.retire(&EPOCH, [3, 0, 1], id), "retired once");
        assert_eq!(r.report().retiring, 1);
        release(EPOCH.reap([3, 0, 0]).ready);
        assert!(log().is_empty(), "a list live at the retire");
        release(EPOCH.end(live).ready);
        assert!(log().is_empty(), "the copy queue's batch is in flight");
        let again = r.register(0x70_0000, 0x70_1000, Held::HostImport, keep("again")).err().map(|(why, _)| why);
        assert_eq!(again, Some(Refused::Overlaps(Backing::HostImport)), "address reuse waits for the release");
        assert_eq!(log(), ["again"]);
        assert!(r.holds(0x70_0000, 0x70_4000));
        release(EPOCH.reap([3, 0, 1]).ready);
        assert_eq!(log(), ["backing", "decommit"]);
        assert!(runs(r).is_empty());
        assert!(r.register(0x70_0000, 0x70_1000, Held::HostImport, keep("again")).is_ok());
    }

    #[test]
    fn what_waits_runs_at_once_with_nothing_held_and_after_the_last_of_several_releases() {
        static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
        let r = fresh();
        log();
        discard_all(r, &[(0x80_0000, 0x80_1000)]);
        r.when_unheld(0x80_0000, 0x90_0000, Box::new(|| note("at once")));
        assert_eq!(log(), ["at once"], "discarded runs hold nothing back");
        let a = r.register(0x81_0000, 0x82_0000, Held::Placed, keep("a")).ok().expect("free");
        let b = r.register(0x83_0000, 0x83_1000, Held::HostImport, keep("b")).ok().expect("free");
        r.when_unheld(0x80_0000, 0x90_0000, Box::new(|| note("both")));
        assert!(r.retire(&EPOCH, [5, 0, 0], b));
        assert!(r.retire(&EPOCH, [7, 0, 0], a));
        release(EPOCH.reap([5, 0, 0]).ready);
        assert_eq!(log(), ["b"], "one of two released");
        release(EPOCH.reap([7, 0, 0]).ready);
        assert_eq!(log(), ["a", "both"]);
    }

    #[test]
    fn an_end_retires_every_live_held_run_it_meets_whole_and_no_other() {
        static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
        let r = fresh();
        log();
        r.register(BLOCK * 0x90, BLOCK * 0x94, Held::Placed, keep("met")).ok().expect("free");
        r.register(BLOCK * 0x95, BLOCK * 0x96, Held::Placed, keep("apart")).ok().expect("free");
        discard_all(r, &[(BLOCK * 0x94, BLOCK * 0x95)]);
        let live = EPOCH.begin();
        r.ended(&EPOCH, || [2, 0, 0], BLOCK * 0x93, BLOCK * 0x95);
        assert_eq!(runs(r), [(BLOCK * 0x90, BLOCK * 0x94, Backing::Placed), (BLOCK * 0x95, BLOCK * 0x96, Backing::Placed)]);
        assert_eq!(r.report().retiring, 1);
        r.ended(&EPOCH, || [9, 0, 0], BLOCK * 0x90, BLOCK * 0x91);
        assert_eq!(r.report().retiring, 1, "a retiring run is not retired again");
        release(EPOCH.end(live).ready);
        assert!(log().is_empty());
        release(EPOCH.reap([2, 0, 0]).ready);
        assert_eq!(log(), ["met"]);
        assert_eq!(runs(r), [(BLOCK * 0x95, BLOCK * 0x96, Backing::Placed)]);
        assert_eq!(r.report().retiring, 0);
    }

    #[test]
    fn a_ticket_reached_at_the_retire_releases_at_once() {
        static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
        let r = fresh();
        log();
        let id = r.register(0xa0_0000, 0xa0_1000, Held::HostImport, keep("now")).ok().expect("free");
        assert!(r.retire(&EPOCH, [0; 3], id));
        assert_eq!(log(), ["now"]);
        assert_eq!(r.backing(0xa0_0000), Backing::Title);
    }
}
