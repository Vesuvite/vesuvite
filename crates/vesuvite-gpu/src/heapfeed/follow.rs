#[allow(unused_imports)]
use super::*;

/// The differing ranges being followed, under the check's lock: a range is
/// added at its list's submission ([`compare`]), every announcement queued
/// marks the runs whose first byte it covers ([`Follow::stated`]), and at
/// each flip the ranges whose runs are all stated, or whose
/// [`FOLLOW_FLIPS`] flips have passed, are settled ([`Follow::flipped`]).
#[cfg(feature = "diagnostics")]
pub(super) struct Follow {
    pub(super) ranges: Vec<Followed>,
    /// Each followed run's first byte, its range's place in `ranges` and
    /// its place in that range's runs; sorted by the first byte when
    /// `sorted`.
    pub(super) index: Vec<(usize, u32, u8)>,
    pub(super) sorted: bool,
    pub(super) next: u64,
}

#[cfg(feature = "diagnostics")]
impl Follow {
    pub(super) const fn new() -> Follow {
        Follow { ranges: Vec::new(), index: Vec::new(), sorted: true, next: 0 }
    }

    /// A differing range `[at, at + now.len())` of a list's reads at its
    /// submission: `runs` its first runs of differing bytes (offsets from
    /// `at`), `more` the others, `now` title memory over it. Its number,
    /// unless [`FOLLOW_MOST`] are followed already.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn add(
        &mut self,
        at: usize,
        now: &[u8],
        part: &'static str,
        asker: Asker,
        sent: Sent,
        runs: &[(usize, usize)],
        more: u32,
        said: bool,
    ) -> Option<u64> {
        if self.ranges.len() >= FOLLOW_MOST {
            UNFOLLOWED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let id = self.next;
        self.next += 1;
        let place = self.ranges.len() as u32;
        let index = &mut self.index;
        let runs = runs
            .iter()
            .enumerate()
            .map(|(k, &(from, to))| {
                let n = SAMPLE.min(now.len() - from);
                let mut sample = [0; SAMPLE];
                sample[..n].copy_from_slice(&now[from..from + n]);
                index.push((at + from, place, k as u8));
                Run { from: at + from, to: at + to, now: sample, n: n as u8, stated: None }
            })
            .collect();
        self.sorted = false;
        self.ranges.push(Followed {
            id,
            said,
            at,
            len: now.len(),
            part,
            asker,
            sent,
            flip: FLIPS.load(Ordering::Relaxed),
            runs,
            more,
        });
        Some(id)
    }

    /// An announcement `event` of `[from, to)` was queued, its bytes now in
    /// `model` (the heap's from `start`): each followed run whose first
    /// byte it covers and that nothing stated yet is stated by it.
    pub(super) fn stated(&mut self, from: usize, to: usize, event: Event, model: &[u8], start: usize) {
        if self.index.is_empty() {
            return;
        }
        if !self.sorted {
            self.index.sort_unstable_by_key(|r| r.0);
            self.sorted = true;
        }
        let Follow { ranges, index, .. } = self;
        let (flips, finished) = (FLIPS.load(Ordering::Relaxed), crate::host::finished());
        let first = index.partition_point(|r| r.0 < from);
        for &(at, place, k) in index[first..].iter().take_while(|r| r.0 < to) {
            let range = &mut ranges[place as usize];
            let run = &mut range.runs[usize::from(k)];
            if run.stated.is_some() {
                continue;
            }
            let n = usize::from(run.n).min(to - at);
            run.stated = Some(Stated {
                event,
                landed: finished >= range.sent.number,
                flips: flips.saturating_sub(range.flip),
                same: model[at - start..at - start + n] == run.now[..n],
            });
        }
    }

    /// Flip `now` ([`FLIPS`]): the ranges whose runs are all stated, or
    /// whose [`FOLLOW_FLIPS`] flips have passed, are settled and counted;
    /// the lines of those said in full come back.
    pub(super) fn flipped(&mut self, now: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let before = self.ranges.len();
        let mut settled = SETTLED.lock().unwrap_or_else(|e| e.into_inner());
        self.ranges.retain(|r| {
            if now < r.flip + FOLLOW_FLIPS && r.runs.iter().any(|run| run.stated.is_none()) {
                return true;
            }
            let key = (r.part, r.flip > r.sent.recorded, r.sent.held);
            let at = match settled.iter().position(|(k, _)| *k == key) {
                Some(at) => at,
                None => {
                    settled.push((key, [0; OUTCOMES]));
                    settled.len() - 1
                }
            };
            settled[at].1[outcome(r.runs.first().and_then(|run| run.stated))] += 1;
            if r.said {
                lines.push(r.line());
            }
            false
        });
        if self.ranges.len() != before {
            self.index.clear();
            for (place, r) in self.ranges.iter().enumerate() {
                for (k, run) in r.runs.iter().enumerate() {
                    self.index.push((run.from, place as u32, k as u8));
                }
            }
            self.sorted = false;
        }
        lines
    }
}

/// Diagnostics, `VSV_DIAG_CENSUS=1` (V7-10 part b), under the check's lock: the fed heap's ranges by the submission taken to carry their latest bytes (the one after those started when they were queued), each kept until that submission lands ([`Lag::landed`]).
#[cfg(feature = "diagnostics")]
pub(super) struct Lag {
    carried: std::collections::BTreeMap<usize, (usize, u64)>,
}

#[cfg(feature = "diagnostics")]
impl Lag {
    pub(super) const fn new() -> Lag {
        Lag { carried: std::collections::BTreeMap::new() }
    }

    /// The first key of a range that may meet `[from, ..)`: the ranges are apart, so only the one before `from` can reach into it.
    fn first_meeting(&self, from: usize) -> usize {
        self.carried.range(..from).next_back().filter(|(_, (end, _))| *end > from).map_or(from, |(&a, _)| a)
    }

    /// The parts of `[from, to)` whose latest bytes went up with a submission started (`started`) and not landed (`finished`), into `hit`; how far the deepest of those submissions lies past the last landed (0: none).
    pub(super) fn rewritten(&self, from: usize, to: usize, started: u64, finished: u64, hit: &mut Vec<(usize, usize)>) -> u64 {
        let mut deepest = 0;
        for (&a, &(b, n)) in self.carried.range(self.first_meeting(from)..to) {
            if b > from && crate::droptrap::in_flight(n, started, finished) {
                hit.push((a.max(from), b.min(to)));
                deepest = deepest.max(n - finished);
            }
        }
        deepest
    }

    /// `[from, to)` goes up with submission `number`: it takes the place of what the ranges meeting it held there.
    pub(super) fn carried(&mut self, from: usize, to: usize, number: u64) {
        let meeting: Vec<(usize, (usize, u64))> = self
            .carried
            .range(self.first_meeting(from)..to)
            .filter(|(_, (b, _))| *b > from)
            .map(|(&a, &v)| (a, v))
            .collect();
        for (a, (b, n)) in meeting {
            self.carried.remove(&a);
            if a < from {
                self.carried.insert(a, (from, n));
            }
            if b > to {
                self.carried.insert(to, (b, n));
            }
        }
        self.carried.insert(from, (to, number));
    }

    /// Submissions up to `finished` landed: their ranges go.
    pub(super) fn landed(&mut self, finished: u64) {
        self.carried.retain(|_, (_, n)| *n > finished);
    }
}

/// An announcement's range found before its bytes are queued ([`lag_before`]): the submissions started then, the parts whose carrying submission was in flight, how deep the deepest lay, and with the check's model the bytes it held there before.
#[cfg(feature = "diagnostics")]
pub(super) struct Rewrite {
    started: u64,
    hit: Vec<(usize, usize)>,
    deepest: u64,
    old: Option<Vec<u8>>,
}

/// The lag detector's counts since the last line: per [`Event`], announcements that rewrote a range in flight and those bytes; then of those bytes the ones that changed, and those compared (with the check's model).
#[cfg(feature = "diagnostics")]
pub(super) static LAG: [AtomicU64; 2 * EVENTS + 2] = [const { AtomicU64::new(0) }; 2 * EVENTS + 2];
#[cfg(feature = "diagnostics")]
const LAG_CHANGED: usize = 2 * EVENTS;
#[cfg(feature = "diagnostics")]
const LAG_COMPARED: usize = 2 * EVENTS + 1;
/// The deepest submission found in flight since the last line, past the last landed.
#[cfg(feature = "diagnostics")]
pub(super) static LAG_DEEPEST: AtomicU64 = AtomicU64::new(0);

/// With the census, before `[from, to)` of the heap (from `start`) is queued: the parts of it in flight ([`Lag::rewritten`]).
#[cfg(feature = "diagnostics")]
pub(super) fn lag_before(checks: &Checks, start: usize, from: usize, to: usize) -> Option<Rewrite> {
    if !crate::droptrap::census() {
        return None;
    }
    let (started, finished) = (crate::host::started(), crate::host::finished());
    let mut hit = Vec::new();
    let deepest = checks.lag.rewritten(from, to, started, finished, &mut hit);
    let old = checks
        .model
        .as_ref()
        .filter(|_| !hit.is_empty())
        .map(|m| hit.iter().flat_map(|&(a, b)| m[a - start..b - start].iter().copied()).collect());
    Some(Rewrite { started, hit, deepest, old })
}

/// With the census, `[from, to)` of an announcement `event` was queued: its rewrites in flight counted, and the range carried by the next submission.
#[cfg(feature = "diagnostics")]
pub(super) fn lag_after(checks: &mut Checks, start: usize, from: usize, to: usize, event: Event, rewrite: Option<Rewrite>) {
    let Some(r) = rewrite else { return };
    if !r.hit.is_empty() {
        let bytes: usize = r.hit.iter().map(|(a, b)| b - a).sum();
        LAG[2 * event as usize].fetch_add(1, Ordering::Relaxed);
        LAG[2 * event as usize + 1].fetch_add(bytes as u64, Ordering::Relaxed);
        LAG_DEEPEST.fetch_max(r.deepest, Ordering::Relaxed);
        if let (Some(old), Some(model)) = (&r.old, &checks.model) {
            let now = r.hit.iter().flat_map(|&(a, b)| model[a - start..b - start].iter());
            let changed = old.iter().zip(now).filter(|(x, y)| x != y).count();
            LAG[LAG_CHANGED].fetch_add(changed as u64, Ordering::Relaxed);
            LAG[LAG_COMPARED].fetch_add(bytes as u64, Ordering::Relaxed);
        }
    }
    checks.lag.carried(from, to, r.started + 1);
}

/// The announcements in the order of [`Event`]'s values, for the lag's line.
#[cfg(feature = "diagnostics")]
const ALL_EVENTS: [Event; EVENTS] = [
    Event::WriteBack,
    Event::WriteBackAll,
    Event::Flip,
    Event::TransientRelease,
    Event::TransientKick,
    Event::TransientRetired,
    Event::Material,
    Event::RecordPool,
    Event::InstanceLists,
    Event::Layer,
];

/// The census's line of the fed heap's lag (`crate::droptrap::report`), once the heap is fed.
#[cfg(feature = "diagnostics")]
pub(crate) fn lag_line(frames: f64) {
    if !made() {
        return;
    }
    let c = LAG.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let deepest = LAG_DEEPEST.swap(0, Ordering::Relaxed);
    let by: Vec<String> = ALL_EVENTS
        .iter()
        .map(|&e| (e, c[2 * e as usize], c[2 * e as usize + 1]))
        .filter(|&(_, n, _)| n > 0)
        .map(|(e, n, b)| format!("{} {:.2} ({:.3} MB)", e.words(), n as f64 / frames, b as f64 / 1e6 / frames))
        .collect();
    let kept = checks().lag.carried.len();
    tracing::info!(
        "  census (VSV_DIAG_CENSUS=1), the fed graphics heap's lag: per frame, announcements that rewrote a range whose latest bytes went up with a submission started and not landed: {}; of those bytes {:.3} MB changed (of {:.3} MB compared, with VSV_HEAP_CHECK=1); the deepest such submission lay {deepest} past the last landed; {kept} ranges wait for their submission to land",
        if by.is_empty() { "none".to_owned() } else { by.join(", ") },
        c[LAG_CHANGED] as f64 / 1e6 / frames,
        c[LAG_COMPARED] as f64 / 1e6 / frames,
    );
}

#[cfg(all(test, feature = "diagnostics"))]
mod lag_tests {
    use super::*;

    fn ranges(lag: &Lag) -> Vec<(usize, usize, u64)> {
        lag.carried.iter().map(|(&a, &(b, n))| (a, b, n)).collect()
    }

    #[test]
    fn a_range_carried_again_takes_the_place_of_what_it_meets() {
        let mut lag = Lag::new();
        lag.carried(0x100, 0x300, 5);
        lag.carried(0x400, 0x500, 5);
        lag.carried(0x200, 0x480, 6);
        assert_eq!(ranges(&lag), [(0x100, 0x200, 5), (0x200, 0x480, 6), (0x480, 0x500, 5)]);
        lag.carried(0x210, 0x220, 7);
        assert_eq!(ranges(&lag), [(0x100, 0x200, 5), (0x200, 0x210, 6), (0x210, 0x220, 7), (0x220, 0x480, 6), (0x480, 0x500, 5)]);
    }

    #[test]
    fn a_rewrite_counts_only_parts_whose_submission_started_and_did_not_land() {
        let mut lag = Lag::new();
        lag.carried(0x100, 0x200, 4);
        lag.carried(0x200, 0x300, 6);
        lag.carried(0x300, 0x400, 8);
        let mut hit = Vec::new();
        assert_eq!(lag.rewritten(0x180, 0x380, 7, 4, &mut hit), 2);
        assert_eq!(hit, [(0x200, 0x300)], "4 landed, 8 not started yet");
        hit.clear();
        assert_eq!(lag.rewritten(0x180, 0x380, 8, 3, &mut hit), 5);
        assert_eq!(hit, [(0x180, 0x200), (0x200, 0x300), (0x300, 0x380)]);
        hit.clear();
        assert_eq!(lag.rewritten(0x400, 0x500, 8, 3, &mut hit), 0);
        assert!(hit.is_empty());
    }

    #[test]
    fn ranges_whose_submission_landed_go() {
        let mut lag = Lag::new();
        lag.carried(0x100, 0x200, 4);
        lag.carried(0x200, 0x300, 6);
        lag.landed(5);
        assert_eq!(ranges(&lag), [(0x200, 0x300, 6)]);
    }

    #[test]
    fn a_rewrite_in_flight_is_counted_by_its_announcement_and_its_changed_bytes_with_the_model() {
        let start = 0x1000;
        let mut checks = Checks::new();
        checks.model = Some(vec![0; 0x100]);
        checks.lag.carried(0x1010, 0x1020, 3);
        let rewrite = Rewrite { started: 3, hit: vec![(0x1010, 0x1020)], deepest: 1, old: Some(vec![0; 0x10]) };
        checks.model.as_mut().unwrap()[0x12..0x15].fill(9);
        let before = [LAG[2 * Event::Material as usize].load(Ordering::Relaxed), LAG[LAG_CHANGED].load(Ordering::Relaxed)];
        lag_after(&mut checks, start, 0x1000, 0x1040, Event::Material, Some(rewrite));
        assert_eq!(LAG[2 * Event::Material as usize].load(Ordering::Relaxed), before[0] + 1);
        assert_eq!(LAG[LAG_CHANGED].load(Ordering::Relaxed), before[1] + 3);
        assert_eq!(ranges(&checks.lag), [(0x1000, 0x1040, 4)], "the next submission carries the whole range");
    }
}
