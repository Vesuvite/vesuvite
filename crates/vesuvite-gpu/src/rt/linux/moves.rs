//! Order between the title's lists and what changes at the title addresses of structures: a list's packets name a top level by its address and look it up when they run, so before the answer there changes the lists that hold packets run ([`crate::list::settle_all`]). A compacted size makes none run: each packet finds the one of its call ([`crate::list::asof`]).

use super::*;
use crate::list::asof::Counts;
use crate::list::{Cause, pending, settle_all};
use crate::object::FirstCalls;

#[cfg(test)]
#[path = "moves_tests.rs"]
pub(super) mod tests;

/// What a packet finds at a top level's title address: the card address, and where its instances' positions lie in the pool.
type Answer = (u64, Option<u64>);

fn answer(s: &Structure) -> Answer {
    (s.gpu, s.range.as_ref().map(|r| r.at))
}

/// Why an answer that packets get changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Change {
    /// So many compacted sizes are kept for lists that no more may come before those have run.
    SizesFull,
    TopAppears,
    TopMoves,
    TopGoes,
    /// The title frees memory with a top level in it.
    FreesTop,
}

const REASONS: [&str; 5] = ["sizes_full", "top_appears", "top_moves", "top_goes", "frees_top"];

/// The title address of the first answer that changes for each [`Change`].
type Why = [Option<u64>; REASONS.len()];

/// The changes that lists ran ahead of, by [`Change`]: one of each at most for a batch, copy or free.
static WHY: [AtomicU64; REASONS.len()] = [const { AtomicU64::new(0) }; REASONS.len()];

/// Counts a batch, copy or free that changes answers, and says the first of each reason.
fn moved(why: &Why) {
    static FIRST: [FirstCalls; REASONS.len()] = [const { FirstCalls::new() }; REASONS.len()];
    MOVED.fetch_add(1, Ordering::Relaxed);
    let held = pending().is_some();
    for (reason, at) in why.iter().enumerate().filter_map(|(reason, at)| at.map(|at| (reason, at))) {
        WHY[reason].fetch_add(1, Ordering::Relaxed);
        if let Some(caller) = FIRST[reason].caller(held) {
            tracing::info!(reason = REASONS[reason], caller, address = format_args!("{at:#x}"), lists_held_packets = held, "list packets: the title changes what a structure's address answers (said for the first 8 of each reason)");
        }
    }
}

/// What the title's builds or copy will do to the answers its packets get.
#[derive(Default)]
pub(super) struct Plan {
    /// Those that appear, change or go.
    why: Why,
    /// Those that stay, by title address.
    stay: Vec<(u64, Answer)>,
}

static IN_PLACE: AtomicU64 = AtomicU64::new(0);
static MOVED: AtomicU64 = AtomicU64::new(0);
static UNFORESEEN: AtomicU64 = AtomicU64::new(0);
static BOTTOMS: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static RELEASED_WHILE_HELD: AtomicU64 = AtomicU64::new(0);

/// What was counted since the last [`take_moves`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Moves {
    /// Build batches and copies that left every answer as it was: nothing had to run first.
    pub(crate) in_place: u64,
    /// Build batches, copies and frees of the title's that all lists ran ahead of.
    pub(crate) moved: u64,
    /// Of `moved`, by [`Change`]; one may have several.
    pub(crate) why: [u64; REASONS.len()],
    /// Answers that changed though the plan said they stay (a build refused as it was recorded): a list that held packets then may find the new one.
    pub(crate) unforeseen: u64,
    /// Bottom levels that appeared, moved or went.
    pub(crate) bottoms: u64,
    /// The pager's releases of memory with a top level in it, which cannot wait for lists.
    pub(crate) released: u64,
    /// Of `released`, those while lists held packets.
    pub(crate) released_while_held: u64,
    /// The compacted sizes' table: no list waits for its changes.
    pub(crate) sizes: Counts,
}

/// The counts since the last call.
pub(crate) fn take_moves() -> Moves {
    let take = |count: &AtomicU64| count.swap(0, Ordering::Relaxed);
    Moves {
        in_place: take(&IN_PLACE),
        moved: take(&MOVED),
        why: WHY.each_ref().map(take),
        unforeseen: take(&UNFORESEEN),
        bottoms: take(&BOTTOMS),
        released: take(&RELEASED),
        released_while_held: take(&RELEASED_WHILE_HELD),
        sizes: POST_MAP.take_counts(),
    }
}

impl Moves {
    /// For the report's line: `moved` by reason, each count through `per`.
    pub(crate) fn why_text(&self, per: impl Fn(u64) -> f64) -> String {
        let all: Vec<String> = REASONS.iter().zip(self.why).map(|(name, n)| format!("{name}={:.2}", per(n))).collect();
        all.join(",")
    }
}

/// Counts a bottom level whose card address changes. No list has to run first: packets look up top levels alone ([`live_top`], [`heap_structures`]), bottom levels are read as a build is recorded, on the title's thread, and one that goes stays in memory while a top level or a list live now holds it.
pub(super) fn note_bottom(old: Option<&Structure>, new: Option<u64>) {
    if old.filter(|s| !s.top).map(|s| s.gpu) != new {
        BOTTOMS.fetch_add(1, Ordering::Relaxed);
    }
}

fn standing_at(at: u64) -> Option<Arc<Structure>> {
    MAP.lock().unwrap_or_else(|e| e.into_inner()).get(&at).cloned()
}

/// Whether a build or copy of a top level of `need` bytes at `dest` leaves the answer there as `standing` gives it: it goes where that one is ([`place`]) and `array` bytes of positions fit its range (none: it has none).
fn top_stays(dest: u64, standing: &Structure, need: u64, array: Option<u64>, prebuilt: bool) -> bool {
    let placed = match homes().get(&dest) {
        Some(home) if home.gpu != standing.gpu => return false,
        Some(home) => prebuilt_placement(Some(home.sizes()), true, need, 0),
        None if prebuilt => Placed::Leased,
        None => placement(Some((standing.top, standing.cap)), true, need, || None),
    };
    let range = standing.range.as_ref().map(|r| r.len);
    placed == Placed::Standing && if let Some(len) = array { range.is_some_and(|r| r >= len) } else { range.is_none() }
}

impl Plan {
    /// A batch of builds; `need` gives a top level's bytes, none if it will be refused, and `pooled` says that top levels keep their instances' positions in the pool.
    pub(super) fn builds(raw: &[BatchEntry], prebuilt: bool, pooled: bool, need: impl Fn(&Header) -> Option<u64>) -> Self {
        let mut plan = Self::default();
        if let Some(at) = raw.iter().find_map(BatchEntry::size_asked)
            && POST_MAP.full()
        {
            plan.changes(Change::SizesFull, at);
        }
        for entry in raw {
            let standing = standing_at(entry.dest()).filter(|s| s.top);
            match entry {
                BatchEntry::Build { dest, h, .. } => {
                    let bytes = if h.top { need(h) } else { None };
                    let array = (pooled && h.count > 0).then_some(u64::from(h.count) * 4);
                    plan.top(*dest, h.top, standing, |s| bytes.is_some_and(|need| top_stays(*dest, s, need, array, prebuilt)));
                }
                BatchEntry::Refuse { dest, .. } => plan.top(*dest, false, standing, |_| false),
                // Where nothing stands, a bottom level: packets ask for none.
                BatchEntry::Again { .. } => {}
            }
        }
        plan
    }

    /// A copy of the structure at `source`, `need` bytes, to `dest`.
    pub(super) fn copy(dest: u64, source: Option<&Structure>, standing: Option<&Arc<Structure>>, need: u64, pooled: bool) -> Self {
        let mut plan = Self::default();
        let array = source.filter(|_| pooled).and_then(|s| s.range.as_ref()).map(|r| r.len);
        let standing = standing.filter(|s| s.top).cloned();
        plan.top(dest, source.is_some_and(|s| s.top), standing, |s| source.is_some_and(|src| src.top) && top_stays(dest, s, need, array, false));
        plan
    }

    fn changes(&mut self, reason: Change, at: u64) {
        self.why[reason as usize].get_or_insert(at);
    }

    /// Whether an answer appears, changes or goes.
    fn moves(&self) -> bool {
        self.why.iter().any(Option::is_some)
    }

    /// `dest`, where the top level `standing` is, gets a top level if `comes`.
    fn top(&mut self, dest: u64, comes: bool, standing: Option<Arc<Structure>>, stays: impl FnOnce(&Structure) -> bool) {
        match standing {
            Some(s) if stays(&s) => self.stay.push((dest, answer(&s))),
            Some(_) => self.changes(if comes { Change::TopMoves } else { Change::TopGoes }, dest),
            None if comes => self.changes(Change::TopAppears, dest),
            None => {}
        }
    }

    /// Before the title's builds or copy are placed and recorded: if an answer changes, every list that holds packets runs first. No recording and no lock of ours may be held.
    pub(super) fn go_ahead(self) -> Planned {
        if self.moves() {
            moved(&self.why);
            crate::packets::check::put::runs_ahead();
            settle_all(Cause::Rays);
        } else {
            IN_PLACE.fetch_add(1, Ordering::Relaxed);
        }
        Planned(self.stay)
    }
}

/// The answers that a [`Plan`] said stay.
pub(super) struct Planned(Vec<(u64, Answer)>);

impl Planned {
    /// The builds or copy are recorded: counts the answers that changed all the same.
    pub(super) fn recorded(self) {
        for (dest, was) in self.0 {
            let now = standing_at(dest).filter(|s| s.top).map(|s| answer(&s));
            if now == Some(was) {
                continue;
            }
            let n = UNFORESEEN.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::warn!(dest = format_args!("{dest:#x}"), ?was, ?now, n, "host ray tracing: a top level planned to stay changed as it was recorded; lists that hold packets may find the new one");
            }
        }
    }
}

/// The first top level in `[at, at + len)`, which a packet may ask for.
fn top_in(at: u64, len: u64) -> Option<u64> {
    let end = at.saturating_add(len.max(1));
    MAP.lock().unwrap_or_else(|e| e.into_inner()).range(at..end).find(|(_, s)| s.top).map(|(&at, _)| at)
}

/// Before the title's own free of `[at, at + len)` ends the structures there: every list that holds packets runs first if a top level is there. As [`Plan::go_ahead`].
pub(super) fn before_free(at: u64, len: u64) {
    if let Some(first) = top_in(at, len) {
        let mut why = Why::default();
        why[Change::FreesTop as usize] = Some(first);
        moved(&why);
        settle_all(Cause::Rays);
    }
}

/// Before the pager's release of `[at, at + len)`, which runs under its lock and cannot wait for a list: counted, and said with the recordings that hold packets.
pub(super) fn before_release(at: u64, len: u64) {
    if top_in(at, len).is_none() {
        return;
    }
    RELEASED.fetch_add(1, Ordering::Relaxed);
    let Some(lists) = pending() else { return };
    let n = RELEASED_WHILE_HELD.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let recordings: Vec<u64> = lists.serials().collect();
        tracing::warn!(at = format_args!("{at:#x}"), len, n, ?recordings, "host ray tracing: the pager released memory with top levels while lists held packets");
    }
}
