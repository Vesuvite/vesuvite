//! What the title makes where something it released still waits, for which all lists run ([`super::make_room`]): by who asked, what is made and what waits there, with each combination's first cases in the log.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use super::queue;
use crate::list::work::under_way_at;
use crate::object::FirstCalls;

/// What the title's call makes in memory it names or gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Made {
    /// The call.
    pub(crate) by: &'static str,
    pub(crate) what: &'static str,
}

/// Something queued in the memory asked for.
pub(super) struct Waiting {
    what: &'static str,
    at: Range<u64>,
    /// How long it has waited.
    age: Duration,
    /// How many are queued there.
    all: usize,
    /// The recordings that are not over, and of them those it waits for.
    recordings: [usize; 2],
}

/// The first released thing queued with an address in `range`; none if all there are ending now.
pub(super) fn waiting_in(range: &Range<u64>) -> Option<Waiting> {
    let queue = queue();
    let mut met = queue.waiting.iter().filter(|entry| !entry.released.left && !entry.released.at.is_empty() && entry.released.at.start < range.end && range.start < entry.released.at.end);
    let first = met.next()?;
    let (what, at, age, moment) = (first.released.what, first.released.at.clone(), first.since.elapsed(), first.at);
    Some(Waiting { what, at, age, all: 1 + met.count(), recordings: under_way_at(moment) })
}

#[derive(Default)]
struct Met {
    /// Since the last [`take_text`]: how often, the time of the runs, the longest, and those where what waits lies exactly where the new thing does.
    times: u64,
    took: Duration,
    longest: Duration,
    same_place: u64,
    recordings: [u64; 2],
    first: FirstCalls,
}

/// By the call, what it makes and what waits there.
type Meetings = BTreeMap<[&'static str; 3], Met>;

static MET: Mutex<Meetings> = Mutex::new(BTreeMap::new());

fn met() -> MutexGuard<'static, Meetings> {
    MET.lock().unwrap_or_else(|e| e.into_inner())
}

/// The lists ran for `took` as `made` was asked for in `range`, where `waiting` was.
pub(super) fn ran(made: Made, range: &Range<u64>, waiting: Option<Waiting>, took: Duration) {
    let what = waiting.as_ref().map_or("ending", |waiting| waiting.what);
    let same_place = waiting.as_ref().is_some_and(|waiting| waiting.at == *range);
    let recordings = waiting.as_ref().map_or([0; 2], |waiting| waiting.recordings);
    let caller = {
        let mut met = met();
        let met = met.entry([made.by, made.what, what]).or_default();
        met.times += 1;
        met.took += took;
        met.longest = met.longest.max(took);
        met.same_place += u64::from(same_place);
        met.recordings.iter_mut().zip(recordings).for_each(|(sum, n)| *sum += n as u64);
        met.first.caller(true)
    };
    let Some(caller) = caller else { return };
    let at = waiting.as_ref().map_or(0..0, |waiting| waiting.at.clone());
    let [under_way, waited_for] = recordings;
    tracing::info!(
        by = made.by,
        made = made.what,
        made_at = format_args!("{:#x}", range.start),
        made_bytes = range.end - range.start,
        waits = what,
        waits_at = format_args!("{:#x}", at.start),
        waits_bytes = at.end - at.start,
        waited_ms = waiting.as_ref().map_or(0.0, |waiting| waiting.age.as_secs_f64() * 1e3),
        queued_there = waiting.as_ref().map_or(0, |waiting| waiting.all),
        recordings_under_way = under_way,
        recordings_it_waits_for = waited_for,
        lists_ran_ms = took.as_secs_f64() * 1e3,
        caller,
        "title releases: the title makes something where a released thing waits, so all lists ran (said for the first 8 of each kind)"
    );
}

/// For the report's line, what was counted since the last call.
pub(super) fn take_text() -> String {
    let ms = |time: Duration| time.as_secs_f64() * 1e3;
    let mut all = Vec::new();
    let since_last = |(what, met): (&_, &mut Met)| {
        let first = std::mem::take(&mut met.first);
        (*what, std::mem::replace(met, Met { first, ..Met::default() }))
    };
    // Taken first: threads that release wait for the lock.
    let taken: Vec<([_; 3], Met)> = met().iter_mut().filter(|(_, met)| met.times > 0).map(since_last).collect();
    for ([by, made, waits], met) in taken {
        let [under_way, waited_for] = met.recordings;
        all.push(format!(
            "{by}:{made}_over_{waits}=[n={},same_place={},ms={:.1},longest_ms={:.1},recordings={under_way},waited_for={waited_for}]",
            met.times,
            met.same_place,
            ms(met.took),
            ms(met.longest)
        ));
    }
    format!("release_queue_met=[{}]", all.join(","))
}
