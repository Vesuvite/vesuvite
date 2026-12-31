//! What the title's releases unlist and free, put off until the recordings that had begun at the release are over: their packets still find what stood at their call, their state follows no pointer to what has gone, and the title waits for none.
//!
//! One queue in the order of the releases. Its front ends once the recordings of then are closed and run, reset or released, whatever began since ([`over_since`]). One left open holds the queue for [`LONGEST`] at most, or until too much waits: then its packets run and what it set of the object counts as not set. It is emptied by whoever comes by with no recording held ([`empty`]): the next release, a submission, a worker after a list, a reset, the report. What was queued ends one at a time, with the queue unlocked, on whatever thread: no end may call the title, so memory of its allocator is never queued ([`at_once`]).
//!
//! **What is recorded after the release** may find the released thing too, as long as it is queued. Who puts a kind in here says why that is right, or empties the queue before the title can tell ([`settle_and_empty`]).

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use crate::cardmem::Figures;

use super::work::{Cause, holds_recording, let_go_of, now, over_since, settle_all};

mod met;
pub(crate) use met::Made;

#[cfg(test)]
#[path = "releases_tests.rs"]
pub(crate) mod tests;

/// Queued entries and bytes of the process's memory above which the lists run at once.
const MOST_ENTRIES: usize = 4096;
const MOST_RAM: u64 = 64 << 20;

/// The least bytes of the card's memory that may wait, on a card that is full or tells no budget: [`most_card`].
const LEAST_CARD: u64 = 64 << 20;

/// The longest something waits before the next release runs the lists.
const LONGEST: Duration = Duration::from_secs(1);

/// How long [`settle_and_empty`] sleeps between two looks at a queue another thread empties.
const LOOK_AGAIN: Duration = Duration::from_millis(1);

/// The bytes a released thing keeps until it ends, of the process's memory and of the card's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Keeps {
    pub(crate) ram: u64,
    pub(crate) card: u64,
}

/// A thing the title released.
#[derive(Clone, Debug, Default)]
pub(crate) struct Released {
    /// Its kind, for the report.
    pub(crate) what: &'static str,
    /// The addresses or the handle it was known by that a later call of the title's may give to something else; empty if none can come back before it ends.
    pub(crate) at: Range<u64>,
    /// Nothing finds it by `at` any more, and nothing of it reads there: what comes there next need not wait for its end.
    pub(crate) left: bool,
    pub(crate) keeps: Keeps,
    /// The title's object it is, if recordings may keep a pointer to it; 0 for none.
    pub(crate) object: usize,
}

/// Why the lists ran and the queue was emptied ahead of a call of the title's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// Too much waited ([`MOST_ENTRIES`], [`MOST_RAM`]).
    Full,
    /// Too much of the card's memory waited ([`most_card`]).
    Card,
    /// Something waited for longer than [`LONGEST`].
    Old,
    /// Something is made where a queued thing was ([`make_room`]).
    Created,
    /// A texture's view is placed where a queued thing still is.
    Placed,
    /// A texture is released at an address that a placed view named: what is recorded from here on must not find it.
    Viewed,
    /// Something is released whose use by a waiting packet would read the title's memory, or whose memory we would not hear the title use again.
    Unread,
    /// Something is released whose memory goes back to the title's allocator: the title counts on the room once its release has returned.
    TitleMemory,
}

impl Why {
    const NAMES: [&str; 8] = ["full", "card", "old", "created", "placed", "viewed", "unread", "title_memory"];
}

struct Entry {
    /// Its place among all that were ever queued.
    number: u64,
    released: Released,
    since: Instant,
    /// Its moment ([`over_since`]).
    at: u64,
    end: Box<dyn FnOnce() + Send>,
}

/// What was counted since the last [`take_text`].
#[derive(Default)]
struct Counts {
    /// By kind, those that ended at the release and those that were queued.
    kinds: Vec<(&'static str, [u64; 2])>,
    most: usize,
    most_keeps: Keeps,
    /// The time entries were queued, over those that ended, and the longest.
    waited: Duration,
    longest: Duration,
    ended: u64,
    /// The time their ends took.
    took: Duration,
    settled: [u64; Why::NAMES.len()],
    /// Pointers to ended objects taken out of open recordings.
    taken_out: u64,
}

impl Counts {
    fn released(&mut self, what: &'static str, queued: bool) {
        let at = self.kinds.iter().position(|(kind, _)| *kind == what).unwrap_or_else(|| {
            self.kinds.push((what, [0; 2]));
            self.kinds.len() - 1
        });
        self.kinds[at].1[usize::from(queued)] += 1;
    }
}

#[derive(Default)]
struct Queue {
    waiting: VecDeque<Entry>,
    /// The ends of what waits or is being ended, by start and number; what has no address, or left it, is not in it.
    at: BTreeMap<(u64, u64), u64>,
    /// The longest of those since there were none.
    longest: u64,
    /// What all that waits or is being ended keeps.
    keeps: Keeps,
    /// The numbers of the last one queued and the last one ended.
    last: u64,
    ended: u64,
    emptied_by: Option<ThreadId>,
}

static QUEUE: Mutex<Queue> =
    Mutex::new(Queue { waiting: VecDeque::new(), at: BTreeMap::new(), longest: 0, keeps: Keeps { ram: 0, card: 0 }, last: 0, ended: 0, emptied_by: None });
/// An entry ended.
static ENDED: Condvar = Condvar::new();
/// How many wait or are being ended.
static WAITING: AtomicUsize = AtomicUsize::new(0);
static COUNTS: Mutex<Option<Counts>> = Mutex::new(None);

fn queue() -> MutexGuard<'static, Queue> {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

fn counted(count: impl FnOnce(&mut Counts)) {
    count(COUNTS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default());
}

/// Whether [`after_waiting`] would queue what it is given now.
pub(crate) fn would_wait() -> bool {
    WAITING.load(Ordering::SeqCst) != 0 || !over_since(now())
}

/// Runs `end`, which unlists or frees what the title `released`, once the recordings that have begun are over ([`over_since`]), after every earlier one: at once if none is under way and nothing is queued. Only in the title's call or from another such end, with no lock of ours held; it waits for no list unless too much is queued or something for too long.
pub(crate) fn after_waiting(released: Released, end: impl FnOnce() + Send + 'static) {
    if !would_wait() {
        counted(|counts| counts.released(released.what, false));
        return end();
    }
    put(released, Box::new(end));
    within_limits();
}

/// Ends what it can of the queue; the lists run if too much of it is left, or something for too long. A thread that holds a recording cannot wait for lists; the next release does.
fn within_limits() {
    empty();
    if let Some(why) = too_much(crate::cardmem::figures).filter(|_| !holds_recording()) {
        settle_and_empty(Cause::Object, why);
    }
}

/// Runs `end` of what the title `released` in this call of its, never queued because of `why`: behind the lists that hold packets, which run first, and all that is queued. Recordings left open have the object set no more. Only as [`settle_and_empty`].
pub(crate) fn at_once(released: &Released, why: Why, end: impl FnOnce()) {
    if would_wait() {
        settle_and_empty(Cause::Object, why);
        let had = let_go_of(released.object, now());
        counted(|counts| counts.taken_out += had as u64);
    }
    counted(|counts| counts.released(released.what, false));
    end();
}

/// Runs `end` of what the title `released` and no recording that is not over can name ([`super::named`]), ahead of whatever is queued, which keeps its limits.
pub(crate) fn apart(released: &Released, end: impl FnOnce()) {
    counted(|counts| counts.released(released.what, false));
    end();
    if WAITING.load(Ordering::SeqCst) != 0 {
        within_limits();
    }
}

/// Why the lists run now, if they should. The card is asked only when enough waits, with the queue unlocked.
fn too_much(card: impl FnOnce() -> Option<Figures>) -> Option<Why> {
    let (entries, keeps, oldest) = {
        let queue = queue();
        (queue.waiting.len(), queue.keeps, queue.waiting.front().map(|first| first.since))
    };
    if entries > MOST_ENTRIES || keeps.ram > MOST_RAM {
        return Some(Why::Full);
    }
    if keeps.card > LEAST_CARD && keeps.card > most_card(card()) {
        return Some(Why::Card);
    }
    oldest.is_some_and(|since| since.elapsed() > LONGEST).then_some(Why::Old)
}

/// The bytes of the card's memory that may wait: a twenty-fourth of its target, 128 to 512 MB, no more than the target leaves free, and [`LEAST_CARD`] at least.
fn most_card(card: Option<Figures>) -> u64 {
    card.map_or(0, |card| (card.target() / 24).clamp(128 << 20, 512 << 20).min(card.target().saturating_sub(card.used))).max(LEAST_CARD)
}

fn put(released: Released, end: Box<dyn FnOnce() + Send>) {
    let what = released.what;
    let mut queue = queue();
    // With the queue locked: an entry never waits for less than the one before it.
    let at = now();
    queue.last += 1;
    let number = queue.last;
    queue.keeps.ram += released.keeps.ram;
    queue.keeps.card += released.keeps.card;
    if !released.at.is_empty() && !released.left {
        queue.longest = queue.longest.max(released.at.end - released.at.start);
        queue.at.insert((released.at.start, number), released.at.end);
    }
    queue.waiting.push_back(Entry { number, released, since: Instant::now(), at, end });
    let waiting = WAITING.fetch_add(1, Ordering::SeqCst) + 1;
    let now = queue.keeps;
    drop(queue);
    counted(|counts| {
        counts.released(what, true);
        counts.most = counts.most.max(waiting);
        counts.most_keeps = Keeps { ram: counts.most_keeps.ram.max(now.ram), card: counts.most_keeps.card.max(now.card) };
    });
}

/// Whether something released whose addresses began at `start`, or that was handle `start`, has not ended and is found there.
#[inline]
pub(crate) fn waits_at(start: u64) -> bool {
    WAITING.load(Ordering::SeqCst) != 0 && queue().at.range((start, 0)..=(start, u64::MAX)).next().is_some()
}

/// Whether the title's `object` was released and is queued: the check of late packets asks.
pub(crate) fn holds(object: usize) -> bool {
    WAITING.load(Ordering::SeqCst) != 0 && queue().waiting.iter().any(|entry| entry.released.object == object)
}

/// The moment ([`over_since`]) up to which the title's released `object` waits for recordings, while it is queued.
pub(crate) fn waits_for(object: usize) -> Option<u64> {
    if WAITING.load(Ordering::SeqCst) == 0 {
        return None;
    }
    queue().waiting.iter().find(|entry| entry.released.object == object).map(|entry| entry.at)
}

/// Whether something released with an address in `range` has not ended.
fn waits_in(range: &Range<u64>) -> bool {
    WAITING.load(Ordering::SeqCst) != 0 && {
        let queue = queue();
        let first = range.start.saturating_sub(queue.longest);
        queue.at.range((first, 0)..(range.end, 0)).any(|(_, &end)| end > range.start)
    }
}

/// Before the title's own call makes something, `made`, in the memory `range`, or gets it from its allocator: what was released there and did not leave it ([`Released::left`]) ends first, so that nothing finds the old one for the new, and the old one's end takes nothing of the new one's.
///
/// The title may hold a lock of its allocator here, and this may wait for another thread: for one that runs packets, or one that ends what was queued. Neither can want that lock: both run our code alone, which gives the title's allocator nothing and asks it for nothing ([`at_once`]).
pub(crate) fn make_room(range: Range<u64>, made: Made) {
    empty();
    if !waits_in(&range) {
        return;
    }
    if holds_recording() {
        tracing::error!(range = format_args!("{range:#x?}"), ?made, "title releases: memory of a released thing is given out again by a thread that runs a list; what is released there may be found for the new");
        return;
    }
    let waiting = met::waiting_in(&range);
    let started = Instant::now();
    settle_and_empty(Cause::Object, Why::Created);
    met::ran(made, &range, waiting, started.elapsed());
}

/// This thread empties the queue; ends with it, however that comes.
struct Turn;

impl Drop for Turn {
    fn drop(&mut self) {
        queue().emptied_by = None;
        ENDED.notify_all();
    }
}

/// An entry out of the queue whose end runs.
struct Ending {
    number: u64,
    released: Released,
}

impl Drop for Ending {
    fn drop(&mut self) {
        let mut queue = queue();
        queue.ended = self.number;
        queue.keeps.ram -= self.released.keeps.ram;
        queue.keeps.card -= self.released.keeps.card;
        queue.at.remove(&(self.released.at.start, self.number));
        if queue.at.is_empty() {
            queue.longest = 0;
        }
        WAITING.fetch_sub(1, Ordering::SeqCst);
        drop(queue);
        ENDED.notify_all();
    }
}

/// Ends what waits for no recording any more, in the order of the releases. It waits for nobody: a thread that holds a recording leaves it to the next, and one that finds another at it to that one.
pub(crate) fn empty() {
    empty_to(0);
}

/// [`empty`], and all up to number `last`, whose lists' packets have run, though recordings that have them set are open ([`let_go_of`]).
fn empty_to(last: u64) {
    if WAITING.load(Ordering::SeqCst) == 0 || holds_recording() {
        return;
    }
    let mut turn = None;
    // The last moment found over.
    let mut run = None;
    let (mut ended, mut waited, mut longest) = (0, Duration::ZERO, Duration::ZERO);
    let began = Instant::now();
    loop {
        let mut queue = queue();
        if turn.is_none() {
            if queue.emptied_by.is_some() {
                return;
            }
            queue.emptied_by = Some(std::thread::current().id());
        }
        // Judged with the queue locked: who ran the last of its lists looks here after that, and finds this turn over or its entry ended.
        let due = queue.waiting.front().is_some_and(|first| first.number <= last || run == Some(first.at) || over_since(first.at));
        let Some(entry) = due.then(|| queue.waiting.pop_front()).flatten() else {
            queue.emptied_by = None;
            drop(queue);
            std::mem::forget(turn);
            ENDED.notify_all();
            break;
        };
        drop(queue);
        turn = turn.or_else(|| Some(Turn));
        let Entry { number, released, since, at, end } = entry;
        let object = released.object;
        let _ending = Ending { number, released };
        let age = since.elapsed();
        (ended, waited, longest) = (ended + 1, waited + age, longest.max(age));
        // An entry ended ahead says nothing of the next one's recordings.
        let ahead = number <= last && run != Some(at) && !over_since(at);
        if !ahead {
            run = Some(at);
        } else if object != 0 {
            let had = let_go_of(object, at);
            counted(|counts| counts.taken_out += had as u64);
        }
        end();
    }
    if ended > 0 {
        counted(|counts| {
            counts.ended += ended;
            counts.waited += waited;
            counts.longest = counts.longest.max(longest);
            counts.took += began.elapsed();
        });
    }
}

/// The lists that hold packets run, as [`settle_all`] says, and all that is queued ends: for `cause`, because of `why`. Only from the title's own calls, with no lock of ours and no recording held.
pub(crate) fn settle_and_empty(cause: Cause, why: Why) {
    counted(|counts| counts.settled[why as usize] += 1);
    let last = queue().last;
    settle_all(cause);
    loop {
        empty_to(last);
        let queue = queue();
        // An end that asks for this has nothing before it left but itself.
        if queue.ended >= last || queue.emptied_by == Some(std::thread::current().id()) {
            return;
        }
        drop(ENDED.wait_timeout(queue, LOOK_AGAIN));
    }
}

/// At the end of the process, once no worker runs lists: ends what can end and says what is left to the process's end.
pub(crate) fn finish() {
    empty();
    let left = WAITING.load(Ordering::SeqCst);
    if left > 0 {
        tracing::info!(left, "title releases: still queued at the end, behind lists nobody sent");
    }
}

/// A window of the report's is over, on the thread that presents: ends what a run that did not look has left. The line itself is said on another thread, where the title's things do not end.
pub(crate) fn window_over() {
    empty();
}

/// For the report's line, what was counted since the last call, each count through `per`.
pub(crate) fn take_text(per: impl Fn(u64) -> f64) -> String {
    let counts = std::mem::take(&mut *COUNTS.lock().unwrap_or_else(|e| e.into_inner())).unwrap_or_default();
    let (now, keeps, oldest) = {
        let queue = queue();
        (WAITING.load(Ordering::SeqCst), queue.keeps, queue.waiting.front().map_or(Duration::ZERO, |first| first.since.elapsed()))
    };
    let mb = |bytes: u64| bytes as f64 / f64::from(1 << 20);
    let ms = |time: Duration| time.as_secs_f64() * 1e3;
    let kinds: Vec<String> = counts.kinds.iter().map(|(what, [at_once, queued])| format!("{what}=[at_once={:.2},queued={:.2}]", per(*at_once), per(*queued))).collect();
    let settled: Vec<String> = Why::NAMES.iter().zip(counts.settled).map(|(why, n)| format!("{why}={n}")).collect();
    format!(
        "release_queue=[{}] release_queue_now=[entries={now},ram_mb={:.1},card_mb={:.1},oldest_ms={:.1}] release_queue_most=[entries={},ram_mb={:.1},card_mb={:.1},waited_ms={:.1}] release_queue_ended=[n={:.2},mean_wait_ms={:.2},ms={:.3}] release_queue_settled=[{}] {} release_queue_taken_out={}",
        kinds.join(","),
        mb(keeps.ram),
        mb(keeps.card),
        ms(oldest),
        counts.most.max(now),
        mb(counts.most_keeps.ram.max(keeps.ram)),
        mb(counts.most_keeps.card.max(keeps.card)),
        ms(counts.longest),
        per(counts.ended),
        ms(counts.waited) / counts.ended.max(1) as f64,
        per(counts.took.as_nanos() as u64) / 1e6,
        settled.join(","),
        met::take_text(),
        counts.taken_out,
    )
}
