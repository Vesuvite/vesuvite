//! `card_records[...]`: what view calls wrote into the records, at each frame report and at the end.

use std::cell::Cell;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::census;
use super::fill_check;
use super::patch;
use super::places::Places;
use super::shared::{self, MAPPED};
use super::slots::{Fill, SLOTS};
use super::spare;
use super::versions;

pub(super) mod black;
pub(super) mod parts;

use crate::fixed::HeapName;
use vesuvite_core::faults::{FaultCounter, FaultKind};

/// What is counted, by thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum N {
    Constants,
    Raw,
    Structured,
    Typed,
    /// Of those, the ones that stood at their place already.
    Kept,
    /// Views of images, each a number of its own.
    Images,
    Structures,
    Nulls,
    Samplers,
    Copies,
    /// Views of memory in a copy of the layer's.
    CopyAnswers,
    /// Of those, the ones that share an image's number.
    CopiedNumbers,
    /// Records written anew because their memory moved.
    Moved,
    /// Slots made for an image.
    ImageSlots,
    /// Images a fill had made.
    Asked,
    /// Constants in heaps no shader sees, with no slot.
    Unmade,
    /// Slots of buffers that the submit thread wrote to the card for the threads that made them.
    SentAtSubmit,
    /// Views timed, their nanoseconds.
    Timed,
    Nanos,
    Points,
    /// Of both points.
    PointNanos,
    /// Holds of lock C; those timed, their nanoseconds.
    Holds,
    HoldsTimed,
    HoldNanos,
    /// Keys not worked off when a submission began.
    Behind,
    /// Tables the title filled, their view entries, of those the images, and of those the ones that had moved.
    Fills,
    FillEntries,
    FillImages,
    FillMoved,
    /// Fills timed, their images and nanoseconds.
    FillsTimed,
    FillImagesTimed,
    FillNanos,
    /// Fills looked at for entries they leave out, and the entries their layouts name.
    FillsLooked,
    EntriesLooked,
    /// Binds of persistent tables, versions made for them, and new looks that found the same bytes.
    VersionBinds,
    VersionsMade,
    VersionsSame,
    /// Binds that waited for a write into their table to end.
    VersionWaits,
    /// Versions put into a submission, and their bytes.
    VersionsSent,
    VersionBytes,
    /// View calls of contexts timed by their parts ([`parts`]), and the nanoseconds of each: a look at the clock, the taking of the place, the record's store with the place let go, the old slot let go.
    PartsTimed,
    ClockNanos,
    PlaceNanos,
    RecordNanos,
    LetGoNanos,
    /// Views looked for among their thread's last ones, and those found.
    ConstantsLooked,
    ConstantsSeen,
    BuffersLooked,
    BuffersSeen,
    /// View calls of a context by another thread than its last one.
    ThreadChanges,
    /// The parts of both points, and the sending of slots behind them.
    MovedNanos,
    KeysNanos,
    LeavingNanos,
    FreeNanos,
    CheckNanos,
    SendNanos,
}

const NAMES: [&str; N::SentAtSubmit as usize + 1] = [
    "constants", "raw", "structured", "typed", "kept", "images", "structures", "nulls", "samplers", "copies", "at_a_copy", "copied_numbers", "moved",
    "image_slots", "asked", "no_slot_made", "sent_at_submit",
];
const NOT_FINAL: usize = N::SendNanos as usize + 1;
/// The counts of [`census`].
const CENSUS: usize = NOT_FINAL + HeapName::ALL.len();
const COUNTS: usize = CENSUS + census::COUNTS;
/// A thread adds its counts to the totals after this many, and times one view in as many: the line is short of less than this for each thread.
pub(super) const TOGETHER: u32 = 256;
/// One fill of a table in as many is timed.
const FILLS_TOGETHER: u32 = 64;

type Counts = [u64; COUNTS];

static TOTAL: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

struct Local {
    counts: [Cell<u64>; COUNTS],
    adds: Cell<u32>,
    views: Cell<u32>,
    holds: Cell<u32>,
    calls: Cell<u32>,
    fills: Cell<u32>,
}

impl Local {
    fn flush(&self) {
        self.adds.set(0);
        for (total, mine) in TOTAL.iter().zip(&self.counts) {
            let n = mine.take();
            if n != 0 {
                total.fetch_add(n, Relaxed);
            }
        }
    }
}

impl Drop for Local {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static LOCAL: Local = const { Local { counts: [const { Cell::new(0) }; COUNTS], adds: Cell::new(0), views: Cell::new(0), holds: Cell::new(0), calls: Cell::new(0), fills: Cell::new(0) } };
}

fn add_at(at: usize, n: u64) {
    let added = LOCAL.try_with(|local| {
        local.counts[at].set(local.counts[at].get() + n);
        local.adds.set(local.adds.get() + 1);
        if local.adds.get() >= TOGETHER {
            local.flush();
        }
    });
    if added.is_err() {
        TOTAL[at].fetch_add(n, Relaxed);
    }
}

pub(super) fn add(what: N, n: u64) {
    add_at(what as usize, n);
}

pub(super) fn add_census(at: usize, n: u64) {
    add_at(CENSUS + at, n);
}

/// Whether this view call is the one in [`TOGETHER`] of its thread that is timed.
pub(super) fn due() -> bool {
    one_in(TOGETHER, |local| &local.calls)
}

/// The start of a fill of the calling thread, if it is one that is timed.
pub(super) fn fill_due() -> Option<Instant> {
    one_in(FILLS_TOGETHER, |local| &local.fills).then(Instant::now)
}

/// The end of a fill with `images`, begun as [`fill_due`] says.
pub(super) fn filled(started: Option<Instant>, images: u32) {
    if let Some(started) = started {
        add(N::FillNanos, started.elapsed().as_nanos() as u64);
        add(N::FillImagesTimed, images.into());
        add(N::FillsTimed, 1);
    }
}

/// A buffer view whose memory is not on the card yet.
pub(super) fn not_final(heap: HeapName) {
    add_at(NOT_FINAL + heap as usize, 1);
}

/// Whether this call of the thread, by `count`, is one in `many`.
fn one_in(many: u32, count: impl FnOnce(&Local) -> &Cell<u32>) -> bool {
    let due = LOCAL.try_with(|local| {
        let count = count(local);
        count.set(count.get().wrapping_add(1));
        count.get() % many == 0
    });
    due.unwrap_or(false)
}

/// Times one buffer view in [`TOGETHER`], from here to its drop.
pub(super) struct Timed(Option<Instant>);

pub(super) fn timed() -> Timed {
    Timed(one_in(TOGETHER, |local| &local.views).then(Instant::now))
}

impl Drop for Timed {
    fn drop(&mut self) {
        if let Some(started) = self.0 {
            add(N::Nanos, started.elapsed().as_nanos() as u64);
            add(N::Timed, 1);
        }
    }
}

/// A hold of lock C, timed once in [`TOGETHER`], from here to its drop.
pub(super) struct Held(Option<Instant>);

pub(super) fn held() -> Held {
    add(N::Holds, 1);
    Held(one_in(TOGETHER, |local| &local.holds).then(Instant::now))
}

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(started) = self.0 {
            let took = started.elapsed().as_nanos() as u64;
            add(N::HoldNanos, took);
            add(N::HoldsTimed, 1);
            LONGEST_HOLD.fetch_max(took, Relaxed);
        }
    }
}

/// The longest timed hold, and the most keys not worked off when a submission began, since the last line.
static LONGEST_HOLD: AtomicU64 = AtomicU64::new(0);
static MOST_BEHIND: AtomicU64 = AtomicU64::new(0);
/// The longest wait of a bind for a write into its table, since the last line.
static LONGEST_WAIT: AtomicU64 = AtomicU64::new(0);

/// A bind of a persistent table waited this long for a write into it to end.
pub(super) fn bind_waited(took: Duration) {
    add(N::VersionWaits, 1);
    LONGEST_WAIT.fetch_max(took.as_nanos() as u64, Relaxed);
}

/// A submission begins with `keys` noted and not worked off.
pub(super) fn behind(keys: u64) {
    TOTAL[N::Behind as usize].fetch_add(keys, Relaxed);
    MOST_BEHIND.fetch_max(keys, Relaxed);
}

/// What a check that goes round and round has seen.
pub(super) struct Checked {
    looked: AtomicU64,
    laps: AtomicU64,
}

impl Checked {
    const fn new() -> Self {
        Self { looked: AtomicU64::new(0), laps: AtomicU64::new(0) }
    }

    pub(super) fn looked(&self, n: u32) {
        self.looked.fetch_add(n.into(), Relaxed);
    }

    /// It came round to where it began.
    pub(super) fn lap(&self) {
        self.laps.fetch_add(1, Relaxed);
    }

    #[cfg(test)]
    pub(super) fn seen(&self) -> [u64; 2] {
        [self.looked.load(Relaxed), self.laps.load(Relaxed)]
    }
}

pub(super) static NUMBERS_CHECKED: Checked = Checked::new();
pub(super) static PLACES_CHECKED: Checked = Checked::new();
/// Places of the card's copy that were read back.
pub(super) static CARD_CHECKED: Checked = Checked::new();
/// Of the numbers looked at, those that waited for an upload, for a fill that asks, and those the full set refused a slot.
pub(super) static WAITED: AtomicU64 = AtomicU64::new(0);
pub(super) static NOT_MADE: AtomicU64 = AtomicU64::new(0);
pub(super) static NO_SLOT: AtomicU64 = AtomicU64::new(0);
/// Counted by `links::nulls`.
pub(crate) static NULL_FOR_PICKS: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.cardrec", "null_for_picks")
    .what("views of textures in the view heap that a list picking buffers by index COULD reach as it was sent, and that were null, as nobody had made the image; not views that a shader picked, which nobody knows (lists that pick images alone are not told apart, and count nothing). A shader that did pick one READ ZEROS, and what it WROTE IS LOST. Each view once, however few show the same texture");
pub(super) const fn fault(name: &'static str, what: &'static str) -> FaultCounter {
    FaultCounter::new(FaultKind::Fault, "gpu.cardrec", name).what(what)
}
pub(super) static LOST: FaultCounter = fault("lost", "numbers or places of the view heap that show another image than their view, though its copy was queued");
pub(super) static WAITING_UNSENT: FaultCounter = fault("waiting_unsent", "views that waited over 120 frames for an upload nobody refused");
pub(super) static STRAY: FaultCounter = fault("stray_record", "records at places nobody wrote through us, stored by the title past every device call: the card shows null there");
pub(super) static WAITING_REFUSED: FaultCounter = fault("waiting_refused", "views that waited over 120 frames for an upload the card's side refused");

/// Their zeros show in the fault table's snapshot.
pub(super) fn register() {
    [&LOST, &STRAY, &WAITING_UNSENT, &WAITING_REFUSED, &NULL_FOR_PICKS, super::patch::card_old()].into_iter().for_each(FaultCounter::register);
}

#[cfg(test)]
pub(crate) fn nulls_line_for_test() -> String {
    super::record::links::nulls::line()
}

/// How long something took each time: whoever waits for a place sleeps once it had to wait some 25 us ([`super::places`]).
pub(super) struct Took {
    name: &'static str,
    times: AtomicU64,
    long: AtomicU64,
    nanos: AtomicU64,
    longest: AtomicU64,
}

impl Took {
    const fn new(name: &'static str) -> Self {
        Self { name, times: AtomicU64::new(0), long: AtomicU64::new(0), nanos: AtomicU64::new(0), longest: AtomicU64::new(0) }
    }

    pub(super) fn time<R>(&self, run: impl FnOnce() -> R) -> R {
        let started = Instant::now();
        let out = run();
        let nanos = started.elapsed().as_nanos() as u64;
        self.times.fetch_add(1, Relaxed);
        self.nanos.fetch_add(nanos, Relaxed);
        if nanos > 25_000 {
            self.long.fetch_add(1, Relaxed);
            self.longest.fetch_max(nanos, Relaxed);
        }
        out
    }

    fn line(&self) -> String {
        let [times, long, nanos, longest] = [&self.times, &self.long, &self.nanos, &self.longest].map(|n| n.load(Relaxed));
        format!("{}[n={times} over_25us={long} mean_ns={} longest_us={}]", self.name, nanos / times.max(1), longest / 1000)
    }
}

/// An image's descriptor written into its slot, its view made if nobody had it before: under lock C.
pub(super) static SHOWN: Took = Took::new("image_shown");
/// The wait for lock C with a place taken.
pub(super) static WAITED_FOR_C: Took = Took::new("wait_for_c_with_a_place");
/// Holds of lock C by a submission: for a share of the noted keys, and to free slots.
pub(super) static WORKED: Took = Took::new("keys_hold");
pub(super) static FREED: Took = Took::new("free_hold");
/// The copy of a buffer view looked for with its place taken.
pub(super) static COPY_ASKED: Took = Took::new("copy_asked_with_a_place");

fn took_line() -> String {
    format!("places_wait_for=[{}]", [&SHOWN, &WAITED_FOR_C, &WORKED, &FREED, &COPY_ASKED].map(Took::line).join(" "))
}

/// `lost` counts only once both checks came round.
fn lost_line() -> String {
    let [numbers, places, card] = [&NUMBERS_CHECKED, &PLACES_CHECKED, &CARD_CHECKED].map(|c| [c.looked.load(Relaxed), c.laps.load(Relaxed)]);
    let (unsent, refused) = (WAITING_UNSENT.get(), WAITING_REFUSED.get());
    format!(
        "lost={} of [numbers_looked={} rounds={} places_looked={} rounds={}] waiting_long={} [unsent={unsent} refused={refused} of waits_looked={}] not_made_looked={} no_slot_looked={} stray={}; {}; {}; {}; {}; card_old={} of [places_looked={} rounds={}]",
        LOST.get(), numbers[0], numbers[1], places[0], places[1], unsent + refused,
        WAITED.load(Relaxed), NOT_MADE.load(Relaxed), NO_SLOT.load(Relaxed), STRAY.get(), super::record::links::nulls::line(), super::places::waits_line(), took_line(), super::shared::buffers::looks_line(), super::patch::card_old().get(), card[0], card[1]
    )
}

/// One of the two points of a submission took this long.
pub(super) fn point(first: bool, took: Duration) {
    TOTAL[N::Points as usize].fetch_add(first.into(), Relaxed);
    TOTAL[N::PointNanos as usize].fetch_add(took.as_nanos() as u64, Relaxed);
}

fn totals() -> Counts {
    std::array::from_fn(|at| TOTAL[at].load(Relaxed))
}

/// The state beside the counts.
struct Now {
    fill: Fill,
    /// Views without a slot as none was left: images, and places of buffers.
    slots_waiting: [usize; 2],
    /// Places whose record has a size and no slot, and those of them in coherent memory, which only gets a card copy from today's path.
    homeless: usize,
    coherent: usize,
    longest_hold: u64,
    most_behind: u64,
    places: Option<&'static Places>,
    versions: versions::Used,
    longest_wait: u64,
    /// Views whose memory was not on the card yet, by heap, since the start: a few of them vanish in a mean over frames.
    ever_homeless: [u64; HeapName::ALL.len()],
}

/// The line of what came in `frames` frames; `None` if there was no frame.
fn line(c: &Counts, frames: u64, now: &Now, faults: &str) -> Option<String> {
    let a = |n: u64| n as f64 / frames as f64;
    let mean = |ns: N, of: N| c[ns as usize].checked_div(c[of as usize]).unwrap_or(0);
    if frames == 0 {
        return None;
    }
    let views: u64 = c[..=N::Typed as usize].iter().sum();
    let mut out = format!("card_records[frames={frames} per frame: buffer_views={:.0} (", a(views));
    for (i, name) in NAMES.iter().enumerate() {
        let _ = write!(out, "{}{name}={:.1}", if i == 0 { "" } else { " " }, a(c[i]));
        if i == N::Kept as usize {
            out.push(')');
        }
    }
    let homeless = &c[NOT_FINAL..CENSUS];
    let _ = write!(out, "; not_final={:.1} (", a(homeless.iter().sum()));
    for (heap, &n) in HeapName::ALL.iter().zip(homeless) {
        let _ = write!(out, "{}{}={:.1}", if *heap as usize == 0 { "" } else { " " }, heap.name(), a(n));
    }
    let _ = write!(
        out,
        "); not_final_since_start={} gone_behind={} ended_behind={}; {}; slots={} most={} ({:.0}%, to stay under 75%) of={SLOTS} slots_waiting={} [images={} buffers={}]; now_not_final={} (coherent={}); view_ns={} of {} timed; points_us={:.1} of {:.1} a frame; lock_c[holds={:.1} ns={} of {} timed longest_us={:.1}] behind={:.1} most={}; {}; {}; {}; faults: {faults}]",
        since_start(&now.ever_homeless),
        super::write::GONE_BEHIND.get(),
        super::write::ENDED_BEHIND.get(),
        census::line(&c[CENSUS..], frames, c[N::Points as usize], now.places),
        now.fill.away,
        now.fill.most_away,
        f64::from(now.fill.most_away) * 100.0 / f64::from(SLOTS),
        now.slots_waiting[0] + now.slots_waiting[1],
        now.slots_waiting[0],
        now.slots_waiting[1],
        now.homeless,
        now.coherent,
        mean(N::Nanos, N::Timed),
        c[N::Timed as usize],
        mean(N::PointNanos, N::Points) as f64 / 1000.0,
        a(c[N::Points as usize]),
        a(c[N::Holds as usize]),
        mean(N::HoldNanos, N::HoldsTimed),
        c[N::HoldsTimed as usize],
        now.longest_hold as f64 / 1000.0,
        c[N::Behind as usize] as f64 / c[N::Points as usize].max(1) as f64,
        now.most_behind,
        lost_line(),
        parts::line(c, frames),
        tables_line(c, frames, now),
    );
    Some(out)
}

/// The tables the title filled and the versions of its persistent ones; a fill is timed whole, with its look at what was noted.
fn tables_line(c: &Counts, frames: u64, now: &Now) -> String {
    let a = |n: N| c[n as usize] as f64 / frames as f64;
    let ns = c[N::FillNanos as usize] as f64 / c[N::FillImagesTimed as usize].max(1) as f64;
    let versions::Used { rooms, bytes, most_bytes } = now.versions;
    format!(
        "fills={:.1} [entries={:.0} images={:.0} moved={:.1} ns_an_image={ns:.1} of {} fills timed]; fill_left_out={} of [fills={:.1} entries={:.0} layouts={}]; versions[binds={:.1} made={:.1} same={:.1} waits={} longest_wait_us={:.1} sent={:.1} sent_bytes={:.0} live={rooms} bytes={bytes} most_bytes={most_bytes} of={}]",
        a(N::Fills),
        a(N::FillEntries),
        a(N::FillImages),
        a(N::FillMoved),
        c[N::FillsTimed as usize],
        fill_check::LEFT_OUT.get(),
        a(N::FillsLooked),
        a(N::EntriesLooked),
        fill_check::layouts(),
        a(N::VersionBinds),
        a(N::VersionsMade),
        a(N::VersionsSame),
        c[N::VersionWaits as usize],
        now.longest_wait as f64 / 1000.0,
        a(N::VersionsSent),
        a(N::VersionBytes),
        spare::VERSIONS.len,
    )
}

/// The sum, and the heaps that have a part in it.
fn since_start(homeless: &[u64]) -> String {
    let heaps: Vec<String> = HeapName::ALL.iter().zip(homeless).filter(|&(_, &n)| n != 0).map(|(heap, n)| format!("{}={n}", heap.name())).collect();
    format!("{} [{}]", homeless.iter().sum::<u64>(), heaps.join(" "))
}

/// The faults of the records and of the final set, since the start.
fn faults() -> String {
    let named: Vec<String> = vesuvite_core::faults::snapshot_nonzero()
        .iter()
        .filter(|f| f.kind.expects_zero() && matches!(f.subsystem, "gpu.cardrec" | "vk.final_set"))
        .map(|f| format!("{}={}", f.name, f.count))
        .collect();
    if named.is_empty() { "none".into() } else { named.join(" ") }
}

/// Says, once the title has its persistent tables, whether every one lies in the mapped places.
fn persistent_tables() {
    static SAID: AtomicBool = AtomicBool::new(false);
    let Some((low, high)) = crate::tablefill::persistent_range() else { return };
    if SAID.swap(true, Relaxed) {
        return;
    }
    let (low_at, high_at) = (format_args!("{low:#x}"), format_args!("{high:#x}"));
    if high >= low && MAPPED.holds(low, high - low) {
        tracing::info!(low = low_at, high = high_at, "view records: the persistent tables lie in the mapped places");
    } else {
        static OUTSIDE: vesuvite_core::faults::FaultCounter =
            vesuvite_core::faults::FaultCounter::new(vesuvite_core::faults::FaultKind::Fault, "gpu.cardrec", "tables_outside")
                .what("persistent tables outside the mapped places: their records say slot 0");
        OUTSIDE.hit();
        tracing::error!(low = low_at, high = high_at, "view records: persistent tables lie outside the mapped places, they need a map of their own");
    }
}

/// The heaps of the views of memory no slot shows. Takes their places for a moment, so the submit thread asks: another's look could make a submission leave one out.
pub(crate) struct Homeless(Vec<HeapName>);

pub(crate) fn homeless() -> Option<Homeless> {
    shared::all().map(|all| Homeless(all.homeless()))
}

fn now(Homeless(heaps): &Homeless) -> Option<Now> {
    shared::all().map(|all| {
        let coherent = heaps.iter().filter(|&&heap| heap == HeapName::Coherent).count();
        let [longest_hold, most_behind, longest_wait] = [&LONGEST_HOLD, &MOST_BEHIND, &LONGEST_WAIT].map(|most| most.swap(0, Relaxed));
        Now { fill: all.slots.fill(), slots_waiting: all.slots_waiting(), homeless: heaps.len(), coherent, longest_hold, most_behind, places: Some(&all.places), versions: all.versions.used(), longest_wait, ever_homeless: std::array::from_fn(|heap| TOTAL[NOT_FINAL + heap].load(Relaxed)) }
    })
}

/// What came since the last call.
pub(crate) fn report(homeless: Option<&Homeless>) {
    static LAST: Mutex<Option<(u64, Counts)>> = Mutex::new(None);
    static LAST_PATCHES: Mutex<[u64; 7]> = Mutex::new([0; 7]);
    black::say("");
    let Some(now) = homeless.and_then(now) else { return };
    persistent_tables();
    let (frame, counts) = (crate::frame::current(), totals());
    let before = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace((frame, counts));
    let (from, was) = before.unwrap_or((0, [0; COUNTS]));
    let since = std::array::from_fn(|at| counts[at].wrapping_sub(was[at]));
    if let Some(line) = line(&since, frame.saturating_sub(from), &now, &faults()) {
        tracing::info!("{line}");
        let patches = patch::totals();
        let was = std::mem::replace(&mut *LAST_PATCHES.lock().unwrap_or_else(|e| e.into_inner()), patches);
        tracing::info!("{}", patch::line(std::array::from_fn(|at| patches[at].wrapping_sub(was[at])), frame - from));
        // A look at every place takes a while: about once a minute.
        static LINES: AtomicU64 = AtomicU64::new(0);
        if let Some(places) = now.places.filter(|_| LINES.fetch_add(1, Relaxed) % 64 == 63) {
            tracing::info!("{}", super::written::line(places));
        }
    }
}

/// The whole run.
pub(crate) fn report_end() {
    black::say("at the end: ");
    if let Some(now) = homeless().as_ref().and_then(now)
        && let Some(line) = line(&totals(), crate::frame::current(), &now, &faults())
    {
        tracing::info!("at the end: {line}");
        tracing::info!("at the end: {}", patch::line(patch::totals(), crate::frame::current()));
        if let Some(places) = now.places {
            tracing::info!("at the end: {}", super::written::line(places));
        }
    }
}

/// How many binds waited for a write, once their threads ended, and the longest wait's nanoseconds.
#[cfg(test)]
pub(super) fn bind_waits_for_test() -> [u64; 2] {
    LOCAL.with(Local::flush);
    [totals()[N::VersionWaits as usize], LONGEST_WAIT.load(Relaxed)]
}

/// What `work`, of fewer than [`TOGETHER`] counts, adds to the count of [`census`] on this thread.
#[cfg(test)]
pub(super) fn census_of(work: impl FnOnce()) -> Vec<u64> {
    LOCAL.with(Local::flush);
    work();
    LOCAL.with(|local| local.counts[CENSUS..].iter().map(Cell::get).collect())
}

/// The view calls this thread and those that ended have counted.
#[cfg(test)]
pub(super) fn view_calls_for_test() -> u64 {
    LOCAL.with(Local::flush);
    totals()[CENSUS..].iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_names_every_count_a_frame() {
        let mut counts = [0; COUNTS];
        (counts[N::Raw as usize], counts[N::Constants as usize], counts[N::Moved as usize]) = (200, 100, 10);
        (counts[N::Nanos as usize], counts[N::Timed as usize]) = (900, 3);
        (counts[N::PointNanos as usize], counts[N::Points as usize]) = (30_000, 20);
        counts[NOT_FINAL + HeapName::Coherent as usize] = 15;
        let now = Now { fill: Fill { away: 7, most_away: 9 }, slots_waiting: [2, 3], homeless: 4, coherent: 3, longest_hold: 2500, most_behind: 12, places: None, versions: versions::Used { rooms: 3, bytes: 24_576, most_bytes: 40_960 }, longest_wait: 1500, ever_homeless: [0, 0, 0, 0, 0, 18, 0, 190] };
        (counts[N::Holds as usize], counts[N::HoldNanos as usize], counts[N::HoldsTimed as usize], counts[N::Behind as usize]) = (500, 800, 2, 60);
        (counts[N::Fills as usize], counts[N::FillImages as usize], counts[N::FillsTimed as usize]) = (40, 600, 2);
        (counts[N::FillImagesTimed as usize], counts[N::FillNanos as usize], counts[N::VersionBinds as usize]) = (50, 125, 70);
        let said = line(&counts, 10, &now, "none").unwrap();
        for part in [
            "buffer_views=30 (constants=10.0 raw=20.0 ",
            " kept=0.0) images=0.0 ",
            " moved=1.0 image_slots=0.0 asked=0.0 no_slot_made=0.0 sent_at_submit=0.0; not_final=1.5 (view_pool=0.0 graphics=0.0 ",
            " coherent=1.5); not_final_since_start=208 [buffer_heap=18 coherent=190] gone_behind=0 ended_behind=0; view_calls=0 (view_heap=",
            "; fills=4.0 [entries=0 images=60 moved=0.0 ns_an_image=2.5 of 2 fills timed]; fill_left_out=0 of [fills=0.0 entries=0 layouts=0]; versions[binds=7.0 made=0.0 same=0.0 waits=0 longest_wait_us=1.5 sent=0.0 sent_bytes=0 live=3 bytes=24576 most_bytes=40960 of=6422528]; faults",
            &format!("; slots=7 most=9 (0%, to stay under 75%) of={SLOTS} slots_waiting=5 [images=2 buffers=3]; now_not_final=4 (coherent=3); view_ns=300 of 3 timed; points_us=1.5 of 2.0 a frame; lock_c[holds=50.0 ns=400 of 2 timed longest_us=2.5] behind=3.0 most=12; lost="),
        ] {
            assert!(said.contains(part), "{part} in {said}");
        }
        assert!(said.ends_with("; faults: none]"));
        assert_eq!(line(&counts, 0, &now, "none"), None);
    }
}
