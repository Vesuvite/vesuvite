//! `records_bind[...]`: what binds of records did since the last frame report, what was left out, what the card got ([`card`]), and the faults of the records path.
//!
//! Counted by thread and added up every [`TOGETHER`] counts, so a line is short of less than that for each thread; the binds and the card's counts are exact.

use std::cell::Cell;
use std::fmt::{Debug, Write as _};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use vesuvite_core::faults::{FaultCounter, FaultKind};
use vesuvite_gpu_abi::push_plan::PUSH_WORDS;

use super::super::first_refusal;
use super::Walked;
use super::differs::{in_set, own_table, tally};
use crate::fixed::HeapName;
use crate::host::prep_cpu::now_ns;
use crate::pipeline::Shader;
use crate::pipeline::interface::Why;

mod card;
pub(crate) use card::judge;
pub(super) mod parts;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum N {
    /// Binds of pipelines that read records.
    Draws,
    Dispatches,
    /// Of those, the ones a list worker made.
    ByWorkers,
    /// Draws and dispatches left out, as no pipeline is made of theirs ([`left_out`]).
    ListDraws,
    ListDispatches,
    Walks,
    /// Binds that wrote root constants alone.
    ConstantsAlone,
    /// Binds the backend was told nothing of.
    Unchanged,
    /// Calls of the backend, those that named the pipeline, and the bytes that differed.
    Pushes,
    Named,
    Bytes,
    /// Slots made for memory whose record has none, constants among it.
    SlotsAtBind,
    /// Tables of a bind's own, and why each was made, for every reason it has: constants of a table in memory that have no slot, as their context's view call makes none; other entries without one; short constants; entries the layout does not name.
    OwnTables,
    OwnForSlotless,
    OwnForHomeless,
    OwnForShort,
    OwnForUnnamed,
    /// Constants shorter than their shader reads, given a copy with zeros behind.
    Short,
    /// Of those, the ones the card copied, as the CPU may not have them; and the binds that had it copy any, with two barriers each.
    CopiedOnCard,
    CopyBatches,
    /// Root views that are not at the title's address.
    RootViewsFound,
    /// Draws and dispatches by the bytes a persistent table had when the title bound it, where the title wrote it since: today's binds read the newer ones.
    OlderVersions,
    /// Tables walked that nothing describes, so their entries are not held against a layout: bound again without a fill.
    Undescribed,
    /// Tables looked through at a bind whose pipeline had no room to remember that their layout names all it reads.
    WholeForgotten,
    /// By walk: root parameters of the plan that the title did not set, root views among them or set null, and tables read in memory that are not there. Null on both paths; plans name roots no stage reads too.
    UnsetRoots,
    NullRootViews,
    NullTables,
    /// Entries of tables read in memory that have a copy's address where the title's program finds its own. Wrong only for a program that reads the address as data, and no fault: the eight programs of the city street that have one take the view by its slot alone, which shows the copy.
    CopiedInTable,
    /// Views read whose resource the title had released, by lists that were live then: the memory they show, as on the console.
    EndedViews,
    /// Entries today's refresh was called for.
    Refreshed,
    /// Uses of the buffers a shader picks by index.
    Picked,
    /// Those that may store: the others only note that the list picks.
    PicksStore,
    /// Of those, the ones with nothing to do since the list's last.
    PicksStood,
    /// Lists that got the heap's buffers at their submission, and the nanoseconds that took.
    PicksAtSubmission,
    PicksAtSubmissionNanos,
    /// Binds timed, their nanoseconds, and of those where the system tells it, how long the thread ran and did not wait for a core, and what one look at that clock costs, which each of them holds.
    Timed,
    Nanos,
    RunTimed,
    RunNanos,
    RunClockNanos,
    /// Entries compared with today's resolver; those that waited for an upload, and those whose view moved to another slot since the table was filled.
    Compared,
    Waited,
    MovedSince,
    /// Those whose view ended, or that the bind finds itself.
    NotCompared,
    /// Views of the view heap compared as a list went whose program picks there; and those that could not be, as they waited, had moved or had ended, or as the bind finds them itself.
    PickedCompared,
    PickedLeft,
    /// Ray structures asked for by binds; those whose top level moved behind the fill of the table, and those asked for before the host traces any rays, which all miss: the slot lists refuse the bind there.
    Structures,
    StructuresMoved,
    RaysMissed,
    /// What the backend recorded for the card: the title's, and passes of ours.
    CardDraws,
    CardDispatches,
    OurDraws,
    OurDispatches,
}

const FIRST_HEAP: usize = N::OurDispatches as usize + 1;
const FIRST_WHY: usize = FIRST_HEAP + HeapName::ALL.len();
const WHYS: [&str; 8] = ["not_asked", "replacement", "ray_structure", "refused", "device", "open_reads", "too_many_checks", "plan_fault"];
/// Behind the whys, of draws and then of dispatches: the parts of a bind.
const FIRST_PART: usize = FIRST_WHY + 2 * WHYS.len();
const COUNTS: usize = FIRST_PART + parts::COUNTS;
const TOGETHER: u32 = 256;

type Counts = [u64; COUNTS];

static TOTAL: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

struct Local {
    counts: [Cell<u64>; COUNTS],
    adds: Cell<u32>,
    binds: Cell<u32>,
    walks: Cell<u32>,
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
    static LOCAL: Local = const { Local { counts: [const { Cell::new(0) }; COUNTS], adds: Cell::new(0), binds: Cell::new(0), walks: Cell::new(0) } };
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
    match what {
        N::Draws | N::Dispatches => (0..n).for_each(|_| card::bound(what == N::Dispatches)),
        _ => add_at(what as usize, n),
    }
}

/// [`add`] past the thread's own count, for what comes seldom and must stand at the end of the run beside its faults.
pub(super) fn add_now(what: N, n: u64) {
    TOTAL[what as usize].fetch_add(n, Relaxed);
}

/// Since the start, short of what the threads still have for themselves.
pub(super) fn total(what: N) -> u64 {
    TOTAL[what as usize].load(Relaxed)
}

/// A bind found the memory of a record that names none, in `heap`.
pub(super) fn made_at_bind(heap: HeapName) {
    add_at(FIRST_HEAP + heap as usize, 1);
}

static LEFT_OUT: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.records", "on_lists_while_off").what("draws and dispatches left out: their pipeline has no form that reads the title's records, so none is made");

/// Whether anything was left out of the picture so far.
pub(crate) fn has_left_out() -> bool {
    LEFT_OUT.get() != 0
}

/// A draw or dispatch of a pipeline of `shaders` that is not made, as `why` says: nothing is drawn, and never with old tables.
#[cold]
pub(in crate::draw::linux) fn left_out(shaders: &[Arc<Shader>], compute: bool, why: Why) {
    LEFT_OUT.hit();
    let at = match why {
        Why::NotAsked => 0,
        Why::Replacement => 1,
        Why::RayStructure => 2,
        Why::Refused(_) => 3,
        Why::Device(_) => 4,
        Why::OpenReads => 5,
        Why::TooManyChecks => 6,
        Why::PlanFault => 7,
    };
    add(if compute { N::ListDispatches } else { N::ListDraws }, 1);
    add_at(FIRST_WHY + at + if compute { WHYS.len() } else { 0 }, 1);
    let name = format!("{shaders:?}");
    if first_refusal("on_lists_while_off", &name) {
        tracing::error!(pipeline = %name, %why, "left out of the picture: no pipeline is made of it (counted; said once a pipeline)");
    }
}

fn one_in(count: impl FnOnce(&Local) -> &Cell<u32>, many: u32) -> bool {
    let due = LOCAL.try_with(|local| {
        let count = count(local);
        count.set(count.get().wrapping_add(1));
        count.get().is_multiple_of(many)
    });
    due.unwrap_or(false)
}

/// Whether this walk of the thread is the one in `shader_interface::compared_one_in` that is compared with today's resolver.
pub(super) fn check_due() -> bool {
    one_in(|local| &local.walks, crate::shader_interface::compared_one_in())
}

/// Times one bind in [`TOGETHER`], from here to its drop.
pub(super) struct Timed(Option<(Option<u64>, Instant)>);

pub(super) fn timed() -> Timed {
    Timed(one_in(|local| &local.binds, TOGETHER).then(|| {
        // Twice, for what a look costs: it is a call of the kernel's, so for these binds alone.
        let (first, ran) = (now_ns(), now_ns());
        if let (Some(first), Some(ran)) = (first, ran) {
            add(N::RunClockNanos, ran.saturating_sub(first));
        }
        (ran, Instant::now())
    }))
}

impl Drop for Timed {
    fn drop(&mut self) {
        if let Some((ran, started)) = self.0 {
            add(N::Nanos, started.elapsed().as_nanos() as u64);
            if let (Some(ran), Some(now)) = (ran, now_ns()) {
                add(N::RunNanos, now.saturating_sub(ran));
                add(N::RunTimed, 1);
            }
            add(N::Timed, 1);
        }
    }
}

/// A call of the backend took the words of `walked`, where it had `before`.
pub(super) fn pushed(named: bool, before: Option<&[u32; PUSH_WORDS as usize]>, walked: &Walked) {
    let words = walked.first.clone().chain(walked.pixel.clone()).map(usize::from);
    let changed = words.filter(|&at| before.is_none_or(|before| before[at] != walked.push[at])).count();
    add(N::Pushes, 1);
    add(N::Named, named.into());
    add(N::Bytes, 4 * changed as u64);
}

macro_rules! faults {
    ($($name:ident = $label:literal, $what:literal;)*) => {
        /// What must not happen at a bind of records.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(usize)]
        pub(super) enum F { $($name,)* }

        static FAULTS: [FaultCounter; [$(F::$name),*].len()] =
            [$(FaultCounter::new(FaultKind::Fault, "gpu.records", $label).what($what),)*];
    };
}

faults! {
    Backend = "bind_refused", "binds the backend refused, and their draws with them";
    Forgotten = "pipeline_forgotten", "binds that named no pipeline though the card's side had dropped it behind a pass of ours, and were made again with it";
    Walk = "walk_fault", "binds whose walk ended in a fault, and their draws with them";
    Roots = "root_slots", "binds of a root signature with more slots than a bind has room for, and their draws with them";
    RootView = "root_view", "binds refused as today's are: a root view names no mapped memory";
    BadTag = "bad_tags", "entries read of a table without a record's tag: null";
    Absent = "absent", "entries read of a table the title did not set, or that ends before them: null";
    NotMemory = "not_memory", "images and ray structures where the shader reads memory: zeros";
    Structure = "structure_not_final", "ray structures whose instance table a shader asks for, which no record says: null";
    NoStructureSlot = "no_structure_slot", "ray structures that stand and that no slot shows, as the set is full or their view has ended: null, rays miss";
    StructureInTable = "structure_in_table", "binds of programs that read a ray structure's slot in a table in memory, where the top level moved since: refused, and their dispatches with them";
    ShortUncopied = "short_uncopied", "constants shorter than their shader reads, and no copy could be made of what the card has there: it reads the neighbour's bytes past their end";
    OnCard = "short_card_copy_refused", "binds whose short constants the card alone has and could not copy, and their draws with them";
    ShortOvertaken = "short_overtaken", "short constants copied from title memory where a list that runs before, recorded or closed later, writes them on the card: old bytes";
    ShortUnmapped = "short_unmapped", "constants as in short_uncopied, whose memory on the card ends before their shader's reads do: it reads zeros in place of all of them";
    Nowhere = "nowhere", "views with bytes the card has nowhere, null on both paths";
    ViewEnded = "view_ended", "entries of memory whose view ended before their list began: null where the record names no place";
    OldCopy = "old_copy", "views whose table names a copy of memory that has another by now: the shader reads old bytes";
    NoSlot = "no_slot_at_bind", "views null for want of a slot at the bind";
    NoOwnTable = "no_own_table", "binds without room for a table of their own, and their draws with them";
    OwnDiffers = "own_differs", "entries of a bind's own table that are not what the title's view, or the zeros behind its short constants, ask for: the shader reads them";
    Table = "table_place", "tables where no shader can read them: null";
    NoVersion = "no_version", "binds of a persistent table without a version, whose bytes may be another frame's, and their draws with them";
    Unnamed = "unnamed_entries", "table entries read that the table's layout does not name, so no fill wrote them: null as in the slot lists";
    LayoutGone = "layout_gone", "tables whose layout the title gave back, or changed, between its call and the bind: read as they lie, and an entry no fill wrote would show what lay there";
    ImageUnused = "image_unused", "images today's bind would show null, as a copy they need failed: null where the slot is pushed; a shader that reads the table in memory still finds the image";
    PushDiffers = "bind_push_differs", "binds that kept their words where a walk finds others";
    Differs = "differs", "entries that show something else than today's resolver finds";
    PickedDiffers = "picked_differs", "views of the view heap, where shaders pick by index, that show something else than today's resolver finds";
    PushWordDiffers = "push_word_differs", "values pushed to shaders that are not what the title's roots, tables and views say";
    SetShowsOther = "set_shows_other", "slots of compared records that show other bytes in the final set than the record says, or none: the shader reads those";
}

/// Counts `fault`, and says it at each count that doubles.
pub(super) fn fault(fault: F, who: &dyn Debug, what: &dyn Debug) {
    count(fault, 1, who, what);
}

/// How often `fault` was counted.
pub(super) fn faulted(fault: F) -> u64 {
    FAULTS[fault as usize].get()
}

fn count(fault: F, times: u64, who: &dyn Debug, what: &dyn Debug) {
    let counter = &FAULTS[fault as usize];
    let count = counter.add(times);
    let before = count - times;
    if before == 0 || count.ilog2() != before.ilog2() {
        tracing::error!(fault = counter.name(), ?who, ?what, count, "records: a bind found what it should not (counted; said at each count that doubles)");
    }
}

/// Whether a list that went, in the order they run, writes one of `len` bytes of title memory at `at` on the card, for the list live as `reader`. Of the graphics heap by word; of other memory by its copy, as the bind asks too (`State::cpu_has`). What a bind copies from there afterwards is no news to the count at its submission.
pub(crate) fn a_list_that_went_wrote(at: u64, len: u64, reader: u64) -> bool {
    if HeapName::of(at) == HeapName::Graphics {
        return crate::heapfeed::a_list_that_went_writes(at as usize, (at + len) as usize, reader);
    }
    crate::shadow::find(at, len).is_some_and(|copy| copy.sent_written())
}

/// A list that runs before wrote what `copy` takes from title memory.
pub(crate) fn overtaken(copy: &crate::host::HeapCopy) {
    fault(F::ShortOvertaken, &copy.pipeline, &format_args!("{:#x}..{:#x}", copy.from, copy.to));
}

/// The faults a walk counted. Memory that is not final is none: the bind finds it.
pub(super) fn walked(pipeline: &str, walked: &Walked) {
    let mut memory: Vec<_> = walked.late.iter().filter(|late| late.not_final).map(|late| (late.pixel, late.slot, late.entry)).collect();
    memory.dedup();
    let structures = usize::from(walked.not_final).saturating_sub(memory.len());
    for (what, n) in [(F::BadTag, walked.bad_tags.into()), (F::Absent, walked.absent.into()), (F::NotMemory, walked.not_memory.into()), (F::Structure, structures)] {
        if n != 0 {
            count(what, n as u64, &pipeline, &n);
        }
    }
}

/// A walk of `pipeline` found nothing at root slot `slot`: counted, and the first ones are named once.
#[cold]
pub(super) fn null_root(what: N, pipeline: &str, slot: u8) {
    static NAMED: AtomicU64 = AtomicU64::new(0);
    const MOST_NAMED: u64 = 32;
    add(what, 1);
    if NAMED.load(Relaxed) < MOST_NAMED && first_refusal("null_root", &format!("{pipeline} {slot}")) {
        NAMED.fetch_add(1, Relaxed);
        tracing::info!(pipeline, root_slot = slot, ?what, "records: a root view, or a table read in memory, is null or not set: zeros and null views, as in the slot lists (said once a pipeline and slot, for the first {MOST_NAMED})");
    }
}

/// `pipeline` got a table of its own for constants without a slot in entry `entry` of the table at root slot `slot`: the first programs are named, once each.
#[cold]
pub(super) fn slotless(pipeline: &str, slot: u8, entry: u16) {
    static NAMED: AtomicU64 = AtomicU64::new(0);
    const MOST_NAMED: u64 = 32;
    if NAMED.load(Relaxed) < MOST_NAMED && first_refusal("slotless_constants", &format!("{pipeline} {slot}")) {
        NAMED.fetch_add(1, Relaxed);
        tracing::info!(pipeline, root_slot = slot, entry, "records: a table read in memory has constants without a slot, so each list and program gets a table of its own with one (said once a program and table, for the first {MOST_NAMED})");
    }
}

/// Runs `work`, which has `lists` lists that pick by index use the view heap's buffers. On the submit thread.
pub(crate) fn picks_at_submission(lists: usize, work: impl FnOnce()) {
    let started = Instant::now();
    work();
    add(N::PicksAtSubmission, lists as u64);
    add(N::PicksAtSubmissionNanos, started.elapsed().as_nanos() as u64);
}

fn totals() -> Counts {
    let mut counts = std::array::from_fn(|at| TOTAL[at].load(Relaxed));
    card::fill(&mut counts);
    counts
}

/// The line of what came in `frames` frames; `None` if nothing was bound, left out or recorded.
fn line(c: &Counts, frames: u64) -> Option<String> {
    let of = |n: N| c[n as usize];
    let [draws, dispatches, list_draws, list_dispatches] = [N::Draws, N::Dispatches, N::ListDraws, N::ListDispatches].map(of);
    if frames == 0 || draws + dispatches + list_draws + list_dispatches + [N::CardDraws, N::CardDispatches, N::OurDraws, N::OurDispatches].map(of).iter().sum::<u64>() == 0 {
        return None;
    }
    let a = |n: u64| n as f64 / frames as f64;
    let timed_mean = |n: N, timed: N| of(n).checked_div(of(timed)).unwrap_or(0);
    let share = |n: u64, other: u64| if n + other == 0 { 0.0 } else { 100.0 * n as f64 / (n + other) as f64 };
    let mut out = format!(
        "records_bind[frames={frames} per frame: draws records={:.1} ({:.1}%) left_out={:.1}, dispatches records={:.1} ({:.1}%) left_out={:.1}; {}; left out by why (draws/dispatches):",
        a(draws), share(draws, list_draws), a(list_draws), a(dispatches), share(dispatches, list_dispatches), a(list_dispatches), card::line(c, frames, card::known())
    );
    for (i, why) in WHYS.iter().enumerate() {
        let [draws, dispatches] = [i, i + WHYS.len()].map(|at| c[FIRST_WHY + at]);
        if draws + dispatches != 0 {
            let _ = write!(out, " {why}={:.1}/{:.1}", a(draws), a(dispatches));
        }
    }
    let _ = write!(
        out,
        "; by_workers={:.1} walks={:.1} constants_alone={:.1} unchanged={:.1} pushes={:.1} named={:.1} bytes={:.0} slot_made_at_bind={:.1} own_tables={:.2} [slotless_constants={:.2} homeless={:.2} short={:.2} unnamed={:.2}] short_constants={:.1} short_copied_on_card={:.1} batches={:.1} root_views_found={:.2} ended_views={:.1} older_versions={:.1} undescribed={:.1} whole_forgotten={:.1} refreshed={:.1} picked={:.1} [stores={:.1} stood={:.1}; lists_at_submission={:.1} us={:.1}] structures={:.1} structures_moved={:.1} ns_a_bind={} ns_a_bind_run={} [its clock={}]; made_at_bind=[",
        a(of(N::ByWorkers)), a(of(N::Walks)), a(of(N::ConstantsAlone)), a(of(N::Unchanged)), a(of(N::Pushes)), a(of(N::Named)), a(of(N::Bytes)), a(of(N::SlotsAtBind)),
        a(of(N::OwnTables)), a(of(N::OwnForSlotless)), a(of(N::OwnForHomeless)), a(of(N::OwnForShort)), a(of(N::OwnForUnnamed)), a(of(N::Short)), a(of(N::CopiedOnCard)), a(of(N::CopyBatches)), a(of(N::RootViewsFound)), a(of(N::EndedViews)), a(of(N::OlderVersions)), a(of(N::Undescribed)), a(of(N::WholeForgotten)), a(of(N::Refreshed)), a(of(N::Picked)), a(of(N::PicksStore)), a(of(N::PicksStood)), a(of(N::PicksAtSubmission)), a(of(N::PicksAtSubmissionNanos)) / 1000.0, a(of(N::Structures)), a(of(N::StructuresMoved)), timed_mean(N::Nanos, N::Timed), timed_mean(N::RunNanos, N::RunTimed), timed_mean(N::RunClockNanos, N::RunTimed)
    );
    for (i, heap) in HeapName::ALL.iter().enumerate() {
        let _ = write!(out, "{}{}={}", if i == 0 { "" } else { " " }, heap.name(), c[FIRST_HEAP + i]);
    }
    let _ = write!(out, "] {} compared={} of_one_walk_in={} waited={} moved_since={} picked_compared={} picked_left={}", parts::line(c), of(N::Compared), crate::shader_interface::compared_one_in(), of(N::Waited), of(N::MovedSince), of(N::PickedCompared), of(N::PickedLeft));
    Some(out)
}

/// The faults since the start, zeros too for the ones the first runs are judged by.
fn faults_line() -> String {
    let mut out = String::from("since_start[");
    for (i, counter) in FAULTS.iter().enumerate() {
        let _ = write!(out, "{}{}={}", if i == 0 { "" } else { " " }, counter.name(), counter.get());
    }
    for counter in crate::descriptor::cardrec::faults_of_a_run().into_iter().chain([&LEFT_OUT, &card::GAP, &super::host_block::NOT_MADE, &crate::pipeline::interface::PLAN_FAULTS]).chain(crate::pieces::stale::counters()) {
        let _ = write!(out, " {}={}", counter.name(), counter.get());
    }
    let [unset, views, tables, copied, missed] = [N::UnsetRoots, N::NullRootViews, N::NullTables, N::CopiedInTable, N::RaysMissed].map(|n| TOTAL[n as usize].load(Relaxed));
    let _ = write!(out, "; no faults: unset_roots={unset} null_root_views={views} null_tables_in_memory={tables} copied_in_table={copied} rays_missed={missed}; {}; {}]", crate::descriptor::cardrec::named::asked_line(), crate::descriptor::cardrec::picture_before());
    out
}

/// What came since the last call.
pub(crate) fn report() {
    static LAST: Mutex<Option<(u64, Counts)>> = Mutex::new(None);
    super::light_counts::report(false);
    let (frame, counts) = (crate::frame::current(), totals());
    let before = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace((frame, counts));
    let (from, was) = before.unwrap_or((0, [0; COUNTS]));
    let since = std::array::from_fn(|at| counts[at].wrapping_sub(was[at]));
    if let Some(line) = line(&since, frame.saturating_sub(from)) {
        tracing::info!("{line} {}]", faults_line());
        tracing::info!("{}", in_set::line());
        tracing::info!("{}", own_table::line());
        tracing::info!("{}", crate::pipeline::interface::log_line());
        crate::pipeline::interface::log_programs(false);
        super::probe::report(false);
    }
}

/// What has to be 0 in every run, said at 0 too, and how many parts were noted for snapshots, without which the 0 beside it says nothing.
fn all_at_0() -> String {
    let mut out = String::from("pass_if_0[");
    for counter in [&crate::fixed::past_end::NOTHING_BEHIND, &FAULTS[F::LayoutGone as usize], &crate::shadow::NOTE_OUTLIVED, &super::super::DROPPED[super::super::DropReason::DispatchTooWide as usize]] {
        let _ = write!(out, "{}={} ", counter.name(), counter.get());
    }
    let _ = write!(out, "; snapshot_parts_carried_out={}]", crate::shadow::notes_carried_out());
    out
}

/// The whole run.
pub(crate) fn report_end() {
    tracing::info!("at the end: {}", all_at_0());
    tracing::info!("at the end: {}", in_set::line());
    tally::say_all();
    super::light_counts::report(true);
    if let Some(line) = line(&totals(), crate::frame::current()) {
        tracing::info!("at the end: {line} {}]", faults_line());
        tracing::info!("at the end: {}", own_table::line());
        tracing::info!("at the end: {}", crate::pipeline::interface::log_line());
        crate::pipeline::interface::log_programs(true);
        super::probe::report(true);
    }
}

/// What this thread and those that ended have counted of all.
#[cfg(test)]
pub(super) fn totals_for_test() -> [u64; COUNTS] {
    LOCAL.with(Local::flush);
    totals()
}

/// What binds cost since `seen`, which is that of now then.
#[cfg(test)]
pub(super) fn costs_since_for_test(seen: &mut [u64; COUNTS]) -> String {
    let now = totals_for_test();
    let was = std::mem::replace(seen, now);
    let of = |what: N| now[what as usize] - was[what as usize];
    let binds = of(N::Dispatches);
    let share = |what: N| of(what) as f64 / binds.max(1) as f64;
    format!(
        "ns_a_bind={} ns_a_bind_run={} [its clock={}] of {} timed, {}; a bind: walks={:.2} pushes={:.2} named={:.2} picked={:.2} picks_stood={:.2} compared={:.3}; {} ns a list at its submission",
        of(N::Nanos) / of(N::Timed).max(1), of(N::RunNanos) / of(N::RunTimed).max(1), of(N::RunClockNanos) / of(N::RunTimed).max(1), of(N::Timed), parts::line(&std::array::from_fn(|at| now[at] - was[at])),
        share(N::Walks), share(N::Pushes), share(N::Named), share(N::Picked), share(N::PicksStood), share(N::Compared), of(N::PicksAtSubmissionNanos) / of(N::PicksAtSubmission).max(1)
    )
}

/// What this thread and those that ended have counted of `what`.
#[cfg(test)]
pub(super) fn counted(what: N) -> u64 {
    LOCAL.with(Local::flush);
    totals()[what as usize]
}

#[cfg(test)]
pub(super) fn found_in(heap: HeapName) -> u64 {
    LOCAL.with(Local::flush);
    TOTAL[FIRST_HEAP + heap as usize].load(Relaxed)
}

#[cfg(test)]
#[test]
fn the_line_has_both_paths_their_share_and_why() {
    let mut counts = [0; COUNTS];
    (counts[N::Draws as usize], counts[N::ListDraws as usize], counts[N::Dispatches as usize]) = (300, 100, 10);
    (counts[N::Nanos as usize], counts[N::Timed as usize]) = (900, 3);
    (counts[N::RunNanos as usize], counts[N::RunClockNanos as usize], counts[N::RunTimed as usize]) = (600, 330, 3);
    (counts[FIRST_WHY + 1], counts[FIRST_HEAP + HeapName::Coherent as usize]) = (100, 7);
    let line = line(&counts, 10).unwrap();
    for part in ["draws records=30.0 (75.0%) left_out=10.0", "dispatches records=1.0 (100.0%) left_out=0.0", " replacement=10.0/0.0;", "ns_a_bind=300 ns_a_bind_run=200 [its clock=110];", "coherent=7] bind_parts_ns/times[of 0 timed: rest=0/0.00 ", " clock=0/0.00] compared=0 of_one_walk_in=1024 waited=0 "] {
        assert!(line.contains(part), "{part:?} in {line}");
    }
    let since = super::report::faults_line();
    for name in ["on_lists_while_off", "card_gap", "view_ended", "short_card_copy_refused", "short_uncopied", "short_overtaken", "short_unmapped", "sampler_rewritten", "versions_full", "versions_long", "plan_fault", "root_view", "root_slots", "no_host_block", "patch_no_memory", "unnamed_entries", "image_unused", "not_memory", "structure_not_final", "fill_before_live", "fill_left_out", "slots_full", "slot_reused_before_run", "slot_reused_in_flight", "slot_shows_other", "slot_freed_while_named", "slot_freed_on_card", "bind_push_differs", "push_word_differs", "set_shows_other", "picked_nowhere", "stale_bind_resting", "stale_bind_free", "copied_in_table", "null_root_views", "null_tables_in_memory"] {
        assert!(since.contains(&format!(" {name}=")), "{name} in {since}");
    }
    let none = super::report::line;
    assert_eq!((none(&counts, 0), none(&[0; COUNTS], 10)), (None, None));
}
