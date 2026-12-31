//! Pair capture (`VSV_CAPTURE_PAIRS`): records the prepass draw and the g-buffer draw of one mesh in one frame, or neither.

mod book;
mod key;
mod planner;
#[cfg(test)]
mod planner_tests;
mod singles;
#[cfg(test)]
mod singles_tests;
mod targets;
#[cfg(test)]
mod recorder_tests;
#[cfg(test)]
mod title_shader_tests;

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

use vesuvite_perf_format::v1::PairRole;
use vesuvite_perf_format::{MeshFamily, PairSelection, StageId, recorder};

pub(crate) use book::PairBook;
pub(super) use book::lost_already;
pub(crate) use key::{DrawKey, DrawSeen};
pub(crate) use planner::{Outcome, PairTicket, Reason};
use planner::{Planner, Verdict};
use singles::Singles;

const OFF: u8 = 0;
const LOOKING: u8 = 1;
/// Enough meshes are recorded: draws are no longer looked at.
const FINISHED: u8 = 2;

static MODE: AtomicU8 = AtomicU8::new(OFF);

enum Plan {
    Pairs(Planner),
    /// One draw of each listed pipeline.
    Singles(Singles),
}

impl Plan {
    fn report(&self) -> vesuvite_perf_format::v1::PairCaptureReport {
        match self {
            Self::Pairs(p) => p.report(),
            Self::Singles(s) => s.report(),
        }
    }

    fn finished(&self) -> bool {
        match self {
            Self::Pairs(p) => p.finished(),
            Self::Singles(s) => s.finished(),
        }
    }
}

struct Session {
    id: u64,
    selection: PairSelection,
    planner: Plan,
    /// Where the capture's footer takes the final report from.
    slot: Option<recorder::PairReportSlot>,
}

impl Session {
    fn write_report(&self) {
        if let Some(slot) = &self.slot {
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(self.planner.report());
        }
    }
}

/// A leaf lock but for the session's report slot.
static SESSION: Mutex<Option<Session>> = Mutex::new(None);

/// What a pipeline's draws are to the selection.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PipelineClass {
    pub(crate) role: PairRole,
    pub(crate) family: MeshFamily,
    pub(crate) needs_probe: bool,
    /// Its line in a list of pipelines.
    pub(crate) listed: Option<usize>,
}

type Classified = super::super::FastMap<u64, Option<PipelineClass>>;

thread_local! {
    /// The answer per pipeline id for one session.
    static CLASSIFIED: RefCell<(u64, Classified)> = RefCell::new((0, Classified::default()));
}

/// Whether the draw is recorded alone, without a partner.
pub(super) fn is_single(link: &vesuvite_perf_format::v1::PairLink) -> bool {
    link.role() == PairRole::Unspecified
}

#[inline(always)]
pub(crate) fn active() -> bool {
    MODE.load(Ordering::Relaxed) != OFF
}

/// `None` when no pair capture runs, else whether it still wants draws.
#[inline(always)]
pub(super) fn wants_draws() -> Option<bool> {
    match MODE.load(Ordering::Relaxed) {
        OFF => None,
        mode => Some(mode == LOOKING),
    }
}

fn with<R>(f: impl FnOnce(&mut Session) -> R) -> Option<R> {
    if !active() {
        return None;
    }
    SESSION.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(f)
}

/// Starts pair mode for a session; `false` leaves it off because the selection is wrong.
pub(super) fn start(session_id: u64, selection: &str) -> bool {
    let parsed = match PairSelection::parse(selection) {
        Ok(parsed) => parsed,
        Err(why) => {
            tracing::error!(selection, %why, "pair capture: {}: {why}; nothing is recorded", vesuvite_perf_format::CAPTURE_PAIRS_ENV);
            return false;
        }
    };
    let wanted = if parsed.is_list() { planner::WANTED_FROM_LIST } else { planner::WANTED_MESHES };
    tracing::info!(selection = parsed.label(), meshes = wanted, "pair capture: looking for meshes");
    let label = parsed.label().to_owned();
    let planner = match parsed.draws() {
        Some(list) => {
            tracing::info!(pipelines = list.pipelines.len(), limit_gib = list.limit_gib, "draw list: one draw or dispatch of each listed pipeline is recorded");
            Plan::Singles(Singles::new(label, list))
        }
        None => Plan::Pairs(Planner::new(label, parsed.families().to_vec(), wanted)),
    };
    *SESSION.lock().unwrap_or_else(|e| e.into_inner()) = Some(Session { id: session_id, selection: parsed, planner, slot: None });
    MODE.store(LOOKING, Ordering::Release);
    true
}

pub(super) fn stop() {
    MODE.store(OFF, Ordering::Release);
    if let Some(ended) = SESSION.lock().unwrap_or_else(|e| e.into_inner()).take() {
        ended.write_report();
    }
}

/// Connects the session to its footer, once the recorder can be asked.
pub(super) fn announce() {
    let Some(id) = with(|s| s.id) else { return };
    let slot = recorder::pair_report_slot_for(id);
    if slot.is_none() {
        tracing::error!(session = id, "pair capture: the recorder has no such session, so the file will not say what was left out");
    }
    let _ = with(|s| {
        s.slot = slot;
        s.write_report();
    });
}

fn note_finished(s: &Session) {
    if s.planner.finished() && MODE.compare_exchange(LOOKING, FINISHED, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
        let r = s.planner.report();
        tracing::info!(pairs = r.pairs, meshes = r.meshes, recorded = r.recorded_draws, "pair capture: complete, the capture can be stopped");
    }
}

/// What the pipeline's draws are to the running selection; `stages` gives the geometry and the pixel stage. `needs_probe`: whether it needs the slot probe, asked of a selected pipeline alone; `None` if nobody can say now, and then the next draw asks again.
pub(crate) fn classify<'a>(
    pipeline: u64,
    stages: impl FnOnce() -> Option<(StageId<'a>, Option<StageId<'a>>)>,
    needs_probe: impl FnOnce() -> Option<bool>,
) -> Option<PipelineClass> {
    let session = super::ACTIVE_SESSION_ID.load(Ordering::Acquire);
    let known = CLASSIFIED.with_borrow_mut(|(id, known)| {
        if *id != session {
            known.clear();
            *id = session;
        }
        known.get(&pipeline).copied()
    });
    if let Some(known) = known {
        return known;
    }
    let selected = stages().and_then(|(geometry, pixel)| {
        with(|s| match s.selection.draws() {
            Some(list) => Some((PairRole::Unspecified, MeshFamily::Objects, Some(list.find(geometry.hash, pixel.map(|p| p.hash))?))),
            None => s.selection.classify(geometry, pixel).map(|(role, family)| (role, family, None)),
        })
        .flatten()
    });
    let class = match selected {
        Some((role, family, listed)) => {
            let class = |needs_probe| PipelineClass { role, family, needs_probe, listed };
            let Some(needs_probe) = needs_probe() else { return Some(class(false)) };
            Some(class(needs_probe))
        }
        None => None,
    };
    CLASSIFIED.with_borrow_mut(|(_, known)| known.insert(pipeline, class));
    class
}

/// Whether line `listed` of the list is through, so that nothing need be asked of its draw, which is counted.
pub(crate) fn passes(listed: Option<usize>) -> bool {
    let Some(listed) = listed else { return false };
    with(|s| match &mut s.planner {
        Plan::Singles(l) => l.pass_if_done(listed),
        Plan::Pairs(_) => false,
    })
    .unwrap_or(false)
}

/// Whether the running selection is a list of pipelines, for which the pace of the title does not matter.
pub(super) fn of_a_list() -> bool {
    with(|s| matches!(s.planner, Plan::Singles(_))).unwrap_or(false)
}

/// Counts a matching draw; the ticket lets the draw of `op` be learned or recorded.
pub(crate) fn on_draw(draw: DrawSeen, op: u64) -> Option<PairTicket> {
    with(|s| match (&mut s.planner, draw.listed) {
        (Plan::Pairs(p), _) => p.on_draw(draw, op),
        (Plan::Singles(l), Some(listed)) => l.on_draw(&draw, listed, op),
        (Plan::Singles(_), None) => None,
    })
    .flatten()
}

/// Ends an operation that got a ticket; later calls for it do nothing.
pub(crate) fn settle(op: u64, outcome: Outcome) {
    let _ = with(|s| {
        match &mut s.planner {
            Plan::Pairs(p) => p.settle(op, outcome),
            Plan::Singles(l) => l.settle(op, outcome),
        }
        note_finished(s);
    });
}

pub(super) fn fail(op: u64, reason: Reason) {
    settle(op, Outcome::Failed(reason));
}

fn verdict(pair_id: u64) -> Verdict {
    let now = super::frame_now();
    let found = with(|s| match &s.planner {
        Plan::Pairs(p) => Some(p.verdict(pair_id, now)),
        Plan::Singles(_) => None,
    });
    found.flatten().unwrap_or(Verdict::Dead(Reason::PartnerLost))
}

/// Whether `bytes` more of a draw recorded alone fit into the capture; pairs have no limit of their own.
pub(super) fn has_room(bytes: u64) -> bool {
    with(|s| match &mut s.planner {
        Plan::Singles(l) => l.has_room(bytes),
        Plan::Pairs(_) => true,
    })
    .unwrap_or(true)
}

/// Ends a listed draw that is known to lose an input before anything of it is copied.
pub(super) fn lose(op: u64, what: String, why: Reason) {
    note_single(|l| l.note_loss(op, what));
    fail(op, why);
}

/// Whether the listed draw of `op` that left `pixels` pixels is worth keeping.
fn shows(op: u64, pixels: u64) -> bool {
    with(|s| match &mut s.planner {
        Plan::Singles(l) => l.shows(op, pixels),
        Plan::Pairs(_) => true,
    })
    .unwrap_or(true)
}

/// The listed draw of `op` holds `bytes` of copies until it is settled.
pub(super) fn note_copied(op: u64, bytes: u64) {
    note_single(|l| l.note_copied(op, bytes));
}

pub(super) fn note_stored(bytes: u64) {
    note_single(|l| l.note_stored(bytes));
}

fn note_geometry_only(pair_id: u64) {
    let _ = with(|s| {
        if let Plan::Pairs(p) = &mut s.planner {
            p.note_geometry_only(pair_id);
        }
    });
}

/// What `f` says about a draw that is recorded alone.
fn note_single(f: impl FnOnce(&mut Singles)) {
    let _ = with(|s| {
        if let Plan::Singles(l) = &mut s.planner {
            f(l);
        }
    });
}

#[cfg(test)]
pub(crate) fn report_for_test() -> vesuvite_perf_format::v1::PairCaptureReport {
    with(|s| s.planner.report()).expect("a pair capture runs")
}
