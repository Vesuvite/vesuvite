//! Records one whole draw or dispatch of each listed pipeline, preferring a large one.

use std::collections::BTreeMap;

use vesuvite_perf_format::DrawList;
use vesuvite_perf_format::v1::{self, PairRole};

use super::super::super::FastMap;
use super::key::DrawSeen;
use super::planner::{Outcome, PairTicket, Reason};

/// Frames a pipeline's draws are looked at before one is chosen, and after which a chosen draw that no longer comes is given up.
const LOOK_FRAMES: u64 = 4;
const ABSENT_FRAMES: u64 = 4;
/// Draws under way at once, those that only learn their slots among them.
const MAX_BUSY: usize = 8;
/// Whole copies at once: as many as wait for the thread that writes them without one being dropped.
const MAX_RECORDING: usize = super::super::PUBLISH_QUEUE_DEPTH;
/// What whole copies may hold until they are written; one alone may be larger.
const MAX_COPIED: u64 = 1 << 30;
/// Failures of one draw before another is chosen, and of all draws of a pipeline; a draw without work counts less.
const TRIES_PER_DRAW: u32 = 4;
const MAX_FAILURES: u32 = 96;
const FAILURE: u32 = 4;
const NO_WORK: u32 = 1;
/// After a draw without work, up to this many draws are let pass, since one pass may draw the same buffers several times.
const MAX_SKIP: u32 = 13;
const MAX_PASSED_OVER: usize = 32;
/// Pixels a draw should leave to be kept; every round over a pipeline's draws without one halves it.
const WANTED_PIXELS: u64 = 1024;

/// The search for a draw that shows, by its place among the pipeline's draws of a frame: a camera at rest repeats their order.
#[derive(Clone, Debug, Default)]
struct Scan {
    next: u32,
    found: Option<u32>,
    rounds: u32,
}

impl Scan {
    /// Whether the draw at place `nth` is the one to look at or to save; `per_frame` is how many the last frame had.
    fn wants(&mut self, nth: u32, per_frame: u32) -> bool {
        if self.found.is_some_and(|at| at >= per_frame) {
            self.found = None;
        }
        if self.found.is_none() && self.next >= per_frame {
            (self.next, self.rounds) = (0, self.rounds + 1);
        }
        nth == self.found.unwrap_or(self.next)
    }

    fn pixels(&self) -> u64 {
        (WANTED_PIXELS >> self.rounds.min(63)).max(1)
    }
}

/// What an operation under way does for its pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Task {
    Learn,
    /// Looks at the draw at this place of the frame.
    Peek(u32),
    Record,
}

/// The draw chosen for a pipeline, found again by its pipeline object and buffers.
struct Chosen {
    pipeline: u64,
    meshes: Vec<u64>,
    size: u64,
    needs_probe: bool,
    dispatch: bool,
    variant: u64,
    learned: bool,
    last_seen: u64,
    tries: u32,
}

impl Chosen {
    fn of(draw: &DrawSeen, variant: u64) -> Self {
        Self {
            pipeline: draw.pipeline,
            meshes: draw.key.meshes.clone(),
            size: draw.key.size,
            needs_probe: draw.needs_probe,
            dispatch: draw.key.dispatch,
            variant,
            learned: false,
            last_seen: draw.frame,
            tries: 0,
        }
    }

    fn is(&self, d: &DrawSeen) -> bool {
        if d.key.dispatch {
            // Its groups may change every frame, so any that is not far smaller will do.
            return self.pipeline == d.pipeline && d.key.size >= self.size / 2;
        }
        self.pipeline == d.pipeline && self.size == d.key.size && (self.meshes.is_empty() || d.key.shares_mesh(&self.meshes))
    }
}

#[derive(Default)]
struct Entry {
    label: String,
    draws: u64,
    /// The largest draw since `look_from`.
    best: Option<Chosen>,
    look_from: u64,
    chosen: Option<Chosen>,
    /// The operation under way.
    busy: Option<(u64, Task)>,
    /// The frame of the last draw, its place there, and the draws of the frame before.
    counted: (u64, u32, u32),
    /// Set once a draw was hidden.
    scan: Option<Scan>,
    pixels: Option<u64>,
    failures: u32,
    skip: u32,
    empty: u32,
    /// The last dispatch had no groups; the next are only asked for theirs.
    idle: bool,
    /// Sizes and buffers of draws that failed too often.
    passed_over: Vec<(u64, Vec<u64>)>,
    kept: bool,
    given_up: bool,
    why: String,
    work: u64,
}

impl Entry {
    fn done(&self) -> bool {
        self.kept || self.given_up
    }

    /// Counts a draw; its place among the frame's.
    fn place(&mut self, frame: u64) -> u32 {
        let (seen, nth, _) = &mut self.counted;
        if *seen == frame {
            *nth += 1;
        } else {
            self.counted = (frame, 0, *nth + 1);
        }
        self.counted.1
    }

    fn look_again(&mut self, now: u64) {
        (self.best, self.chosen, self.look_from) = (None, None, now);
    }

    fn was_passed_over(&self, d: &DrawSeen) -> bool {
        self.passed_over.iter().any(|(size, meshes)| *size == d.key.size && (meshes.is_empty() || d.key.shares_mesh(meshes)))
    }
}

pub(crate) struct Singles {
    selection: String,
    entries: Vec<Entry>,
    ops: FastMap<u64, usize>,
    last_variant: u64,
    seen: u64,
    recorded: u64,
    reasons: BTreeMap<Reason, u64>,
    /// Bytes this capture's listed draws added to the blob store, and what they may add.
    stored: u64,
    most_stored: u64,
    /// Bytes of the copies under way, by operation, and the largest copy so far: 0 before the first.
    copied: FastMap<u64, u64>,
    largest: u64,
    turned_away: TurnedAway,
}

/// The fewest failures among the pipelines that found no place in a frame, and in the frame before it. A pipeline that failed more often leaves its place to them, or a long list would try the lines that can never be kept again and again before the others.
#[derive(Default)]
struct TurnedAway {
    frame: u64,
    fewest: Option<u32>,
    before: Option<u32>,
}

impl TurnedAway {
    fn enter(&mut self, now: u64) {
        if now != self.frame {
            self.before = self.fewest.take().filter(|_| now == self.frame + 1);
            self.frame = now;
        }
    }

    fn note(&mut self, now: u64, failures: u32) {
        self.enter(now);
        self.fewest = Some(self.fewest.map_or(failures, |fewest| fewest.min(failures)));
    }

    /// Whether a pipeline with fewer than `failures` waits for a place.
    fn before(&mut self, now: u64, failures: u32) -> bool {
        self.enter(now);
        [self.fewest, self.before].into_iter().flatten().any(|fewest| fewest < failures)
    }
}

impl Singles {
    pub(super) fn new(selection: String, list: &DrawList) -> Self {
        let entries = list.pipelines.iter().map(|p| Entry { label: p.label(), ..Entry::default() }).collect();
        Self { selection, entries, ops: FastMap::default(), last_variant: 0, seen: 0, recorded: 0, reasons: BTreeMap::new(), stored: 0, most_stored: list.limit_gib << 30, copied: FastMap::default(), largest: 0, turned_away: TurnedAway::default() }
    }

    pub(super) fn finished(&self) -> bool {
        self.ops.is_empty() && self.entries.iter().all(Entry::done)
    }

    pub(super) fn on_draw(&mut self, draw: &DrawSeen, listed: usize, op: u64) -> Option<PairTicket> {
        self.seen += 1;
        let ticket = self.take(draw, listed, op);
        if let Err(why) = ticket {
            *self.reasons.entry(why).or_default() += 1;
        }
        ticket.ok()
    }

    /// Whether the pipeline of line `listed` is through; then its draw is counted here and need not be looked at.
    pub(super) fn pass_if_done(&mut self, listed: usize) -> bool {
        let entry = &mut self.entries[listed];
        if !entry.done() {
            return false;
        }
        entry.draws += 1;
        self.seen += 1;
        *self.reasons.entry(if entry.kept { Reason::AlreadyRecorded } else { Reason::GivenUp }).or_default() += 1;
        true
    }

    fn take(&mut self, draw: &DrawSeen, listed: usize, op: u64) -> Result<PairTicket, Reason> {
        let doing = |what: fn(Task) -> bool| self.ops.values().filter(|&&at| self.entries[at].busy.is_some_and(|b| what(b.1))).count();
        let (busy, recording) = (doing(|t| !matches!(t, Task::Peek(_))), doing(|t| t == Task::Record));
        let room = self.has_room_to_copy(recording);
        let now = draw.frame;
        let entry = &mut self.entries[listed];
        entry.draws += 1;
        let nth = entry.place(now);
        if entry.done() {
            return Err(if entry.kept { Reason::AlreadyRecorded } else { Reason::GivenUp });
        }
        if entry.busy.is_some() {
            return Err(Reason::OtherDraw);
        }
        if entry.look_from == 0 {
            entry.look_from = now.max(1);
        }
        if entry.chosen.as_ref().is_some_and(|c| now > c.last_seen + ABSENT_FRAMES) {
            entry.look_again(now);
        }
        if let Some(scan) = &mut entry.scan {
            if !scan.wants(nth, entry.counted.2) {
                return Err(Reason::OtherDraw);
            }
            if scan.found.is_none() {
                entry.busy = Some((op, Task::Peek(nth)));
                self.ops.insert(op, listed);
                self.last_variant += 1;
                return Ok(PairTicket { pair_id: op, role: PairRole::Unspecified, variant: self.last_variant, learn: false, peek: true, mesh_gpu_va: 0 });
            }
            if entry.chosen.is_none() {
                self.last_variant += 1;
                entry.chosen = Some(Chosen::of(draw, self.last_variant));
            }
        }
        if entry.chosen.is_none() {
            if entry.best.as_ref().is_none_or(|b| draw.key.size > b.size) && !entry.was_passed_over(draw) {
                entry.best = Some(Chosen::of(draw, 0));
            }
            if now < entry.look_from + LOOK_FRAMES {
                return Err(Reason::FirstSeen);
            }
            if entry.best.is_none() {
                // All its draws were passed over: start again with them.
                entry.passed_over.clear();
                entry.look_again(now);
                return Err(Reason::FirstSeen);
            }
            entry.chosen = entry.best.take().map(|c| Chosen { variant: self.last_variant + 1, last_seen: now, ..c });
            self.last_variant += 1;
        }
        let chosen = entry.chosen.as_mut().filter(|c| c.is(draw)).ok_or(Reason::OtherDraw)?;
        chosen.last_seen = now;
        // Its module may only now say so.
        chosen.needs_probe = draw.needs_probe;
        // Buffers that move every frame drop out; the mesh's own stay.
        let stable: Vec<u64> = chosen.meshes.iter().copied().filter(|m| draw.key.meshes.contains(m)).collect();
        if !stable.is_empty() {
            chosen.meshes = stable;
        }
        let peek = draw.key.dispatch && entry.idle;
        let learn = !peek && chosen.needs_probe && !chosen.learned;
        if busy >= MAX_BUSY || !peek && ((!learn && !room) || self.turned_away.before(now, entry.failures)) {
            self.turned_away.note(now, entry.failures);
            return Err(Reason::Waiting);
        }
        if entry.skip > 0 {
            entry.skip -= 1;
            return Err(Reason::OtherDraw);
        }
        entry.busy = Some((op, if peek { Task::Peek(nth) } else if learn { Task::Learn } else { Task::Record }));
        self.ops.insert(op, listed);
        // The variant also names the operation's group: no two draws under way share it.
        Ok(PairTicket { pair_id: op, role: PairRole::Unspecified, variant: chosen.variant, learn, peek, mesh_gpu_va: 0 })
    }

    pub(super) fn settle(&mut self, op: u64, outcome: Outcome) {
        self.copied.remove(&op);
        let Some(listed) = self.ops.remove(&op) else { return };
        let entry = &mut self.entries[listed];
        let task = entry.busy.take().map(|b| b.1);
        match outcome {
            Outcome::Learned => {
                *self.reasons.entry(Reason::LearnedSlots).or_default() += 1;
                if let Some(c) = &mut entry.chosen {
                    c.learned = true;
                }
            }
            Outcome::Worked => {
                *self.reasons.entry(Reason::OnlyCounted).or_default() += 1;
                entry.idle = false;
                if let (Some(scan), Some(Task::Peek(nth))) = (&mut entry.scan, task) {
                    scan.found = Some(nth);
                    entry.chosen = None;
                }
            }
            Outcome::Recorded => {
                self.recorded += 1;
                entry.kept = true;
                tracing::info!(pipeline = %entry.label, work = entry.work, pixels = ?entry.pixels, stored_mib = self.stored >> 20, limit_mib = self.most_stored >> 20, "draw list: recorded");
            }
            Outcome::Failed(why) => {
                *self.reasons.entry(why).or_default() += 1;
                // `note_loss` already said which input was lost.
                if !matches!(why, Reason::LostGeometry | Reason::CannotBeSaved) {
                    entry.why = why.text().to_owned();
                }
                if why.is_transient() {
                    return;
                }
                let peeked = matches!(task, Some(Task::Peek(_)));
                if let Some(scan) = &mut entry.scan
                    && (peeked || why.is_idle())
                {
                    // The next place; a hidden draw costs next to nothing to look at, and the scene may change.
                    scan.next = scan.found.take().unwrap_or(scan.next) + 1;
                    entry.chosen = None;
                    return;
                }
                if why == Reason::NoPixels {
                    (entry.scan, entry.chosen) = (Some(Scan::default()), None);
                    return;
                }
                let dispatch = entry.chosen.as_ref().is_some_and(|c| c.dispatch);
                // A dispatch the title sends without groups costs next to nothing to ask again, and the scene may change.
                entry.failures += if !why.is_idle() { FAILURE } else if dispatch { 0 } else { NO_WORK };
                entry.idle = why == Reason::EmptyWork;
                if why.is_idle() {
                    entry.empty += 1;
                    entry.skip = entry.empty % MAX_SKIP;
                }
                if entry.failures >= MAX_FAILURES || why.is_final() {
                    entry.given_up = true;
                    tracing::warn!(pipeline = %entry.label, why = %entry.why, "draw list: given up");
                }
                let Some(chosen) = &mut entry.chosen else { return };
                chosen.tries += 1;
                // A draw without work stays without: the next largest may have some.
                if chosen.tries >= TRIES_PER_DRAW || why.is_idle() {
                    if entry.passed_over.len() < MAX_PASSED_OVER {
                        entry.passed_over.push((chosen.size, chosen.meshes.clone()));
                    }
                    let now = chosen.last_seen;
                    entry.look_again(now);
                }
            }
        }
    }

    /// Whether another draw may be copied beside the `recording` ones. How large it is nobody knows before its bind, so it counts as the largest so far, and so does one whose copy is not made yet.
    fn has_room_to_copy(&self, recording: usize) -> bool {
        let made: u64 = self.copied.values().sum();
        let to_come = (recording - self.copied.len().min(recording)) as u64 + 1;
        recording == 0 || (self.largest > 0 && recording < MAX_RECORDING && made.saturating_add(to_come.saturating_mul(self.largest)) <= MAX_COPIED)
    }

    /// The draw of `op` holds `bytes` of copies until it is settled.
    pub(super) fn note_copied(&mut self, op: u64, bytes: u64) {
        if self.ops.contains_key(&op) {
            self.copied.insert(op, bytes);
            self.largest = self.largest.max(bytes);
        }
    }

    /// Whether the draw of `op` leaves enough pixels.
    pub(super) fn shows(&mut self, op: u64, pixels: u64) -> bool {
        let Some(&listed) = self.ops.get(&op) else { return true };
        let entry = &mut self.entries[listed];
        entry.pixels = Some(pixels);
        // The first draw is taken if it shows as much as one looks for.
        let wanted = entry.scan.as_ref().map_or(WANTED_PIXELS, Scan::pixels);
        // Between the look and the copy the draw may have moved a little.
        let recording = entry.busy.is_some_and(|b| b.1 == Task::Record) && entry.scan.is_some();
        pixels >= if recording { (wanted / 2).max(1) } else { wanted }
    }

    /// Whether a draw with `bytes` of copies still fits; the first that does not ends the whole list, since a later one would only hide it.
    pub(super) fn has_room(&mut self, bytes: u64) -> bool {
        if self.stored.saturating_add(bytes) <= self.most_stored {
            return true;
        }
        let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
        let open: Vec<&str> = self.entries.iter().filter(|e| !e.done()).map(|e| e.label.as_str()).collect();
        tracing::error!(
            stored_gib = gib(self.stored),
            next_at_most_gib = gib(bytes),
            limit_gib = gib(self.most_stored),
            left_out = open.len(),
            pipelines = ?open,
            "draw list: STOPPED at the size limit, the listed pipelines left out need another capture with a shorter list"
        );
        for entry in self.entries.iter_mut().filter(|e| !e.done()) {
            entry.given_up = true;
            entry.why = Reason::SizeLimit.text().to_owned();
        }
        false
    }

    pub(super) fn note_stored(&mut self, bytes: u64) {
        self.stored = self.stored.saturating_add(bytes);
    }

    #[cfg(test)]
    pub(super) fn limit_for_test(&mut self, bytes: u64) {
        self.most_stored = bytes;
    }

    pub(super) fn note_loss(&mut self, op: u64, what: String) {
        if let Some(&listed) = self.ops.get(&op) {
            self.entries[listed].why = what;
        }
    }

    pub(super) fn note_work(&mut self, op: u64, work: u64) {
        if let Some(&listed) = self.ops.get(&op) {
            self.entries[listed].work = work;
        }
    }

    pub(super) fn report(&self) -> v1::PairCaptureReport {
        let mut reasons = self.reasons.clone();
        if !self.ops.is_empty() {
            *reasons.entry(Reason::StillInFlight).or_default() += self.ops.len() as u64;
        }
        let row = |e: &Entry| v1::ListedDraw {
            pipeline: e.label.clone(),
            draws: e.draws,
            kept: e.kept,
            reason: match (e.draws, e.why.is_empty()) {
                (0, _) if !e.given_up => "never drawn".to_owned(),
                (_, true) if !e.kept => "the capture ended before its turn".to_owned(),
                _ => e.why.clone(),
            },
            work: if e.kept { e.work } else { 0 },
        };
        v1::PairCaptureReport {
            selection: self.selection.clone(),
            gbuffer_draws: self.seen,
            recorded_draws: self.recorded,
            not_recorded: reasons.into_iter().map(|(r, draws)| v1::PairReasonCount { reason: r.text().to_owned(), draws }).collect(),
            listed: self.entries.iter().map(row).collect(),
            ..Default::default()
        }
    }
}
