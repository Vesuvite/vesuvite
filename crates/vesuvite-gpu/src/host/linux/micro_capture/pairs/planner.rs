//! Decides which draws a pair capture records: a mesh is seen in one frame, learned, then recorded from both its draws.

use std::collections::BTreeMap;

use vesuvite_perf_format::MeshFamily;
use vesuvite_perf_format::v1::{self, PairRole};

use super::super::super::FastMap;
use super::key::{DrawSeen, Instance, Loose, PARTNER_FRAMES, instance_of, match_draws, same_frame, side};
use super::targets::{State, Targets};

/// Distinct meshes after which the recorder stops looking.
pub(crate) const WANTED_MESHES: u64 = 8;
/// The same for a list of shaders, which is written to find one mesh among those that share a pipeline.
pub(crate) const WANTED_FROM_LIST: u64 = 40;
const MAX_LEARNING: usize = 3;
const MAX_TRIES: u32 = 6;
/// Frames an armed mesh may stay out of sight.
const ARMED_FRAMES: u64 = 3;
/// Matching draws of each pass that are looked at per frame, buffers of one draw, and draws of one mesh while it is recorded.
/// They bound the work and the memory under the session's lock.
const MAX_LOOKED: usize = 512;
const MAX_BUFFERS: usize = 64;
const MAX_RIVALS: usize = 64;
/// Frames with draws of both kinds but no match before equal frame numbers count as one frame.
const STRICT_FRAMES: u32 = 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Reason {
    FirstSeen,
    NoPartner,
    Ambiguous,
    TooMany,
    Waiting,
    AlreadyRecorded,
    GivenUp,
    OtherDraw,
    LearnedSlots,
    ProbePending,
    ProbeFailed,
    SlotNotSaved,
    PartnerMissing,
    PartnerLost,
    OtherFrame,
    OtherInstance,
    LostGeometry,
    EmptyWork,
    NotCopied,
    NotSubmitted,
    NotPublished,
    StillInFlight,
    OnRecords,
    ModuleRefused,
    CodeMissing,
    CannotBeSaved,
    NoOutput,
    SizeLimit,
    OnlyCounted,
    NoPixels,
}

impl Reason {
    pub(crate) fn text(self) -> &'static str {
        match self {
            Self::FirstSeen => "first sight of the mesh, which a frame must show before it is recorded",
            Self::NoPartner => "no matching draw in the other pass",
            Self::Ambiguous => "several draws share the mesh and nothing tells its instances apart",
            Self::TooMany => "more matching draws or meshes than the recorder looks at",
            Self::Waiting => "waiting for its turn",
            Self::AlreadyRecorded => "mesh already recorded",
            Self::GivenUp => "mesh given up after repeated failures",
            Self::OtherDraw => "another draw of the mesh is being recorded",
            Self::LearnedSlots => "used to learn its descriptor heap slots",
            Self::ProbePending => "slot probe busy or still compiling",
            Self::ProbeFailed => "slot probe failed",
            Self::SlotNotSaved => "touched a heap slot that was not saved",
            Self::PartnerMissing => "saved, but its partner never came",
            Self::PartnerLost => "saved, but its partner failed",
            Self::OtherFrame => "its partner was submitted in another frame",
            Self::OtherInstance => "its partner reads another instance's data",
            Self::LostGeometry => "a geometry input could not be saved",
            Self::EmptyWork => "the draw had no work",
            Self::NotCopied => "the copies could not be recorded",
            Self::NotSubmitted => "its command list was refused, dropped or lost",
            Self::NotPublished => "the capture writer refused it",
            Self::StillInFlight => "still in flight when the capture ended",
            Self::OnRecords => "the program reads records, of which pairs are not kept yet",
            Self::ModuleRefused => "nobody can say which places of the view heap its module reads",
            Self::CodeMissing => "the code of its modules could not be had",
            Self::CannotBeSaved => "reads an input no capture can hold",
            Self::NoOutput => "all its outputs were bound null, so it wrote nothing",
            Self::OnlyCounted => "used to see that it does something",
            Self::NoPixels => "left no or hardly any pixels",
            Self::SizeLimit => "the capture reached its size limit",
        }
    }

    /// No later draw of the pipeline can end otherwise.
    pub(super) fn is_final(self) -> bool {
        matches!(self, Self::CannotBeSaved | Self::SizeLimit)
    }

    /// The draw did nothing worth recording, but another of its pipeline may.
    pub(super) fn is_idle(self) -> bool {
        matches!(self, Self::EmptyWork | Self::NoOutput | Self::NoPixels)
    }

    /// Not the mesh's fault, so it does not count towards giving it up.
    pub(super) fn is_transient(self) -> bool {
        matches!(self, Self::ProbePending | Self::CodeMissing)
    }
}

/// How an operation that got a [`PairTicket`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Learned,
    /// A draw or dispatch only looked at does something.
    Worked,
    Recorded,
    Failed(Reason),
}

/// The permission to learn or record one draw.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PairTicket {
    pub(crate) pair_id: u64,
    /// `Unspecified` for a draw that is recorded alone.
    pub(crate) role: PairRole,
    /// Names the mesh to the slot probe, which keeps its slots apart from other meshes of the pipeline; never 0.
    pub(crate) variant: u64,
    /// Only run the slot probe; nothing is saved.
    pub(crate) learn: bool,
    /// Only save what tells whether it does anything, groups or pixels: the last one did nothing, and whole copies of the next would be thrown away.
    pub(crate) peek: bool,
    pub(crate) mesh_gpu_va: u64,
}

impl PairTicket {
    pub(crate) fn single(&self) -> bool {
        self.role == PairRole::Unspecified
    }

    /// Which half of the probe buffers a pipeline built for this draw gets.
    pub(crate) fn lane_side(&self) -> usize {
        if self.single() { (self.variant & 1) as usize } else { side(self.role) }
    }

    /// How the pair matches, its frame and what it lost are known once the draws have run.
    pub(crate) fn link(&self) -> v1::PairLink {
        v1::PairLink { pair_id: self.pair_id, role: self.role as i32, mesh_gpu_va: self.mesh_gpu_va, ..Default::default() }
    }
}

/// What may happen to the saved draws of a pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// The partner can still come, or draws that make the pair ambiguous can.
    Wait,
    /// The two draws belong together; `several` other draws show the mesh too.
    Good { several: bool },
    Dead(Reason),
}

#[derive(Clone, Debug)]
enum Side {
    Open,
    /// Nothing to learn here.
    NotNeeded,
    Taken(Box<DrawSeen>),
    Finished,
}

struct Round {
    id: u64,
    target: u64,
    learn: bool,
    armed_at: u64,
    sides: [Side; 2],
    /// All draws seen of the mesh being recorded.
    rivals: Vec<DrawSeen>,
    failed: Option<Reason>,
    geometry_only: bool,
}

impl Round {
    fn over(&self) -> bool {
        self.sides.iter().all(|s| matches!(s, Side::Finished | Side::NotNeeded))
    }

    fn compare(&self, a: &DrawSeen, b: &DrawSeen) -> Instance {
        if self.rivals.len() >= MAX_RIVALS { Instance::Ambiguous } else { instance_of(a, b, self.rivals.iter()) }
    }

    /// Whether the two draws taken belong together, once the frame `now` shows that all draws of theirs were seen.
    fn verdict(&self, now: u64) -> Verdict {
        match (&self.sides, self.failed) {
            (_, Some(Reason::PartnerMissing)) => Verdict::Dead(Reason::PartnerMissing),
            (_, Some(_)) => Verdict::Dead(Reason::PartnerLost),
            ([Side::Taken(p), Side::Taken(g)], None) if now > p.frame.max(g.frame) => match self.compare(p, g) {
                Instance::Only => Verdict::Good { several: false },
                Instance::Told => Verdict::Good { several: true },
                Instance::Other => Verdict::Dead(Reason::OtherInstance),
                Instance::Ambiguous => Verdict::Dead(Reason::Ambiguous),
            },
            _ => Verdict::Wait,
        }
    }
}

pub(crate) struct Planner {
    selection: String,
    families: Vec<MeshFamily>,
    /// Meshes after which it stops looking.
    wanted: u64,
    frame: u64,
    /// The matching draws of this frame and the two before it.
    window: Vec<DrawSeen>,
    /// The prepass and the g-buffer draws of `frame` seen so far.
    looked: [usize; 2],
    targets: Targets,
    loose: FastMap<(u64, u64), Reason>,
    rounds: Vec<Round>,
    ops: FastMap<u64, (u64, usize)>,
    next_round: u64,
    strict: bool,
    unmatched_frames: u32,
    seen: [u64; 2],
    recorded: u64,
    reasons: BTreeMap<Reason, u64>,
    pairs: u64,
    geometry_only_pairs: u64,
}

impl Planner {
    pub(crate) fn new(selection: String, families: Vec<MeshFamily>, wanted: u64) -> Self {
        Self {
            selection,
            families,
            wanted,
            frame: 0,
            window: Vec::new(),
            looked: [0; 2],
            targets: Targets::default(),
            loose: FastMap::default(),
            rounds: Vec::new(),
            ops: FastMap::default(),
            next_round: 1,
            strict: true,
            unmatched_frames: 0,
            seen: [0; 2],
            recorded: 0,
            reasons: BTreeMap::new(),
            pairs: 0,
            geometry_only_pairs: 0,
        }
    }

    /// Whether enough meshes are recorded and nothing is under way.
    pub(crate) fn finished(&self) -> bool {
        self.enough() && self.rounds.is_empty()
    }

    fn enough(&self) -> bool {
        self.pairs - self.geometry_only_pairs >= self.wanted || self.pairs >= 2 * self.wanted
    }

    pub(crate) fn report(&self) -> v1::PairCaptureReport {
        let mut reasons = self.reasons.clone();
        if !self.ops.is_empty() {
            *reasons.entry(Reason::StillInFlight).or_default() += self.ops.len() as u64;
        }
        v1::PairCaptureReport {
            selection: self.selection.clone(),
            prepass_draws: self.seen[0],
            gbuffer_draws: self.seen[1],
            recorded_draws: self.recorded,
            not_recorded: reasons
                .into_iter()
                .map(|(r, draws)| v1::PairReasonCount { reason: r.text().to_owned(), draws })
                .collect(),
            pairs: self.pairs,
            geometry_only_pairs: self.geometry_only_pairs,
            meshes: self.targets.iter().filter(|(_, t)| t.state == State::Recorded).count() as u64,
            wanted_meshes: self.wanted,
            listed: Vec::new(),
        }
    }

    /// Counts a matching draw and returns the ticket if `op` is to learn or record it.
    pub(crate) fn on_draw(&mut self, mut draw: DrawSeen, op: u64) -> Option<PairTicket> {
        draw.op = op;
        if draw.frame > self.frame {
            self.next_frame(draw.frame);
        }
        let me = side(draw.role);
        self.seen[me] += 1;
        self.looked[me] += 1;
        let unwieldy = draw.key.meshes.len().max(draw.key.instances.len()) > MAX_BUFFERS;
        self.note_rival(&draw);
        let ticket = if unwieldy { None } else { self.take(&draw) };
        let skipped = unwieldy || self.looked[me] > MAX_LOOKED;
        if ticket.is_none() {
            let reason = self.why_not(&draw).unwrap_or(if skipped { Reason::TooMany } else { Reason::FirstSeen });
            *self.reasons.entry(reason).or_default() += 1;
        }
        if !skipped && !self.enough() {
            self.window.push(draw);
        }
        ticket
    }

    fn note_rival(&mut self, draw: &DrawSeen) {
        for round in self.rounds.iter_mut().filter(|r| !r.learn && r.rivals.len() < MAX_RIVALS) {
            if draw.key.shares_mesh(&self.targets.get(round.target).meshes) {
                round.rivals.push(draw.clone());
            }
        }
    }

    fn take(&mut self, draw: &DrawSeen) -> Option<PairTicket> {
        let me = side(draw.role);
        for round in self.rounds.iter_mut().filter(|r| r.failed.is_none()) {
            let target = self.targets.get(round.target);
            if !matches!(round.sides[me], Side::Open) || !target.is(draw) {
                continue;
            }
            if !round.learn {
                match &round.sides[1 - me] {
                    Side::Taken(first) => {
                        if !same_frame(first, draw, self.strict) || !matches!(round.compare(first, draw), Instance::Only | Instance::Told) {
                            continue;
                        }
                    }
                    // The prepass comes first in a frame; every second try takes the draws in any order.
                    _ if me == 1 && target.tries.is_multiple_of(2) => continue,
                    _ => {}
                }
            }
            round.sides[me] = Side::Taken(Box::new(draw.clone()));
            self.ops.insert(draw.op, (round.id, me));
            let mesh_gpu_va = draw.key.meshes.iter().copied().find(|m| target.meshes.contains(m)).unwrap_or_default();
            return Some(PairTicket { pair_id: round.id, role: draw.role, variant: round.target, learn: round.learn, peek: false, mesh_gpu_va });
        }
        None
    }

    fn why_not(&self, draw: &DrawSeen) -> Option<Reason> {
        if let Some(t) = self.targets.of(draw) {
            return Some(match t.state {
                State::Recorded => Reason::AlreadyRecorded,
                State::GivenUp => Reason::GivenUp,
                State::Wanted if t.busy => Reason::OtherDraw,
                State::Wanted => Reason::Waiting,
            });
        }
        draw.key.meshes.iter().find_map(|&m| self.loose.get(&(draw.pipeline, m)).copied())
    }

    /// What to do with the saved draws of a pair in the title's frame `now`.
    pub(crate) fn verdict(&self, pair_id: u64, now: u64) -> Verdict {
        self.rounds.iter().find(|r| r.id == pair_id).map_or(Verdict::Dead(Reason::PartnerLost), |r| r.verdict(now))
    }

    pub(crate) fn note_geometry_only(&mut self, pair_id: u64) {
        if let Some(r) = self.rounds.iter_mut().find(|r| r.id == pair_id) {
            r.geometry_only = true;
        }
    }

    /// Ends `op`; only its first outcome counts.
    pub(crate) fn settle(&mut self, op: u64, outcome: Outcome) {
        let Some((id, me)) = self.ops.remove(&op) else { return };
        match outcome {
            Outcome::Recorded => self.recorded += 1,
            Outcome::Worked => unreachable!("only a dispatch of a list is asked for its groups"),
            Outcome::Learned => *self.reasons.entry(Reason::LearnedSlots).or_default() += 1,
            Outcome::Failed(r) => *self.reasons.entry(r).or_default() += 1,
        }
        let Some(at) = self.rounds.iter().position(|r| r.id == id) else { return };
        let round = &mut self.rounds[at];
        round.sides[me] = Side::Finished;
        if outcome == Outcome::Learned {
            self.targets.get_mut(round.target).known[me] = true;
        }
        if let Outcome::Failed(r) = outcome
            && round.failed.is_none()
        {
            round.failed = Some(r);
        }
        self.close_if_over(at);
    }

    fn close_if_over(&mut self, at: usize) {
        let round = &mut self.rounds[at];
        if round.failed.is_some() {
            for s in round.sides.iter_mut().filter(|s| matches!(s, Side::Open)) {
                *s = Side::Finished;
            }
        }
        if !round.over() {
            return;
        }
        let round = self.rounds.swap_remove(at);
        let target = self.targets.get_mut(round.target);
        target.busy = false;
        match round.failed {
            Some(r) => {
                if !r.is_transient() {
                    target.tries += 1;
                }
                if target.tries >= MAX_TRIES {
                    target.state = State::GivenUp;
                }
            }
            None if round.learn => {}
            None => {
                target.state = State::Recorded;
                self.pairs += 1;
                self.geometry_only_pairs += u64::from(round.geometry_only);
            }
        }
    }

    /// Fails rounds whose draws no longer come.
    fn expire(&mut self, now: u64) {
        let mut at = 0;
        while at < self.rounds.len() {
            let round = &mut self.rounds[at];
            let open = round.sides.iter().any(|s| matches!(s, Side::Open));
            let taken = round.sides.iter().find_map(|s| if let Side::Taken(d) = s { Some(d.frame) } else { None });
            let done = round.sides.iter().any(|s| matches!(s, Side::Finished));
            let late = match taken {
                Some(first) if !round.learn => now > first + PARTNER_FRAMES,
                _ => now > round.armed_at + ARMED_FRAMES,
            };
            if !open || !late || round.failed.is_some() {
                at += 1;
                continue;
            }
            for s in round.sides.iter_mut().filter(|s| matches!(s, Side::Open)) {
                *s = Side::Finished;
            }
            if round.learn {
                // What the other side learned stays known.
                if round.over() {
                    let round = self.rounds.swap_remove(at);
                    self.targets.get_mut(round.target).busy = false;
                    continue;
                }
            } else if taken.is_some() || done {
                round.failed = Some(Reason::PartnerMissing);
            } else {
                let round = self.rounds.swap_remove(at);
                self.targets.get_mut(round.target).busy = false;
                continue;
            }
            at += 1;
        }
    }

    fn next_frame(&mut self, now: u64) {
        self.frame = now;
        self.looked = [0; 2];
        for round in self.rounds.iter_mut().filter(|r| !r.sides.iter().any(|s| matches!(s, Side::Taken(_)))) {
            round.rivals.retain(|d| d.frame + PARTNER_FRAMES >= now);
        }
        self.expire(now);
        self.window.retain(|d| d.frame + 2 >= now);
        if self.enough() {
            self.window.clear();
            return;
        }
        self.match_window(now);
        self.arm(now);
    }

    fn match_window(&mut self, now: u64) {
        let (matches, loose) = match_draws(&self.window, self.strict);
        let both = |role| self.window.iter().any(|d| d.role == role);
        if self.targets.is_empty() && matches.is_empty() && both(PairRole::Prepass) && both(PairRole::Gbuffer) {
            self.unmatched_frames += 1;
            if self.strict && self.unmatched_frames >= STRICT_FRAMES {
                self.strict = false;
                tracing::warn!(
                    frames = self.unmatched_frames,
                    "pair capture: no prepass draw shares its camera data with a g-buffer draw; draws are now matched by frame number, so check the camera of each pair"
                );
            }
        }
        self.loose.clear();
        for (i, why) in loose {
            let d = &self.window[i];
            let reason = if why == Loose::Ambiguous { Reason::Ambiguous } else { Reason::NoPartner };
            for &m in &d.key.meshes {
                self.loose.insert((d.pipeline, m), reason);
            }
        }
        self.targets.make_room(now);
        for m in matches {
            let (p, g) = (&self.window[m.prepass], &self.window[m.gbuffer]);
            if !self.targets.note(p, g, &m.meshes, now) {
                for d in [p, g] {
                    self.loose.extend(m.meshes.iter().map(|&a| ((d.pipeline, a), Reason::TooMany)));
                }
            }
        }
    }

    fn arm(&mut self, now: u64) {
        let mut recording = self.rounds.iter().filter(|r| !r.learn).count();
        let mut learning = self.rounds.iter().filter(|r| r.learn).count();
        let shown = |pipelines: [u64; 2]| self.targets.iter().filter(|(_, t)| t.state == State::Recorded && t.pipelines == pipelines).count();
        let rank = |f: MeshFamily| self.families.iter().position(|&x| x == f);
        let ready = self.targets.iter().filter(|(_, t)| t.state == State::Wanted && !t.busy && t.last_seen + 2 >= now);
        let mut order: Vec<_> = ready.map(|(id, t)| (rank(t.family), t.tries, shown(t.pipelines), id)).collect();
        order.sort_unstable();
        for (.., id) in order {
            let target = self.targets.get_mut(id);
            let learn = !target.learned();
            let (count, limit) = if learn { (&mut learning, MAX_LEARNING) } else { (&mut recording, 1) };
            if *count >= limit {
                continue;
            }
            *count += 1;
            target.busy = true;
            let open = |s: usize| if learn && (target.known[s] || !target.needs_probe[s]) { Side::NotNeeded } else { Side::Open };
            let sides = [open(0), open(1)];
            self.rounds.push(Round { id: self.next_round, target: id, learn, armed_at: now, sides, rivals: Vec::new(), failed: None, geometry_only: false });
            self.next_round += 1;
        }
    }

    #[cfg(test)]
    pub(super) fn sizes_for_test(&self) -> (usize, usize) {
        self.targets.sizes_for_test()
    }
}
