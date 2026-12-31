//! Pure-data inspection of one v2 translation: disassembly, phase timings, IR snapshots and def-use cones.
use super::cfg::{Edge, Terminator};
use super::V2Output;
use super::contracts::{V2Error, V2Options, WaveModel, WavePlan};
use super::wave::{RouteChoice, RouteRefusal, ThreadForm};
use super::wave::pairs::LaneProof;
use super::driver::{Observer, run};
use super::ir::{Module, Op, Ty, ValueId, Width};
use super::pass::PassEvent;
use super::wave::dependence::{Dependence, HalfClasses, Mode, Site};
use crate::{HwStage, NativeProgram, gfx10};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

pub use super::driver::Checkpoint;

const PHASES: [&str; 6] = ["decode", "lift", "opt", "bind", "wave", "emit"];

#[derive(Debug, Default)]
pub struct InspectRequest {
    pub dump_stages: Vec<Checkpoint>,
    pub trace_vals: Vec<u32>,
    pub trace_depth: usize,
    pub include_disasm: bool,
    /// Seeds the referee runs a proven thread form with; 0 leaves it out.
    pub referee_seeds: u64,
}

#[derive(Debug)]
pub struct Snapshot {
    pub at: Checkpoint,
    pub blocks: usize,
    pub values: usize,
    pub effects: usize,
    pub dumped: bool,
    pub ir: String,
    pub traces: Vec<String>,
}

#[derive(Debug)]
pub struct InspectReport {
    pub stage: HwStage,
    pub guest_wave64: bool,
    pub host: Width,
    pub workgroup_size: Option<[u32; 3]>,
    pub disasm: Vec<String>,
    /// The last entry is the phase that produced `outcome`'s error, or `emit` on success.
    pub phases: Vec<(&'static str, Duration)>,
    pub pass_timings: Vec<PassEvent>,
    pub snapshots: Vec<Snapshot>,
    pub model: Option<WaveModel>,
    /// Why the wide Wave64 route tried before `model` was refused.
    pub refused_first: Option<RouteRefusal>,
    /// How the choice between the two wide Wave64 routes fell.
    pub choice: Option<RouteChoice>,
    /// The LDS accesses whose lanes the route must order, and which of them needed no loop.
    pub lane_proofs: Vec<LaneProof>,
    /// Cross-half obstacles of a Wave64 guest's bound module, as `Mode::Halves` sees them.
    pub obstacles: Vec<String>,
    /// Each `Pending` descriptor arm of the bound module no witness discharges, or each `Refused` data-phi arm opt
    /// left, with where its route observes it.
    pub pending: Vec<String>,
    /// Each Rule 12 stale root the bound module keeps, with the web node and observer that keep it.
    pub stale_webs: Vec<String>,
    pub outcome: Result<usize, V2Error>,
    /// Whether the module has a thread form, or each reason why not.
    pub threads: Vec<String>,
    /// What the referee found when it ran the thread form against the wave's.
    pub referee: Vec<String>,
}

struct WaveOnly;

impl Observer for WaveOnly {
    const OFFERS_THREADS: bool = false;
}

/// The program on its wave route, whether or not it has a thread form.
pub fn wave_form(container: &[u8], native: &NativeProgram, options: V2Options) -> Result<V2Output, V2Error> {
    run(container, native, options, &mut WaveOnly)
}

/// Runs exactly `driver::translate`'s phases, tapping each checkpoint.
pub fn inspect(
    container: &[u8],
    native: &NativeProgram,
    options: V2Options,
    req: &InspectRequest,
) -> InspectReport {
    let mut tap = Tap {
        req,
        mark: Instant::now(),
        disasm: Vec::new(),
        phases: Vec::new(),
        pass_timings: Vec::new(),
        snapshots: Vec::new(),
        model: None,
        refused_first: None,
        choice: None,
        lane_proofs: Vec::new(),
        obstacles: Vec::new(),
        pending: Vec::new(),
        stale_webs: Vec::new(),
        threads: Vec::new(),
        referee: Vec::new(),
        wave64: native.wave64,
        failed: false,
    };
    let result = run(container, native, options, &mut tap);
    tap.finish();
    InspectReport {
        stage: native.stage,
        guest_wave64: native.wave64,
        host: options.target.default_width,
        workgroup_size: tap.snapshots.first().and_then(|s| s.workgroup_size),
        disasm: tap.disasm,
        phases: tap.phases,
        pass_timings: tap.pass_timings,
        snapshots: tap.snapshots.into_iter().map(|s| s.snapshot).collect(),
        model: tap.model,
        refused_first: tap.refused_first,
        choice: tap.choice,
        lane_proofs: tap.lane_proofs,
        obstacles: tap.obstacles,
        pending: tap.pending,
        stale_webs: tap.stale_webs,
        threads: tap.threads,
        referee: tap.referee,
        outcome: result.map(|out| out.view().words.len()),
    }
}

struct Tap<'a> {
    req: &'a InspectRequest,
    mark: Instant,
    disasm: Vec<String>,
    phases: Vec<(&'static str, Duration)>,
    pass_timings: Vec<PassEvent>,
    snapshots: Vec<Captured>,
    model: Option<WaveModel>,
    refused_first: Option<RouteRefusal>,
    choice: Option<RouteChoice>,
    lane_proofs: Vec<LaneProof>,
    obstacles: Vec<String>,
    pending: Vec<String>,
    stale_webs: Vec<String>,
    threads: Vec<String>,
    referee: Vec<String>,
    wave64: bool,
    /// The failing phase was already lapped by its snapshot.
    failed: bool,
}

struct Captured {
    snapshot: Snapshot,
    workgroup_size: Option<[u32; 3]>,
}

impl Tap<'_> {
    fn lap(&mut self) {
        self.phases.push((PHASES[self.phases.len().min(5)], self.mark.elapsed()));
    }

    fn finish(&mut self) {
        if !self.failed {
            self.lap();
        }
    }

    fn capture(&mut self, at: Checkpoint, m: &Module) {
        self.lap();
        let dumped = self.req.dump_stages.contains(&at);
        let wanted = dumped || !self.req.trace_vals.is_empty();
        let traces = if wanted {
            let defs = DefUse::new(m);
            self.req.trace_vals.iter().map(|&v| defs.trace(ValueId(v), self.req.trace_depth)).collect()
        } else {
            Vec::new()
        };
        let placed = || m.blocks.iter().flat_map(|b| &b.instructions);
        self.snapshots.push(Captured {
            workgroup_size: m.workgroup_size,
            snapshot: Snapshot {
                at,
                blocks: m.blocks.len(),
                values: placed().count(),
                effects: placed().filter(|id| m.values[id.index()].ty == Ty::Effect).count(),
                dumped,
                ir: if dumped { format_module(m) } else { String::new() },
                traces,
            },
        });
        self.mark = Instant::now();
    }
}

impl Observer for Tap<'_> {
    const RECORDS_PASSES: bool = true;

    fn decoded(&mut self, instructions: &[gfx10::Instruction]) {
        self.lap();
        if self.req.include_disasm {
            let wave64 = self.wave64;
            self.disasm = instructions.iter().map(|i| format!("{:#06x}: {}", i.offset, i.text(wave64))).collect();
        }
        self.mark = Instant::now();
    }

    fn module(&mut self, at: Checkpoint, m: &Module) {
        self.capture(at, m);
        if at == Checkpoint::Bind {
            if m.guest == Width::W64 {
                self.obstacles = obstacles(m);
                self.threads = super::thread_form::report(m);
                if self.req.referee_seeds > 0
                    && let Ok(t) = super::thread_form::of(m, super::contracts::FloatContract::NvObservation)
                {
                    self.referee = super::thread_form::referee::describe(m, &t, self.req.referee_seeds);
                }
            }
            self.pending = pending(m);
            self.stale_webs = super::opt::fold::stale_web_obstacles(m);
            self.mark = Instant::now();
        }
    }

    fn failed(&mut self, at: Checkpoint, m: &Module) {
        self.capture(at, m);
        if at == Checkpoint::Opt {
            self.pending = refused_arms(m);
        }
        self.failed = true;
    }

    fn pass_event(&mut self, event: &PassEvent) {
        self.pass_timings.push(*event);
    }

    fn planned(&mut self, plan: &WavePlan) {
        self.model = Some(plan.model());
        self.refused_first = plan.route().refused_first;
        self.choice = plan.route().choice;
        let route = plan.route();
        // A taken form keeps what `module` found out about it.
        if route.threads == ThreadForm::Taken {
            self.threads.insert(0, "taken".to_string());
        } else {
            self.threads = thread_lines(&route.threads);
        }
        self.lane_proofs = route.exchange.iter().flat_map(|x| &x.lane_proofs).chain(route.pairs.iter().flat_map(|p| &p.lane_proofs)).copied().collect();
        self.capture(Checkpoint::Wave, plan.module());
    }
}

impl InspectReport {
    /// Disassembly, IR dumps and traces as requested; timings only when asked.
    pub fn render(&self, timings: bool) -> String {
        let mut out = String::new();
        let wg = self.workgroup_size.map_or(String::new(), |w| format!(" wg={w:?}"));
        let _ = writeln!(out, "stage={:?} guest=w{} host=w{}{wg} model={:?}", self.stage, if self.guest_wave64 { 64 } else { 32 }, self.host.lanes(), self.model);
        let _ = match &self.outcome {
            Ok(words) => writeln!(out, "result: OK spirv_words={words}"),
            Err(e) => writeln!(out, "result: ERR in {}: {}", self.phases.last().map_or("?", |p| p.0), describe(e)),
        };
        if let Some(r) = self.refused_first {
            let at = r.offset.map_or(String::new(), |o| format!("@{o:#x}: "));
            let _ = writeln!(out, "refused first route: {at}{}", r.obligation);
        }
        if let Some(c) = self.choice {
            let _ = writeln!(out, "wide route choice: {:?}, split exchange adds {} barriers, {} in loops", c.reason, c.added.total, c.added.looped.unwrap_or(0));
        }
        for line in &self.threads {
            let _ = writeln!(out, "thread form: {line}");
        }
        for line in &self.referee {
            let _ = writeln!(out, "referee: {line}");
        }
        for p in &self.lane_proofs {
            let _ = match p.refused {
                Some(why) => writeln!(out, "ordered LDS access: @{:#x} keeps its loop: {why:?}", p.guest_offset),
                None => writeln!(out, "ordered LDS access: @{:#x} runs plain", p.guest_offset),
            };
        }
        for s in &self.snapshots {
            let _ = writeln!(out, "{:?}: blocks={} values={} effects={}", s.at, s.blocks, s.values, s.effects);
        }
        if timings {
            let total: Duration = self.phases.iter().map(|p| p.1).sum();
            let each: Vec<String> = self.phases.iter().map(|(n, d)| format!("{n}={d:.2?}")).collect();
            let _ = writeln!(out, "timings: {} total={total:.2?}", each.join(" "));
            if !self.pass_timings.is_empty() {
                let mut totals: Vec<(&'static str, u32, u64)> = Vec::new();
                for ev in &self.pass_timings {
                    if let Some(entry) = totals.iter_mut().find(|e| e.0 == ev.pass) {
                        entry.1 += 1;
                        entry.2 = entry.2.saturating_add(ev.elapsed_us);
                    } else {
                        totals.push((ev.pass, 1, ev.elapsed_us));
                    }
                }
                let summary: Vec<String> = totals
                    .iter()
                    .map(|(name, calls, us)| {
                        if *calls > 1 {
                            format!("{name}={us}us({calls}x)")
                        } else {
                            format!("{name}={us}us")
                        }
                    })
                    .collect();
                let _ = writeln!(out, "pass timings: {}", summary.join(" "));
                for ev in &self.pass_timings {
                    let flag = if ev.changed { "*" } else { "" };
                    let _ = writeln!(
                        out,
                        "  {:?}::{}[r{}]{flag} {}us blocks={}->{} values={}->{}",
                        ev.phase,
                        ev.pass,
                        ev.round,
                        ev.elapsed_us,
                        ev.blocks_before,
                        ev.blocks_after,
                        ev.values_before,
                        ev.values_after,
                    );
                }
            }
        }
        let failed_opt = self.phases.last().is_some_and(|p| p.0 == "opt");
        if failed_opt || matches!(&self.outcome, Err(V2Error::Refused(r)) if r.phase == super::contracts::Phase::Bind) {
            let _ = writeln!(out, "undischarged arms: {}", self.pending.len());
            for p in &self.pending {
                let _ = writeln!(out, "  {p}");
            }
        }
        if !self.stale_webs.is_empty() {
            let _ = writeln!(out, "kept stale webs: {}", self.stale_webs.len());
            for s in &self.stale_webs {
                let _ = writeln!(out, "  {s}");
            }
        }
        let wave_refusal = matches!(&self.outcome, Err(V2Error::Refused(r)) if r.phase == super::contracts::Phase::Wave);
        if wave_refusal || matches!(self.model, Some(WaveModel::LanePairs | WaveModel::SplitExchange)) {
            let _ = writeln!(out, "halves obstacles: {}", self.obstacles.len());
            for o in &self.obstacles {
                let _ = writeln!(out, "  {o}");
            }
        }
        for line in &self.disasm {
            let _ = writeln!(out, "{line}");
        }
        let last = self.snapshots.len().saturating_sub(1);
        for (i, s) in self.snapshots.iter().enumerate() {
            if s.dumped {
                let _ = write!(out, "== {:?} ==\n{}", s.at, s.ir);
            }
            if s.dumped || i == last {
                for t in &s.traces {
                    let _ = write!(out, "== {:?} {t}", s.at);
                }
            }
        }
        out
    }
}

/// What the thread route made of the module, every refusal on its own line.
fn thread_lines(form: &ThreadForm) -> Vec<String> {
    match form {
        ThreadForm::Untried => Vec::new(),
        ThreadForm::Held => vec!["held: the thread form of this stage is not released".into()],
        ThreadForm::Refused(why) => why
            .iter()
            .map(|r| format!("{:?} v{} @{:#x}{}", r.reason, r.value.0, r.offset, r.from.map_or(String::new(), |(f, at)| format!(" from v{} @{at:#x}", f.0))))
            .collect(),
        ThreadForm::Dropped(r) => {
            vec![format!("proven, but refused by its route{}: {}", r.offset.map_or(String::new(), |o| format!(" @{o:#x}")), r.obligation)]
        }
        ThreadForm::Taken => vec!["taken".to_string()],
    }
}

/// One line per `Pending` descriptor arm no witness discharges: the phi, the arm's edge and where its route is observed.
fn pending(m: &Module) -> Vec<String> {
    use super::wave::guards::{Witness, route, witnesses};
    let found = witnesses(m);
    let mut place = None;
    let mut out = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        let Op::DescriptorPhi(arms) = &v.op else { continue };
        let phi = ValueId(i as u32);
        for (edge, arm) in arms {
            let super::ir::DescriptorArm::Pending(why) = arm else { continue };
            let discharged = |w: &Witness| w.edge() == *edge && !matches!(w, Witness::DeadAccess { phi: p, .. } if *p != phi);
            if found.iter().any(discharged) {
                continue;
            }
            let place = place.get_or_insert_with(|| super::opt::Placement::of(m));
            let seen = match route(m, place, phi, *edge) {
                Ok(()) => continue,
                Err(seen) => seen,
            };
            out.push(format!("v{} @{:#x} b{}.{} {why:?}: observed {seen:?}", phi.0, v.offset, edge.from.0, edge.successor));
        }
    }
    out
}

/// One line per `Refused` data-phi arm or select operand: the phi and the arm's edge, or the select, and where its route is observed.
fn refused_arms(m: &Module) -> Vec<String> {
    let place = super::opt::Placement::of(m);
    let mut out = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        let Op::Phi(arms) = &v.op else { continue };
        for &(edge, a) in arms {
            let Op::Refused(why) = m.values[a.index()].op else { continue };
            if let Err(seen) = super::wave::guards::route(m, &place, ValueId(i as u32), edge) {
                out.push(format!("v{i} @{:#x} b{}.{} {why:?}: observed {seen:?}", v.offset, edge.from.0, edge.successor));
            }
        }
    }
    for (sel, r) in super::opt::refused_selects(m) {
        let Op::Refused(why) = m.values[r.index()].op else { continue };
        if let Err(seen) = super::wave::guards::unread_route(m, &place, r, sel) {
            out.push(format!("v{} @{:#x} select {why:?}: observed {seen:?}", sel.0, m.values[sel.index()].offset));
        }
    }
    out
}

/// One line per `Mode::Halves` obstacle: kind, reach and the site's value or branch.
fn obstacles(m: &Module) -> Vec<String> {
    let dep = Dependence::analyze(m, Mode::Halves);
    let reach = |v: ValueId| dep.reach.get(v.index()).map_or("?".to_string(), |r| format!("{r:?}"));
    dep.obstacles
        .iter()
        .map(|o| match o.site {
            Site::Value(v) => {
                let source = match &m.values[v.index()].op {
                    Op::Lane(_, a) if m.stage != HwStage::Cs && m.stage != HwStage::Ms => a.as_slice().first().map_or(String::new(), |&x| {
                        format!(" source_half_classes={}", HalfClasses::new(m, &dep.reach, &dep.writes).distinct(x))
                    }),
                    _ => String::new(),
                };
                format!("{:?} reach={}{source}: {}", o.kind, reach(v), value_line(m, v))
            }
            Site::Branch(b) => {
                let t = &m.blocks[b.0].terminator;
                let cond = match t {
                    Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } => format!(" reach={}", reach(*c)),
                    _ => String::new(),
                };
                let roots = match t {
                    Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } => cone_roots(m, &dep, *c),
                    _ => Vec::new(),
                };
                let roots: Vec<String> = roots
                    .iter()
                    .map(|r| format!("v{}:{}", r.0, format!("{:?}", m.values[r.index()].op).split(['(', ' ', '{']).next().unwrap_or("")))
                    .collect();
                format!("{:?}{cond} roots=[{}]: b{} {}", o.kind, roots.join(", "), b.0, terminator(t))
            }
        })
        .collect()
}

/// Values in `x`'s operand cone whose reach exceeds the halves limit while every operand's stays within it.
fn cone_roots(m: &Module, dep: &Dependence, x: ValueId) -> Vec<ValueId> {
    let limit = Dependence::limit(m, Mode::Halves);
    let wide = |v: ValueId| dep.reach.get(v.index()).is_some_and(|&r| r > limit);
    let (mut seen, mut work, mut roots) = (vec![false; m.values.len()], vec![x], Vec::new());
    while let Some(v) = work.pop() {
        if !wide(v) || std::mem::replace(&mut seen[v.index()], true) {
            continue;
        }
        let value = &m.values[v.index()];
        let inputs: Vec<ValueId> = value.op.operands().chain(value.guard.map(|g| g.0)).collect();
        if inputs.iter().all(|&o| !wide(o)) {
            roots.push(v);
        }
        work.extend(inputs);
    }
    // No root: the wide values close a cycle through phis; name them instead.
    if roots.is_empty() {
        roots = (0..m.values.len())
            .filter(|&i| seen[i] && !matches!(m.values[i].op, Op::Phi(_)))
            .map(|i| ValueId(i as u32))
            .collect();
    }
    roots.sort_unstable_by_key(|v| v.0);
    roots
}

fn describe(e: &V2Error) -> String {
    match e {
        V2Error::Refused(r) => {
            let pass = r.pass.map_or(String::new(), |p| format!("::{p}"));
            let at = r.offset.map_or(String::new(), |o| format!(" at {o:#x}"));
            format!("refused in {:?}{pass}{at}: {}", r.phase, r.obligation)
        }
        V2Error::PassInvalid { phase, pass, round, error } => {
            format!("invalid IR in {phase:?}::{pass}[r{round}]: {error:?}")
        }
        other => format!("{other:?}"),
    }
}

fn edge(e: &Edge) -> String {
    format!("b{}[v{}]", e.to.0, e.exec.0.0)
}

fn terminator(t: &Terminator) -> String {
    match t {
        Terminator::Jump(e) => format!("jump {}", edge(e)),
        Terminator::If { condition, yes, no } => format!("if v{} ? {} : {}", condition.0, edge(yes), edge(no)),
        Terminator::Switch { selector, default, cases } => {
            let arms: Vec<String> = cases.iter().map(|(k, e)| format!("{k}=>{}", edge(e))).collect();
            format!("switch v{} [{}] default {}", selector.0, arms.join(", "), edge(default))
        }
        Terminator::Break(e) => format!("break {}", edge(e)),
        Terminator::Continue(e) => format!("continue {}", edge(e)),
        Terminator::Return => "return".to_string(),
    }
}

/// `vN : Ty = Op @pc`, or `eN [lanes=vM] Op @pc` for effects.
fn value_line(m: &Module, id: ValueId) -> String {
    let v = &m.values[id.index()];
    let guard = v.guard.map_or(String::new(), |g| format!(" guard=v{}", g.0.0));
    if v.ty != Ty::Effect {
        return format!("v{} : {:?} = {:?}{guard} @{:#x}", id.0, v.ty, v.op, v.offset);
    }
    let lanes = match &v.op {
        Op::Mem(a) => format!(" [lanes=v{}]", a.lanes.0.0),
        Op::Io(a) => format!(" [lanes=v{}]", a.lanes.0.0),
        _ => String::new(),
    };
    format!("e{}{lanes} {:?}{guard} @{:#x}", id.0, v.op, v.offset)
}

pub fn format_module(m: &Module) -> String {
    let mut preds = vec![Vec::new(); m.blocks.len()];
    for (b, block) in m.blocks.iter().enumerate() {
        for e in block.terminator.edges() {
            preds[e.to.0].push(format!("b{b}"));
        }
    }
    let mut out = String::new();
    for (b, block) in m.blocks.iter().enumerate() {
        let _ = writeln!(out, "b{b} exec=v{} preds=[{}]", block.exec.0.0, preds[b].join(","));
        for &id in &block.instructions {
            let _ = writeln!(out, "  {}", value_line(m, id));
        }
        let _ = writeln!(out, "  -> {}", terminator(&block.terminator));
    }
    out
}

/// Where each value is defined and every place that reads it.
struct DefUse<'m> {
    m: &'m Module,
    home: Vec<Option<usize>>,
    users: Vec<Vec<String>>,
}

impl<'m> DefUse<'m> {
    fn new(m: &'m Module) -> Self {
        let mut d = Self { m, home: vec![None; m.values.len()], users: vec![Vec::new(); m.values.len()] };
        let read = |d: &mut Self, v: ValueId, by: String| {
            if let Some(u) = d.users.get_mut(v.index())
                && u.last() != Some(&by)
            {
                u.push(by);
            }
        };
        for (b, block) in m.blocks.iter().enumerate() {
            read(&mut d, block.exec.0, format!("b{b}.exec"));
            for e in block.terminator.edges() {
                read(&mut d, e.exec.0, format!("b{b}.edge->b{}", e.to.0));
            }
            match &block.terminator {
                Terminator::If { condition: v, .. } | Terminator::Switch { selector: v, .. } => read(&mut d, *v, format!("b{b}.term")),
                _ => {}
            }
            for &id in &block.instructions {
                d.home[id.index()] = Some(b);
                let v = &m.values[id.index()];
                for o in v.op.operands().chain(v.guard.map(|g| g.0)) {
                    read(&mut d, o, if v.ty == Ty::Effect { format!("e{}", id.0) } else { format!("v{}", id.0) });
                }
            }
        }
        d
    }

    fn trace(&self, root: ValueId, depth: usize) -> String {
        let depth = if depth == 0 { 12 } else { depth };
        let mut out = format!("trace v{} (depth {depth})\n", root.0);
        if root.index() >= self.m.values.len() {
            let _ = writeln!(out, "  not in module ({} values)", self.m.values.len());
            return out;
        }
        let mut seen = vec![false; self.m.values.len()];
        self.cone(root, 0, depth, &mut seen, &mut out);
        let _ = writeln!(out, "  users of v{}: [{}]", root.0, self.users[root.index()].join(", "));
        out
    }

    fn cone(&self, id: ValueId, level: usize, depth: usize, seen: &mut [bool], out: &mut String) {
        let Some(&was) = seen.get(id.index()) else {
            let _ = writeln!(out, "{:w$}v{} <out of range>", "", id.0, w = 2 * level + 2);
            return;
        };
        let home = self.home[id.index()].map_or(String::new(), |b| format!(" [b{b}]"));
        let line = value_line(self.m, id);
        if was {
            let _ = writeln!(out, "{:w$}{} (seen above)", "", line.split(' ').next().unwrap_or(""), w = 2 * level + 2);
            return;
        }
        seen[id.index()] = true;
        let _ = writeln!(out, "{:w$}{line}{home}", "", w = 2 * level + 2);
        if level >= depth {
            return;
        }
        let v = &self.m.values[id.index()];
        for o in v.op.operands().chain(v.guard.map(|g| g.0)) {
            self.cone(o, level + 1, depth, seen, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::wave::build::{Build, IntOp, args, barrier, caps, options};
    use super::*;
    use crate::{ComputeIo, StageIo};

    fn add_chain() -> Module {
        let mut b = Build::cs(Width::W32, [64, 1, 1]);
        let x = b.value(0, Ty::U32, Op::Bits(5));
        let y = b.value(0, Ty::U32, Op::Bits(7));
        let s = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x, y])));
        b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s, s])));
        b.effect(0, barrier);
        b.m
    }

    #[test]
    fn ir_dump_shows_values_effects_and_terminators() {
        let text = format_module(&add_chain());
        assert!(text.contains("b0 exec=v0 preds=[]"), "{text}");
        assert!(text.contains("v2 : S(U32) = Bits(5) @0x2"), "{text}");
        assert!(text.contains("e6 [lanes=v0] Io("), "{text}");
        assert!(text.trim_end().ends_with("-> return"), "{text}");
    }

    #[test]
    fn trace_cone_lists_operands_once_and_direct_users() {
        let m = add_chain();
        let text = DefUse::new(&m).trace(ValueId(5), 12);
        assert!(text.contains("v5 : S(U32) = Int(Add"), "{text}");
        assert!(text.contains("v2 : S(U32) = Bits(5)") && text.contains("v3 : S(U32) = Bits(7)"), "{text}");
        assert!(text.contains("(seen above)"), "repeated operand v4 is not re-expanded: {text}");
        let leaf = DefUse::new(&m).trace(ValueId(4), 12);
        assert!(leaf.contains("users of v4: [v5]"), "{leaf}");
        assert!(DefUse::new(&m).trace(ValueId(99), 12).contains("not in module"));
    }

    #[test]
    fn halves_obstacles_name_the_cross_half_read_and_none_for_lane_local_code() {
        use crate::v2::ir::{Input, LaneOp, SysValue};
        use super::super::wave::build::lds_store;
        let module = |cross: bool| {
            let mut b = Build::cs(Width::W64, [64, 1, 1]);
            let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
            let data = if cross { b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, user]))) } else { lane };
            let two = b.value(0, Ty::U32, Op::Bits(2));
            let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
            b.effect(0, |after| lds_store(after, slot, data));
            b.m.verify().unwrap();
            b.m
        };
        let found = obstacles(&module(true));
        assert!(found.len() == 1 && found[0].starts_with("ReadLane reach=Wave: v") && found[0].contains("Lane(Read"), "{found:?}");
        let report = InspectReport {
            stage: HwStage::Cs,
            guest_wave64: true,
            host: Width::W32,
            workgroup_size: Some([64, 1, 1]),
            disasm: vec![],
            phases: vec![],
            pass_timings: vec![],
            snapshots: vec![],
            model: Some(WaveModel::LanePairs),
            refused_first: Some(RouteRefusal { offset: Some(0x40), obligation: "split" }),
            choice: None,
            obstacles: found,
            pending: vec![],
            stale_webs: vec![],
            threads: Vec::new(),
            referee: Vec::new(),
            outcome: Ok(1),
            lane_proofs: Vec::new(),
        };
        assert!(report.render(false).contains("halves obstacles: 1\n  ReadLane"));
        assert!(report.render(false).contains("refused first route: @0x40: split\n"));
        assert!(obstacles(&module(false)).is_empty());
    }

    #[test]
    fn a_refused_select_operand_read_outside_its_lanes_is_listed_with_where_it_is_observed() {
        use super::super::wave::build::{ExecMask, MaskOp, SysValue, cmp_lt, export};
        let module = |narrow: bool| {
            let mut b = Build::cs(Width::W64, [64, 1, 1]);
            let refused = b.value(0, Ty::U32, Op::Refused("merged-stage system VGPR"));
            let id = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let three = b.value(0, Ty::U32, Op::Bits(3));
            let below = b.value(0, Ty::BOOL, cmp_lt(id, three));
            let x = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[below])));
            let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[x])));
            let s = b.value(0, Ty::U32, Op::Select { condition: bit, yes: id, no: refused });
            let f = b.value(0, Ty::F32, Op::Bitcast(s));
            b.effect(0, |after| match export(after, f) {
                Op::Io(mut io) => {
                    io.lanes = ExecMask(if narrow { x } else { ValueId(0) });
                    Op::Io(io)
                }
                op => op,
            });
            b.m.verify().unwrap();
            (b.m, s)
        };
        let (wide, s) = module(false);
        let found = refused_arms(&wide);
        assert!(
            found.len() == 1 && found[0].starts_with(&format!("v{} @", s.0)) && found[0].contains("select \"merged-stage system VGPR\": observed Some(Read"),
            "{found:?}"
        );
        assert!(refused_arms(&module(true).0).is_empty(), "the export reads the select only in x, where it takes id");
    }

    #[test]
    fn refusal_is_captured_with_phase_and_no_snapshots() {
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [64, 1, 1] }),
            code: vec![0, 0, 0],
        };
        let req = InspectRequest { include_disasm: true, ..InspectRequest::default() };
        let report = inspect(&[], &native, options(caps(Width::W32, true)), &req);
        assert!(report.outcome.is_err() && report.snapshots.is_empty());
        assert_eq!(report.phases.last().map(|p| p.0), Some("decode"));
        assert!(report.render(true).contains("result: ERR in decode"));
    }

    #[test]
    fn ir_dump_and_trace_handle_host_subgroup_any() {
        use crate::v2::ir::HostOp;
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let any = b.value(0, Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: ValueId(0) }));
        b.m.verify().unwrap();
        let text = format_module(&b.m);
        assert!(text.contains("Host(SubgroupAny { exec: ValueId(0) })"), "{text}");
        let trace = DefUse::new(&b.m).trace(any, 12);
        assert!(trace.contains("EntryExec"), "{trace}");
    }

    #[test]
    fn describe_and_render_report_pass_invalid_and_pass_timings() {
        use super::super::contracts::{Phase, Refusal};
        use super::super::ir::Invalid;
        let pi = V2Error::PassInvalid {
            phase: Phase::Optimize,
            pass: "opt::dce",
            round: 2,
            error: Invalid::Value(ValueId(7)),
        };
        assert_eq!(describe(&pi), "invalid IR in Optimize::opt::dce[r2]: Value(ValueId(7))");
        let r = V2Error::Refused(Refusal {
            phase: Phase::Wave,
            pass: Some("post::loop_caps"),
            offset: Some(0x10),
            obligation: "cap failed",
        });
        assert_eq!(describe(&r), "refused in Wave::post::loop_caps at 0x10: cap failed");
        let report = InspectReport {
            stage: HwStage::Cs,
            guest_wave64: false,
            host: Width::W32,
            workgroup_size: Some([64, 1, 1]),
            disasm: vec![],
            phases: vec![],
            pass_timings: vec![
                PassEvent {
                    phase: Phase::Optimize,
                    pass: "opt::dce",
                    round: 0,
                    changed: true,
                    blocks_before: 2,
                    blocks_after: 1,
                    values_before: 10,
                    values_after: 6,
                    elapsed_us: 15,
                },
                PassEvent {
                    phase: Phase::Optimize,
                    pass: "opt::dce",
                    round: 1,
                    changed: false,
                    blocks_before: 1,
                    blocks_after: 1,
                    values_before: 6,
                    values_after: 6,
                    elapsed_us: 5,
                },
            ],
            snapshots: vec![],
            model: Some(WaveModel::Native(Width::W32)),
            refused_first: None,
            choice: None,
            obstacles: vec![],
            pending: vec![],
            stale_webs: vec![],
            threads: Vec::new(),
            referee: Vec::new(),
            outcome: Ok(1),
            lane_proofs: Vec::new(),
        };
        let rendered = report.render(true);
        assert!(rendered.contains("pass timings: opt::dce=20us(2x)"), "{rendered}");
        assert!(rendered.contains("Optimize::opt::dce[r0]* 15us"), "{rendered}");
        assert!(!report.render(false).contains("pass timings:"));
    }
}
