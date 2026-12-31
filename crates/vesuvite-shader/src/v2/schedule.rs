//! Physical lane ownership and guarded operations in the normalized block graph.
use super::births::EmitOrigins;
use super::cfg::{BlockId, Dominance, StructuredNode, Terminator};
use super::contracts::{RELEASED, WaveModel, WavePlan};
use super::ir::{Address, AtomicOp, ExecMask, ExportTarget, FxMap, FxSet, HostOp, ImageOp, IoOp, MemOp, MemSpace, Module, Op, ValueId};
use super::wave::barriers::BarrierPlan;
#[cfg(test)]
use super::wave::exchange::{Exchange, ExchangePlan};
use super::wave::lower::HostModule;
use super::wave::pairs::PairPlan;
use crate::HwStage;

mod device_order;
mod predicates;
mod sink_alu;
mod trace;
mod trace_blocks;
mod trace_effects;
mod trace_exchange;
mod trace_halves;
mod trace_invocation;
mod trace_lds;
mod trace_serial;
mod trace_tables;
mod trace_views;
mod trace_words;
#[cfg(test)]
mod tests;

pub(super) use device_order::{DeviceOrder, Memories, Reach, loads_constants};
pub(super) use predicates::{
    LaneBool, access_extent, every_descriptor_leaf, lane_bool, lanes_implied, own_lane_set,
    pair_shared, predicate_parts, pure_image_read_op, whole_waves,
};
use sink_alu::sink_single_use_alu;
pub(super) use trace::EmissionTrace;
pub use trace::{TraceMismatch, TraceRule};
use trace_tables::{IMAGE_FETCH, Seen, atomic_opcode, field_atomic, writes};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lanes {
    Native,
    Workgroup,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    Compute,
    Load,
    Store,
    Atomic,
    Export,
    Barrier,
    /// A `SplitExchange` site's workgroup barrier: after its scratch publication (`publish`), a fence, or trailing a loop.
    Exchange { publish: bool },
    /// Any other effect; no emission contract admits it yet.
    Other,
}

impl Action {
    pub fn of(op: &Op) -> Self {
        match op {
            _ if pure_read(op) => Action::Compute,
            Op::Mem(m) => match m.op {
                MemOp::Load | MemOp::Bvh => Action::Load,
                MemOp::Store => Action::Store,
                MemOp::Atomic { .. } => Action::Atomic,
                MemOp::Image(ImageOp::Store { .. }) => Action::Store,
                MemOp::Image(_) => Action::Load,
            },
            Op::Io(io) => match io.op {
                IoOp::Export { .. } if data_export(&io.op) => Action::Export,
                IoOp::Export { .. } => Action::Compute,
                IoOp::Barrier { .. } => Action::Barrier,
                _ => Action::Other,
            },
            Op::Host(HostOp::WorkgroupBarrier { slot, .. }) => Action::Exchange { publish: slot.is_some() },
            Op::Host(HostOp::LeaderBroadcastStore { .. } | HostOp::LoopReport { .. }) => Action::Other,
            _ => Action::Compute,
        }
    }
}

/// An export that stores data; a null or channel-less one only marks the last export, which SPIR-V has no instruction for.
pub(super) fn data_export(op: &IoOp) -> bool {
    matches!(op, IoOp::Export { target, channels, .. } if *target != ExportTarget::Null && *channels != 0)
}

/// The guest effect writes device memory: any store or atomic outside LDS and private memory.
fn writes_device_memory(op: &Op) -> bool {
    matches!(op, Op::Mem(a) if !matches!(a.space, MemSpace::Lds | MemSpace::Private)) && writes(op)
}

/// A mesh entry whose workgroup spans more than one guest wave: `GsAllocReq` cannot be `OpSetMeshOutputsEXT`.
pub(super) fn multi_wave_mesh(m: &Module) -> bool {
    m.stage == HwStage::Ms && m.workgroup_size.is_some_and(|s| s.iter().product::<u32>() > m.guest.lanes())
}

/// The module's only reachable `Return` block, when it tops the region tree so every invocation reaches it exactly once.
pub(super) fn uniform_exit(m: &Module) -> Option<BlockId> {
    let dom = Dominance::forward(m);
    let mut returns = (0..m.blocks.len()).filter(|&b| dom.reachable(b) && matches!(m.blocks[b].terminator, Terminator::Return));
    let exit = BlockId(returns.next()?);
    let top = m.regions.contains(&StructuredNode::Return(exit));
    (returns.next().is_none() && top).then_some(exit)
}

/// An unguarded read of the immutable code-constant table: per-dword clamped, so it is a pure lookup, not an effect.
pub(super) fn pure_read(op: &Op) -> bool {
    matches!(op, Op::Mem(a) if a.space == MemSpace::CodeConst && a.op == MemOp::Load && a.guard.is_none())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Step {
    pub value: ValueId,
    pub lanes: Lanes,
    pub action: Action,
    pub exec: Option<ExecMask>,
    pub guard: Option<ExecMask>,
}

/// The instruction shape a paired access emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectKind {
    /// One `OpLoad` per dword, in address order.
    Load,
    /// One `OpStore` per dword, in address order.
    Store,
    /// One atomic instruction `op` on `words[0].0` whose result is `words[0].1`.
    Atomic { op: u16 },
    /// One image instruction `op` on handle `image` at `coord` (`0` when it takes none), reading or writing `texel`.
    Image { op: u16, image: u32, coord: u32, texel: u32 },
    /// An explicit-level gather: four `OpImageFetch` on `image`, `(coord, texel)` each in gather order, composed into `result`.
    ImageFootprint { image: u32, fetches: [(u32, u32); 4], result: u32 },
    /// A 16-bit store into one dword: relaxed `OpAtomicAnd(pointer, keep)` then `OpAtomicOr(pointer, placed)`.
    SubwordStore { pointer: u32, keep: u32, placed: u32 },
    /// A ray test: one `OpFunctionCall` of the read-only node helper `function` whose result is the effect's.
    Ray { function: u32, result: u32 },
    /// A mesh export of one half: one `OpStore` per `(pointer, value)` into one `Output` array element, the half's slot.
    Export,
    /// Both halves of a `PairPlan::coalesced` add, bound to the low step: one elected `OpAtomicIAdd` of a round's total
    /// at `words[0]`, its old value broadcast as `base`, and `results` the low and high halves' `base + prefix`; the round
    /// runs once at a wave-uniform address, else inside `waterfall`.
    CoalescedAdd { base: u32, results: [u32; 2], waterfall: Option<Waterfall> },
    /// Both halves of a `PairPlan::serial` atomic, bound to the low step: inside `waterfall`, one elected atomic `op` at
    /// `words[0]` per round serves the first remaining guest lane (low half first) and its old value broadcasts as `value`.
    SerialAtomic { op: u16, value: u32, waterfall: Waterfall },
    /// Both halves of a `PairPlan::stores` LDS store, bound to the low step: inside a loop headed by the `remaining` phis, the
    /// elected invocation stores one round's served data, one `OpStore` per dword (`words`), or with `keep` a sub-dword
    /// field's `OpAtomicAnd(words[0].0, keep)` then `OpAtomicOr(words[0].0, words[0].1)`.
    SerialStore { remaining: [u32; 2], keep: Option<u32> },
    /// Branchless wave-uniform `PairPlan::stores` LDS store: zero loops, one elected store of the last active guest lane.
    UniformSerialStore { active: [u32; 2], keep: Option<u32> },
}

/// The loop of a lane-varying coalesced add, per half: header phis of the lanes still `remaining` (entered as the half's
/// predicate) and of what they `returned` (entered as 0); a round's hit lanes retire with its `results`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Waterfall {
    pub remaining: [u32; 2],
    pub returned: [u32; 2],
}

pub(super) const ATOMIC_STORE: u16 = 228;
pub(super) const ATOMIC_AND: u16 = 240;
pub(super) const ATOMIC_OR: u16 = 241;
pub(super) const BITWISE_OR: u16 = 197;
pub(super) const FUNCTION_CALL: u16 = 57;
/// `OpFunctionCall` arguments of the node helper: base, sort, node, extent, origin, direction, inverse direction.
pub(super) const RAY_ARGS: usize = 7;

/// Canonical SPIR-V IDs of a paired access: its diamond predicate (`0` when ungated) and emitted shape.
#[derive(Clone, Debug)]
pub struct EffectBinding {
    pub step: Step,
    pub predicate: u32,
    pub kind: EffectKind,
    /// `(pointer, value)` per dword in address order for loads and stores, `(pointer, result)` for atomics, none for images.
    pub words: Vec<(u32, u32)>,
}

impl EffectBinding {
    fn elements(&self) -> usize {
        match self.kind {
            EffectKind::Load | EffectKind::Store | EffectKind::Export => self.words.len(),
            EffectKind::Atomic { .. }
            | EffectKind::CoalescedAdd { .. }
            | EffectKind::SerialAtomic { .. }
            | EffectKind::Image { .. }
            | EffectKind::Ray { .. } => 1,
            EffectKind::ImageFootprint { fetches, .. } => fetches.len(),
            EffectKind::SubwordStore { .. }
            | EffectKind::SerialStore { keep: Some(_), .. }
            | EffectKind::UniformSerialStore { keep: Some(_), .. } => 2,
            EffectKind::SerialStore { keep: None, .. } | EffectKind::UniformSerialStore { keep: None, .. } => {
                self.words.len()
            }
        }
    }

    /// `seen` is element `at` of this binding.
    fn element(&self, at: usize, seen: &Seen) -> bool {
        match (self.kind, *seen) {
            (EffectKind::Load | EffectKind::Store, Seen::Word { pointer, value, load }) => {
                load == (self.kind == EffectKind::Load) && self.words.get(at) == Some(&(pointer, value))
            }
            (EffectKind::Export, Seen::Word { pointer, value, load: false }) => self.words.get(at) == Some(&(pointer, value)),
            (EffectKind::Atomic { op } | EffectKind::SerialAtomic { op, .. }, Seen::Atomic { op: o, pointer, result, .. }) => {
                at == 0 && op == o && self.words.as_slice() == [(pointer, result)]
            }
            (EffectKind::CoalescedAdd { .. }, Seen::Atomic { op, pointer, result, .. }) => {
                at == 0 && op == atomic_opcode(AtomicOp::Add) && self.words.as_slice() == [(pointer, result)]
            }
            (EffectKind::Image { op, image, coord, texel }, Seen::Image { op: o, image: i, coord: c, texel: t }) => {
                at == 0 && (op, image, coord, texel) == (o, i, c, t)
            }
            (EffectKind::ImageFootprint { image, fetches, .. }, Seen::Image { op, image: i, coord, texel }) => {
                op == IMAGE_FETCH && i == image && fetches.get(at) == Some(&(coord, texel))
            }
            (EffectKind::SubwordStore { pointer, keep, placed }, Seen::Atomic { op, pointer: p, value, .. }) => {
                field_atomic(at, [pointer, keep, placed], (op, p, value))
            }
            (EffectKind::SerialStore { keep: None, .. } | EffectKind::UniformSerialStore { keep: None, .. }, Seen::Word { pointer, value, load: false }) => {
                self.words.get(at) == Some(&(pointer, value))
            }
            (EffectKind::SerialStore { keep: Some(keep), .. } | EffectKind::UniformSerialStore { keep: Some(keep), .. }, Seen::Atomic { op, pointer, value, .. }) => {
                matches!(self.words.as_slice(), &[(p, placed)] if field_atomic(at, [p, keep, placed], (op, pointer, value)))
            }
            (EffectKind::Ray { function, result }, Seen::Call { function: f, result: r, .. }) => {
                at == 0 && (f, r) == (function, result)
            }
            _ => false,
        }
    }
}

/// One guarded effect's structured selection as emitted by G (F4 contract).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuardShape {
    pub step: Step,
    pub header: u32,
    pub body: u32,
    pub merge: u32,
    pub predicate: u32,
}

/// One sequential uniform-rendezvous divergent `If` emitted by G for multi-wave `SplitExchange`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RendezvousShape {
    pub header: BlockId,
    pub yes_entry: BlockId,
    pub no_entry: BlockId,
    pub merge: BlockId,
    /// Bridge label between the `yes` arm and the `no` arm when both arms are non-empty.
    pub after_yes: Option<u32>,
    /// Blocks inside the `yes` arm whose edges to `merge` are retargeted to `after_yes`.
    pub yes_blocks: Vec<BlockId>,
    /// Blocks inside the `no` arm.
    pub no_blocks: Vec<BlockId>,
}

/// One divergent `Loop` emitted by G with per-wave active tracking and a `WgAny` latch vote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RendezvousLoopShape {
    pub header: BlockId,
    pub continuing: BlockId,
    pub merge: BlockId,
    pub blocks: Vec<BlockId>,
    pub breaks: Vec<(BlockId, BlockId)>,
    pub merge_overrides: Vec<(BlockId, BlockId)>,
}

/// Cooperative entry-prologue zero-initialization of guest LDS when the host lacks `shaderZeroInitializeWorkgroupMemory`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LdsZeroInitLayout {
    pub var: u32,
    pub merge: u32,
}

/// Whether the verified host plan requires cooperative entry-prologue zero-initialization of guest LDS.
pub(super) fn needs_lds_zero_init(plan: &WavePlan) -> bool {
    let m = plan.module();
    if !matches!(m.stage, HwStage::Cs | HwStage::Ms)
        || plan.route().zero_init_workgroup_memory
        || m.lds_bytes < 4
    {
        return false;
    }
    let Some([wx, wy, wz]) = plan.execution().physical else {
        return false;
    };
    if wx.saturating_mul(wy).saturating_mul(wz) == 0 {
        return false;
    }
    plan.schedule().blocks.iter().any(|b| {
        b.steps.iter().any(|s| {
            matches!(
                &m.values[s.value.index()].op,
                Op::Mem(a) if matches!(a.address, Address::Lds { .. }) && (
                    matches!(a.op, MemOp::Load | MemOp::Atomic { .. })
                    || a.flags.byte
                    || a.data.as_slice().first()
                        .and_then(|&d| m.values.get(d.index()))
                        .and_then(|v| v.ty.bits()) == Some(16)
                )
            )
        })
    })
}

/// What G emitted for F's independent trace: labels, guards and per-half result ids.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EmittedLayout {
    /// One `OpLabel` per normalized block, in schedule order; the entry block's label is the function's first.
    pub blocks: Vec<(BlockId, u32)>,
    pub guards: Vec<GuardShape>,
    /// SPIR-V result id per (half, SSA value) for every live value.
    pub values: Vec<(Lanes, ValueId, u32)>,
    /// Each leader-broadcast load and its private `Workgroup` slot.
    pub broadcasts: Vec<(ValueId, u32)>,
    /// The `Workgroup` `u32[ExchangePlan::bytes / 4]` scratch of a `SplitExchange` route with any.
    pub exchange_scratch: Option<u32>,
    /// The `Function` `u32` ping-pong slot toggle of a `SplitExchange` route with scratch.
    pub exchange_slot: Option<u32>,
    /// The `Workgroup` `u32[VOTE_RING_SLOTS]` vote ring of a multi-wave `SplitExchange` route with divergent rendezvous branches.
    pub exchange_vote: Option<u32>,
    /// Sequential uniform-rendezvous divergent `If` shapes emitted for multi-wave `SplitExchange`.
    pub rendezvous: Vec<RendezvousShape>,
    /// Divergent `Loop` shapes emitted with `WgAny` latch votes for multi-wave `SplitExchange`.
    pub rendezvous_loops: Vec<RendezvousLoopShape>,
    /// Entry-prologue cooperative zero-init of guest LDS (only when `!zero_init_workgroup_memory`).
    pub lds_zero_init: Option<LdsZeroInitLayout>,
    /// The `Function` `[vertices, primitives]` counts each thread of a multi-wave mesh group keeps under `Threads`.
    pub thread_counts: Option<[u32; 2]>,
    /// Which IR value each word came from; `None` unless a source map was asked for.
    pub origins: Option<EmitOrigins>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ScheduledBlock {
    pub block: BlockId,
    pub steps: Vec<Step>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct WaveSchedule {
    pub blocks: Vec<ScheduledBlock>,
    pub(in crate::v2) broadcast_loads: FxSet<ValueId>,
    /// What its barrier steps owe device memory.
    pub(in crate::v2) device_order: DeviceOrder,
}

impl WaveSchedule {
    /// Wave-level work (scalar memory, barriers, mesh allocation) runs once per guest wave; under lane pairs a scalar
    /// load whose halves `pairs` cannot prove equal runs per half. A leader-broadcast load runs once, then its fences.
    #[cfg(test)]
    pub(super) fn lower(m: &Module, model: WaveModel, barriers: &BarrierPlan, pairs: Option<&PairPlan>) -> Self {
        Self::lower_with(m, model, barriers, pairs, None)
    }

    /// The schedule of the final host module: every exchange barrier is already IR, so nothing is injected (F1).
    pub(super) fn lower_host(host: &HostModule, barriers: &BarrierPlan, pairs: Option<&PairPlan>) -> Self {
        let s = Self::lower_with(&host.module, host.model, barriers, pairs, Some(host));
        if host.lowered_rendezvous.is_empty() && host.lowered_rendezvous_loops.is_empty() {
            return s;
        }
        s.rendezvous_order(&host.module, &FxMap::default(), &FxMap::default())
    }

    fn lower_with(
        m: &Module,
        model: WaveModel,
        barriers: &BarrierPlan,
        _pairs: Option<&PairPlan>,
        host: Option<&HostModule>,
    ) -> Self {
        let paired = model == WaveModel::LanePairs;
        let lowered_broadcasts: FxSet<ValueId> = m
            .values
            .iter()
            .filter_map(|v| match v.op {
                Op::Host(HostOp::LeaderBroadcastStore { after, .. }) => Some(after.0),
                _ => None,
            })
            .collect();
        let mut blocks = Vec::with_capacity(m.blocks.len());
        let mut seen = vec![false; m.blocks.len()];
        let fences = if barriers.visits.is_empty() { FxMap::default() } else { barriers.fences(m) };
        let mut broadcasts = lowered_broadcasts.clone();
        if (host.is_none() || host.is_some_and(|h| !h.lowering_meta.single_owner_values))
            && !barriers.visits.is_empty()
        {
            broadcasts.extend(barriers.broadcast_loads(m));
        }
        let mut work = vec![m.entry];
        while let Some(block) = work.pop() {
            if std::mem::replace(&mut seen[block.0], true) {
                continue;
            }
            let b = &m.blocks[block.0];
            let mut steps = Vec::with_capacity(b.instructions.len());
            for &value in &b.instructions {
                let v = &m.values[value.index()];
                let action = Action::of(&v.op);
                let barrier = action == Action::Barrier;
                let workgroup = matches!(action, Action::Barrier | Action::Exchange { .. });
                if barrier && barriers.elided.contains(&value) {
                    continue;
                }
                let lanes = if workgroup { Lanes::Workgroup } else { Lanes::Native };
                steps.push(Step {
                    value,
                    lanes,
                    action,
                    exec: (!workgroup).then_some(b.exec),
                    guard: v.guard,
                });
                if !lowered_broadcasts.contains(&value) {
                    for _ in 0..fences.get(&value).copied().unwrap_or(0) {
                        steps.push(Step { value, lanes: Lanes::Workgroup, action: Action::Barrier, exec: None, guard: None });
                    }
                }
            }
            blocks.push(ScheduledBlock { block, steps });
            let start = work.len();
            work.extend(b.terminator.edges().map(|e| e.to));
            work[start..].reverse();
        }
        if !paired {
            let has_rendezvous = host.is_some_and(|h| !h.lowered_rendezvous.is_empty() || !h.lowered_rendezvous_loops.is_empty());
            sink_single_use_alu(m, host, &mut blocks, !has_rendezvous);
        }
        let device_order = DeviceOrder::of(m, host, &blocks, RELEASED);
        Self { blocks, broadcast_loads: broadcasts, device_order }
    }

    /// Legacy exchange barrier steps of a test's unlowered guest; a lowered host's barriers are IR, scheduled by `lower_host`.
    #[cfg(test)]
    pub(super) fn exchanged(mut self, m: &Module, exchange: Option<&ExchangePlan>) -> Self {
        let Some(plan) = exchange else {
            return self;
        };
        debug_assert!(!m.has_host_ops(), "a lowered host module schedules through `lower_host` only");
        let barrier = |value, publish| Step { value, lanes: Lanes::Workgroup, action: Action::Exchange { publish }, exec: None, guard: None };
        for block in &mut self.blocks {
            let mut steps = Vec::with_capacity(block.steps.len());
            for step in std::mem::take(&mut block.steps) {
                let Some(site) = plan.site(step.value).filter(|_| step.action != Action::Barrier) else {
                    steps.push(step);
                    continue;
                };
                match site.exchange {
                    Exchange::MaskWords
                    | Exchange::LaneScalar { .. }
                    | Exchange::FirstLane { .. }
                    | Exchange::Lanes { .. } => steps.extend([barrier(step.value, true), step]),
                    Exchange::Fenced => steps.extend([barrier(step.value, false), step]),
                    Exchange::SubgroupAny | Exchange::KnownMask => steps.push(step),
                }
            }
            if plan.rendezvous_at(block.block).is_some()
                && let Terminator::If { condition, .. } = m.blocks[block.block.0].terminator
            {
                steps.push(barrier(condition, false));
                steps.push(barrier(condition, false));
            }
            if let Some(rl) = plan.rendezvous_loop_by_continuing(block.block) {
                let anchor = m.blocks[rl.header.0].exec.0;
                steps.push(barrier(anchor, false));
                steps.push(barrier(anchor, false));
            }
            block.steps = steps;
        }
        if plan.rendezvous_loops.is_empty() && plan.rendezvous.is_empty() {
            return self;
        }
        let mut break_retarget: FxMap<(BlockId, BlockId), BlockId> = FxMap::default();
        let mut cont_merge: FxMap<BlockId, BlockId> = FxMap::default();
        for rl in &plan.rendezvous_loops {
            for &(brk, tgt) in &rl.breaks {
                break_retarget.insert((brk, rl.merge), tgt);
            }
            cont_merge.insert(rl.continuing, rl.merge);
        }
        self.rendezvous_order(m, &break_retarget, &cont_merge)
    }

    /// Blocks in reverse postorder (yes before no, loop body before merge), following `break_retarget` and continue→merge edges.
    fn rendezvous_order(
        mut self,
        m: &Module,
        break_retarget: &FxMap<(BlockId, BlockId), BlockId>,
        cont_merge: &FxMap<BlockId, BlockId>,
    ) -> Self {
        let mut by_block: FxMap<BlockId, ScheduledBlock> = self.blocks.drain(..).map(|sb| (sb.block, sb)).collect();
        let mut seen = vec![false; m.blocks.len()];
        let mut post: Vec<BlockId> = Vec::with_capacity(by_block.len());
        let mut stack: Vec<(BlockId, bool)> = vec![(m.entry, false)];
        while let Some((block, expanded)) = stack.pop() {
            if expanded {
                post.push(block);
                continue;
            }
            if std::mem::replace(&mut seen[block.0], true) {
                continue;
            }
            stack.push((block, true));
            for e in m.blocks[block.0].terminator.edges() {
                let to = break_retarget.get(&(block, e.to)).copied().unwrap_or(e.to);
                if !seen[to.0] {
                    stack.push((to, false));
                }
            }
            if let Some(&merge) = cont_merge.get(&block)
                && !seen[merge.0]
            {
                stack.push((merge, false));
            }
        }
        for block in post.into_iter().rev() {
            if let Some(sb) = by_block.remove(&block) {
                self.blocks.push(sb);
            }
        }
        self
    }
}
