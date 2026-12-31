//! `opt::post`: post-lowering pass pipeline over a verified `HostModule`.
pub(in crate::v2) mod coalesce_guards;
pub(in crate::v2) mod cse_hoist;
pub(in crate::v2) mod fp_facts;
pub(in crate::v2) mod fp_home;
pub(in crate::v2) mod fp_lower;
pub(in crate::v2) mod half_unpack;
mod live_slots;
pub(in crate::v2) mod loop_caps;
pub(in crate::v2) mod lower_desc;
pub(in crate::v2) mod lower_predicates;
pub(super) mod mem_ssa;
mod pick_report;
mod pass_values;
mod pipeline;
pub(in crate::v2) mod point_coord_round;
mod push_plan;
mod remap;
pub(in crate::v2) mod remat;
mod rows;
pub(in crate::v2) mod saturate;
mod scratch_coalesce;
pub(in crate::v2) mod seal_mem_meta;
mod shfl_licm;
pub(in crate::v2) mod simplify;
pub(in crate::v2) mod uniform_votes;
#[cfg(test)]
mod liveness_tests;
#[cfg(test)]
mod tests;

pub(in crate::v2) use pipeline::run_observed;
pub(in crate::v2) use lower_desc::u32_range_far;
pub(in crate::v2) use push_plan::constant_ends;
#[cfg(test)]
pub(in crate::v2) use pipeline::{PostPass, SPEC_CORE, SPEC_SCRATCH_COALESCE, SPEC_SHFL_LICM, run, run_pipeline};
#[allow(unused_imports)]
pub(in crate::v2) use crate::v2::host::{
    BlockRemap, DescFlags, DescRepr, HalfOrigin, HostModule, HostRemap, PostRemap, SliceOwner,
};
#[cfg(test)]
pub(in crate::v2) use crate::v2::host::Image;

use super::super::certify::{Execution, Remap};
use super::super::cfg::{BlockId, Dominance, Terminator};
use super::super::contracts::{V2Error, V2Options, WaveModel};
use super::super::ir::{BoolOp, FxMap, FxSet, HostOp, IoOp, Op, Ty, Value, ValueId};
use super::super::wave::RoutePlan;
use super::super::wave::barriers::{Uniformity, Visit};
use super::super::wave::dependence::LaneSet;
use super::super::wave::exchange::ExchangePlan;
use super::super::wave::guards::Witness;
use super::super::wave::pairs::PairPlan;

/// Fold and GVN rounds per `core` call; each round only forwards values, so the bound only caps compile time.
const CORE_ROUNDS: usize = 4;

/// What every `opt::post` pass may read besides the host module: the sealed certificate and the guest's analyses.
#[derive(Clone, Copy)]
pub(in crate::v2) struct PostCtx<'a> {
    pub execution: &'a Execution,
    /// Host-keyed tables re-keyed only after `run`; `pairs` stays guest-keyed for good.
    pub route: &'a RoutePlan,
    /// Workgroup memory the stage may declare (`ComputeLimits::stage_shared_bytes`).
    pub stage_shared_bytes: u32,
    /// The certified guest analysis, keyed by guest ids: read it through [`PostCtx::guest_value`].
    pub uniformity: &'a Uniformity,
    /// Guest values at lowering; host ids below it were guest ids before `opt::post`.
    pub guest_values: usize,
    pub options: Option<&'a V2Options>,
    /// What reports name the program by.
    pub program: u64,
    /// Each current host value's id before `opt::post` (empty: unchanged so far).
    origin: &'a [Option<ValueId>],
    value_remap: Option<&'a PostRemap>,
    block_remap: Option<&'a BlockRemap>,
}

impl<'a> PostCtx<'a> {
    pub(in crate::v2) fn new(
        execution: &'a Execution,
        route: &'a RoutePlan,
        stage_shared_bytes: u32,
        uniformity: &'a Uniformity,
        guest_values: usize,
    ) -> Self {
        Self {
            execution,
            route,
            stage_shared_bytes,
            uniformity,
            guest_values,
            options: None,
            program: 0,
            origin: &[],
            value_remap: None,
            block_remap: None,
        }
    }

    pub(in crate::v2) fn with_options(mut self, options: &'a V2Options) -> Self {
        self.options = Some(options);
        self
    }

    pub(in crate::v2) fn for_program(mut self, program: u64) -> Self {
        self.program = program;
        self
    }

    /// The certified `SplitScratch` byte budget, if the route has one.
    #[allow(dead_code)]
    pub(in crate::v2) fn scratch_cap(&self) -> Option<u32> {
        match self.execution.remap {
            Remap::SplitScratch { bytes } => Some(bytes),
            _ => None,
        }
    }

    pub(in crate::v2) fn pairs(&self) -> Option<&'a PairPlan> {
        self.route.pairs.as_ref()
    }

    pub(in crate::v2) fn exchange(&self) -> Option<&'a ExchangePlan> {
        self.route.exchange.as_ref()
    }

    /// A subgroup collective may sit anywhere the entry's reconvergence mode covers.
    pub(in crate::v2) fn collectives_converge(&self) -> bool {
        self.execution.collectives_converge()
    }

    /// The current host value for a pre-`opt::post` id (following replacements).
    pub(in crate::v2) fn current_value(&self, pre: ValueId) -> Option<ValueId> {
        self.value_remap.map_or(Some(pre), |r| r.get(pre))
    }

    /// The current entry block for a pre-`opt::post` block id.
    #[allow(dead_code)]
    pub(in crate::v2) fn current_block(&self, pre: BlockId) -> Option<BlockId> {
        self.block_remap.map_or(Some(pre), |r| r.entry(pre))
    }

    /// The guest value host value `v` computes, if any: `HalfOrigin.guest` under lowered pairs, else its pre-`opt::post` id.
    pub(in crate::v2) fn guest_value(&self, host: &HostModule, v: ValueId) -> Option<ValueId> {
        if !host.half_origin.is_empty() {
            return host.half_origin.get(v.index()).and_then(|o| o.guest);
        }
        let pre = if self.origin.is_empty() { Some(v) } else { self.origin.get(v.index()).copied().flatten() };
        pre.filter(|p| p.index() < self.guest_values)
    }

    /// `uniformity.value` of the guest value host value `v` computes; false for host-only values.
    pub(in crate::v2) fn guest_uniform(&self, host: &HostModule, v: ValueId) -> bool {
        self.guest_value(host, v).is_some_and(|g| self.uniformity.value.get(g.index()).copied().unwrap_or(false))
    }
}

/// Appends a value to the host arena without inserting it into a block; callers batch block placement in O(|block|).
pub(super) fn alloc_value(host: &mut HostModule, value: Value, owner: SliceOwner) -> ValueId {
    let id = ValueId(host.module.values.len() as u32);
    host.module.values.push(value);
    if !host.half_origin.is_empty() {
        host.half_origin.push(HalfOrigin { guest: None, owner });
    }
    if !host.mem_meta.desc_repr.is_empty() {
        host.mem_meta.desc_repr.push(None);
    }
    if !host.mem_meta.desc_flags.is_empty() {
        host.mem_meta.desc_flags.push(DescFlags::NONE);
    }
    id
}

pub(super) fn dom_children(n_blocks: usize, entry: usize, dom: &Dominance) -> Vec<Vec<usize>> {
    let mut children = vec![Vec::new(); n_blocks];
    for b in 0..n_blocks {
        if dom.reachable(b) && b != entry
            && let Some(p) = dom.idom(b)
        {
            children[p].push(b);
        }
    }
    children
}

#[derive(Default)]
pub(in crate::v2) struct PostDomCache {
    dom: Option<Dominance>,
    children: Option<Vec<Vec<usize>>>,
    post_core_changed: bool,
}

impl PostDomCache {
    pub(in crate::v2) fn dom<'a>(&'a mut self, host: &HostModule) -> &'a Dominance {
        self.dom.get_or_insert_with(|| Dominance::forward(&host.module))
    }

    pub(in crate::v2) fn dom_and_children<'a>(&'a mut self, host: &HostModule) -> (&'a Dominance, &'a [Vec<usize>]) {
        let dom = self.dom.get_or_insert_with(|| Dominance::forward(&host.module));
        let children = self.children.get_or_insert_with(|| {
            dom_children(host.module.blocks.len(), host.module.entry.0, dom)
        });
        (dom, children)
    }

    pub(in crate::v2) fn invalidate(&mut self) {
        self.dom = None;
        self.children = None;
    }
}

/// Every value is `guest_owned` (a guest id, no pairs, no `Op::Host`), so every pass is a no-op on this verified lowering.
fn untouched(host: &HostModule, ctx: &PostCtx<'_>) -> bool {
    host.module.values.len() <= ctx.guest_values && host.half_origin.is_empty() && !host.module.has_host_ops()
}

/// Core: fold and guarded GVN to a fixpoint, then DCE with every scratch store rooted.
#[cfg(test)]
fn core(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<PostRemap, V2Error> {
    let dom = Dominance::forward(&host.module);
    let children = dom_children(host.module.blocks.len(), host.module.entry.0, &dom);
    core_with_dom(host, ctx, &dom, &children)
}

fn key_kind_bit(op: &Op) -> u8 {
    match op {
        Op::Bits(_) => 1 << 0,
        Op::Select { .. } => 1 << 1,
        Op::Extract { .. } => 1 << 2,
        Op::Bitcast(_) => 1 << 3,
        Op::Host(HostOp::BoolLogic { .. } | HostOp::SubgroupLocalId | HostOp::LaneExists { .. }) => 1 << 4,
        Op::Host(
            HostOp::SubgroupAny { .. }
            | HostOp::SubgroupAnyBool { .. }
            | HostOp::SubgroupBallot { .. }
            | HostOp::BallotFindLsb { .. }
            | HostOp::BallotFindMsb { .. }
            | HostOp::SubgroupBroadcast { .. }
            | HostOp::SubgroupBroadcastFirst { .. }
            | HostOp::Shuffle { .. },
        ) => 1 << 5,
        _ => 0,
    }
}

fn core_with_dom(host: &mut HostModule, ctx: &PostCtx<'_>, dom: &Dominance, children: &[Vec<usize>]) -> Result<PostRemap, V2Error> {
    let n = host.module.values.len();
    let mut replaced: Vec<Option<ValueId>> = vec![None; n];
    let pinned = pinned(host, ctx);
    let mut has_fold = false;
    let mut gvn_mask = 0u8;
    for (i, v) in host.module.values.iter().enumerate() {
        let id = ValueId(i as u32);
        if pinned.is_kept(id) {
            continue;
        }
        if v.guard.is_none() && matches!(v.op, Op::Select { .. } | Op::Host(HostOp::BoolLogic { .. })) {
            has_fold = true;
        }
        if !pinned.is_twin(id) {
            gvn_mask |= key_kind_bit(&v.op);
        }
    }
    if has_fold || gvn_mask != 0 {
        for _ in 0..CORE_ROUNDS {
            let mut changed = if has_fold { forward(host, &mut replaced, fold(host, &pinned)) } else { false };
            if gvn_mask != 0 {
                changed |= forward(host, &mut replaced, gvn(host, &pinned, dom, children, gvn_mask));
            }
            if !changed {
                break;
            }
        }
    }
    sweep(host, dead(host, ctx, Roots::Core), &replaced)
}

/// Which `ScratchStore`s DCE roots: all of them in core (F2), only read ones once the scratch passes ran.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Roots {
    Core,
    Final,
}

fn dce(host: &mut HostModule, ctx: &PostCtx<'_>, roots: Roots) -> Result<PostRemap, V2Error> {
    let dead = dead(host, ctx, roots);
    sweep(host, dead, &[])
}

/// A guest value E already optimized, not a host op lowering rewrote in place nor a high twin: `opt::post` keeps its identity.
pub(super) fn guest_owned(host: &HostModule, ctx: &PostCtx<'_>, v: ValueId) -> bool {
    if matches!(host.module.values[v.index()].op, Op::Host(_)) {
        return false;
    }
    match host.origin_of(v) {
        Some(o) => o.guest.is_some() && o.owner != SliceOwner::Slice(1),
        None => ctx.guest_value(host, v).is_some(),
    }
}

/// Values no root reaches through operands, guards and paired halves.
fn dead(host: &HostModule, ctx: &PostCtx<'_>, roots: Roots) -> Vec<bool> {
    let m = &host.module;
    let quad = ctx.execution.quad_derivatives;
    let mut work: Vec<ValueId> = anchors(host, ctx);
    work.extend((0..m.values.len() as u32).map(ValueId).filter(|&v| guest_owned(host, ctx, v)));
    for b in &m.blocks {
        work.push(b.exec.0);
        work.extend(b.terminator.edges().map(|e| e.exec.0));
        match b.terminator {
            Terminator::If { condition, .. } => work.push(condition),
            Terminator::Switch { selector, .. } => work.push(selector),
            _ => {}
        }
    }
    for (i, v) in m.values.iter().enumerate() {
        let root = v.ty == Ty::Effect
            || v.op.traits().effect.is_some()
            || (!host.mem_meta.sealed && matches!(v.op, Op::DescriptorPhi(_)))
            || matches!(v.op, Op::EntryEffect | Op::EntryExec)
            || matches!(v.op, Op::Host(HostOp::VoteClear | HostOp::VotePublish { .. } | HostOp::VoteRead { .. }))
            || (roots == Roots::Core && matches!(v.op, Op::Host(HostOp::ScratchStore { .. })))
            || (quad && v.op.uses_quad_derivatives(m.stage));
        if root {
            work.push(ValueId(i as u32));
        }
    }
    let paired = !host.half_origin.is_empty();
    let keep_twins = paired && !host.lowering_meta.single_owner_values && !host.high_twin.is_empty();
    let mut low_twins: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    if keep_twins {
        for (&lo, &hi) in &host.high_twin {
            low_twins.entry(hi).or_default().push(lo);
        }
    }
    let mut live = super::super::certify::live_values(m.values.len(), work, |v, out| {
        host.for_each_inst_input(v, paired, |u| out.push(u));
        if keep_twins {
            out.extend(host.high_twin.get(&v).copied());
            if let Some(lows) = low_twins.get(&v) {
                out.extend(lows.iter().copied());
            }
        }
    });
    for b in &mut live {
        *b = !*b;
    }
    live
}

/// Values the host metadata or the route names: they keep their identity (never forwarded) and stay live.
pub(super) fn anchors(host: &HostModule, ctx: &PostCtx<'_>) -> Vec<ValueId> {
    let mut out = host.anchors();
    let trip = |v: Visit| match v {
        Visit::Loop { trip, .. } => Some(trip),
        Visit::Once => None,
    };
    let cur = |v: ValueId| ctx.current_value(v);
    out.extend(ctx.route.barriers.visits.iter().flat_map(|&(id, v)| [cur(id), trip(v).and_then(cur)]).flatten());
    out.extend(ctx.route.barriers.elided.iter().copied().filter_map(cur));
    out.extend(ctx.execution.barriers.0.iter().copied().filter_map(cur));
    if let Some(x) = ctx.exchange() {
        out.extend(x.sites.iter().flat_map(|s| [cur(s.exec.0), trip(s.visit).and_then(cur)]).flatten());
        out.extend(x.ordered_lds.iter().copied().filter_map(cur));
    }
    if host.half_origin.is_empty()
        && let Some(p) = ctx.pairs()
    {
        out.extend(p.ordered.iter().chain(&p.coalesced).chain(&p.serial).chain(&p.stores).copied().filter_map(cur));
    }
    for (&k, r) in &ctx.route.pinned.reads {
        out.extend(cur(k));
        out.extend(cur(r.source));
        match r.lanes {
            LaneSet::First(v) | LaneSet::Bit(v) => out.extend(cur(v)),
            LaneSet::At(_) => {}
        }
    }
    out.extend(ctx.route.pinned.constants.keys().copied().filter_map(cur));
    for w in &ctx.route.dead {
        let v = match *w {
            Witness::Constant { condition, .. } => condition,
            Witness::EmptyAny { mask, .. } => mask,
            Witness::DeadAccess { phi, .. } => phi,
        };
        out.extend(cur(v));
    }
    out.extend(ctx.route.fp32.sites.iter().filter_map(|s| cur(s.value)));
    out.extend(ctx.route.fp32.software.iter().copied().filter_map(cur));
    out.retain(|v| v.index() < host.module.values.len());
    out
}

/// Shared post-pass pin set over route metadata, pinned-read cones, twins, serial blocks, lane-pair shuffles and loop caps.
pub(super) struct PostPinned {
    kept: Vec<bool>,
    twins: Vec<bool>,
    blocks: Vec<bool>,
    // Scratch load rewrites may bypass a pin caused solely by the exchange site.
    exchange_only: FxSet<ValueId>,
}

impl PostPinned {
    pub(super) fn compute(host: &HostModule, ctx: &PostCtx<'_>) -> Self {
        let n_vals = host.module.values.len();
        let n_blocks = host.module.blocks.len();
        let mut kept = vec![false; n_vals];
        let mut twins = vec![false; n_vals];
        let mut blocks = vec![false; n_blocks];
        let mut mark_val = |v: ValueId| {
            if let Some(slot) = kept.get_mut(v.index()) {
                *slot = true;
            }
        };
        for v in anchors(host, ctx) {
            mark_val(v);
        }
        let mut pin_cone_wl: Vec<ValueId> = ctx
            .route
            .pinned
            .reads
            .values()
            .filter_map(|r| ctx.current_value(r.source))
            .filter(|v| v.index() < n_vals)
            .collect();
        if !pin_cone_wl.is_empty() {
            let mut pin_seen = vec![false; n_vals];
            while let Some(cur) = pin_cone_wl.pop() {
                let ci = cur.index();
                if ci >= n_vals || pin_seen[ci] {
                    continue;
                }
                pin_seen[ci] = true;
                kept[ci] = true;
                let v = &host.module.values[ci];
                if matches!(v.op, Op::Bits(_) | Op::Loaded(_) | Op::Mem(_) | Op::Io(_)) {
                    continue;
                }
                match &v.op {
                    Op::Phi(arms) => {
                        for &(_, arm) in arms {
                            if arm.index() < n_vals && !pin_seen[arm.index()] {
                                pin_cone_wl.push(arm);
                            }
                        }
                    }
                    _ => v.op.for_each_operand(|u| {
                        if u.index() < n_vals
                            && !pin_seen[u.index()]
                            && !matches!(host.module.values[u.index()].ty, Ty::Effect | Ty::Mask)
                        {
                            pin_cone_wl.push(u);
                        }
                    }),
                }
            }
        }
        for (&lo, &hi) in &host.high_twin {
            for v in [lo, hi] {
                if let Some(slot) = kept.get_mut(v.index()) {
                    *slot = true;
                }
                if let Some(slot) = twins.get_mut(v.index()) {
                    *slot = true;
                }
            }
        }
        for b in host.serial_blocks() {
            if let Some(slot) = blocks.get_mut(b.0) {
                *slot = true;
            }
            if let Some(blk) = host.module.blocks.get(b.0) {
                for &id in &blk.instructions {
                    if let Some(slot) = kept.get_mut(id.index()) {
                        *slot = true;
                    }
                }
            }
        }
        // In LanePairs, verify_host_only requires Shuffle.value to keep the Shuffle's exact SliceOwner.
        if host.model == WaveModel::LanePairs && !host.half_origin.is_empty() {
            for v in &host.module.values {
                if let Op::Host(HostOp::Shuffle { value, .. }) = v.op
                    && let Some(slot) = kept.get_mut(value.index())
                {
                    *slot = true;
                }
            }
        }
        loop_caps::mark_pinned_cap_values(host, &mut kept);
        let mut exchange_only = FxSet::default();
        if let Some(x) = ctx.exchange() {
            for id in x.sites.iter().filter_map(|s| ctx.current_value(s.value)) {
                if let Some(slot) = kept.get_mut(id.index())
                    && !std::mem::replace(slot, true)
                {
                    exchange_only.insert(id);
                }
            }
        }
        Self { kept, twins, blocks, exchange_only }
    }

    #[inline]
    pub(super) fn is_kept(&self, v: ValueId) -> bool {
        self.kept.get(v.index()).copied().unwrap_or(false)
    }

    #[inline]
    pub(super) fn is_twin(&self, v: ValueId) -> bool {
        self.twins.get(v.index()).copied().unwrap_or(false)
    }

    #[allow(dead_code)]
    #[inline]
    pub(super) fn is_block(&self, b: usize) -> bool {
        self.blocks.get(b).copied().unwrap_or(false)
    }

    pub(super) fn kept_mut(&mut self) -> &mut [bool] {
        &mut self.kept
    }

    #[allow(dead_code)]
    pub(super) fn kept_slice(&self) -> &[bool] {
        &self.kept
    }
}

fn pinned(host: &HostModule, ctx: &PostCtx<'_>) -> PostPinned {
    let mut p = PostPinned::compute(host, ctx);
    for (i, k) in p.kept_mut().iter_mut().enumerate() {
        *k = *k || guest_owned(host, ctx, ValueId(i as u32));
    }
    p
}

pub(super) fn desc_meta(host: &HostModule, id: ValueId) -> (Option<DescRepr>, DescFlags) {
    let repr = host.mem_meta.desc_repr.get(id.index()).copied().flatten();
    let flags = host.mem_meta.desc_flags.get(id.index()).copied().unwrap_or(DescFlags::NONE);
    (repr, flags)
}

pub(super) fn desc_meta_compatible(host: &HostModule, a: ValueId, b: ValueId) -> bool {
    desc_meta(host, a) == desc_meta(host, b)
}

pub(super) fn owner(host: &HostModule, v: ValueId) -> SliceOwner {
    host.origin_of(v).map_or(SliceOwner::Shared, |o| o.owner)
}

/// Forwarding `from` to `to` keeps every reader's slice: `to` is shared or `from`'s own slice.
pub(super) fn owner_compatible(host: &HostModule, from: ValueId, to: ValueId) -> bool {
    let t = owner(host, to);
    t == SliceOwner::Shared || t == owner(host, from)
}

/// Pure algebraic folds that only forward a value to one it already reads: constant selects and boolean identities.
fn fold(host: &HostModule, pinned: &PostPinned) -> Vec<(ValueId, ValueId)> {
    let m = &host.module;
    let bits = |v: ValueId| match m.values[v.index()].op {
        Op::Bits(b) => Some(b),
        _ => None,
    };
    let mut out = Vec::new();
    for b in &m.blocks {
        for &id in &b.instructions {
            let v = &m.values[id.index()];
            if pinned.is_kept(id) || v.guard.is_some() {
                continue;
            }
            let to = match v.op {
                Op::Select { yes, no, .. } if yes == no => Some(yes),
                Op::Select { condition, yes, no } if m.values[condition.index()].ty == Ty::BOOL => {
                    bits(condition).map(|c| if c != 0 { yes } else { no })
                }
                Op::Host(HostOp::BoolLogic { op, lhs, rhs }) if v.ty == Ty::BOOL => match (op, rhs) {
                    (BoolOp::And | BoolOp::Or, Some(r)) if r == lhs => Some(lhs),
                    (BoolOp::And, Some(r)) => match (bits(lhs), bits(r)) {
                        (Some(0), _) => Some(lhs),
                        (_, Some(0)) => Some(r),
                        (Some(_), _) => Some(r),
                        (_, Some(_)) => Some(lhs),
                        _ => None,
                    },
                    (BoolOp::Or, Some(r)) => match (bits(lhs), bits(r)) {
                        (Some(k), _) if k != 0 => Some(lhs),
                        (_, Some(k)) if k != 0 => Some(r),
                        (Some(_), _) => Some(r),
                        (_, Some(_)) => Some(lhs),
                        _ => None,
                    },
                    (BoolOp::Not, None) => match m.values[lhs.index()].op {
                        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: inner, rhs: None }) => Some(inner),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            };
            if let Some(to) = to.filter(|&t| t != id && !pinned.is_twin(t) && m.values[t.index()].ty == v.ty)
                && owner_compatible(host, id, to)
                && desc_meta_compatible(host, id, to)
            {
                out.push((id, to));
            }
        }
    }
    out
}

/// How GVN may key an op: pure ops anywhere a dominating copy exists, collectives only within their block's active lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Key {
    Pure(PureKey),
    /// A subgroup collective: same block (so the same exec), never across a barrier.
    Collective(HostOp),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PureKey {
    Bits(u64),
    Select(ValueId, ValueId, ValueId),
    Extract(ValueId, u8),
    Bitcast(ValueId),
    Host(HostOp),
}

fn key(op: &Op) -> Option<Key> {
    Some(match *op {
        Op::Bits(b) => Key::Pure(PureKey::Bits(b)),
        Op::Select { condition, yes, no } => Key::Pure(PureKey::Select(condition, yes, no)),
        Op::Extract { value, index } => Key::Pure(PureKey::Extract(value, index)),
        Op::Bitcast(v) => Key::Pure(PureKey::Bitcast(v)),
        Op::Host(h @ (HostOp::BoolLogic { .. } | HostOp::SubgroupLocalId | HostOp::LaneExists { .. })) => {
            Key::Pure(PureKey::Host(h))
        }
        Op::Host(
            h @ (HostOp::SubgroupAny { .. }
            | HostOp::SubgroupAnyBool { .. }
            | HostOp::SubgroupBallot { .. }
            | HostOp::BallotFindLsb { .. }
            | HostOp::BallotFindMsb { .. }
            | HostOp::SubgroupBroadcast { .. }
            | HostOp::SubgroupBroadcastFirst { .. }
            | HostOp::Shuffle { .. }),
        ) => Key::Collective(h),
        _ => return None,
    })
}

/// A synchronization point no collective is merged across.
fn barrier(op: &Op) -> bool {
    match op {
        Op::Host(HostOp::WorkgroupBarrier { .. }) => true,
        Op::Io(io) => matches!(io.op, IoOp::Barrier { .. }),
        _ => false,
    }
}

type PureEntryKey = (PureKey, Ty, SliceOwner, Option<ValueId>, Option<DescRepr>, DescFlags);

/// Guarded GVN keyed by op, type, owner, guard and descriptor metadata: pure copies dominate; collectives share one block with no barrier between.
fn gvn(host: &HostModule, pinned: &PostPinned, dom: &Dominance, children: &[Vec<usize>], gvn_mask: u8) -> Vec<(ValueId, ValueId)> {
    let m = &host.module;
    if m.blocks.is_empty() || !dom.reachable(m.entry.0) {
        return Vec::new();
    }
    let mut pure: FxMap<PureEntryKey, ValueId> = FxMap::default();
    let mut scope: Vec<PureEntryKey> = Vec::new();
    let mut collective: FxMap<(HostOp, Ty, SliceOwner, Option<ValueId>, Option<DescRepr>, DescFlags), ValueId> = FxMap::default();
    let mut out = Vec::new();
    let mut stack = Vec::with_capacity(m.blocks.len() * 2);
    stack.push((m.entry.0, true, 0usize));
    while let Some((bi, enter, mark)) = stack.pop() {
        if !enter {
            for k in scope.drain(mark..) {
                pure.remove(&k);
            }
            continue;
        }
        stack.push((bi, false, scope.len()));
        for &c in children[bi].iter().rev() {
            stack.push((c, true, 0));
        }
        if !collective.is_empty() {
            collective.clear();
        }
        for &id in &m.blocks[bi].instructions {
            let v = &m.values[id.index()];
            if barrier(&v.op) {
                if !collective.is_empty() {
                    collective.clear();
                }
                continue;
            }
            if key_kind_bit(&v.op) & gvn_mask == 0 {
                continue;
            }
            let Some(k) = key(&v.op) else { continue };
            if pinned.is_twin(id) {
                continue;
            }
            let (ty, own, guard) = (v.ty, owner(host, id), v.guard.map(|g| g.0));
            let (repr, flags) = desc_meta(host, id);
            match k {
                Key::Pure(p) => {
                    let pk = (p, ty, own, guard, repr, flags);
                    match pure.get(&pk) {
                        Some(&s) if !pinned.is_kept(id) => out.push((id, s)),
                        Some(_) => {}
                        None => {
                            pure.insert(pk, id);
                            scope.push(pk);
                        }
                    }
                }
                Key::Collective(h) => {
                    let ck = (h, ty, own, guard, repr, flags);
                    match collective.get(&ck) {
                        Some(&s) if !pinned.is_kept(id) => out.push((id, s)),
                        Some(_) => {}
                        None => {
                            collective.insert(ck, id);
                        }
                    }
                }
            }
        }
    }
    out
}

/// Forward every reader of each `from` to `to` (descriptor provenance keeps its operand, F266); true if any reader moved.
pub(super) fn forward(host: &mut HostModule, replaced: &mut [Option<ValueId>], pairs: Vec<(ValueId, ValueId)>) -> bool {
    if pairs.is_empty() {
        return false;
    }
    let mut to: Vec<ValueId> = (0..host.module.values.len() as u32).map(ValueId).collect();
    for (from, t) in pairs {
        to[from.index()] = t;
        replaced[from.index()] = Some(t);
    }
    let mut trail = Vec::new();
    let mut moved = false;
    host.module.for_each_use_mut(|site, v| {
        if super::provenance_site(site) {
            return;
        }
        let start = *v;
        let mut cur = to[start.index()];
        if cur == start {
            return;
        }
        if to[cur.index()] != cur {
            trail.clear();
            trail.push(start.index());
            for _ in 0..to.len() {
                let next = to[cur.index()];
                if next == cur {
                    for idx in trail.drain(..) {
                        to[idx] = cur;
                    }
                    break;
                }
                trail.push(cur.index());
                cur = next;
            }
        }
        moved |= cur != start;
        *v = cur;
    });
    moved
}

/// Remove `dead` values, keep the host metadata consistent and return the exact remap.
pub(super) fn sweep(host: &mut HostModule, dead: Vec<bool>, replaced: &[Option<ValueId>]) -> Result<PostRemap, V2Error> {
    let n = host.module.values.len();
    let Some(index) = super::remove_mapped(&mut host.module, &dead)? else {
        return Ok(PostRemap::identity(n));
    };
    let remap = PostRemap::from_compaction(&index, replaced);
    host.apply_remap(&remap)?;
    Ok(remap)
}
