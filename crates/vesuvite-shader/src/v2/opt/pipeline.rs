//! E: named optimization pass pipeline driven by `PassRunner`.
use super::super::cfg::Terminator;
use super::super::contracts::{Phase, V2Error};
use super::super::driver::Observer;
use super::super::ir::{Address, CmpOp, IntOp, MaskOp, MemOp, MemSpace, Module, Op, Scalar, Ty, Width};
use super::super::pass::{PassRunner, PassSpec, verify_each_pass_from_env};
use super::{
    Dirty, PassDirty, Tree, dce, demand_mask, discharge_refused_arms, fold, gvn, has_private,
    mem2reg, pend_refused_descriptor_arms, pre_hoist, verify, waterfall,
};

const LOCAL_ROUNDS: usize = 4;
const SETTLE_ROUNDS: usize = 4;
const PRUNE_ROUNDS: usize = 8;
const PRE_PRUNE_ROUNDS: usize = 32;

pub(in crate::v2) const SPEC_MEM2REG_INIT_ZERO: PassSpec = PassSpec::required("opt::mem2reg_init_zero", Phase::Optimize);
pub(in crate::v2) const SPEC_FAST_LOCAL_FOLD: PassSpec = PassSpec::required("opt::fast_local_fold", Phase::Optimize);
pub(in crate::v2) const SPEC_EMPTY_MASKS: PassSpec = PassSpec::required("opt::empty_masks", Phase::Optimize);
pub(in crate::v2) const SPEC_PRUNE_EMPTY_SKIPS: PassSpec = PassSpec::required("opt::prune_empty_skips", Phase::Optimize);
pub(in crate::v2) const SPEC_MEM2REG: PassSpec = PassSpec::required("opt::mem2reg", Phase::Optimize);
pub(in crate::v2) const SPEC_RECONSTRUCT_SPLIT_MASKS: PassSpec = PassSpec::required("opt::reconstruct_split_masks", Phase::Optimize);
pub(in crate::v2) const SPEC_ALGEBRAIC_FOLD: PassSpec = PassSpec::required("opt::algebraic_fold", Phase::Optimize);
pub(in crate::v2) const SPEC_FOLD_PREDICATED_MASK_ANY: PassSpec = PassSpec::required("opt::fold_predicated_mask_any", Phase::Optimize);
pub(in crate::v2) const SPEC_SPECIALIZE_SELECT_ARMS: PassSpec = PassSpec::required("opt::specialize_select_arms", Phase::Optimize);
pub(in crate::v2) const SPEC_SPECIALIZE_LANE_BOUNDED_ARMS: PassSpec = PassSpec::required("opt::specialize_lane_bounded_arms", Phase::Optimize);
pub(in crate::v2) const SPEC_GVN: PassSpec = PassSpec::required("opt::gvn", Phase::Optimize);
pub(in crate::v2) const SPEC_PRE_HOIST: PassSpec = PassSpec::required("opt::pre_hoist", Phase::Optimize);
pub(in crate::v2) const SPEC_DEMAND_MASK: PassSpec = PassSpec::required("opt::demand_mask", Phase::Optimize);
pub(in crate::v2) const SPEC_SPLIT_SCALAR_LOADS: PassSpec = PassSpec::required("opt::split_scalar_loads", Phase::Optimize);
pub(in crate::v2) const SPEC_DCE: PassSpec = PassSpec::required("opt::dce", Phase::Optimize);
pub(in crate::v2) const SPEC_ELIDE_MASKED_SELECTS: PassSpec = PassSpec::required("opt::elide_masked_selects", Phase::Optimize);
pub(in crate::v2) const SPEC_DISCHARGE_REFUSED: PassSpec = PassSpec::required("opt::discharge_refused", Phase::Optimize);
pub(in crate::v2) const SPEC_IF_CONVERT_DIAMONDS: PassSpec = PassSpec::required("opt::if_convert_diamonds", Phase::Optimize);
pub(in crate::v2) const SPEC_WATERFALL: PassSpec = PassSpec::required("opt::waterfall", Phase::Optimize);
pub(in crate::v2) const SPEC_ELIDE_SKIP_BRANCHES: PassSpec = PassSpec::optional("opt::elide_skip_branches", Phase::Optimize);
pub(in crate::v2) const SPEC_MERGE_CHAINS: PassSpec = PassSpec::optional("opt::merge_chains", Phase::Optimize);

#[allow(dead_code, reason = "pass inventory table for observers and tests")]
pub(in crate::v2) const OPT_PASS_SPECS: &[PassSpec] = &[
    SPEC_MEM2REG_INIT_ZERO, SPEC_FAST_LOCAL_FOLD, SPEC_EMPTY_MASKS,
    SPEC_PRUNE_EMPTY_SKIPS, SPEC_MEM2REG, SPEC_RECONSTRUCT_SPLIT_MASKS,
    SPEC_ALGEBRAIC_FOLD, SPEC_FOLD_PREDICATED_MASK_ANY, SPEC_SPECIALIZE_SELECT_ARMS,
    SPEC_SPECIALIZE_LANE_BOUNDED_ARMS, SPEC_GVN, SPEC_PRE_HOIST,
    SPEC_DEMAND_MASK, SPEC_SPLIT_SCALAR_LOADS, SPEC_DCE,
    SPEC_ELIDE_MASKED_SELECTS, SPEC_DISCHARGE_REFUSED, SPEC_IF_CONVERT_DIAMONDS,
    SPEC_WATERFALL, SPEC_ELIDE_SKIP_BRANCHES, SPEC_MERGE_CHAINS,
];

#[inline]
fn check_facts_after_pass(changed: bool, module: &Module, facts: &mut verify::Facts, spec: &PassSpec) -> Result<(), V2Error> {
    if !verify_each_pass_from_env() {
        return Ok(());
    }
    if changed { verify::advance_pass(module, facts, spec) } else { verify::check_unchanged_pass(module, facts, spec) }
}

struct PassCtx<'a, 'b, O: Observer> {
    module: &'a mut Module,
    facts: &'a mut verify::Facts,
    runner: &'a mut PassRunner<'b, O>,
}

impl<'a, 'b, O: Observer> PassCtx<'a, 'b, O> {
    #[inline]
    fn new(module: &'a mut Module, facts: &'a mut verify::Facts, runner: &'a mut PassRunner<'b, O>) -> Self {
        Self { module, facts, runner }
    }

    #[inline]
    fn run_bool(&mut self, spec: &PassSpec, round: u16, f: impl FnOnce(&mut Module, &mut verify::Facts) -> Result<bool, V2Error>) -> Result<bool, V2Error> {
        let facts = &mut *self.facts;
        let changed = self.runner.run_guest(spec, round, self.module, |m| f(m, facts))?;
        check_facts_after_pass(changed, self.module, self.facts, spec)?;
        Ok(changed)
    }

    #[inline]
    fn run_checked<R>(&mut self, spec: &PassSpec, round: u16, f: impl FnOnce(&mut Module, &mut verify::Facts) -> Result<(bool, R), V2Error>) -> Result<R, V2Error> {
        let (mut out, facts) = (None, &mut *self.facts);
        let changed = self.runner.run_guest(spec, round, self.module, |m| {
            let (did, res) = f(m, facts)?;
            out = Some(res);
            Ok(did)
        })?;
        check_facts_after_pass(changed, self.module, self.facts, spec)?;
        Ok(out.expect("run_guest executes closure"))
    }

    #[inline]
    fn run_dirty(&mut self, spec: &PassSpec, round: u16, f: impl FnOnce(&mut Module) -> Dirty) -> Result<Dirty, V2Error> {
        self.run_checked(spec, round, |m, _| {
            let d = f(m);
            Ok((!d.is_empty(), d))
        })
    }
}

fn pass_prune_empty_skips<O: Observer>(ctx: &mut PassCtx<'_, '_, O>, budget: &mut pre_hoist::Budget, tree: &Tree, round: u16) -> Result<fold::Pruned, V2Error> {
    let (mut pruned, facts) = (fold::Pruned::Unchanged, &mut *ctx.facts);
    let changed = ctx.runner.run_guest(&SPEC_PRUNE_EMPTY_SKIPS, round, ctx.module, |m| {
        pruned = fold::prune_empty_skips_with_tree(m, facts, tree)?;
        Ok(!matches!(pruned, fold::Pruned::Unchanged))
    })?;
    if let fold::Pruned::Blocks(remap) = &pruned {
        ctx.facts.renumber(remap);
        budget.renumber(remap);
    }
    check_facts_after_pass(changed, ctx.module, ctx.facts, &SPEC_PRUNE_EMPTY_SKIPS)?;
    Ok(pruned)
}

fn pass_if_convert_diamonds<O: Observer>(ctx: &mut PassCtx<'_, '_, O>, budget: &mut pre_hoist::Budget, state: &mut fold::SettleState) -> Result<bool, V2Error> {
    let mut remap_out = None;
    let changed = ctx.runner.run_guest(&SPEC_IF_CONVERT_DIAMONDS, 0, ctx.module, |m| {
        remap_out = fold::if_convert_diamonds_with_state(m, state)?;
        Ok(remap_out.is_some())
    })?;
    if let Some(remap) = &remap_out {
        ctx.facts.renumber(remap);
        budget.renumber(remap);
        state.note_cfg_changed();
    }
    check_facts_after_pass(changed, ctx.module, ctx.facts, &SPEC_IF_CONVERT_DIAMONDS)?;
    Ok(changed)
}

fn pass_merge_chains<O: Observer>(ctx: &mut PassCtx<'_, '_, O>, budget: &mut pre_hoist::Budget, state: &mut fold::SettleState) -> Result<Option<Dirty>, V2Error> {
    let mut merged = None;
    let changed = ctx.runner.run_guest(&SPEC_MERGE_CHAINS, 0, ctx.module, |m| {
        merged = dce::merge_chains_tracked(m)?;
        Ok(merged.is_some())
    })?;
    let dirty = merged.map(|(remap, dirty)| {
        ctx.facts.renumber(&remap);
        budget.renumber(&remap);
        state.note_cfg_changed();
        dirty
    });
    check_facts_after_pass(changed, ctx.module, ctx.facts, &SPEC_MERGE_CHAINS)?;
    Ok(dirty)
}

#[derive(Clone, Copy, Default)]
struct OpPresence {
    has_refused: bool,
    has_stale_seed: bool,
    has_ballot_eq: bool,
    has_nested_select: bool,
    has_predicated_any: bool,
    has_data_select: bool,
    has_lane_bit: bool,
    has_pre_hoist_load: bool,
    any_wide_scalar_load: bool,
    has_wide_scalar_load: bool,
}

impl OpPresence {
    fn scan(m: &Module) -> Self {
        let mut p = Self::default();
        for v in &m.values {
            match &v.op {
                op @ (Op::Sys(_) | Op::DescWord { .. }) => p.has_stale_seed |= fold::stale_seed(m, op),
                op @ Op::Refused(_) => {
                    p.has_refused = true;
                    p.has_stale_seed |= fold::stale_seed(m, op);
                }
                Op::Mask(MaskOp::LaneBit, _) => p.has_lane_bit = true,
                Op::Mask(MaskOp::Ballot, a) if !p.has_ballot_eq && v.guard.is_none() => {
                    if let Some(&c) = a.as_slice().first() {
                        let cv = &m.values[c.index()];
                        p.has_ballot_eq = cv.guard.is_none()
                            && matches!(&cv.op, Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, ca) if ca.as_slice().len() == 2);
                    }
                }
                Op::Mask(MaskOp::Any, a) if !p.has_predicated_any && v.guard.is_none() => {
                    p.has_predicated_any = a.as_slice().first().is_some_and(|&mk| {
                        matches!(&m.values[mk.index()].op, Op::Select { .. } | Op::Mask(MaskOp::And | MaskOp::AndN2, _))
                    });
                }
                Op::Select { condition, yes, no } if v.guard.is_none() => {
                    p.has_data_select |= yes != no && v.ty.is_data();
                    p.has_nested_select |= m.values[condition.index()].guard.is_none()
                        && matches!(m.values[yes.index()].op, Op::Select { .. });
                }
                Op::Mem(a) if a.op == MemOp::Load => {
                    p.has_pre_hoist_load |= matches!(a.space, MemSpace::Scalar | MemSpace::Buffer | MemSpace::CodeConst);
                    if a.space == MemSpace::Scalar && matches!(a.result, Some(Ty::V(Scalar::U32, 8 | 16))) {
                        p.any_wide_scalar_load = true;
                        p.has_wide_scalar_load |= v.guard.is_none()
                            && a.guard.is_none()
                            && matches!(&a.address, Address::Offset { index: None, offset: None, constant, .. } if *constant >= 0);
                    }
                }
                _ => {}
            }
        }
        p
    }

    #[inline]
    fn cached(slot: &mut Option<Self>, m: &Module) -> Self { *slot.get_or_insert_with(|| Self::scan(m)) }
    #[inline]
    fn can_fold_predicated_any(self) -> bool { !self.has_refused && self.has_predicated_any }
    #[inline]
    fn can_lane_bounded(self) -> bool { self.has_ballot_eq && self.has_nested_select }
    #[inline]
    fn can_demand_mask(self) -> bool { !self.has_stale_seed && self.has_data_select && self.has_lane_bit }
}

fn run_cheap_fold<O: Observer>(
    ctx: &mut PassCtx<'_, '_, O>,
    tree: &Tree,
    state: &mut fold::SettleState,
    pending: Dirty,
    round: u16,
) -> Result<(Dirty, bool), V2Error> {
    let mut dirty = Dirty::NONE;
    let split = if ctx.module.guest == Width::W64
        && pending.intersects(Dirty::MASKS.union(Dirty::SELECTS).union(Dirty::PURE).union(Dirty::CFG))
    {
        let d = ctx.run_dirty(&SPEC_RECONSTRUCT_SPLIT_MASKS, round, |m| fold::pass_reconstruct_split_masks(m, state))?;
        dirty.set(d);
        !d.is_empty()
    } else {
        false
    };
    let local_in = pending.union(dirty);
    let (local_dirty, local_saturated) = if local_in.intersects(
        Dirty::MASKS.union(Dirty::SELECTS).union(Dirty::PURE).union(Dirty::LOADS).union(Dirty::CFG),
    ) {
        ctx.run_checked(&SPEC_ALGEBRAIC_FOLD, round, |m, _| {
            let out = fold::pass_algebraic_fold(m, tree, state);
            Ok((!out.0.is_empty(), out))
        })?
    } else {
        (Dirty::NONE, false)
    };
    dirty.set(local_dirty);
    let specialized = if pending.union(dirty).intersects(Dirty::SELECTS.union(Dirty::PURE).union(Dirty::CFG)) {
        let d = ctx.run_dirty(&SPEC_SPECIALIZE_SELECT_ARMS, round, |m| fold::pass_specialize_select_arms(m, state))?;
        dirty.set(d);
        !d.is_empty()
    } else {
        false
    };
    let mut self_retrigger = specialized || local_saturated || (split && !local_dirty.is_empty());
    if !self_retrigger && ctx.module.guest == Width::W64 && local_dirty.intersects(Dirty::MASKS.union(Dirty::PURE)) {
        let d2 = ctx.run_dirty(&SPEC_RECONSTRUCT_SPLIT_MASKS, round, |m| fold::pass_reconstruct_split_masks(m, state))?;
        if !d2.is_empty() {
            dirty.set(d2);
            self_retrigger = true;
        }
    }
    Ok((dirty, self_retrigger))
}

#[cfg(test)]
pub(super) fn run_fold_group_for_test(module: &mut Module, tree: &Tree) -> Result<bool, V2Error> {
    let (mut state, mut facts, mut obs) = (fold::SettleState::new(), verify::Facts::of(module), ());
    let mut runner = PassRunner::new(&mut obs, 0, module.stage);
    let mut ctx = PassCtx::new(module, &mut facts, &mut runner);
    let (mut dirty, _) = run_cheap_fold(&mut ctx, tree, &mut state, Dirty::ALL, 0)?;
    dirty.set(ctx.run_dirty(&SPEC_FOLD_PREDICATED_MASK_ANY, 0, |m| fold::pass_fold_predicated_mask_any(m, tree, &mut state))?);
    dirty.set(ctx.run_dirty(&SPEC_SPECIALIZE_LANE_BOUNDED_ARMS, 0, |m| fold::pass_specialize_lane_bounded_arms(m, tree, &mut state))?);
    Ok(!dirty.is_empty())
}

struct RoundsState<'a> {
    pass_dirty: &'a mut PassDirty,
    cheap_fold: Dirty,
    fold_any: Dirty,
    lane_bounded: Dirty,
    total_dirty: Dirty,
}

impl<'a> RoundsState<'a> {
    fn new(pass_dirty: &'a mut PassDirty) -> Self {
        let f = pass_dirty.fold;
        Self { pass_dirty, cheap_fold: f, fold_any: f, lane_bounded: f, total_dirty: Dirty::NONE }
    }

    fn mark_all(&mut self, d: Dirty) {
        if d.is_empty() {
            return;
        }
        self.pass_dirty.mark_all(d);
        self.cheap_fold.set(d);
        self.fold_any.set(d);
        self.lane_bounded.set(d);
        self.total_dirty.set(d);
    }

    fn sync_fold(&mut self) {
        self.pass_dirty.fold = self.cheap_fold.union(self.fold_any).union(self.lane_bounded);
    }

    fn run_dce<O: Observer>(&mut self, ctx: &mut PassCtx<'_, '_, O>, tree: &Tree, private: &mut bool, state: &mut fold::SettleState, round: u16) -> Result<bool, V2Error> {
        self.pass_dirty.dce = Dirty::NONE;
        let res = ctx.run_checked(&SPEC_DCE, round, |m, _| {
            let res = dce::run_tracked(m, tree, state)?;
            Ok((res.compacted || !res.dirty.is_empty(), res))
        })?;
        let mut woke_local = false;
        if res.spliced_private_or_flat {
            *private = has_private(ctx.module);
            if *private {
                self.pass_dirty.mem2reg.set(Dirty::PRIVATE);
                woke_local = true;
            }
        }
        if !res.dirty.is_empty() {
            self.mark_all(res.dirty);
            self.pass_dirty.dce = Dirty::NONE;
            woke_local = true;
        }
        if res.compacted {
            if res.sweep_wake_fold {
                let f = Dirty::MASKS.union(Dirty::SELECTS);
                self.cheap_fold.set(f);
                self.fold_any.set(f);
                self.lane_bounded.set(f);
                woke_local = true;
            }
            if res.sweep_wake_demand {
                self.pass_dirty.demand_mask.set(Dirty::SELECTS);
            }
            if res.sweep_wake_split {
                self.pass_dirty.split_loads.set(Dirty::LOADS);
            }
        }
        Ok(woke_local)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rounds_tracked_observed<O: Observer>(
    module: &mut Module,
    facts: &mut verify::Facts,
    budget: &mut pre_hoist::Budget,
    tree: &Tree,
    private: &mut bool,
    state: &mut fold::SettleState,
    pass_dirty: &mut PassDirty,
    runner: &mut PassRunner<'_, O>,
) -> Result<Dirty, V2Error> {
    const FOLD_IN: Dirty = Dirty::MASKS.union(Dirty::SELECTS).union(Dirty::PURE).union(Dirty::LOADS).union(Dirty::CFG);
    const FOLD_ANY_IN: Dirty = Dirty::MASKS.union(Dirty::SELECTS).union(Dirty::CFG);
    const LANE_BOUNDED_IN: Dirty = Dirty::MASKS.union(Dirty::SELECTS).union(Dirty::PURE).union(Dirty::CFG);
    const GVN_IN: Dirty =
        Dirty::MASKS.union(Dirty::SELECTS).union(Dirty::LOADS).union(Dirty::PURE).union(Dirty::CFG).union(Dirty::WRITES);
    const PRE_HOIST_IN: Dirty = Dirty::LOADS.union(Dirty::WRITES).union(Dirty::CFG);
    const DEMAND_IN: Dirty = Dirty::MASKS.union(Dirty::SELECTS).union(Dirty::CFG);
    const SPLIT_IN: Dirty = Dirty::LOADS.union(Dirty::WRITES).union(Dirty::CFG);

    let mut rs = RoundsState::new(pass_dirty);
    runner.fixpoint("opt.local_rounds", LOCAL_ROUNDS as u16, |outer, r| {
        let mut ctx = PassCtx::new(module, facts, r);
        for inner in 0..LOCAL_ROUNDS {
            let step_round = outer * (LOCAL_ROUNDS as u16) + inner as u16;
            let mut local_progressed = false;
            if *private && rs.pass_dirty.mem2reg.intersects(Dirty::PRIVATE) {
                rs.pass_dirty.mem2reg = Dirty::NONE;
                if ctx.run_bool(&SPEC_MEM2REG, step_round, |m, _| mem2reg::promote(m, tree))? {
                    let d = Dirty::SELECTS.union(Dirty::LOADS).union(Dirty::PURE).union(Dirty::PRIVATE).union(Dirty::WRITES);
                    state.note_dirty(d, true);
                    *private = has_private(ctx.module);
                    rs.mark_all(d);
                    rs.pass_dirty.mem2reg = Dirty::NONE;
                    local_progressed = true;
                }
            }
            if rs.cheap_fold.intersects(FOLD_IN) {
                let pending = rs.cheap_fold;
                rs.cheap_fold = Dirty::NONE;
                let (dirty, self_retrigger) = run_cheap_fold(&mut ctx, tree, state, pending, step_round)?;
                if !dirty.is_empty() {
                    rs.mark_all(dirty);
                    if !self_retrigger {
                        rs.cheap_fold = Dirty::NONE;
                    }
                    local_progressed = true;
                }
            } else {
                rs.cheap_fold = Dirty::NONE;
            }
            if !rs.pass_dirty.dce.is_empty() {
                local_progressed |= rs.run_dce(&mut ctx, tree, private, state, step_round)?;
            }
            if !local_progressed {
                break;
            }
        }
        let mut presence: Option<OpPresence> = None;
        let mut heavy_progressed = false;
        if rs.fold_any.intersects(FOLD_ANY_IN) {
            rs.fold_any = Dirty::NONE;
            if OpPresence::cached(&mut presence, ctx.module).can_fold_predicated_any() {
                let before = ctx.module.values.len();
                let d = ctx.run_dirty(&SPEC_FOLD_PREDICATED_MASK_ANY, outer, |m| fold::pass_fold_predicated_mask_any(m, tree, state))?;
                if !d.is_empty() || ctx.module.values.len() != before {
                    presence = None;
                }
                if !d.is_empty() {
                    rs.mark_all(d);
                    heavy_progressed = true;
                }
            }
        } else {
            rs.fold_any = Dirty::NONE;
        }
        if rs.lane_bounded.intersects(LANE_BOUNDED_IN) {
            rs.lane_bounded = Dirty::NONE;
            if OpPresence::cached(&mut presence, ctx.module).can_lane_bounded() {
                let before = ctx.module.values.len();
                let d = ctx.run_dirty(&SPEC_SPECIALIZE_LANE_BOUNDED_ARMS, outer, |m| fold::pass_specialize_lane_bounded_arms(m, tree, state))?;
                if !d.is_empty() || ctx.module.values.len() != before {
                    presence = None;
                }
                if !d.is_empty() {
                    rs.mark_all(d);
                    heavy_progressed = true;
                }
            }
        } else {
            rs.lane_bounded = Dirty::NONE;
        }
        if rs.pass_dirty.gvn.intersects(GVN_IN) {
            rs.pass_dirty.gvn = Dirty::NONE;
            let res = ctx.run_checked(&SPEC_GVN, outer, |m, _| {
                let res = gvn::run_with_state(m, tree, state)?;
                Ok((res.compacted || !res.dirty.is_empty(), res))
            })?;
            if res.compacted || !res.dirty.is_empty() {
                presence = None;
                rs.mark_all(res.dirty);
                if !res.rewrote_phi_arm {
                    rs.pass_dirty.gvn = Dirty::NONE;
                }
                heavy_progressed = true;
            }
        }
        if rs.pass_dirty.pre_hoist.intersects(PRE_HOIST_IN) {
            rs.pass_dirty.pre_hoist = Dirty::NONE;
            if ctx.module.blocks.len() >= 2
                && OpPresence::cached(&mut presence, ctx.module).has_pre_hoist_load
                && ctx.run_bool(&SPEC_PRE_HOIST, outer, |m, f| pre_hoist::run_with_state(m, tree, f, budget, state))?
            {
                presence = None;
                let d = Dirty::LOADS.union(Dirty::PURE);
                state.note_dirty(d, true);
                rs.mark_all(d);
                rs.pass_dirty.pre_hoist = Dirty::NONE;
                heavy_progressed = true;
            }
        }
        if rs.pass_dirty.demand_mask.intersects(DEMAND_IN) {
            rs.pass_dirty.demand_mask = Dirty::NONE;
            if OpPresence::cached(&mut presence, ctx.module).can_demand_mask() {
                let d = ctx.run_dirty(&SPEC_DEMAND_MASK, outer, |m| demand_mask::run_with_state(m, tree, state))?;
                if !d.is_empty() {
                    presence = None;
                    rs.mark_all(d);
                    rs.pass_dirty.demand_mask = Dirty::NONE;
                    heavy_progressed = true;
                }
            }
        }
        if rs.pass_dirty.split_loads.intersects(SPLIT_IN) {
            rs.pass_dirty.split_loads = Dirty::NONE;
            if !state.no_wide_scalar_loads() {
                let p = OpPresence::cached(&mut presence, ctx.module);
                if !p.any_wide_scalar_load {
                    state.set_no_wide_scalar_loads();
                } else if p.has_wide_scalar_load
                    && ctx.run_bool(&SPEC_SPLIT_SCALAR_LOADS, outer, |m, f| dce::split_scalar_loads_with_state(m, tree, f, state))?
                {
                    let d = Dirty::LOADS.union(Dirty::PURE);
                    state.note_dirty(d, true);
                    rs.mark_all(d);
                    rs.pass_dirty.split_loads = Dirty::NONE;
                    heavy_progressed = true;
                }
            }
        }
        let local_pending = (*private && rs.pass_dirty.mem2reg.intersects(Dirty::PRIVATE))
            || rs.cheap_fold.intersects(FOLD_IN)
            || !rs.pass_dirty.dce.is_empty();
        Ok(heavy_progressed || local_pending)
    })?;
    if !rs.pass_dirty.dce.is_empty() {
        let mut ctx = PassCtx::new(module, facts, runner);
        let _ = rs.run_dce(&mut ctx, tree, private, state, (LOCAL_ROUNDS * LOCAL_ROUNDS) as u16)?;
    }
    rs.sync_fold();
    Ok(rs.total_dirty)
}

pub(super) fn settle_observed<O: Observer>(
    module: &mut Module,
    facts: &mut verify::Facts,
    budget: &mut pre_hoist::Budget,
    state: &mut fold::SettleState,
    runner: &mut PassRunner<'_, O>,
) -> Result<Tree, V2Error> {
    let tree = Tree::of(module);
    settle_with_tree_observed(module, facts, budget, tree, state, PassDirty::all(), true, runner)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn settle_with_tree_observed<O: Observer>(
    module: &mut Module,
    facts: &mut verify::Facts,
    budget: &mut pre_hoist::Budget,
    tree: Tree,
    state: &mut fold::SettleState,
    mut pass_dirty: PassDirty,
    check_empty_masks: bool,
    runner: &mut PassRunner<'_, O>,
) -> Result<Tree, V2Error> {
    let private = &mut has_private(module);
    let rounds_dirty = rounds_tracked_observed(module, facts, budget, &tree, private, state, &mut pass_dirty, runner)?;
    if (check_empty_masks && !state.is_empty_masks_clean()) || rounds_dirty.intersects(Dirty::MASKS) {
        if PassCtx::new(module, facts, runner).run_bool(&SPEC_EMPTY_MASKS, 0, |m, _| Ok(fold::empty_masks(m, &tree)))? {
            state.note_dirty(Dirty::MASKS, false);
            pass_dirty.mark_all(Dirty::MASKS);
            rounds_tracked_observed(module, facts, budget, &tree, private, state, &mut pass_dirty, runner)?;
        } else {
            state.mark_empty_masks_clean();
        }
    }
    runner.fixpoint("opt.settle", SETTLE_ROUNDS as u16, |round, r| {
        if state.is_rule4_clean() {
            return Ok(false);
        }
        let r4: fold::Rule4Result = PassCtx::new(module, facts, r).run_checked(&SPEC_ELIDE_MASKED_SELECTS, round, |m, _| {
            let r4 = fold::elide_masked_selects_tracked(m, &tree, state);
            Ok((r4.rewrote, r4))
        })?;
        if !r4.rewrote {
            state.set_rule4_clean();
            return Ok(false);
        }
        pass_dirty.mark_all(r4.dirty);
        let rounds_dirty = rounds_tracked_observed(module, facts, budget, &tree, private, state, &mut pass_dirty, r)?;
        Ok(r4.may_retrigger || rounds_dirty.intersects(Dirty::MASKS.union(Dirty::SELECTS).union(Dirty::CFG)))
    })?;
    Ok(tree)
}

fn discharge_observed<O: Observer>(module: &mut Module, facts: &mut verify::Facts, state: &mut fold::SettleState, runner: &mut PassRunner<'_, O>) -> Result<(), V2Error> {
    if !module.values.iter().any(|v| fold::stale_seed(module, &v.op)) {
        return Ok(());
    }
    runner.fixpoint("opt.discharge", SETTLE_ROUNDS as u16, |round, r| {
        let mut ctx = PassCtx::new(module, facts, r);
        let changed = ctx.run_bool(&SPEC_DISCHARGE_REFUSED, round, |m, _| {
            let pended = pend_refused_descriptor_arms(m);
            if pended {
                state.note_dirty(Dirty::LOADS.union(Dirty::WRITES), false);
            }
            let discharged = discharge_refused_arms(m, state);
            if discharged {
                state.note_dirty(Dirty::ALL, false);
            }
            Ok(discharged || pended)
        })?;
        if !changed {
            return Ok(false);
        }
        let _ = ctx.run_bool(&SPEC_DCE, round, |m, _| dce::run_with_state(m, state))?;
        Ok(true)
    })?;
    Ok(())
}

pub(in crate::v2) fn run_observed<O: Observer>(
    module: &mut Module,
    optional: bool,
    runner: &mut PassRunner<'_, O>,
) -> Result<(), V2Error> {
    let mut facts = verify::Facts::of(module);
    let mut budget = pre_hoist::Budget::new(module.blocks.len());
    if cfg!(any(test, debug_assertions)) {
        module.verify().map_err(V2Error::Invalid)?;
    }
    let _ = PassCtx::new(module, &mut facts, runner).run_bool(&SPEC_MEM2REG_INIT_ZERO, 0, |m, _| {
        let before = m.values.len();
        mem2reg::model_initial_zero(m)?;
        Ok(m.values.len() != before)
    })?;
    let mut tree = Tree::of(module);
    let mut pre_prune_empty_masks_clean = false;
    if module.blocks.iter().any(|b| matches!(b.terminator, Terminator::If { .. })) {
        let mut need_fold = true;
        let mut need_empty_masks = true;
        runner.fixpoint("opt.pre_prune", PRE_PRUNE_ROUNDS as u16, |round, r| {
            let mut ctx = PassCtx::new(module, &mut facts, r);
            if need_fold {
                if ctx.run_bool(&SPEC_FAST_LOCAL_FOLD, round, |m, _| Ok(fold::fast_local_fold(m, &tree)))? {
                    need_empty_masks = true;
                    pre_prune_empty_masks_clean = false;
                }
                need_fold = false;
            }
            if need_empty_masks && ctx.module.blocks.len() >= 32 {
                need_empty_masks = false;
                if ctx.run_bool(&SPEC_EMPTY_MASKS, round, |m, _| Ok(fold::empty_masks(m, &tree)))? {
                    pre_prune_empty_masks_clean = false;
                    let _ = ctx.run_bool(&SPEC_FAST_LOCAL_FOLD, round, |m, _| Ok(fold::fast_local_fold(m, &tree)))?;
                } else {
                    pre_prune_empty_masks_clean = true;
                }
            }
            match pass_prune_empty_skips(&mut ctx, &mut budget, &tree, round)? {
                fold::Pruned::Unchanged => Ok(false),
                fold::Pruned::Conditions => {
                    pre_prune_empty_masks_clean = false;
                    Ok(true)
                }
                pruned @ (fold::Pruned::Edges | fold::Pruned::Blocks(_)) => {
                    if matches!(pruned, fold::Pruned::Blocks(_)) {
                        let _ = ctx.run_bool(&SPEC_DCE, round, |m, _| dce::sweep(m))?;
                    }
                    tree = Tree::of(ctx.module);
                    need_fold = true;
                    need_empty_masks = true;
                    pre_prune_empty_masks_clean = false;
                    Ok(true)
                }
            }
        })?;
    }
    let mut state = fold::SettleState::new();
    if pre_prune_empty_masks_clean {
        state.mark_empty_masks_clean();
    }
    let mut tree = Some(settle_with_tree_observed(
        module, &mut facts, &mut budget, tree, &mut state, PassDirty::all(), true, runner,
    )?);
    runner.fixpoint("opt.prune", PRUNE_ROUNDS as u16, |round, r| {
        let current = tree.take().expect("tree");
        let pruned = pass_prune_empty_skips(&mut PassCtx::new(module, &mut facts, r), &mut budget, &current, round)?;
        let (rebuild_tree, initial_dirty) = match pruned {
            fold::Pruned::Unchanged => {
                tree = Some(current);
                return Ok(false);
            }
            fold::Pruned::Conditions => {
                state.note_conditions_changed();
                let mut d = PassDirty::from(Dirty::NONE);
                d.fold = Dirty::MASKS.union(Dirty::SELECTS);
                d.demand_mask = Dirty::MASKS.union(Dirty::SELECTS);
                d.dce = Dirty::ALL;
                (false, d)
            }
            fold::Pruned::Edges | fold::Pruned::Blocks(_) => {
                state.note_cfg_changed();
                (true, PassDirty::all())
            }
        };
        let next = if rebuild_tree {
            settle_observed(module, &mut facts, &mut budget, &mut state, r)?
        } else {
            settle_with_tree_observed(module, &mut facts, &mut budget, current, &mut state, initial_dirty, false, r)?
        };
        tree = Some(next);
        Ok(true)
    })?;
    let mut tree = tree.expect("tree");
    discharge_observed(module, &mut facts, &mut state, runner)?;
    if pass_if_convert_diamonds(&mut PassCtx::new(module, &mut facts, runner), &mut budget, &mut state)? {
        let mut d = PassDirty::from(Dirty::NONE);
        d.fold = Dirty::SELECTS.union(Dirty::PURE).union(Dirty::CFG);
        d.gvn = Dirty::SELECTS.union(Dirty::PURE).union(Dirty::CFG);
        d.demand_mask = Dirty::SELECTS.union(Dirty::CFG);
        d.dce = Dirty::SELECTS.union(Dirty::PURE);
        tree = settle_with_tree_observed(module, &mut facts, &mut budget, Tree::of(module), &mut state, d, false, runner)?;
    }
    if PassCtx::new(module, &mut facts, runner).run_bool(&SPEC_WATERFALL, 0, |m, _| Ok(waterfall::run(m)? > 0))? {
        state.note_cfg_changed();
        tree = settle_observed(module, &mut facts, &mut budget, &mut state, runner)?;
    }
    if optional
        && PassCtx::new(module, &mut facts, runner)
            .run_bool(&SPEC_ELIDE_SKIP_BRANCHES, 0, |m, _| Ok(fold::elide_skip_branches_with_state(m, &tree, &mut state)))?
    {
        state.note_cfg_changed();
        let _ = settle_with_tree_observed(
            module, &mut facts, &mut budget, Tree::of(module), &mut state, PassDirty::all(), false, runner,
        )?;
    }
    if optional
        && let Some(dirty) = pass_merge_chains(&mut PassCtx::new(module, &mut facts, runner), &mut budget, &mut state)?
        && !dirty.is_empty()
    {
        let (tree, mut private) = (Tree::of(module), has_private(module));
        let mut pass_dirty = PassDirty::from(dirty);
        if !module.values.iter().any(|v| matches!(v.op, Op::Refused(_))) {
            pass_dirty.dce = Dirty::NONE;
        }
        rounds_tracked_observed(module, &mut facts, &mut budget, &tree, &mut private, &mut state, &mut pass_dirty, runner)?;
    }
    if optional {
        discharge_observed(module, &mut facts, &mut state, runner)?;
    }
    module.verify().map_err(V2Error::Invalid)?;
    module.refuse_survivors()
}

#[cfg(test)]
mod tests {
    use super::super::super::cfg::{BlockId, StructuredNode};
    use super::super::super::ir::*;
    use super::super::super::pass::{PassEvent, PassKind};
    use super::super::testkit::*;
    use super::*;
    use std::collections::BTreeSet;

    #[derive(Default)]
    struct RecordingObs {
        events: Vec<PassEvent>,
    }

    impl Observer for RecordingObs {
        const RECORDS_PASSES: bool = true;
        fn pass_event(&mut self, event: &PassEvent) {
            self.events.push(*event);
        }
    }

    fn simple_w64_chain() -> Build {
        let mut b = Build::new(Width::W64);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let k0 = b.bits(0, Ty::U32, 0);
        let added = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, k0])));
        let next = b.block();
        b.term(0, Terminator::Jump(edge(next)));
        let e1 = b.add(next, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let st = MemAccess { data: Args::new(&[added]), ..access(MemOp::Store, MemSpace::Global, e1, EXEC) };
        b.add(next, Ty::Effect, Op::Mem(Box::new(st)));
        b.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(next))];
        b
    }

    #[test]
    fn opt_pass_specs_inventory_is_complete_and_unique() {
        assert_eq!(OPT_PASS_SPECS.len(), 21);
        let mut names = BTreeSet::new();
        let (mut required, mut optional) = (0usize, 0usize);
        for spec in OPT_PASS_SPECS {
            assert_eq!(spec.phase, Phase::Optimize);
            assert!(spec.name.starts_with("opt::"), "{}", spec.name);
            assert!(names.insert(spec.name), "duplicate pass spec {}", spec.name);
            match spec.kind {
                PassKind::Required => required += 1,
                PassKind::Optional => optional += 1,
            }
        }
        assert_eq!((required, optional), (19, 2));
        assert_eq!(SPEC_ELIDE_SKIP_BRANCHES.kind, PassKind::Optional);
        assert_eq!(SPEC_MERGE_CHAINS.kind, PassKind::Optional);
    }

    fn run_observed_names(b: &mut Build, optional: bool) -> (BTreeSet<&'static str>, RecordingObs) {
        let (stage, mut obs) = (b.m.stage, RecordingObs::default());
        run_observed(&mut b.m, optional, &mut PassRunner::new(&mut obs, 0, stage)).expect("run_observed");
        (obs.events.iter().map(|e| e.pass).collect(), obs)
    }

    fn add_wide_scalar_load(b: &mut Build, e0: ValueId, idx: ValueId, guard: Option<ValueId>) -> (ValueId, ValueId) {
        let d = b.add(
            0,
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table { slot: 0, index: idx, kind: crate::ResourceType::Cbv, bounds: TableBounds::Header }),
        );
        let mut ld = access(MemOp::Load, MemSpace::Scalar, e0, EXEC);
        ld.descriptor = Some(d);
        ld.result = Some(Ty::V(Scalar::U32, 8));
        ld.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
        ld.guard = guard;
        let e1 = b.add(0, Ty::Effect, Op::Mem(Box::new(ld)));
        let lv = b.add(0, Ty::V(Scalar::U32, 8), Op::Loaded(EffectId(e1)));
        (e1, b.add(0, Ty::U32, Op::Extract { value: lv, index: 0 }))
    }

    fn eligible_gated_passes_module() -> Build {
        let mut b = Build::new(Width::W64);
        b.m.lds_bytes = 256;
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let [u0, u1, u2] = [0, 1, 2].map(|i| b.add(0, Ty::U32, Op::Input(Input::UserSgpr(i))));
        let lid = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let (k0, k1) = (b.bits(0, Ty::U32, 0), b.bits(0, Ty::U32, 1));
        let eq0 = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[lid, k0])));
        let eq1 = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[u0, k1])));
        let m0 = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[eq0])));
        let m1 = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[eq1])));
        let m_and = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[m0, m1])));
        let any_m = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[m_and])));
        let lb0 = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m0])));
        let lb1 = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m1])));
        let inner = b.add(0, Ty::U32, Op::Select { condition: lb1, yes: u1, no: u2 });
        let outer = b.add(0, Ty::U32, Op::Select { condition: lb0, yes: inner, no: u0 });
        let picked = b.add(0, Ty::U32, Op::Select { condition: any_m, yes: outer, no: u2 });
        let (e1, w0) = add_wide_scalar_load(&mut b, e0, k1, None);
        let out = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[picked, w0])));
        let next = b.block();
        b.term(0, Terminator::Jump(edge(next)));
        let e2 = b.add(next, Ty::Effect, Op::Phi(vec![(from(0, 0), e1)]));
        let mut st = access(MemOp::Store, MemSpace::Lds, e2, EXEC);
        st.address = Address::Lds { address: k0, offsets: [0, 0] };
        st.data = Args::new(&[out]);
        b.add(next, Ty::Effect, Op::Mem(Box::new(st)));
        b.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(next))];
        b
    }

    #[test]
    fn run_observed_records_split_fold_passes_and_gates_optional_passes() {
        const GATED: [&str; 5] = [
            "opt::fold_predicated_mask_any", "opt::specialize_lane_bounded_arms",
            "opt::pre_hoist", "opt::demand_mask", "opt::split_scalar_loads",
        ];
        let (names_opt, obs_opt) = run_observed_names(&mut simple_w64_chain(), true);
        for expected in [
            "opt::mem2reg_init_zero", "opt::reconstruct_split_masks", "opt::algebraic_fold",
            "opt::specialize_select_arms", "opt::gvn", "opt::dce", "opt::elide_masked_selects",
            "opt::if_convert_diamonds", "opt::waterfall", "opt::elide_skip_branches", "opt::merge_chains",
        ] {
            assert!(names_opt.contains(expected), "missing {expected} in {names_opt:?}");
        }
        for skipped in GATED {
            assert!(!names_opt.contains(skipped), "expected {skipped} skipped on simple_w64_chain");
        }
        assert!(obs_opt.events.iter().all(|e| e.phase == Phase::Optimize));

        let (names_req, _) = run_observed_names(&mut simple_w64_chain(), false);
        assert!(names_req.contains("opt::algebraic_fold"));
        assert!(!names_req.contains("opt::elide_skip_branches") && !names_req.contains("opt::merge_chains"));

        let (names_elig, _) = run_observed_names(&mut eligible_gated_passes_module(), true);
        for expected in GATED {
            assert!(names_elig.contains(expected), "expected {expected} to run in {names_elig:?}");
        }
    }

    #[test]
    fn gated_passes_become_eligible_after_earlier_skip() {
        let mut c = Build::new(Width::W64);
        let ce0 = c.add(0, Ty::Effect, Op::EntryEffect);
        let [u, y, n] = [1, 2, 3].map(|i| c.add(0, Ty::U32, Op::Input(Input::UserSgpr(i))));
        let z = c.bits(0, Ty::U32, 0);
        let cmp_eq = c.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[u, z])));
        let m = c.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[cmp_eq])));
        let bit = c.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m])));
        let sel = c.add(0, Ty::U32, Op::Select { condition: bit, yes: y, no: n });
        let _dead_ref = c.add(0, Ty::U32, Op::Refused("dead blocker"));
        let st = MemAccess { data: Args::new(&[sel]), ..access(MemOp::Store, MemSpace::Global, ce0, m) };
        c.add(0, Ty::Effect, Op::Mem(Box::new(st)));
        let tree = Tree::of(&c.m);
        let (mut facts, mut budget, mut state, mut priv_f) =
            (verify::Facts::of(&c.m), pre_hoist::Budget::new(c.m.blocks.len()), fold::SettleState::new(), false);
        let (cstage, mut pd, mut obs1, mut obs2) = (c.m.stage, PassDirty::all(), RecordingObs::default(), RecordingObs::default());
        pd.dce = Dirty::NONE;
        rounds_tracked_observed(&mut c.m, &mut facts, &mut budget, &tree, &mut priv_f, &mut state, &mut pd, &mut PassRunner::new(&mut obs1, 0, cstage)).expect("r1");
        assert!(!obs1.events.iter().any(|e| e.pass == "opt::demand_mask"));
        assert_eq!(c.count(|op| matches!(op, Op::Select { .. })), 1);
        pd.dce = Dirty::ALL;
        rounds_tracked_observed(&mut c.m, &mut facts, &mut budget, &tree, &mut priv_f, &mut state, &mut pd, &mut PassRunner::new(&mut obs2, 0, cstage)).expect("r2");
        assert!(obs2.events.iter().any(|e| e.pass == "opt::demand_mask"));
        assert_eq!(c.count(|op| matches!(op, Op::Select { .. } | Op::Refused(_))), 0);
        c.m.verify().expect("demand_mask verify");

        let mut w = Build::new(Width::W32);
        w.m.lds_bytes = 256;
        let e0 = w.add(0, Ty::Effect, Op::EntryEffect);
        let u0 = w.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let (k0, k1) = (w.bits(0, Ty::U32, 0), w.bits(0, Ty::U32, 1));
        let g = w.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[u0, k0])));
        let (e1, w0) = add_wide_scalar_load(&mut w, e0, k1, Some(g));
        let mut lst = access(MemOp::Store, MemSpace::Lds, e1, EXEC);
        lst.address = Address::Lds { address: k0, offsets: [0, 0] };
        lst.data = Args::new(&[w0]);
        w.add(0, Ty::Effect, Op::Mem(Box::new(lst)));
        let wtree = Tree::of(&w.m);
        let (mut wfacts, mut wbudget, mut wstate, mut wpriv) =
            (verify::Facts::of(&w.m), pre_hoist::Budget::new(w.m.blocks.len()), fold::SettleState::new(), false);
        let (wstage, mut wpd, mut wobs1, mut wobs2) = (w.m.stage, PassDirty::all(), RecordingObs::default(), RecordingObs::default());
        rounds_tracked_observed(&mut w.m, &mut wfacts, &mut wbudget, &wtree, &mut wpriv, &mut wstate, &mut wpd, &mut PassRunner::new(&mut wobs1, 0, wstage)).expect("g1");
        assert!(!wobs1.events.iter().any(|e| e.pass == "opt::split_scalar_loads") && !wstate.no_wide_scalar_loads());
        for v in &mut w.m.values {
            if let Op::Mem(a) = &mut v.op && a.space == MemSpace::Scalar {
                a.guard = None;
            }
        }
        wpd.split_loads = Dirty::LOADS;
        rounds_tracked_observed(&mut w.m, &mut wfacts, &mut wbudget, &wtree, &mut wpriv, &mut wstate, &mut wpd, &mut PassRunner::new(&mut wobs2, 0, wstage)).expect("g2");
        assert!(wobs2.events.iter().any(|e| e.pass == "opt::split_scalar_loads"));
        assert_eq!(w.count(|op| matches!(op, Op::Mem(a) if a.result == Some(Ty::V(Scalar::U32, 8)))), 0);
        w.m.verify().expect("split_scalar_loads verify");
    }

    #[test]
    fn per_pass_verify_catches_invalid_ir_with_exact_pass_and_round() {
        let (mut b, mut obs) = (Build::new(Width::W32), ());
        let mut runner = PassRunner::with_controls(&mut obs, 0, b.m.stage, true, None);
        let err = runner
            .fixpoint("opt.test_rounds", 4, |round, r| {
                r.run_guest(&SPEC_ALGEBRAIC_FOLD, round, &mut b.m, |m| {
                    if round == 2 { m.blocks[0].instructions.push(ValueId(999)); }
                    Ok(true)
                })
            })
            .unwrap_err();
        assert!(matches!(err, V2Error::PassInvalid { phase: Phase::Optimize, pass: "opt::algebraic_fold", round: 2, error: Invalid::Value(ValueId(999)) }), "{err:?}");

        let mut b2 = Build::new(Width::W32);
        let mut facts = verify::Facts::of(&b2.m);
        b2.m.blocks[0].instructions.push(ValueId(888));
        let err2 = verify::check_pass(&b2.m, &mut facts, &SPEC_GVN, 3).unwrap_err();
        assert!(matches!(err2, V2Error::PassInvalid { phase: Phase::Optimize, pass: "opt::gvn", round: 3, error: Invalid::Value(ValueId(888)) }), "{err2:?}");
    }

    #[test]
    fn preservation_check_attributes_descriptor_and_ordered_effect_violations() {
        let mut b = Build::new(Width::W32);
        let cond = b.bits(0, Ty::BOOL, 1);
        let d = b.add(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv }));
        let (yes, merge) = (b.block(), b.block());
        b.term(0, Terminator::If { condition: cond, yes: edge(yes), no: edge(merge) });
        b.term(yes, Terminator::Jump(edge(merge)));
        let phi = b.add(merge, Ty::Desc(DescKind::Buffer), Op::DescriptorPhi(vec![(from(0, 1), DescriptorArm::Bound(d)), (from(yes, 0), DescriptorArm::Pending("table"))]));
        let mut facts = verify::Facts::of(&b.m);
        b.m.values[phi.index()].op = Op::DescriptorPhi(vec![(from(0, 1), DescriptorArm::Bound(d)), (from(yes, 0), DescriptorArm::Bound(d))]);
        let err = check_facts_after_pass(true, &b.m, &mut facts, &SPEC_SPECIALIZE_SELECT_ARMS).unwrap_err();
        assert!(matches!(err, V2Error::Refused(ref r) if r.phase == Phase::Optimize && r.pass == Some("opt::specialize_select_arms") && r.obligation == "descriptor arms or edges changed"), "{err:?}");

        let mut e = Build::new(Width::W32);
        let entry = e.add(0, Ty::Effect, Op::EntryEffect);
        let store = e.add(0, Ty::Effect, Op::Mem(Box::new(access(MemOp::Store, MemSpace::Global, entry, EXEC))));
        let mut efacts = verify::Facts::of(&e.m);
        e.m.blocks[0].instructions.retain(|&v| v != store);
        let err2 = verify::advance_pass(&e.m, &mut efacts, &SPEC_DCE).unwrap_err();
        assert!(matches!(err2, V2Error::Refused(ref r) if r.phase == Phase::Optimize && r.pass == Some("opt::dce") && r.obligation == "ordered effects changed"), "{err2:?}");
    }

    #[test]
    fn empty_masks_clean_skips_redundant_empty_masks_pass_until_masks_dirty() {
        let mut b = Build::new(Width::W64);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let st = MemAccess { data: Args::new(&[x]), ..access(MemOp::Store, MemSpace::Global, e0, EXEC) };
        b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
        let (mut facts, mut budget, mut state) = (verify::Facts::of(&b.m), pre_hoist::Budget::new(b.m.blocks.len()), fold::SettleState::new());
        assert!(!state.is_empty_masks_clean());

        let (stage, init_tree, mut obs1) = (b.m.stage, Tree::of(&b.m), RecordingObs::default());
        let tree = settle_with_tree_observed(&mut b.m, &mut facts, &mut budget, init_tree, &mut state, PassDirty::all(), true, &mut PassRunner::new(&mut obs1, 0, stage)).expect("first settle");
        assert!(obs1.events.iter().any(|e| e.pass == "opt::empty_masks") && state.is_empty_masks_clean());

        state.note_dirty(Dirty::PURE, false);
        assert!(state.is_empty_masks_clean());
        let remap: Vec<u32> = (0..b.m.values.len() as u32).collect();
        state.note_dirty_compact(Dirty::PURE, &remap, b.m.values.len());
        assert!(state.is_empty_masks_clean());

        let mut obs2 = RecordingObs::default();
        let tree = settle_with_tree_observed(&mut b.m, &mut facts, &mut budget, tree, &mut state, PassDirty::from(Dirty::NONE), true, &mut PassRunner::new(&mut obs2, 0, stage)).expect("clean settle");
        assert!(!obs2.events.iter().any(|e| e.pass == "opt::empty_masks"));

        state.note_dirty(Dirty::MASKS, false);
        assert!(!state.is_empty_masks_clean());
        let mut obs3 = RecordingObs::default();
        let _ = settle_with_tree_observed(&mut b.m, &mut facts, &mut budget, tree, &mut state, PassDirty::from(Dirty::NONE), true, &mut PassRunner::new(&mut obs3, 0, stage)).expect("dirty masks settle");
        assert!(obs3.events.iter().any(|e| e.pass == "opt::empty_masks") && state.is_empty_masks_clean());

        state.note_conditions_changed();
        assert!(!state.is_empty_masks_clean());
        state.mark_empty_masks_clean();
        state.note_cfg_changed();
        assert!(!state.is_empty_masks_clean());
    }
}
