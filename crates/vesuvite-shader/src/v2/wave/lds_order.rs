//! In-wave LDS order of `Native` compute routes.
use super::super::cfg::{Dominance, Terminator};
use super::super::contracts::{Phase, V2Error, refuse};
use super::super::host::PostRemap;
use super::super::ir::{BARRIER_WORKGROUP_SEMANTICS, FxSet, HostOp, HostScope, MemOp, MemSpace, Module, Op, ValueId};
use super::barriers::{BarrierPlan, positions};
use super::dependence::{Dependence, VisitFacts, compute, hazard_pairs_with, lds_atomics_commute};
use super::exchange::{FenceReach, fence_sites};
use super::pairs::{LaneAddresses, LanePaths, PairPlan, lds_lanes_apart, lds_lanes_private};

#[cfg(test)]
mod tests;

/// Where a route whose host subgroup is the guest wave, `Native` or `LanePairs`, must order its own lanes' LDS accesses; empty on every other route.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativeLds {
    /// Accesses lowered behind a subgroup barrier, in reverse postorder.
    pub fences: Vec<ValueId>,
    /// Each site and the barrier lowering placed before it; the barrier outlives a site an optimizer removes, since it may order later accesses too.
    pub placed: Vec<(Option<ValueId>, ValueId)>,
    /// Accesses not proven to keep their own lanes apart: no fence orders two invocations of one access. Empty under `LanePairs`, which orders or refuses them.
    pub unordered: Vec<ValueId>,
}

impl NativeLds {
    /// Only a compute module that writes LDS has lanes to order.
    pub(in crate::v2) fn needed(m: &Module) -> bool {
        compute(m.stage)
            && m.values.iter().any(|v| {
                matches!(&v.op, Op::Mem(a) if a.space == MemSpace::Lds && matches!(a.op, MemOp::Store | MemOp::Atomic { .. }))
            })
    }

    /// Branches are wave-level and the host subgroup is the guest wave, so every lane of a wave meets a fence on its path.
    pub(in crate::v2) fn plan(m: &Module, barriers: &BarrierPlan, dep: &Dependence) -> Self {
        Self::plan_for(m, barriers, dep, None)
    }

    /// `plan` for lane pairs, whose subgroup is the guest wave too; an access that runs one lane at a time has barriers of its own on both sides.
    pub(in crate::v2) fn plan_pairs(m: &Module, barriers: &BarrierPlan, dep: &Dependence, pairs: &PairPlan) -> Self {
        Self::plan_for(m, barriers, dep, Some(pairs))
    }

    fn plan_for(m: &Module, barriers: &BarrierPlan, dep: &Dependence, lane_pairs: Option<&PairPlan>) -> Self {
        if !Self::needed(m) {
            return Self::default();
        }
        let at = positions(m);
        let lds = |v: ValueId| {
            at[v.index()].is_some() && matches!(&m.values[v.index()].op, Op::Mem(a) if a.space == MemSpace::Lds)
        };
        let shared: Vec<bool> = dep.varying.iter().map(|&v| !v).collect();
        let mut addresses = m.workgroup_size.and_then(|dims| LaneAddresses::new(m, dims, &shared));
        let mut facts = VisitFacts::new(m);
        let mut pairs = Vec::new();
        let mut unordered = Vec::new();
        let looped = |v: ValueId| lane_pairs.is_some_and(|p| p.joint(v));
        let mut paths = lane_pairs.zip(m.workgroup_size).and_then(|(_, dims)| LanePaths::new(m, dims).ok());
        for (a, b) in hazard_pairs_with(m, &dep.observed, &dep.reach, Some(&dep.varying)) {
            if !(lds(a) && lds(b)) || looped(a) || looped(b) {
                continue;
            }
            if a != b {
                let commute = matches!((&m.values[a.index()].op, &m.values[b.index()].op),
                    (Op::Mem(x), Op::Mem(y)) if lds_atomics_commute(m, x, y));
                let apart = commute
                    || addresses.as_mut().is_some_and(|x| lds_lanes_apart(m, a, b, x, &facts))
                    || paths.as_mut().is_some_and(|x| x.keeps_apart(a, b, &facts));
                if !apart {
                    pairs.extend([(a, b), (b, a)]);
                }
            } else if lane_pairs.is_none()
                && !addresses.as_mut().is_some_and(|x| lds_lanes_private(m, a, x, &mut facts))
            {
                unordered.push(a);
            }
        }
        unordered.sort_unstable();
        let traced = tracing::enabled!(tracing::Level::DEBUG).then(|| pairs.clone());
        let fences = if pairs.is_empty() {
            Vec::new()
        } else {
            let mut reach = FenceReach::with_guest_barriers(m, &barriers.elided);
            for (b, i) in lane_pairs.iter().flat_map(|p| &p.ordered).filter(|&&v| looped(v)).filter_map(|v| at[v.index()]) {
                reach.add_fence(b, 2 * i + 2);
            }
            fence_sites(m, &at, reach, pairs)
        };
        let plan = Self { fences, placed: Vec::new(), unordered };
        if let Some(pairs) = traced {
            plan.report(m, dep, &at, &pairs, lane_pairs.is_some());
        }
        plan
    }

    /// Names the guest offsets where a fence cannot reach every lane it should order.
    fn report(&self, m: &Module, dep: &Dependence, at: &[Option<(usize, usize)>], pairs: &[(ValueId, ValueId)], lane_pairs: bool) {
        let offsets = |sites: &[ValueId]| sites.iter().map(|v| m.values[v.index()].offset).collect::<Vec<_>>();
        if !self.unordered.is_empty() {
            tracing::debug!(guest_offsets = ?offsets(&self.unordered), "native route leaves same-access LDS lane collisions unordered");
        }
        let arms = self.arm_fences(m, dep, at, pairs);
        if !arms.is_empty() {
            tracing::debug!(guest_offsets = ?offsets(&arms), "in-wave LDS fence sits in an arm the other access's lanes may skip");
        }
        if !lane_pairs && self.needs_full_subgroups(m) {
            tracing::debug!(
                guest_offsets = ?offsets(&self.fences), workgroup = ?m.workgroup_size, lanes = m.guest.lanes(),
                "native LDS fences assume full subgroups the workgroup width does not guarantee"
            );
        }
    }

    /// Fences in a block only some lanes of a wave enter, ordering an access of another block.
    fn arm_fences(&self, m: &Module, dep: &Dependence, at: &[Option<(usize, usize)>], pairs: &[(ValueId, ValueId)]) -> Vec<ValueId> {
        let divergent = divergent_blocks(m, &dep.varying);
        let block = |v: ValueId| at.get(v.index()).copied().flatten().map(|(b, _)| b);
        let mut arms = self.fences.clone();
        arms.retain(|&site| {
            block(site).is_some_and(|b| divergent[b]) && pairs.iter().any(|&(first, then)| then == site && block(first) != block(site))
        });
        arms
    }

    /// The host guarantees full subgroups only for a workgroup width divisible by the subgroup size (`vesuvite_gpu_abi::full_subgroups`).
    fn needs_full_subgroups(&self, m: &Module) -> bool {
        !self.fences.is_empty() && m.workgroup_size.is_some_and(|[x, ..]| x % m.guest.lanes() != 0)
    }

    /// Names the barrier lowering placed before each site.
    pub(in crate::v2) fn record_placed(&mut self, m: &Module) -> Result<(), V2Error> {
        self.placed = self
            .fences
            .iter()
            .map(|&site| Ok((Some(site), effect_before(m, site).ok_or_else(|| refuse(Phase::Wave, LOST_FENCE))?)))
            .collect::<Result<_, V2Error>>()?;
        self.verify_placed(m)
    }

    /// Follows the surviving values' new ids; an optimizer may remove a site, never its barrier.
    pub(in crate::v2) fn rekey(&mut self, remap: &PostRemap) -> Result<(), V2Error> {
        for list in [&mut self.fences, &mut self.unordered] {
            list.retain_mut(|v| remap.kept(*v).map(|n| *v = n).is_some());
        }
        for (site, barrier) in &mut self.placed {
            *site = site.and_then(|s| remap.kept(s));
            *barrier = remap.kept(*barrier).ok_or_else(|| refuse(Phase::Wave, LOST_FENCE))?;
        }
        Ok(())
    }

    /// Every planned fence is still a placed subgroup barrier, met before any other LDS access on every effect path back from its site.
    pub(in crate::v2) fn verify_placed(&self, m: &Module) -> Result<(), V2Error> {
        if self.placed.is_empty() {
            return Ok(());
        }
        let at = positions(m);
        let ordered = |&(site, barrier): &(Option<ValueId>, ValueId)| {
            at.get(barrier.index()).copied().flatten().is_some()
                && matches!(m.values[barrier.index()].op, Op::Host(HostOp::WorkgroupBarrier {
                    slot: None, scope: HostScope::Subgroup, semantics: BARRIER_WORKGROUP_SEMANTICS, ..
                }))
                && site.is_none_or(|s| fenced_by(m, s, barrier))
        };
        match self.placed.iter().all(ordered) {
            true => Ok(()),
            false => Err(refuse(Phase::Wave, LOST_FENCE)),
        }
    }
}

const LOST_FENCE: &str = "planned native LDS fence lost";

fn effect_before(m: &Module, v: ValueId) -> Option<ValueId> {
    m.values.get(v.index())?.op.traits().effect.map(|e| e.0)
}

/// Every effect path back from `site` meets `barrier` with no LDS access in between, save loads before a load: `lower_predicates` puts effect phis there and `remat` reorders loads behind a barrier.
fn fenced_by(m: &Module, site: ValueId, barrier: ValueId) -> bool {
    let load = |v: ValueId| matches!(&m.values[v.index()].op, Op::Mem(a) if a.op == MemOp::Load);
    let mut seen = FxSet::default();
    let mut work: Vec<ValueId> = effect_before(m, site).into_iter().collect();
    if work.is_empty() {
        return false;
    }
    while let Some(v) = work.pop() {
        if v == barrier || !seen.insert(v) {
            continue;
        }
        match m.values.get(v.index()).map(|v| &v.op) {
            Some(Op::Phi(arms)) if !arms.is_empty() => work.extend(arms.iter().map(|&(_, arm)| arm)),
            Some(Op::Mem(a)) if matches!(a.space, MemSpace::Lds | MemSpace::Flat) && !(load(site) && load(v)) => return false,
            _ => match effect_before(m, v) {
                Some(prior) => work.push(prior),
                None => return false,
            },
        }
    }
    true
}

/// Blocks some lanes of a wave may skip: from each branch on a lane-varying condition up to its join.
fn divergent_blocks(m: &Module, varying: &[bool]) -> Vec<bool> {
    let mut out = vec![false; m.blocks.len()];
    let mut post = None;
    for (b, block) in m.blocks.iter().enumerate() {
        let (Terminator::If { condition: on, .. } | Terminator::Switch { selector: on, .. }) = block.terminator else {
            continue;
        };
        if !varying[on.index()] {
            continue;
        }
        let join = post.get_or_insert_with(|| Dominance::post(m)).idom(b);
        let mut seen = FxSet::default();
        let mut work: Vec<usize> = block.terminator.edges().map(|e| e.to.0).collect();
        while let Some(x) = work.pop() {
            if Some(x) != join && seen.insert(x) {
                out[x] = true;
                work.extend(m.blocks[x].terminator.edges().map(|e| e.to.0));
            }
        }
    }
    out
}
