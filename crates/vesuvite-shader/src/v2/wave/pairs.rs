//! `LanePairs` lowering: pair-equality, serial LDS stores/atomics, and pair planning.
use super::super::contracts::{Phase, TargetCaps, V2Error, WaveModel, refuse};
use super::super::ir::{
    Address, AtomicOp, HostOp, Input, IoOp, LaneOp, MaskOp, MemOp, MemSpace, Module, Op, SysValue,
    Ty, ValueId, Width,
};
use super::super::schedule::{predicate_parts, pure_read};
use super::dependence::{
    Dependence, VisitFacts, address_operands, compute, lane_keys_with, lane_private_across_visits,
    hazard_pairs_with, lanes_unordered_atomic, lds_span, order_free,
};
use crate::HwStage;

mod lane_addr;
mod lane_paths;
#[cfg(test)]
mod fence_corpus;
#[cfg(test)]
mod lane_paths_tests;
#[cfg(test)]
mod lane_read_tests;
#[cfg(test)]
mod order_loop_corpus;
#[cfg(test)]
mod tests;

pub(in crate::v2) use lane_addr::{decompose_lds_addr, store_key_shift};
pub(super) use lane_addr::{LaneAddresses, lds_lanes_apart, lds_lanes_private};
pub use lane_paths::{LaneProof, LaneRefusal};
pub(super) use lane_paths::LanePaths;
use lane_paths::unordered_lanes;
use lane_addr::stores_residues_disjoint;

/// One physical invocation runs guest lanes `i` (low) and `i + 32` (high) of a Wave64.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairPlan {
    pub logical: [u32; 3],
    pub physical: [u32; 3],
    /// Proven equal for both lanes of a pair: emitted once and read by both halves.
    pub shared: Vec<bool>,
    /// Effects whose low and high accesses may touch one address: low strictly before high, as the guest orders lanes.
    pub ordered: Vec<ValueId>,
    /// `ordered` returning adds that run as one joint step of both halves (`coalescable`).
    pub coalesced: Vec<ValueId>,
    /// `ordered` 4-byte returning LDS atomics (`serializable`) that one elected invocation runs lane by lane, low half first.
    pub serial: Vec<ValueId>,
    /// `ordered` LDS stores (`serial_store`) whose rounds one elected invocation stores, so no two invocations write one byte.
    pub stores: Vec<ValueId>,
    /// The LDS accesses the per-lane walk decided on.
    pub lane_proofs: Vec<LaneProof>,
}

/// A plain LDS store of one value: an elected waterfall stores each round's last guest lane, so lanes never race.
pub(in crate::v2) fn serial_store(m: &Module, x: ValueId) -> bool {
    let Op::Mem(a) = &m.values[x.index()].op else {
        return false;
    };
    a.space == MemSpace::Lds
        && a.op == MemOp::Store
        && matches!(a.address, Address::Lds { .. })
        && matches!(a.data.as_slice(), [d] if m.values[d.index()].ty.bits().is_some())
}

/// A `serial_store` whose address operands are all wave-uniform: one branchless elected store of the last active lane.
pub(in crate::v2) fn uniform_serial_store(m: &Module, x: ValueId, shared: &[bool]) -> bool {
    if !serial_store(m, x) {
        return false;
    }
    let Op::Mem(a) = &m.values[x.index()].op else {
        return false;
    };
    address_operands(a).iter().all(|o| shared.get(o.index()).copied().unwrap_or(false))
}

/// Single source of truth for `LanePairs` pair-equal values: `PairPlan::shared` (plus masks) narrowed to a fixed point.
pub(in crate::v2) fn pair_uniformity(m: &Module, pairs: &PairPlan) -> Vec<bool> {
    let n = m.values.len();
    let shared = pairs.shared.as_slice();
    let mut uniform = vec![false; n];
    for (i, v) in m.values.iter().enumerate() {
        uniform[i] = v.ty == Ty::Mask || shared.get(i).copied().unwrap_or(false);
    }
    let keep_of = |uniform: &[bool], i: usize| -> bool {
        let v = &m.values[i];
        match &v.op {
            Op::Input(Input::Attribute { .. }) => false,
            Op::Sys(s) => matches!(
                s,
                SysValue::WorkgroupId(_)
                    | SysValue::GroupInfo
                    | SysValue::WaveInGroup
                    | SysValue::Pc(_)
            ),
            Op::Mask(op, _) => match op {
                MaskOp::LaneBit | MaskOp::Mbcnt { .. } => false,
                MaskOp::Ballot | MaskOp::Launch | MaskOp::Helpers => true,
                _ => v.op.operands().all(|u| uniform[u.index()]),
            },
            Op::Lane(LaneOp::ReadFirst, _) => true,
            Op::Lane(LaneOp::Read, a) => a.as_slice().get(1).is_some_and(|at| uniform[at.index()]),
            Op::Lane(..) => false,
            Op::Mem(a) => a.space == MemSpace::Scalar,
            Op::Io(io) => matches!(io.op, IoOp::Barrier { .. } | IoOp::GsAllocReq { .. }),
            Op::Loaded(e) => {
                uniform[e.0.index()]
                    || matches!(&m.values[e.0.index()].op, Op::Mem(a) if pure_read(&m.values[e.0.index()].op)
                        && address_operands(a).iter().all(|x| uniform[x.index()]))
            }
            Op::Host(
                HostOp::SubgroupAny { .. }
                | HostOp::SubgroupAnyBool { .. }
                | HostOp::Elect
                | HostOp::BallotFindLsb { .. }
                | HostOp::BallotFindMsb { .. }
                | HostOp::SubgroupBroadcast { .. }
                | HostOp::SubgroupBroadcastFirst { .. }
                | HostOp::PairBallot { .. }
                | HostOp::PairRead { .. }
                | HostOp::WorkgroupBarrier { .. },
            ) => true,
            Op::Host(HostOp::LaneFetch { op: LaneOp::ReadFirst, .. }) => true,
            Op::Host(HostOp::LaneFetch { op: LaneOp::Read, args, .. }) => args.as_slice().get(1).is_some_and(|at| uniform[at.index()]),
            Op::Host(HostOp::LaneFetch { .. }) => false,
            Op::Host(HostOp::SubgroupLocalId | HostOp::LaneZero | HostOp::LaneExists { .. }) => false,
            _ => v.op.operands().all(|u| uniform[u.index()]),
        }
    };
    let mut work = Vec::new();
    let mut starts = vec![0u32; n + 1];
    let mut edges: Vec<(u32, u32)> = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        if !uniform[i] {
            continue;
        }
        if !keep_of(&uniform, i) {
            uniform[i] = false;
            work.push(i as u32);
            continue;
        }
        let tag = i as u32;
        match &v.op {
            Op::Lane(LaneOp::Read, a) => {
                if let Some(at) = a.as_slice().get(1) {
                    starts[at.index() + 1] += 1;
                    edges.push((at.0, tag));
                }
            }
            Op::Input(_)
            | Op::Sys(_)
            | Op::Lane(..)
            | Op::Mem(_)
            | Op::Io(_)
            | Op::Mask(
                MaskOp::LaneBit | MaskOp::Mbcnt { .. } | MaskOp::Ballot | MaskOp::Launch | MaskOp::Helpers,
                _,
            ) => {}
            Op::Loaded(e) => {
                starts[e.0.index() + 1] += 1;
                edges.push((e.0.0, tag));
                if let Op::Mem(a) = &m.values[e.0.index()].op
                    && pure_read(&m.values[e.0.index()].op)
                {
                    for x in address_operands(a) {
                        starts[x.index() + 1] += 1;
                        edges.push((x.0, tag));
                    }
                }
            }
            _ => {
                v.op.for_each_operand(|u| {
                    starts[u.index() + 1] += 1;
                    edges.push((u.0, tag));
                });
            }
        }
    }
    if work.is_empty() {
        return uniform;
    }
    for i in 0..n {
        starts[i + 1] += starts[i];
    }
    let mut fill = starts.clone();
    let mut users = vec![0u32; edges.len()];
    for (src, dst) in edges {
        let at = &mut fill[src as usize];
        users[*at as usize] = dst;
        *at += 1;
    }
    while let Some(v) = work.pop() {
        let s = starts[v as usize] as usize;
        let e = starts[v as usize + 1] as usize;
        for &u in &users[s..e] {
            if uniform[u as usize] && !keep_of(&uniform, u as usize) {
                uniform[u as usize] = false;
                work.push(u);
            }
        }
    }
    uniform
}

/// Proves that distinct lanes of serial LDS stores `a_id` and `b_id` never write overlapping byte ranges across rounds.
pub(in crate::v2) fn stores_cross_lane_disjoint(
    m: &Module,
    a_id: ValueId,
    b_id: ValueId,
    uniform: &[bool],
) -> bool {
    let (Op::Mem(a), Op::Mem(b)) = (&m.values[a_id.index()].op, &m.values[b_id.index()].op) else {
        return false;
    };
    if let (Some((lo_a, hi_a)), Some((lo_b, hi_b))) = (lds_span(m, a), lds_span(m, b))
        && (hi_a <= lo_b || hi_b <= lo_a)
    {
        return true;
    }
    if stores_residues_disjoint(m, a, b, uniform) {
        return true;
    }
    let varying: Vec<bool> = uniform.iter().map(|&u| !u).collect();
    if let (Some((ka, na)), Some((kb, nb))) =
        (lane_keys_with(m, a, Some(&varying)), lane_keys_with(m, b, Some(&varying)))
        && ka[..na].iter().all(|x| kb[..nb].iter().all(|y| x.disjoint(y)))
    {
        return true;
    }
    false
}

/// Proves whether `candidate` can soundly fuse into the consecutive serial-store waterfall loop `group`.
pub(in crate::v2) fn can_fuse_serial_stores(
    m: &Module,
    pairs: &PairPlan,
    uniform: &[bool],
    group: &[ValueId],
    candidate: ValueId,
) -> bool {
    let Some(&first) = group.first() else {
        return false;
    };
    if !pairs.stores.contains(&first) || !pairs.stores.contains(&candidate) {
        return false;
    }
    if !serial_store(m, first) || !serial_store(m, candidate) {
        return false;
    }
    if predicate_parts(m, first) != predicate_parts(m, candidate) {
        return false;
    }
    let u0 = uniform_serial_store(m, first, uniform);
    let u1 = uniform_serial_store(m, candidate, uniform);
    if u0 && u1 {
        return true;
    }
    if u0 != u1 {
        return false;
    }
    let (Op::Mem(a0), Op::Mem(a1)) = (&m.values[first.index()].op, &m.values[candidate.index()].op) else {
        return false;
    };
    let (&[d0], &[d1]) = (a0.data.as_slice(), a1.data.as_slice()) else {
        return false;
    };
    let k0 = store_key_shift(a0, m.values[d0.index()].ty);
    let k1 = store_key_shift(a1, m.values[d1.index()].ty);
    match (k0, k1) {
        (Some(s0), Some(s1)) if s0 == s1 => {
            let (Address::Lds { address: addr0, offsets: off0 }, Address::Lds { address: addr1, offsets: off1 }) =
                (&a0.address, &a1.address)
            else {
                return false;
            };
            let (addr0, off0, addr1, off1) = (*addr0, *off0, *addr1, *off1);
            let (u_a, v_a, c_a) = decompose_lds_addr(m, addr0, uniform);
            let (u_b, v_b, c_b) = decompose_lds_addr(m, addr1, uniform);
            if u_a != u_b || v_a != v_b {
                return false;
            }
            let diff = c_b.wrapping_add(u32::from(off1[0])).wrapping_sub(c_a.wrapping_add(u32::from(off0[0])));
            if diff & ((1u32 << s0) - 1) != 0 {
                return false;
            }
            group.iter().all(|&prev| stores_cross_lane_disjoint(m, prev, candidate, uniform))
        }
        (None, None) => group.iter().all(|&prev| stores_cross_lane_disjoint(m, prev, candidate, uniform)),
        _ => false,
    }
}

/// Partitions consecutive `PairPlan::stores` in each basic block into provably fusible groups (no intervening memory/barrier).
pub(in crate::v2) fn serial_store_groups(
    m: &Module,
    pairs: &PairPlan,
    uniform: &[bool],
) -> Vec<(usize, Vec<ValueId>)> {
    let mut out = Vec::new();
    if pairs.stores.is_empty() {
        return out;
    }
    for (bi, blk) in m.blocks.iter().enumerate() {
        let mut group: Vec<ValueId> = Vec::new();
        for &id in &blk.instructions {
            if pairs.stores.contains(&id) {
                if !group.is_empty() && can_fuse_serial_stores(m, pairs, uniform, &group, id) {
                    group.push(id);
                } else {
                    if !group.is_empty() {
                        out.push((bi, std::mem::take(&mut group)));
                    }
                    group.push(id);
                }
                continue;
            }
            let breaks_run = match &m.values[id.index()].op {
                Op::Mem(_) => !pure_read(&m.values[id.index()].op),
                Op::Io(_) => true,
                Op::Host(
                    HostOp::WorkgroupBarrier { .. }
                    | HostOp::ScratchStore { .. }
                    | HostOp::ScratchLoad { .. }
                    | HostOp::VoteClear
                    | HostOp::VotePublish { .. }
                    | HostOp::VoteRead { .. },
                ) => true,
                _ => false,
            };
            if breaks_run && !group.is_empty() {
                out.push((bi, std::mem::take(&mut group)));
            }
        }
        if !group.is_empty() {
            out.push((bi, group));
        }
    }
    out
}

/// A returning 4-byte LDS atomic other than a coalesced add: an elected serial loop gives each guest lane the old value
/// guest lane order gives.
pub(in crate::v2) fn serializable(m: &Module, x: ValueId) -> bool {
    let Op::Mem(a) = &m.values[x.index()].op else {
        return false;
    };
    let word = |t: Ty| matches!(t, Ty::S(_)) && t.bits() == Some(32);
    a.space == MemSpace::Lds
        && matches!(a.op, MemOp::Atomic { returns: true, .. })
        && matches!(a.address, Address::Lds { .. })
        && a.result.is_some_and(word)
        && !a.data.as_slice().is_empty()
        && a.data.as_slice().iter().all(|d| m.values[d.index()].ty == a.result.unwrap_or(Ty::U32))
        && !coalescable(m, x)
}

/// A returning `ds_add_rtn_u32`: per distinct address one atomic of its lanes' total, plus what the lanes before each lane add
/// (low half first), returns exactly the old values guest lane order gives. A wave-uniform address takes one round; others are told
/// apart by one ballot per address bit, or by a waterfall over them where that takes too many ballots.
pub(in crate::v2) fn coalescable(m: &Module, x: ValueId) -> bool {
    let Op::Mem(a) = &m.values[x.index()].op else {
        return false;
    };
    a.space == MemSpace::Lds
        && matches!(a.op, MemOp::Atomic { op: AtomicOp::Add, returns: true })
        && matches!(a.address, Address::Lds { .. })
        && a.result == Some(Ty::U32)
        && matches!(a.data.as_slice(), [d] if m.values[d.index()].ty == Ty::U32)
}

/// An LDS store or atomic whose lanes this route would otherwise order one by one, or refuse for.
fn order_loop(m: &Module, x: ValueId) -> bool {
    matches!(&m.values[x.index()].op, Op::Mem(a) if a.space == MemSpace::Lds
        && (a.op == MemOp::Store || matches!(a.op, MemOp::Atomic { returns, .. } if returns || !order_free(a))))
}

/// The plan's record of `proofs`; each access that keeps its loop is also logged.
pub(super) fn lane_proofs(m: &Module, model: WaveModel, proofs: &[(ValueId, Result<(), LaneRefusal>)]) -> Vec<LaneProof> {
    let record = |&(x, r): &(ValueId, Result<(), LaneRefusal>)| {
        let guest_offset = m.values[x.index()].offset;
        if let Err(reason) = r {
            tracing::debug!(?model, guest_offset, ?reason, "ordered LDS access keeps its loop");
        }
        LaneProof { guest_offset, refused: r.err() }
    };
    proofs.iter().map(record).collect()
}

impl PairPlan {
    /// CS/MS groups with maximal reconvergence (F262); a CS group's last Wave64 may be partial, MS groups are complete.
    pub fn plan(m: &Module, target: &TargetCaps, dep: &Dependence) -> Result<Self, V2Error> {
        if m.guest != Width::W64 || !compute(m.stage) {
            return Err(refuse(
                Phase::Wave,
                "lane pairs need a compute Wave64 guest",
            ));
        }
        let logical = m
            .workgroup_size
            .ok_or_else(|| refuse(Phase::Wave, "lane pairs need a launch shape"))?;
        let size = logical
            .into_iter()
            .try_fold(1u32, u32::checked_mul)
            .filter(|&n| n > 0 && (n % 64 == 0 || m.stage == HwStage::Cs))
            .ok_or_else(|| refuse(Phase::Wave, "lane pairs need complete Wave64 groups"))?;
        if !target.profile.maximal_reconvergence() {
            return Err(refuse(
                Phase::Wave,
                "lane pairs require maximal reconvergence",
            ));
        }
        let shared: Vec<bool> = dep.varying.iter().map(|&v| !v).collect();
        let private_across_visits = lane_private_across_visits(m, &dep.observed, Some(&dep.varying));
        let mut facts: Option<VisitFacts> = None;
        let mut ordered: Vec<ValueId> = {
            let mut addresses = LaneAddresses::new(m, logical, &shared);
            let mut lanes_private = |x: ValueId| {
                addresses.as_mut().is_some_and(|addresses| {
                    lds_lanes_private(m, x, addresses, facts.get_or_insert_with(|| VisitFacts::new(m)))
                })
            };
            m.values
                .iter()
                .enumerate()
                .filter_map(|(i, v)| match &v.op {
                    Op::Mem(a) if dep.observed[i] && !v.op.traits().wave_level => {
                        let store = matches!(a.op, MemOp::Store | MemOp::Atomic { .. });
                        let x = ValueId(i as u32);
                        (store && !private_across_visits[i] && !lanes_unordered_atomic(a) && !lanes_private(x))
                            .then_some(x)
                    }
                    _ => None,
                })
                .collect()
        };
        let looped: Vec<ValueId> = ordered.iter().copied().filter(|&x| order_loop(m, x)).collect();
        let mut decided = Vec::new();
        if !looped.is_empty() {
            let facts = facts.get_or_insert_with(|| VisitFacts::new(m));
            let proofs = match LanePaths::new(m, logical) {
                Ok(mut paths) => unordered_lanes(m, &looped, &mut paths, facts, || {
                    hazard_pairs_with(m, &dep.observed, &dep.reach, Some(&dep.varying))
                }),
                Err(e) => looped.iter().map(|&x| (x, Err(e))).collect(),
            };
            decided = lane_proofs(m, WaveModel::LanePairs, &proofs);
            ordered.retain(|x| !proofs.iter().any(|(y, r)| x == y && r.is_ok()));
        }
        let coalesced: Vec<ValueId> = ordered.iter().copied().filter(|&x| coalescable(m, x)).collect();
        let serial: Vec<ValueId> = ordered.iter().copied().filter(|&x| serializable(m, x)).collect();
        let stores: Vec<ValueId> = ordered.iter().copied().filter(|&x| serial_store(m, x)).collect();
        // The 32 invocations of a half race on one byte unless one elected invocation stores for them (F510).
        let lds_store = |x: &ValueId| matches!(&m.values[x.index()].op, Op::Mem(a) if a.space == MemSpace::Lds && a.op == MemOp::Store);
        if ordered.iter().any(|x| lds_store(x) && !stores.contains(x)) {
            return Err(refuse(Phase::Wave, "lane pairs cannot order an LDS store's lanes"));
        }
        // Halves are ordered, but the 32 invocations of a half race: a returning atomic's old values, or an order-dependent one's final value, would not follow guest lane order.
        let racing = |x: &ValueId| {
            !coalesced.contains(x)
                && !serial.contains(x)
                && matches!(&m.values[x.index()].op, Op::Mem(a) if matches!(a.op, MemOp::Atomic { returns, .. } if returns || !order_free(a)))
        };
        if ordered.iter().any(racing) {
            return Err(refuse(Phase::Wave, "lane pairs cannot order an order-dependent atomic's lanes"));
        }
        Ok(Self {
            logical,
            physical: [size.div_ceil(64) * 32, 1, 1],
            shared,
            ordered,
            coalesced,
            serial,
            stores,
            lane_proofs: decided,
        })
    }

    /// `x` runs as one joint step of both halves, emitted at its low step.
    pub fn joint(&self, x: ValueId) -> bool {
        self.coalesced.contains(&x) || self.serial.contains(&x) || self.stores.contains(&x)
    }

    /// Guest lanes in the workgroup.
    pub fn lanes(&self) -> u32 {
        self.logical.iter().product()
    }

    /// Some physical invocation's `high` (else low) half maps to no guest lane, so its effects must test that the lane exists.
    pub fn may_be_absent(&self, high: bool) -> bool {
        let rest = self.lanes() % 64;
        rest != 0 && (high || rest < 32)
    }
}
