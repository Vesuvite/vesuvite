//! F: `SplitExchange` lowering.
mod geometry;
mod rendezvous;
#[cfg(test)]
mod tests;

use geometry::{Agreed, AgreedLanes};
pub use geometry::ChunkGeometry;
pub(super) use geometry::{FenceReach, fence_sites};
use rendezvous::plan_rendezvous;
pub(super) use rendezvous::empty_jump_arm;
pub use rendezvous::{RendezvousIf, RendezvousLoop};

use super::super::cfg::{BlockId, Dominance, Loops, Terminator};
use super::super::contracts::{FloatContract, Phase, Refusal, TargetCaps, V2Error, WaveModel, refuse};
use super::super::host::VOTE_RING_SLOTS;
use super::super::ir::{ExecMask, FxMap, FxSet, IoOp, MaskOp, MemSpace, Module, Op, Ty, ValueId, Width};
use super::super::schedule::{multi_wave_mesh, uniform_exit};
use super::barriers::{BarrierPlan, Uniformity, Visit, VisitTable, positions};
use super::dependence::{Cross, Dependence, Mode, Site, VisitFacts, hazard_pairs_under, lanes_unordered_store};
use super::pairs::{LaneAddresses, LanePaths, LaneProof, LaneRefusal, lane_proofs, lds_lanes_private, serial_store};
use crate::HwStage;
use std::cell::OnceCell;

/// Workgroup bytes G declares besides the guest's LDS and the exchange scratch: one slot per leader-broadcast load.
pub(in crate::v2) fn broadcast_bytes(m: &Module, barriers: &BarrierPlan) -> Option<u32> {
    barriers.broadcast_loads(m).into_iter().try_fold(0u32, |acc, v| {
        let Op::Mem(a) = &m.values[v.index()].op else { return None };
        let bytes = u32::from(a.result?.dwords()?).checked_mul(4)?;
        acc.checked_add(bytes)
    })
}

/// Workgroup bytes reserved for `multi_wave_mesh` `[vert_count, prim_count]` atomic frame counts.
pub(in crate::v2) fn mesh_alloc_frame_bytes(m: &Module) -> u32 {
    if multi_wave_mesh(m) { 8 } else { 0 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Exchange {
    /// Each half publishes its 32 mask bits; both read the 64-bit mask (8 B).
    MaskWords,
    /// `ReadLane(src, uniform_k)`: only the single target lane publishes `dwords` words (`4 * dwords` B).
    LaneScalar { dwords: u32 },
    /// `ReadFirstLane`: each half publishes its EXEC word and first-active-lane value (`(2 + 2 * dwords) * 4` B).
    FirstLane { dwords: u32 },
    /// Each half publishes its EXEC words and all 32 lanes of the value, active or not (`(2 + 64 * dwords) * 4` B).
    Lanes { dwords: u32 },
    /// An LDS access fenced after the other half's conflicting access; same-address lanes of one access are never split.
    Fenced,
    /// Pure `EXEC`-skip `Mask(Any)` evaluated per-half via `OpGroupNonUniformAny(Subgroup, LaneBit(E))` (0 B, 0 barriers).
    SubgroupAny,
    /// Mask op whose input mask is already wave-agreed in both halves (0 B, 0 barriers).
    KnownMask,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) enum KnownMaskSource {
    Const(u64),
    Bits64(ValueId),
}

pub(in crate::v2) fn known_mask_source(
    m: &Module,
    v: ValueId,
    complete_w64: bool,
    mut agreed_u64: impl FnMut(ValueId) -> bool,
) -> Option<KnownMaskSource> {
    let Op::Mask(mop, args) = &m.values[v.index()].op else {
        return None;
    };
    if !matches!(mop, MaskOp::Half { .. } | MaskOp::ToBits | MaskOp::Any | MaskOp::Count | MaskOp::FindLsb)
        || args.as_slice().len() != 1
    {
        return None;
    }
    let mut cur = args.as_slice()[0];
    for _ in 0..4 {
        match &m.values[cur.index()].op {
            Op::EntryExec if complete_w64 => return Some(KnownMaskSource::Const(u64::MAX)),
            Op::Bits(k) => return Some(KnownMaskSource::Const(*k)),
            Op::Mask(MaskOp::FromBits, fa) if fa.as_slice().len() == 1 => {
                let src = fa.as_slice()[0];
                if m.values[src.index()].ty != Ty::U64 {
                    return None;
                }
                if m.values[src.index()].guard.is_none() && let Op::Bits(k) = m.values[src.index()].op {
                    return Some(KnownMaskSource::Const(k));
                }
                return agreed_u64(src).then_some(KnownMaskSource::Bits64(src));
            }
            Op::Mask(MaskOp::And, ma) if complete_w64 => match ma.as_slice() {
                &[x, y] if matches!(m.values[x.index()].op, Op::EntryExec) => cur = y,
                &[x, y] if matches!(m.values[y.index()].op, Op::EntryExec) => cur = x,
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

impl Exchange {
    pub const fn scratch_bytes(self) -> u32 {
        match ChunkGeometry::new(64, 32, 64) {
            Some(g) => g.scratch_bytes(self),
            None => 0,
        }
    }

    pub const fn scratch_bytes_for(self, geometry: ChunkGeometry) -> u32 {
        geometry.scratch_bytes(self)
    }

    pub const fn uses_barrier(self) -> bool {
        !matches!(self, Self::SubgroupAny | Self::KnownMask)
    }

    pub const fn publishes_scratch(self) -> bool {
        self.scratch_bytes() > 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExchangeSite {
    pub value: ValueId,
    pub block: BlockId,
    pub exchange: Exchange,
    /// EXEC at the site; exchange writes ignore it, readers apply it.
    pub exec: ExecMask,
    /// Byte offset of this site's region within one ping-pong slot of one guest wave's scratch.
    pub offset: u32,
    pub bytes: u32,
    pub visit: Visit,
    /// A barrier after the reads (unused under 2-slot ping-pong scratch).
    pub trailing: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExchangePlan {
    /// Physical workgroup size `[size, 1, 1]` (flattening 2D/3D compute groups so `LocalSize.x % 32 == 0`).
    pub physical: [u32; 3],
    /// Parameterized chunk geometry (`N = guest_lanes / host_lanes`).
    pub geometry: ChunkGeometry,
    /// Scratch starts after the guest's LDS.
    pub base: u32,
    /// Bytes of one ping-pong scratch slot per guest wave (`0` when no site uses scratch).
    pub slot_bytes: u32,
    /// Total scratch of the workgroup: 2 ping-pong slots per guest wave, then one private word per invocation.
    pub bytes: u32,
    pub per_wave: u32,
    /// Shared bytes reserved for divergent-branch `WgAny` vote rendezvous (`0`, or one dword per ring slot).
    pub vote_bytes: u32,
    pub sites: Vec<ExchangeSite>,
    /// Multi-wave divergent `If` headers requiring sequential uniform-rendezvous arm execution.
    pub rendezvous: Vec<RendezvousIf>,
    /// Multi-wave divergent `Loop`s requiring per-wave active tracking and a `WgAny` latch vote.
    pub rendezvous_loops: Vec<RendezvousLoop>,
    /// LDS stores whose lanes collide within the one access (sorted): lowered chunk by chunk as elected subgroup waterfalls.
    pub ordered_lds: Vec<ValueId>,
    /// The LDS stores the per-lane walk decided on.
    pub lane_proofs: Vec<LaneProof>,
}

impl ExchangePlan {
    /// Guest Wave64 on two full (pinned) Wave32 subgroups, logical invocation `SubgroupId << 5 | SubgroupLocalInvocationId` = lane `i & 63` of wave `i >> 6`, crossing halves only through scratch (F265).
    pub fn plan(m: &Module, target: &TargetCaps, u: &Uniformity, barriers: &BarrierPlan) -> Result<Self, V2Error> {
        Self::plan_with(m, target, u, barriers, None, FloatContract::Exact)
    }

    /// `plan` starting from `initial`, the caller's unexchanged `Mode::Halves` analysis of `m` (recomputed when `None`).
    pub fn plan_with(
        m: &Module,
        target: &TargetCaps,
        u: &Uniformity,
        barriers: &BarrierPlan,
        initial: Option<&Dependence>,
        float: FloatContract,
    ) -> Result<Self, V2Error> {
        if m.guest != Width::W64 || !matches!(m.stage, HwStage::Cs | HwStage::Ms) {
            return Err(refuse(
                Phase::Wave,
                "split exchange needs a compute-shader Wave64 guest",
            ));
        }
        if target.pin32_stages & (1 << (m.stage as u32)) == 0 || !target.compute.stage_full_subgroups(m.stage) {
            return Err(refuse(Phase::Wave, "split exchange needs full Wave32 subgroups"));
        }
        let complete = || refuse(Phase::Wave, "split exchange needs complete Wave64 groups");
        let logical = m.workgroup_size.ok_or_else(complete)?;
        let size = logical
            .into_iter()
            .try_fold(1u32, u32::checked_mul)
            .filter(|&n| n > 0 && n % 64 == 0)
            .ok_or_else(complete)?;
        if size > target.compute.stage_max_wg_x(m.stage) || size > target.compute.stage_max_invocations(m.stage) {
            return Err(refuse(Phase::Wave, "split exchange exceeds workgroup size limit"));
        }
        let physical = [size, 1, 1];
        let geometry = ChunkGeometry::new(m.guest.lanes(), Width::W32.lanes(), size)
            .ok_or_else(|| refuse(Phase::Wave, "invalid split exchange chunk geometry"))?;
        let mesh_framed_ok = multi_wave_mesh(m) && uniform_exit(m).is_some();
        let is_admitted_gs_alloc = |v: ValueId| {
            mesh_framed_ok && matches!(&m.values[v.index()].op, Op::Io(io) if matches!(io.op, IoOp::GsAllocReq { .. }))
        };
        let mut kinds: FxMap<ValueId, Exchange> = FxMap::default();
        let mut agreed = match initial.filter(|d| d.mode == Mode::Halves) {
            Some(d) => Agreed::Given(d),
            None => Agreed::Owned(Dependence::analyze_with(m, Mode::Halves, &FxSet::default())),
        };
        let at = positions(m);
        let stable = OnceCell::new();
        // Exchanging one origin can expose the next (a waterfall's `Any` only crosses once `readfirstlane` agrees).
        loop {
            let dep = &*agreed;
            let mut lanes = AgreedLanes::new(m, dep, u, &at, &stable);
            let mut grew = false;
            for o in &dep.obstacles {
                let (Site::Value(v), kind) = (o.site, o.kind) else {
                    continue;
                };
                let exchange = match kind {
                    Cross::MaskAsData | Cross::Reduction | Cross::Mbcnt => {
                        let uniform_any = kind == Cross::Reduction
                            && matches!(&m.values[v.index()].op, Op::Mask(MaskOp::Any, a) if a.as_slice().len() == 1 && {
                                let mk = a.as_slice()[0];
                                let ballot_p = |x: ValueId| match &m.values[x.index()].op {
                                    Op::Mask(MaskOp::Ballot, ba) => ba.as_slice().first().copied(),
                                    _ => None,
                                };
                                let p = ballot_p(mk).or_else(|| match &m.values[mk.index()].op {
                                    Op::Mask(MaskOp::And, ma) => match ma.as_slice() {
                                        &[x, y] if matches!(m.values[x.index()].op, Op::EntryExec) => ballot_p(y),
                                        &[x, y] if matches!(m.values[y.index()].op, Op::EntryExec) => ballot_p(x),
                                        _ => None,
                                    },
                                    _ => None,
                                });
                                p.is_some_and(|pred| u.value[pred.index()])
                            });
                        if uniform_any {
                            Exchange::SubgroupAny
                        } else {
                            Exchange::MaskWords
                        }
                    }
                    Cross::ReadFirstLane => {
                        let dwords = m.values[v.index()]
                            .ty
                            .dwords()
                            .ok_or_else(|| refuse(Phase::Wave, "exchanged value has no width"))?;
                        Exchange::FirstLane { dwords: u32::from(dwords) }
                    }
                    Cross::ReadLane => {
                        let dwords = m.values[v.index()]
                            .ty
                            .dwords()
                            .ok_or_else(|| refuse(Phase::Wave, "exchanged value has no width"))?;
                        if lanes.uniform_lane_read(v) {
                            Exchange::LaneScalar { dwords: u32::from(dwords) }
                        } else {
                            Exchange::Lanes { dwords: u32::from(dwords) }
                        }
                    }
                    Cross::Permute => {
                        let dwords = m.values[v.index()]
                            .ty
                            .dwords()
                            .ok_or_else(|| refuse(Phase::Wave, "exchanged value has no width"))?;
                        Exchange::Lanes { dwords: u32::from(dwords) }
                    }
                    Cross::Workgroup if is_admitted_gs_alloc(v) => continue,
                    Cross::Alias | Cross::Control => continue,
                    _ => {
                        return Err(refuse(
                            Phase::Wave,
                            "cross-half operation is not exchangeable",
                        ));
                    }
                };
                grew |= kinds.insert(v, exchange).is_none();
            }
            if !grew {
                break;
            }
            let exchanged: FxSet<ValueId> = kinds.keys().copied().collect();
            agreed = Agreed::Owned(Dependence::analyze_with(m, Mode::Halves, &exchanged));
        }
        let has_any_mask_words = kinds.iter().any(|(&v, &ex)| {
            ex == Exchange::MaskWords && matches!(m.values[v.index()].op, Op::Mask(MaskOp::Any, _))
        });
        if has_any_mask_words {
            let n = m.values.len();
            let (mut ssa_uses, mut uses) = (vec![0u32; n], vec![0u32; n]);
            let mut sole_user: Vec<Option<ValueId>> = vec![None; n];
            for (i, v) in m.values.iter().enumerate() {
                let mut note = |o: ValueId| {
                    if let Some(slot) = ssa_uses.get_mut(o.index()) {
                        *slot = slot.saturating_add(1);
                        uses[o.index()] = uses[o.index()].saturating_add(1);
                        sole_user[o.index()] = Some(ValueId(i as u32));
                    }
                };
                v.op.for_each_operand(&mut note);
                if let Some(g) = v.guard {
                    note(g.0);
                }
            }
            for b in &m.blocks {
                if let Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } = b.terminator
                    && let Some(slot) = uses.get_mut(c.index())
                {
                    *slot = slot.saturating_add(1);
                }
            }
            let branch_only = |v: ValueId| {
                ssa_uses[v.index()] == 0
                    || (uses[v.index()] == 1
                        && sole_user[v.index()].is_some_and(|x| m.values[x.index()].ty == Ty::BOOL && ssa_uses[x.index()] == 0))
            };
            let mut candidates: FxSet<ValueId> = kinds
                .iter()
                .filter(|&(&v, &ex)| {
                    ex == Exchange::MaskWords && matches!(m.values[v.index()].op, Op::Mask(MaskOp::Any, _)) && branch_only(v)
                })
                .map(|(&v, _)| v)
                .collect();
            for _ in 0..4 {
                if candidates.is_empty() {
                    break;
                }
                let tentative: FxSet<ValueId> = kinds.keys().copied().filter(|v| !candidates.contains(v)).collect();
                let recheck = Dependence::analyze_with(m, Mode::Halves, &tentative);
                let pure_set: FxSet<ValueId> = recheck.pure_skip_anys.iter().copied().collect();
                let before = candidates.len();
                candidates.retain(|v| pure_set.contains(v));
                if candidates.len() == before {
                    for v in &candidates {
                        kinds.remove(v);
                    }
                    agreed = Agreed::Owned(recheck);
                    break;
                }
            }
        }
        // A lane index that only became agreed after its own read was classified publishes from the target lane alone.
        let mut lanes = AgreedLanes::new(m, &agreed, u, &at, &stable);
        let complete_w64 = geometry.guest_lanes == 64 && !geometry.has_partial_last_wave();
        for (&v, ex) in kinds.iter_mut() {
            if let Exchange::Lanes { dwords } = *ex
                && lanes.uniform_lane_read(v)
            {
                *ex = Exchange::LaneScalar { dwords };
            } else if matches!(*ex, Exchange::MaskWords | Exchange::SubgroupAny)
                && known_mask_source(m, v, complete_w64, |src| lanes.agreed(src, 16)).is_some()
            {
                *ex = Exchange::KnownMask;
            }
        }
        for &any_id in &agreed.pure_skip_anys {
            let ex = if known_mask_source(m, any_id, complete_w64, |src| lanes.agreed(src, 16)).is_some() {
                Exchange::KnownMask
            } else {
                Exchange::SubgroupAny
            };
            kinds.entry(any_id).or_insert(ex);
        }
        let at_value = |v: ValueId, obligation| {
            V2Error::Refused(Refusal { phase: Phase::Wave, offset: Some(m.values[v.index()].offset), obligation, pass: None })
        };
        if let Some(o) = agreed.obstacles.iter().find(|o| {
            o.kind != Cross::Alias && !matches!(o, super::dependence::Obstacle { site: Site::Value(v), kind: Cross::Workgroup } if is_admitted_gs_alloc(*v))
        }) {
            let obligation = "exchange cannot make the halves agree on wave control";
            return Err(match o.site {
                Site::Value(v) => at_value(v, obligation),
                Site::Branch(b) => match m.blocks[b.0].terminator {
                    Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } => at_value(c, obligation),
                    _ => refuse(Phase::Wave, obligation),
                },
            });
        }
        let mut ordered_lds = Vec::new();
        let is_global_mem = |v: ValueId| {
            matches!(
                &m.values[v.index()].op,
                Op::Mem(x) if x.descriptor.is_some()
                    && matches!(x.space, MemSpace::Buffer | MemSpace::Global | MemSpace::Image | MemSpace::Scalar)
            )
        };
        let shared: Vec<bool> = agreed.varying.iter().map(|&v| !v).collect();
        let mut addresses = LaneAddresses::new(m, logical, &shared);
        let mut facts: Option<VisitFacts> = None;
        let mut lds_pairs: Vec<(ValueId, ValueId)> = Vec::new();
        let mut dev_pairs: Vec<(ValueId, ValueId)> = Vec::new();
        for (a, b) in hazard_pairs_under(m, &agreed.observed, &agreed.reach, Some(&agreed.varying), float) {
            let lds = |v: ValueId| matches!(&m.values[v.index()].op, Op::Mem(x) if x.space == MemSpace::Lds);
            if lds(a) && lds(b) {
                if a == b {
                    // No two lanes of a guest wave share a byte on any visit, so neither half's lanes can race the other's.
                    if addresses.as_mut().is_some_and(|addr| {
                        lds_lanes_private(m, a, addr, facts.get_or_insert_with(|| VisitFacts::new(m)))
                    }) {
                        continue;
                    }
                    // Vulkan orders no two invocations of one access: a plain store is serialized in guest lane order, nothing else is.
                    if !serial_store(m, a) {
                        return Err(at_value(a, "split halves cannot keep lane order within one LDS access"));
                    }
                    ordered_lds.push(a);
                    continue;
                }
                lds_pairs.push((a, b));
                lds_pairs.push((b, a));
            } else if is_global_mem(a) && is_global_mem(b) {
                if a == b {
                    let unordered = matches!(&m.values[a.index()].op, Op::Mem(x) if lanes_unordered_store(x));
                    if !unordered {
                        return Err(at_value(a, "split halves cannot order global memory"));
                    }
                    dev_pairs.push((a, a));
                } else {
                    dev_pairs.push((a, b));
                    dev_pairs.push((b, a));
                }
            } else {
                return Err(at_value(b, "split halves cannot order global memory"));
            }
        }
        ordered_lds.sort_unstable();
        ordered_lds.dedup();
        let mut decided = Vec::new();
        if !ordered_lds.is_empty() {
            let facts = facts.get_or_insert_with(|| VisitFacts::new(m));
            let mut paths = LanePaths::new(m, logical);
            let proofs: Vec<(ValueId, Result<(), LaneRefusal>)> = ordered_lds
                .iter()
                .map(|&x| (x, paths.as_mut().map_err(|e| *e).and_then(|p| p.private(x, facts))))
                .collect();
            decided = lane_proofs(m, WaveModel::SplitExchange, &proofs);
            let plain: FxSet<ValueId> = proofs.iter().filter(|(_, r)| r.is_ok()).map(|&(x, _)| x).collect();
            ordered_lds.retain(|x| !plain.contains(x));
            // A plain store keeps a fence against every access its lanes may still meet.
            if let Ok(paths) = &mut paths {
                lds_pairs.retain(|&(a, b)| !(plain.contains(&a) || plain.contains(&b)) || !paths.keeps_apart(a, b, facts));
            }
        }
        if !lds_pairs.is_empty() {
            let mut reach = FenceReach::with_guest_barriers(m, &barriers.elided);
            for &sid in &ordered_lds {
                if let Some((sb, si)) = at[sid.index()] {
                    reach.add_fence(sb, 2 * si + 2);
                }
            }
            for then in fence_sites(m, &at, reach, lds_pairs) {
                kinds.entry(then).or_insert(Exchange::Fenced);
            }
        }
        for then in fence_sites(m, &at, FenceReach::empty(m), dev_pairs) {
            kinds.entry(then).or_insert(Exchange::Fenced);
        }
        let mut barrier_blocks = FxSet::default();
        for (&value, &exchange) in &kinds {
            let (block, _) = at[value.index()]
                .ok_or_else(|| refuse(Phase::Wave, "exchange site outside any block"))?;
            if exchange.uses_barrier() {
                barrier_blocks.insert(block);
            }
        }
        // The waterfall's elected store must reconverge before the next ballot, as under `LanePairs`.
        if let Some(&store) = ordered_lds.first()
            && !target.profile.maximal_reconvergence()
        {
            return Err(at_value(store, "split halves cannot keep lane order within one LDS access"));
        }
        // Each chunk of an ordered store ends at a workgroup barrier, so its block must be workgroup-uniform or rendezvous.
        for &store in &ordered_lds {
            let (block, _) = at[store.index()].ok_or_else(|| refuse(Phase::Wave, "exchange site outside any block"))?;
            barrier_blocks.insert(block);
        }
        let (rendezvous, rendezvous_loops) = if size > geometry.guest_lanes && barrier_blocks.iter().any(|&b| !u.block[b]) {
            plan_rendezvous(m, u, &barrier_blocks)?
        } else {
            (Vec::new(), Vec::new())
        };
        let base = m.lds_bytes.next_multiple_of(16);
        let mut slot_bytes = 0u32;
        let mut sites = Vec::with_capacity(kinds.len());
        if !kinds.is_empty() {
            let dom = Dominance::forward(m);
            let visits = VisitTable::new(m, Loops::new(m, &dom)?);
            let mut sorted_kinds: Vec<(ValueId, Exchange)> = kinds.into_iter().collect();
            sorted_kinds.sort_unstable_by_key(|&(v, _)| v);
            for (value, exchange) in sorted_kinds {
                let (block, _) = at[value.index()]
                    .ok_or_else(|| refuse(Phase::Wave, "exchange site outside any block"))?;
                let bytes = exchange.scratch_bytes_for(geometry);
                slot_bytes = slot_bytes.max(bytes);
                let exec = m.values[value.index()]
                    .guard
                    .unwrap_or(m.blocks[block].exec);
                let visit = visits.visit(m, block)?;
                sites.push(ExchangeSite {
                    value,
                    block: BlockId(block),
                    exchange,
                    exec,
                    offset: 0,
                    bytes,
                    visit,
                    trailing: false,
                });
            }
        }
        debug_assert!(sites.is_sorted_by_key(|s: &ExchangeSite| s.value), "`site` binary-searches by value");
        let slot_bytes = slot_bytes.next_multiple_of(4);
        let per_wave = geometry
            .per_wave_bytes(slot_bytes)
            .ok_or_else(|| refuse(Phase::Wave, "exchange scratch overflow"))?;
        let vote_bytes = if rendezvous.is_empty() && rendezvous_loops.is_empty() { 0 } else { VOTE_RING_SLOTS * 4 };
        let other = broadcast_bytes(m, barriers).ok_or_else(|| refuse(Phase::Wave, "broadcast slot without a width"))?;
        let mesh_frame = mesh_alloc_frame_bytes(m);
        let stage_shared = target.compute.stage_shared_bytes(m.stage);
        let bytes = geometry
            .total_scratch_bytes(slot_bytes)
            .filter(|&b| {
                base.checked_add(b)
                    .and_then(|end| end.checked_add(vote_bytes))
                    .and_then(|end| end.checked_add(other))
                    .and_then(|end| end.checked_add(mesh_frame))
                    .is_some_and(|end| end <= stage_shared)
            })
            .ok_or_else(|| refuse(Phase::Wave, "exchange scratch exceeds shared memory"))?;
        Ok(Self {
            physical,
            geometry,
            base,
            slot_bytes,
            bytes,
            per_wave,
            vote_bytes,
            sites,
            rendezvous,
            rendezvous_loops,
            ordered_lds,
            lane_proofs: decided,
        })
    }

    /// The site of `value`; sites are in value order.
    pub fn site(&self, value: ValueId) -> Option<&ExchangeSite> {
        self.sites.binary_search_by_key(&value, |s| s.value).ok().map(|i| &self.sites[i])
    }

    pub fn rendezvous_at(&self, header: BlockId) -> Option<&RendezvousIf> {
        self.rendezvous.iter().find(|r| r.header == header)
    }

    pub fn rendezvous_loop_at(&self, header: BlockId) -> Option<&RendezvousLoop> {
        self.rendezvous_loops.iter().find(|r| r.header == header)
    }

    pub fn rendezvous_loop_by_continuing(&self, continuing: BlockId) -> Option<&RendezvousLoop> {
        self.rendezvous_loops.iter().find(|r| r.continuing == continuing)
    }
}
