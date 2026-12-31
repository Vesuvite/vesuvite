use super::{ChunkGeometry, HostModule, SliceOwner};
use crate::HwStage;
use crate::v2::cfg::{BlockId, Terminator};
use crate::v2::contracts::{Phase, V2Error, WaveModel, refuse};
use crate::v2::ir::{
    BARRIER_WORKGROUP_SEMANTICS, FxMap, FxSet, HostOp, HostScope, LaneOp, MemOp, MemSpace, Module,
    Op, ScratchStoreKind, Ty, ValueId, Width,
};
use crate::v2::wave::threads::asks_subgroup;
use crate::v2::opt::post::loop_caps::rendezvous::verify_capped_rendezvous_loop;

fn is_routed_host_op(h: HostOp) -> bool {
    matches!(
        h,
        HostOp::SubgroupAny { .. }
            | HostOp::ScratchStore { .. }
            | HostOp::ScratchLoad { .. }
            | HostOp::WorkgroupBarrier { slot: Some(_), .. }
            | HostOp::WorkgroupBarrier { scope: HostScope::Subgroup | HostScope::Device, .. }
            | HostOp::VoteClear
            | HostOp::VotePublish { .. }
            | HostOp::VoteRead { .. }
            | HostOp::LaneExists { .. }
            | HostOp::PairBallot { .. }
            | HostOp::PairRead { .. }
    )
}

/// An unslotted subgroup barrier, which `Native` hosts carry without any split or pair routing.
fn is_native_handoff(model: WaveModel, h: HostOp) -> bool {
    matches!(model, WaveModel::Native(_))
        && matches!(h, HostOp::WorkgroupBarrier { slot: None, scope: HostScope::Subgroup, .. })
}

fn is_split_barrier_collective(h: HostOp) -> bool {
    matches!(
        h,
        HostOp::ScratchStore { .. }
            | HostOp::ScratchLoad { .. }
            | HostOp::VoteClear
            | HostOp::VotePublish { .. }
            | HostOp::VoteRead { .. }
    )
}

impl HostModule {
    fn verify_scratch(&self) -> Result<(), V2Error> {
        let mut sites: FxMap<u32, (u32, u32)> = FxMap::default();
        for v in &self.module.values {
            let Op::Host(HostOp::ScratchStore { site, slot, kind }) = v.op else { continue };
            let Some(bounds) = self.scratch else {
                return Err(refuse(Phase::Wave, "scratch store without certified scratch"));
            };
            let bytes = scratch_store_bytes(bounds.geometry, kind);
            if bytes == 0 || slot.checked_add(bytes).is_none() {
                return Err(refuse(Phase::Wave, "scratch store outside its slot"));
            }
            if *sites.entry(site).or_insert((slot, bytes)) != (slot, bytes) {
                return Err(refuse(Phase::Wave, "scratch site regions overlap"));
            }
        }
        if let Some(bounds) = self.scratch {
            let total = scratch_slot_bytes(&self.module, bounds.geometry)
                .and_then(|slot| bounds.geometry.total_scratch_bytes(slot));
            if !total.is_some_and(|t| t <= bounds.cap) {
                return Err(refuse(Phase::Wave, "exchange scratch exceeds the certified budget"));
            }
        }
        Ok(())
    }

    fn verify_scratch_epoch(
        &self,
        block: usize,
        sp: usize,
        lp: usize,
        publishes: &[(usize, ValueId, HostScope)],
        verified_epochs: &mut FxSet<(usize, usize)>,
    ) -> Result<(), V2Error> {
        let unmatched = || refuse(Phase::Wave, "scratch load without matching workgroup barrier");
        let idx = publishes.partition_point(|&(p, _, _)| p <= sp);
        let Some(&(bp, rep, HostScope::Workgroup)) = publishes.get(idx).filter(|&&(p, _, _)| p < lp) else {
            return Err(unmatched());
        };
        let insts = &self.module.blocks[block].instructions;
        let bounds = self.scratch.ok_or_else(|| refuse(Phase::Wave, "scratch store without certified scratch"))?;
        if verified_epochs.insert((block, bp)) {
            let epoch_start = if idx == 0 { 0 } else { publishes[idx - 1].0 + 1 };
            let rep_in_epoch = insts[epoch_start..bp].contains(&rep)
                && matches!(self.module.values[rep.index()].op, Op::Host(HostOp::ScratchStore { .. }));
            if !rep_in_epoch {
                return Err(unmatched());
            }
            let mut regions: Vec<(u32, u32)> = Vec::new();
            for &id in &insts[epoch_start..bp] {
                let Op::Host(HostOp::ScratchStore { slot, kind, .. }) = self.module.values[id.index()].op else {
                    continue;
                };
                let end = slot.saturating_add(scratch_store_bytes(bounds.geometry, kind));
                if regions.iter().any(|&(s, e)| slot < e && s < end) {
                    return Err(refuse(Phase::Wave, "scratch site regions overlap"));
                }
                regions.push((slot, end));
            }
        }
        if publishes.get(idx + 1).is_some_and(|&(p2, _, _)| p2 < lp) {
            return Err(refuse(Phase::Wave, "scratch load after its publish epoch retired"));
        }
        Ok(())
    }

    pub fn verify(&self) -> Result<(), V2Error> {
        self.module.verify()?;
        self.module.refuse_survivors()?;
        self.verify_host_only()
    }

    pub(in crate::v2) fn verify_host_only(&self) -> Result<(), V2Error> {
        let width_ok = match self.model {
            WaveModel::Native(w) => self.width == w && self.module.guest == w,
            WaveModel::WidthIndependent => true,
            WaveModel::IndependentHalves
            | WaveModel::LanePairs
            | WaveModel::SplitExchange
            | WaveModel::LowHalfLaunched
            | WaveModel::Threads => {
                self.module.guest == Width::W64 && self.width == Width::W32
            }
        };
        if !width_ok {
            return Err(refuse(Phase::Wave, "host module width disagrees with wave model"));
        }
        let expected_chunks = if self.model == WaveModel::SplitExchange {
            self.module.guest.lanes() / self.width.lanes()
        } else {
            1
        };
        if !matches!(self.chunks, 1 | 2 | 4 | 8) || self.chunks != expected_chunks {
            return Err(refuse(Phase::Wave, "host module chunk count disagrees with widths"));
        }
        let compute = matches!(self.module.stage, HwStage::Cs | HwStage::Ms);
        let physical_ok = match self.physical {
            Some(dims) if compute => dims
                .into_iter()
                .try_fold(1u32, u32::checked_mul)
                .is_some_and(|n| n > 0),
            None if !compute => true,
            _ => false,
        };
        if !physical_ok {
            return Err(refuse(Phase::Wave, "host module physical launch shape"));
        }
        let has_rendezvous = !self.lowered_rendezvous.is_empty()
            || !self.lowered_rendezvous_loops.is_empty();
        let has_lane_pairs = !self.half_origin.is_empty()
            || !self.high_twin.is_empty()
            || !self.lowered_serial_stores.is_empty()
            || !self.lowered_serial_atomics.is_empty();
        if self.model == WaveModel::Threads
            && (!compute || self.module.values.iter().any(|v| matches!(v.op, Op::Host(h) if asks_subgroup(h))))
        {
            return Err(refuse(Phase::Wave, "subgroup operation in a thread module"));
        }
        self.verify_scratch()?;
        self.verify_mem_meta()?;
        self.verify_push_plan()?;
        self.verify_fp_canonical()?;
        self.verify_guards()?;
        self.verify_leader_broadcasts()?;
        self.verify_single_owner()?;
        if self.lowering_meta.lanes_sealed
            && self.module.values.iter().any(|v| {
                matches!(
                    v.op,
                    Op::Lane(
                        LaneOp::Bpermute
                            | LaneOp::Dpp { .. }
                            | LaneOp::Swizzle(_)
                            | LaneOp::Permlane16 { .. },
                        _
                    )
                )
            })
        {
            return Err(refuse(Phase::Wave, "unsealed lane fetch op survived lane sealing"));
        }
        if !self.module.has_host_ops() && !has_rendezvous && !has_lane_pairs {
            return Ok(());
        }
        let routed = self.module.values.iter().any(|v| matches!(v.op, Op::Host(h) if is_routed_host_op(h) && !is_native_handoff(self.model, h)));
        if (routed || has_rendezvous || has_lane_pairs) && !matches!(self.model, WaveModel::SplitExchange | WaveModel::LanePairs) {
            return Err(refuse(Phase::Wave, "host op outside split exchange"));
        }
        if has_rendezvous && self.model != WaveModel::SplitExchange {
            return Err(refuse(Phase::Wave, "rendezvous metadata outside split exchange"));
        }
        let one_barrier = self.vote_one_barrier();
        if self.vote_modes().any(|b| b != one_barrier) {
            return Err(refuse(Phase::Wave, "rendezvous votes mix barrier schemes"));
        }
        let per_wave = self.vote_per_wave();
        if self.vote_per_wave_modes().any(|b| b != per_wave) {
            return Err(refuse(Phase::Wave, "rendezvous votes mix vote encodings"));
        }
        if per_wave && self.scratch.is_some_and(|s| s.geometry.guest_waves() > 4) {
            return Err(refuse(Phase::Wave, "per-wave vote exceeds 4 guest waves"));
        }
        if has_lane_pairs && self.model != WaveModel::LanePairs {
            return Err(refuse(Phase::Wave, "lane pairs metadata outside lane pairs"));
        }
        let mut at: Vec<Option<(usize, usize)>> = vec![None; self.module.values.len()];
        let is_split = self.model == WaveModel::SplitExchange;
        let mut wg_barriers: Vec<Vec<usize>> = if is_split { vec![Vec::new(); self.module.blocks.len()] } else { Vec::new() };
        let mut publish_barriers: Vec<Vec<(usize, ValueId, HostScope)>> = if is_split { vec![Vec::new(); self.module.blocks.len()] } else { Vec::new() };
        for (bi, b) in self.module.blocks.iter().enumerate() {
            for (pi, &id) in b.instructions.iter().enumerate() {
                at[id.index()] = Some((bi, pi));
                if is_split
                    && let Op::Host(HostOp::WorkgroupBarrier { slot, scope, semantics, .. }) = self.module.values[id.index()].op
                {
                    if scope == HostScope::Workgroup && semantics & BARRIER_WORKGROUP_SEMANTICS == BARRIER_WORKGROUP_SEMANTICS {
                        wg_barriers[bi].push(pi);
                    }
                    if let Some(rep) = slot {
                        publish_barriers[bi].push((pi, rep, scope));
                    }
                }
            }
        }
        let has_wg_barrier_between = |block: usize, start: usize, end: usize| {
            if start >= end {
                return false;
            }
            let list = &wg_barriers[block];
            let idx = list.partition_point(|&p| p <= start);
            idx < list.len() && list[idx] < end
        };
        let mut verified_epochs: FxSet<(usize, usize)> = FxSet::default();
        for (vi, v) in self.module.values.iter().enumerate() {
            let Op::Host(host) = v.op else { continue };
            let subgroup_barrier = matches!(host, HostOp::WorkgroupBarrier { scope: HostScope::Subgroup, .. });
            if !self.converges && (subgroup_barrier || v.op.traits().collective && !is_split_barrier_collective(host)) {
                let msg = if matches!(host, HostOp::Shuffle { .. }) {
                    "shuffle without a certified reconvergence mode"
                } else {
                    "collective host op without a certified reconvergence mode"
                };
                return Err(refuse(Phase::Wave, msg));
            }
            match host {
                HostOp::SubgroupAny { exec } => {
                    if self.model != WaveModel::SplitExchange {
                        return Err(refuse(Phase::Wave, "host op outside split exchange"));
                    }
                    let ok = v.ty == Ty::BOOL
                        && self.module.values.get(exec.index()).is_some_and(|m| m.ty == Ty::Mask);
                    if !ok {
                        return Err(refuse(Phase::Wave, "malformed host op"));
                    }
                }
                HostOp::SubgroupAnyBool { .. }
                | HostOp::SubgroupBallot { .. }
                | HostOp::Elect
                | HostOp::BallotFindLsb { .. }
                | HostOp::BallotFindMsb { .. }
                | HostOp::SubgroupBroadcast { .. }
                | HostOp::SubgroupBroadcastFirst { .. }
                | HostOp::SubgroupLocalId
                | HostOp::LaneZero
                | HostOp::BoolLogic { .. }
                | HostOp::SamplerHeapSlot { .. }
                | HostOp::BufferLen { .. }
                | HostOp::BindHandle { .. }
                | HostOp::ImageExtent { .. }
                | HostOp::ImageLevels { .. }
                | HostOp::LeaderBroadcastStore { .. }
                | HostOp::LeaderBroadcastLoad { .. }
                | HostOp::LoopReport { .. }
                | HostOp::LaneFetch { .. }
                | HostOp::RecordCount { .. }
                | HostOp::SlotDesc { .. }
                | HostOp::PushWord { .. }
                | HostOp::HostBlockAddress { .. }
                | HostOp::TableWord { .. }
                | HostOp::HeapWord { .. } => {}
                HostOp::Ftz32 { .. }
                | HostOp::FpSignMod { .. }
                | HostOp::Clamp01 { .. }
                | HostOp::FpHelper { .. }
                | HostOp::Dot2Helper { .. } => {
                    self.verify_fp_host_op(v.ty, host)?;
                }
                HostOp::SubgroupIAdd { .. } | HostOp::SubgroupReduce { .. } => {}
                HostOp::LogicalIndex { half } | HostOp::GuestLaneId { half } | HostOp::LaneBit { half, .. } => {
                    let ok = if self.model == WaveModel::LanePairs { half < 2 } else { half == 0 };
                    if !ok {
                        return Err(refuse(Phase::Wave, "malformed host op"));
                    }
                }
                HostOp::Shuffle { value, lane, .. } => {
                    let lanes = u64::from(self.width.lanes());
                    if matches!(self.module.values.get(lane.index()).map(|l| &l.op), Some(&Op::Bits(k)) if k >= lanes) {
                        return Err(refuse(Phase::Wave, "shuffle lane outside the host subgroup"));
                    }
                    if self.model == WaveModel::LanePairs {
                        let own = |x: ValueId| self.half_origin.get(x.index()).map(|o| o.owner);
                        let lane_ok = matches!(own(lane), Some(SliceOwner::Shared)) || own(lane) == own(ValueId(vi as u32));
                        if own(value) != own(ValueId(vi as u32)) || !lane_ok {
                            return Err(refuse(Phase::Wave, "lane pairs shuffle crosses slices"));
                        }
                    }
                }
                HostOp::LaneExists { half } => {
                    if self.model != WaveModel::LanePairs || half >= 2 {
                        return Err(refuse(Phase::Wave, "malformed host op"));
                    }
                }
                HostOp::PairBallot { .. } | HostOp::PairRead { .. } => {
                    if self.model != WaveModel::LanePairs {
                        return Err(refuse(Phase::Wave, "malformed host op"));
                    }
                }
                HostOp::ScratchStore { .. } | HostOp::VoteClear => {
                    if self.model != WaveModel::SplitExchange {
                        return Err(refuse(Phase::Wave, "host op outside split exchange"));
                    }
                }
                HostOp::WorkgroupBarrier { slot, scope, .. } => {
                    let ok = match self.model {
                        WaveModel::SplitExchange => compute && (slot.is_none() || scope != HostScope::Subgroup),
                        WaveModel::LanePairs => {
                            compute && slot.is_none() && matches!(scope, HostScope::Subgroup | HostScope::Workgroup)
                        }
                        WaveModel::Native(_)
                        | WaveModel::WidthIndependent
                        | WaveModel::IndependentHalves
                        | WaveModel::LowHalfLaunched
                        | WaveModel::Threads => {
                            compute
                                && slot.is_none()
                                && (scope == HostScope::Workgroup || is_native_handoff(self.model, host))
                        }
                    };
                    if !ok {
                        return Err(refuse(Phase::Wave, "malformed host op"));
                    }
                }
                HostOp::ScratchLoad { slot, .. } => {
                    if self.model != WaveModel::SplitExchange {
                        return Err(refuse(Phase::Wave, "host op outside split exchange"));
                    }
                    let (Some((lb, lp)), Some((sb, sp))) = (at[vi], at[slot.index()]) else {
                        return Err(refuse(Phase::Wave, "malformed host op"));
                    };
                    if lb != sb || sp >= lp {
                        return Err(refuse(Phase::Wave, "scratch load without matching workgroup barrier"));
                    }
                    self.verify_scratch_epoch(lb, sp, lp, &publish_barriers[lb], &mut verified_epochs)?;
                }
                HostOp::VotePublish { clear, .. } => {
                    if self.model != WaveModel::SplitExchange {
                        return Err(refuse(Phase::Wave, "host op outside split exchange"));
                    }
                    let (Some((pb, pp)), Some((cb, cp))) = (at[vi], at[clear.index()]) else {
                        return Err(refuse(Phase::Wave, "malformed host op"));
                    };
                    let ordered = if one_barrier { cp < pp } else { has_wg_barrier_between(pb, cp, pp) };
                    if pb != cb || !ordered {
                        return Err(refuse(Phase::Wave, "vote publish without workgroup barrier after clear"));
                    }
                }
                HostOp::VoteRead { clear, publish } => {
                    if self.model != WaveModel::SplitExchange {
                        return Err(refuse(Phase::Wave, "host op outside split exchange"));
                    }
                    let (Some((rb, rp)), Some((pb, pp)), Some((cb, cp))) =
                        (at[vi], at[publish.index()], at[clear.index()])
                    else {
                        return Err(refuse(Phase::Wave, "malformed host op"));
                    };
                    if rb != pb || rb != cb || cp >= pp || !has_wg_barrier_between(rb, pp, rp) {
                        return Err(refuse(Phase::Wave, "vote read without workgroup barrier after publish"));
                    }
                }
            }
        }
        if has_lane_pairs {
            if self.half_origin.len() != self.module.values.len() {
                return Err(refuse(Phase::Wave, "lane pairs half_origin table length mismatch"));
            }
            for (vi, origin) in self.half_origin.iter().copied().enumerate() {
                if let SliceOwner::Slice(k) = origin.owner {
                    if k >= 2 {
                        return Err(refuse(Phase::Wave, "lane pairs slice owner out of range"));
                    }
                    let mut cross_slice = false;
                    self.module.values[vi].op.for_each_operand(|u| {
                        if self.module.values.get(u.index()).is_some_and(|v| v.ty == Ty::Effect) {
                            return;
                        }
                        if let Some(uo) = self.half_origin.get(u.index())
                            && let SliceOwner::Slice(uk) = uo.owner
                            && uk != k
                        {
                            cross_slice = true;
                        }
                    });
                    if cross_slice {
                        return Err(refuse(Phase::Wave, "lane pairs value reads opposite slice operand"));
                    }
                }
            }
            for (&lo, &hi) in &self.high_twin {
                let (Some(lo_o), Some(hi_o)) = (self.half_origin.get(lo.index()), self.half_origin.get(hi.index())) else {
                    return Err(refuse(Phase::Wave, "lane pairs high_twin out of bounds"));
                };
                if lo_o.owner != SliceOwner::Slice(0)
                    || hi_o.owner != SliceOwner::Slice(1)
                    || lo_o.guest != hi_o.guest
                {
                    return Err(refuse(Phase::Wave, "lane pairs high_twin origin mismatch"));
                }
            }
            let is_sub_barrier = |id: ValueId, blk: BlockId| {
                at.get(id.index()).copied().flatten().is_some_and(|(b, _)| b == blk.0)
                    && matches!(
                        self.module.values.get(id.index()).map(|v| &v.op),
                        Some(Op::Host(HostOp::WorkgroupBarrier {
                            scope: HostScope::Subgroup,
                            slot: None,
                            semantics,
                            ..
                        })) if *semantics & BARRIER_WORKGROUP_SEMANTICS == BARRIER_WORKGROUP_SEMANTICS
                    )
            };
            let effects = |b: BlockId| self.module.blocks[b.0].instructions.iter().copied().filter(|v| self.module.values[v.index()].ty == Ty::Effect);
            // `pre` ends its effects with the entry barrier and `merge` starts its own with the exit barrier, so no access slips past either.
            let handoff = |entry: ValueId, exit: ValueId, pre: BlockId, merge: BlockId| {
                is_sub_barrier(entry, pre)
                    && is_sub_barrier(exit, merge)
                    && effects(pre).last() == Some(entry)
                    && effects(merge).find(|v| !matches!(self.module.values[v.index()].op, Op::Phi(_))) == Some(exit)
            };
            for s in &self.lowered_serial_stores {
                if s.guest_stores.is_empty() || s.guest_stores.len() != s.host_stores.len() {
                    return Err(refuse(Phase::Wave, "malformed lowered serial store"));
                }
                if s.pre.0 >= self.module.blocks.len()
                    || s.elected.0 >= self.module.blocks.len()
                    || s.joined.0 >= self.module.blocks.len()
                    || s.merge.0 >= self.module.blocks.len()
                {
                    return Err(refuse(Phase::Wave, "lowered serial store block out of bounds"));
                }
                if !handoff(s.entry_barrier, s.exit_barrier, s.pre, s.merge) {
                    return Err(refuse(Phase::Wave, "lowered serial store missing subgroup handoff barrier"));
                }
                for &hs in &s.host_stores {
                    let ok_store = at.get(hs.index()).copied().flatten().is_some_and(|(b, _)| b == s.elected.0)
                        && matches!(
                            self.module.values.get(hs.index()).map(|v| &v.op),
                            Some(Op::Mem(a)) if a.space == MemSpace::Lds && a.op == MemOp::Store
                        );
                    if !ok_store {
                        return Err(refuse(Phase::Wave, "lowered serial store outside elected block"));
                    }
                }
                let src_ok = matches!(
                    self.module.values.get(s.source_lane.index()).map(|v| &v.op),
                    Some(Op::Host(HostOp::BallotFindMsb { .. }))
                );
                if !src_ok {
                    return Err(refuse(Phase::Wave, "lowered serial store missing BallotFindMsb source"));
                }
                if s.uniform {
                    let term_ok = matches!(
                        self.module.blocks[s.pre.0].terminator,
                        Terminator::If { condition, yes, no }
                            if condition == s.elect_pred && yes.to == s.elected && no.to == s.merge
                    );
                    if !term_ok {
                        return Err(refuse(Phase::Wave, "malformed lowered uniform serial store"));
                    }
                } else {
                    let (Some(hdr), Some(body), Some(cont), Some(_)) = (s.header, s.body, s.continuing, s.hits) else {
                        return Err(refuse(Phase::Wave, "malformed lowered serial store loop"));
                    };
                    if hdr.0 >= self.module.blocks.len()
                        || body.0 >= self.module.blocks.len()
                        || cont.0 >= self.module.blocks.len()
                    {
                        return Err(refuse(Phase::Wave, "lowered serial store block out of bounds"));
                    }
                    let pre_ok = matches!(
                        self.module.blocks[s.pre.0].terminator,
                        Terminator::Jump(e) if e.to == hdr
                    );
                    let hdr_ok = matches!(
                        self.module.blocks[hdr.0].terminator,
                        Terminator::If { yes, no, .. } if yes.to == body && no.to == s.merge
                    );
                    let body_ok = matches!(
                        self.module.blocks[body.0].terminator,
                        Terminator::If { condition, yes, no }
                            if condition == s.elect_pred && yes.to == s.elected && no.to == s.joined
                    );
                    let cont_ok = matches!(
                        self.module.blocks[cont.0].terminator,
                        Terminator::Continue(e) if e.to == hdr
                    );
                    let elect_ok = matches!(
                        self.module.values.get(s.elect_pred.index()).map(|v| &v.op),
                        Some(Op::Host(HostOp::Elect))
                    );
                    if !pre_ok || !hdr_ok || !body_ok || !cont_ok || !elect_ok {
                        return Err(refuse(Phase::Wave, "malformed lowered serial store loop"));
                    }
                }
            }
            for sa in &self.lowered_serial_atomics {
                let blocks_ok = [sa.pre, sa.header, sa.body, sa.elected, sa.joined, sa.continuing, sa.merge]
                    .iter()
                    .all(|b| b.0 < self.module.blocks.len());
                if !blocks_ok {
                    return Err(refuse(Phase::Wave, "lowered serial atomic block out of bounds"));
                }
                if !handoff(sa.entry_barrier, sa.exit_barrier, sa.pre, sa.merge) {
                    return Err(refuse(Phase::Wave, "lowered serial atomic missing subgroup handoff barrier"));
                }
                let atomic_ok = at.get(sa.host_atomic.index()).copied().flatten().is_some_and(|(b, _)| b == sa.elected.0)
                    && matches!(
                        self.module.values.get(sa.host_atomic.index()).map(|v| &v.op),
                        Some(Op::Mem(a)) if a.space == MemSpace::Lds && matches!(a.op, MemOp::Atomic { returns: true, .. })
                    );
                let pre_ok = matches!(self.module.blocks[sa.pre.0].terminator, Terminator::Jump(e) if e.to == sa.header);
                let hdr_ok = matches!(
                    self.module.blocks[sa.header.0].terminator,
                    Terminator::If { yes, no, .. } if yes.to == sa.body && no.to == sa.merge
                );
                let body_ok = matches!(
                    self.module.blocks[sa.body.0].terminator,
                    Terminator::If { condition, yes, no }
                        if condition == sa.elect_pred && yes.to == sa.elected && no.to == sa.joined
                );
                let cont_ok = matches!(self.module.blocks[sa.continuing.0].terminator, Terminator::Continue(e) if e.to == sa.header);
                let elect_ok = matches!(
                    self.module.values.get(sa.elect_pred.index()).map(|v| &v.op),
                    Some(Op::Host(HostOp::Elect))
                );
                let bcast_ok = matches!(
                    self.module.values.get(sa.broadcast_old.index()).map(|v| &v.op),
                    Some(Op::Host(HostOp::SubgroupBroadcastFirst { .. }))
                );
                let low_ok = matches!(
                    self.module.values.get(sa.low_pred.index()).map(|v| &v.op),
                    Some(Op::Host(HostOp::SubgroupAnyBool { .. }))
                );
                let served_ok = matches!(
                    self.module.values.get(sa.served_lane.index()).map(|v| &v.op),
                    Some(Op::Host(HostOp::BallotFindLsb { .. }))
                );
                if !atomic_ok || !pre_ok || !hdr_ok || !body_ok || !cont_ok || !elect_ok || !bcast_ok || !low_ok || !served_ok {
                    return Err(refuse(Phase::Wave, "malformed lowered serial atomic loop"));
                }
            }
        }
        if has_rendezvous {
            for r in &self.lowered_rendezvous {
                if r.header.0 >= self.module.blocks.len() || r.merge.0 >= self.module.blocks.len() {
                    return Err(refuse(Phase::Wave, "lowered rendezvous block out of bounds"));
                }
                if let Some(ay) = r.after_yes {
                    let hdr_ok = matches!(
                        self.module.blocks[r.header.0].terminator,
                        Terminator::If { no, .. } if no.to == ay
                    );
                    let ay_ok = ay.0 < self.module.blocks.len()
                        && matches!(
                            self.module.blocks[ay.0].terminator,
                            Terminator::If { no, .. } if no.to == r.merge
                        );
                    if !hdr_ok || !ay_ok {
                        return Err(refuse(Phase::Wave, "malformed lowered rendezvous bridge"));
                    }
                }
            }
            for rl in &self.lowered_rendezvous_loops {
                if rl.header.0 >= self.module.blocks.len()
                    || rl.continuing.0 >= self.module.blocks.len()
                    || rl.merge.0 >= self.module.blocks.len()
                {
                    return Err(refuse(Phase::Wave, "lowered rendezvous loop block out of bounds"));
                }
                let cont_ok = matches!(
                    self.module.blocks[rl.continuing.0].terminator,
                    Terminator::If { yes, no, .. } if yes.to == rl.header && no.to == rl.merge
                );
                let any_raw_break = rl.blocks.iter().any(|b| {
                    matches!(
                        self.module.blocks[b.0].terminator,
                        Terminator::Break(e) if e.to == rl.merge
                    )
                });
                if !cont_ok || any_raw_break {
                    return Err(refuse(Phase::Wave, "malformed lowered rendezvous loop"));
                }
                verify_capped_rendezvous_loop(self, rl)?;
            }
        }
        Ok(())
    }
}

pub(in crate::v2) fn verify_chunk_geometry(geom: ChunkGeometry) -> Result<(), V2Error> {
    let recomputed = ChunkGeometry::new(geom.guest_lanes, geom.host_lanes, geom.workgroup_invocations)
        .ok_or_else(|| refuse(Phase::Wave, "invalid split chunk geometry"))?;
    if recomputed != geom {
        return Err(refuse(Phase::Wave, "inconsistent split chunk geometry"));
    }
    let last_wave = geom.guest_waves() - 1;
    let total_chunks: u32 = (0..geom.guest_waves()).map(|w| geom.participating_chunks(w)).sum();
    if total_chunks != geom.total_host_subgroups() {
        return Err(refuse(Phase::Wave, "chunk participation sum disagrees with host subgroups"));
    }
    if geom.participating_chunks(last_wave) == 0 || geom.participating_chunks(last_wave) > geom.chunks {
        return Err(refuse(Phase::Wave, "last guest wave chunk participation out of range"));
    }
    Ok(())
}

pub(in crate::v2) fn scratch_store_bytes(geometry: ChunkGeometry, kind: ScratchStoreKind) -> u32 {
    geometry.scratch_store_bytes(kind)
}

pub(in crate::v2) fn scratch_slot_bytes(m: &Module, geometry: ChunkGeometry) -> Option<u32> {
    m.values
        .iter()
        .filter_map(|v| match v.op {
            Op::Host(HostOp::ScratchStore { slot, kind, .. }) => Some(slot.checked_add(scratch_store_bytes(geometry, kind))),
            _ => None,
        })
        .try_fold(0u32, |max, end| end.map(|e| max.max(e)))
        .and_then(|b| b.checked_next_multiple_of(4))
}
