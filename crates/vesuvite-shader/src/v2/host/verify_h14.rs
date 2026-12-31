use super::{HostModule, SliceOwner};
use crate::HwStage;
use crate::v2::cfg::{BlockId, Dominance, EdgeId, Terminator};
use crate::v2::contracts::{Phase, V2Error, WaveModel, refuse};
use crate::v2::ir::{
    BARRIER_WORKGROUP_SEMANTICS, CmpOp, EffectId, ExecMask, FxMap, FxSet, HostOp, HostScope, IntOp,
    IoOp, MaskOp, Module, Op, SysValue, Ty, ValueId,
};
use crate::v2::schedule::data_export;

impl HostModule {
    pub(super) fn verify_leader_broadcasts(&self) -> Result<(), V2Error> {
        let m = &self.module;
        let has_bcast = m.values.iter().any(|v| {
            matches!(
                v.op,
                Op::Host(HostOp::LeaderBroadcastStore { .. } | HostOp::LeaderBroadcastLoad { .. })
            )
        });
        if !has_bcast {
            return Ok(());
        }
        let compute = matches!(m.stage, HwStage::Cs | HwStage::Ms);
        let mut at: Vec<Option<(usize, usize)>> = vec![None; m.values.len()];
        for (bi, b) in m.blocks.iter().enumerate() {
            for (pi, &id) in b.instructions.iter().enumerate() {
                if let Some(slot) = at.get_mut(id.index()) {
                    *slot = Some((bi, pi));
                }
            }
        }
        let dom = Dominance::forward(m);
        let missing_store = || refuse(Phase::Wave, "leader broadcast load without matching store");
        let missing_barrier =
            || refuse(Phase::Wave, "leader broadcast load without intervening workgroup barrier");
        let mut store_ty: FxMap<u32, Ty> = FxMap::default();
        for (vi, v) in m.values.iter().enumerate() {
            let Op::Host(HostOp::LeaderBroadcastStore { slot, value, .. }) = v.op else { continue };
            if !compute {
                return Err(refuse(Phase::Wave, "leader broadcast outside compute/mesh stage"));
            }
            if at[vi].is_none() {
                return Err(refuse(Phase::Wave, "unplaced leader broadcast op"));
            }
            let Some(ty) = m.values.get(value.index()).map(|sv| sv.ty) else {
                return Err(refuse(Phase::Wave, "malformed host op"));
            };
            if let Some(&prev) = store_ty.get(&slot) && prev != ty {
                return Err(refuse(Phase::Wave, "leader broadcast slot type mismatch"));
            }
            store_ty.insert(slot, ty);
        }
        for (vi, v) in m.values.iter().enumerate() {
            let Op::Host(HostOp::LeaderBroadcastLoad { after, slot }) = v.op else { continue };
            if !compute {
                return Err(refuse(Phase::Wave, "leader broadcast outside compute/mesh stage"));
            }
            let Some((lb, lp)) = at[vi] else {
                return Err(refuse(Phase::Wave, "unplaced leader broadcast op"));
            };
            let Some(&want) = store_ty.get(&slot) else {
                return Err(missing_store());
            };
            if v.ty != want {
                return Err(refuse(Phase::Wave, "leader broadcast slot type mismatch"));
            }
            let mut work = vec![(after.0, false)];
            let mut visited: FxSet<(ValueId, bool)> = FxSet::default();
            let mut found_guarded_store = false;
            while let Some((cur, seen_barrier)) = work.pop() {
                if !visited.insert((cur, seen_barrier)) {
                    continue;
                }
                let Some(cv) = m.values.get(cur.index()).filter(|v| v.ty == Ty::Effect) else {
                    return Err(missing_store());
                };
                match &cv.op {
                    Op::EntryEffect | Op::Host(HostOp::LeaderBroadcastStore { .. })
                        if !seen_barrier =>
                    {
                        return Err(missing_barrier());
                    }
                    Op::Host(HostOp::LeaderBroadcastStore { slot: s, .. }) if *s == slot => {
                        found_guarded_store = true;
                    }
                    Op::Phi(arms) if !arms.is_empty() => {
                        if seen_barrier
                            && let Some((merge, _)) = at[cur.index()]
                            && let [a, b] = arms.as_slice()
                            && (leader_diamond_covers(m, &at, &dom, merge, *a, *b, slot)
                                || leader_diamond_covers(m, &at, &dom, merge, *b, *a, slot))
                        {
                            found_guarded_store = true;
                            continue;
                        }
                        for &(_, arm) in arms {
                            work.push((arm, seen_barrier));
                        }
                    }
                    Op::Host(HostOp::WorkgroupBarrier { after: next_after, scope, semantics, .. }) => {
                        let qualifies = *scope == HostScope::Workgroup
                            && *semantics & BARRIER_WORKGROUP_SEMANTICS == BARRIER_WORKGROUP_SEMANTICS
                            && at.get(cur.index()).copied().flatten().is_some_and(|(bb, bp)| {
                                if bb == lb {
                                    bp < lp
                                } else {
                                    dom.reachable(lb) && dom.dominates(bb, lb)
                                }
                            });
                        work.push((next_after.0, seen_barrier || qualifies));
                    }
                    other => {
                        let Some(EffectId(next)) = other.traits().effect else {
                            return Err(missing_store());
                        };
                        work.push((next, seen_barrier));
                    }
                }
            }
            if !found_guarded_store {
                return Err(missing_store());
            }
        }
        Ok(())
    }

    pub(super) fn verify_single_owner(&self) -> Result<(), V2Error> {
        if !self.lowering_meta.single_owner_values {
            return Ok(());
        }
        let m = &self.module;
        let paired = self.model == WaveModel::LanePairs;
        let compute = matches!(m.stage, HwStage::Cs | HwStage::Ms);
        for (i, v) in m.values.iter().enumerate() {
            let id = ValueId(i as u32);
            match &v.op {
                Op::Mask(MaskOp::LaneBit, _) if paired || self.lowering_meta.predicates_lowered => {
                    return Err(refuse(Phase::Wave, "unlowered MaskOp::LaneBit after single-owner lowering"));
                }
                Op::Host(HostOp::LaneExists { .. }) if paired => {
                    return Err(refuse(Phase::Wave, "unlowered LaneExists after single-owner lowering"));
                }
                Op::Host(HostOp::PairBallot { .. }) if paired => {
                    return Err(refuse(Phase::Wave, "unlowered PairBallot after single-owner lowering"));
                }
                Op::Mask(MaskOp::Launch, _) if paired => {
                    return Err(refuse(Phase::Wave, "unlowered MaskOp::Launch after single-owner lowering"));
                }
                Op::Mask(MaskOp::Ballot, _) if paired => {
                    return Err(refuse(Phase::Wave, "unlowered MaskOp::Ballot under LanePairs"));
                }
                Op::Sys(SysValue::LocalId(_) | SysValue::WaveInGroup | SysValue::GroupInfo)
                    if compute && paired =>
                {
                    return Err(refuse(Phase::Wave, "unlowered group-relative SysValue after single-owner lowering"));
                }
                Op::Loaded(EffectId(eff)) if paired => {
                    if let Some(&hi) = self.high_twin.get(&id)
                        && matches!(
                            m.values.get(hi.index()).map(|hv| &hv.op),
                            Some(Op::Loaded(EffectId(eff_hi))) if eff_hi == eff
                        )
                    {
                        return Err(refuse(Phase::Wave, "unlowered dual-half loaded twin after single-owner lowering"));
                    }
                }
                _ => {}
            }
        }
        if paired && m.stage == HwStage::Ms {
            self.verify_mesh_exports()?;
        } else if m
            .values
            .iter()
            .any(|v| matches!(&v.op, Op::Io(io) if matches!(io.op, IoOp::Export { slot: Some(_), .. })))
        {
            return Err(refuse(Phase::Wave, "mesh export slot outside lane pairs mesh stage"));
        }
        Ok(())
    }

    fn verify_mesh_exports(&self) -> Result<(), V2Error> {
        let m = &self.module;
        let entry_exec = m
            .blocks
            .get(m.entry.0)
            .and_then(|b| {
                b.instructions
                    .iter()
                    .copied()
                    .find(|&id| m.values.get(id.index()).is_some_and(|v| matches!(v.op, Op::EntryExec)))
            })
            .ok_or_else(|| refuse(Phase::Wave, "lane pairs missing EntryExec"))?;
        let dom = Dominance::forward(m);
        let mut val_block: Vec<Option<BlockId>> = vec![None; m.values.len()];
        for (bi, b) in m.blocks.iter().enumerate() {
            for &id in &b.instructions {
                if let Some(slot) = val_block.get_mut(id.index()) {
                    *slot = Some(BlockId(bi));
                }
            }
        }
        for (i, v) in m.values.iter().enumerate() {
            let Op::Io(io) = &v.op else { continue };
            let IoOp::Export { slot, .. } = &io.op else { continue };
            if !data_export(&io.op) {
                if slot.is_some() {
                    return Err(refuse(Phase::Wave, "non-data mesh export carries slot"));
                }
                continue;
            }
            let id = ValueId(i as u32);
            let Some(SliceOwner::Slice(half)) = self.origin_of(id).map(|o| o.owner) else {
                return Err(refuse(Phase::Wave, "mesh export must carry SliceOwner::Slice(half)"));
            };
            if half >= 2 || io.lanes != ExecMask(entry_exec) {
                return Err(refuse(Phase::Wave, "mesh export invalid half or lanes"));
            }
            let Some(slot_id) = *slot else {
                return Err(refuse(Phase::Wave, "mesh export missing slot"));
            };
            let slot_ok = m
                .values
                .get(slot_id.index())
                .is_some_and(|s| matches!(s.op, Op::Host(HostOp::LogicalIndex { half: h }) if h == half));
            let blk = val_block[i];
            let guarded = blk.is_some_and(|eb| {
                if eb == m.entry {
                    return false;
                }
                let mut has_pred = false;
                for (bi, b) in m.blocks.iter().enumerate() {
                    if !dom.reachable(bi) || !b.terminator.edges().any(|e| e.to == eb) {
                        continue;
                    }
                    has_pred = true;
                    let ok = matches!(
                        b.terminator,
                        Terminator::If { condition, yes, no }
                            if yes.to == eb
                                && no.to != eb
                                && m.values.get(condition.index()).is_some_and(|c| c.ty == Ty::BOOL)
                    );
                    if !ok {
                        return false;
                    }
                }
                has_pred
            });
            if !slot_ok || !guarded {
                return Err(refuse(Phase::Wave, "mesh export slot or active predicate mismatch"));
            }
        }
        Ok(())
    }
}

fn leader_diamond_covers(
    m: &Module,
    at: &[Option<(usize, usize)>],
    dom: &Dominance,
    merge: usize,
    (bypass_edge, bypass): (EdgeId, ValueId),
    (store_edge, mut effect): (EdgeId, ValueId),
    slot: u32,
) -> bool {
    let pre = bypass_edge.from;
    let Terminator::If { condition, yes, no } = m.blocks[pre.0].terminator else {
        return false;
    };
    if bypass_edge.successor != 1 || no.to.0 != merge || yes.to == no.to {
        return false;
    }
    let unguarded_op = |id: ValueId| {
        m.values.get(id.index()).filter(|v| v.guard.is_none()).map(|v| &v.op)
    };
    let Some(Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args)) = unguarded_op(condition)
    else {
        return false;
    };
    let [lhs, rhs] = *args.as_slice() else { return false };
    let is_leader = |index, zero| {
        matches!(unguarded_op(index), Some(Op::Host(HostOp::LogicalIndex { half: 0 })))
            && matches!(unguarded_op(zero), Some(Op::Bits(0)))
    };
    let jumps_to = |edge: EdgeId, to| {
        edge.successor == 0
            && matches!(m.blocks[edge.from.0].terminator, Terminator::Jump(e) if e.to == to)
    };
    if !(is_leader(lhs, rhs) || is_leader(rhs, lhs)) || !jumps_to(store_edge, BlockId(merge)) {
        return false;
    }
    let mut block = store_edge.from;
    let mut limit = usize::MAX;
    let mut stored = false;
    // Each backward step must stay in the leader's straight-line arm until it reaches the bypass token.
    while let Some((owner, pos)) = at.get(effect.index()).copied().flatten() {
        if owner != block.0 || pos >= limit || block == pre || block.0 == merge {
            return false;
        }
        limit = pos;
        let v = &m.values[effect.index()];
        match &v.op {
            Op::Phi(arms) => {
                let [(edge, incoming)] = arms.as_slice() else { return false };
                if edge.from == pre {
                    return stored && edge.successor == 0 && yes.to == block && *incoming == bypass;
                }
                if edge.from == block || !dom.dominates(edge.from.0, block.0) || !jumps_to(*edge, block) {
                    return false;
                }
                block = edge.from;
                limit = usize::MAX;
                effect = *incoming;
            }
            op => {
                stored |= v.guard.is_none()
                    && matches!(op, Op::Host(HostOp::LeaderBroadcastStore { slot: s, .. }) if *s == slot);
                let Some(EffectId(after)) = op.traits().effect else { return false };
                effect = after;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::super::{HalfOrigin, HostLoweringMeta, HostMemMeta};
    use super::*;
    use crate::v2::cfg::{Block, Edge, StructuredNode};
    use crate::v2::ir::{
        Address, Args, ExportFormat, ExportTarget, Input, Interface, IoAccess, MemAccess, MemFlags,
        MemOp, MemSpace, Value, Width,
    };
    use crate::v2::wave::build::{Build, cmp_eq};

    fn refusal_of(res: Result<(), V2Error>) -> &'static str {
        match res {
            Err(V2Error::Refused(r)) => r.obligation,
            other => panic!("expected V2Error::Refused, got {other:?}"),
        }
    }

    fn minimal_host(stage: HwStage, model: WaveModel, extra: Vec<(Ty, Op, SliceOwner)>) -> HostModule {
        let (guest, width, chunks) = match model {
            WaveModel::Native(w) => (w, w, 1),
            WaveModel::SplitExchange => (Width::W64, Width::W32, 2),
            WaveModel::LanePairs | WaveModel::IndependentHalves | WaveModel::LowHalfLaunched | WaveModel::Threads => {
                (Width::W64, Width::W32, 1)
            }
            WaveModel::WidthIndependent => (Width::W32, Width::W32, 1),
        };
        let compute = matches!(stage, HwStage::Cs | HwStage::Ms);
        let wg = compute.then_some([64, 1, 1]);
        let mut values = vec![
            Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None },
            Value { offset: 0, ty: Ty::Effect, op: Op::EntryEffect, guard: None },
        ];
        let mut half_origin = if model == WaveModel::LanePairs {
            vec![
                HalfOrigin { guest: Some(ValueId(0)), owner: SliceOwner::Shared },
                HalfOrigin { guest: Some(ValueId(1)), owner: SliceOwner::Shared },
            ]
        } else {
            Vec::new()
        };
        for (i, (ty, op, owner)) in extra.into_iter().enumerate() {
            let id = ValueId(values.len() as u32);
            values.push(Value { offset: (i + 1) * 4, ty, op, guard: None });
            if model == WaveModel::LanePairs {
                half_origin.push(HalfOrigin { guest: Some(id), owner });
            }
        }
        let instructions: Vec<ValueId> = (0..values.len() as u32).map(ValueId).collect();
        let module = Module {
            stage,
            guest,
            entry: BlockId(0),
            blocks: vec![Block::new(ExecMask(ValueId(0)), instructions, Terminator::Return)],
            values,
            regions: vec![StructuredNode::Return(BlockId(0))],
            workgroup_size: wg,
            lds_bytes: 0,
            private_words: 0,
            code_consts: None,
            interface: Interface::default(),
        };
        let mut lowering_meta = HostLoweringMeta::default();
        lowering_meta.single_owner_values = true;
        HostModule {
            module,
            width,
            model,
            physical: wg,
            chunks,
            converges: true,
            scratch: None,
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin,
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: HostMemMeta::default(),
            lowering_meta,
        }
    }

    #[test]
    fn h14_rejects_lane_exists_pair_ballot_launch_and_group_sys() {
        let h = minimal_host(
            HwStage::Cs,
            WaveModel::LanePairs,
            vec![(Ty::BOOL, Op::Host(HostOp::LaneExists { half: 0 }), SliceOwner::Slice(0))],
        );
        assert_eq!(refusal_of(h.verify()), "unlowered LaneExists after single-owner lowering");

        let h = minimal_host(
            HwStage::Cs,
            WaveModel::LanePairs,
            vec![
                (Ty::BOOL, Op::Bits(1), SliceOwner::Slice(0)),
                (Ty::BOOL, Op::Bits(1), SliceOwner::Slice(1)),
                (Ty::Mask, Op::Host(HostOp::PairBallot { lo: ValueId(2), hi: ValueId(3) }), SliceOwner::Shared),
            ],
        );
        assert_eq!(refusal_of(h.verify()), "unlowered PairBallot after single-owner lowering");

        let h = minimal_host(
            HwStage::Cs,
            WaveModel::LanePairs,
            vec![(Ty::Mask, Op::Mask(MaskOp::Launch, Args::new(&[])), SliceOwner::Shared)],
        );
        assert_eq!(refusal_of(h.verify()), "unlowered MaskOp::Launch after single-owner lowering");

        for sys in [SysValue::LocalId(0), SysValue::WaveInGroup, SysValue::GroupInfo] {
            let h = minimal_host(HwStage::Cs, WaveModel::LanePairs, vec![(Ty::U32, Op::Sys(sys), SliceOwner::Shared)]);
            assert_eq!(refusal_of(h.verify()), "unlowered group-relative SysValue after single-owner lowering");
            let s = minimal_host(HwStage::Cs, WaveModel::SplitExchange, vec![(Ty::U32, Op::Sys(sys), SliceOwner::Shared)]);
            s.verify().unwrap();
        }
    }

    #[test]
    fn h14_rejects_mask_lane_bit_across_models() {
        let mut paired = minimal_host(
            HwStage::Cs,
            WaveModel::LanePairs,
            vec![(Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(0)])), SliceOwner::Shared)],
        );
        assert_eq!(refusal_of(paired.verify()), "unlowered MaskOp::LaneBit after single-owner lowering");
        paired.lowering_meta.single_owner_values = false;
        paired.verify().unwrap();

        for model in [
            WaveModel::Native(Width::W32),
            WaveModel::SplitExchange,
            WaveModel::IndependentHalves,
        ] {
            let mut h = minimal_host(
                HwStage::Cs,
                model,
                vec![(Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(0)])), SliceOwner::Shared)],
            );
            h.verify().unwrap();
            h.lowering_meta.predicates_lowered = true;
            assert_eq!(refusal_of(h.verify_single_owner()), "unlowered MaskOp::LaneBit after single-owner lowering");
            assert!(h.verify().is_err());
        }
    }

    #[test]
    fn h14_rejects_unlowered_dual_half_loaded_twin() {
        let lds_load = |after: ValueId, addr: ValueId| {
            Op::Mem(Box::new(MemAccess {
                after: EffectId(after),
                op: MemOp::Load,
                space: MemSpace::Lds,
                descriptor: None,
                sampler: None,
                address: Address::Lds { address: addr, offsets: [0, 0] },
                data: Args::new(&[]),
                result: Some(Ty::U32),
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        };
        let mut h = minimal_host(
            HwStage::Cs,
            WaveModel::LanePairs,
            vec![
                (Ty::U32, Op::Bits(0), SliceOwner::Shared),
                (Ty::Effect, lds_load(ValueId(1), ValueId(2)), SliceOwner::Shared),
                (Ty::U32, Op::Loaded(EffectId(ValueId(3))), SliceOwner::Slice(0)),
                (Ty::U32, Op::Loaded(EffectId(ValueId(3))), SliceOwner::Slice(1)),
            ],
        );
        h.half_origin[5].guest = Some(ValueId(4));
        h.high_twin.insert(ValueId(4), ValueId(5));
        assert_eq!(
            refusal_of(h.verify_host_only()),
            "unlowered dual-half loaded twin after single-owner lowering"
        );
        assert!(h.verify().is_err());

        let mut ok = minimal_host(
            HwStage::Cs,
            WaveModel::LanePairs,
            vec![
                (Ty::U32, Op::Bits(0), SliceOwner::Shared),
                (Ty::Effect, lds_load(ValueId(1), ValueId(2)), SliceOwner::Shared),
                (Ty::Effect, lds_load(ValueId(3), ValueId(2)), SliceOwner::Shared),
                (Ty::U32, Op::Loaded(EffectId(ValueId(3))), SliceOwner::Slice(0)),
                (Ty::U32, Op::Loaded(EffectId(ValueId(4))), SliceOwner::Slice(1)),
            ],
        );
        ok.half_origin[6].guest = Some(ValueId(5));
        ok.high_twin.insert(ValueId(5), ValueId(6));
        ok.verify().unwrap();
    }

    #[test]
    fn h14_enforces_mesh_export_invariants() {
        let e = |to: usize| Edge { to: BlockId(to), exec: ExecMask(ValueId(0)) };
        let values = vec![
            Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None },
            Value { offset: 0, ty: Ty::Effect, op: Op::EntryEffect, guard: None },
            Value { offset: 4, ty: Ty::U32, op: Op::Host(HostOp::LogicalIndex { half: 0 }), guard: None },
            Value { offset: 8, ty: Ty::BOOL, op: Op::Bits(1), guard: None },
            Value { offset: 12, ty: Ty::F32, op: Op::Bits(0), guard: None },
            Value { offset: 16, ty: Ty::U32, op: Op::Bits(0), guard: None },
            Value {
                offset: 20,
                ty: Ty::Effect,
                op: Op::Phi(vec![(EdgeId { from: BlockId(0), successor: 0 }, ValueId(1))]),
                guard: None,
            },
            Value {
                offset: 24,
                ty: Ty::Effect,
                op: Op::Io(Box::new(IoAccess {
                    after: EffectId(ValueId(6)),
                    op: IoOp::Export {
                        target: ExportTarget::Pos(0),
                        format: ExportFormat::Full32,
                        data: vec![ValueId(4); 4],
                        channels: 0xf,
                        done: true,
                        valid_mask: false,
                        slot: Some(ValueId(2)),
                    },
                    lanes: ExecMask(ValueId(0)),
                    guard: None,
                })),
                guard: None,
            },
            Value {
                offset: 28,
                ty: Ty::Effect,
                op: Op::Phi(vec![
                    (EdgeId { from: BlockId(1), successor: 0 }, ValueId(7)),
                    (EdgeId { from: BlockId(0), successor: 1 }, ValueId(1)),
                ]),
                guard: None,
            },
        ];
        let half_origin = vec![
            HalfOrigin { guest: Some(ValueId(0)), owner: SliceOwner::Shared },
            HalfOrigin { guest: Some(ValueId(1)), owner: SliceOwner::Shared },
            HalfOrigin { guest: None, owner: SliceOwner::Slice(0) },
            HalfOrigin { guest: None, owner: SliceOwner::Slice(0) },
            HalfOrigin { guest: Some(ValueId(4)), owner: SliceOwner::Slice(0) },
            HalfOrigin { guest: None, owner: SliceOwner::Slice(0) },
            HalfOrigin { guest: None, owner: SliceOwner::Shared },
            HalfOrigin { guest: Some(ValueId(7)), owner: SliceOwner::Slice(0) },
            HalfOrigin { guest: None, owner: SliceOwner::Shared },
        ];
        let module = Module {
            stage: HwStage::Ms,
            guest: Width::W64,
            entry: BlockId(0),
            blocks: vec![
                Block::new(
                    ExecMask(ValueId(0)),
                    vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4), ValueId(5)],
                    Terminator::If { condition: ValueId(3), yes: e(1), no: e(2) },
                ),
                Block::new(ExecMask(ValueId(0)), vec![ValueId(6), ValueId(7)], Terminator::Jump(e(2))),
                Block::new(ExecMask(ValueId(0)), vec![ValueId(8)], Terminator::Return),
            ],
            values,
            regions: vec![
                StructuredNode::If {
                    header: BlockId(0),
                    yes: vec![StructuredNode::Block(BlockId(1))],
                    no: Vec::new(),
                    merge: BlockId(2),
                },
                StructuredNode::Return(BlockId(2)),
            ],
            workgroup_size: Some([64, 1, 1]),
            lds_bytes: 0,
            private_words: 0,
            code_consts: None,
            interface: Interface::default(),
        };
        let mut lowering_meta = HostLoweringMeta::default();
        lowering_meta.single_owner_values = true;
        let mut h = HostModule {
            module,
            width: Width::W32,
            model: WaveModel::LanePairs,
            physical: Some([64, 1, 1]),
            chunks: 1,
            converges: true,
            scratch: None,
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin,
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: HostMemMeta::default(),
            lowering_meta,
        };
        h.verify().unwrap();

        let set_slot = |h: &mut HostModule, s: Option<ValueId>| {
            let Op::Io(io) = &mut h.module.values[7].op else { panic!("expected Op::Io") };
            let IoOp::Export { slot, .. } = &mut io.op else { panic!("expected Export") };
            *slot = s;
        };

        h.module.values[2].op = Op::Host(HostOp::LogicalIndex { half: 1 });
        assert_eq!(refusal_of(h.verify()), "mesh export slot or active predicate mismatch");
        h.module.values[2].op = Op::Host(HostOp::LogicalIndex { half: 0 });

        set_slot(&mut h, Some(ValueId(5)));
        assert_eq!(refusal_of(h.verify()), "mesh export slot or active predicate mismatch");
        set_slot(&mut h, Some(ValueId(2)));

        h.half_origin[7].owner = SliceOwner::Shared;
        assert_eq!(refusal_of(h.verify()), "mesh export must carry SliceOwner::Slice(half)");
        h.half_origin[7].owner = SliceOwner::Slice(0);

        set_slot(&mut h, None);
        assert_eq!(refusal_of(h.verify()), "mesh export missing slot");
        set_slot(&mut h, Some(ValueId(2)));

        let outside = minimal_host(
            HwStage::Vs,
            WaveModel::Native(Width::W32),
            vec![
                (Ty::U32, Op::Bits(0), SliceOwner::Shared),
                (
                    Ty::Effect,
                    Op::Io(Box::new(IoAccess {
                        after: EffectId(ValueId(1)),
                        op: IoOp::Export {
                            target: ExportTarget::Pos(0),
                            format: ExportFormat::Full32,
                            data: vec![ValueId(2)],
                            channels: 1,
                            done: true,
                            valid_mask: false,
                            slot: Some(ValueId(2)),
                        },
                        lanes: ExecMask(ValueId(0)),
                        guard: None,
                    })),
                    SliceOwner::Shared,
                ),
            ],
        );
        assert_eq!(refusal_of(outside.verify()), "mesh export slot outside lane pairs mesh stage");
    }

    #[test]
    fn non_routed_host_ops_and_leader_broadcasts_verify_on_native() {
        let mut h = minimal_host(
            HwStage::Cs,
            WaveModel::Native(Width::W32),
            vec![
                (Ty::U32, Op::Bits(7), SliceOwner::Shared),
                (Ty::BOOL, Op::Bits(1), SliceOwner::Shared),
                (Ty::BOOL, Op::Host(HostOp::SubgroupAnyBool { pred: ValueId(3) }), SliceOwner::Shared),
                (Ty::U32, Op::Host(HostOp::SubgroupReduce { op: IntOp::Add, value: ValueId(2) }), SliceOwner::Shared),
                (Ty::U32, Op::Host(HostOp::LogicalIndex { half: 0 }), SliceOwner::Shared),
                (Ty::U32, Op::Host(HostOp::GuestLaneId { half: 0 }), SliceOwner::Shared),
                (Ty::BOOL, Op::Host(HostOp::LaneBit { mask: ValueId(0), half: 0 }), SliceOwner::Shared),
                (
                    Ty::Effect,
                    Op::Host(HostOp::LeaderBroadcastStore { after: EffectId(ValueId(1)), slot: 0, value: ValueId(2) }),
                    SliceOwner::Shared,
                ),
                (
                    Ty::Effect,
                    Op::Host(HostOp::WorkgroupBarrier {
                        after: EffectId(ValueId(9)),
                        slot: None,
                        scope: HostScope::Workgroup,
                        semantics: BARRIER_WORKGROUP_SEMANTICS,
                    }),
                    SliceOwner::Shared,
                ),
                (
                    Ty::U32,
                    Op::Host(HostOp::LeaderBroadcastLoad { after: EffectId(ValueId(10)), slot: 0 }),
                    SliceOwner::Shared,
                ),
            ],
        );
        h.verify().unwrap();

        h.module.values[11].op = Op::Host(HostOp::LeaderBroadcastLoad { after: EffectId(ValueId(10)), slot: 1 });
        assert_eq!(refusal_of(h.verify()), "leader broadcast load without matching store");

        h.module.values[11].op = Op::Host(HostOp::LeaderBroadcastLoad { after: EffectId(ValueId(10)), slot: 0 });
        h.module.values[11].ty = Ty::F32;
        assert_eq!(refusal_of(h.verify()), "leader broadcast slot type mismatch");
        h.module.values[11].ty = Ty::U32;

        h.module.values[11].op = Op::Host(HostOp::LeaderBroadcastLoad { after: EffectId(ValueId(9)), slot: 0 });
        assert_eq!(refusal_of(h.verify()), "leader broadcast load without intervening workgroup barrier");
        h.module.values[11].op = Op::Host(HostOp::LeaderBroadcastLoad { after: EffectId(ValueId(10)), slot: 0 });

        h.module.values[10].op = Op::Host(HostOp::WorkgroupBarrier {
            after: EffectId(ValueId(9)),
            slot: None,
            scope: HostScope::Subgroup,
            semantics: BARRIER_WORKGROUP_SEMANTICS,
        });
        assert_eq!(refusal_of(h.verify()), "leader broadcast load without intervening workgroup barrier");

        h.module.values[10].op = Op::Host(HostOp::WorkgroupBarrier {
            after: EffectId(ValueId(9)),
            slot: None,
            scope: HostScope::Workgroup,
            semantics: 0,
        });
        assert_eq!(refusal_of(h.verify_host_only()), "leader broadcast load without intervening workgroup barrier");

        h.module.values[10].op = Op::Host(HostOp::WorkgroupBarrier {
            after: EffectId(ValueId(1)),
            slot: None,
            scope: HostScope::Workgroup,
            semantics: BARRIER_WORKGROUP_SEMANTICS,
        });
        h.module.values[9].op = Op::Host(HostOp::LeaderBroadcastStore { after: EffectId(ValueId(10)), slot: 0, value: ValueId(2) });
        h.module.values[11].op = Op::Host(HostOp::LeaderBroadcastLoad { after: EffectId(ValueId(9)), slot: 0 });
        h.module.blocks[0].instructions.swap(9, 10);
        assert_eq!(refusal_of(h.verify()), "leader broadcast load without intervening workgroup barrier");
    }

    #[test]
    fn leader_broadcast_requires_placement_and_coverage_on_every_effect_path() {
        let e = |to: usize| Edge { to: BlockId(to), exec: ExecMask(ValueId(0)) };
        let mut h = minimal_host(
            HwStage::Cs,
            WaveModel::Native(Width::W32),
            vec![
                (Ty::U32, Op::Bits(7), SliceOwner::Shared),
                (Ty::Effect, Op::Host(HostOp::LeaderBroadcastStore { after: EffectId(ValueId(1)), slot: 0, value: ValueId(2) }), SliceOwner::Shared),
                (Ty::Effect, Op::Host(HostOp::WorkgroupBarrier { after: EffectId(ValueId(3)), slot: None, scope: HostScope::Workgroup, semantics: BARRIER_WORKGROUP_SEMANTICS }), SliceOwner::Shared),
                (Ty::U32, Op::Host(HostOp::LeaderBroadcastLoad { after: EffectId(ValueId(4)), slot: 0 }), SliceOwner::Shared),
            ],
        );
        h.verify().unwrap();
        h.module.blocks[0].instructions.retain(|&id| id != ValueId(4));
        assert_eq!(refusal_of(h.verify_host_only()), "leader broadcast load without intervening workgroup barrier");

        let values = vec![
            Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None },
            Value { offset: 0, ty: Ty::Effect, op: Op::EntryEffect, guard: None },
            Value { offset: 4, ty: Ty::BOOL, op: Op::Bits(1), guard: None },
            Value { offset: 8, ty: Ty::U32, op: Op::Bits(7), guard: None },
            Value { offset: 12, ty: Ty::Effect, op: Op::Host(HostOp::LeaderBroadcastStore { after: EffectId(ValueId(1)), slot: 0, value: ValueId(3) }), guard: None },
            Value { offset: 16, ty: Ty::Effect, op: Op::Phi(vec![(EdgeId { from: BlockId(0), successor: 0 }, ValueId(4))]), guard: None },
            Value { offset: 20, ty: Ty::Effect, op: Op::Host(HostOp::WorkgroupBarrier { after: EffectId(ValueId(5)), slot: None, scope: HostScope::Workgroup, semantics: BARRIER_WORKGROUP_SEMANTICS }), guard: None },
            Value { offset: 24, ty: Ty::Effect, op: Op::Phi(vec![(EdgeId { from: BlockId(1), successor: 0 }, ValueId(6)), (EdgeId { from: BlockId(0), successor: 1 }, ValueId(4))]), guard: None },
            Value { offset: 28, ty: Ty::U32, op: Op::Host(HostOp::LeaderBroadcastLoad { after: EffectId(ValueId(7)), slot: 0 }), guard: None },
        ];
        let module = Module {
            stage: HwStage::Cs,
            guest: Width::W32,
            entry: BlockId(0),
            blocks: vec![
                Block::new(ExecMask(ValueId(0)), vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4)], Terminator::If { condition: ValueId(2), yes: e(1), no: e(2) }),
                Block::new(ExecMask(ValueId(0)), vec![ValueId(5), ValueId(6)], Terminator::Jump(e(2))),
                Block::new(ExecMask(ValueId(0)), vec![ValueId(7), ValueId(8)], Terminator::Return),
            ],
            values,
            regions: vec![
                StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(1))], no: Vec::new(), merge: BlockId(2) },
                StructuredNode::Return(BlockId(2)),
            ],
            workgroup_size: Some([64, 1, 1]),
            lds_bytes: 0,
            private_words: 0,
            code_consts: None,
            interface: Interface::default(),
        };
        let mut branch_host = HostModule {
            module,
            width: Width::W32,
            model: WaveModel::Native(Width::W32),
            physical: Some([64, 1, 1]),
            chunks: 1,
            converges: true,
            scratch: None,
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin: Vec::new(),
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: HostMemMeta::default(),
            lowering_meta: HostLoweringMeta::default(),
        };
        assert_eq!(refusal_of(branch_host.verify()), "leader broadcast load without intervening workgroup barrier");

        let join = branch_host.push_value(
            BlockId(2),
            1,
            Value {
                offset: 28,
                ty: Ty::Effect,
                op: Op::Host(HostOp::WorkgroupBarrier {
                    after: EffectId(ValueId(7)),
                    slot: None,
                    scope: HostScope::Workgroup,
                    semantics: BARRIER_WORKGROUP_SEMANTICS,
                }),
                guard: None,
            },
            SliceOwner::Shared,
        );
        branch_host.module.values[8].op =
            Op::Host(HostOp::LeaderBroadcastLoad { after: EffectId(join), slot: 0 });
        branch_host.module.values[6].op = Op::Host(HostOp::LeaderBroadcastStore {
            after: EffectId(ValueId(5)),
            slot: 0,
            value: ValueId(3),
        });
        branch_host.verify().unwrap();

        let entry_edge = EdgeId { from: BlockId(0), successor: 0 };
        let bypass_edge = EdgeId { from: BlockId(0), successor: 1 };
        let store = &mut branch_host.module.values[4];
        store.ty = Ty::U32;
        store.op = Op::Bits(0);
        branch_host.module.values[5].op = Op::Phi(vec![(entry_edge, ValueId(1))]);
        branch_host.module.values[7].op = Op::Phi(vec![
            (EdgeId { from: BlockId(1), successor: 0 }, ValueId(6)),
            (bypass_edge, ValueId(1)),
        ]);
        branch_host.module.verify().unwrap();
        assert_eq!(refusal_of(branch_host.verify()), "leader broadcast load without matching store");
    }

    #[test]
    fn leader_broadcast_covers_the_non_leader_bypass_after_a_barrier() {
        let mut b = Build::cs(Width::W32, [64, 1, 1]);
        let idx = b.value(0, Ty::U32, Op::Host(HostOp::LogicalIndex { half: 0 }));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let condition = b.value(0, Ty::BOOL, cmp_eq(idx, zero));
        let (leader, merge) = (b.block(), b.block());
        b.branch(0, condition, leader, merge);
        b.effect_phi(leader);
        b.effect(leader, |after| Op::Host(HostOp::LeaderBroadcastStore { after, slot: 0, value: zero }));
        b.jump(leader, merge);
        let merged = b.effect_phi(merge);
        let bar = b.effect(merge, |after| Op::Host(HostOp::WorkgroupBarrier {
            after, slot: None, scope: HostScope::Workgroup, semantics: BARRIER_WORKGROUP_SEMANTICS,
        }));
        let load = b.value(
            merge, Ty::U32, Op::Host(HostOp::LeaderBroadcastLoad { after: EffectId(bar), slot: 0 }),
        );
        b.close_effect_phis();
        b.m.regions = vec![
            StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(leader))], no: Vec::new(), merge: BlockId(merge) },
            StructuredNode::Return(BlockId(merge)),
        ];
        let mut host = minimal_host(HwStage::Cs, WaveModel::Native(Width::W32), Vec::new());
        host.module = b.m;
        host.verify().unwrap();
        host.module.values[condition.index()].op = cmp_eq(zero, idx);
        host.verify().unwrap();
        host.module.values[load.index()].op =
            Op::Host(HostOp::LeaderBroadcastLoad { after: EffectId(merged), slot: 0 });
        assert_eq!(refusal_of(host.verify()), "leader broadcast load without intervening workgroup barrier");
        host.module.values[load.index()].op =
            Op::Host(HostOp::LeaderBroadcastLoad { after: EffectId(bar), slot: 0 });
        host.module.values[idx.index()].op = Op::Input(Input::UserSgpr(0));
        assert_eq!(refusal_of(host.verify()), "leader broadcast load without matching store");
    }

    #[test]
    fn h14_rejects_ballot_under_lane_pairs_and_unguarded_mesh_pred() {
        let h = minimal_host(
            HwStage::Cs,
            WaveModel::LanePairs,
            vec![
                (Ty::BOOL, Op::Bits(1), SliceOwner::Slice(0)),
                (Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(2)])), SliceOwner::Shared),
            ],
        );
        assert_eq!(refusal_of(h.verify_host_only()), "unlowered MaskOp::Ballot under LanePairs");

        let e = |to: usize| Edge { to: BlockId(to), exec: ExecMask(ValueId(0)) };
        let values = vec![
            Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None },
            Value { offset: 0, ty: Ty::Effect, op: Op::EntryEffect, guard: None },
            Value { offset: 4, ty: Ty::U32, op: Op::Host(HostOp::LogicalIndex { half: 0 }), guard: None },
            Value { offset: 8, ty: Ty::BOOL, op: Op::Bits(1), guard: None },
            Value { offset: 12, ty: Ty::F32, op: Op::Bits(0), guard: None },
            Value { offset: 16, ty: Ty::Effect, op: Op::Phi(vec![(EdgeId { from: BlockId(0), successor: 0 }, ValueId(1)), (EdgeId { from: BlockId(0), successor: 1 }, ValueId(1))]), guard: None },
            Value {
                offset: 20,
                ty: Ty::Effect,
                op: Op::Io(Box::new(IoAccess {
                    after: EffectId(ValueId(5)),
                    op: IoOp::Export { target: ExportTarget::Pos(0), format: ExportFormat::Full32, data: vec![ValueId(4); 4], channels: 0xf, done: true, valid_mask: false, slot: Some(ValueId(2)) },
                    lanes: ExecMask(ValueId(0)),
                    guard: None,
                })),
                guard: None,
            },
        ];
        let half_origin = vec![
            HalfOrigin { guest: Some(ValueId(0)), owner: SliceOwner::Shared },
            HalfOrigin { guest: Some(ValueId(1)), owner: SliceOwner::Shared },
            HalfOrigin { guest: None, owner: SliceOwner::Slice(0) },
            HalfOrigin { guest: None, owner: SliceOwner::Slice(0) },
            HalfOrigin { guest: Some(ValueId(4)), owner: SliceOwner::Slice(0) },
            HalfOrigin { guest: None, owner: SliceOwner::Shared },
            HalfOrigin { guest: Some(ValueId(6)), owner: SliceOwner::Slice(0) },
        ];
        let module = Module {
            stage: HwStage::Ms,
            guest: Width::W64,
            entry: BlockId(0),
            blocks: vec![
                Block::new(ExecMask(ValueId(0)), vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4)], Terminator::If { condition: ValueId(3), yes: e(1), no: e(1) }),
                Block::new(ExecMask(ValueId(0)), vec![ValueId(5), ValueId(6)], Terminator::Return),
            ],
            values,
            regions: vec![
                StructuredNode::If { header: BlockId(0), yes: Vec::new(), no: Vec::new(), merge: BlockId(1) },
                StructuredNode::Return(BlockId(1)),
            ],
            workgroup_size: Some([64, 1, 1]),
            lds_bytes: 0,
            private_words: 0,
            code_consts: None,
            interface: Interface::default(),
        };
        let mut lowering_meta = HostLoweringMeta::default();
        lowering_meta.single_owner_values = true;
        let both_arms = HostModule {
            module,
            width: Width::W32,
            model: WaveModel::LanePairs,
            physical: Some([64, 1, 1]),
            chunks: 1,
            converges: true,
            scratch: None,
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin,
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: HostMemMeta::default(),
            lowering_meta,
        };
        assert_eq!(refusal_of(both_arms.verify()), "mesh export slot or active predicate mismatch");
    }
}
