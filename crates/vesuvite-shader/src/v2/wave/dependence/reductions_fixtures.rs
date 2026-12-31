use super::*;

/// One step of a lifted pixel Wave32 WWM reduction chain.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(in crate::v2) enum WwmStep {
    /// `dpp8` lane selects, lifted as a fetch-inactive `Lanes8` DPP.
    Dpp8([u8; 8]),
    /// DPP16 with FI and BOUND_CTRL.
    Dpp16(DppCtrl),
    /// `v_permlanex16_b32 vD, vS, 0, 0` (FI=0, BC=0): a permute whose write keeps the old value where its source-activity probe reads zero.
    Permlanex16,
}

/// e5a6ec7657990b89's shape: `s_or_saveexec -1`, `v_cndmask(identity, x, saved_exec)`, `op` steps, `v_readlane 0`; returns (module, root, read).
#[cfg(test)]
pub(in crate::v2) fn wwm_reduction(op: IntOp, identity: u64, mask_launched: bool, steps: &[WwmStep]) -> (Module, ValueId, ValueId) {
    use crate::v2::wave::build::*;
    let (mut b, _, r) = wwm_chain(Width::W32, op, identity, mask_launched, steps);
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[r, zero])));
    b.effect(0, |after| export(after, read));
    b.m.verify().unwrap();
    (b.m, r, read)
}

/// The unexported chain of [`wwm_reduction`] on a `guest` pixel wave: (builder, (moved, combined) per step, root).
#[cfg(test)]
pub(in crate::v2) fn wwm_chain(
    guest: Width,
    op: IntOp,
    identity: u64,
    mask_launched: bool,
    steps: &[WwmStep],
) -> (crate::v2::wave::build::Build, Vec<(ValueId, ValueId)>, ValueId) {
    wwm_chain_in(HwStage::Ps, guest, op, identity, mask_launched, steps)
}

/// [`wwm_chain`] in `stage`; a vertex chain's `permlanex16` keeps the entry VGPR `v2` (`PrimitiveId`) as its old value, as c1840293b985a2a6 does.
#[cfg(test)]
pub(in crate::v2) fn wwm_chain_in(
    stage: HwStage,
    guest: Width,
    op: IntOp,
    identity: u64,
    mask_launched: bool,
    steps: &[WwmStep],
) -> (crate::v2::wave::build::Build, Vec<(ValueId, ValueId)>, ValueId) {
    use crate::v2::wave::build::*;
    let mut b = Build::new(stage, guest, None);
    let k = |b: &mut Build, c: u64| b.value(0, Ty::U32, Op::Bits(c));
    let sys = if stage == HwStage::Ps { SysValue::FragCoord(0) } else { SysValue::VertexId };
    let x = b.value(0, Ty::U32, Op::Sys(sys));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let old = match stage {
        HwStage::Ps => user,
        _ => b.value(0, Ty::U32, Op::Sys(SysValue::PrimitiveId)),
    };
    let cond = b.value(0, Ty::BOOL, cmp_lt(x, user));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[cond])));
    let all = b.value(0, Ty::Mask, Op::Bits(crate::v2::lift_alu::all_lanes(guest)));
    let mask = match mask_launched {
        true => b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot]))),
        false => b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[all, ballot]))),
    };
    let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask])));
    let id = k(&mut b, identity);
    let mut r = b.value(0, Ty::U32, Op::Select { condition: bit, yes: x, no: id });
    let zero = k(&mut b, 0);
    let mut chain = Vec::new();
    for step in steps {
        let moved = match *step {
            WwmStep::Dpp8(sel) => {
                let dpp = LaneOp::Dpp { ctrl: DppCtrl::Lanes8(sel), row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive: true };
                b.value(0, Ty::U32, Op::Lane(dpp, args(&[r, zero])))
            }
            WwmStep::Dpp16(ctrl) => {
                let dpp = LaneOp::Dpp { ctrl, row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive: true };
                b.value(0, Ty::U32, Op::Lane(dpp, args(&[r, zero])))
            }
            WwmStep::Permlanex16 => {
                let x16 = LaneOp::Permlane16 { cross: true, fetch_inactive: true, bound_ctrl: true };
                let one = k(&mut b, 1);
                let probe = b.value(0, Ty::U32, Op::Lane(x16, args(&[one, zero, zero])));
                let on = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, args(&[probe, zero])));
                let moved = b.value(0, Ty::U32, Op::Lane(x16, args(&[r, zero, zero])));
                b.value(0, Ty::U32, Op::Select { condition: on, yes: moved, no: old })
            }
        };
        r = b.value(0, Ty::U32, Op::Int(op, args(&[r, moved])));
        chain.push((moved, r));
    }
    (b, chain, r)
}

/// e5a6ec7657990b89's butterfly: three `dpp8` steps, `row_mirror`, then `v_permlanex16` of lane 0.
#[cfg(test)]
pub(in crate::v2) const E5A6_STEPS: [WwmStep; 5] = [
    WwmStep::Dpp8([1, 0, 3, 2, 5, 4, 7, 6]),
    WwmStep::Dpp8([2, 2, 0, 0, 6, 6, 4, 4]),
    WwmStep::Dpp8([4, 4, 4, 4, 0, 0, 0, 0]),
    WwmStep::Dpp16(DppCtrl::RowMirror),
    WwmStep::Permlanex16,
];

/// 25328ea424d08c00: a `wg=[1,1,1]` Wave64 row scan (`row_shr:1` bound_ctrl, `row_shr:2/4/8` behind their in-row probe), `permlanex16` of lane 15 under EXEC `0xffff0000`, then a stored `Read(_, lane)`.
#[cfg(test)]
pub(in crate::v2) fn readlane_scan(op: IntOp, padding: u64, lane: u64) -> (Module, ValueId) {
    readlane_scan_in([1, 1, 1], false, ExecForm::Direct, op, padding, lane)
}

/// How [`readlane_scan_in`] builds the `permlanex16` step's EXEC `0xffff0000` lane mask.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) enum ExecForm {
    /// `FromBits(Bitcast(Compose(0xffff0000, 0)))`.
    Direct,
    /// 25328ea424d08c00's lifted `s_mov_b32 exec_lo` over `exec_hi = -1`: two `FromBits(Compose(..))` rounds through a `Half`, nine views deep.
    Lifted,
    /// [`ExecForm::Lifted`] whose row word is a user SGPR, not a constant.
    LiftedUnknown,
}

/// [`readlane_scan`] in a group of `size`; `narrowed` runs the scan in a block whose EXEC is `EntryExec & Ballot(p)`, as 25328ea424d08c00's b14 does.
#[cfg(test)]
pub(in crate::v2) fn readlane_scan_in(size: [u32; 3], narrowed: bool, exec_form: ExecForm, op: IntOp, padding: u64, lane: u64) -> (Module, ValueId) {
    use crate::v2::cfg::{BlockId, Edge, StructuredNode};
    use crate::v2::ir::ExecMask;
    use crate::v2::wave::build::*;
    let mut b = Build::cs(Width::W64, size);
    let k = |b: &mut Build, c: u64| b.value(0, Ty::U32, Op::Bits(c));
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let x = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x, user])));
    let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
    let pad = k(&mut b, padding);
    let base = b.value(0, Ty::U32, Op::Select { condition: bit, yes: x, no: pad });
    let (zero, one) = (k(&mut b, 0), k(&mut b, 1));
    let s = if narrowed {
        let p = b.value(0, Ty::BOOL, cmp_lt(x, user));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p])));
        let exec = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
        let s = b.block();
        b.m.blocks[0].terminator = Terminator::Jump(Edge { to: BlockId(s), exec: ExecMask(exec) });
        b.m.blocks[s].exec = ExecMask(exec);
        b.effect_phi(s);
        b.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(s))];
        s
    } else {
        0
    };
    let shr = |n| LaneOp::Dpp { ctrl: DppCtrl::RowShr(n), row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive: true };
    let moved = b.value(s, Ty::U32, Op::Lane(shr(1), args(&[base, zero])));
    let mut r = b.value(s, Ty::U32, Op::Int(op, args(&[base, moved])));
    for n in [2, 4, 8] {
        let moved = b.value(s, Ty::U32, Op::Lane(shr(n), args(&[r, zero])));
        let probe = b.value(s, Ty::U32, Op::Lane(shr(n), args(&[one, zero])));
        let on = b.value(s, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, args(&[probe, zero])));
        let sum = b.value(s, Ty::U32, Op::Int(op, args(&[r, moved])));
        r = b.value(s, Ty::U32, Op::Select { condition: on, yes: sum, no: r });
    }
    let sel = k(&mut b, u64::from(u32::MAX));
    let x16 = LaneOp::Permlane16 { cross: true, fetch_inactive: true, bound_ctrl: true };
    let perm = b.value(s, Ty::U32, Op::Lane(x16, args(&[r, sel, sel])));
    let pair2 = |b: &mut Build, lo, hi| {
        let pair = b.value(0, Ty::V(crate::v2::ir::Scalar::U32, 2), Op::Compose(vec![lo, hi]));
        let word = b.value(0, Ty::U64, Op::Bitcast(pair));
        b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[word])))
    };
    let exec = match exec_form {
        ExecForm::Direct => {
            let (lo, hi) = (k(&mut b, 0xFFFF_0000), k(&mut b, 0));
            pair2(&mut b, lo, hi)
        }
        ExecForm::Lifted | ExecForm::LiftedUnknown => {
            let all = b.value(0, Ty::Mask, Op::Bits(u64::MAX));
            let full_hi = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: true }, args(&[all])));
            let rows = match exec_form {
                ExecForm::Lifted => k(&mut b, 0xFFFF_0000),
                _ => b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1))),
            };
            let first = pair2(&mut b, rows, full_hi);
            let lo = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: false }, args(&[first])));
            pair2(&mut b, lo, rows)
        }
    };
    let high = b.value(s, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[exec])));
    let sum = b.value(s, Ty::U32, Op::Int(op, args(&[r, perm])));
    let r = b.value(s, Ty::U32, Op::Select { condition: high, yes: sum, no: r });
    let at = k(&mut b, lane);
    let read = b.value(s, Ty::U32, Op::Lane(LaneOp::Read, args(&[r, at])));
    let addr = b.value(0, Ty::S(crate::v2::ir::Scalar::U64), Op::Bits(0x1000));
    b.effect(s, |after| global_store(after, addr, read));
    if narrowed {
        b.close_effect_phis();
    }
    b.m.verify().unwrap_or_else(|e| panic!("{e:?}"));
    (b.m, read)
}

/// How [`helper_else_arm`] departs from ed4cf75b1a86f1ea's shape.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) enum HelperTwist {
    None,
    WqmExport,
    StoreInRegion,
    BallotAfterJoin,
    ReadAfterJoin,
    NarrowerMask,
    ReturnInRegion,
}

/// ed4cf75b1a86f1ea: else-arm `H` (EXEC `E`) reads `y` at `FindLsb(EntryExec & E)` and feeds a load; its sum joins a phi exported over `EntryExec & !Helpers`: (module, read, `EntryExec & E`).
#[cfg(test)]
pub(in crate::v2) fn helper_else_arm(twist: HelperTwist) -> (Module, ValueId, ValueId) {
    helper_else_arm_in(twist, 0)
}

/// [`helper_else_arm`] whose read first passes `chain` pure adds inside `H`, as ed4cf75b1a86f1ea's 1,306-value region does.
#[cfg(test)]
pub(in crate::v2) fn helper_else_arm_in(twist: HelperTwist, chain: usize) -> (Module, ValueId, ValueId) {
    use crate::v2::ir::{DescKind, EffectId, ExecMask, ResourceProvenance, Scalar};
    use crate::v2::wave::build::*;
    use HelperTwist as Twist;
    let mut b = Build::ps(Width::W64);
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lt = b.value(0, Ty::BOOL, cmp_lt(x, user));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let wqm = b.value(0, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[ValueId(0)])));
    let e = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[wqm, ballot])));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[e])));
    let helpers = b.value(0, Ty::Mask, Op::Mask(MaskOp::Helpers, args(&[])));
    let covered = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[ValueId(0), helpers])));
    let (h, join) = (b.block(), b.block());
    b.branch(0, any, h, join);
    b.m.blocks[h].exec = ExecMask(e);
    b.effect_phi(h);
    b.effect_phi(join);
    let narrow = b.value(h, Ty::Mask, Op::Mask(MaskOp::And, args(&[e, ballot])));
    let s = b.value(h, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), if twist == Twist::NarrowerMask { narrow } else { e }])));
    let index = b.value(h, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[s])));
    let y = b.value(h, Ty::U32, Op::Sys(SysValue::FragCoord(1)));
    let read = b.value(h, Ty::U32, Op::Lane(LaneOp::Read, args(&[y, index])));
    let mut t = read;
    for _ in 0..chain {
        t = b.value(h, Ty::U32, Op::Int(IntOp::Add, args(&[t, y])));
    }
    let root = ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv };
    let desc = b.value(h, Ty::Desc(DescKind::Buffer), Op::Descriptor(root));
    let load = b.effect(h, |after| buffer_load(after, desc, t, e, false));
    let loaded = b.value(h, Ty::U32, Op::Loaded(EffectId(load)));
    let val = b.value(h, Ty::U32, Op::Int(IntOp::Add, args(&[loaded, t])));
    if twist == Twist::StoreInRegion {
        let addr = b.value(h, Ty::S(Scalar::U64), Op::Bits(0x1000));
        b.effect(h, |after| global_store(after, addr, val));
    }
    if twist == Twist::ReturnInRegion {
        b.m.blocks[h].terminator = Terminator::Return;
    } else {
        b.jump(h, join);
    }
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let joined = if twist == Twist::ReturnInRegion {
        zero
    } else {
        let p = b.phi(join, Ty::U32);
        b.set_phi(p, vec![(edge_id(0, 1), zero), (edge_id(h, 0), val)]);
        p
    };
    let one = b.value(join, Ty::U32, Op::Bits(1));
    let mut out = b.value(join, Ty::U32, Op::Int(IntOp::Add, args(&[joined, one])));
    match twist {
        Twist::BallotAfterJoin => {
            let c = b.value(join, Ty::BOOL, cmp_eq(out, one));
            let bal = b.value(join, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])));
            out = b.value(join, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[bal])));
        }
        Twist::ReadAfterJoin => out = b.value(join, Ty::U32, Op::Lane(LaneOp::Read, args(&[out, zero]))),
        _ => {}
    }
    let lanes = if twist == Twist::WqmExport { wqm } else { covered };
    b.effect(join, |after| match export(after, out) {
        Op::Io(mut io) => {
            io.lanes = ExecMask(lanes);
            Op::Io(io)
        }
        _ => unreachable!(),
    });
    b.close_effect_phis();
    use crate::v2::cfg::{BlockId, StructuredNode};
    let arm = vec![if twist == Twist::ReturnInRegion { StructuredNode::Return(BlockId(h)) } else { StructuredNode::Block(BlockId(h)) }];
    b.m.regions = vec![StructuredNode::If { header: BlockId(0), yes: arm, no: vec![], merge: BlockId(join) }, StructuredNode::Return(BlockId(join))];
    b.m.verify().unwrap_or_else(|e| panic!("{twist:?}: {e:?}"));
    (b.m, read, s)
}

