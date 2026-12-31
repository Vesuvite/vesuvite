use crate::v2::wave::build::*;
use super::*;

mod core_modes;
mod hazards_and_reach;
mod lane_descriptors;
mod lane_masks_and_keys;
mod load_stability;
mod path_and_launch_proofs;
mod pinned_reads;
mod record_fields;
mod reductions_and_half_classes;

fn store_lane(b: &mut Build, data: ValueId) {
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |after| lds_store(after, slot, data));
}
fn lsb(b: &mut Build, s: ValueId) -> ValueId {
    b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[s])))
}
/// `Any(any) ? FindLsb(s) : c`, the lifted `v_readfirstlane_b32` index.
fn first_or(b: &mut Build, any: ValueId, s: ValueId, c: u64) -> ValueId {
    let condition = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[any])));
    let yes = lsb(b, s);
    let no = b.value(0, Ty::U32, Op::Bits(c));
    b.value(0, Ty::U32, Op::Select { condition, yes, no })
}
/// A pixel or vertex Wave64 exporting `ReadLane(x, index)`; `make` gets `(b, lane value, user SGPR, entry exec)` and returns `(x, index)`.
fn halves_read(
    stage: HwStage,
    make: &dyn Fn(&mut Build, ValueId, ValueId, ValueId) -> (ValueId, ValueId),
) -> (Module, ValueId) {
    let mut b = Build::new(stage, Width::W64, None);
    let sys = if stage == HwStage::Ps { SysValue::FragCoord(0) } else { SysValue::VertexId };
    let x = b.value(0, Ty::U32, Op::Sys(sys));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let (source, index) = make(&mut b, x, user, ValueId(0));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[source, index])));
    b.effect(0, |after| export(after, read));
    b.m.verify().unwrap();
    (b.m, read)
}
fn admitted(m: &Module, read: ValueId) -> bool {
    let dep = Dependence::analyze(m, Mode::Halves);
    dep.independent() && dep.reach[read.index()] == Reach::Uniform
}
/// `Wqm(EntryExec) & Ballot(x < user)`: an EXEC that includes helpers.
fn helper_exec(b: &mut Build, x: ValueId, user: ValueId, entry: ValueId) -> ValueId {
    let wqm = b.value(0, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[entry])));
    let lt = b.value(0, Ty::BOOL, cmp_lt(x, user));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[wqm, ballot])))
}
/// `Select(LaneBit(mask), yes, no)`: a VALU write under `mask`.
fn masked(b: &mut Build, mask: ValueId, yes: ValueId, no: ValueId) -> ValueId {
    let condition = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask])));
    b.value(0, Ty::U32, Op::Select { condition, yes, no })
}
/// The lifted `s_ff1_i32_b64` of `w`, masked to a Wave64 lane.
fn ff1_lane(b: &mut Build, at: usize, w: ValueId) -> ValueId {
    let u = |b: &mut Build, op| b.value(at, Ty::U32, op);
    let lo = u(b, Op::Extract { value: w, index: 0 });
    let hi = u(b, Op::Extract { value: w, index: 1 });
    let (zero, none, k32, k63) = (u(b, Op::Bits(0)), u(b, Op::Bits(u64::from(u32::MAX))), u(b, Op::Bits(32)), u(b, Op::Bits(63)));
    let l = u(b, Op::Int(IntOp::FindLsb, args(&[lo])));
    let h = u(b, Op::Int(IntOp::FindLsb, args(&[hi])));
    let h = u(b, Op::Int(IntOp::Add, args(&[h, k32])));
    let hz = b.value(at, Ty::BOOL, cmp_eq(hi, zero));
    let upper = u(b, Op::Select { condition: hz, yes: none, no: h });
    let lz = b.value(at, Ty::BOOL, cmp_eq(lo, zero));
    let f = u(b, Op::Select { condition: lz, yes: upper, no: l });
    u(b, Op::Int(IntOp::And, args(&[f, k63])))
}
fn dpp(ctrl: DppCtrl, fetch_inactive: bool) -> LaneOp {
    LaneOp::Dpp { ctrl, row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive }
}
/// Butterflies over lane blocks 1, 2, 4, 8 and 16 of a half: quad swaps, half-row and row mirrors, then `v_permlanex16` of lane 0.
fn full_butterfly() -> Vec<LaneOp> {
    vec![
        dpp(DppCtrl::Quad(QuadPerm([1, 0, 3, 2])), true),
        dpp(DppCtrl::Quad(QuadPerm([2, 3, 0, 1])), true),
        dpp(DppCtrl::RowHalfMirror, true),
        dpp(DppCtrl::RowMirror, true),
        LaneOp::Permlane16 { cross: true, fetch_inactive: true, bound_ctrl: true },
    ]
}
/// `ReadLane(r, k)` of the pixel reduction `r = op(.. op(x, step(x)) ..)` over `steps`.
fn reduction_read(steps: &[LaneOp], combine: &[IntOp], k: u64) -> (Module, ValueId, ValueId) {
    let mut b = Build::ps(Width::W64);
    let mut r = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    for (i, step) in steps.iter().enumerate() {
        let a = match step {
            LaneOp::Permlane16 { .. } => args(&[r, zero, zero]),
            LaneOp::Swizzle(_) => args(&[r]),
            _ => args(&[r, zero]),
        };
        let moved = b.value(0, Ty::U32, Op::Lane(*step, a));
        let op = combine.get(i).copied().unwrap_or(IntOp::Min { signed: false });
        r = b.value(0, Ty::U32, Op::Int(op, args(&[r, moved])));
    }
    let lane = b.value(0, Ty::U32, Op::Bits(k));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[r, lane])));
    b.effect(0, |after| export(after, read));
    b.m.verify().unwrap();
    (b.m, r, read)
}
fn half_uniform(m: &Module, x: ValueId) -> bool {
    let dep = Dependence::analyze(m, Mode::Halves);
    HalfClasses::new(m, &dep.reach, &dep.writes).settled(x)
}
/// Distinct lane classes of `x` over a pixel half.
fn half_classes(m: &Module, x: ValueId) -> usize {
    let dep = Dependence::analyze(m, Mode::Halves);
    HalfClasses::new(m, &dep.reach, &dep.writes).distinct(x)
}
/// `x < user` over the covered lanes: a mask that may be empty.
fn live_lanes(b: &mut Build, at: usize) -> ValueId {
    let x = b.value(at, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let user = b.value(at, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lt = b.value(at, Ty::BOOL, cmp_lt(x, user));
    let ballot = b.value(at, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    b.value(at, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])))
}
/// 9cff/a6e1 waterfall: EXEC `p = Phi(live, rest)`, `rest = FromBits(Bitcast(Compose[Phi(Half lo), Phi(Half hi)])) & !done`; `swap` composes the halves crossed.
fn waterfall(swap: bool) -> (Module, ValueId, usize) {
    let mut b = Build::ps(Width::W64);
    let live = live_lanes(&mut b, 0);
    let (head, exit) = (b.block(), b.block());
    b.jump(0, head);
    b.effect_phi(head);
    let p = b.phi(head, Ty::Mask);
    let lo = b.phi(head, Ty::U32);
    let hi = b.phi(head, Ty::U32);
    b.m.blocks[head].exec = ExecMask(p);
    let half = |b: &mut Build, at: usize, x: ValueId, high: bool| b.value(at, Ty::U32, Op::Mask(MaskOp::Half { high }, args(&[x])));
    let (lo0, hi0) = (half(&mut b, 0, live, false), half(&mut b, 0, live, true));
    let words = if swap { vec![hi, lo] } else { vec![lo, hi] };
    let pair = b.value(head, Ty::V(Scalar::U32, 2), Op::Compose(words));
    let bits = b.value(head, Ty::U64, Op::Bitcast(pair));
    let carried = b.value(head, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[bits])));
    let x = b.value(head, Ty::U32, Op::Sys(SysValue::FragCoord(1)));
    let eq = b.value(head, Ty::BOOL, cmp_eq(x, x));
    let hit = b.value(head, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
    let done = b.value(head, Ty::Mask, Op::Mask(MaskOp::And, args(&[p, hit])));
    let rest = b.value(head, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[carried, done])));
    let (lo1, hi1) = (half(&mut b, head, rest, false), half(&mut b, head, rest, true));
    let again = b.value(head, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[rest])));
    b.branch(head, again, head, exit);
    b.set_phi(p, vec![(edge_id(0, 0), live), (edge_id(head, 0), rest)]);
    b.set_phi(lo, vec![(edge_id(0, 0), lo0), (edge_id(head, 0), lo1)]);
    b.set_phi(hi, vec![(edge_id(0, 0), hi0), (edge_id(head, 0), hi1)]);
    b.effect_phi(exit);
    b.close_effect_phis();
    b.m.verify().unwrap_or_else(|e| panic!("{e:?}"));
    (b.m, p, head)
}

#[test]
fn hazard_pairs_with_mixed_rw_lds_global_and_all_reads() {
    let global_load = |after: EffectId, addr: ValueId| {
        let Op::Mem(mut a) = global_store(after, addr, addr) else { unreachable!() };
        a.op = MemOp::Load;
        a.data = Args::new(&[]);
        a.result = Some(Ty::U32);
        Op::Mem(a)
    };

    let mut ro = Build::cs(Width::W64, [64, 1, 1]);
    let r_user = ro.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let r_zero = ro.value(0, Ty::U32, Op::Bits(0));
    let ro_l1 = ro.effect(0, |a| lds_load(a, r_user));
    let ro_vl1 = ro.value(0, Ty::U32, Op::Loaded(EffectId(ro_l1)));
    let ro_l2 = ro.effect(0, |a| lds_load(a, r_user));
    let ro_vl2 = ro.value(0, Ty::U32, Op::Loaded(EffectId(ro_l2)));
    let ro_g1 = ro.effect(0, |a| global_load(a, r_user));
    let ro_vg1 = ro.value(0, Ty::U32, Op::Loaded(EffectId(ro_g1)));
    let ro_g2 = ro.effect(0, |a| global_load(a, r_user));
    let ro_vg2 = ro.value(0, Ty::U32, Op::Loaded(EffectId(ro_g2)));
    let ro_s1 = ro.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[ro_vl1, ro_vl2])));
    let ro_s2 = ro.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[ro_vg1, ro_vg2])));
    let ro_sum = ro.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[ro_s1, ro_s2])));
    let ro_cond = ro.value(0, Ty::BOOL, cmp_eq(ro_sum, r_zero));
    let yes = ro.block();
    let no = ro.block();
    ro.branch(0, ro_cond, yes, no);
    ro.effect_phi(yes);
    ro.effect_phi(no);
    ro.close_effect_phis();
    ro.m.verify().unwrap();
    let ro_dep = Dependence::analyze(&ro.m, Mode::Halves);
    assert!(ro_dep.observed[ro_l1.index()] && ro_dep.observed[ro_l2.index()]);
    assert!(ro_dep.observed[ro_g1.index()] && ro_dep.observed[ro_g2.index()]);
    assert!(hazard_pairs_with(&ro.m, &ro_dep.observed, &ro_dep.reach, Some(&ro_dep.varying)).is_empty());

    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let lds_r1 = b.effect(0, |a| lds_load(a, user));
    let v_lr1 = b.value(0, Ty::U32, Op::Loaded(EffectId(lds_r1)));
    let glb_r1 = b.effect(0, |a| global_load(a, user));
    let v_gr1 = b.value(0, Ty::U32, Op::Loaded(EffectId(glb_r1)));
    let lds_w1 = b.effect(0, |a| lds_store(a, user, lane));
    let glb_w1 = b.effect(0, |a| global_store(a, user, lane));
    let lds_r2 = b.effect(0, |a| lds_load(a, user));
    let v_lr2 = b.value(0, Ty::U32, Op::Loaded(EffectId(lds_r2)));
    let glb_r2 = b.effect(0, |a| global_load(a, user));
    let v_gr2 = b.value(0, Ty::U32, Op::Loaded(EffectId(glb_r2)));
    let s1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[v_lr1, v_lr2])));
    let s2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s1, lane])));
    let lds_w2 = b.effect(0, |a| lds_store(a, user, s2));
    let g1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[v_gr1, v_gr2])));
    let g2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[g1, lane])));
    let glb_w2 = b.effect(0, |a| global_store(a, user, g2));
    b.m.verify().unwrap();
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    let pairs = hazard_pairs_with(&b.m, &dep.observed, &dep.reach, Some(&dep.varying));
    assert_eq!(
        pairs,
        vec![
            (lds_r1, lds_w1),
            (lds_r1, lds_w2),
            (glb_r1, glb_w1),
            (glb_r1, glb_w2),
            (lds_w1, lds_w1),
            (lds_w1, lds_r2),
            (lds_w1, lds_w2),
            (glb_w1, glb_r2),
            (glb_w1, glb_w2),
            (lds_r2, lds_w2),
            (glb_r2, glb_w2),
            (lds_w2, lds_w2),
        ]
    );
}

#[test]
fn pin_peels_pure_descriptor_host_ops() {
    use crate::v2::ir::{HostField, HostOp, PushKey};

    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let slot = b.value(0, Ty::U32, Op::Bits(7));
    let idx = b.value(0, Ty::U32, Op::Bits(2));
    let ops = [
        b.value(0, Ty::U32, Op::Host(HostOp::BufferLen { slot, ro: true })),
        b.value(0, Ty::U32, Op::Host(HostOp::SamplerHeapSlot { index: idx })),
        b.value(0, Ty::U32, Op::Host(HostOp::PushWord { key: PushKey::QuadMask })),
        b.value(0, Ty::U32, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap })),
        b.value(0, Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry: 1, word: 4 })),
        b.value(0, Ty::U32, Op::Host(HostOp::HeapWord { base: slot, index: idx, word: 4 })),
    ];
    for id in ops {
        assert_eq!(pin(&b.m, LaneSet::At(0), id), Pin::Peel);
    }
}

#[test]
fn pure_exec_skip_if_descriptor_phi_bound_pending_and_fail_closed() {
    use crate::v2::cfg::StructuredNode;

    for case in ["bound_select", "pending_andn2", "pending_leaked"] {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let c10 = b.value(0, Ty::U32, Op::Bits(10));
        let lt = b.value(0, Ty::BOOL, cmp_lt(lid, c10));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
        let mask_e = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
        let d0 = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: ResourceType::Cbv }));
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask_e])));
        let taken = b.block();
        let m1 = b.block();
        b.m.blocks[taken].exec = ExecMask(mask_e);
        b.branch(0, any, taken, m1);
        b.effect_phi(taken);
        let d1 = b.value(taken, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 1, kind: ResourceType::Cbv }));
        let taken_desc = if case == "bound_select" {
            let lb = b.value(taken, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask_e])));
            b.value(taken, Ty::Desc(DescKind::Buffer), Op::Select { condition: lb, yes: d1, no: d0 })
        } else {
            d1
        };
        b.jump(taken, m1);
        b.effect_phi(m1);
        let skip_arm = if case == "bound_select" { DescriptorArm::Bound(d0) } else { DescriptorArm::Pending("skip") };
        let d_m1 = b.value(
            m1,
            Ty::Desc(DescKind::Buffer),
            Op::DescriptorPhi(vec![(edge_id(taken, 0), DescriptorArm::Bound(taken_desc)), (edge_id(0, 1), skip_arm)]),
        );
        let (use_blk, use_desc) = if case == "pending_andn2" {
            let comp = b.value(m1, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[ValueId(0), mask_e])));
            let any_comp = b.value(m1, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[comp])));
            let else_blk = b.block();
            let m2 = b.block();
            b.m.blocks[else_blk].exec = ExecMask(comp);
            b.branch(m1, any_comp, else_blk, m2);
            b.effect_phi(else_blk);
            let d2 = b.value(else_blk, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 2, kind: ResourceType::Cbv }));
            b.jump(else_blk, m2);
            b.effect_phi(m2);
            let d_m2 = b.value(
                m2,
                Ty::Desc(DescKind::Buffer),
                Op::DescriptorPhi(vec![
                    (edge_id(else_blk, 0), DescriptorArm::Bound(d2)),
                    (edge_id(m1, 1), DescriptorArm::Bound(d_m1)),
                ]),
            );
            b.m.regions = vec![
                StructuredNode::If {
                    header: BlockId(0),
                    yes: vec![StructuredNode::Block(BlockId(taken))],
                    no: vec![],
                    merge: BlockId(m1),
                },
                StructuredNode::If {
                    header: BlockId(m1),
                    yes: vec![StructuredNode::Block(BlockId(else_blk))],
                    no: vec![],
                    merge: BlockId(m2),
                },
                StructuredNode::Return(BlockId(m2)),
            ];
            (m2, d_m2)
        } else {
            b.m.regions = vec![
                StructuredNode::If {
                    header: BlockId(0),
                    yes: vec![StructuredNode::Block(BlockId(taken))],
                    no: vec![],
                    merge: BlockId(m1),
                },
                StructuredNode::Return(BlockId(m1)),
            ];
            (m1, d_m1)
        };
        let two = b.value(use_blk, Ty::U32, Op::Bits(2));
        let addr = b.value(use_blk, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        let ld = b.effect(use_blk, |a| buffer_load(a, use_desc, addr, ValueId(0), false));
        let lv = b.value(use_blk, Ty::U32, Op::Loaded(EffectId(ld)));
        b.effect(use_blk, |a| lds_store(a, addr, lv));
        b.m.lds_bytes = 256;
        b.close_effect_phis();
        b.m.verify().unwrap_or_else(|e| panic!("{case}: {e:?}"));
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let expect_pure = case != "pending_leaked";
        assert_eq!(dep.pure_skip_anys.contains(&any), expect_pure, "{case}: {:?}", dep.obstacles);
        if case == "bound_select" {
            assert!(dep.independent(), "{case}: {:?}", dep.obstacles);
        } else if !expect_pure {
            assert!(!dep.independent(), "{case}: leaked Pending DescriptorPhi must fail closed");
        }
    }
}

#[test]
fn pure_exec_skip_if_complementary_andn2_data_phi() {
    use crate::v2::cfg::StructuredNode;

    for matching_sub in [true, false] {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let c10 = b.value(0, Ty::U32, Op::Bits(10));
        let c20 = b.value(0, Ty::U32, Op::Bits(20));
        let lt10 = b.value(0, Ty::BOOL, cmp_lt(lid, c10));
        let lt20 = b.value(0, Ty::BOOL, cmp_lt(lid, c20));
        let b10 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt10])));
        let b20 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt20])));
        let mask_e = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), b10])));
        let other = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), b20])));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask_e])));
        let taken = b.block();
        let merge = b.block();
        b.m.blocks[taken].exec = ExecMask(mask_e);
        b.branch(0, any, taken, merge);
        b.effect_phi(taken);
        let v1 = b.value(taken, Ty::U32, Op::Int(IntOp::Add, args(&[lid, c10])));
        b.jump(taken, merge);
        b.effect_phi(merge);
        let x_m = b.phi(merge, Ty::U32);
        b.set_phi(x_m, vec![(edge_id(taken, 0), v1), (edge_id(0, 1), zero)]);
        let sub = if matching_sub { mask_e } else { other };
        let comp = b.value(merge, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[ValueId(0), sub])));
        let lb_comp = b.value(merge, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[comp])));
        let c99 = b.value(merge, Ty::U32, Op::Bits(99));
        let merged = b.value(merge, Ty::U32, Op::Select { condition: lb_comp, yes: c99, no: x_m });
        let two = b.value(merge, Ty::U32, Op::Bits(2));
        let addr = b.value(merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        b.effect(merge, |a| lds_store(a, addr, merged));
        b.m.lds_bytes = 256;
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(taken))],
                no: vec![],
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        assert_eq!(dep.pure_skip_anys.contains(&any), matching_sub, "matching_sub={matching_sub}: {:?}", dep.obstacles);
        assert_eq!(dep.independent(), matching_sub, "matching_sub={matching_sub}: {:?}", dep.obstacles);
    }
}

#[test]
fn pure_exec_skip_if_mask_phi_and_bitcast_bits() {
    use crate::v2::cfg::StructuredNode;

    for subset_skip in [true, false] {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let c10 = b.value(0, Ty::U32, Op::Bits(10));
        let lt10 = b.value(0, Ty::BOOL, cmp_lt(lid, c10));
        let b10 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt10])));
        let mask_e = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), b10])));
        let f_one = b.value(0, Ty::F32, Op::Bits(0x3f80_0000));
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask_e])));
        let taken = b.block();
        let merge = b.block();
        b.m.blocks[taken].exec = ExecMask(mask_e);
        b.branch(0, any, taken, merge);
        b.effect_phi(taken);
        let c5 = b.value(taken, Ty::U32, Op::Bits(5));
        let lt5 = b.value(taken, Ty::BOOL, cmp_lt(lid, c5));
        let b5 = b.value(taken, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt5])));
        let sub_mask = b.value(taken, Ty::Mask, Op::Mask(MaskOp::And, args(&[mask_e, b5])));
        let u_one = b.value(taken, Ty::U32, Op::Bits(0x3f80_0000));
        let lb_e = b.value(taken, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask_e])));
        let sel_u = b.value(taken, Ty::U32, Op::Select { condition: lb_e, yes: lid, no: u_one });
        let taken_f = b.value(taken, Ty::F32, Op::Bitcast(sel_u));
        b.jump(taken, merge);
        b.effect_phi(merge);
        let m_phi = b.phi(merge, Ty::Mask);
        let f_phi = b.phi(merge, Ty::F32);
        let skip_mask = if subset_skip { mask_e } else { ValueId(0) };
        b.set_phi(m_phi, vec![(edge_id(taken, 0), sub_mask), (edge_id(0, 1), skip_mask)]);
        b.set_phi(f_phi, vec![(edge_id(taken, 0), taken_f), (edge_id(0, 1), f_one)]);
        let lb_m = b.value(merge, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m_phi])));
        let f_u = b.value(merge, Ty::U32, Op::Bitcast(f_phi));
        let zero = b.value(merge, Ty::U32, Op::Bits(0));
        let out = b.value(merge, Ty::U32, Op::Select { condition: lb_m, yes: f_u, no: zero });
        let two = b.value(merge, Ty::U32, Op::Bits(2));
        let addr = b.value(merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        b.effect(merge, |a| lds_store(a, addr, out));
        b.m.lds_bytes = 256;
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(taken))],
                no: vec![],
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        assert_eq!(dep.pure_skip_anys.contains(&any), subset_skip, "subset_skip={subset_skip}: {:?}", dep.obstacles);
        assert_eq!(dep.independent(), subset_skip, "subset_skip={subset_skip}: {:?}", dep.obstacles);
    }
}

#[test]
fn pure_exec_skip_loop_invariant_descriptor_bitcast_phi_and_fail_closed() {
    use crate::v2::cfg::StructuredNode;

    for case in ["inv_desc", "bitcast_phi", "varying_val", "varying_desc"] {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let (hdr, cont, brk, merge) = (b.block(), b.block(), b.block(), b.block());
        b.jump(0, hdr);
        b.effect_phi(hdr);
        let hdr_exec = b.phi(hdr, Ty::Mask);
        let iter = b.phi(hdr, Ty::U32);
        let acc = b.phi(hdr, Ty::U32);
        b.m.blocks[hdr].exec = ExecMask(hdr_exec);
        let desc_idx = if case == "varying_desc" { iter } else { user };
        let desc = b.value(
            hdr,
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table {
                slot: 0,
                index: desc_idx,
                kind: ResourceType::Cbv,
                bounds: TableBounds::Unknown,
            }),
        );
        let next_iter = b.value(hdr, Ty::U32, Op::Int(IntOp::Add, args(&[iter, one])));
        let keep = b.value(hdr, Ty::BOOL, cmp_lt(next_iter, lid));
        let ballot = b.value(hdr, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[keep])));
        let next_exec = b.value(hdr, Ty::Mask, Op::Mask(MaskOp::And, args(&[hdr_exec, ballot])));
        let lb_next = b.value(hdr, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[next_exec])));
        let acc_upd = b.value(hdr, Ty::U32, Op::Int(IntOp::Add, args(&[acc, one])));
        let acc_next = b.value(hdr, Ty::U32, Op::Select { condition: lb_next, yes: acc_upd, no: acc });
        let any = b.value(hdr, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[next_exec])));
        b.branch(hdr, any, cont, brk);
        b.m.blocks[cont].exec = ExecMask(next_exec);
        b.effect_phi(cont);
        b.jump(cont, hdr);
        b.m.blocks[brk].exec = ExecMask(hdr_exec);
        b.effect_phi(brk);
        let acc_f32 = b.value(brk, Ty::F32, Op::Bitcast(acc));
        b.jump(brk, merge);
        b.set_phi(hdr_exec, vec![(edge_id(0, 0), ValueId(0)), (edge_id(cont, 0), next_exec)]);
        b.set_phi(iter, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next_iter)]);
        b.set_phi(acc, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), acc_next)]);
        b.effect_phi(merge);
        let two = b.value(merge, Ty::U32, Op::Bits(2));
        let addr = b.value(merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        let out = match case {
            "inv_desc" | "varying_desc" => {
                let ld = b.effect(merge, |a| buffer_load(a, desc, addr, ValueId(0), false));
                b.value(merge, Ty::U32, Op::Loaded(EffectId(ld)))
            }
            "bitcast_phi" => b.value(merge, Ty::U32, Op::Bitcast(acc_f32)),
            _ => next_iter,
        };
        b.effect(merge, |a| lds_store(a, addr, out));
        b.m.lds_bytes = 256;
        b.m.regions = vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop {
                header: BlockId(hdr),
                body: vec![StructuredNode::Continue(BlockId(cont))],
                exit: vec![StructuredNode::Block(BlockId(brk))],
                continuing: BlockId(cont),
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap_or_else(|e| panic!("{case}: {e:?}"));
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let expect_pure = matches!(case, "inv_desc" | "bitcast_phi");
        assert_eq!(dep.pure_skip_anys.contains(&any), expect_pure, "{case}: {:?}", dep.obstacles);
        assert_eq!(dep.independent(), expect_pure, "{case}: {:?}", dep.obstacles);
    }
}

#[test]
fn pure_exec_skip_if_ballot_masked_and_unmasked_fail_closed() {
    use crate::v2::cfg::StructuredNode;

    for case in ["and", "andn2", "lane_bit", "unmasked_any"] {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let c10 = b.value(0, Ty::U32, Op::Bits(10));
        let lt10 = b.value(0, Ty::BOOL, cmp_lt(lid, c10));
        let b10 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt10])));
        let mask_e = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), b10])));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask_e])));
        let taken = b.block();
        let merge = b.block();
        b.m.blocks[taken].exec = ExecMask(mask_e);
        b.branch(0, any, taken, merge);
        b.effect_phi(taken);
        let v1 = b.value(taken, Ty::U32, Op::Int(IntOp::Add, args(&[lid, c10])));
        b.jump(taken, merge);
        b.effect_phi(merge);
        let x_m = b.phi(merge, Ty::U32);
        b.set_phi(x_m, vec![(edge_id(taken, 0), v1), (edge_id(0, 1), zero)]);
        let c15 = b.value(merge, Ty::U32, Op::Bits(15));
        let cmp = b.value(merge, Ty::BOOL, cmp_lt(x_m, c15));
        let ballot = b.value(merge, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[cmp])));
        let cond = match case {
            "and" => {
                let mb = b.value(merge, Ty::Mask, Op::Mask(MaskOp::And, args(&[mask_e, ballot])));
                b.value(merge, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mb])))
            }
            "andn2" => {
                let mb = b.value(merge, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[mask_e, ballot])));
                b.value(merge, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mb])))
            }
            "lane_bit" => {
                let lb = b.value(merge, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ballot])));
                let lb_e = b.value(merge, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask_e])));
                let f = b.value(merge, Ty::BOOL, Op::Bits(0));
                b.value(merge, Ty::BOOL, Op::Select { condition: lb_e, yes: lb, no: f })
            }
            _ => b.value(merge, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[ballot]))),
        };
        let one = b.value(merge, Ty::U32, Op::Bits(1));
        let out = b.value(merge, Ty::U32, Op::Select { condition: cond, yes: one, no: zero });
        let two = b.value(merge, Ty::U32, Op::Bits(2));
        let addr = b.value(merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        b.effect(merge, |a| lds_store(a, addr, out));
        b.m.lds_bytes = 256;
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(taken))],
                no: vec![],
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap_or_else(|e| panic!("{case}: {e:?}"));
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let expect_pure = case != "unmasked_any";
        assert_eq!(dep.pure_skip_anys.contains(&any), expect_pure, "{case}: {:?}", dep.obstacles);
        assert_eq!(dep.independent(), expect_pure, "{case}: {:?}", dep.obstacles);
    }
}

#[test]
fn pure_exec_skip_if_extract_bitcast_select_compose_and_width_mismatch() {
    use crate::v2::cfg::StructuredNode;

    for case in ["u32x2", "u16x4", "mixed_u16_u32_u16"] {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let c10 = b.value(0, Ty::U32, Op::Bits(10));
        let lt10 = b.value(0, Ty::BOOL, cmp_lt(lid, c10));
        let b10 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt10])));
        let mask_e = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), b10])));
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask_e])));
        let taken = b.block();
        let merge = b.block();
        b.m.blocks[taken].exec = ExecMask(mask_e);
        b.branch(0, any, taken, merge);
        b.effect_phi(taken);
        let lb_e = b.value(taken, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask_e])));
        let other_u64 = b.value(taken, Ty::U64, Op::Bits(0x1122_3344_5566_7788));
        let (taken_val, skip_val) = match case {
            "u32x2" => {
                let comp = b.value(taken, Ty::V(Scalar::U32, 2), Op::Compose(vec![lid, user]));
                let bc_in = b.value(taken, Ty::U64, Op::Bitcast(comp));
                let sel = b.value(taken, Ty::U64, Op::Select { condition: lb_e, yes: other_u64, no: bc_in });
                let bc_out = b.value(taken, Ty::V(Scalar::U32, 2), Op::Bitcast(sel));
                let ex1 = b.value(taken, Ty::U32, Op::Extract { value: bc_out, index: 1 });
                (ex1, user)
            }
            "u16x4" => {
                let w16 = b.value(taken, Ty::U16, Op::Bits(7));
                let comp = b.value(taken, Ty::V(Scalar::U16, 4), Op::Compose(vec![w16, w16, w16, w16]));
                let bc_in = b.value(taken, Ty::U64, Op::Bitcast(comp));
                let sel = b.value(taken, Ty::U64, Op::Select { condition: lb_e, yes: other_u64, no: bc_in });
                let bc_out = b.value(taken, Ty::V(Scalar::U32, 2), Op::Bitcast(sel));
                let ex0 = b.value(taken, Ty::U32, Op::Extract { value: bc_out, index: 0 });
                (ex0, lid)
            }
            _ => {
                let w16 = b.value(taken, Ty::U16, Op::Bits(7));
                let comp = b.value(taken, Ty::U64, Op::Compose(vec![w16, lid, w16]));
                let sel = b.value(taken, Ty::U64, Op::Select { condition: lb_e, yes: other_u64, no: comp });
                let bc_out = b.value(taken, Ty::V(Scalar::U32, 2), Op::Bitcast(sel));
                let ex1 = b.value(taken, Ty::U32, Op::Extract { value: bc_out, index: 1 });
                (ex1, lid)
            }
        };
        b.jump(taken, merge);
        b.effect_phi(merge);
        let out_phi = b.phi(merge, Ty::U32);
        b.set_phi(out_phi, vec![(edge_id(taken, 0), taken_val), (edge_id(0, 1), skip_val)]);
        let two = b.value(merge, Ty::U32, Op::Bits(2));
        let addr = b.value(merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        b.effect(merge, |a| lds_store(a, addr, out_phi));
        b.m.lds_bytes = 256;
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(taken))],
                no: vec![],
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap_or_else(|e| panic!("{case}: {e:?}"));
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let expect_pure = case == "u32x2";
        assert_eq!(dep.pure_skip_anys.contains(&any), expect_pure, "{case}: {:?}", dep.obstacles);
        assert_eq!(dep.independent(), expect_pure, "{case}: {:?}", dep.obstacles);
    }
}

#[test]
fn pure_exec_skip_loop_escaping_bitcast_preserving_u32_hdr_phi() {
    use crate::v2::cfg::StructuredNode;

    for invariant_backedge in [true, false] {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let (hdr, cont, brk, merge) = (b.block(), b.block(), b.block(), b.block());
        b.jump(0, hdr);
        b.effect_phi(hdr);
        let hdr_exec = b.phi(hdr, Ty::Mask);
        let iter = b.phi(hdr, Ty::U32);
        let u32_phi = b.phi(hdr, Ty::U32);
        let pair_hi = b.phi(hdr, Ty::U32);
        b.m.blocks[hdr].exec = ExecMask(hdr_exec);
        let next_iter = b.value(hdr, Ty::U32, Op::Int(IntOp::Add, args(&[iter, one])));
        let keep = b.value(hdr, Ty::BOOL, cmp_lt(next_iter, lid));
        let ballot = b.value(hdr, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[keep])));
        let next_exec = b.value(hdr, Ty::Mask, Op::Mask(MaskOp::And, args(&[hdr_exec, ballot])));
        let lb_next = b.value(hdr, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[next_exec])));
        let comp = b.value(hdr, Ty::V(Scalar::U32, 2), Op::Compose(vec![u32_phi, pair_hi]));
        let bc_in = b.value(hdr, Ty::U64, Op::Bitcast(comp));
        let upd_u64 = b.value(hdr, Ty::U64, Op::Bits(0x1234_5678_9abc_def0));
        let sel_u64 = b.value(hdr, Ty::U64, Op::Select { condition: lb_next, yes: upd_u64, no: bc_in });
        let bc_out = b.value(hdr, Ty::V(Scalar::U32, 2), Op::Bitcast(sel_u64));
        let u32_next = b.value(hdr, Ty::U32, Op::Extract { value: bc_out, index: 0 });
        let hi_next = b.value(hdr, Ty::U32, Op::Extract { value: bc_out, index: 1 });
        let u32_back = if invariant_backedge { u32_next } else { next_iter };
        let esc_f32 = b.value(hdr, Ty::F32, Op::Bitcast(u32_phi));
        let any = b.value(hdr, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[next_exec])));
        b.branch(hdr, any, cont, brk);
        b.m.blocks[cont].exec = ExecMask(next_exec);
        b.effect_phi(cont);
        b.jump(cont, hdr);
        b.m.blocks[brk].exec = ExecMask(hdr_exec);
        b.effect_phi(brk);
        b.jump(brk, merge);
        b.set_phi(hdr_exec, vec![(edge_id(0, 0), ValueId(0)), (edge_id(cont, 0), next_exec)]);
        b.set_phi(iter, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next_iter)]);
        b.set_phi(u32_phi, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), u32_back)]);
        b.set_phi(pair_hi, vec![(edge_id(0, 0), one), (edge_id(cont, 0), hi_next)]);
        b.effect_phi(merge);
        let out = b.value(merge, Ty::U32, Op::Bitcast(esc_f32));
        let two = b.value(merge, Ty::U32, Op::Bits(2));
        let addr = b.value(merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        b.effect(merge, |a| lds_store(a, addr, out));
        b.m.lds_bytes = 256;
        b.m.regions = vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop {
                header: BlockId(hdr),
                body: vec![StructuredNode::Continue(BlockId(cont))],
                exit: vec![StructuredNode::Block(BlockId(brk))],
                continuing: BlockId(cont),
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap_or_else(|e| panic!("invariant_backedge={invariant_backedge}: {e:?}"));
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        assert_eq!(dep.pure_skip_anys.contains(&any), invariant_backedge, "invariant_backedge={invariant_backedge}: {:?}", dep.obstacles);
        assert_eq!(dep.independent(), invariant_backedge, "invariant_backedge={invariant_backedge}: {:?}", dep.obstacles);
    }
}

#[test]
fn pure_exec_skip_if_or_xor_select_submasks_and_fail_closed() {
    use crate::v2::cfg::StructuredNode;

    for wg_x in [64, 48] {
        for (case, expect_pure) in [
            ("or_ok", true),
            ("xor_ok", true),
            ("select_ok", true),
            ("or_bad", false),
            ("xor_bad", false),
            ("select_bad", false),
            ("select_guarded_bad", false),
        ] {
            let mut b = Build::cs(Width::W64, [wg_x, 1, 1]);
            let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
            let c0 = b.value(0, Ty::U32, Op::Bits(0));
            let c4 = b.value(0, Ty::U32, Op::Bits(4));
            let c8 = b.value(0, Ty::U32, Op::Bits(8));
            let c10 = b.value(0, Ty::U32, Op::Bits(10));
            let c20 = b.value(0, Ty::U32, Op::Bits(20));
            let lt10 = b.value(0, Ty::BOOL, cmp_lt(lid, c10));
            let b10 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt10])));
            let mask_e = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), b10])));
            let lt4 = b.value(0, Ty::BOOL, cmp_lt(lid, c4));
            let ba = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt4])));
            let lt8 = b.value(0, Ty::BOOL, cmp_lt(lid, c8));
            let bb = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt8])));
            let lt20 = b.value(0, Ty::BOOL, cmp_lt(lid, c20));
            let other_ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt20])));
            let cond = b.value(0, Ty::BOOL, cmp_eq(user, c0));
            let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask_e])));
            let taken = b.block();
            let inner = b.block();
            let merge = b.block();
            b.m.blocks[taken].exec = ExecMask(mask_e);
            b.branch(0, any, taken, merge);
            b.effect_phi(taken);
            let sub_a = b.value(taken, Ty::Mask, Op::Mask(MaskOp::And, args(&[mask_e, ba])));
            let sub_b = b.value(taken, Ty::Mask, Op::Mask(MaskOp::And, args(&[mask_e, bb])));
            let zero_m = b.value(taken, Ty::Mask, Op::Bits(0));
            let all_m = b.value(taken, Ty::Mask, Op::Bits(u64::MAX));
            let sub_mask = match case {
                "or_ok" => b.value(taken, Ty::Mask, Op::Mask(MaskOp::Or, args(&[sub_a, sub_b]))),
                "xor_ok" => b.value(taken, Ty::Mask, Op::Mask(MaskOp::Xor, args(&[sub_a, sub_b]))),
                "select_ok" => b.value(taken, Ty::Mask, Op::Select { condition: cond, yes: sub_a, no: zero_m }),
                "or_bad" => b.value(taken, Ty::Mask, Op::Mask(MaskOp::Or, args(&[sub_a, other_ballot]))),
                "xor_bad" => b.value(taken, Ty::Mask, Op::Mask(MaskOp::Xor, args(&[sub_a, all_m]))),
                "select_guarded_bad" => {
                    let sel = b.value(taken, Ty::Mask, Op::Select { condition: cond, yes: sub_a, no: zero_m });
                    b.m.values[sel.index()].guard = Some(ExecMask(mask_e));
                    sel
                }
                _ => b.value(taken, Ty::Mask, Op::Select { condition: cond, yes: sub_a, no: other_ballot }),
            };
            b.jump(taken, inner);
            b.m.blocks[inner].exec = ExecMask(sub_mask);
            b.effect_phi(inner);
            let two = b.value(inner, Ty::U32, Op::Bits(2));
            let addr = b.value(inner, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
            b.effect(inner, |a| {
                let Op::Mem(mut mem) = lds_store(a, addr, lid) else { unreachable!() };
                mem.lanes = ExecMask(sub_mask);
                Op::Mem(mem)
            });
            b.jump(inner, merge);
            b.effect_phi(merge);
            b.m.lds_bytes = 256;
            b.m.regions = vec![
                StructuredNode::If {
                    header: BlockId(0),
                    yes: vec![StructuredNode::Block(BlockId(taken)), StructuredNode::Block(BlockId(inner))],
                    no: vec![],
                    merge: BlockId(merge),
                },
                StructuredNode::Return(BlockId(merge)),
            ];
            b.close_effect_phis();
            b.m.verify().unwrap_or_else(|e| panic!("wg_x={wg_x} {case}: {e:?}"));
            let dep = Dependence::analyze(&b.m, Mode::Halves);
            assert_eq!(dep.pure_skip_anys.contains(&any), expect_pure, "wg_x={wg_x} {case}: {:?}", dep.obstacles);
            assert_eq!(dep.independent(), expect_pure, "wg_x={wg_x} {case}: {:?}", dep.obstacles);
        }
    }
}

#[test]
fn pure_exec_skip_if_mask_within_entry_or_xor_select_and_fail_closed() {
    use crate::v2::cfg::StructuredNode;

    for wg_x in [64, 48] {
        let whole_group = wg_x % 64 == 0;
        for (case, within_entry) in [
            ("or_ok", true),
            ("xor_ok", true),
            ("select_ok", true),
            ("or_unlaunched", false),
            ("xor_unlaunched", false),
            ("select_unlaunched", false),
        ] {
            let mut b = Build::cs(Width::W64, [wg_x, 1, 1]);
            let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
            let c0 = b.value(0, Ty::U32, Op::Bits(0));
            let c4 = b.value(0, Ty::U32, Op::Bits(4));
            let c8 = b.value(0, Ty::U32, Op::Bits(8));
            let lt4 = b.value(0, Ty::BOOL, cmp_lt(lid, c4));
            let ba = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt4])));
            let lt8 = b.value(0, Ty::BOOL, cmp_lt(lid, c8));
            let bb = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt8])));
            let sub_a = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ba])));
            let sub_b = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bb])));
            let zero_m = b.value(0, Ty::Mask, Op::Bits(0));
            let all_m = b.value(0, Ty::Mask, Op::Bits(u64::MAX));
            let cond = b.value(0, Ty::BOOL, cmp_eq(user, c0));
            let mask_e = match case {
                "or_ok" => b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[sub_a, sub_b]))),
                "xor_ok" => b.value(0, Ty::Mask, Op::Mask(MaskOp::Xor, args(&[sub_a, sub_b]))),
                "select_ok" => b.value(0, Ty::Mask, Op::Select { condition: cond, yes: sub_a, no: zero_m }),
                "or_unlaunched" => b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[sub_a, all_m]))),
                "xor_unlaunched" => b.value(0, Ty::Mask, Op::Mask(MaskOp::Xor, args(&[sub_a, all_m]))),
                _ => b.value(0, Ty::Mask, Op::Select { condition: cond, yes: sub_a, no: all_m }),
            };
            let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask_e])));
            let taken = b.block();
            let merge = b.block();
            b.m.blocks[taken].exec = ExecMask(mask_e);
            b.branch(0, any, taken, merge);
            b.effect_phi(taken);
            let two = b.value(taken, Ty::U32, Op::Bits(2));
            let addr = b.value(taken, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
            b.effect(taken, |a| {
                let Op::Mem(mut mem) = lds_store(a, addr, lid) else { unreachable!() };
                mem.lanes = ExecMask(mask_e);
                Op::Mem(mem)
            });
            b.jump(taken, merge);
            b.effect_phi(merge);
            b.m.lds_bytes = 256;
            b.m.regions = vec![
                StructuredNode::If {
                    header: BlockId(0),
                    yes: vec![StructuredNode::Block(BlockId(taken))],
                    no: vec![],
                    merge: BlockId(merge),
                },
                StructuredNode::Return(BlockId(merge)),
            ];
            b.close_effect_phis();
            b.m.verify().unwrap_or_else(|e| panic!("wg_x={wg_x} {case}: {e:?}"));
            let dep = Dependence::analyze(&b.m, Mode::Halves);
            let expect_pure = whole_group || within_entry;
            assert_eq!(dep.pure_skip_anys.contains(&any), expect_pure, "wg_x={wg_x} {case}: {:?}", dep.obstacles);
            assert_eq!(dep.independent(), expect_pure, "wg_x={wg_x} {case}: {:?}", dep.obstacles);
        }
    }
}

#[test]
fn mask_sub_rejects_tentative_cycle_pollution() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let c10 = b.value(0, Ty::U32, Op::Bits(10));
    let lt10 = b.value(0, Ty::BOOL, cmp_lt(lid, c10));
    let b10 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt10])));
    let mask_e = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), b10])));
    let zero_m = b.value(0, Ty::Mask, Op::Bits(0));
    let (hdr, exit) = (b.block(), b.block());
    b.jump(0, hdr);
    b.effect_phi(hdr);
    let p = b.phi(hdr, Ty::Mask);
    let q = b.value(hdr, Ty::Mask, Op::Mask(MaskOp::Or, args(&[p, zero_m])));
    let root = b.value(hdr, Ty::Mask, Op::Mask(MaskOp::And, args(&[p, q])));
    let any = b.value(hdr, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[root])));
    b.branch(hdr, any, hdr, exit);
    b.set_phi(p, vec![(edge_id(hdr, 0), q), (edge_id(0, 0), ValueId(0))]);
    b.effect_phi(exit);
    b.close_effect_phis();
    b.m.verify().unwrap();
    assert!(!mask_sub(&b.m, root, mask_e));
}
