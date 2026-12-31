use super::*;
use crate::v2::contracts::{WaveLowering, WavePlan};
use crate::v2::host::Image;
use crate::v2::ir::{
    Address, EffectId, ExecMask, FxMap, Input, MemAccess, MemFlags, MemOp, MemSpace, Scalar, SysValue, Width,
};
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::{Build, args, caps, cmp_lt, lds_store, options};

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn native_plan() -> WavePlan {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    b.effect(0, |a| lds_store(a, lid, lid));
    b.m.lds_bytes = 128;
    WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap())
}

fn native_host(b: Build) -> HostModule {
    HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::Native(Width::W32),
        physical: Some([32, 1, 1]),
        chunks: 1,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    }
}

fn bool_and(b: &mut Build, lhs: ValueId, rhs: ValueId) -> ValueId {
    b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs, rhs: Some(rhs) }))
}

fn bool_or(b: &mut Build, lhs: ValueId, rhs: ValueId) -> ValueId {
    b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs, rhs: Some(rhs) }))
}

fn bool_not(b: &mut Build, lhs: ValueId) -> ValueId {
    b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }))
}

#[test]
fn simplify_collapses_bool_chains_complements_and_absorption() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let p = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let q = b.value(0, Ty::BOOL, cmp_lt(sgpr, k4));
    let guest_values = b.m.values.len();

    let pq = bool_and(&mut b, p, q);
    let pq_p = bool_and(&mut b, pq, p);
    let p_pq = bool_and(&mut b, p, pq);

    let p_or_q = bool_or(&mut b, p, q);
    let porq_p = bool_or(&mut b, p_or_q, p);

    let not_p = bool_not(&mut b, p);
    let contra = bool_and(&mut b, pq, not_p);
    let tauto = bool_or(&mut b, p, not_p);

    let abs_and = bool_and(&mut b, p, p_or_q);
    let abs_or = bool_or(&mut b, p, pq);

    let s1 = b.value(0, Ty::U32, Op::Select { condition: pq_p, yes: lid, no: k4 });
    let s2 = b.value(0, Ty::U32, Op::Select { condition: p_pq, yes: sgpr, no: k4 });
    let s3 = b.value(0, Ty::U32, Op::Select { condition: porq_p, yes: lid, no: sgpr });
    let s4 = b.value(0, Ty::U32, Op::Select { condition: contra, yes: lid, no: k4 });
    let s5 = b.value(0, Ty::U32, Op::Select { condition: tauto, yes: lid, no: k4 });
    let s6 = b.value(0, Ty::U32, Op::Select { condition: abs_and, yes: lid, no: sgpr });
    let s7 = b.value(0, Ty::U32, Op::Select { condition: abs_or, yes: sgpr, no: lid });

    b.effect(0, |a| lds_store(a, s1, s2));
    b.effect(0, |a| lds_store(a, s3, s4));
    b.effect(0, |a| lds_store(a, s5, s6));
    b.effect(0, |a| lds_store(a, s7, k4));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let mut host = native_host(b);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let pq_new = remap.values.kept(pq).unwrap();
    let porq_new = remap.values.kept(p_or_q).unwrap();
    let p_new = remap.values.kept(p).unwrap();
    let lid_new = remap.values.kept(lid).unwrap();
    let k4_new = remap.values.kept(k4).unwrap();

    assert_eq!(remap.values.image(pq_p), Image::Replaced(pq_new));
    assert_eq!(remap.values.image(p_pq), Image::Replaced(pq_new));
    assert_eq!(remap.values.image(porq_p), Image::Replaced(porq_new));
    assert_eq!(remap.values.image(s4), Image::Replaced(k4_new));
    assert_eq!(remap.values.image(s5), Image::Replaced(lid_new));
    assert_eq!(remap.values.image(abs_and), Image::Replaced(p_new));
    assert_eq!(remap.values.image(abs_or), Image::Replaced(p_new));
}

#[test]
fn simplify_collapses_select_cascades_and_bool_selects() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let c1 = b.value(0, Ty::BOOL, cmp_lt(lid, k1));
    let c2 = b.value(0, Ty::BOOL, cmp_lt(sgpr, k2));
    let guest_values = b.m.values.len();

    let t = b.value(0, Ty::BOOL, Op::Bits(1));
    let f = b.value(0, Ty::BOOL, Op::Bits(0));
    let c12 = bool_and(&mut b, c1, c2);
    let not_c1 = bool_not(&mut b, c1);

    let inner_same = b.value(0, Ty::U32, Op::Select { condition: c1, yes: lid, no: k1 });
    let outer_same = b.value(0, Ty::U32, Op::Select { condition: c1, yes: inner_same, no: sgpr });

    let inner_imp = b.value(0, Ty::U32, Op::Select { condition: c2, yes: lid, no: k1 });
    let outer_imp = b.value(0, Ty::U32, Op::Select { condition: c12, yes: inner_imp, no: sgpr });

    let inner_no = b.value(0, Ty::U32, Op::Select { condition: c12, yes: k1, no: k2 });
    let outer_no = b.value(0, Ty::U32, Op::Select { condition: c1, yes: lid, no: inner_no });

    let sel_not = b.value(0, Ty::U32, Op::Select { condition: not_c1, yes: lid, no: sgpr });

    let b_not = b.value(0, Ty::BOOL, Op::Select { condition: c1, yes: f, no: t });
    let b_and = b.value(0, Ty::BOOL, Op::Select { condition: c1, yes: c2, no: f });
    let b_or = b.value(0, Ty::BOOL, Op::Select { condition: c1, yes: t, no: c2 });
    let b_or2 = b.value(0, Ty::BOOL, Op::Select { condition: c1, yes: c1, no: c2 });
    let b_and2 = b.value(0, Ty::BOOL, Op::Select { condition: c1, yes: c2, no: c1 });

    let u1 = b.value(0, Ty::U32, Op::Select { condition: b_not, yes: lid, no: k1 });
    let u2 = b.value(0, Ty::U32, Op::Select { condition: b_and, yes: lid, no: k2 });
    let u3 = b.value(0, Ty::U32, Op::Select { condition: b_or, yes: sgpr, no: k1 });
    let u4 = b.value(0, Ty::U32, Op::Select { condition: b_or2, yes: sgpr, no: k2 });
    let u5 = b.value(0, Ty::U32, Op::Select { condition: b_and2, yes: lid, no: sgpr });

    b.effect(0, |a| lds_store(a, outer_same, outer_imp));
    b.effect(0, |a| lds_store(a, outer_no, sel_not));
    b.effect(0, |a| lds_store(a, u1, u2));
    b.effect(0, |a| lds_store(a, u3, u4));
    b.effect(0, |a| lds_store(a, u5, k1));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let mut host = native_host(b);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let c1_n = remap.values.kept(c1).unwrap();
    let c2_n = remap.values.kept(c2).unwrap();
    let c12_n = remap.values.kept(c12).unwrap();
    let lid_n = remap.values.kept(lid).unwrap();
    let sgpr_n = remap.values.kept(sgpr).unwrap();
    let k1_n = remap.values.kept(k1).unwrap();
    let k2_n = remap.values.kept(k2).unwrap();

    let resolve = |v: ValueId| match remap.values.image(v) {
        Image::Kept(n) | Image::Replaced(n) => n,
        Image::Dropped => panic!("expected {v:?} to remain live"),
    };
    assert_eq!(host.module.values[resolve(outer_same).index()].op, Op::Select { condition: c1_n, yes: lid_n, no: sgpr_n });
    assert_eq!(host.module.values[resolve(outer_imp).index()].op, Op::Select { condition: c12_n, yes: lid_n, no: sgpr_n });
    assert_eq!(host.module.values[resolve(outer_no).index()].op, Op::Select { condition: c1_n, yes: lid_n, no: k2_n });
    assert_eq!(host.module.values[resolve(sel_not).index()].op, Op::Select { condition: c1_n, yes: sgpr_n, no: lid_n });
    assert_eq!(host.module.values[resolve(u1).index()].op, Op::Select { condition: c1_n, yes: k1_n, no: lid_n });
    assert_eq!(host.module.values[resolve(b_and).index()].op, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: c1_n, rhs: Some(c2_n) }));
    assert_eq!(host.module.values[resolve(b_or).index()].op, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: c1_n, rhs: Some(c2_n) }));
    assert_eq!(host.module.values[resolve(b_or2).index()].op, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: c1_n, rhs: Some(c2_n) }));
    assert_eq!(host.module.values[resolve(b_and2).index()].op, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: c1_n, rhs: Some(c2_n) }));
    assert_eq!(remap.values.image(inner_same), Image::Dropped);
    assert_eq!(remap.values.image(inner_imp), Image::Dropped);
    assert_eq!(remap.values.image(inner_no), Image::Dropped);
}

#[test]
fn simplify_folds_int_cmp_bitcast_and_compose_extract_identities() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let vec_ld = b.effect(0, |after| {
        Op::Mem(Box::new(MemAccess {
            after,
            op: MemOp::Load,
            space: MemSpace::CodeConst,
            descriptor: None,
            sampler: None,
            address: Address::Offset { index: None, offset: Some(sgpr), soffset: None, constant: 0 },
            data: args(&[]),
            result: Some(Ty::V(Scalar::U32, 2)),
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    });
    let vec_in = b.value(0, Ty::V(Scalar::U32, 2), Op::Loaded(EffectId(vec_ld)));
    let guest_values = b.m.values.len();

    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k3 = b.value(0, Ty::U32, Op::Bits(3));
    let k5 = b.value(0, Ty::U32, Op::Bits(5));
    let k_all = b.value(0, Ty::U32, Op::Bits(u64::from(u32::MAX)));

    let add0 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k0])));
    let shr0 = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[add0, k0])));
    let or0 = b.value(0, Ty::U32, Op::Int(IntOp::Or, args(&[shr0, k0])));
    let mul1 = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[k1, or0])));
    let and_all = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[mul1, k_all])));
    let min_same = b.value(0, Ty::U32, Op::Int(IntOp::Min { signed: false }, args(&[and_all, and_all])));

    let sub_same = b.value(0, Ty::U32, Op::Int(IntOp::Sub, args(&[sgpr, sgpr])));
    let xor_same = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[sgpr, sgpr])));
    let const_add = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[k3, k5])));
    let ge_same = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Ge, signed: false }, args(&[lid, lid])));
    let lt_same = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[lid, lid])));
    let sel_ge = b.value(0, Ty::U32, Op::Select { condition: ge_same, yes: min_same, no: sgpr });
    let sel_lt = b.value(0, Ty::U32, Op::Select { condition: lt_same, yes: lid, no: sgpr });

    let f_bits = b.value(0, Ty::U32, Op::Bits(u64::from(1.0f32.to_bits())));
    let bc_const = b.value(0, Ty::F32, Op::Bitcast(f_bits));

    let pair = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lid, sgpr]));
    let ext1 = b.value(0, Ty::U32, Op::Extract { value: pair, index: 1 });
    let v0 = b.value(0, Ty::U32, Op::Extract { value: vec_in, index: 0 });
    let v1 = b.value(0, Ty::U32, Op::Extract { value: vec_in, index: 1 });
    let recomp = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![v0, v1]));

    b.effect(0, |a| lds_store(a, sel_ge, sel_lt));
    b.effect(0, |a| lds_store(a, sub_same, xor_same));
    b.effect(0, |a| lds_store(a, const_add, bc_const));
    b.effect(0, |a| lds_store(a, ext1, recomp));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let mut host = native_host(b);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let lid_n = remap.values.kept(lid).unwrap();
    let sgpr_n = remap.values.kept(sgpr).unwrap();
    let vec_n = remap.values.kept(vec_in).unwrap();

    let resolve = |v: ValueId| match remap.values.image(v) {
        Image::Kept(n) | Image::Replaced(n) => n,
        Image::Dropped => panic!("expected {v:?} to remain live"),
    };
    assert_eq!(remap.values.image(sel_ge), Image::Replaced(lid_n));
    assert_eq!(remap.values.image(sel_lt), Image::Replaced(sgpr_n));
    assert_eq!(host.module.values[resolve(sub_same).index()].op, Op::Bits(0));
    assert_eq!(host.module.values[resolve(xor_same).index()].op, Op::Bits(0));
    assert_eq!(host.module.values[resolve(const_add).index()].op, Op::Bits(8));
    assert_eq!(host.module.values[resolve(bc_const).index()].op, Op::Bits(u64::from(1.0f32.to_bits())));
    assert_eq!(remap.values.image(ext1), Image::Replaced(sgpr_n));
    assert_eq!(remap.values.image(recomp), Image::Replaced(vec_n));
}

#[test]
fn simplify_preserves_post_pinned_pin_cone_and_loop_caps() {
    use crate::v2::cfg::{BlockId, Edge, StructuredNode};
    use crate::v2::contracts::LoopPolicy;
    use crate::v2::opt::post::loop_caps;
    use crate::v2::wave::build::edge_id;
    use crate::v2::wave::dependence::{LaneSet, PinnedRead};

    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    b.m.lds_bytes = 256;
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let p = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let guest_values = b.m.values.len();

    let cone_mid = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k0])));
    let pinned_src = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[cone_mid, k1])));
    let pinned_key = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lid, k0])));
    let unpinned_fold = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k0])));
    let not_p = bool_not(&mut b, p);
    let never_stay = bool_and(&mut b, p, not_p);

    let [head, body, brk, cont, merge, latch] = [(); 6].map(|_| b.block());
    b.jump(0, head);
    let iv = b.phi(head, Ty::U32);
    b.jump(head, body);
    let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[iv, k1])));
    b.branch(body, never_stay, latch, brk);
    b.jump(latch, cont);
    let to = |t: usize| Edge { to: BlockId(t), exec: ExecMask(ValueId(0)) };
    b.m.blocks[brk].terminator = Terminator::Break(to(merge));
    b.m.blocks[cont].terminator = Terminator::Continue(to(head));
    b.set_phi(iv, vec![(edge_id(0, 0), k0), (edge_id(cont, 0), next)]);
    for blk in [head, body, brk, cont, merge, latch] {
        b.effect_phi(blk);
    }
    b.effect(merge, |a| lds_store(a, unpinned_fold, next));
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If {
                    header: BlockId(body),
                    yes: Vec::new(),
                    no: vec![StructuredNode::Break(BlockId(brk))],
                    merge: BlockId(latch),
                },
                StructuredNode::Block(BlockId(latch)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();

    let mut host = native_host(b);
    let plan = native_plan();
    let mut route = plan.route().clone();
    route.pinned.reads.insert(
        pinned_key,
        PinnedRead { source: pinned_src, lanes: LaneSet::At(0), empty: None },
    );
    let ctx = PostCtx::new(plan.execution(), &route, 16384, &NO_UNIFORMITY, guest_values);
    let policy = LoopPolicy { report_slot: Some(3), ..LoopPolicy::DEFAULT };
    loop_caps::run_with_policy(&mut host, &ctx, policy).unwrap();

    let Terminator::If { condition: cap_steered, .. } = host.module.blocks[body].terminator else {
        panic!("expected steered loop exit if");
    };
    let Op::Host(HostOp::BoolLogic { op: BoolOp::And, rhs: Some(cap_stay), .. }) =
        host.module.values[cap_steered.index()].op
    else {
        panic!("expected steered loop cap BoolLogic::And");
    };
    let Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: cap_hit, rhs: None }) =
        host.module.values[cap_stay.index()].op
    else {
        panic!("expected steered loop cap BoolLogic::Not");
    };
    let cap_report = host
        .module
        .values
        .iter()
        .enumerate()
        .find_map(|(i, v)| matches!(v.op, Op::Host(HostOp::LoopReport { .. })).then_some(ValueId(i as u32)))
        .expect("expected lowered LoopReport");

    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();
    loop_caps::verify_loop_caps(&host).unwrap();

    let lid_n = remap.values.kept(lid).unwrap();
    assert_eq!(remap.values.image(unpinned_fold), Image::Replaced(lid_n));
    assert_eq!(remap.values.image(not_p), Image::Dropped);
    assert_eq!(host.module.values[remap.values.kept(never_stay).unwrap().index()].op, Op::Bits(0));
    let cone_mid_n = remap.values.kept(cone_mid).expect("pin_cone value kept");
    assert!(matches!(host.module.values[cone_mid_n.index()].op, Op::Int(IntOp::Add, _)));
    assert!(remap.values.kept(pinned_src).is_some());
    assert!(remap.values.kept(pinned_key).is_some());
    assert!(remap.values.kept(cap_hit).is_some());
    assert!(remap.values.kept(cap_stay).is_some());
    assert!(remap.values.kept(cap_steered).is_some());
    assert!(remap.values.kept(cap_report).is_some());
}

#[test]
fn simplify_folds_u64_compose_cmp_bool_and_int_ops_including_pinned_compose() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let cond_x = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let lo_max = b.value(0, Ty::U32, Op::Bits(u64::from(u32::MAX)));
    let hi_zero = b.value(0, Ty::U32, Op::Bits(0));
    let pinned_u64 = b.value(0, Ty::U64, Op::Compose(vec![lo_max, hi_zero]));
    let guest_values = b.m.values.len();

    let z64 = b.value(0, Ty::U64, Op::Bits(0));
    let free_u64 = b.value(0, Ty::U64, Op::Compose(vec![lo_max, hi_zero]));
    let cmp_pinned = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[z64, pinned_u64])));
    let and_x = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: cmp_pinned, rhs: Some(cond_x) }));
    let k1_64 = b.value(0, Ty::U64, Op::Bits(1));
    let add64 = b.value(0, Ty::U64, Op::Int(IntOp::Add, args(&[free_u64, k1_64])));
    let sh32 = b.value(0, Ty::U32, Op::Bits(32));
    let shr64 = b.value(0, Ty::U64, Op::Int(IntOp::Lshr, args(&[add64, sh32])));
    let hi_word = b.value(0, Ty::U32, Op::Extract { value: shr64, index: 0 });
    let f64_bc = b.value(0, Ty::F64, Op::Bitcast(free_u64));
    let u64_bc = b.value(0, Ty::U64, Op::Bitcast(f64_bc));
    let lo_word = b.value(0, Ty::U32, Op::Extract { value: u64_bc, index: 0 });
    let sel = b.value(0, Ty::U32, Op::Select { condition: and_x, yes: hi_word, no: lo_word });
    let u_ge0 = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Ge, signed: false }, args(&[lid, hi_zero])));
    let sel_ge0 = b.value(0, Ty::U32, Op::Select { condition: u_ge0, yes: sel, no: k4 });

    b.effect(0, |a| lds_store(a, lo_word, sel_ge0));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let mut host = native_host(b);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let pinned_n = remap.values.kept(pinned_u64).unwrap();
    assert!(matches!(host.module.values[pinned_n.index()].op, Op::Compose(_)));
    let cond_x_n = remap.values.kept(cond_x).unwrap();
    assert_eq!(remap.values.image(and_x), Image::Replaced(cond_x_n));
    assert_eq!(remap.values.image(cmp_pinned), Image::Dropped);
    assert_eq!(remap.values.image(free_u64), Image::Dropped);
    let resolve = |v: ValueId| match remap.values.image(v) {
        Image::Kept(n) | Image::Replaced(n) => n,
        Image::Dropped => panic!("expected {v:?} to remain live"),
    };
    assert_eq!(host.module.values[resolve(hi_word).index()].op, Op::Bits(1));
    assert_eq!(host.module.values[resolve(lo_word).index()].op, Op::Bits(u64::from(u32::MAX)));
    assert_eq!(remap.values.image(sel_ge0), Image::Replaced(remap.values.kept(sel).unwrap()));
}

#[test]
fn simplify_clears_const_true_mem_guard_after_predicate_lowering_and_respects_slice_owner() {
    use crate::v2::host::{HalfOrigin, SliceOwner};
    let mut b = Build::cs(Width::W64, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let lo = b.value(0, Ty::U32, Op::Bits(u64::from(u32::MAX)));
    let hi = b.value(0, Ty::U32, Op::Bits(0));
    let guest_values = b.m.values.len();

    let c64 = b.value(0, Ty::U64, Op::Compose(vec![lo, hi]));
    let z64 = b.value(0, Ty::U64, Op::Bits(0));
    let g_true = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[z64, c64])));
    let ld = b.effect(0, |after| {
        Op::Mem(Box::new(MemAccess {
            after,
            op: MemOp::Load,
            space: MemSpace::CodeConst,
            descriptor: None,
            sampler: None,
            address: Address::Offset { index: None, offset: Some(k0), soffset: None, constant: 0 },
            data: args(&[]),
            result: Some(Ty::U32),
            format: None,
            dmask: 1,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: Some(g_true),
            view: None,
        }))
    });
    let lo_k7 = b.value(0, Ty::U32, Op::Bits(7));
    let shared_sel = b.value(0, Ty::U32, Op::Select { condition: g_true, yes: lo_k7, no: k0 });
    b.effect(0, |a| lds_store(a, k0, shared_sel));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let n = b.m.values.len();
    let mut half_origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n];
    half_origin[lo_k7.index()].owner = SliceOwner::Slice(0);
    let mut host = native_host(b);
    host.model = WaveModel::LanePairs;
    host.half_origin = half_origin;
    host.lowering_meta.predicates_lowered = true;

    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let ld_n = remap.values.kept(ld).unwrap();
    let Op::Mem(a) = &host.module.values[ld_n.index()].op else { panic!("expected Mem") };
    assert_eq!(a.guard, None);
    assert_eq!(remap.values.image(g_true), Image::Dropped);
    assert_eq!(remap.values.image(c64), Image::Dropped);
    let sel_n = remap.values.kept(shared_sel).unwrap();
    assert_eq!(host.module.values[sel_n.index()].op, Op::Bits(7));
    assert_eq!(host.half_origin[sel_n.index()].owner, SliceOwner::Shared);
}

#[test]
fn w22_simplify_folds_cndmask_cmp_not_cmp_int_identities_and_local_guard_cse() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let c = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let guest_values = b.m.values.len();

    // Cmp(Lg, Select(c, 1, 0), 0) -> c
    let cnd = b.value(0, Ty::U32, Op::Select { condition: c, yes: k1, no: k0 });
    let cnd_ne0 = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, args(&[cnd, k0])));
    // Single-use Not(Cmp(Lt, sgpr, 8)) -> Cmp(Ge, sgpr, 8)
    let cmp_s = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[sgpr, k8])));
    let not_cmp_s = bool_not(&mut b, cmp_s);
    // Double xor / double min
    let x1 = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[sgpr, k8])));
    let x2 = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[x1, k8])));
    let mn1 = b.value(0, Ty::U32, Op::Int(IntOp::Min { signed: false }, args(&[x2, k4])));
    let mn2 = b.value(0, Ty::U32, Op::Int(IntOp::Min { signed: false }, args(&[mn1, k8])));
    // Local guard CSE: two identical BoolLogic::And in same block collapse to one ValueId
    let g1 = bool_and(&mut b, cnd_ne0, not_cmp_s);
    let g2 = bool_and(&mut b, not_cmp_s, c);
    let out = b.value(0, Ty::U32, Op::Select { condition: g2, yes: mn2, no: k0 });
    let out2 = b.value(0, Ty::U32, Op::Select { condition: g1, yes: out, no: k1 });
    b.effect(0, |a| lds_store(a, k0, out2));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let mut host = native_host(b);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let c_n = remap.values.kept(c).unwrap();
    let sgpr_n = remap.values.kept(sgpr).unwrap();
    let mn1_n = remap.values.kept(mn1).unwrap();
    let g1_n = remap.values.kept(g1).unwrap();
    let not_cmp_n = remap.values.kept(not_cmp_s).unwrap();
    assert_eq!(remap.values.image(cnd_ne0), Image::Replaced(c_n));
    assert_eq!(remap.values.image(cnd), Image::Dropped);
    assert_eq!(remap.values.image(x2), Image::Replaced(sgpr_n));
    assert_eq!(remap.values.image(mn2), Image::Replaced(mn1_n));
    assert_eq!(remap.values.image(g2), Image::Replaced(g1_n));
    assert_eq!(remap.values.image(cmp_s), Image::Dropped);
    assert!(matches!(
        host.module.values[not_cmp_n.index()].op,
        Op::Int(IntOp::Cmp { op: CmpOp::Ge, signed: false }, _)
    ));
}
