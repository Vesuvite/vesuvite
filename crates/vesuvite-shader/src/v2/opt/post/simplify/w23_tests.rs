use super::fp_fold::{eval_fp_cmp_f32, flip_fp_cmp, invert_fp_cmp};
use super::*;
use crate::v2::cfg::{BlockId, Edge, StructuredNode};
use crate::v2::contracts::{WaveLowering, WavePlan};
use crate::v2::host::{HalfOrigin, HostMemMeta, Image};
use crate::v2::ir::{
    ExecMask, FpMode, FpOp, FxMap, Input, NanPolicy, Precision, Rounding, Scale, SysValue, Width,
};
use crate::v2::opt::post::tests::{conservative_mem_plans, diamond_regions};
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::{Build, args, caps, cmp_lt, edge_id, lds_store, options};

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn native_plan() -> WavePlan {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    b.effect(0, |a| lds_store(a, lid, lid));
    b.m.lds_bytes = 128;
    WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap())
}

fn native_host(mut b: Build) -> HostModule {
    b.m.lds_bytes = b.m.lds_bytes.max(256);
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

fn fp32_mode() -> FpMode {
    FpMode {
        precision: Precision::Single,
        rounding: Rounding::NearestEven,
        nan: NanPolicy::PreservePayload,
        flush_input: false,
        flush_output: false,
        absolute: [false; 3],
        negate: [false; 3],
        negate_hi: [false; 3],
        scale: Scale::One,
        clamp: false,
        legacy: false,
        ieee: true,
        dx10_clamp: true,
    }
}

fn bool_and(b: &mut Build, block: usize, lhs: ValueId, rhs: ValueId) -> ValueId {
    b.value(block, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs, rhs: Some(rhs) }))
}

fn bool_or(b: &mut Build, block: usize, lhs: ValueId, rhs: ValueId) -> ValueId {
    b.value(block, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs, rhs: Some(rhs) }))
}

fn bool_not(b: &mut Build, block: usize, lhs: ValueId) -> ValueId {
    b.value(block, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }))
}

fn make_diamond(guest: Width) -> (Build, ValueId, ValueId, usize, usize, usize) {
    let mut b = Build::cs(guest, [if guest == Width::W64 { 64 } else { 32 }, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k1));
    let yes = b.block();
    let no = b.block();
    let merge = b.block();
    b.branch(0, cond, yes, no);
    b.effect_phi(yes);
    b.effect_phi(no);
    b.jump(yes, merge);
    b.jump(no, merge);
    b.effect_phi(merge);
    b.m.regions = diamond_regions(yes, no, merge);
    (b, lid, sgpr, yes, no, merge)
}

fn make_loop() -> (Build, ValueId, ValueId, usize, usize, usize, usize) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let limit = b.value(0, Ty::U32, Op::Bits(8));
    let header = b.block();
    let body = b.block();
    let cont = b.block();
    let exit = b.block();
    b.jump(0, header);
    b.effect_phi(header);
    let iv = b.phi(header, Ty::U32);
    let more = b.value(header, Ty::BOOL, cmp_lt(iv, limit));
    b.branch(header, more, body, exit);
    b.effect_phi(body);
    b.jump(body, cont);
    b.effect_phi(cont);
    let next = b.value(cont, Ty::U32, Op::Int(IntOp::Add, args(&[iv, one])));
    b.m.blocks[cont].terminator =
        Terminator::Continue(Edge { to: BlockId(header), exec: ExecMask(ValueId(0)) });
    b.set_phi(iv, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
    b.effect_phi(exit);
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(header),
            body: vec![
                StructuredNode::Block(BlockId(body)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(exit),
        },
        StructuredNode::Return(BlockId(exit)),
    ];
    (b, lid, sgpr, header, body, cont, exit)
}

#[test]
fn phi_fold_p1_p2_p3_eliminates_trivial_const_and_duplicate_phis() {
    let (mut b, lid, sgpr, yes, no, merge) = make_diamond(Width::W32);
    let k42_entry = b.value(0, Ty::U32, Op::Bits(42));
    let guest_values = b.m.values.len();

    let y7 = b.value(yes, Ty::U32, Op::Bits(7));
    let n7 = b.value(no, Ty::U32, Op::Bits(7));
    let y42 = b.value(yes, Ty::U32, Op::Bits(42));
    let n42 = b.value(no, Ty::U32, Op::Bits(42));
    let y_pos0 = b.value(yes, Ty::F32, Op::Bits(0x0000_0000));
    let n_neg0 = b.value(no, Ty::F32, Op::Bits(0x8000_0000));
    let a_y = b.value(yes, Ty::U32, Op::Int(IntOp::Add, args(&[lid, y7])));
    let a_n = b.value(no, Ty::U32, Op::Int(IntOp::Xor, args(&[sgpr, n7])));

    let p_triv = b.phi(merge, Ty::U32);
    b.set_phi(p_triv, vec![(edge_id(yes, 0), lid), (edge_id(no, 0), lid)]);
    let p_const_new = b.phi(merge, Ty::U32);
    b.set_phi(p_const_new, vec![(edge_id(yes, 0), y7), (edge_id(no, 0), n7)]);
    let p_const_reuse = b.phi(merge, Ty::U32);
    b.set_phi(p_const_reuse, vec![(edge_id(yes, 0), y42), (edge_id(no, 0), n42)]);
    let p_signed_zero = b.phi(merge, Ty::F32);
    b.set_phi(p_signed_zero, vec![(edge_id(yes, 0), y_pos0), (edge_id(no, 0), n_neg0)]);
    let p_dup1 = b.phi(merge, Ty::U32);
    b.set_phi(p_dup1, vec![(edge_id(yes, 0), a_y), (edge_id(no, 0), a_n)]);
    let p_dup2 = b.phi(merge, Ty::U32);
    b.set_phi(p_dup2, vec![(edge_id(no, 0), a_n), (edge_id(yes, 0), a_y)]);

    let sz_u = b.value(merge, Ty::U32, Op::Bitcast(p_signed_zero));
    b.effect(merge, |a| lds_store(a, p_triv, p_const_new));
    b.effect(merge, |a| lds_store(a, p_const_reuse, sz_u));
    b.effect(merge, |a| lds_store(a, p_dup1, p_dup2));
    b.close_effect_phis();
    b.m.verify().unwrap();

    let old_n = b.m.values.len();
    let mut host = native_host(b);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    assert_eq!(remap.values.old_len(), old_n);
    assert_eq!(remap.values.new_len(), host.module.values.len());
    let lid_n = remap.values.kept(lid).unwrap();
    let k42_n = remap.values.kept(k42_entry).unwrap();
    let dup1_n = remap.values.kept(p_dup1).unwrap();
    assert_eq!(remap.values.image(p_triv), Image::Replaced(lid_n));
    assert_eq!(remap.values.image(p_const_reuse), Image::Replaced(k42_n));
    assert_eq!(remap.values.image(p_dup2), Image::Replaced(dup1_n));
    assert!(remap.values.kept(p_signed_zero).is_some());
    let Image::Replaced(k7_n) = remap.values.image(p_const_new) else {
        panic!("expected p_const_new replaced by lazy entry Op::Bits(7)");
    };
    assert_eq!(host.module.values[k7_n.index()].op, Op::Bits(7));
    assert!(host.module.blocks[0].instructions.contains(&k7_n));
}

#[test]
fn phi_fold_self_loop_and_cascading_phis() {
    let (mut b, lid, sgpr, header, _body, cont, exit) = make_loop();
    let f_pre = b.value(0, Ty::F32, Op::Bits(0x3f80_0000));
    let guest_values = b.m.values.len();

    let p_cascade = b.phi(header, Ty::U32);
    let p_self = b.phi(header, Ty::U32);
    b.set_phi(p_self, vec![(edge_id(0, 0), sgpr), (edge_id(cont, 0), p_self)]);
    b.set_phi(p_cascade, vec![(edge_id(0, 0), sgpr), (edge_id(cont, 0), p_self)]);

    let u_one = b.value(cont, Ty::U32, Op::Bits(0x3f80_0000));
    let f_cont = b.value(cont, Ty::F32, Op::Bitcast(u_one));
    let p_fconst = b.phi(header, Ty::F32);
    b.set_phi(p_fconst, vec![(edge_id(0, 0), f_pre), (edge_id(cont, 0), f_cont)]);

    let f_u = b.value(exit, Ty::U32, Op::Bitcast(p_fconst));
    b.effect(exit, |a| lds_store(a, lid, p_cascade));
    b.effect(exit, |a| lds_store(a, p_self, f_u));
    b.close_effect_phis();
    b.m.verify().unwrap();

    let mut host = native_host(b);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let sgpr_n = remap.values.kept(sgpr).unwrap();
    let f_pre_n = remap.values.kept(f_pre).unwrap();
    let f_u_n = remap.values.get(f_u).unwrap();
    assert_eq!(remap.values.image(p_self), Image::Replaced(sgpr_n));
    assert_eq!(remap.values.image(p_cascade), Image::Replaced(sgpr_n));
    assert_eq!(remap.values.image(p_fconst), Image::Replaced(f_pre_n));
    assert_eq!(host.module.values[f_u_n.index()].op, Op::Bits(0x3f80_0000));
}

#[test]
fn phi_fold_respects_guest_owned_twins_slice_owner_and_desc_meta() {
    let (mut b, lid, sgpr, yes, no, merge) = make_diamond(Width::W64);
    let p_guest = b.phi(merge, Ty::U32);
    b.set_phi(p_guest, vec![(edge_id(yes, 0), lid), (edge_id(no, 0), lid)]);
    let guest_values = b.m.values.len();

    let p_twin = b.phi(merge, Ty::U32);
    b.set_phi(p_twin, vec![(edge_id(yes, 0), sgpr), (edge_id(no, 0), sgpr)]);
    let twin_hi = b.value(0, Ty::U32, Op::Bits(99));
    let p_owner = b.phi(merge, Ty::U32);
    b.set_phi(p_owner, vec![(edge_id(yes, 0), sgpr), (edge_id(no, 0), sgpr)]);
    let p_desc = b.phi(merge, Ty::U32);
    b.set_phi(p_desc, vec![(edge_id(yes, 0), lid), (edge_id(no, 0), lid)]);

    b.effect(merge, |a| lds_store(a, p_guest, p_twin));
    b.effect(merge, |a| lds_store(a, p_owner, p_desc));
    b.effect(0, |a| lds_store(a, lid, twin_hi));
    b.close_effect_phis();
    b.m.verify().unwrap();

    let n = b.m.values.len();
    let mut host = native_host(b);
    host.model = WaveModel::LanePairs;
    let mut half_origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n];
    half_origin[p_guest.index()] = HalfOrigin { guest: Some(p_guest), owner: SliceOwner::Shared };
    half_origin[sgpr.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(0) };
    half_origin[p_twin.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(0) };
    half_origin[p_owner.index()] = HalfOrigin { guest: None, owner: SliceOwner::Shared };
    half_origin[twin_hi.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(1) };
    host.half_origin = half_origin;
    host.high_twin.insert(p_twin, twin_hi);
    let mut desc_flags = vec![DescFlags::NONE; n];
    desc_flags[p_desc.index()] = DescFlags::IMMUTABLE_CBV;
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; n],
        desc_flags,
        mem_plan: conservative_mem_plans(&host.module),
        ..Default::default()
    };

    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    assert!(remap.values.kept(p_guest).is_some());
    assert!(remap.values.kept(p_twin).is_some());
    assert!(remap.values.kept(p_owner).is_some());
    assert!(remap.values.kept(p_desc).is_some());
}

#[test]
fn fp_cmp_eval_flip_and_invert_exact_across_all_16_predicates_and_nan() {
    let all = [
        CmpOp::False,
        CmpOp::Lt,
        CmpOp::Eq,
        CmpOp::Le,
        CmpOp::Gt,
        CmpOp::Lg,
        CmpOp::Ge,
        CmpOp::Ordered,
        CmpOp::Unordered,
        CmpOp::Nge,
        CmpOp::Nlg,
        CmpOp::Ngt,
        CmpOp::Nle,
        CmpOp::Neq,
        CmpOp::Nlt,
        CmpOp::True,
    ];
    let pairs = [
        (1.0f32, 2.0f32),
        (2.0f32, 1.0f32),
        (2.0f32, 2.0f32),
        (0.0f32, -0.0f32),
        (f32::NAN, 1.0f32),
        (1.0f32, f32::NAN),
        (f32::NAN, f32::NAN),
        (f32::NEG_INFINITY, f32::INFINITY),
    ];
    for &(a, b) in &pairs {
        for &c in &all {
            let r = eval_fp_cmp_f32(c, a, b).unwrap();
            let inv = eval_fp_cmp_f32(invert_fp_cmp(c), a, b).unwrap();
            let flp = eval_fp_cmp_f32(flip_fp_cmp(c), b, a).unwrap();
            assert_eq!(inv, !r, "invert failed for {c:?} on ({a}, {b})");
            assert_eq!(flp, r, "flip failed for {c:?} on ({a}, {b})");
        }
    }
    assert_eq!(eval_fp_cmp_f32(CmpOp::Lg, f32::NAN, 1.0), Some(false));
    assert_eq!(eval_fp_cmp_f32(CmpOp::Neq, f32::NAN, 1.0), Some(true));
}

#[test]
fn select_fp_cmp_int_select_and_not_fp_cmp_slimming() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let fx = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let fy = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let c1 = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let c2 = b.value(0, Ty::BOOL, cmp_lt(sgpr, k4));
    let c1_ge = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Ge, signed: false }, args(&[lid, k4])));
    let c99_a = b.value(0, Ty::U32, Op::Bits(99));
    let c99_b = b.value(0, Ty::U32, Op::Bits(99));
    let guest_values = b.m.values.len();

    let m = fp32_mode();
    let m_flush = FpMode { flush_input: true, ..m };

    let s1_eq = b.value(0, Ty::U32, Op::Select { condition: c1, yes: c99_a, no: c99_b });

    let f0 = b.value(0, Ty::F32, Op::Bits(0.0f32.to_bits() as u64));
    let f05 = b.value(0, Ty::F32, Op::Bits(0.5f32.to_bits() as u64));
    let f1 = b.value(0, Ty::F32, Op::Bits(1.0f32.to_bits() as u64));
    let f2 = b.value(0, Ty::F32, Op::Bits(2.0f32.to_bits() as u64));
    let fnan = b.value(0, Ty::F32, Op::Bits(0x7fc0_0000));
    let f_sel = b.value(0, Ty::F32, Op::Select { condition: c1, yes: f1, no: f0 });
    let s2_const = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), args(&[f1, f2]), m));
    let s2_nan_lg = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lg), args(&[fnan, f1]), m));
    let s2_sel_lhs = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), args(&[f_sel, f05]), m));
    let s2_sel_rhs = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), args(&[f05, f_sel]), m));
    let s2_sel_inv = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), args(&[f_sel, f05]), m));
    let s2_flush_keep = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), args(&[f1, f2]), m_flush));

    let t = b.value(0, Ty::BOOL, Op::Bits(1));
    let f = b.value(0, Ty::BOOL, Op::Bits(0));
    let not_c1 = bool_not(&mut b, 0, c1);
    let s3_b1 = b.value(0, Ty::BOOL, Op::Select { condition: c1, yes: not_c1, no: t });
    let s3_b2 = b.value(0, Ty::BOOL, Op::Select { condition: c1, yes: f, no: not_c1 });
    let s3_b3 = b.value(0, Ty::BOOL, Op::Select { condition: c1, yes: t, no: not_c1 });
    let s3_b4 = b.value(0, Ty::BOOL, Op::Select { condition: c1, yes: not_c1, no: f });

    let c1_or_c2 = bool_or(&mut b, 0, c1, c2);
    let c1_and_c2 = bool_and(&mut b, 0, c1, c2);
    let inner_or = b.value(0, Ty::U32, Op::Select { condition: c1, yes: lid, no: sgpr });
    let s3_or_abs = b.value(0, Ty::U32, Op::Select { condition: c1_or_c2, yes: inner_or, no: sgpr });
    let inner_and = b.value(0, Ty::U32, Op::Select { condition: c1, yes: lid, no: sgpr });
    let s3_and_abs = b.value(0, Ty::U32, Op::Select { condition: c1_and_c2, yes: lid, no: inner_and });
    let inner_comp_y = b.value(0, Ty::U32, Op::Select { condition: c1_ge, yes: lid, no: k4 });
    let s3_comp_y = b.value(0, Ty::U32, Op::Select { condition: c1, yes: inner_comp_y, no: k4 });

    let k10 = b.value(0, Ty::U32, Op::Bits(0x10));
    let k20 = b.value(0, Ty::U32, Op::Bits(0x20));
    let k0f = b.value(0, Ty::U32, Op::Bits(0x0f));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k7 = b.value(0, Ty::U32, Op::Bits(7));
    let sel_and = b.value(0, Ty::U32, Op::Select { condition: c1, yes: k10, no: k20 });
    let s4_and = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[sel_and, k0f])));
    let sel_shr = b.value(0, Ty::U32, Op::Select { condition: c1, yes: k4, no: k7 });
    let s4_lshr = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[sel_shr, k2])));

    let fp_lt = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), args(&[fx, fy]), m));
    let s5_not_fp = bool_not(&mut b, 0, fp_lt);
    let g_s5 = bool_and(&mut b, 0, s5_not_fp, c2);
    let fp_multi = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Eq), args(&[fx, fy]), m));
    let s5_not_multi = bool_not(&mut b, 0, fp_multi);
    let g_multi = bool_and(&mut b, 0, s5_not_multi, c2);

    let b_u = |b: &mut Build, cond: ValueId| b.value(0, Ty::U32, Op::Select { condition: cond, yes: lid, no: sgpr });
    let u1 = b_u(&mut b, s2_const);
    let u2 = b_u(&mut b, s2_nan_lg);
    let u3 = b_u(&mut b, s2_sel_lhs);
    let u4 = b_u(&mut b, s2_sel_rhs);
    let u5 = b_u(&mut b, s2_sel_inv);
    let u6 = b_u(&mut b, s2_flush_keep);
    let u7 = b_u(&mut b, s3_b1);
    let u8 = b_u(&mut b, s3_b2);
    let u9 = b_u(&mut b, s3_b3);
    let u10 = b_u(&mut b, s3_b4);
    let u11 = b_u(&mut b, g_s5);
    let u12 = b_u(&mut b, fp_multi);
    let u13 = b_u(&mut b, g_multi);

    b.effect(0, |a| lds_store(a, s1_eq, u1));
    b.effect(0, |a| lds_store(a, u2, u3));
    b.effect(0, |a| lds_store(a, u4, u5));
    b.effect(0, |a| lds_store(a, u6, u7));
    b.effect(0, |a| lds_store(a, u8, u9));
    b.effect(0, |a| lds_store(a, u10, s3_or_abs));
    b.effect(0, |a| lds_store(a, s3_and_abs, s3_comp_y));
    b.effect(0, |a| lds_store(a, s4_and, s4_lshr));
    b.effect(0, |a| lds_store(a, u11, u12));
    b.effect(0, |a| lds_store(a, u13, k0));
    b.m.verify().unwrap();

    let mut host = native_host(b);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let c1_n = remap.values.kept(c1).unwrap();
    let lid_n = remap.values.kept(lid).unwrap();
    let sgpr_n = remap.values.kept(sgpr).unwrap();
    let k4_n = remap.values.kept(k4).unwrap();
    let inner_or_n = remap.values.kept(inner_or).unwrap();
    let inner_and_n = remap.values.kept(inner_and).unwrap();

    let s1_n = remap.values.get(s1_eq).unwrap();
    assert_eq!(host.module.values[s1_n.index()].op, Op::Bits(99));
    assert_eq!(remap.values.image(u1), Image::Replaced(lid_n));
    assert_eq!(remap.values.image(u2), Image::Replaced(sgpr_n));
    assert_eq!(remap.values.image(s2_sel_lhs), Image::Replaced(c1_n));
    assert_eq!(remap.values.image(s2_sel_rhs), Image::Replaced(c1_n));
    let u5_n = remap.values.kept(u5).unwrap();
    let u7_n = remap.values.kept(u7).unwrap();
    let u8_n = remap.values.kept(u8).unwrap();
    assert_eq!(host.module.values[u5_n.index()].op, Op::Select { condition: c1_n, yes: sgpr_n, no: lid_n });
    assert_eq!(host.module.values[u7_n.index()].op, Op::Select { condition: c1_n, yes: sgpr_n, no: lid_n });
    assert_eq!(host.module.values[u8_n.index()].op, Op::Select { condition: c1_n, yes: sgpr_n, no: lid_n });
    assert!(remap.values.kept(s2_flush_keep).is_some());

    assert_eq!(remap.values.image(u9), Image::Replaced(lid_n));
    assert_eq!(remap.values.image(u10), Image::Replaced(sgpr_n));
    assert_eq!(remap.values.image(s3_or_abs), Image::Replaced(inner_or_n));
    assert_eq!(remap.values.image(s3_and_abs), Image::Replaced(inner_and_n));
    assert_eq!(remap.values.image(s3_comp_y), Image::Replaced(k4_n));

    let s4_and_n = remap.values.get(s4_and).unwrap();
    assert_eq!(host.module.values[s4_and_n.index()].op, Op::Bits(0));
    let s4_lshr_n = remap.values.get(s4_lshr).unwrap();
    assert_eq!(host.module.values[s4_lshr_n.index()].op, Op::Bits(1));

    assert_eq!(remap.values.image(fp_lt), Image::Dropped);
    let s5_n = remap.values.kept(s5_not_fp).unwrap();
    assert!(matches!(
        host.module.values[s5_n.index()].op,
        Op::Fp(FpOp::Cmp(CmpOp::Nlt), _, _)
    ));
    assert!(remap.values.kept(fp_multi).is_some());
}

#[test]
fn nested_select_arms_collapses_single_use_and_or_inner_select_and_bitcast() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let a = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let y = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let z = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(3)));
    let no_val = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(4)));
    let fx = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(5)));
    let fy = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(6)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let c = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let cond = b.value(0, Ty::BOOL, cmp_lt(sgpr, k8));
    let cond_m = b.value(0, Ty::BOOL, cmp_lt(a, k8));
    let guest_values = b.m.values.len();

    let and_c = bool_and(&mut b, 0, c, cond);
    let sel_yz = b.value(0, Ty::U32, Op::Select { condition: c, yes: y, no: z });
    let inner_t = b.value(0, Ty::U32, Op::Select { condition: and_c, yes: a, no: sel_yz });
    let outer_t = b.value(0, Ty::U32, Op::Select { condition: c, yes: inner_t, no: no_val });

    let or_c = bool_or(&mut b, 0, c, cond);
    let sel_yz_f = b.value(0, Ty::U32, Op::Select { condition: c, yes: no_val, no: z });
    let inner_f = b.value(0, Ty::U32, Op::Select { condition: or_c, yes: sel_yz_f, no: y });
    let outer_f = b.value(0, Ty::U32, Op::Select { condition: c, yes: a, no: inner_f });

    let sel_az = b.value(0, Ty::U32, Op::Select { condition: c, yes: a, no: z });
    let inner_eq = b.value(0, Ty::U32, Op::Select { condition: and_c, yes: a, no: sel_az });
    let outer_eq = b.value(0, Ty::U32, Op::Select { condition: c, yes: inner_eq, no: no_val });

    let u_fx = b.value(0, Ty::U32, Op::Bitcast(fx));
    let u_sel_bc = b.value(0, Ty::U32, Op::Select { condition: c, yes: u_fx, no: lid });
    let f_bc = b.value(0, Ty::F32, Op::Bitcast(u_sel_bc));
    let f_outer_bc = b.value(0, Ty::F32, Op::Select { condition: c, yes: f_bc, no: fy });
    let f_outer_bc_u = b.value(0, Ty::U32, Op::Bitcast(f_outer_bc));

    let u_one = b.value(0, Ty::U32, Op::Bits(0x3f80_0000));
    let u_sel_k = b.value(0, Ty::U32, Op::Select { condition: c, yes: u_one, no: lid });
    let f_bc_k = b.value(0, Ty::F32, Op::Bitcast(u_sel_k));
    let f_outer_k = b.value(0, Ty::F32, Op::Select { condition: c, yes: f_bc_k, no: fy });
    let f_outer_k_u = b.value(0, Ty::U32, Op::Bitcast(f_outer_k));

    let and_m = bool_and(&mut b, 0, c, cond_m);
    let sel_yz_m = b.value(0, Ty::U32, Op::Select { condition: c, yes: y, no: z });
    let inner_m = b.value(0, Ty::U32, Op::Select { condition: and_m, yes: a, no: sel_yz_m });
    let outer_m = b.value(0, Ty::U32, Op::Select { condition: c, yes: inner_m, no: no_val });

    let u_sel_m = b.value(0, Ty::U32, Op::Select { condition: c, yes: u_one, no: sgpr });
    let f_bc_m = b.value(0, Ty::F32, Op::Bitcast(u_sel_m));
    let f_outer_m = b.value(0, Ty::F32, Op::Select { condition: c, yes: f_bc_m, no: fy });
    let f_use_m = b.value(0, Ty::F32, Op::Fp(FpOp::Add, args(&[f_bc_m, fx]), fp32_mode()));
    let f_outer_m_u = b.value(0, Ty::U32, Op::Bitcast(f_outer_m));
    let f_use_m_u = b.value(0, Ty::U32, Op::Bitcast(f_use_m));

    b.effect(0, |eff| lds_store(eff, outer_t, outer_f));
    b.effect(0, |eff| lds_store(eff, outer_eq, f_outer_bc_u));
    b.effect(0, |eff| lds_store(eff, f_outer_k_u, outer_m));
    b.effect(0, |eff| lds_store(eff, inner_m, f_outer_m_u));
    b.effect(0, |eff| lds_store(eff, f_use_m_u, lid));
    b.m.verify().unwrap();

    let mut host = native_host(b);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let c_n = remap.values.kept(c).unwrap();
    let cond_n = remap.values.kept(cond).unwrap();
    let a_n = remap.values.kept(a).unwrap();
    let y_n = remap.values.kept(y).unwrap();
    let z_n = remap.values.kept(z).unwrap();
    let no_val_n = remap.values.kept(no_val).unwrap();
    let fx_n = remap.values.kept(fx).unwrap();
    let fy_n = remap.values.kept(fy).unwrap();

    assert_eq!(remap.values.image(and_c), Image::Dropped);
    assert_eq!(remap.values.image(sel_yz), Image::Dropped);
    let inner_t_n = remap.values.kept(inner_t).unwrap();
    assert_eq!(
        host.module.values[inner_t_n.index()].op,
        Op::Select { condition: cond_n, yes: a_n, no: y_n }
    );

    assert_eq!(remap.values.image(or_c), Image::Dropped);
    assert_eq!(remap.values.image(sel_yz_f), Image::Dropped);
    let inner_f_n = remap.values.kept(inner_f).unwrap();
    assert_eq!(
        host.module.values[inner_f_n.index()].op,
        Op::Select { condition: cond_n, yes: z_n, no: y_n }
    );

    assert_eq!(remap.values.image(sel_az), Image::Dropped);
    assert_eq!(remap.values.image(inner_eq), Image::Dropped);
    let outer_eq_n = remap.values.kept(outer_eq).unwrap();
    assert_eq!(
        host.module.values[outer_eq_n.index()].op,
        Op::Select { condition: c_n, yes: a_n, no: no_val_n }
    );

    assert_eq!(remap.values.image(f_bc), Image::Dropped);
    assert_eq!(remap.values.image(u_sel_bc), Image::Dropped);
    let f_outer_bc_n = remap.values.kept(f_outer_bc).unwrap();
    assert_eq!(
        host.module.values[f_outer_bc_n.index()].op,
        Op::Select { condition: c_n, yes: fx_n, no: fy_n }
    );

    assert_eq!(remap.values.image(u_sel_k), Image::Dropped);
    let f_bc_k_n = remap.values.kept(f_bc_k).unwrap();
    assert_eq!(host.module.values[f_bc_k_n.index()].op, Op::Bits(0x3f80_0000));

    let and_m_n = remap.values.kept(and_m).unwrap();
    let sel_yz_m_n = remap.values.kept(sel_yz_m).unwrap();
    let inner_m_n = remap.values.kept(inner_m).unwrap();
    assert_eq!(
        host.module.values[inner_m_n.index()].op,
        Op::Select { condition: and_m_n, yes: a_n, no: sel_yz_m_n }
    );
    let u_sel_m_n = remap.values.kept(u_sel_m).unwrap();
    let f_bc_m_n = remap.values.kept(f_bc_m).unwrap();
    assert_eq!(host.module.values[f_bc_m_n.index()].op, Op::Bitcast(u_sel_m_n));
}
