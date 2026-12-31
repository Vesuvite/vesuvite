use super::tests::{
    Diamond, LoopCfg, block_of, certified_native, lane_pairs_host, make_diamond, make_loop, native_host, run_default,
};
use super::{PressureBudget, dom_children, run_with_dom_and_budget};
use crate::v2::cfg::Dominance;
use crate::v2::host::{DescFlags, HalfOrigin, HostMemMeta, HostModule, Image, PostRemap, SliceOwner};
use crate::v2::ir::{
    BoolOp, CmpOp, FpMode, FpOp, FxMap, HostOp, Input, IntOp, NanPolicy, Op, Precision, Rounding, Scale, Ty, Width,
};
use crate::v2::opt::post::PostCtx;
use crate::v2::opt::post::tests::conservative_mem_plans;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::*;

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn run_with_guest(host: &mut HostModule, guest_values: usize) -> PostRemap {
    host.verify().unwrap();
    let (e, plan) = certified_native();
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let dom = Dominance::forward(&host.module);
    let children = dom_children(host.module.blocks.len(), host.module.entry.0, &dom);
    let hr = run_with_dom_and_budget(host, &ctx, &dom, &children, PressureBudget::default()).unwrap();
    host.verify().unwrap();
    hr.values
}

#[test]
fn cse_phi_p1_folds_trivial_phi_and_cascades_downstream() {
    let Diamond { mut b, lid, sgpr, yes, no, merge } = make_diamond(Width::W32);
    let sum_e = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, sgpr])));
    let sum_y = b.value(yes, Ty::U32, Op::Int(IntOp::Add, args(&[lid, sgpr])));
    let sum_n = b.value(no, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, lid])));
    let phi = b.phi(merge, Ty::U32);
    b.set_phi(phi, vec![(edge_id(yes, 0), sum_y), (edge_id(no, 0), sum_n)]);
    let diff = b.value(merge, Ty::U32, Op::Int(IntOp::Sub, args(&[phi, sum_e])));
    b.effect(merge, |a| lds_store(a, diff, phi));
    b.close_effect_phis();

    let mut host = native_host(b);
    let remap = run_default(&mut host);

    let sum_e_n = remap.kept(sum_e).unwrap();
    assert_eq!(remap.image(phi), Image::Replaced(sum_e_n));
    let diff_n = remap.get(diff).unwrap();
    assert_eq!(host.module.values[diff_n.index()].op, Op::Bits(0));
}

#[test]
fn cse_phi_p1_folds_self_loop_and_cascading_header_phis() {
    let LoopCfg { mut b, lid, sgpr, header, body, exit, iv } = make_loop(Width::W32);
    let crate::v2::cfg::Terminator::Jump(body_edge) = b.m.blocks[body].terminator else {
        panic!("expected jump to continuing block");
    };
    let cont = body_edge.to.0;

    let p_outer = b.phi(header, Ty::U32);
    let p_self = b.phi(header, Ty::U32);
    b.set_phi(p_self, vec![(edge_id(0, 0), sgpr), (edge_id(cont, 0), p_self)]);
    b.set_phi(p_outer, vec![(edge_id(0, 0), sgpr), (edge_id(cont, 0), p_self)]);
    let xor_zero = b.value(exit, Ty::U32, Op::Int(IntOp::Xor, args(&[p_outer, sgpr])));
    b.effect(exit, |a| lds_store(a, lid, xor_zero));
    b.effect(exit, |a| lds_store(a, iv, p_self));
    b.close_effect_phis();

    let mut host = native_host(b);
    let remap = run_default(&mut host);

    let sgpr_n = remap.kept(sgpr).unwrap();
    assert_eq!(remap.image(p_self), Image::Replaced(sgpr_n));
    assert_eq!(remap.image(p_outer), Image::Replaced(sgpr_n));
    let xz_n = remap.get(xor_zero).unwrap();
    assert_eq!(host.module.values[xz_n.index()].op, Op::Bits(0));
    assert_eq!(block_of(&host, remap.kept(iv).unwrap()), Some(header));
}

#[test]
fn cse_phi_p3_merges_duplicate_arms_and_cascades_in_same_pass() {
    let Diamond { mut b, lid, sgpr, yes, no, merge } = make_diamond(Width::W32);
    let k3 = b.value(yes, Ty::U32, Op::Bits(3));
    let k5 = b.value(no, Ty::U32, Op::Bits(5));
    let vy1 = b.value(yes, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k3])));
    let vy2 = b.value(yes, Ty::U32, Op::Int(IntOp::Add, args(&[k3, lid])));
    let vn = b.value(no, Ty::U32, Op::Int(IntOp::Xor, args(&[sgpr, k5])));

    let p1 = b.phi(merge, Ty::U32);
    b.set_phi(p1, vec![(edge_id(yes, 0), vy1), (edge_id(no, 0), vn)]);
    let p2 = b.phi(merge, Ty::U32);
    b.set_phi(p2, vec![(edge_id(no, 0), vn), (edge_id(yes, 0), vy2)]);
    let sub = b.value(merge, Ty::U32, Op::Int(IntOp::Sub, args(&[p1, p2])));
    b.effect(merge, |a| lds_store(a, p1, sub));
    b.close_effect_phis();

    let mut host = native_host(b);
    let remap = run_default(&mut host);

    let p1_n = remap.kept(p1).unwrap();
    assert_eq!(remap.image(p2), Image::Replaced(p1_n));
    let sub_n = remap.get(sub).unwrap();
    assert_eq!(host.module.values[sub_n.index()].op, Op::Bits(0));
}

#[test]
fn cse_phi_respects_guest_owned_twins_owner_and_desc_meta() {
    let Diamond { mut b, lid, sgpr, yes, no, merge } = make_diamond(Width::W64);
    let p_guest = b.phi(merge, Ty::U32);
    b.set_phi(p_guest, vec![(edge_id(yes, 0), lid), (edge_id(no, 0), lid)]);
    let guest_values = b.m.values.len();

    let p_twin = b.phi(merge, Ty::U32);
    b.set_phi(p_twin, vec![(edge_id(yes, 0), sgpr), (edge_id(no, 0), sgpr)]);
    let twin_hi = b.value(0, Ty::U32, Op::Bits(77));
    let p_owner = b.phi(merge, Ty::U32);
    b.set_phi(p_owner, vec![(edge_id(yes, 0), sgpr), (edge_id(no, 0), sgpr)]);
    let p_d1 = b.phi(merge, Ty::U32);
    b.set_phi(p_d1, vec![(edge_id(yes, 0), lid), (edge_id(no, 0), sgpr)]);
    let p_d2 = b.phi(merge, Ty::U32);
    b.set_phi(p_d2, vec![(edge_id(yes, 0), lid), (edge_id(no, 0), sgpr)]);

    b.effect(merge, |a| lds_store(a, p_guest, p_twin));
    b.effect(merge, |a| lds_store(a, p_owner, p_d1));
    b.effect(merge, |a| lds_store(a, p_d2, lid));
    b.effect(0, |a| lds_store(a, lid, twin_hi));
    b.close_effect_phis();

    let n = b.m.values.len();
    let mut origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n];
    origin[p_guest.index()] = HalfOrigin { guest: Some(p_guest), owner: SliceOwner::Shared };
    origin[sgpr.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(0) };
    origin[p_twin.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(0) };
    origin[p_owner.index()] = HalfOrigin { guest: None, owner: SliceOwner::Shared };
    origin[twin_hi.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(1) };
    let mut twins = FxMap::default();
    twins.insert(p_twin, twin_hi);

    let mut host = lane_pairs_host(b, origin, twins);
    let mut desc_flags = vec![DescFlags::NONE; n];
    desc_flags[p_d1.index()] = DescFlags::SHIFT_ZERO;
    desc_flags[p_d2.index()] = DescFlags::IMMUTABLE_CBV;
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; n],
        desc_flags,
        mem_plan: conservative_mem_plans(&host.module),
        ..Default::default()
    };

    let remap = run_with_guest(&mut host, guest_values);
    assert!(remap.kept(p_guest).is_some());
    assert!(remap.kept(p_twin).is_some());
    assert!(remap.kept(p_owner).is_some());
    let d1_n = remap.kept(p_d1).unwrap();
    let d2_n = remap.kept(p_d2).unwrap();
    assert_ne!(d1_n, d2_n);
}

#[test]
fn cse_post_inverts_single_use_not_int_and_fp_cmp() {
    let Diamond { mut b, lid, sgpr, yes, no, merge } = make_diamond(Width::W32);
    let fx = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let fy = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(2)));
    let k7 = b.value(0, Ty::U32, Op::Bits(7));
    let k9 = b.value(0, Ty::U32, Op::Bits(9));
    let c_other = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args(&[sgpr, k7])));
    let ic_guest = b.value(0, Ty::BOOL, cmp_lt(sgpr, k9));
    let guest_values = b.m.values.len();

    let mode = FpMode {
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
    };

    let ic = b.value(0, Ty::BOOL, cmp_lt(lid, k7));
    let in1 = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: ic, rhs: None }));
    let in2 = b.value(yes, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: ic, rhs: None }));
    let ib_y = b.value(yes, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: in2, rhs: Some(c_other) }));
    let ib_n = b.value(no, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: in1, rhs: Some(c_other) }));
    let is_y = b.value(yes, Ty::U32, Op::Select { condition: ib_y, yes: lid, no: sgpr });
    let is_n = b.value(no, Ty::U32, Op::Select { condition: ib_n, yes: sgpr, no: lid });
    let i_phi = b.phi(merge, Ty::U32);
    b.set_phi(i_phi, vec![(edge_id(yes, 0), is_y), (edge_id(no, 0), is_n)]);

    let fc = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), args(&[fx, fy]), mode));
    let fn1 = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: fc, rhs: None }));
    let fn2 = b.value(yes, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: fc, rhs: None }));
    let fb_y = b.value(yes, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: fn2, rhs: Some(c_other) }));
    let fb_n = b.value(no, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: fn1, rhs: Some(c_other) }));
    let fs_y = b.value(yes, Ty::U32, Op::Select { condition: fb_y, yes: lid, no: k7 });
    let fs_n = b.value(no, Ty::U32, Op::Select { condition: fb_n, yes: k7, no: lid });
    let f_phi = b.phi(merge, Ty::U32);
    b.set_phi(f_phi, vec![(edge_id(yes, 0), fs_y), (edge_id(no, 0), fs_n)]);

    let ic_multi = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args(&[lid, sgpr])));
    let nm = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: ic_multi, rhs: None }));
    let mb = b.value(merge, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: nm, rhs: Some(c_other) }));
    let ms1 = b.value(merge, Ty::U32, Op::Select { condition: mb, yes: lid, no: sgpr });
    let ms2 = b.value(merge, Ty::U32, Op::Select { condition: ic_multi, yes: sgpr, no: lid });

    let n_guest = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: ic_guest, rhs: None }));
    let gb = b.value(merge, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: n_guest, rhs: Some(c_other) }));
    let gs = b.value(merge, Ty::U32, Op::Select { condition: gb, yes: lid, no: k7 });

    b.effect(merge, |a| lds_store(a, i_phi, f_phi));
    b.effect(merge, |a| lds_store(a, ms1, ms2));
    b.effect(merge, |a| lds_store(a, gs, lid));
    b.close_effect_phis();

    let mut host = native_host(b);
    let remap = run_with_guest(&mut host, guest_values);

    let in1_n = remap.kept(in1).unwrap();
    assert_eq!(remap.image(in2), Image::Replaced(in1_n));
    assert_eq!(remap.image(ic), Image::Dropped);
    assert!(matches!(
        host.module.values[in1_n.index()].op,
        Op::Int(IntOp::Cmp { op: CmpOp::Ge, signed: false }, _)
    ));

    let fn1_n = remap.kept(fn1).unwrap();
    assert_eq!(remap.image(fn2), Image::Replaced(fn1_n));
    assert_eq!(remap.image(fc), Image::Dropped);
    assert!(matches!(
        host.module.values[fn1_n.index()].op,
        Op::Fp(FpOp::Cmp(CmpOp::Nlt), _, _)
    ));

    assert!(remap.kept(ic_multi).is_some());
    let nm_n = remap.kept(nm).unwrap();
    assert!(matches!(
        host.module.values[nm_n.index()].op,
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, .. })
    ));

    assert!(remap.kept(ic_guest).is_some());
    let n_guest_n = remap.kept(n_guest).unwrap();
    assert!(matches!(
        host.module.values[n_guest_n.index()].op,
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, .. })
    ));
}
