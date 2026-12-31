use super::tests::{
    Diamond, LoopCfg, block_of, certified_native, code_const_load, lane_pairs_host, make_chain, make_diamond,
    make_loop, native_host, pushed_word, record_cuts, run_default, slot_in,
};
use super::{PinnedSet, PressureBudget, dom_children, run_with_dom_and_budget};
use crate::v2::cfg::{BlockId, Dominance, Terminator};
use crate::v2::contracts::LoopPolicy;
use crate::v2::host::{DescFlags, DescRepr, HalfOrigin, HostMemMeta, HostModule, Image, PostRemap, SliceOwner};
use crate::v2::ir::{
    Address, BoolOp, CmpOp, DescKind, HostField, HostOp, Input, IntOp, MemAccess, MemFlags, MemOp, MemSpace, Op, Scalar,
    SysValue, Ty, Value, ValueId, Width,
};
use crate::v2::opt::post::{PostCtx, alloc_value, loop_caps, owner_compatible};
use crate::v2::opt::post::tests::conservative_mem_plans;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::*;
use crate::v2::wave::dependence::{LaneSet, PinnedRead};

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn run_with_guest_values(host: &mut HostModule, guest_values: usize) -> PostRemap {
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
fn desc_meta_prevents_cse_folding_and_lca_hoist_across_mismatched_repr_or_flags() {
    // 1) Dominated CSE and Select fold respect distinct desc_repr / desc_flags.
    let (mut b, _, sgpr) = make_chain(2);
    let base = b.value(0, Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }));
    let k_true = b.value(0, Ty::BOOL, Op::Bits(1));

    let slot_a = b.value(0, Ty::U32, Op::Host(HostOp::HeapWord { base, index: sgpr, word: 4 }));
    let slot_b = b.value(1, Ty::U32, Op::Host(HostOp::HeapWord { base, index: sgpr, word: 4 }));
    let slot_c = b.value(1, Ty::U32, Op::Host(HostOp::HeapWord { base, index: sgpr, word: 4 }));

    let desc_bda = b.value(0, Ty::Desc(DescKind::Buffer), Op::Host(HostOp::SlotDesc { slot: slot_a, kind: DescKind::Buffer }));
    let desc_slot = b.value(1, Ty::Desc(DescKind::Buffer), Op::Host(HostOp::SlotDesc { slot: slot_a, kind: DescKind::Buffer }));
    let sel_imm = b.value(1, Ty::U32, Op::Select { condition: k_true, yes: slot_a, no: slot_a });

    let m0 = b.effect(1, |a| buffer_load(a, desc_bda, slot_b, ValueId(0), false));
    let v0 = b.value(1, Ty::U32, Op::Loaded(EffectId(m0)));
    let m1 = b.effect(1, |a| buffer_load(a, desc_slot, slot_c, ValueId(0), false));
    let v1 = b.value(1, Ty::U32, Op::Loaded(EffectId(m1)));
    let mix = b.value(1, Ty::U32, Op::Int(IntOp::Add, args(&[v0, v1])));
    b.effect(1, |a| lds_store(a, mix, sel_imm));
    b.close_effect_phis();

    let mut host = native_host(b);
    let n = host.module.values.len();
    let mut desc_repr = vec![None; n];
    let mut desc_flags = vec![DescFlags::NONE; n];
    desc_flags[slot_a.index()] = DescFlags::SHIFT_ZERO;
    desc_flags[slot_b.index()] = DescFlags::IMMUTABLE_CBV;
    desc_flags[slot_c.index()] = DescFlags::UNIFORM_SLOT;
    desc_flags[sel_imm.index()] = DescFlags::IMMUTABLE_CBV;
    desc_repr[desc_bda.index()] = Some(DescRepr::Bda);
    desc_repr[desc_slot.index()] = Some(DescRepr::Slot);
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr,
        desc_flags,
        mem_plan: conservative_mem_plans(&host.module),
        ..Default::default()
    };

    let remap = run_default(&mut host);
    let sa = remap.kept(slot_a).expect("slot_a kept");
    let sb = remap.kept(slot_b).expect("slot_b with distinct IMMUTABLE_CBV must not CSE into slot_a");
    let sc = remap.kept(slot_c).expect("slot_c with distinct UNIFORM_SLOT must not CSE into slot_a/slot_b");
    assert_ne!(sa, sb);
    assert_ne!(sa, sc);
    assert_ne!(sb, sc);
    let db = remap.kept(desc_bda).expect("desc_bda kept");
    let ds = remap.kept(desc_slot).expect("desc_slot with distinct DescRepr must not CSE into desc_bda");
    assert_ne!(db, ds);
    assert!(remap.kept(sel_imm).is_some(), "Select with IMMUTABLE_CBV must not fold into SHIFT_ZERO slot_a");

    // 2) LCA hoisting across sibling branches must not merge mismatched desc_flags.
    let Diamond { mut b, sgpr, yes, no, .. } = make_diamond(Width::W32);
    let (mask, _) = record_cuts(&mut b);
    let word = pushed_word(&mut b, 0, 8);
    let slot_y = slot_in(&mut b, yes, word, mask);
    let slot_n = slot_in(&mut b, no, word, mask);
    b.effect(yes, |a| lds_store(a, slot_y, sgpr));
    b.effect(no, |a| lds_store(a, slot_n, sgpr));
    b.close_effect_phis();

    let mut host_d = native_host(b);
    let nd = host_d.module.values.len();
    let mut flags_d = vec![DescFlags::NONE; nd];
    flags_d[slot_y.index()] = DescFlags::SHIFT_ZERO;
    flags_d[slot_n.index()] = DescFlags::IMMUTABLE_CBV;
    host_d.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; nd],
        desc_flags: flags_d,
        mem_plan: conservative_mem_plans(&host_d.module),
        ..Default::default()
    };

    let remap_d = run_default(&mut host_d);
    let ky = remap_d.kept(slot_y).expect("yes slot stays separate");
    let kn = remap_d.kept(slot_n).expect("no slot stays separate");
    assert_eq!(block_of(&host_d, ky), Some(yes));
    assert_eq!(block_of(&host_d, kn), Some(no));
}

#[test]
fn cse_folds_guest_identities_canonicalizes_cmps_and_collapses_bool_select_chains() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));

    let shr0 = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[lid, k0])));
    let add0 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[shr0, k0])));
    let or0 = b.value(0, Ty::U32, Op::Int(IntOp::Or, args(&[add0, k0])));

    // Reversed inequalities canonicalize to one comparison and CSE.
    let cmp_lt_ab = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[lid, sgpr])));
    let cmp_gt_ba = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Gt, signed: false }, args(&[sgpr, lid])));
    let cmp_le_ab = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Le, signed: true }, args(&[lid, sgpr])));
    let cmp_ge_ba = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Ge, signed: true }, args(&[sgpr, lid])));

    // Compose(Extract) roundtrip collapses back to source vector.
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
    let vec_src = b.value(0, Ty::V(Scalar::U32, 2), Op::Loaded(EffectId(vec_ld)));
    let e0 = b.value(0, Ty::U32, Op::Extract { value: vec_src, index: 0 });
    let e1 = b.value(0, Ty::U32, Op::Extract { value: vec_src, index: 1 });
    let recomp = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![e0, e1]));

    let guest_values = b.m.values.len();

    let ge_self = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Ge, signed: false }, args(&[lid, lid])));
    let lt_self = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[lid, lid])));
    let sel_ge = b.value(0, Ty::U32, Op::Select { condition: ge_self, yes: or0, no: sgpr });
    let sel_lt = b.value(0, Ty::U32, Op::Select { condition: lt_self, yes: lid, no: sgpr });

    // Exec-mask chain collapse and implied-condition Select cascade.
    let both = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: cmp_lt_ab, rhs: Some(cmp_le_ab) }));
    let dup_chain = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: both, rhs: Some(cmp_gt_ba) }));
    let inner_sel = b.value(0, Ty::U32, Op::Select { condition: cmp_ge_ba, yes: lid, no: k0 });
    let outer_sel = b.value(0, Ty::U32, Op::Select { condition: dup_chain, yes: inner_sel, no: sgpr });

    b.effect(0, |a| lds_store(a, sel_ge, sel_lt));
    b.effect(0, |a| lds_store(a, outer_sel, recomp));

    let mut host = native_host(b);
    let remap = run_with_guest_values(&mut host, guest_values);

    let lid_n = remap.kept(lid).unwrap();
    let sgpr_n = remap.kept(sgpr).unwrap();
    let cmp_lt_n = remap.kept(cmp_lt_ab).unwrap();
    let cmp_le_n = remap.kept(cmp_le_ab).unwrap();
    let both_n = remap.kept(both).unwrap();
    let vec_n = remap.kept(vec_src).unwrap();

    assert_eq!(remap.image(sel_ge), Image::Replaced(lid_n));
    assert_eq!(remap.image(sel_lt), Image::Replaced(sgpr_n));
    assert_eq!(remap.image(cmp_gt_ba), Image::Replaced(cmp_lt_n));
    assert_eq!(remap.image(cmp_ge_ba), Image::Replaced(cmp_le_n));
    assert_eq!(remap.image(dup_chain), Image::Replaced(both_n));
    assert_eq!(
        host.module.values[remap.kept(outer_sel).unwrap().index()].op,
        Op::Select { condition: both_n, yes: lid_n, no: sgpr_n }
    );
    assert_eq!(remap.image(recomp), Image::Replaced(vec_n));
    assert_eq!(remap.image(inner_sel), Image::Dropped);
}

#[test]
fn cse_sweeps_dead_zero_use_bitcasts_and_pure_chains_while_keeping_live_bitcasts() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let guest_values = b.m.values.len();

    let dead_bc1 = b.value(0, Ty::F32, Op::Bitcast(lid));
    let dead_bc2 = b.value(0, Ty::U32, Op::Bitcast(dead_bc1));
    let dead_add = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[dead_bc2, sgpr])));
    let dead_bc3 = b.value(0, Ty::F32, Op::Bitcast(dead_add));

    let live_bc = b.value(0, Ty::F32, Op::Bitcast(sgpr));
    b.effect(0, |a| lds_store(a, lid, live_bc));

    let mut host = native_host(b);
    let remap = run_with_guest_values(&mut host, guest_values);

    assert!(remap.kept(live_bc).is_some(), "live bitcast must survive");
    assert_eq!(remap.image(dead_bc1), Image::Dropped);
    assert_eq!(remap.image(dead_bc3), Image::Dropped);
    assert_eq!(remap.image(dead_add), Image::Dropped);
    assert!(remap.kept(dead_bc2).is_none());
}

#[test]
fn guest_owned_values_resist_dead_sweep_and_const_rewrite_but_still_fold_identities() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));

    let unused_guest_add = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, sgpr])));
    let unused_guest_bc = b.value(0, Ty::F32, Op::Bitcast(unused_guest_add));
    let guest_cmp_eq = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args(&[k0, k0])));
    let guest_shr0 = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[lid, k0])));
    let guest_add0 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[guest_shr0, k0])));
    let guest_lt = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[lid, sgpr])));
    let guest_inner_sel = b.value(0, Ty::U32, Op::Select { condition: guest_lt, yes: guest_add0, no: k0 });
    let guest_outer_sel = b.value(0, Ty::U32, Op::Select { condition: guest_lt, yes: guest_inner_sel, no: sgpr });

    let guest_values = b.m.values.len();

    let dead_host_bc = b.value(0, Ty::F32, Op::Bitcast(lid));
    let host_ge_self = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Ge, signed: false }, args(&[lid, lid])));
    let host_sel_ge = b.value(0, Ty::U32, Op::Select { condition: host_ge_self, yes: lid, no: sgpr });
    let guest_cmp_sel = b.value(0, Ty::U32, Op::Select { condition: guest_cmp_eq, yes: guest_outer_sel, no: sgpr });
    let ballot = b.value(0, Ty::V(Scalar::U32, 4), Op::Host(HostOp::SubgroupBallot { pred: host_ge_self }));
    let ballot0 = b.value(0, Ty::U32, Op::Extract { value: ballot, index: 0 });
    b.effect(0, |a| lds_store(a, guest_cmp_sel, host_sel_ge));
    b.effect(0, |a| lds_store(a, ballot0, sgpr));

    let mut host = native_host(b);
    let remap = run_with_guest_values(&mut host, guest_values);

    let lid_n = remap.kept(lid).unwrap();
    let sgpr_n = remap.kept(sgpr).unwrap();
    let k0_n = remap.kept(k0).unwrap();
    let guest_lt_n = remap.kept(guest_lt).unwrap();

    assert!(remap.kept(unused_guest_add).is_some(), "unused guest pure op must stay alive");
    assert!(remap.kept(unused_guest_bc).is_some(), "unused guest bitcast must stay alive");
    assert_eq!(remap.image(dead_host_bc), Image::Dropped, "unused host bitcast must be swept");

    let guest_cmp_n = remap.kept(guest_cmp_eq).expect("guest Cmp(Eq, 0, 0) must stay alive");
    assert_eq!(
        host.module.values[guest_cmp_n.index()].op,
        Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args(&[k0_n, k0_n])),
        "guest Cmp(Eq, 0, 0) must not be rewritten in-place to Bits(1)"
    );
    assert!(remap.kept(guest_cmp_sel).is_some(), "Select on un-folded guest Cmp must stay");

    let host_ge_n = remap.kept(host_ge_self).expect("host Cmp(Ge, x, x) kept live by ballot");
    assert_eq!(host.module.values[host_ge_n.index()].op, Op::Bits(1));
    assert_eq!(remap.image(host_sel_ge), Image::Replaced(lid_n));

    assert_eq!(remap.image(guest_shr0), Image::Replaced(lid_n));
    assert_eq!(remap.image(guest_add0), Image::Replaced(lid_n));
    assert_eq!(
        host.module.values[remap.kept(guest_outer_sel).unwrap().index()].op,
        Op::Select { condition: guest_lt_n, yes: lid_n, no: sgpr_n }
    );
}

#[test]
fn hoist_lca_checks_operand_owner_compatibility_not_candidate_owner() {
    let Diamond { mut b, sgpr, yes, no, .. } = make_diamond(Width::W64);
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let vec_ty = Ty::V(Scalar::U32, 2);

    let r_s1 = b.value(0, vec_ty, Op::Compose(vec![sgpr, k4]));
    let r_shared = b.value(0, vec_ty, Op::Compose(vec![k4, sgpr]));
    let u_s0 = b.value(0, vec_ty, Op::Compose(vec![sgpr, k4]));

    let u_y = b.value(yes, vec_ty, Op::Compose(vec![sgpr, k4]));
    let cand_y = b.value(yes, Ty::U64, Op::Bitcast(u_y));
    let st_y = b.effect(yes, |a| lds_store(a, sgpr, cand_y));

    let u_n = b.value(no, vec_ty, Op::Compose(vec![sgpr, k4]));
    let cand_n = b.value(no, Ty::U64, Op::Bitcast(u_n));
    let st_n = b.effect(no, |a| lds_store(a, sgpr, cand_n));

    let st_r1 = b.effect(0, |a| lds_store(a, sgpr, r_s1));
    b.effect(0, |a| lds_store(a, sgpr, r_shared));
    let st_u0 = b.effect(0, |a| lds_store(a, sgpr, u_s0));
    b.close_effect_phis();

    let n = b.m.values.len();
    let mut origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n];
    for id in [r_s1, cand_y, cand_n, st_y, st_n, st_r1] {
        origin[id.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(1) };
    }
    for id in [u_s0, st_u0] {
        origin[id.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(0) };
    }

    let mut host = lane_pairs_host(b, origin, FxMap::default());
    host.verify().unwrap();

    let (e, plan) = certified_native();
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, 0);
    let pinned = PinnedSet::compute(&host, &ctx);

    // `r_s1` matches `cand_y`'s owner (Slice(1)) but is incompatible with `u_y` (Shared) and `u_s0` (Slice(0)).
    assert!(owner_compatible(&host, cand_y, r_s1));
    assert!(!owner_compatible(&host, u_y, r_s1));
    assert!(!super::hoist::lca_operand_rep_compatible(&host, &pinned, u_y, r_s1));
    assert!(!super::hoist::lca_operand_rep_compatible(&host, &pinned, u_s0, r_s1));
    assert!(super::hoist::lca_operand_rep_compatible(&host, &pinned, r_s1, r_shared));

    let remap = run_default(&mut host);
    let ky = remap.kept(cand_y).expect("yes Slice(1) cand stays unhoisted");
    let kn = remap.kept(cand_n).expect("no Slice(1) cand stays unhoisted");
    assert_eq!(block_of(&host, ky), Some(yes));
    assert_eq!(block_of(&host, kn), Some(no));
    let kept_uy = remap.kept(u_y).expect("yes Shared operand kept");
    let kept_un = remap.kept(u_n).expect("no Shared operand kept");
    assert_eq!(host.module.values[ky.index()].op, Op::Bitcast(kept_uy));
    assert_eq!(host.module.values[kn.index()].op, Op::Bitcast(kept_un));
}

#[test]
fn cse_try_merge_load_refuses_mismatched_loaded_desc_meta() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let off0 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let off1 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));

    let m_bda = b.effect(0, |a| code_const_load(a, off0));
    let l_bda = b.value(0, Ty::U32, Op::Loaded(EffectId(m_bda)));
    let m_slot = b.effect(0, |a| code_const_load(a, off0));
    let l_slot = b.value(0, Ty::U32, Op::Loaded(EffectId(m_slot)));

    let m_f0 = b.effect(0, |a| code_const_load(a, off1));
    let l_f0 = b.value(0, Ty::U32, Op::Loaded(EffectId(m_f0)));
    let m_f1 = b.effect(0, |a| code_const_load(a, off1));
    let l_f1 = b.value(0, Ty::U32, Op::Loaded(EffectId(m_f1)));
    let m_f1_dup = b.effect(0, |a| code_const_load(a, off1));
    let l_f1_dup = b.value(0, Ty::U32, Op::Loaded(EffectId(m_f1_dup)));

    b.effect(0, |a| lds_store(a, l_bda, l_slot));
    let mix = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l_f1, l_f1_dup])));
    b.effect(0, |a| lds_store(a, l_f0, mix));

    let mut host = native_host(b);
    let n = host.module.values.len();
    let mut desc_repr = vec![None; n];
    let mut desc_flags = vec![DescFlags::NONE; n];
    desc_repr[l_bda.index()] = Some(DescRepr::Bda);
    desc_repr[l_slot.index()] = Some(DescRepr::Slot);
    desc_flags[l_f0.index()] = DescFlags::SHIFT_ZERO;
    desc_flags[l_f1.index()] = DescFlags::IMMUTABLE_CBV;
    desc_flags[l_f1_dup.index()] = DescFlags::IMMUTABLE_CBV;
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr,
        desc_flags,
        mem_plan: conservative_mem_plans(&host.module),
        ..Default::default()
    };

    let remap = run_default(&mut host);
    let k_bda = remap.kept(l_bda).expect("l_bda kept");
    let k_slot = remap.kept(l_slot).expect("l_slot with distinct desc_repr must not merge");
    assert_ne!(k_bda, k_slot);
    assert!(remap.kept(m_bda).is_some() && remap.kept(m_slot).is_some());

    let k_f0 = remap.kept(l_f0).expect("l_f0 kept");
    let k_f1 = remap.kept(l_f1).expect("l_f1 with distinct desc_flags must not merge");
    assert_ne!(k_f0, k_f1);
    assert!(remap.kept(m_f0).is_some() && remap.kept(m_f1).is_some());
    assert_eq!(remap.image(l_f1_dup), Image::Replaced(k_f1));
    assert!(remap.kept(m_f1_dup).is_none());
}

#[test]
fn cse_hoist_preserves_post_pinned_pin_cone_values() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));

    let dom_add = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k4])));
    let cone_dup = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k4])));
    let cone_id = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[cone_dup, k0])));
    let pinned_src = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[cone_id, sgpr])));
    let pinned_key = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k4])));
    let unpinned_dup = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k4])));

    b.effect(0, |a| lds_store(a, dom_add, unpinned_dup));
    b.effect(0, |a| lds_store(a, pinned_src, pinned_key));

    let mut host = native_host(b);
    host.verify().unwrap();
    let (e, plan) = certified_native();
    let mut route = plan.route().clone();
    route.pinned.reads.insert(
        pinned_key,
        PinnedRead { source: pinned_src, lanes: LaneSet::At(0), empty: None },
    );
    let ctx = PostCtx::new(&e, &route, 16384, &NO_UNIFORMITY, 0);
    let dom = Dominance::forward(&host.module);
    let children = dom_children(host.module.blocks.len(), host.module.entry.0, &dom);
    let remap = run_with_dom_and_budget(&mut host, &ctx, &dom, &children, PressureBudget::default())
        .unwrap()
        .values;
    host.verify().unwrap();

    let kept_dom = remap.kept(dom_add).expect("dom_add kept");
    let kept_cone_dup = remap.kept(cone_dup).expect("pin_cone duplicate must stay pinned");
    let kept_cone_id = remap.kept(cone_id).expect("pin_cone identity op must stay pinned");
    assert_ne!(kept_cone_dup, kept_dom);
    assert_ne!(kept_cone_id, kept_cone_dup);
    assert!(remap.kept(pinned_src).is_some());
    assert!(remap.kept(pinned_key).is_some());
    assert_eq!(remap.image(unpinned_dup), Image::Replaced(kept_dom));
}

#[test]
fn cse_hoist_preserves_loop_caps_ops() {
    let LoopCfg { mut b, lid, sgpr, header, exit, iv, .. } = make_loop(Width::W32);
    let Terminator::If { condition: more, .. } = b.m.blocks[header].terminator else {
        panic!("expected header branch");
    };
    b.m.values[more.index()].op = cmp_lt(iv, sgpr);
    b.effect(exit, |a| lds_store(a, iv, lid));
    b.close_effect_phis();

    let mut host = native_host(b);
    let (e, plan) = certified_native();
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, 0);
    let policy = LoopPolicy { report_slot: Some(5), ..LoopPolicy::DEFAULT };
    loop_caps::run_with_policy(&mut host, &ctx, policy).unwrap();

    let hit = host.module.blocks[header]
        .instructions
        .iter()
        .copied()
        .find(|&id| {
            let v = &host.module.values[id.index()];
            v.ty == Ty::BOOL && matches!(v.op, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, _))
        })
        .expect("cap hit in loop header");
    let Op::Int(IntOp::Cmp { .. }, hit_args) = &host.module.values[hit.index()].op else { unreachable!() };
    let next = hit_args
        .as_slice()
        .iter()
        .copied()
        .find(|&a| matches!(host.module.values[a.index()].op, Op::Int(IntOp::Add, _)))
        .expect("cap next in loop header");
    let Op::Int(IntOp::Add, next_args) = &host.module.values[next.index()].op else { unreachable!() };
    let &[count, one] = next_args.as_slice() else { panic!("expected binary add") };
    let (steer_blk, steer_and) = host
        .module
        .blocks
        .iter()
        .enumerate()
        .find_map(|(bi, blk)| match blk.terminator {
            Terminator::If { condition, no, .. } if no.to == BlockId(exit) => Some((bi, condition)),
            _ => None,
        })
        .expect("steered loop exit branch");
    let Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: orig_cond, rhs: Some(stay) }) =
        host.module.values[steer_and.index()].op
    else {
        panic!("expected steered BoolLogic::And");
    };
    let rep = (0..host.module.values.len())
        .map(|i| ValueId(i as u32))
        .find(|&id| matches!(host.module.values[id.index()].op, Op::Host(HostOp::LoopReport { .. })))
        .expect("loop report op");

    // Dominating duplicates right before cap ops would replace them if loop_caps pinning were missing.
    let dup_next = alloc_value(
        &mut host,
        Value { offset: 0, ty: Ty::U32, op: Op::Int(IntOp::Add, args(&[one, count])), guard: None },
        SliceOwner::Shared,
    );
    let next_pos = host.module.blocks[header].instructions.iter().position(|&id| id == next).unwrap();
    host.module.blocks[header].instructions.insert(next_pos, dup_next);

    let dup_stay = alloc_value(
        &mut host,
        Value {
            offset: 0,
            ty: Ty::BOOL,
            op: Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: hit, rhs: None }),
            guard: None,
        },
        SliceOwner::Shared,
    );
    let stay_pos = host.module.blocks[steer_blk].instructions.iter().position(|&id| id == stay).unwrap();
    host.module.blocks[steer_blk].instructions.insert(stay_pos, dup_stay);

    let dup_steer = alloc_value(
        &mut host,
        Value {
            offset: 0,
            ty: Ty::BOOL,
            op: Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: stay, rhs: Some(orig_cond) }),
            guard: None,
        },
        SliceOwner::Shared,
    );
    let steer_pos = host.module.blocks[steer_blk].instructions.iter().position(|&id| id == steer_and).unwrap();
    host.module.blocks[steer_blk].instructions.insert(steer_pos, dup_steer);

    loop_caps::verify_loop_caps(&host).unwrap();
    let remap = run_default(&mut host);

    for cap_val in [count, next, hit, stay, steer_and, rep] {
        assert!(remap.kept(cap_val).is_some(), "loop_caps op {cap_val:?} must remain pinned");
    }
    loop_caps::verify_loop_caps(&host).unwrap();
}

#[test]
fn w22_cse_dedups_matching_fp_and_cvt_ops_while_preserving_distinct_fp_modes() {
    use crate::v2::ir::{CvtOp, FpMode, FpOp, NanPolicy, Precision, Rounding, Scale};
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let guest_values = b.m.values.len();

    let m_base = FpMode {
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
    let m_clamp = FpMode { clamp: true, ..m_base };

    // Commutative FpOp::Add(x, y) and FpOp::Add(y, x) with identical FpMode merge.
    let a1 = b.value(0, Ty::F32, Op::Fp(FpOp::Add, args(&[x, y]), m_base));
    let a2 = b.value(0, Ty::F32, Op::Fp(FpOp::Add, args(&[y, x]), m_base));
    // Same operands with distinct FpMode (clamp=true) MUST NOT merge.
    let a3 = b.value(0, Ty::F32, Op::Fp(FpOp::Add, args(&[x, y]), m_clamp));
    // Matching CvtOp::Float(a1) and CvtOp::Float(a2) merge after a2 -> a1.
    let c1 = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, args(&[a1]), m_base));
    let c2 = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, args(&[a2]), m_base));
    let w1 = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, args(&[c1]), m_base));
    let w2 = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, args(&[c2]), m_base));
    let sum = b.value(0, Ty::F32, Op::Fp(FpOp::Add, args(&[w1, w2]), m_base));
    let out = b.value(0, Ty::F32, Op::Fp(FpOp::Add, args(&[sum, a3]), m_base));
    let u = b.value(0, Ty::U32, Op::Bitcast(out));
    b.effect(0, |a| lds_store(a, k0, u));
    b.effect(0, |a| lds_store(a, k4, u));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let mut host = native_host(b);
    let remap = run_with_guest_values(&mut host, guest_values);

    let a1_n = remap.kept(a1).unwrap();
    let c1_n = remap.kept(c1).unwrap();
    assert_eq!(remap.image(a2), Image::Replaced(a1_n));
    assert!(remap.kept(a3).is_some_and(|id| id != a1_n));
    assert_eq!(remap.image(c2), Image::Replaced(c1_n));
}
