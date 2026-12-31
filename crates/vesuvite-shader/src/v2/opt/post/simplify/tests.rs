use super::*;
use crate::v2::cfg::BlockId;
use crate::v2::contracts::{WaveLowering, WavePlan};
use crate::v2::host::{DescFlags, DescRepr, HalfOrigin, Image, LoweredRendezvousIf, MemEmitPlan, SliceOwner};
use crate::v2::ir::{
    Address, DescKind, FxMap, MaskOp, MemAccess, MemFlags, MemOp, MemSpace, ResourceProvenance,
    SysValue, Width,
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

fn native_host(b: Build, half_origin: Vec<HalfOrigin>) -> HostModule {
    let model = if half_origin.is_empty() { WaveModel::Native(Width::W32) } else { WaveModel::LanePairs };
    HostModule {
        module: b.m,
        width: Width::W32,
        model,
        physical: Some([32, 1, 1]),
        chunks: 1,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin,
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    }
}

#[test]
fn simplify_folds_bool_logic_identities_and_const_not() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let p = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let guest_values = b.m.values.len();
    let b_true = b.value(0, Ty::BOOL, Op::Bits(1));
    let b_false = b.value(0, Ty::BOOL, Op::Bits(0));

    let not_false = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: b_false, rhs: None }));
    let not_true = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: b_true, rhs: None }));
    let and_true = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: not_false, rhs: Some(p) }));
    let or_false = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: and_true, rhs: Some(not_true) }));
    let and_same = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: or_false, rhs: Some(or_false) }));
    let or_same = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: and_same, rhs: Some(and_same) }));
    let not_p = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: or_same, rhs: None }));
    let not_not_p = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: not_p, rhs: None }));

    let and_false = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: p, rhs: Some(b_false) }));
    let or_true = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: p, rhs: Some(b_true) }));

    let s1 = b.value(0, Ty::U32, Op::Select { condition: not_not_p, yes: lid, no: k4 });
    let s2 = b.value(0, Ty::U32, Op::Select { condition: and_false, yes: lid, no: k4 });
    let s3 = b.value(0, Ty::U32, Op::Select { condition: or_true, yes: lid, no: k4 });
    let st1 = b.effect(0, |a| lds_store(a, k4, s1));
    let st2 = b.effect(0, |a| lds_store(a, s2, s3));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let mut host = native_host(b, Vec::new());
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    for g in 0..guest_values as u32 {
        assert_eq!(remap.values.image(ValueId(g)), Image::Kept(ValueId(g)), "guest value {g} keeps identity");
    }

    let p_new = remap.values.kept(p).expect("p stays live");
    let lid_new = remap.values.kept(lid).expect("lid stays live");
    let k4_new = remap.values.kept(k4).expect("k4 stays live");
    let s1_new = remap.values.kept(s1).expect("s1 stays live");
    assert_eq!(host.module.values[s1_new.index()].op, Op::Select { condition: p_new, yes: lid_new, no: k4_new });
    for folded in [and_true, or_false, and_same, or_same, not_not_p] {
        assert_eq!(remap.values.image(folded), Image::Replaced(p_new));
    }
    assert_eq!(remap.values.image(s2), Image::Replaced(k4_new));
    assert_eq!(remap.values.image(s3), Image::Replaced(lid_new));
    assert_eq!(remap.values.image(not_p), Image::Dropped);
    assert!(remap.values.kept(st1).is_some() && remap.values.kept(st2).is_some());
}

#[test]
fn simplify_folds_select_and_bitcast_and_sweeps_dead_masks() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let p = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let guest_values = b.m.values.len();
    let b_true = b.value(0, Ty::BOOL, Op::Bits(1));
    let b_false = b.value(0, Ty::BOOL, Op::Bits(0));

    let dead_ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p])));
    let dead_not_mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Not, args(&[dead_ballot])));

    let sel_same = b.value(0, Ty::U32, Op::Select { condition: p, yes: lid, no: lid });
    let sel_true = b.value(0, Ty::U32, Op::Select { condition: b_true, yes: sel_same, no: k4 });
    let sel_false = b.value(0, Ty::U32, Op::Select { condition: b_false, yes: k4, no: sel_true });
    let sel_bool_id = b.value(0, Ty::BOOL, Op::Select { condition: p, yes: b_true, no: b_false });

    let bc_same = b.value(0, Ty::U32, Op::Bitcast(sel_false));
    let bc_f32 = b.value(0, Ty::F32, Op::Bitcast(bc_same));
    let bc_roundtrip = b.value(0, Ty::U32, Op::Bitcast(bc_f32));

    let final_sel = b.value(0, Ty::U32, Op::Select { condition: sel_bool_id, yes: bc_roundtrip, no: k4 });
    b.effect(0, |a| lds_store(a, k4, final_sel));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let mut host = native_host(b, Vec::new());
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let lid_new = remap.values.kept(lid).unwrap();
    let k4_new = remap.values.kept(k4).unwrap();
    let p_new = remap.values.kept(p).unwrap();
    let final_new = remap.values.kept(final_sel).unwrap();
    assert_eq!(host.module.values[final_new.index()].op, Op::Select { condition: p_new, yes: lid_new, no: k4_new });
    for id in [sel_same, sel_true, sel_false, bc_same, bc_roundtrip] {
        assert_eq!(remap.values.image(id), Image::Replaced(lid_new));
    }
    assert_eq!(remap.values.image(sel_bool_id), Image::Replaced(p_new));
    for dropped in [dead_ballot, dead_not_mask, bc_f32, b_true, b_false] {
        assert_eq!(remap.values.image(dropped), Image::Dropped);
    }
}

#[test]
fn simplify_preserves_high_twin_slice_owner_and_mem_meta() {
    let mut b = Build::cs(Width::W64, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::BOOL, Op::Bits(1));
    let lo_idx = b.value(0, Ty::U32, Op::Host(HostOp::LogicalIndex { half: 0 }));
    let hi_idx = b.value(0, Ty::U32, Op::Host(HostOp::LogicalIndex { half: 1 }));
    let twin_lo = b.value(0, Ty::BOOL, cmp_lt(lo_idx, k0));
    let twin_hi = b.value(0, Ty::BOOL, cmp_lt(hi_idx, k0));
    let lo_and = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: twin_lo, rhs: Some(k1) }));
    let shared_sel = b.value(0, Ty::U32, Op::Select { condition: k1, yes: lo_idx, no: lo_idx });
    let use_lo_and = b.value(0, Ty::U32, Op::Select { condition: lo_and, yes: lo_idx, no: k0 });
    let d_a = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv }));
    let d_b = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 1, kind: crate::ResourceType::Srv }));
    let d_sel = b.value(0, Ty::Desc(DescKind::Buffer), Op::Select { condition: k1, yes: d_a, no: d_b });
    let ld = b.effect(0, |after| {
        Op::Mem(Box::new(MemAccess {
            after,
            op: MemOp::Load,
            space: MemSpace::Buffer,
            descriptor: Some(d_sel),
            sampler: None,
            address: Address::Offset { index: None, offset: Some(k0), soffset: None, constant: 0 },
            data: args(&[]),
            result: Some(Ty::U32),
            format: None,
            dmask: 1,
            flags: MemFlags::default(),
            lanes: crate::v2::ir::ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    });
    let dead_u32 = b.value(0, Ty::U32, Op::Bits(99));
    let st = b.effect(0, |a| lds_store(a, shared_sel, use_lo_and));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let n = b.m.values.len();
    let mut half_origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n];
    for id in [twin_lo, lo_and, lo_idx, use_lo_and] {
        half_origin[id.index()].owner = SliceOwner::Slice(0);
    }
    for id in [hi_idx, twin_hi] {
        half_origin[id.index()].owner = SliceOwner::Slice(1);
    }

    let mut host = native_host(b, half_origin);
    host.high_twin.insert(twin_lo, twin_hi);
    host.mem_meta.sealed = true;
    host.mem_meta.desc_repr = vec![None; n];
    host.mem_meta.desc_flags = vec![DescFlags::NONE; n];
    host.mem_meta.desc_repr[d_a.index()] = Some(DescRepr::Bda);
    host.mem_meta.desc_repr[d_b.index()] = Some(DescRepr::Bda);
    host.mem_meta.desc_repr[d_sel.index()] = Some(DescRepr::Bda);
    host.mem_meta.desc_flags[d_sel.index()] = DescFlags::IMMUTABLE_CBV;
    host.mem_meta.mem_plan.insert(ld, MemEmitPlan { ssbo_ro: true, ..Default::default() });
    host.mem_meta.mem_plan.insert(st, MemEmitPlan::default());

    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, n);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let lo_new = remap.values.kept(twin_lo).expect("twin_lo pinned");
    let hi_new = remap.values.kept(twin_hi).expect("twin_hi pinned");
    assert_eq!(host.high_twin.get(&lo_new), Some(&hi_new));
    assert_eq!(remap.values.image(dead_u32), Image::Dropped);
    // `shared_sel` (Shared) must not forward to `lo_idx` (Slice(0)).
    assert!(remap.values.kept(shared_sel).is_some());
    // `lo_and` must not forward to `twin_lo` because twins are never forwarding targets.
    assert!(remap.values.kept(lo_and).is_some());
    // `d_sel` carries IMMUTABLE_CBV while `d_a` has NONE, so it must not forward to `d_a`.
    let d_sel_new = remap.values.kept(d_sel).expect("d_sel stays live with IMMUTABLE_CBV");
    assert!(host.mem_meta.desc_flags[d_sel_new.index()].contains(DescFlags::IMMUTABLE_CBV));
    assert!(host.mem_meta.mem_plan.contains_key(&remap.values.kept(ld).unwrap()));
    assert!(host.mem_meta.mem_plan.contains_key(&remap.values.kept(st).unwrap()));
    assert_eq!(host.mem_meta.desc_repr.len(), host.module.values.len());
    assert_eq!(host.mem_meta.desc_flags.len(), host.module.values.len());
    assert_eq!(host.half_origin.len(), host.module.values.len());
}

#[test]
fn simplify_preserves_host_anchors() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let b_true = b.value(0, Ty::BOOL, Op::Bits(1));
    let take_yes = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: b_true, rhs: Some(b_true) }));
    let take_no = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: b_true, rhs: Some(b_true) }));
    let dead_bool = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: b_true, rhs: None }));
    b.m.verify().unwrap();

    let n = b.m.values.len();
    let mut host = HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::SplitExchange,
        physical: Some([64, 1, 1]),
        chunks: 2,
        converges: true,
        scratch: None,
        lowered_rendezvous: vec![LoweredRendezvousIf {
            header: BlockId(0),
            yes_entry: BlockId(0),
            no_entry: BlockId(0),
            merge: BlockId(0),
            after_yes: None,
            yes_blocks: Vec::new(),
            no_blocks: Vec::new(),
            take_yes,
            take_no,
            one_barrier: false,
            per_wave_vote: false,
        }],
        lowered_rendezvous_loops: Vec::new(),
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    };

    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, n);
    let remap = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let yes_new = remap.values.kept(take_yes).expect("anchor take_yes kept");
    let no_new = remap.values.kept(take_no).expect("anchor take_no kept");
    assert_eq!(host.lowered_rendezvous[0].take_yes, yes_new);
    assert_eq!(host.lowered_rendezvous[0].take_no, no_new);
    assert_eq!(remap.values.image(dead_bool), Image::Dropped);
}
