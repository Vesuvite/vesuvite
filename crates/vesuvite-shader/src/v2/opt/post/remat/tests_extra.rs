use super::tests::{
    add_hot_pressure, block_of, low_cfg, make_chain, native_host, root_buf_desc, run_with_cfg,
    vec4_buf_load,
};
use super::*;
use crate::{HwStage, ResourceType};
use crate::v2::cfg::{BlockId, StructuredNode, Terminator};
use crate::v2::contracts::WaveModel;
use crate::v2::host::{
    DescFlags, DescRepr, HalfOrigin, HostLoweringMeta, HostMemMeta, MemEmitPlan,
    SliceOwner,
};
use crate::v2::ir::{
    Address, BoolOp, CmpOp, ExportFormat, ExportTarget, HostOp, Input, IntOp, IoAccess, IoOp,
    MemAccess, MemFlags, MemOp, MemSpace, Op, Scalar, SysValue, Ty, ValueId, Width,
};
use crate::v2::opt::post::tests::conservative_mem_plans;
use crate::v2::wave::build::*;

fn u32_buf_load(after: EffectId, desc: ValueId, offset: ValueId) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index: None, offset: Some(offset), soffset: None, constant: 0 },
        data: Args::new(&[]),
        result: Some(Ty::U32),
        format: None,
        dmask: 0x1,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

fn pos_in_block(host: &HostModule, block: usize, id: ValueId) -> Option<usize> {
    host.module.blocks[block].instructions.iter().position(|&x| x == id)
}

#[test]
fn chained_ro_load_sink_updates_use_blocks_for_earlier_load() {
    let cfg = low_cfg();

    // Part A: b0 -> b1 (hot) -> b2 -> b3; e95 sinks with [v84, v90] to b2 while v54 is also used in b3.
    let (mut b, lid, _sgpr) = make_chain(4);
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let k3 = b.value(0, Ty::U32, Op::Bits(3));
    let k16 = b.value(0, Ty::U32, Op::Bits(16));
    let e55 = b.effect(0, |a| u32_buf_load(a, cbv, lid));
    let v54 = b.value(0, Ty::U32, Op::Loaded(EffectId(e55)));
    let v84 = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[v54, k3])));
    let v90 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[v84, k16])));
    let e95 = b.effect(0, |a| vec4_buf_load(a, cbv, v90));
    let v96 = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(e95)));

    add_hot_pressure(&mut b, 1, lid, 20);

    let ex0 = b.value(2, Ty::U32, Op::Extract { value: v96, index: 0 });
    let ex1 = b.value(2, Ty::U32, Op::Extract { value: v96, index: 1 });
    let ex2 = b.value(2, Ty::U32, Op::Extract { value: v96, index: 2 });
    let ex3 = b.value(2, Ty::U32, Op::Extract { value: v96, index: 3 });
    let s01 = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[ex0, ex1])));
    let s23 = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[ex2, ex3])));
    let sum = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[s01, s23])));
    b.effect(2, |a| lds_store(a, lid, sum));

    // Keep cbv and lid live in b3 so e55 has 0 new boundary dwords and wants to sink past b2 if use_blocks were stale.
    let tail_eff = b.effect(3, |a| u32_buf_load(a, cbv, lid));
    let tail_ld = b.value(3, Ty::U32, Op::Loaded(EffectId(tail_eff)));
    let out3 = b.value(3, Ty::U32, Op::Int(IntOp::Add, args(&[v54, tail_ld])));
    b.effect(3, |a| lds_store(a, lid, out3));
    b.close_effect_phis();

    let mut host = native_host(b);
    let n = host.module.values.len();
    let mut desc_repr = vec![None; n];
    desc_repr[cbv.index()] = Some(DescRepr::Bda);
    let mut mem_plan = conservative_mem_plans(&host.module);
    mem_plan.insert(e55, MemEmitPlan { ssbo_ro: true, live_word_mask: 0x1, ..Default::default() });
    mem_plan.insert(e95, MemEmitPlan { ssbo_ro: true, live_word_mask: 0xf, ..Default::default() });
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr,
        desc_flags: vec![DescFlags::NONE; n],
        mem_plan,
        ..Default::default()
    };

    let (_, _, hr) = run_with_cfg(&mut host, cfg);
    let k_e55 = hr.values.kept(e55).unwrap();
    let k_v54 = hr.values.kept(v54).unwrap();
    let k_v84 = hr.values.kept(v84).unwrap();
    let k_e95 = hr.values.kept(e95).unwrap();
    assert_eq!(block_of(&host, k_e95), Some(2), "e95 should sink to b2");
    assert_eq!(block_of(&host, k_e55), Some(2), "e55 should sink to lca(b2, b3) == b2, never past b2 into b3");
    assert!(
        pos_in_block(&host, 2, k_v54).unwrap() < pos_in_block(&host, 2, k_v84).unwrap(),
        "v54 must be placed strictly before v84 in b2"
    );

    // Part B: sibling branches b2 and b3; e95 sinks to b2, e55 must stay in b0 (lca(b2, b3) == b0).
    let mut b2 = Build::cs(Width::W32, [32, 1, 1]);
    let lid2 = b2.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let cbv2 = root_buf_desc(&mut b2, 0, 0, ResourceType::Cbv);
    let k1 = b2.value(0, Ty::U32, Op::Bits(1));
    let k3b = b2.value(0, Ty::U32, Op::Bits(3));
    let k16b = b2.value(0, Ty::U32, Op::Bits(16));
    let e55b = b2.effect(0, |a| u32_buf_load(a, cbv2, lid2));
    let v54b = b2.value(0, Ty::U32, Op::Loaded(EffectId(e55b)));
    let v84b = b2.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[v54b, k3b])));
    let v90b = b2.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[v84b, k16b])));
    let e95b = b2.effect(0, |a| vec4_buf_load(a, cbv2, v90b));
    let v96b = b2.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(e95b)));
    add_hot_pressure(&mut b2, 0, lid2, 20);
    let cond = b2.value(0, Ty::BOOL, cmp_lt(lid2, k1));
    let left = b2.block();
    let right = b2.block();
    let merge = b2.block();
    b2.branch(0, cond, left, right);
    b2.effect_phi(left);
    let lx0 = b2.value(left, Ty::U32, Op::Extract { value: v96b, index: 0 });
    b2.effect(left, |a| lds_store(a, lid2, lx0));
    b2.jump(left, merge);
    b2.effect_phi(right);
    let r_eff = b2.effect(right, |a| u32_buf_load(a, cbv2, lid2));
    let r_ld = b2.value(right, Ty::U32, Op::Loaded(EffectId(r_eff)));
    let r_sum = b2.value(right, Ty::U32, Op::Int(IntOp::Add, args(&[v54b, r_ld])));
    b2.effect(right, |a| lds_store(a, lid2, r_sum));
    b2.jump(right, merge);
    b2.effect_phi(merge);
    b2.close_effect_phis();
    b2.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(left))],
            no: vec![StructuredNode::Block(BlockId(right))],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];

    let mut host2 = native_host(b2);
    let n2 = host2.module.values.len();
    let mut desc_repr = vec![None; n2];
    desc_repr[cbv2.index()] = Some(DescRepr::Bda);
    let mut mem_plan2 = conservative_mem_plans(&host2.module);
    mem_plan2.insert(e55b, MemEmitPlan { ssbo_ro: true, live_word_mask: 0x1, ..Default::default() });
    mem_plan2.insert(e95b, MemEmitPlan { ssbo_ro: true, live_word_mask: 0xf, ..Default::default() });
    host2.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr,
        desc_flags: vec![DescFlags::NONE; n2],
        mem_plan: mem_plan2,
        ..Default::default()
    };

    let (_, _, hr2) = run_with_cfg(&mut host2, cfg);
    assert_eq!(block_of(&host2, hr2.values.kept(e95b).unwrap()), Some(left));
    assert_eq!(block_of(&host2, hr2.values.kept(e55b).unwrap()), Some(0));
}

#[test]
fn sink_into_target_respects_intra_block_operand_and_user_ordering() {
    let cfg = low_cfg();

    // Part A: b0 defines wide pure x, b1 (hot) defines wide pure y using x, b2 uses y; both sink into b2 in valid order.
    let (mut b, lid, _sgpr) = make_chain(3);
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let x = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lid, k1]));

    add_hot_pressure(&mut b, 1, lid, 20);
    let x0 = b.value(1, Ty::U32, Op::Extract { value: x, index: 0 });
    let x1 = b.value(1, Ty::U32, Op::Extract { value: x, index: 1 });
    let y = b.value(1, Ty::V(Scalar::U32, 4), Op::Compose(vec![x0, x1, k1, k2]));

    let y0 = b.value(2, Ty::U32, Op::Extract { value: y, index: 0 });
    let y3 = b.value(2, Ty::U32, Op::Extract { value: y, index: 3 });
    let sum = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[y0, y3])));
    b.effect(2, |a| lds_store(a, lid, sum));
    b.close_effect_phis();

    let mut host = native_host(b);
    let (_, _, hr) = run_with_cfg(&mut host, cfg);
    let k_x = hr.values.kept(x).unwrap();
    let k_y = hr.values.kept(y).unwrap();
    assert_eq!(block_of(&host, k_y), Some(2));
    assert_eq!(block_of(&host, k_x), Some(2));
    assert!(
        pos_in_block(&host, 2, k_x).unwrap() < pos_in_block(&host, 2, k_y).unwrap(),
        "x must precede y when both sink into b2"
    );

    // Part B: direct production helper test for compute_sink_insert_pos ordering constraints.
    let (mut b2, lid2, _sgpr2) = make_chain(2);
    let c1 = b2.value(0, Ty::U32, Op::Bits(1));
    let bundle_node = b2.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid2, c1])));
    let op_in_target = b2.value(1, Ty::U32, Op::Int(IntOp::Add, args(&[lid2, c1])));
    let user_in_target = b2.value(1, Ty::U32, Op::Int(IntOp::Add, args(&[bundle_node, op_in_target])));
    b2.effect(1, |a| lds_store(a, lid2, user_in_target));
    b2.close_effect_phis();
    let host2 = native_host(b2);
    let bundle_set: FxSet<ValueId> = [bundle_node].into_iter().collect();
    let mut ext_ok: FxMap<ValueId, u32> = FxMap::default();
    ext_ok.insert(op_in_target, 1);
    let pos_op = pos_in_block(&host2, 1, op_in_target).unwrap();
    let pos_user = pos_in_block(&host2, 1, user_in_target).unwrap();
    assert_eq!(
        compute_sink_insert_pos(&host2, false, 1, &bundle_set, &ext_ok),
        Some(pos_op + 1),
        "insert_at must be strictly after an external operand already in target"
    );
    assert!(pos_op + 1 <= pos_user);

    // If an external input is defined AFTER a user of the bundle in target, insert_at must return None.
    let mut ext_impossible: FxMap<ValueId, u32> = FxMap::default();
    ext_impossible.insert(user_in_target, 1);
    assert_eq!(
        compute_sink_insert_pos(&host2, false, 1, &bundle_set, &ext_impossible),
        None,
        "impossible operand/user ordering in target must refuse sinking"
    );
}

#[test]
fn sink_pure_cone_preserves_terminator_use_in_intermediate_block() {
    let cfg = low_cfg();

    // b0 defines cond; b_hot is hot; b1 uses cond in BOTH a sinkable wide pure value (used in b2) AND its If terminator.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k5 = b.value(0, Ty::U32, Op::Bits(5));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k5));

    let b_hot = b.block();
    let b1 = b.block();
    let b2 = b.block();
    let b3 = b.block();
    let b4 = b.block();
    b.jump(0, b_hot);
    b.effect_phi(b_hot);
    add_hot_pressure(&mut b, b_hot, lid, 20);
    b.jump(b_hot, b1);
    b.effect_phi(b1);
    add_hot_pressure(&mut b, b1, lid, 20);
    let sel = b.value(b1, Ty::U32, Op::Select { condition: cond, yes: k1, no: k2 });
    let wide = b.value(b1, Ty::V(Scalar::U32, 2), Op::Compose(vec![sel, k2]));
    b.branch(b1, cond, b2, b3);

    b.effect_phi(b2);
    let w0 = b.value(b2, Ty::U32, Op::Extract { value: wide, index: 0 });
    let w1 = b.value(b2, Ty::U32, Op::Extract { value: wide, index: 1 });
    let s2 = b.value(b2, Ty::U32, Op::Int(IntOp::Add, args(&[w0, w1])));
    b.effect(b2, |a| lds_store(a, lid, s2));
    b.jump(b2, b4);

    b.effect_phi(b3);
    b.effect(b3, |a| lds_store(a, lid, k1));
    b.jump(b3, b4);

    b.effect_phi(b4);
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Block(BlockId(b_hot)),
        StructuredNode::If {
            header: BlockId(b1),
            yes: vec![StructuredNode::Block(BlockId(b2))],
            no: vec![StructuredNode::Block(BlockId(b3))],
            merge: BlockId(b4),
        },
        StructuredNode::Return(BlockId(b4)),
    ];

    let mut host = native_host(b);
    let (_, _, hr) = run_with_cfg(&mut host, cfg);
    let k_cond = hr.values.kept(cond).unwrap();
    let k_wide = hr.values.kept(wide).unwrap();
    assert_eq!(block_of(&host, k_wide), Some(b2), "wide should sink from hot b1 into b2");
    assert_eq!(block_of(&host, k_cond), Some(b1), "cond must sink only to b1 (not past b1's terminator into b2)");
}

#[test]
fn default_thresholds_fast_exit_on_medium_pressure_shader() {
    let def = RematConfig::default();
    assert_eq!(def.trigger_total_dwords, 96);
    assert_eq!(def.trigger_varying_dwords, 72);
    assert_eq!(def.target_total_dwords, 64);
    assert_eq!(def.target_varying_dwords, 48);

    // Build a medium-pressure shader (~55 varying dwords: above old 48 threshold, below new 72/96 trigger).
    let (mut b, lid, _sgpr) = make_chain(3);
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let mut vals = Vec::new();
    for i in 0..8u64 {
        let k = b.value(0, Ty::U32, Op::Bits(i + 3));
        let v = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k])));
        vals.push(v);
    }
    add_hot_pressure(&mut b, 1, lid, 48);
    let mut acc = k1;
    for v in vals {
        acc = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[acc, v])));
    }
    b.effect(2, |a| lds_store(a, lid, acc));
    b.close_effect_phis();

    let mut host = native_host(b);
    let (before, _, hr) = run_with_cfg(&mut host, def);
    assert!(before.global_peak_varying > 48 && before.global_peak_varying <= 72);
    assert!(before.global_peak_total <= 96);
    assert!(hr.is_identity(), "medium-pressure shader (<= 96 total / <= 72 varying) should fast-exit");
}

fn vec16_slot_load(after: EffectId, slot: ValueId, byte: ValueId) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: None,
        sampler: None,
        address: Address::BufferSlot { slot, byte },
        data: Args::new(&[]),
        result: Some(Ty::V(Scalar::U32, 16)),
        format: None,
        dmask: 0xf,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

fn gs_alloc_req(after: EffectId, vertices: ValueId, primitives: ValueId) -> Op {
    Op::Io(Box::new(IoAccess {
        after,
        op: IoOp::GsAllocReq { vertices, primitives },
        lanes: ExecMask(ValueId(0)),
        guard: None,
    }))
}

fn build_oob_vec16_ro_load(
    b: &mut Build,
    lid: ValueId,
    slot: ValueId,
) -> (ValueId, ValueId, ValueId, ValueId, [ValueId; 4]) {
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k64 = b.value(0, Ty::U32, Op::Bits(64));
    let len = b.value(0, Ty::U32, Op::Host(HostOp::BufferLen { slot, ro: true }));
    let byte_off = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lid, k64])));
    let end = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[byte_off, k64])));
    let ge = b.value(
        0,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Ge, signed: false }, args(&[end, byte_off])),
    );
    let lt = b.value(0, Ty::BOOL, cmp_lt(end, len));
    let in_bounds = b.value(
        0,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: ge, rhs: Some(lt) }),
    );
    let byte = b.value(0, Ty::U32, Op::Select { condition: in_bounds, yes: byte_off, no: k0 });
    let e_load = b.effect(0, |a| vec16_slot_load(a, slot, byte));
    let v_ld = b.value(0, Ty::V(Scalar::U32, 16), Op::Loaded(EffectId(e_load)));
    let v_zero = b.value(0, Ty::V(Scalar::U32, 16), Op::Compose(vec![k0; 16]));
    let v_sel = b.value(
        0,
        Ty::V(Scalar::U32, 16),
        Op::Select { condition: in_bounds, yes: v_ld, no: v_zero },
    );
    let mut bcs = [ValueId(0); 4];
    for i in 0..4 {
        let ext = b.value(0, Ty::U32, Op::Extract { value: v_sel, index: i as u8 });
        bcs[i] = b.value(0, Ty::F32, Op::Bitcast(ext));
    }
    (e_load, in_bounds, v_zero, v_sel, bcs)
}

fn sum_f32_bits(b: &mut Build, blk: usize, bcs: [ValueId; 4]) -> ValueId {
    let mut acc = b.value(blk, Ty::U32, Op::Bitcast(bcs[0]));
    for &f in &bcs[1..] {
        let u = b.value(blk, Ty::U32, Op::Bitcast(f));
        acc = b.value(blk, Ty::U32, Op::Int(IntOp::Add, args(&[acc, u])));
    }
    acc
}

fn count_slot_loads(host: &HostModule, blk: usize) -> usize {
    host.module.blocks[blk]
        .instructions
        .iter()
        .filter(|&&id| {
            matches!(
                &host.module.values[id.index()].op,
                Op::Mem(a) if a.op == MemOp::Load && matches!(a.address, Address::BufferSlot { .. })
            )
        })
        .count()
}

#[test]
fn lowered_mesh_export_survives_remat_and_verifies() {
    let cfg = low_cfg();

    let mut b = Build::new(HwStage::Ms, Width::W64, Some([64, 1, 1]));
    let slot = b.value(0, Ty::U32, Op::Host(HostOp::LogicalIndex { half: 0 }));
    let k16 = b.value(0, Ty::U32, Op::Bits(16));
    let k32 = b.value(0, Ty::U32, Op::Bits(32));
    let c1 = b.value(0, Ty::BOOL, cmp_lt(slot, k32));
    let c2 = b.value(0, Ty::BOOL, cmp_lt(slot, k16));
    let act = b.value(
        0,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: c1, rhs: Some(c2) }),
    );

    let b_hot = b.block();
    let b_branch = b.block();
    let b_export = b.block();
    let b_merge = b.block();

    b.jump(0, b_hot);
    b.effect_phi(b_hot);
    add_hot_pressure(&mut b, b_hot, slot, 20);
    b.jump(b_hot, b_branch);

    b.effect_phi(b_branch);
    b.branch(b_branch, act, b_export, b_merge);

    b.effect_phi(b_export);
    let f_slot = b.value(b_export, Ty::F32, Op::Bitcast(slot));
    let exp = b.effect(b_export, |after| {
        Op::Io(Box::new(IoAccess {
            after,
            op: IoOp::Export {
                target: ExportTarget::Pos(0),
                format: ExportFormat::Full32,
                data: vec![f_slot; 4],
                channels: 0xf,
                done: true,
                valid_mask: false,
                slot: Some(slot),
            },
            lanes: ExecMask(ValueId(0)),
            guard: None,
        }))
    });
    b.jump(b_export, b_merge);

    b.effect_phi(b_merge);
    b.close_effect_phis();
    b.m.lds_bytes = 128;
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Block(BlockId(b_hot)),
        StructuredNode::If {
            header: BlockId(b_branch),
            yes: vec![StructuredNode::Block(BlockId(b_export))],
            no: Vec::new(),
            merge: BlockId(b_merge),
        },
        StructuredNode::Return(BlockId(b_merge)),
    ];

    let half_origin: Vec<HalfOrigin> = b
        .m
        .values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let owner = match v.op {
                Op::EntryExec | Op::EntryEffect | Op::Phi(_) | Op::Bits(_) => SliceOwner::Shared,
                _ => SliceOwner::Slice(0),
            };
            let guest = matches!(v.op, Op::EntryExec | Op::EntryEffect)
                .then_some(ValueId(i as u32))
                .or_else(|| (ValueId(i as u32) == exp).then_some(exp));
            HalfOrigin { guest, owner }
        })
        .collect();
    let mut lowering_meta = HostLoweringMeta::default();
    lowering_meta.single_owner_values = true;

    let mut host = HostModule {
        module: b.m,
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

    let (before, _, hr) = run_with_cfg(&mut host, cfg);
    assert!(before.is_hot(&cfg));
    assert!(before.is_live_in(b_hot, act));
    let kept_exp = hr.values.kept(exp).expect("mesh export must remain live");
    assert!(matches!(
        &host.module.values[kept_exp.index()].op,
        Op::Io(io) if matches!(
            io.op,
            IoOp::Export { slot: Some(s), .. }
                if matches!(host.module.values[s.index()].op, Op::Host(HostOp::LogicalIndex { half: 0 }))
        )
    ));
    assert!(
        matches!(
            host.module.blocks[b_branch].terminator,
            Terminator::If { condition, yes, .. }
                if yes.to == BlockId(b_export) && host.module.values[condition.index()].ty == Ty::BOOL
        ),
        "mesh export guard branch must remain a valid bool If"
    );
    host.verify().unwrap();
}

#[test]
fn branchless_select_oob_ro_load_sinks_across_gs_alloc_req_and_clones() {
    let cfg = low_cfg();

    // Part A: cross-block sink across GsAllocReq and a hot block.
    let mut b = Build::new(HwStage::Ms, Width::W32, Some([32, 1, 1]));
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let slot = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k32 = b.value(0, Ty::U32, Op::Bits(32));
    let (e_load, in_bounds, v_zero, v_sel, bcs) = build_oob_vec16_ro_load(&mut b, lid, slot);
    b.effect(0, |a| gs_alloc_req(a, k32, k32));

    let b_hot = b.block();
    let b_use = b.block();
    b.jump(0, b_hot);
    b.effect_phi(b_hot);
    add_hot_pressure(&mut b, b_hot, lid, 20);
    b.jump(b_hot, b_use);
    b.effect_phi(b_use);
    let sum = sum_f32_bits(&mut b, b_use, bcs);
    b.effect(b_use, |a| lds_store(a, lid, sum));
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Block(BlockId(b_hot)),
        StructuredNode::Return(BlockId(b_use)),
    ];

    let mut host = native_host(b);
    let n = host.module.values.len();
    let mut desc_flags = vec![DescFlags::NONE; n];
    desc_flags[slot.index()] = DescFlags::IMMUTABLE_CBV;
    let mut mem_plan = conservative_mem_plans(&host.module);
    mem_plan.insert(e_load, MemEmitPlan { ssbo_ro: true, live_word_mask: 0xffff, ..Default::default() });
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; n],
        desc_flags,
        mem_plan,
        ..Default::default()
    };

    let (before, after, hr) = run_with_cfg(&mut host, cfg);
    assert_eq!(before.dwords[v_zero.index()], 0, "constant composite must cost 0 dwords");
    assert_eq!(block_of(&host, hr.values.kept(e_load).unwrap()), Some(b_use));
    assert_eq!(block_of(&host, hr.values.kept(v_sel).unwrap()), Some(b_use));
    assert_eq!(block_of(&host, hr.values.kept(in_bounds).unwrap()), Some(b_use));
    assert!(after.global_peak_varying < before.global_peak_varying);

    // Part B: multi-site cloning across GsAllocReq and a hot block into sibling branches.
    let mut b2 = Build::new(HwStage::Ms, Width::W32, Some([32, 1, 1]));
    let lid2 = b2.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let slot2 = b2.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k16 = b2.value(0, Ty::U32, Op::Bits(16));
    let k32_b = b2.value(0, Ty::U32, Op::Bits(32));
    let (e_load2, _in_bounds2, v_zero2, _v_sel2, bcs2) = build_oob_vec16_ro_load(&mut b2, lid2, slot2);
    let b0_u = b2.value(0, Ty::U32, Op::Bitcast(bcs2[0]));
    b2.effect(0, |a| lds_store(a, lid2, b0_u));
    b2.effect(0, |a| gs_alloc_req(a, k32_b, k32_b));

    let hot2 = b2.block();
    let left = b2.block();
    let right = b2.block();
    let merge = b2.block();
    b2.jump(0, hot2);
    b2.effect_phi(hot2);
    add_hot_pressure(&mut b2, hot2, lid2, 20);
    let cond = b2.value(hot2, Ty::BOOL, cmp_lt(lid2, k16));
    b2.branch(hot2, cond, left, right);

    b2.effect_phi(left);
    let sum_l = sum_f32_bits(&mut b2, left, [bcs2[1], bcs2[2], bcs2[3], bcs2[1]]);
    b2.effect(left, |a| lds_store(a, lid2, sum_l));
    b2.jump(left, merge);

    b2.effect_phi(right);
    let sum_r = sum_f32_bits(&mut b2, right, [bcs2[2], bcs2[3], bcs2[1], bcs2[3]]);
    b2.effect(right, |a| lds_store(a, lid2, sum_r));
    b2.jump(right, merge);

    b2.effect_phi(merge);
    b2.close_effect_phis();
    b2.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::If {
            header: BlockId(hot2),
            yes: vec![StructuredNode::Block(BlockId(left))],
            no: vec![StructuredNode::Block(BlockId(right))],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];

    let mut host2 = native_host(b2);
    let n2 = host2.module.values.len();
    let mut desc_flags2 = vec![DescFlags::NONE; n2];
    desc_flags2[slot2.index()] = DescFlags::IMMUTABLE_CBV;
    let mut mem_plan2 = conservative_mem_plans(&host2.module);
    mem_plan2.insert(e_load2, MemEmitPlan { ssbo_ro: true, live_word_mask: 0xffff, ..Default::default() });
    host2.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; n2],
        desc_flags: desc_flags2,
        mem_plan: mem_plan2,
        ..Default::default()
    };

    let (before2, after2, _) = run_with_cfg(&mut host2, cfg);
    assert_eq!(before2.dwords[v_zero2.index()], 0, "constant composite must cost 0 dwords");
    assert_eq!(count_slot_loads(&host2, 0), 1, "original RO load stays in b0 for its local use");
    assert_eq!(count_slot_loads(&host2, left), 1, "left branch should receive cloned RO load");
    assert_eq!(count_slot_loads(&host2, right), 1, "right branch should receive cloned RO load");
    assert!(after2.peak_varying[hot2] < before2.peak_varying[hot2]);
}

fn u32_slot_load(after: EffectId, slot: ValueId, byte: ValueId) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: None,
        sampler: None,
        address: Address::BufferSlot { slot, byte },
        data: Args::new(&[]),
        result: Some(Ty::U32),
        format: None,
        dmask: 0x1,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

#[test]
fn select_depending_on_post_load_cmp_never_violates_dominance() {
    let cfg = low_cfg();

    // Part A: single-use post-load Cmp feeding Select(u, v_ld, 0) used across a hot block.
    let (mut b, lid, slot) = make_chain(3);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let byte = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lid, k4])));
    let e_ld = b.effect(0, |a| u32_slot_load(a, slot, byte));
    let v_ld = b.value(0, Ty::U32, Op::Loaded(EffectId(e_ld)));
    let u = b.value(
        0,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args(&[v_ld, k0])),
    );
    let c = b.value(0, Ty::U32, Op::Select { condition: u, yes: v_ld, no: k0 });
    add_hot_pressure(&mut b, 1, lid, 20);
    b.effect(2, |a| lds_store(a, lid, c));
    b.close_effect_phis();

    let mut host = native_host(b);
    let n = host.module.values.len();
    let mut desc_flags = vec![DescFlags::NONE; n];
    desc_flags[slot.index()] = DescFlags::IMMUTABLE_CBV;
    let mut mem_plan = conservative_mem_plans(&host.module);
    mem_plan.insert(e_ld, MemEmitPlan { ssbo_ro: true, live_word_mask: 0x1, ..Default::default() });
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; n],
        desc_flags,
        mem_plan,
        ..Default::default()
    };

    let (_, _, hr) = run_with_cfg(&mut host, cfg);
    host.verify().unwrap();
    let k_e = hr.values.kept(e_ld).unwrap();
    let k_v = hr.values.kept(v_ld).unwrap();
    let k_u = hr.values.kept(u).unwrap();
    let k_c = hr.values.kept(c).unwrap();
    let blk_v = block_of(&host, k_v).unwrap();
    assert_eq!(block_of(&host, k_u), Some(blk_v));
    assert!(pos_in_block(&host, blk_v, k_v).unwrap() < pos_in_block(&host, blk_v, k_u).unwrap());
    let mut prod: FxSet<ValueId> = FxSet::default();
    prod.insert(k_v);
    let eff_p = pos_in_block(&host, blk_v, k_e).unwrap();
    assert!(
        !super::effect_chain::is_load_proj(&host.module, &host.module.values[k_c.index()].op, &prod, true, |cond| {
            block_of(&host, cond) != Some(blk_v) || pos_in_block(&host, blk_v, cond).is_some_and(|p| p < eff_p)
        }),
        "Select whose condition is defined after eff_id must be rejected by is_load_proj"
    );

    // Part B: multi-branch clone path where pure_remat cannot clone vec4 Select; clone_immutable_loads must reject it.
    let mut b2 = Build::cs(Width::W32, [32, 1, 1]);
    let lid2 = b2.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let slot2 = b2.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k0_b = b2.value(0, Ty::U32, Op::Bits(0));
    let k16_b = b2.value(0, Ty::U32, Op::Bits(16));
    let byte2 = b2.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lid2, k16_b])));
    let e2 = b2.effect(0, |a| {
        Op::Mem(Box::new(MemAccess {
            after: a,
            op: MemOp::Load,
            space: MemSpace::Buffer,
            descriptor: None,
            sampler: None,
            address: Address::BufferSlot { slot: slot2, byte: byte2 },
            data: Args::new(&[]),
            result: Some(Ty::V(Scalar::U32, 4)),
            format: None,
            dmask: 0xf,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    });
    let v2 = b2.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(e2)));
    let ex0 = b2.value(0, Ty::U32, Op::Extract { value: v2, index: 0 });
    let u2 = b2.value(
        0,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args(&[ex0, k0_b])),
    );
    let vz2 = b2.value(0, Ty::V(Scalar::U32, 4), Op::Compose(vec![k0_b; 4]));
    let c2 = b2.value(0, Ty::V(Scalar::U32, 4), Op::Select { condition: u2, yes: v2, no: vz2 });
    b2.effect(0, |a| lds_store(a, lid2, ex0));
    let hot2 = b2.block();
    let left = b2.block();
    let right = b2.block();
    let merge = b2.block();
    b2.jump(0, hot2);
    b2.effect_phi(hot2);
    add_hot_pressure(&mut b2, hot2, lid2, 20);
    let br = b2.value(hot2, Ty::BOOL, cmp_lt(lid2, k16_b));
    b2.branch(hot2, br, left, right);
    b2.effect_phi(left);
    let l1 = b2.value(left, Ty::U32, Op::Extract { value: c2, index: 1 });
    let sum_l = b2.value(left, Ty::U32, Op::Int(IntOp::Add, args(&[ex0, l1])));
    b2.effect(left, |a| lds_store(a, lid2, sum_l));
    b2.jump(left, merge);
    b2.effect_phi(right);
    let r2 = b2.value(right, Ty::U32, Op::Extract { value: c2, index: 2 });
    let sum_r = b2.value(right, Ty::U32, Op::Int(IntOp::Add, args(&[ex0, r2])));
    b2.effect(right, |a| lds_store(a, lid2, sum_r));
    b2.jump(right, merge);
    b2.effect_phi(merge);
    b2.close_effect_phis();
    b2.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::If {
            header: BlockId(hot2),
            yes: vec![StructuredNode::Block(BlockId(left))],
            no: vec![StructuredNode::Block(BlockId(right))],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];

    let mut host2 = native_host(b2);
    let n2 = host2.module.values.len();
    let mut desc_flags2 = vec![DescFlags::NONE; n2];
    desc_flags2[slot2.index()] = DescFlags::IMMUTABLE_CBV;
    let mut mem_plan2 = conservative_mem_plans(&host2.module);
    mem_plan2.insert(e2, MemEmitPlan { ssbo_ro: true, live_word_mask: 0xf, ..Default::default() });
    host2.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; n2],
        desc_flags: desc_flags2,
        mem_plan: mem_plan2,
        ..Default::default()
    };

    run_with_cfg(&mut host2, cfg);
    host2.verify().unwrap();
    for blk in [left, right] {
        assert!(
            !host2.module.blocks[blk]
                .instructions
                .iter()
                .any(|&id| matches!(host2.module.values[id.index()].op, Op::Int(IntOp::Cmp { .. }, _))),
            "post-load Cmp must never be cloned ahead of cloned load into branch {blk}"
        );
    }

    // Part C: intra-block hot path with post-load Cmp -> Select(u, v_ld, 0) preserves dominance.
    let (mut b3, lid3, slot3) = make_chain(1);
    let k0_c = b3.value(0, Ty::U32, Op::Bits(0));
    let k4_c = b3.value(0, Ty::U32, Op::Bits(4));
    let byte3 = b3.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lid3, k4_c])));
    let e3 = b3.effect(0, |a| u32_slot_load(a, slot3, byte3));
    let v3 = b3.value(0, Ty::U32, Op::Loaded(EffectId(e3)));
    let u3 = b3.value(
        0,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args(&[v3, k0_c])),
    );
    let c3 = b3.value(0, Ty::U32, Op::Select { condition: u3, yes: v3, no: k0_c });
    add_hot_pressure(&mut b3, 0, lid3, 20);
    b3.effect(0, |a| lds_store(a, lid3, c3));
    b3.close_effect_phis();

    let mut host3 = native_host(b3);
    let n3 = host3.module.values.len();
    let mut desc_flags3 = vec![DescFlags::NONE; n3];
    desc_flags3[slot3.index()] = DescFlags::IMMUTABLE_CBV;
    let mut mem_plan3 = conservative_mem_plans(&host3.module);
    mem_plan3.insert(e3, MemEmitPlan { ssbo_ro: true, live_word_mask: 0x1, ..Default::default() });
    host3.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; n3],
        desc_flags: desc_flags3,
        mem_plan: mem_plan3,
        ..Default::default()
    };

    let (_, _, hr3) = run_with_cfg(&mut host3, cfg);
    host3.verify().unwrap();
    let k_v3 = hr3.values.kept(v3).unwrap();
    let k_u3 = hr3.values.kept(u3).unwrap();
    let k_c3 = hr3.values.kept(c3).unwrap();
    assert!(pos_in_block(&host3, 0, k_v3).unwrap() < pos_in_block(&host3, 0, k_u3).unwrap());
    assert!(pos_in_block(&host3, 0, k_u3).unwrap() < pos_in_block(&host3, 0, k_c3).unwrap());

    // Part D: cross-block sink must never pull a post-load Cmp into addr_cone ahead of an earlier load.
    let (mut b4, lid4, slot4) = make_chain(3);
    let k0_d = b4.value(0, Ty::U32, Op::Bits(0));
    let k4_d = b4.value(0, Ty::U32, Op::Bits(4));
    let k8_d = b4.value(0, Ty::U32, Op::Bits(8));
    let byte4a = b4.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lid4, k4_d])));
    let byte4b = b4.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[byte4a, k8_d])));
    let e4a = b4.effect(0, |a| u32_slot_load(a, slot4, byte4a));
    let v4a = b4.value(0, Ty::U32, Op::Loaded(EffectId(e4a)));
    let e4b = b4.effect(0, |a| u32_slot_load(a, slot4, byte4b));
    let v4b = b4.value(0, Ty::U32, Op::Loaded(EffectId(e4b)));
    let u4 = b4.value(
        0,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args(&[v4b, k0_d])),
    );
    let c4 = b4.value(0, Ty::U32, Op::Select { condition: u4, yes: v4a, no: k0_d });
    add_hot_pressure(&mut b4, 1, lid4, 20);
    b4.effect(2, |a| lds_store(a, lid4, c4));
    b4.close_effect_phis();

    let mut host4 = native_host(b4);
    let n4 = host4.module.values.len();
    let mut desc_flags4 = vec![DescFlags::NONE; n4];
    desc_flags4[slot4.index()] = DescFlags::IMMUTABLE_CBV;
    let mut mem_plan4 = conservative_mem_plans(&host4.module);
    mem_plan4.insert(e4a, MemEmitPlan { ssbo_ro: true, live_word_mask: 0x1, ..Default::default() });
    mem_plan4.insert(e4b, MemEmitPlan { ssbo_ro: true, live_word_mask: 0x1, ..Default::default() });
    host4.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; n4],
        desc_flags: desc_flags4,
        mem_plan: mem_plan4,
        ..Default::default()
    };

    let (_, _, hr4) = run_with_cfg(&mut host4, cfg);
    host4.verify().unwrap();
    let k_e4a = hr4.values.kept(e4a).unwrap();
    let k_u4 = hr4.values.kept(u4).unwrap();
    if block_of(&host4, k_e4a) == block_of(&host4, k_u4) {
        let blk = block_of(&host4, k_e4a).unwrap();
        assert!(
            pos_in_block(&host4, blk, k_e4a).unwrap() < pos_in_block(&host4, blk, k_u4).unwrap(),
            "post-load Cmp u4 must never be sunk into addr_cone ahead of e4a"
        );
    }
}

#[test]
fn lds_load_never_sinks_into_dominated_sibling_self_loop_with_clobber_store() {
    let cfg = low_cfg();
    // b0 -> b1 (Loop1 header, self-loop or 1-block loop) -> b2 (Loop2 self-loop header with post-use LDS store) -> b3
    // Both b1 and b2 have loop_depth == 1, and b1 dominates b2, so `loop_depth <=` used to sink
    // the LDS load from b1 into b2 before b2's clobbering LDS store!
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    b.m.lds_bytes = 256;
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k1));
    let b1 = b.block();
    let b2 = b.block();
    let b3 = b.block();
    b.jump(0, b1);

    // Loop1 (b1 -> b1 backedge, b1 -> b2 exit): load LDS before leaving Loop1.
    b.effect_phi(b1);
    let ld_eff = b.effect(b1, |a| lds_load(a, k0));
    let ld_val = b.value(b1, Ty::U32, Op::Loaded(EffectId(ld_eff)));
    add_hot_pressure(&mut b, b1, lid, 20);
    b.branch(b1, cond, b1, b2);

    // Loop2 (b2 -> b2 backedge, b2 -> b3 exit): consumes ld_val BEFORE overwriting LDS[0].
    b.effect_phi(b2);
    let nxt = b.value(b2, Ty::U32, Op::Int(IntOp::Add, args(&[ld_val, k1])));
    b.effect(b2, |a| lds_store(a, k0, nxt));
    b.branch(b2, cond, b2, b3);

    b.effect_phi(b3);
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(b1),
            body: Vec::new(),
            exit: Vec::new(),
            continuing: BlockId(b1),
            merge: BlockId(b2),
        },
        StructuredNode::Loop {
            header: BlockId(b2),
            body: Vec::new(),
            exit: Vec::new(),
            continuing: BlockId(b2),
            merge: BlockId(b3),
        },
        StructuredNode::Return(BlockId(b3)),
    ];

    let mut host = native_host(b);
    let (_, _, hr) = run_with_cfg(&mut host, cfg);
    host.verify().unwrap();
    let k_ld = hr.values.kept(ld_eff).unwrap();
    assert_eq!(
        block_of(&host, k_ld),
        Some(b1),
        "LDS load in Loop1 must never sink into dominated sibling self-loop Loop2"
    );
}
