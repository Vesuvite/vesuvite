use super::tests::{
    add_hot_pressure, analyze_only, block_of, low_cfg, make_chain, native_host, root_buf_desc,
    run_with_cfg, vec4_buf_load,
};
use super::*;
use crate::ResourceType;
use crate::v2::cfg::{BlockId, StructuredNode};
use crate::v2::host::{DescFlags, DescRepr, HostMemMeta, MemEmitPlan};
use crate::v2::ir::{EffectId, IntOp, MemSpace, Op, Scalar, SysValue, Ty, ValueId, Width};
use crate::v2::opt::post::tests::conservative_mem_plans;
use crate::v2::wave::build::*;

fn count_buf_loads(host: &HostModule, blk: usize) -> usize {
    host.module.blocks[blk]
        .instructions
        .iter()
        .filter(|&&id| matches!(&host.module.values[id.index()].op, Op::Mem(a) if a.space == MemSpace::Buffer))
        .count()
}

fn count_int_adds(host: &HostModule, blk: usize) -> usize {
    host.module.blocks[blk]
        .instructions
        .iter()
        .filter(|&&id| matches!(host.module.values[id.index()].op, Op::Int(IntOp::Add, _)))
        .count()
}

#[test]
fn ov_early_out_skips_low_dword_shader_and_respects_min_trigger() {
    let (mut b, lid, sgpr) = make_chain(3);
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let const_vec = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![k1, k2]));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, sgpr])));
    b.effect(2, |a| lds_store(a, lid, sum));
    b.close_effect_phis();

    let mut host = native_host(b);
    assert_eq!(pressure::value_dwords(&host.module, const_vec), 0);
    let total_dw: u32 = (0..host.module.values.len())
        .map(|i| pressure::value_dwords(&host.module, ValueId(i as u32)))
        .sum();
    assert!(total_dw > 0 && total_dw < 72);

    let def = RematConfig::default();
    assert!(module_dwords_within_trigger(&host.module, &def));
    assert!(module_dwords_within_trigger(
        &host.module,
        &RematConfig { trigger_total_dwords: total_dw + 10, trigger_varying_dwords: total_dw, ..def },
    ));
    assert!(module_dwords_within_trigger(
        &host.module,
        &RematConfig { trigger_total_dwords: total_dw, trigger_varying_dwords: total_dw + 10, ..def },
    ));
    assert!(!module_dwords_within_trigger(
        &host.module,
        &RematConfig { trigger_total_dwords: total_dw + 10, trigger_varying_dwords: total_dw - 1, ..def },
    ));
    assert!(!module_dwords_within_trigger(
        &host.module,
        &RematConfig { trigger_total_dwords: total_dw - 1, trigger_varying_dwords: total_dw + 10, ..def },
    ));

    let before_insts: Vec<Vec<ValueId>> =
        host.module.blocks.iter().map(|blk| blk.instructions.clone()).collect();
    let (_, _, hr) = run_with_cfg(&mut host, def);
    assert!(hr.is_identity());
    assert!(hr.values.images.is_empty());
    let after_insts: Vec<Vec<ValueId>> =
        host.module.blocks.iter().map(|blk| blk.instructions.clone()).collect();
    assert_eq!(before_insts, after_insts);
}

fn build_sink_and_clone_chain(hot_count: usize) -> (HostModule, ValueId) {
    let (mut b, lid, _sgpr) = make_chain(3);
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k7 = b.value(0, Ty::U32, Op::Bits(7));
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let sinkable = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lid, k1]));
    let clonable = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k7])));
    let load_eff = b.effect(0, |a| vec4_buf_load(a, cbv, lid));
    let loaded = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(load_eff)));
    let ex0 = b.value(0, Ty::U32, Op::Extract { value: loaded, index: 0 });
    let ex1 = b.value(0, Ty::U32, Op::Extract { value: loaded, index: 1 });
    let ex2 = b.value(0, Ty::U32, Op::Extract { value: loaded, index: 2 });
    let b0_mix = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[clonable, ex0])));
    b.effect(0, |a| lds_store(a, lid, b0_mix));

    add_hot_pressure(&mut b, 1, lid, hot_count);

    let s0 = b.value(2, Ty::U32, Op::Extract { value: sinkable, index: 0 });
    let s1 = b.value(2, Ty::U32, Op::Extract { value: sinkable, index: 1 });
    let m0 = b.value(2, Ty::U32, Op::Int(IntOp::Xor, args(&[s0, s1])));
    let m1 = b.value(2, Ty::U32, Op::Int(IntOp::Xor, args(&[clonable, ex1])));
    let m2 = b.value(2, Ty::U32, Op::Int(IntOp::Xor, args(&[m0, m1])));
    let m3 = b.value(2, Ty::U32, Op::Int(IntOp::Xor, args(&[m2, ex2])));
    b.effect(2, |a| lds_store(a, lid, m3));
    b.close_effect_phis();

    let mut host = native_host(b);
    let n = host.module.values.len();
    let mut desc_repr = vec![None; n];
    desc_repr[cbv.index()] = Some(DescRepr::Bda);
    let mut desc_flags = vec![DescFlags::NONE; n];
    desc_flags[cbv.index()] = DescFlags::IMMUTABLE_CBV.union(DescFlags::UNIFORM_SLOT);
    let mut mem_plan = conservative_mem_plans(&host.module);
    mem_plan.insert(load_eff, MemEmitPlan { ssbo_ro: true, live_word_mask: 0b0111, ..Default::default() });
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr,
        desc_flags,
        mem_plan,
        ..Default::default()
    };
    (host, sinkable)
}

#[test]
fn split_threshold_sinks_and_schedules_without_cloning_in_middle_band() {
    let def = RematConfig::default();

    let (mut host_mid, sinkable_mid) = build_sink_and_clone_chain(72);
    let orig_vals_mid = host_mid.module.values.len();
    let (before_mid, after_mid, hr_mid) = run_with_cfg(&mut host_mid, def);
    assert!(before_mid.global_peak_varying > def.trigger_varying_dwords);
    assert!(before_mid.global_peak_varying <= def.clone_trigger_varying_dwords);
    assert!(before_mid.global_peak_total <= def.clone_trigger_total_dwords);
    assert!(!before_mid.should_clone(&def));
    assert_eq!(block_of(&host_mid, hr_mid.values.kept(sinkable_mid).unwrap()), Some(2));
    assert_eq!(host_mid.module.values.len(), orig_vals_mid);
    assert_eq!(count_int_adds(&host_mid, 2), 0);
    assert_eq!(count_buf_loads(&host_mid, 2), 0);
    assert!(after_mid.peak_varying[1] < before_mid.peak_varying[1]);

    let (mut host_hi, sinkable_hi) = build_sink_and_clone_chain(96);
    let orig_vals_hi = host_hi.module.values.len();
    let (before_hi, after_hi, hr_hi) = run_with_cfg(&mut host_hi, def);
    assert!(before_hi.should_clone(&def));
    assert_eq!(block_of(&host_hi, hr_hi.values.kept(sinkable_hi).unwrap()), Some(2));
    assert!(host_hi.module.values.len() > orig_vals_hi);
    assert!(count_int_adds(&host_hi, 2) >= 1);
    assert_eq!(count_buf_loads(&host_hi, 2), 1);
    assert!(after_hi.peak_varying[1] + 4 <= before_hi.peak_varying[1]);

    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let mut bundles = Vec::new();
    for i in 0..19u64 {
        let k = b.value(0, Ty::U32, Op::Bits(i * 16));
        let off = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k])));
        let eff = b.effect(0, |a| vec4_buf_load(a, cbv, off));
        let ld = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(eff)));
        let mut elems = Vec::with_capacity(4);
        for lane in 0..4u8 {
            let ex = b.value(0, Ty::U32, Op::Extract { value: ld, index: lane });
            let bc = b.value(0, Ty::F32, Op::Bitcast(ex));
            elems.push(bc);
        }
        bundles.push(elems);
    }
    for elems in bundles {
        let mut acc = b.value(0, Ty::U32, Op::Bitcast(elems[0]));
        for &e in &elems[1..] {
            let u = b.value(0, Ty::U32, Op::Bitcast(e));
            acc = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[acc, u])));
        }
        b.effect(0, |a| lds_store(a, lid, acc));
    }
    let mut host_intra = native_host(b);
    let orig_intra_vals = host_intra.module.values.len();
    let (before_i, after_i, _) = run_with_cfg(&mut host_intra, def);
    assert!(before_i.global_peak_varying > def.trigger_varying_dwords);
    assert!(before_i.global_peak_varying <= def.clone_trigger_varying_dwords);
    assert!(before_i.global_peak_total <= def.clone_trigger_total_dwords);
    assert!(!before_i.should_clone(&def));
    assert!(after_i.peak_varying[0] < before_i.peak_varying[0]);
    assert_eq!(host_intra.module.values.len(), orig_intra_vals);
}

#[allow(clippy::too_many_arguments)]
fn emit_leaf_ladder(
    b: &mut Build,
    cur_hdr: usize,
    start_idx: usize,
    n_leaves: usize,
    lid: ValueId,
    pure_v: ValueId,
    ex1: ValueId,
    ex2: ValueId,
    leaves: &mut Vec<usize>,
) -> (StructuredNode, usize) {
    let fill_leaf = |b: &mut Build, leaf: usize, idx: usize| {
        let k = b.value(leaf, Ty::U32, Op::Bits((idx as u64) + 100));
        let t0 = b.value(leaf, Ty::U32, Op::Int(IntOp::Xor, args(&[pure_v, k])));
        let t1 = b.value(leaf, Ty::U32, Op::Int(IntOp::Xor, args(&[ex1, ex2])));
        let out = b.value(leaf, Ty::U32, Op::Int(IntOp::Xor, args(&[t0, t1])));
        b.effect(leaf, |a| lds_store(a, lid, out));
    };
    let kc = b.value(cur_hdr, Ty::U32, Op::Bits((start_idx as u64) + 1));
    let cond = b.value(cur_hdr, Ty::BOOL, cmp_lt(lid, kc));
    let yes = b.block();
    if n_leaves == 2 {
        let no = b.block();
        let merge = b.block();
        b.branch(cur_hdr, cond, yes, no);
        b.effect_phi(yes);
        fill_leaf(b, yes, start_idx);
        b.jump(yes, merge);
        leaves.push(yes);
        b.effect_phi(no);
        fill_leaf(b, no, start_idx + 1);
        b.jump(no, merge);
        leaves.push(no);
        b.effect_phi(merge);
        let node = StructuredNode::If {
            header: BlockId(cur_hdr),
            yes: vec![StructuredNode::Block(BlockId(yes))],
            no: vec![StructuredNode::Block(BlockId(no))],
            merge: BlockId(merge),
        };
        (node, merge)
    } else {
        let sub_hdr = b.block();
        let merge = b.block();
        b.branch(cur_hdr, cond, yes, sub_hdr);
        b.effect_phi(yes);
        fill_leaf(b, yes, start_idx);
        b.jump(yes, merge);
        leaves.push(yes);
        b.effect_phi(sub_hdr);
        let (sub_node, sub_merge) =
            emit_leaf_ladder(b, sub_hdr, start_idx + 1, n_leaves - 1, lid, pure_v, ex1, ex2, leaves);
        b.jump(sub_merge, merge);
        b.effect_phi(merge);
        let node = StructuredNode::If {
            header: BlockId(cur_hdr),
            yes: vec![StructuredNode::Block(BlockId(yes))],
            no: vec![sub_node, StructuredNode::Block(BlockId(sub_merge))],
            merge: BlockId(merge),
        };
        (node, merge)
    }
}

fn build_fanout_leaves(n_leaves: usize) -> (HostModule, Vec<usize>) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k7 = b.value(0, Ty::U32, Op::Bits(7));
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let pure_v = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k7])));
    let ld_eff = b.effect(0, |a| vec4_buf_load(a, cbv, lid));
    let loaded = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ld_eff)));
    let ex0 = b.value(0, Ty::U32, Op::Extract { value: loaded, index: 0 });
    let ex1 = b.value(0, Ty::U32, Op::Extract { value: loaded, index: 1 });
    let ex2 = b.value(0, Ty::U32, Op::Extract { value: loaded, index: 2 });
    let b0_mix = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[pure_v, ex0])));
    b.effect(0, |a| lds_store(a, lid, b0_mix));

    let b_hot = b.block();
    b.jump(0, b_hot);
    b.effect_phi(b_hot);
    add_hot_pressure(&mut b, b_hot, lid, 20);

    let mut leaves = Vec::with_capacity(n_leaves);
    let (tree, merge) = emit_leaf_ladder(&mut b, b_hot, 0, n_leaves, lid, pure_v, ex1, ex2, &mut leaves);
    b.close_effect_phis();
    b.m.regions = vec![StructuredNode::Block(BlockId(0)), tree, StructuredNode::Return(BlockId(merge))];

    let mut host = native_host(b);
    let n = host.module.values.len();
    let mut desc_repr = vec![None; n];
    desc_repr[cbv.index()] = Some(DescRepr::Bda);
    let mut desc_flags = vec![DescFlags::NONE; n];
    desc_flags[cbv.index()] = DescFlags::IMMUTABLE_CBV.union(DescFlags::UNIFORM_SLOT);
    let mut mem_plan = conservative_mem_plans(&host.module);
    mem_plan.insert(ld_eff, MemEmitPlan { ssbo_ro: true, live_word_mask: 0b0111, ..Default::default() });
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr,
        desc_flags,
        mem_plan,
        ..Default::default()
    };
    (host, leaves)
}

#[test]
fn tightened_clone_caps_and_budget_enforced() {
    let def = RematConfig::default();
    assert_eq!(def.clone_trigger_total_dwords, 120);
    assert_eq!(def.clone_trigger_varying_dwords, 96);
    assert_eq!(def.max_clones_abs, 1024);
    assert_eq!(def.max_pure_clone_sites, 4);
    assert_eq!(def.max_load_clone_sites, 3);
    assert_eq!(def.clone_budget(0), 128);
    assert_eq!(def.clone_budget(600), 128);
    assert_eq!(def.clone_budget(768), 128);
    assert_eq!(def.clone_budget(1200), 200);
    assert_eq!(def.clone_budget(6144), 1024);
    assert_eq!(def.clone_budget(20_000), 1024);
    assert_eq!(RematConfig { max_clones_abs: 64, ..def }.clone_budget(1000), 64);
    assert_eq!(def.effective_clone_budget(20_000, 192, 168), 1024);
    assert_eq!(def.effective_clone_budget(20_000, 192, 169), 2048);
    assert_eq!(def.effective_clone_budget(20_000, 193, 120), 2048);
    assert_eq!(def.effective_clone_budget(6144, 200, 180), 1228);

    let cfg = low_cfg();

    let (mut host3, leaves3) = build_fanout_leaves(3);
    run_with_cfg(&mut host3, cfg);
    for &leaf in &leaves3 {
        assert_eq!(count_int_adds(&host3, leaf), 1);
        assert_eq!(count_buf_loads(&host3, leaf), 1);
    }

    let (mut host4, leaves4) = build_fanout_leaves(4);
    run_with_cfg(&mut host4, cfg);
    for &leaf in &leaves4 {
        assert_eq!(count_int_adds(&host4, leaf), 1);
        assert_eq!(count_buf_loads(&host4, leaf), 0);
    }

    let (mut host5, leaves5) = build_fanout_leaves(5);
    run_with_cfg(&mut host5, cfg);
    for &leaf in &leaves5 {
        assert_eq!(count_int_adds(&host5, leaf), 0);
        assert_eq!(count_buf_loads(&host5, leaf), 0);
    }
}

#[test]
fn hot_live_in_or_matches_iterating_hot_blocks() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let v_across_1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k1])));
    let v_across_both = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k2])));
    let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k1));

    let b1_hot = b.block();
    let b2_cold = b.block();
    let b3_hot = b.block();
    let b4_cold = b.block();
    let b5_cold = b.block();
    let b6_cold = b.block();
    let merge = b.block();

    b.branch(0, cond, b1_hot, b5_cold);
    b.effect_phi(b1_hot);
    add_hot_pressure(&mut b, b1_hot, lid, 20);
    b.jump(b1_hot, b2_cold);

    b.effect_phi(b2_cold);
    b.effect(b2_cold, |a| lds_store(a, lid, v_across_1));
    let v_across_3 = b.value(b2_cold, Ty::U32, Op::Int(IntOp::Xor, args(&[lid, k2])));
    b.jump(b2_cold, b3_hot);

    b.effect_phi(b3_hot);
    add_hot_pressure(&mut b, b3_hot, lid, 20);
    b.jump(b3_hot, b4_cold);

    b.effect_phi(b4_cold);
    let out4 = b.value(b4_cold, Ty::U32, Op::Int(IntOp::Xor, args(&[v_across_both, v_across_3])));
    b.effect(b4_cold, |a| lds_store(a, lid, out4));
    b.jump(b4_cold, merge);

    b.effect_phi(b5_cold);
    let cold_cross = b.value(b5_cold, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k1])));
    b.jump(b5_cold, b6_cold);

    b.effect_phi(b6_cold);
    b.effect(b6_cold, |a| lds_store(a, lid, cold_cross));
    b.jump(b6_cold, merge);

    b.effect_phi(merge);
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![
                StructuredNode::Block(BlockId(b1_hot)),
                StructuredNode::Block(BlockId(b2_cold)),
                StructuredNode::Block(BlockId(b3_hot)),
                StructuredNode::Block(BlockId(b4_cold)),
            ],
            no: vec![
                StructuredNode::Block(BlockId(b5_cold)),
                StructuredNode::Block(BlockId(b6_cold)),
            ],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];

    let host = native_host(b);
    host.verify().unwrap();
    let (pressure, dom) = analyze_only(&host, low_cfg());
    assert!(pressure.hot_block[b1_hot]);
    assert!(pressure.hot_block[b3_hot]);
    assert!(!pressure.hot_block[b5_cold]);
    assert!(!pressure.hot_block[b6_cold]);
    assert!(pressure.is_live_at_any_hot_block(v_across_1));
    assert!(pressure.is_live_at_any_hot_block(v_across_3));
    assert!(pressure.is_live_at_any_hot_block(v_across_both));
    assert_ne!(pressure.val_slot[cold_cross.index()], u32::MAX);
    assert!(!pressure.is_live_at_any_hot_block(cold_cross));
    assert!(!pressure.sink_relieves_hot_block(&dom, cold_cross, b5_cold, b6_cold));
    assert!(!pressure.consumer_past_hot(&dom, cold_cross, b5_cold, b6_cold));
    assert!(!pressure.consumer_past_prior_hot(&dom, cold_cross, b5_cold, b6_cold));

    for i in 0..host.module.values.len() {
        let v = ValueId(i as u32);
        let expected = pressure.hot_blocks.iter().any(|&hb| pressure.is_live_in(hb, v));
        assert_eq!(pressure.is_live_at_any_hot_block(v), expected);
    }

    let cold_cfg = RematConfig { target_total_dwords: 999, target_varying_dwords: 999, ..Default::default() };
    let (cold_p, _) = analyze_only(&host, cold_cfg);
    assert!(cold_p.hot_blocks.is_empty());
    assert!(cold_p.hot_live_in_or.iter().all(|&w| w == 0));
    for i in 0..host.module.values.len() {
        assert!(!cold_p.is_live_at_any_hot_block(ValueId(i as u32)));
    }
}

#[test]
fn dead_affects_multiword_load_gates_mask_refresh() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k1));
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let e_ld = b.effect(0, |a| vec4_buf_load(a, cbv, lid));
    let v_ld = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(e_ld)));
    let ex0 = b.value(0, Ty::U32, Op::Extract { value: v_ld, index: 0 });
    let ex1 = b.value(0, Ty::U32, Op::Extract { value: v_ld, index: 1 });
    let sel = b.value(0, Ty::V(Scalar::U32, 4), Op::Select { condition: cond, yes: v_ld, no: v_ld });
    let alu = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k1])));
    b.effect(0, |a| lds_store(a, lid, ex0));
    b.close_effect_phis();

    let mut host = native_host(b);
    let n = host.module.values.len();
    let mut desc_repr = vec![None; n];
    desc_repr[cbv.index()] = Some(DescRepr::Bda);
    let mut mem_plan = conservative_mem_plans(&host.module);
    mem_plan.insert(e_ld, MemEmitPlan { ssbo_ro: true, live_word_mask: 0b0011, ..Default::default() });
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr,
        desc_flags: vec![DescFlags::NONE; n],
        mem_plan,
        ..Default::default()
    };

    let dead_only = |id: ValueId| {
        let mut d = vec![false; n];
        d[id.index()] = true;
        d
    };

    assert!(!dead_affects_multiword_load(&host, &vec![false; n]));
    assert!(!dead_affects_multiword_load(&host, &dead_only(alu)));
    assert!(dead_affects_multiword_load(&host, &dead_only(ex1)));
    assert!(dead_affects_multiword_load(&host, &dead_only(sel)));
    assert!(dead_affects_multiword_load(&host, &dead_only(v_ld)));
    assert!(dead_affects_multiword_load(&host, &dead_only(e_ld)));

    host.mem_meta.mem_plan.get_mut(&e_ld).unwrap().live_word_mask = 0;
    assert!(!dead_affects_multiword_load(&host, &dead_only(ex1)));
    assert!(!dead_affects_multiword_load(&host, &dead_only(sel)));
    assert!(!dead_affects_multiword_load(&host, &dead_only(v_ld)));
    assert!(!dead_affects_multiword_load(&host, &dead_only(e_ld)));
}

fn root_image_desc(b: &mut Build, block: usize, slot: u8) -> ValueId {
    b.value(
        block,
        Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false })),
        Op::Descriptor(ResourceProvenance::Root { slot, kind: ResourceType::Srv }),
    )
}

fn root_sampler_desc(b: &mut Build, block: usize, slot: u8) -> ValueId {
    b.value(
        block,
        Ty::Desc(DescKind::Sampler),
        Op::Descriptor(ResourceProvenance::Root { slot, kind: ResourceType::Sampler }),
    )
}

fn vec4_image_sample(
    after: EffectId,
    img: ValueId,
    smp: ValueId,
    coords: Vec<ValueId>,
    lod: LodMode,
    lod_val: Option<ValueId>,
) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod, clamp: false }),
        space: MemSpace::Image,
        descriptor: Some(img),
        sampler: Some(smp),
        address: Address::Image {
            coords,
            offset: None,
            bias: None,
            compare: None,
            lod: lod_val,
            gradients: Vec::new(),
        },
        data: args(&[]),
        result: Some(Ty::V(Scalar::F32, 4)),
        format: None,
        dmask: 0xf,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

fn count_image_samples(host: &HostModule) -> usize {
    host.module
        .blocks
        .iter()
        .flat_map(|blk| blk.instructions.iter())
        .filter(|&&id| {
            matches!(
                &host.module.values[id.index()].op,
                Op::Mem(a) if matches!(a.op, MemOp::Image(ImageOp::Sample { .. }))
            )
        })
        .count()
}

#[test]
fn non_derivative_image_sample_sinks_cross_and_intra_block_without_cloning() {
    let cfg = low_cfg();

    let (mut b, lid, _sgpr) = make_chain(3);
    let img = root_image_desc(&mut b, 0, 1);
    let smp = root_sampler_desc(&mut b, 0, 2);
    let lod0 = b.value(0, Ty::F32, Op::Bits(0));
    let u0 = b.value(0, Ty::F32, Op::Bitcast(lid));
    let samp_eff = b.effect(0, |a| vec4_image_sample(a, img, smp, vec![u0, u0], LodMode::Lod, Some(lod0)));
    let samp_val = b.value(0, Ty::V(Scalar::F32, 4), Op::Loaded(EffectId(samp_eff)));

    let u1 = b.value(0, Ty::F32, Op::Bitcast(lid));
    let shared_eff = b.effect(0, |a| vec4_image_sample(a, img, smp, vec![u1, u1], LodMode::Lod, Some(lod0)));
    let shared_val = b.value(0, Ty::V(Scalar::F32, 4), Op::Loaded(EffectId(shared_eff)));
    let sh0 = b.value(0, Ty::F32, Op::Extract { value: shared_val, index: 0 });
    let sh0_u = b.value(0, Ty::U32, Op::Bitcast(sh0));
    b.effect(0, |a| lds_store(a, lid, sh0_u));

    add_hot_pressure(&mut b, 1, lid, 20);

    let mut acc = {
        let sh1 = b.value(2, Ty::F32, Op::Extract { value: shared_val, index: 1 });
        b.value(2, Ty::U32, Op::Bitcast(sh1))
    };
    for lane in 0..4u8 {
        let ex = b.value(2, Ty::F32, Op::Extract { value: samp_val, index: lane });
        let u = b.value(2, Ty::U32, Op::Bitcast(ex));
        acc = b.value(2, Ty::U32, Op::Int(IntOp::Xor, args(&[acc, u])));
    }
    b.effect(2, |a| lds_store(a, lid, acc));
    b.close_effect_phis();

    let mut host = native_host(b);
    assert_eq!(count_image_samples(&host), 2);
    let (before, after, hr) = run_with_cfg(&mut host, cfg);
    assert!(before.should_clone(&cfg));
    assert_eq!(count_image_samples(&host), 2);
    assert_eq!(block_of(&host, hr.values.kept(samp_eff).unwrap()), Some(2));
    assert_eq!(block_of(&host, hr.values.kept(shared_eff).unwrap()), Some(0));
    assert!(after.peak_varying[1] + 4 <= before.peak_varying[1]);

    let mut bi = Build::cs(Width::W32, [32, 1, 1]);
    let lid_i = bi.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let img_i = root_image_desc(&mut bi, 0, 1);
    let smp_i = root_sampler_desc(&mut bi, 0, 2);
    let lod_i = bi.value(0, Ty::F32, Op::Bits(0));
    let mut vals = Vec::new();
    for i in 0..6u64 {
        let k = bi.value(0, Ty::U32, Op::Bits(i + 1));
        let idx = bi.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid_i, k])));
        let coord = bi.value(0, Ty::F32, Op::Bitcast(idx));
        let eff = bi.effect(0, |a| vec4_image_sample(a, img_i, smp_i, vec![coord, coord], LodMode::Lod, Some(lod_i)));
        vals.push(bi.value(0, Ty::V(Scalar::F32, 4), Op::Loaded(EffectId(eff))));
    }
    for v in vals {
        let mut sum = bi.value(0, Ty::U32, Op::Bits(0));
        for lane in 0..4u8 {
            let ex = bi.value(0, Ty::F32, Op::Extract { value: v, index: lane });
            let u = bi.value(0, Ty::U32, Op::Bitcast(ex));
            sum = bi.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sum, u])));
        }
        bi.effect(0, |a| lds_store(a, lid_i, sum));
    }
    let mut host_i = native_host(bi);
    assert_eq!(count_image_samples(&host_i), 6);
    let (before_i, after_i, _) = run_with_cfg(&mut host_i, cfg);
    assert_eq!(count_image_samples(&host_i), 6);
    assert!(after_i.peak_varying[0] < before_i.peak_varying[0]);
}

#[test]
fn derivative_ps_image_sample_does_not_sink_across_control_flow() {
    let mut b = Build::ps(Width::W32);
    let u = b.value(0, Ty::F32, Op::Sys(SysValue::FragCoord(0)));
    let vgpr = b.value(0, Ty::U32, Op::Bitcast(u));
    let img = root_image_desc(&mut b, 0, 1);
    let smp = root_sampler_desc(&mut b, 0, 2);
    let imp_eff = b.effect(0, |a| vec4_image_sample(a, img, smp, vec![u, u], LodMode::Implicit, None));
    let imp_val = b.value(0, Ty::V(Scalar::F32, 4), Op::Loaded(EffectId(imp_eff)));
    assert!(b.m.values[imp_eff.index()].op.traits().derivative);
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let cond = b.value(0, Ty::BOOL, cmp_lt(vgpr, k1));

    let b_hot = b.block();
    let b_yes = b.block();
    let b_no = b.block();
    let b_merge = b.block();
    b.jump(0, b_hot);
    b.effect_phi(b_hot);
    let mut live = Vec::with_capacity(20);
    for i in 0..20u64 {
        let k = b.value(b_hot, Ty::U32, Op::Bits(i + 11));
        live.push(b.value(b_hot, Ty::U32, Op::Int(IntOp::Add, args(&[vgpr, k]))));
    }
    let mut hot_acc = live[0];
    for &v in &live[1..] {
        hot_acc = b.value(b_hot, Ty::U32, Op::Int(IntOp::Xor, args(&[hot_acc, v])));
    }
    b.effect(b_hot, |a| export(a, hot_acc));
    b.branch(b_hot, cond, b_yes, b_no);

    b.effect_phi(b_yes);
    let mut acc = b.value(b_yes, Ty::U32, Op::Bits(0));
    for lane in 0..4u8 {
        let ex = b.value(b_yes, Ty::F32, Op::Extract { value: imp_val, index: lane });
        let bits = b.value(b_yes, Ty::U32, Op::Bitcast(ex));
        acc = b.value(b_yes, Ty::U32, Op::Int(IntOp::Xor, args(&[acc, bits])));
    }
    b.effect(b_yes, |a| export(a, acc));
    b.jump(b_yes, b_merge);

    b.effect_phi(b_no);
    b.jump(b_no, b_merge);

    b.effect_phi(b_merge);
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::If {
            header: BlockId(b_hot),
            yes: vec![StructuredNode::Block(BlockId(b_yes))],
            no: vec![StructuredNode::Block(BlockId(b_no))],
            merge: BlockId(b_merge),
        },
        StructuredNode::Return(BlockId(b_merge)),
    ];

    let mut host = native_host(b);
    host.physical = None;
    host.module.lds_bytes = 0;
    let (_, _, hr) = run_with_cfg(&mut host, low_cfg());
    assert_eq!(count_image_samples(&host), 1);
    assert_eq!(block_of(&host, hr.values.kept(imp_eff).unwrap()), Some(0));
}

#[test]
fn load_bit_unpack_projections_sink_as_bundle_cross_and_intra_block() {
    let cfg = low_cfg();

    let (mut b, lid, _sgpr) = make_chain(3);
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let kff = b.value(0, Ty::U32, Op::Bits(0xff));
    let ld_eff = b.effect(0, |a| vec4_buf_load(a, cbv, lid));
    let ld_val = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ld_eff)));
    let ex0 = b.value(0, Ty::U32, Op::Extract { value: ld_val, index: 0 });
    let shr0 = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[ex0, k8])));
    let mask0 = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[shr0, kff])));
    let ex1 = b.value(0, Ty::U32, Op::Extract { value: ld_val, index: 1 });
    let shr1 = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[ex1, k8])));
    let mask1 = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[shr1, kff])));

    add_hot_pressure(&mut b, 1, lid, 20);

    let out = b.value(2, Ty::U32, Op::Int(IntOp::Xor, args(&[mask0, mask1])));
    b.effect(2, |a| lds_store(a, lid, out));
    b.close_effect_phis();

    let mut host = native_host(b);
    let (before, after, hr) = run_with_cfg(&mut host, cfg);
    for orig in [ld_eff, ld_val, ex0, shr0, mask0, ex1, shr1, mask1] {
        assert_eq!(block_of(&host, hr.values.kept(orig).unwrap()), Some(2));
    }
    assert!(after.peak_varying[1] < before.peak_varying[1]);

    let mut bi = Build::cs(Width::W32, [32, 1, 1]);
    let lid_i = bi.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let cbv_i = root_buf_desc(&mut bi, 0, 0, ResourceType::Cbv);
    let k8_i = bi.value(0, Ty::U32, Op::Bits(8));
    let kff_i = bi.value(0, Ty::U32, Op::Bits(0xff));
    let mut items = Vec::new();
    for i in 0..16u64 {
        let k = bi.value(0, Ty::U32, Op::Bits(i * 16));
        let off = bi.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid_i, k])));
        let eff = bi.effect(0, |a| vec4_buf_load(a, cbv_i, off));
        let ld = bi.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(eff)));
        let e0 = bi.value(0, Ty::U32, Op::Extract { value: ld, index: 0 });
        let e1 = bi.value(0, Ty::U32, Op::Extract { value: ld, index: 1 });
        let s0 = bi.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[e0, k8_i])));
        let m0 = bi.value(0, Ty::U32, Op::Int(IntOp::And, args(&[s0, kff_i])));
        let s1 = bi.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[e1, k8_i])));
        let m1 = bi.value(0, Ty::U32, Op::Int(IntOp::And, args(&[s1, kff_i])));
        let packed = bi.value(0, Ty::U32, Op::Int(IntOp::And, args(&[m0, m1])));
        items.push((eff, s0, m0, packed));
    }
    let mut stores = Vec::new();
    for &(_, _, _, packed) in &items {
        stores.push(bi.effect(0, |a| lds_store(a, lid_i, packed)));
    }
    let mut host_i = native_host(bi);
    let (before_i, after_i, hr_i) = run_with_cfg(&mut host_i, cfg);
    assert!(after_i.peak_varying[0] < before_i.peak_varying[0]);
    let pos_of = |v: ValueId| {
        let kept = hr_i.values.kept(v).unwrap();
        host_i.module.blocks[0].instructions.iter().position(|&id| id == kept).unwrap()
    };
    let (last_eff, last_shr, last_mask, last_packed) = items[15];
    assert!(pos_of(stores[0]) < pos_of(last_eff));
    assert!(pos_of(last_eff) < pos_of(last_shr));
    assert!(pos_of(last_shr) < pos_of(last_mask));
    assert!(pos_of(last_mask) < pos_of(last_packed));
    assert!(pos_of(last_packed) < pos_of(stores[15]));
}

#[test]
fn load_proj_bit_unpack_gate_allows_sinking_and_rejects_cloning() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let kff = b.value(0, Ty::U32, Op::Bits(0xff));
    let ld_eff = b.effect(0, |a| vec4_buf_load(a, cbv, lid));
    let ld_val = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ld_eff)));
    let ex = b.value(0, Ty::U32, Op::Extract { value: ld_val, index: 0 });
    let lshr = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[ex, k8])));
    let bfe = b.value(0, Ty::U32, Op::Int(IntOp::Bfe { signed: false }, args(&[ex, k8, k8])));
    let and = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[ex, kff])));
    let mut prod: FxSet<ValueId> = FxSet::default();
    prod.insert(ld_val);
    prod.insert(ex);
    assert!(super::effect_chain::is_load_proj(&b.m, &b.m.values[ex.index()].op, &prod, false, |_| true));
    for id in [lshr, bfe, and] {
        let op = &b.m.values[id.index()].op;
        assert!(super::effect_chain::is_load_proj(&b.m, op, &prod, true, |_| true));
        assert!(!super::effect_chain::is_load_proj(&b.m, op, &prod, false, |_| true));
    }
}
