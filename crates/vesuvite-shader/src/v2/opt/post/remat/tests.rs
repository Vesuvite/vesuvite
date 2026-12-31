use super::*;
use crate::ResourceType;
use crate::v2::certify::Execution;
use crate::v2::cfg::{BlockId, Edge, StructuredNode, Terminator};
use crate::v2::contracts::{WaveLowering, WaveModel, WavePlan};
use crate::v2::host::{
    DescFlags, DescRepr, HalfOrigin, HostMemMeta, HostModule, LoweredSerialStore, MemEmitPlan,
    SliceOwner,
};
use crate::v2::ir::{
    BARRIER_WORKGROUP_SEMANTICS, BoolOp, CmpOp, DescKind, HostOp, HostScope, Input, IntOp,
    HostField, MemAccess, MemFlags, MemOp, MemSpace, Op, PushKey, ResourceProvenance, Scalar, SysValue,
    Ty, ValueId, Width,
};
use crate::v2::opt::post::{PostCtx, dom_children};
use crate::v2::opt::post::tests::conservative_mem_plans;
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::*;

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn certified_native() -> (Execution, WavePlan) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    b.effect(0, |a| lds_store(a, lid, lid));
    b.m.lds_bytes = 128;
    let plan = WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap());
    let e = plan.execution().clone();
    (e, plan)
}

pub(super) fn native_host(mut b: Build) -> HostModule {
    b.m.lds_bytes = b.m.lds_bytes.max(128);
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

fn lane_pairs_host(
    mut b: Build,
    half_origin: Vec<HalfOrigin>,
    high_twin: FxMap<ValueId, ValueId>,
) -> HostModule {
    b.m.lds_bytes = b.m.lds_bytes.max(128);
    HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::LanePairs,
        physical: Some([32, 1, 1]),
        chunks: 1,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin,
        high_twin,
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    }
}

pub(super) fn make_chain(n: usize) -> (Build, ValueId, ValueId) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let mut blocks = vec![0];
    for _ in 1..n {
        blocks.push(b.block());
    }
    for i in 0..n - 1 {
        b.jump(blocks[i], blocks[i + 1]);
        b.effect_phi(blocks[i + 1]);
    }
    let mut regions: Vec<StructuredNode> = blocks[..n - 1]
        .iter()
        .map(|&bi| StructuredNode::Block(BlockId(bi)))
        .collect();
    regions.push(StructuredNode::Return(BlockId(blocks[n - 1])));
    b.m.regions = regions;
    (b, lid, sgpr)
}

pub(super) fn root_buf_desc(b: &mut Build, block: usize, slot: u8, kind: ResourceType) -> ValueId {
    b.value(
        block,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Root { slot, kind }),
    )
}

fn vec4_slot_load(after: EffectId, slot: ValueId, byte: ValueId, guard: Option<ValueId>) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: None,
        sampler: None,
        address: Address::BufferSlot { slot, byte },
        data: Args::new(&[]),
        result: Some(Ty::V(Scalar::U32, 4)),
        format: None,
        dmask: 0xf,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard,
        view: None,
    }))
}

pub(super) fn vec4_buf_load(after: EffectId, desc: ValueId, offset: ValueId) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index: None, offset: Some(offset), soffset: None, constant: 0 },
        data: Args::new(&[]),
        result: Some(Ty::V(Scalar::U32, 4)),
        format: None,
        dmask: 0xf,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

fn buf_store(after: EffectId, desc: ValueId, offset: ValueId, data: ValueId) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Store,
        space: MemSpace::Buffer,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index: None, offset: Some(offset), soffset: None, constant: 0 },
        data: args(&[data]),
        result: None,
        format: None,
        dmask: 0x1,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

pub(super) fn add_hot_pressure(b: &mut Build, hot_block: usize, lid: ValueId, count: usize) -> Vec<ValueId> {
    let mut live = Vec::with_capacity(count);
    for i in 0..count {
        let k = b.value(hot_block, Ty::U32, Op::Bits((i as u64) + 11));
        let v = b.value(hot_block, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k])));
        live.push(v);
    }
    let mut acc = live[0];
    for &v in &live[1..] {
        acc = b.value(hot_block, Ty::U32, Op::Int(IntOp::Xor, args(&[acc, v])));
    }
    b.effect(hot_block, |a| lds_store(a, lid, acc));
    live
}

pub(super) fn low_cfg() -> RematConfig {
    RematConfig {
        trigger_total_dwords: 16,
        trigger_varying_dwords: 12,
        target_total_dwords: 16,
        target_varying_dwords: 12,
        clone_trigger_total_dwords: 16,
        clone_trigger_varying_dwords: 12,
        ..Default::default()
    }
}

pub(super) fn analyze_only(host: &HostModule, cfg: RematConfig) -> (PressureState, Dominance) {
    let (e, plan) = certified_native();
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, 0);
    let dom = Dominance::forward(&host.module);
    let p = PressureState::analyze(host, &ctx, &dom, cfg);
    (p, dom)
}

pub(super) fn run_with_cfg(host: &mut HostModule, cfg: RematConfig) -> (PressureState, PressureState, HostRemap) {
    host.verify().unwrap();
    let (e, plan) = certified_native();
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, 0);
    let dom = Dominance::forward(&host.module);
    let children = dom_children(host.module.blocks.len(), host.module.entry.0, &dom);
    let before = PressureState::analyze(host, &ctx, &dom, cfg);
    let hr = run_with_dom_and_config(host, &ctx, &dom, &children, cfg).unwrap();
    host.verify().unwrap();
    let dom_after = Dominance::forward(&host.module);
    let after = PressureState::analyze(host, &ctx, &dom_after, cfg);
    (before, after, hr)
}

pub(super) fn block_of(host: &HostModule, id: ValueId) -> Option<usize> {
    host.module
        .blocks
        .iter()
        .position(|blk| blk.instructions.contains(&id))
}

/// Word 4 of the record of entry `entry`, pushed, and the slot in it.
fn pushed_slot(b: &mut Build, entry: u16) -> (ValueId, ValueId) {
    let key = PushKey::Plan { slot: 1, entry, kind: vesuvite_gpu_abi::push_plan::Kind::Slot, half: 0 };
    let word = b.value(0, Ty::U32, Op::Host(HostOp::PushWord { key }));
    let mask = b.value(0, Ty::U32, Op::Bits(u64::from(vesuvite_gpu_abi::view_record::SLOT_MASK)));
    (word, b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[word, mask]))))
}

#[test]
fn low_pressure_shader_early_exits_with_identity() {
    let (mut b, lid, sgpr) = make_chain(3);
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, sgpr])));
    b.effect(2, |a| lds_store(a, lid, sum));
    b.close_effect_phis();

    let mut host = native_host(b);
    let before_insts: Vec<Vec<ValueId>> =
        host.module.blocks.iter().map(|blk| blk.instructions.clone()).collect();
    let (_, _, hr) = run_with_cfg(&mut host, RematConfig::default());

    assert!(hr.is_identity());
    assert!(hr.values.images.is_empty());
    let after_insts: Vec<Vec<ValueId>> =
        host.module.blocks.iter().map(|blk| blk.instructions.clone()).collect();
    assert_eq!(before_insts, after_insts);
}

#[test]
fn high_pressure_cross_block_pure_and_desc_remat_cuts_peak_live_dwords() {
    let (mut b, lid, _sgpr) = make_chain(3);
    let shift = b.value(0, Ty::U32, Op::Bits(u64::from(vesuvite_gpu_abi::view_record::START_SHIFT)));
    let mut remat_vals = Vec::new();
    for i in 0..6u16 {
        let (word, slot) = pushed_slot(&mut b, i);
        let start = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[word, shift])));
        let blen = b.value(0, Ty::U32, Op::Host(HostOp::BufferLen { slot, ro: true }));
        let f_val = b.value(0, Ty::F32, Op::Bitcast(lid));
        let ftz = b.value(0, Ty::F32, Op::Host(HostOp::Ftz32 { value: f_val, inline: true, pos_zero: false, nonneg: false }));
        let bc = b.value(0, Ty::U32, Op::Bitcast(ftz));
        let comp = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![start, blen]));
        b.effect(0, |a| lds_store(a, slot, start));
        remat_vals.push((slot, start, blen, bc, comp));
    }

    add_hot_pressure(&mut b, 1, lid, 20);

    for (slot, start, blen, bc, comp) in remat_vals {
        let ex0 = b.value(2, Ty::U32, Op::Extract { value: comp, index: 0 });
        let s0 = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[slot, start])));
        let s1 = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[blen, bc])));
        let s2 = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[s0, s1])));
        let s3 = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[s2, ex0])));
        b.effect(2, |a| lds_store(a, lid, s3));
    }
    b.close_effect_phis();

    let mut host = native_host(b);
    let n = host.module.values.len();
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; n],
        desc_flags: vec![DescFlags::NONE; n],
        mem_plan: conservative_mem_plans(&host.module),
        ..Default::default()
    };
    let cfg = low_cfg();
    let (before, after, _) = run_with_cfg(&mut host, cfg);
    assert!(
        after.peak_total[1] < before.peak_total[1],
        "expected hot block b1 peak total to drop: before={} after={}",
        before.peak_total[1],
        after.peak_total[1]
    );
}

#[test]
fn cross_block_ro_load_bundle_sinks_and_respects_device_clobbers() {
    // Part A: RO load with BufferLen guard cone sinks cleanly across hot block b1 into b2.
    let (mut b, lid, _sgpr) = make_chain(3);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k16 = b.value(0, Ty::U32, Op::Bits(16));
    let (_, slot) = pushed_slot(&mut b, 0);
    let blen = b.value(0, Ty::U32, Op::Host(HostOp::BufferLen { slot, ro: true }));
    let byte = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, blen])));
    let ge = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Ge, signed: false }, args(&[byte, k0])));
    let shr = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[byte, k2])));
    let lt = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[shr, k16])));
    let guard = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: ge, rhs: Some(lt) }));
    let load_eff = b.effect(0, |a| vec4_slot_load(a, slot, byte, Some(guard)));
    let loaded = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(load_eff)));
    let mut bcs = Vec::new();
    for lane in 0..4u8 {
        let ex = b.value(0, Ty::U32, Op::Extract { value: loaded, index: lane });
        let bc = b.value(0, Ty::F32, Op::Bitcast(ex));
        bcs.push(bc);
    }

    add_hot_pressure(&mut b, 1, lid, 20);

    let mut acc = b.value(2, Ty::U32, Op::Bitcast(bcs[0]));
    for &bc in &bcs[1..] {
        let u = b.value(2, Ty::U32, Op::Bitcast(bc));
        acc = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[acc, u])));
    }
    b.effect(2, |a| lds_store(a, lid, acc));
    b.close_effect_phis();

    let mut host = native_host(b);
    let n = host.module.values.len();
    let mut mem_plan = conservative_mem_plans(&host.module);
    mem_plan.insert(load_eff, MemEmitPlan { ssbo_ro: true, live_word_mask: 0xf, ..Default::default() });
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; n],
        desc_flags: vec![DescFlags::NONE; n],
        mem_plan,
        ..Default::default()
    };
    let cfg = low_cfg();
    let (before, after, hr) = run_with_cfg(&mut host, cfg);
    let kept_load = hr.values.kept(load_eff).unwrap();
    assert_eq!(block_of(&host, kept_load), Some(2), "RO load bundle should sink to b2");
    assert!(after.peak_total[1] < before.peak_total[1]);

    // Part B: Writable MemDomain::Device load must NOT sink across a buffer store in b1.
    let (mut b2, lid2, off2) = make_chain(3);
    let uav = root_buf_desc(&mut b2, 0, 0, ResourceType::Uav);
    let dev_load = b2.effect(0, |a| vec4_buf_load(a, uav, off2));
    let dev_val = b2.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(dev_load)));
    add_hot_pressure(&mut b2, 1, lid2, 20);
    b2.effect(1, |a| buf_store(a, uav, off2, lid2));
    let ex = b2.value(2, Ty::U32, Op::Extract { value: dev_val, index: 0 });
    b2.effect(2, |a| lds_store(a, lid2, ex));
    b2.close_effect_phis();

    let mut host2 = native_host(b2);
    let (_, _, hr2) = run_with_cfg(&mut host2, cfg);
    let kept_dev = hr2.values.kept(dev_load).unwrap();
    assert_eq!(block_of(&host2, kept_dev), Some(0), "Device load must stay before buffer store in b1");
}

#[test]
fn immutable_multi_block_ro_load_cloning_preserves_plan_and_refreshes_live_word_mask() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let off = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let b1 = b.block();
    let b2 = b.block();
    let b3 = b.block();
    let b4 = b.block();
    b.jump(0, b1);
    b.effect_phi(b1);
    let cond = b.value(b1, Ty::BOOL, cmp_lt(lid, k1));
    b.branch(b1, cond, b2, b3);
    b.effect_phi(b2);
    b.effect_phi(b3);
    b.jump(b2, b4);
    b.jump(b3, b4);
    b.effect_phi(b4);
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::If {
            header: BlockId(b1),
            yes: vec![StructuredNode::Block(BlockId(b2))],
            no: vec![StructuredNode::Block(BlockId(b3))],
            merge: BlockId(b4),
        },
        StructuredNode::Return(BlockId(b4)),
    ];

    let orig_load = b.effect(0, |a| vec4_buf_load(a, cbv, off));
    let loaded = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(orig_load)));
    let ex0 = b.value(0, Ty::U32, Op::Extract { value: loaded, index: 0 });
    let ex1 = b.value(0, Ty::U32, Op::Extract { value: loaded, index: 1 });
    let ex2 = b.value(0, Ty::U32, Op::Extract { value: loaded, index: 2 });
    let ex3 = b.value(0, Ty::U32, Op::Extract { value: loaded, index: 3 });
    b.effect(0, |a| lds_store(a, lid, ex0));

    add_hot_pressure(&mut b, b1, lid, 20);
    let sum_b2 = b.value(b2, Ty::U32, Op::Int(IntOp::Add, args(&[ex1, ex2])));
    b.effect(b2, |a| lds_store(a, lid, sum_b2));
    b.effect(b3, |a| lds_store(a, lid, ex3));
    b.close_effect_phis();

    let mut host = native_host(b);
    let n = host.module.values.len();
    let mut desc_repr = vec![None; n];
    desc_repr[cbv.index()] = Some(DescRepr::Bda);
    let mut desc_flags = vec![DescFlags::NONE; n];
    desc_flags[cbv.index()] = DescFlags::IMMUTABLE_CBV.union(DescFlags::UNIFORM_SLOT);
    let mut mem_plan = conservative_mem_plans(&host.module);
    mem_plan.insert(
        orig_load,
        MemEmitPlan { ssbo_ro: true, rba2_load: true, wide_width: 4, live_word_mask: 0b1111, ..Default::default() },
    );
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr,
        desc_flags,
        mem_plan,
        ..Default::default()
    };

    let cfg = low_cfg();
    let (before, after, _) = run_with_cfg(&mut host, cfg);
    assert!(after.peak_total[b1] < before.peak_total[b1]);
    assert!(after.peak_varying[b1] < before.peak_varying[b1]);
    let mut load_plans = Vec::new();
    for (block, blk) in host.module.blocks.iter().enumerate() {
        for id in &blk.instructions {
            if matches!(&host.module.values[id.index()].op, Op::Mem(a) if a.space == MemSpace::Buffer) {
                load_plans.push((block, host.mem_meta.mem_plan[id]));
            }
        }
    }
    assert!(load_plans.len() >= 3, "expected original + 2 cloned loads, got {}", load_plans.len());
    for &(_, plan) in &load_plans {
        assert!(plan.ssbo_ro);
        assert!(!plan.already_guarded);
    }
    assert!(load_plans.iter().any(|&(blk, p)| blk == 0 && p.live_word_mask == 0b0001));
    assert!(load_plans.iter().any(|&(blk, p)| blk == b2 && p.live_word_mask == 0b0110));
    assert!(load_plans.iter().any(|&(blk, p)| blk == b3 && p.live_word_mask == 0b1000));
}

#[test]
fn intra_block_ro_load_bundle_sinking_interleaves_eager_loads() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let mut bundles = Vec::new();
    for i in 0..8u64 {
        let k = b.value(0, Ty::U32, Op::Bits(i * 16));
        let off = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k])));
        let eff = b.effect(0, |a| vec4_buf_load(a, cbv, off));
        let ld = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(eff)));
        let mut elems = Vec::new();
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

    let mut host = native_host(b);
    let cfg = low_cfg();
    let (before, after, _) = run_with_cfg(&mut host, cfg);
    assert!(
        after.peak_total[0] < before.peak_total[0],
        "expected intra-block load sinking to reduce peak: before={} after={}",
        before.peak_total[0],
        after.peak_total[0]
    );
}

#[test]
fn loop_depth_safety_never_sinks_or_clones_into_deeper_loop() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let limit = b.value(0, Ty::U32, Op::Bits(8));
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let pure_outer = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, one])));
    let outer_load = b.effect(0, |a| vec4_buf_load(a, cbv, sgpr));
    let outer_ld_v = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(outer_load)));

    let hot = b.block();
    let pre = b.block();
    let header = b.block();
    let body = b.block();
    let cont = b.block();
    let exit = b.block();
    b.jump(0, hot);
    b.effect_phi(hot);
    add_hot_pressure(&mut b, hot, lid, 20);
    b.jump(hot, pre);
    b.effect_phi(pre);
    b.jump(pre, header);
    b.effect_phi(header);
    let iv = b.phi(header, Ty::U32);
    let more = b.value(header, Ty::BOOL, cmp_lt(iv, limit));
    b.branch(header, more, body, exit);
    b.effect_phi(body);
    let ex0 = b.value(body, Ty::U32, Op::Extract { value: outer_ld_v, index: 0 });
    let use_in_loop = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[pure_outer, ex0])));
    b.effect(body, |a| lds_store(a, iv, use_in_loop));
    b.jump(body, cont);
    b.effect_phi(cont);
    let next = b.value(cont, Ty::U32, Op::Int(IntOp::Add, args(&[iv, one])));
    b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(header), exec: ExecMask(ValueId(0)) });
    b.set_phi(iv, vec![(edge_id(pre, 0), zero), (edge_id(cont, 0), next)]);
    b.effect_phi(exit);
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Block(BlockId(hot)),
        StructuredNode::Block(BlockId(pre)),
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

    let mut host = native_host(b);
    let cfg = low_cfg();
    let (_, _, hr) = run_with_cfg(&mut host, cfg);
    let kept_load = hr.values.kept(outer_load).unwrap();
    let kept_pure = hr.values.kept(pure_outer).unwrap();
    assert_eq!(block_of(&host, kept_load), Some(pre), "RO load should sink to depth-0 preheader, not loop");
    assert!(!matches!(block_of(&host, kept_pure), Some(x) if x == header || x == body || x == cont));
    let any_buf_load_in_loop = [header, body, cont].iter().any(|&blk| {
        host.module.blocks[blk]
            .instructions
            .iter()
            .any(|&id| matches!(&host.module.values[id.index()].op, Op::Mem(a) if a.space == MemSpace::Buffer))
    });
    assert!(!any_buf_load_in_loop, "buffer load must never sink or clone into deeper loop");
}

#[test]
fn already_guarded_pinned_serial_blocks_and_high_twin_invariants_hold() {
    // Part A: already_guarded load stays pinned in its If arm and passes verify_guards.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let off = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k1));
    let yes = b.block();
    let yes_hot = b.block();
    let yes_use = b.block();
    let no = b.block();
    let merge = b.block();
    b.branch(0, cond, yes, no);
    b.effect_phi(yes);
    let ag_load = b.effect(yes, |a| vec4_buf_load(a, cbv, off));
    let ag_val = b.value(yes, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ag_load)));
    b.jump(yes, yes_hot);
    b.effect_phi(yes_hot);
    add_hot_pressure(&mut b, yes_hot, lid, 20);
    b.jump(yes_hot, yes_use);
    b.effect_phi(yes_use);
    let ex = b.value(yes_use, Ty::U32, Op::Extract { value: ag_val, index: 0 });
    b.effect(yes_use, |a| lds_store(a, lid, ex));
    b.jump(yes_use, merge);
    b.effect_phi(no);
    b.jump(no, merge);
    b.effect_phi(merge);
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![
                StructuredNode::Block(BlockId(yes)),
                StructuredNode::Block(BlockId(yes_hot)),
                StructuredNode::Block(BlockId(yes_use)),
            ],
            no: vec![StructuredNode::Block(BlockId(no))],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];

    let mut host = native_host(b);
    let n = host.module.values.len();
    let mut desc_repr = vec![None; n];
    desc_repr[cbv.index()] = Some(DescRepr::Bda);
    let mut mem_plan = conservative_mem_plans(&host.module);
    mem_plan.insert(ag_load, MemEmitPlan { ssbo_ro: true, already_guarded: true, ..Default::default() });
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr,
        desc_flags: vec![DescFlags::NONE; n],
        mem_plan,
        ..Default::default()
    };
    host.lowering_meta.guards_coalesced = true;
    let cfg = low_cfg();
    let (_, _, hr) = run_with_cfg(&mut host, cfg);
    assert_eq!(block_of(&host, hr.values.kept(ag_load).unwrap()), Some(yes));

    // Part B: LanePairs high_twin and serial_blocks stay intact and pass H11-H14 verify().
    let mut b2 = Build::cs(Width::W64, [32, 1, 1]);
    let sgpr = b2.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lid64 = b2.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b2.value(0, Ty::U32, Op::Bits(0));
    let k1 = b2.value(0, Ty::U32, Op::Bits(1));
    let lo_twin = b2.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k1])));
    let hi_twin = b2.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k1])));
    let hot2 = b2.block();
    let pre = b2.block();
    let elected = b2.block();
    let merge2 = b2.block();
    b2.jump(0, hot2);
    b2.effect_phi(hot2);
    add_hot_pressure(&mut b2, hot2, lid64, 20);
    b2.jump(hot2, pre);
    b2.effect_phi(pre);
    let entry_bar = b2.effect(pre, |a| {
        Op::Host(HostOp::WorkgroupBarrier {
            after: a,
            slot: None,
            scope: HostScope::Subgroup,
            semantics: BARRIER_WORKGROUP_SEMANTICS,
        })
    });
    let pred = b2.value(pre, Ty::BOOL, cmp_eq(sgpr, k0));
    let ballot = b2.value(pre, Ty::V(Scalar::U32, 4), Op::Host(HostOp::SubgroupBallot { pred }));
    let src_lane = b2.value(pre, Ty::U32, Op::Host(HostOp::BallotFindMsb { ballot }));
    let elect_pred = b2.value(pre, Ty::BOOL, Op::Host(HostOp::Elect));
    b2.branch(pre, elect_pred, elected, merge2);
    b2.effect_phi(elected);
    let serial_add = b2.value(elected, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k0])));
    let host_st = b2.effect(elected, |a| lds_store(a, serial_add, lo_twin));
    b2.jump(elected, merge2);
    b2.effect_phi(merge2);
    let exit_bar = b2.effect(merge2, |a| {
        Op::Host(HostOp::WorkgroupBarrier {
            after: a,
            slot: None,
            scope: HostScope::Subgroup,
            semantics: BARRIER_WORKGROUP_SEMANTICS,
        })
    });
    b2.effect(merge2, |a| lds_store(a, lo_twin, hi_twin));
    b2.close_effect_phis();
    b2.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Block(BlockId(hot2)),
        StructuredNode::If {
            header: BlockId(pre),
            yes: vec![StructuredNode::Block(BlockId(elected))],
            no: Vec::new(),
            merge: BlockId(merge2),
        },
        StructuredNode::Return(BlockId(merge2)),
    ];

    let n2 = b2.m.values.len();
    let mut origin2 = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n2];
    origin2[lo_twin.index()] = HalfOrigin { guest: Some(ValueId(0)), owner: SliceOwner::Slice(0) };
    origin2[hi_twin.index()] = HalfOrigin { guest: Some(ValueId(0)), owner: SliceOwner::Slice(1) };
    let mut twins = FxMap::default();
    twins.insert(lo_twin, hi_twin);
    let mut host2 = lane_pairs_host(b2, origin2, twins);
    host2.lowered_serial_stores.push(LoweredSerialStore {
        guest_stores: vec![host_st],
        host_stores: vec![host_st],
        entry_barrier: entry_bar,
        exit_barrier: exit_bar,
        pre: BlockId(pre),
        header: None,
        body: None,
        elected: BlockId(elected),
        joined: BlockId(merge2),
        continuing: None,
        merge: BlockId(merge2),
        remaining: [k0, k0],
        hits: None,
        source_lane: src_lane,
        elect_pred,
        key_shift: None,
        uniform: true,
    });

    let (_, _, hr2) = run_with_cfg(&mut host2, cfg);
    let kept_lo = hr2.values.kept(lo_twin).unwrap();
    let kept_hi = hr2.values.kept(hi_twin).unwrap();
    assert_eq!(block_of(&host2, kept_lo), Some(0));
    assert_eq!(block_of(&host2, kept_hi), Some(0));
    assert_eq!(host2.high_twin.get(&kept_lo), Some(&kept_hi));
    assert_eq!(block_of(&host2, hr2.values.kept(serial_add).unwrap()), Some(elected));
}

fn vec16_buf_load(after: EffectId, desc: ValueId, offset: ValueId) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index: None, offset: Some(offset), soffset: None, constant: 0 },
        data: Args::new(&[]),
        result: Some(Ty::V(Scalar::U32, 16)),
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

fn build_diamond_slot_load(also_use_in_header: bool) -> (HostModule, ValueId, usize, usize) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k16 = b.value(0, Ty::U32, Op::Bits(16));
    let (_, slot) = pushed_slot(&mut b, 0);
    let blen = b.value(0, Ty::U32, Op::Host(HostOp::BufferLen { slot, ro: true }));
    let byte = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, blen])));
    let ge = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Ge, signed: false }, args(&[byte, k0])));
    let shr = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[byte, k2])));
    let lt = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[shr, k16])));
    let guard = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: ge, rhs: Some(lt) }));
    let load_eff = b.effect(0, |a| vec4_slot_load(a, slot, byte, Some(guard)));
    let loaded = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(load_eff)));
    let mut bcs = Vec::new();
    for lane in 0..4u8 {
        let ex = b.value(0, Ty::U32, Op::Extract { value: loaded, index: lane });
        let bc = b.value(0, Ty::F32, Op::Bitcast(ex));
        bcs.push(bc);
    }
    if also_use_in_header {
        let u0 = b.value(0, Ty::U32, Op::Bitcast(bcs[0]));
        b.effect(0, |a| lds_store(a, lid, u0));
    }

    let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k1));
    let b1 = b.block();
    let b2 = b.block();
    let b3 = b.block();
    b.branch(0, cond, b1, b2);
    b.effect_phi(b1);
    add_hot_pressure(&mut b, b1, lid, 20);
    b.jump(b1, b3);
    b.effect_phi(b2);
    b.jump(b2, b3);
    b.effect_phi(b3);
    let mut acc = b.value(b3, Ty::U32, Op::Bitcast(bcs[0]));
    for &bc in &bcs[1..] {
        let u = b.value(b3, Ty::U32, Op::Bitcast(bc));
        acc = b.value(b3, Ty::U32, Op::Int(IntOp::Add, args(&[acc, u])));
    }
    b.effect(b3, |a| lds_store(a, lid, acc));
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(b1))],
            no: vec![StructuredNode::Block(BlockId(b2))],
            merge: BlockId(b3),
        },
        StructuredNode::Return(BlockId(b3)),
    ];

    let mut host = native_host(b);
    let n = host.module.values.len();
    let mut mem_plan = conservative_mem_plans(&host.module);
    mem_plan.insert(load_eff, MemEmitPlan { ssbo_ro: true, live_word_mask: 0xf, ..Default::default() });
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; n],
        desc_flags: vec![DescFlags::NONE; n],
        mem_plan,
        ..Default::default()
    };
    (host, load_eff, b1, b3)
}

#[test]
fn diamond_if_hot_arm_sinks_and_clones_buffer_slot_ro_load_into_merge() {
    let cfg = low_cfg();

    // Part A: RO load with 6-op BufferSlot guard cone sinks across hot diamond arm b1 into merge b3.
    let (mut host_sink, load_sink, b1, b3) = build_diamond_slot_load(false);
    assert_eq!(Dominance::forward(&host_sink.module).idom(b3), Some(0));
    let (before_s, after_s, hr_s) = run_with_cfg(&mut host_sink, cfg);
    assert_eq!(block_of(&host_sink, hr_s.values.kept(load_sink).unwrap()), Some(b3));
    assert!(after_s.peak_total[b1] < before_s.peak_total[b1]);

    // Part B: Same load also used in b0 clones its 6-op BufferSlot guard cone into merge b3.
    let (mut host_clone, _load_clone, b1c, b3c) = build_diamond_slot_load(true);
    let (before_c, after_c, _) = run_with_cfg(&mut host_clone, cfg);
    assert!(after_c.peak_total[b1c] < before_c.peak_total[b1c]);
    let has_cloned_load_in_merge = host_clone.module.blocks[b3c]
        .instructions
        .iter()
        .any(|&id| matches!(&host_clone.module.values[id.index()].op, Op::Mem(a) if a.space == MemSpace::Buffer));
    assert!(has_cloned_load_in_merge, "expected BufferSlot RO load + guard cone to clone into merge b3");
}

#[test]
fn wide_v16_load_with_32_consumers_sinks_across_blocks_and_intra_block() {
    let cfg = low_cfg();

    // Part A: Cross-block V(U32, 16) load with 16 Extract + 16 Bitcast = 32 consumers sinks to b2.
    let (mut b, lid, off) = make_chain(3);
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let load_eff = b.effect(0, |a| vec16_buf_load(a, cbv, off));
    let loaded = b.value(0, Ty::V(Scalar::U32, 16), Op::Loaded(EffectId(load_eff)));
    let mut bcs = Vec::with_capacity(16);
    for lane in 0..16u8 {
        let ex = b.value(0, Ty::U32, Op::Extract { value: loaded, index: lane });
        let bc = b.value(0, Ty::F32, Op::Bitcast(ex));
        bcs.push(bc);
    }
    add_hot_pressure(&mut b, 1, lid, 20);
    let mut acc = b.value(2, Ty::U32, Op::Bitcast(bcs[0]));
    for &bc in &bcs[1..] {
        let u = b.value(2, Ty::U32, Op::Bitcast(bc));
        acc = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[acc, u])));
    }
    b.effect(2, |a| lds_store(a, lid, acc));
    b.close_effect_phis();

    let mut host = native_host(b);
    let (before, after, hr) = run_with_cfg(&mut host, cfg);
    assert_eq!(block_of(&host, hr.values.kept(load_eff).unwrap()), Some(2));
    assert!(
        after.peak_total[1] + 12 <= before.peak_total[1],
        "expected full V16 bundle to sink across b1: before={} after={}",
        before.peak_total[1],
        after.peak_total[1]
    );

    // Part B: Intra-block eager V(U32, 16) loads with 32 consumers each interleave to cut peak.
    let mut b2 = Build::cs(Width::W32, [32, 1, 1]);
    let lid2 = b2.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let cbv2 = root_buf_desc(&mut b2, 0, 0, ResourceType::Cbv);
    let mut bundles = Vec::new();
    for i in 0..3u64 {
        let k = b2.value(0, Ty::U32, Op::Bits(i * 64));
        let addr = b2.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid2, k])));
        let eff = b2.effect(0, |a| vec16_buf_load(a, cbv2, addr));
        let ld = b2.value(0, Ty::V(Scalar::U32, 16), Op::Loaded(EffectId(eff)));
        let mut elems = Vec::with_capacity(16);
        for lane in 0..16u8 {
            let ex = b2.value(0, Ty::U32, Op::Extract { value: ld, index: lane });
            let bc = b2.value(0, Ty::F32, Op::Bitcast(ex));
            elems.push(bc);
        }
        bundles.push(elems);
    }
    for elems in bundles {
        let mut sum = b2.value(0, Ty::U32, Op::Bitcast(elems[0]));
        for &e in &elems[1..] {
            let u = b2.value(0, Ty::U32, Op::Bitcast(e));
            sum = b2.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sum, u])));
        }
        b2.effect(0, |a| lds_store(a, lid2, sum));
    }

    let mut host2 = native_host(b2);
    let (before2, after2, _) = run_with_cfg(&mut host2, cfg);
    assert!(
        after2.peak_total[0] < before2.peak_total[0],
        "expected intra-block V16 sinking to cut peak: before={} after={}",
        before2.peak_total[0],
        after2.peak_total[0]
    );
}

#[test]
fn dead_mem_lanes_excluded_from_1dw_ro_load_sink_and_clone_when_predicates_lowered() {
    let build = |also_use_in_header: bool| {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let (k1, k2) = (b.value(0, Ty::U32, Op::Bits(1)), b.value(0, Ty::U32, Op::Bits(2)));
        let (_, slot) = pushed_slot(&mut b, 0);
        let local_exec = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ValueId(0)])));
        let guard = b.value(0, Ty::BOOL, cmp_lt(lid, k2));
        let load_eff = b.effect(0, |after| Op::Mem(Box::new(MemAccess {
            after, op: MemOp::Load, space: MemSpace::Buffer, descriptor: None, sampler: None,
            address: Address::BufferSlot { slot, byte: lid }, data: Args::new(&[]),
            result: Some(Ty::U32), format: None, dmask: 0x1, flags: MemFlags::default(),
            lanes: ExecMask(local_exec), guard: Some(guard), view: None,
        })));
        let loaded = b.value(0, Ty::U32, Op::Loaded(EffectId(load_eff)));
        if also_use_in_header { b.effect(0, |a| lds_store(a, lid, loaded)); }
        let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k1));
        let (b1, b2, b3) = (b.block(), b.block(), b.block());
        b.branch(0, cond, b1, b2);
        b.effect_phi(b1); add_hot_pressure(&mut b, b1, lid, 20); b.jump(b1, b3);
        b.effect_phi(b2); b.jump(b2, b3);
        b.effect_phi(b3); b.effect(b3, |a| lds_store(a, lid, loaded));
        b.close_effect_phis();
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(b1))],
                no: vec![StructuredNode::Block(BlockId(b2))], merge: BlockId(b3),
            },
            StructuredNode::Return(BlockId(b3)),
        ];
        let mut host = native_host(b);
        let n = host.module.values.len();
        let mut mem_plan = conservative_mem_plans(&host.module);
        mem_plan.insert(load_eff, MemEmitPlan { ssbo_ro: true, live_word_mask: 0x1, ..Default::default() });
        host.mem_meta = HostMemMeta {
            sealed: true, read_only_buffers: true, desc_repr: vec![None; n],
            desc_flags: vec![DescFlags::NONE; n], mem_plan, ..Default::default()
        };
        host.lowering_meta.predicates_lowered = true;
        (host, load_eff, local_exec, b1, b3)
    };
    let cfg = low_cfg();
    let (mut hs, load_s, exec_s, b1s, b3s) = build(false);
    let (bs, as_, hrs) = run_with_cfg(&mut hs, cfg);
    assert!(!bs.is_live_in(b3s, exec_s));
    assert_eq!(block_of(&hs, hrs.values.kept(load_s).unwrap()), Some(b3s));
    assert!(as_.peak_total[b1s] < bs.peak_total[b1s]);

    let (mut hc, _load_c, exec_c, b1c, b3c) = build(true);
    let (bc, ac, _) = run_with_cfg(&mut hc, cfg);
    assert!(!bc.is_live_in(b3c, exec_c));
    assert!(ac.peak_varying[b1c] < bc.peak_varying[b1c]);
    assert!(hc.module.blocks[b3c].instructions.iter().any(|&id| matches!(&hc.module.values[id.index()].op, Op::Mem(a) if a.space == MemSpace::Buffer)));
}

#[test]
fn heavy_host_ops_never_clone_but_still_sink_when_single_use() {
    let (mut b, lid, _sgpr) = make_chain(3);
    let base = b.value(0, Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let slot = b.value(0, Ty::U32, Op::Host(HostOp::HeapWord { base, index: k0, word: 4 }));
    let len_shared = b.value(0, Ty::U32, Op::Host(HostOp::BufferLen { slot, ro: true }));
    let len_sink = b.value(0, Ty::U32, Op::Host(HostOp::BufferLen { slot, ro: false }));
    let f_shared = b.value(0, Ty::F32, Op::Bitcast(lid));
    let ftz_shared = b.value(0, Ty::F32, Op::Host(HostOp::Ftz32 { value: f_shared, inline: true, pos_zero: false, nonneg: false }));
    let f_sink = b.value(0, Ty::F32, Op::Bitcast(lid));
    let ftz_sink = b.value(0, Ty::F32, Op::Host(HostOp::Ftz32 { value: f_sink, inline: true, pos_zero: false, nonneg: false }));
    let cheap = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k1])));
    let ftz_s_u = b.value(0, Ty::U32, Op::Bitcast(ftz_shared));
    let m0 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[slot, len_shared])));
    let m1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[ftz_s_u, cheap])));
    b.effect(0, |a| lds_store(a, m0, m1));
    add_hot_pressure(&mut b, 1, lid, 20);
    let u0 = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[slot, len_shared])));
    let u1 = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[len_sink, cheap])));
    let u2 = b.value(2, Ty::U32, Op::Bitcast(ftz_shared));
    let u3 = b.value(2, Ty::U32, Op::Bitcast(ftz_sink));
    let u4 = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[u0, u1])));
    let u5 = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[u2, u3])));
    let u6 = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[u4, u5])));
    b.effect(2, |a| lds_store(a, lid, u6));
    b.close_effect_phis();
    let mut host = native_host(b);
    let (_, _, hr) = run_with_cfg(&mut host, low_cfg());
    let count = |f: fn(&Op) -> bool| host.module.values.iter().filter(|v| f(&v.op)).count();
    assert_eq!(count(|o| matches!(o, Op::Host(HostOp::HeapWord { .. }))), 1);
    assert_eq!(count(|o| matches!(o, Op::Host(HostOp::BufferLen { .. }))), 2);
    assert_eq!(count(|o| matches!(o, Op::Host(HostOp::Ftz32 { .. }))), 2);
    assert_eq!(block_of(&host, hr.values.kept(len_sink).unwrap()), Some(2));
    assert_eq!(block_of(&host, hr.values.kept(ftz_sink).unwrap()), Some(2));
}
