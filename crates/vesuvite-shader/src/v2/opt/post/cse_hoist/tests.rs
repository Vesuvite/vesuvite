use super::*;
use crate::ResourceType;
use crate::v2::certify::Execution;
use crate::v2::cfg::{BlockId, StructuredNode, Terminator};
use crate::v2::contracts::{WaveLowering, WaveModel, WavePlan};
use crate::v2::host::{
    ChunkGeometry, DescFlags, DescRepr, HalfOrigin, HostMemMeta, HostModule, Image, LoweredRendezvousIf,
    LoweredSerialStore, MemEmitPlan, PostRemap, ScratchBounds, SliceOwner,
};
use crate::v2::ir::{
    BARRIER_WORKGROUP_SEMANTICS, BoolOp, DescKind, HandleKey, HostOp, HostScope, HostTexel, Input, IntOp, MemAccess,
    HostField, MemFlags, MemOp, MemSpace, Op, PushKey, ResourceProvenance, Scalar, SysValue, Ty, ValueId,
    Width,
};
use crate::v2::opt::post::PostCtx;
use crate::v2::opt::post::tests::{conservative_mem_plans, diamond_regions};
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::*;

/// Word 4 of the record of entry `entry`, pushed.
pub(super) fn pushed_word(b: &mut Build, block: usize, entry: u16) -> ValueId {
    let key = PushKey::Plan { slot: 1, entry, kind: vesuvite_gpu_abi::push_plan::Kind::Slot, half: 0 };
    b.value(block, Ty::U32, Op::Host(HostOp::PushWord { key }))
}

/// The slot in word 4 of a record.
pub(super) fn slot_in(b: &mut Build, block: usize, word: ValueId, mask: ValueId) -> ValueId {
    b.value(block, Ty::U32, Op::Int(IntOp::And, args(&[word, mask])))
}

/// The start in word 4 of a record.
pub(super) fn start_in(b: &mut Build, block: usize, word: ValueId, shift: ValueId) -> ValueId {
    b.value(block, Ty::U32, Op::Int(IntOp::Lshr, args(&[word, shift])))
}

/// What [`slot_in`] and [`start_in`] cut with.
pub(super) fn record_cuts(b: &mut Build) -> (ValueId, ValueId) {
    use vesuvite_gpu_abi::view_record::{SLOT_MASK, START_SHIFT};
    (b.value(0, Ty::U32, Op::Bits(u64::from(SLOT_MASK))), b.value(0, Ty::U32, Op::Bits(u64::from(START_SHIFT))))
}

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

pub(super) fn certified_native() -> (Execution, WavePlan) {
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

pub(super) fn split_host(mut b: Build) -> HostModule {
    b.m.lds_bytes = b.m.lds_bytes.max(128);
    let geometry = ChunkGeometry::new(64, 32, 64).unwrap();
    HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::SplitExchange,
        physical: Some([64, 1, 1]),
        chunks: 2,
        converges: true,
        scratch: Some(ScratchBounds { geometry, cap: 4096 }),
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

pub(super) fn lane_pairs_host(mut b: Build, half_origin: Vec<HalfOrigin>, high_twin: FxMap<ValueId, ValueId>) -> HostModule {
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

pub(super) fn run_budget(host: &mut HostModule, budget: PressureBudget) -> PostRemap {
    host.verify().unwrap();
    let (e, plan) = certified_native();
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, 0);
    let dom = Dominance::forward(&host.module);
    let children = dom_children(host.module.blocks.len(), host.module.entry.0, &dom);
    let hr = run_with_dom_and_budget(host, &ctx, &dom, &children, budget).unwrap();
    host.verify().unwrap();
    hr.values
}

pub(in crate::v2) fn run_default(host: &mut HostModule) -> PostRemap {
    run_budget(host, PressureBudget::default())
}

pub(super) fn block_of(host: &HostModule, id: ValueId) -> Option<usize> {
    host.module
        .blocks
        .iter()
        .position(|blk| blk.instructions.contains(&id))
}

pub(super) struct Diamond {
    pub b: Build,
    pub lid: ValueId,
    pub sgpr: ValueId,
    pub yes: usize,
    pub no: usize,
    pub merge: usize,
}

pub(super) fn make_diamond(guest: Width) -> Diamond {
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
    Diamond { b, lid, sgpr, yes, no, merge }
}

pub(super) struct LoopCfg {
    pub b: Build,
    pub lid: ValueId,
    pub sgpr: ValueId,
    pub header: usize,
    pub body: usize,
    pub exit: usize,
    pub iv: ValueId,
}

pub(super) fn make_loop(guest: Width) -> LoopCfg {
    let mut b = Build::cs(guest, [if guest == Width::W64 { 64 } else { 32 }, 1, 1]);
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
    b.m.blocks[cont].terminator = Terminator::Continue(crate::v2::cfg::Edge {
        to: BlockId(header),
        exec: ExecMask(ValueId(0)),
    });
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
    LoopCfg { b, lid, sgpr, header, body, exit, iv }
}

pub(super) fn make_chain(n: usize) -> (Build, ValueId, ValueId) {
    assert!(n >= 2);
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

pub(super) fn code_const_load(after: EffectId, offset: ValueId) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space: MemSpace::CodeConst,
        descriptor: None,
        sampler: None,
        address: Address::Offset { index: None, offset: Some(offset), soffset: None, constant: 0 },
        data: args(&[]),
        result: Some(Ty::U32),
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

pub(super) fn buf_store(after: EffectId, desc: ValueId, offset: ValueId, val: ValueId) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Store,
        space: MemSpace::Buffer,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index: None, offset: Some(offset), soffset: None, constant: 0 },
        data: args(&[val]),
        result: None,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

pub(super) fn wg_barrier(after: EffectId) -> Op {
    Op::Host(HostOp::WorkgroupBarrier {
        after,
        slot: None,
        scope: HostScope::Workgroup,
        semantics: BARRIER_WORKGROUP_SEMANTICS,
    })
}

pub(super) fn root_buf_desc(b: &mut Build, block: usize, slot: u8, kind: ResourceType) -> ValueId {
    b.value(
        block,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Root { slot, kind }),
    )
}

#[test]
fn commutative_int_ops_deduplicate_regardless_of_operand_order() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let y = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let ops = [IntOp::Add, IntOp::Mul, IntOp::And, IntOp::Min { signed: false }];
    let mut pairs = Vec::new();
    for op in ops {
        let a = b.value(0, Ty::U32, Op::Int(op, args(&[x, y])));
        let c = b.value(0, Ty::U32, Op::Int(op, args(&[y, x])));
        b.effect(0, |after| lds_store(after, a, c));
        pairs.push((a, c));
    }
    let mut host = native_host(b);
    let remap = run_default(&mut host);
    for (a, c) in pairs {
        let kept_a = remap.kept(a).expect("first op kept");
        assert_eq!(remap.image(c), Image::Replaced(kept_a));
    }
}

#[test]
fn reassociated_const_offsets_merge_and_fold_to_base() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let base = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let k12 = b.value(0, Ty::U32, Op::Bits(12));
    let k_neg4 = b.value(0, Ty::U32, Op::Bits(u64::from((-4i32) as u32)));

    let p4 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[base, k4])));
    let p4_p8 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[p4, k8])));
    let p12 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[base, k12])));
    let p4_p0 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[p4, k0])));
    let p4_m4 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[p4, k_neg4])));
    let p0_base = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[k0, base])));
    let base_p0 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[base, k0])));

    b.effect(0, |after| lds_store(after, p4_p8, p12));
    b.effect(0, |after| lds_store(after, p4_p0, p4_m4));
    b.effect(0, |after| lds_store(after, p0_base, base_p0));

    let mut host = native_host(b);
    let remap = run_default(&mut host);
    let kept_base = remap.kept(base).unwrap();
    let kept_p4 = remap.kept(p4).unwrap();
    let kept_p4_p8 = remap.kept(p4_p8).unwrap();
    assert_eq!(remap.image(p12), Image::Replaced(kept_p4_p8));
    assert_eq!(remap.image(p4_p0), Image::Replaced(kept_p4));
    assert_eq!(remap.image(p4_m4), Image::Replaced(kept_base));
    assert_eq!(remap.image(p0_base), Image::Replaced(kept_base));
    assert_eq!(remap.image(base_p0), Image::Replaced(kept_base));
}

#[test]
fn bitcast_identity_roundtrip_and_cross_block_cse() {
    let (mut b, lid, _) = make_chain(2);
    let ident = b.value(0, Ty::U32, Op::Bitcast(lid));
    let as_f32_0 = b.value(0, Ty::F32, Op::Bitcast(lid));
    let roundtrip = b.value(0, Ty::U32, Op::Bitcast(as_f32_0));
    let as_f32_1 = b.value(1, Ty::F32, Op::Bitcast(lid));
    b.effect(1, |after| lds_store(after, ident, roundtrip));
    let f_bits = b.value(1, Ty::U32, Op::Bitcast(as_f32_1));
    b.effect(1, |after| lds_store(after, f_bits, as_f32_1));
    b.close_effect_phis();

    let mut host = native_host(b);
    let remap = run_default(&mut host);
    let kept_lid = remap.kept(lid).unwrap();
    let kept_f32 = remap.kept(as_f32_0).unwrap();
    assert_eq!(remap.image(ident), Image::Replaced(kept_lid));
    assert_eq!(remap.image(roundtrip), Image::Replaced(kept_lid));
    assert_eq!(remap.image(as_f32_1), Image::Replaced(kept_f32));
    assert_eq!(remap.image(f_bits), Image::Replaced(kept_lid));
}

#[test]
fn extract_of_compose_folds_to_element() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let y = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let z = b.value(0, Ty::U32, Op::Bits(7));
    let vec3 = b.value(0, Ty::V(Scalar::U32, 3), Op::Compose(vec![x, y, z]));
    let e0 = b.value(0, Ty::U32, Op::Extract { value: vec3, index: 0 });
    let e1 = b.value(0, Ty::U32, Op::Extract { value: vec3, index: 1 });
    let e2 = b.value(0, Ty::U32, Op::Extract { value: vec3, index: 2 });
    b.effect(0, |after| lds_store(after, e0, e1));
    b.effect(0, |after| lds_store(after, e2, x));

    let mut host = native_host(b);
    let remap = run_default(&mut host);
    assert_eq!(remap.image(e0), Image::Replaced(remap.kept(x).unwrap()));
    assert_eq!(remap.image(e1), Image::Replaced(remap.kept(y).unwrap()));
    assert_eq!(remap.image(e2), Image::Replaced(remap.kept(z).unwrap()));
}

#[test]
fn host_handles_descriptors_and_math_cse_across_dominated_blocks() {
    let (mut b, lid, sgpr) = make_chain(2);
    let f = b.value(0, Ty::F32, Op::Bitcast(lid));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let p0 = b.value(0, Ty::BOOL, cmp_lt(lid, k1));
    let p1 = b.value(0, Ty::BOOL, cmp_eq(sgpr, k1));
    let hkey = HandleKey::TypedBuffer { texel: HostTexel::Float, storage: false };
    let (mask, shift) = record_cuts(&mut b);

    let base0 = b.value(0, Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }));
    let word0 = b.value(0, Ty::U32, Op::Host(HostOp::HeapWord { base: base0, index: sgpr, word: 4 }));
    let slot0 = slot_in(&mut b, 0, word0, mask);
    let start0 = start_in(&mut b, 0, word0, shift);
    let blen0 = b.value(0, Ty::U32, Op::Host(HostOp::BufferLen { slot: slot0, ro: true }));
    let bind0 = b.value(0, Ty::Desc(DescKind::TypedBuffer), Op::Host(HostOp::BindHandle { slot: slot0, key: hkey }));
    let ftz0 = b.value(0, Ty::F32, Op::Host(HostOp::Ftz32 { value: f, inline: true, pos_zero: false, nonneg: false }));
    let clp0 = b.value(0, Ty::F32, Op::Host(HostOp::Clamp01 { value: ftz0, dx10: true, flush_subnorm: false }));
    let bool0 = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: p0, rhs: Some(p1) }));

    let base1 = b.value(1, Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }));
    let word1 = b.value(1, Ty::U32, Op::Host(HostOp::HeapWord { base: base1, index: sgpr, word: 4 }));
    let slot1 = slot_in(&mut b, 1, word1, mask);
    let start1 = start_in(&mut b, 1, word1, shift);
    let blen1 = b.value(1, Ty::U32, Op::Host(HostOp::BufferLen { slot: slot1, ro: true }));
    let bind1 = b.value(1, Ty::Desc(DescKind::TypedBuffer), Op::Host(HostOp::BindHandle { slot: slot1, key: hkey }));
    let ftz1 = b.value(1, Ty::F32, Op::Host(HostOp::Ftz32 { value: f, inline: true, pos_zero: false, nonneg: false }));
    let clp1 = b.value(1, Ty::F32, Op::Host(HostOp::Clamp01 { value: ftz1, dx10: true, flush_subnorm: false }));
    let bool1 = b.value(1, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: p1, rhs: Some(p0) }));

    let clp_u = b.value(1, Ty::U32, Op::Bitcast(clp1));
    let sel = b.value(1, Ty::U32, Op::Select { condition: bool1, yes: start1, no: blen1 });
    let ld = b.effect(1, |after| buffer_load(after, bind1, sel, ValueId(0), false));
    let got = b.value(1, Ty::U32, Op::Loaded(EffectId(ld)));
    b.effect(1, |after| lds_store(after, got, clp_u));
    b.close_effect_phis();

    let mut host = native_host(b);
    let remap = run_default(&mut host);
    for (first, second) in [
        (base0, base1),
        (word0, word1),
        (slot0, slot1),
        (start0, start1),
        (blen0, blen1),
        (bind0, bind1),
        (ftz0, ftz1),
        (clp0, clp1),
        (bool0, bool1),
    ] {
        assert_eq!(remap.image(second), Image::Replaced(remap.kept(first).unwrap()));
    }
}

#[test]
fn lane_pairs_never_merges_across_slices_and_pins_high_twins() {
    let mut b = Build::cs(Width::W64, [32, 1, 1]);
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));

    let s0_a = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k4])));
    let s1_a = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k4])));
    let s0_dup = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k4])));

    let twin_lo = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k8])));
    let twin_hi = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k8])));
    let twin_lo_dup = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k8])));
    let twin_lo_dup2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k8])));

    let u0 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s0_a, s0_dup])));
    let u0b = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[twin_lo_dup, twin_lo_dup2])));
    let u0c = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[u0, u0b])));
    let u1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s1_a, twin_hi])));
    b.effect(0, |a| lds_store(a, u0c, twin_lo));
    b.effect(0, |a| lds_store(a, u1, u1));

    let n = b.m.values.len();
    let mut origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n];
    for id in [s0_a, s0_dup, twin_lo_dup, twin_lo_dup2, u0, u0b, u0c] {
        origin[id.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(0) };
    }
    for id in [s1_a, u1] {
        origin[id.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(1) };
    }
    origin[twin_lo.index()] = HalfOrigin { guest: Some(ValueId(99)), owner: SliceOwner::Slice(0) };
    origin[twin_hi.index()] = HalfOrigin { guest: Some(ValueId(99)), owner: SliceOwner::Slice(1) };
    let mut high_twin = FxMap::default();
    high_twin.insert(twin_lo, twin_hi);

    let mut host = lane_pairs_host(b, origin, high_twin);
    let remap = run_default(&mut host);

    assert_eq!(host.half_origin.len(), host.module.values.len());
    assert!(remap.kept(s0_a).is_some() && remap.kept(s1_a).is_some(), "Slice(0) and Slice(1) never merge");
    assert_eq!(remap.image(s0_dup), Image::Replaced(remap.kept(s0_a).unwrap()), "same-slice duplicate merges");
    let kept_tlo = remap.kept(twin_lo).expect("twin_lo pinned");
    let kept_thi = remap.kept(twin_hi).expect("twin_hi pinned");
    assert_eq!(host.high_twin.get(&kept_tlo), Some(&kept_thi));
    // Non-twin duplicates cannot forward into pinned twin_lo, but merge into twin_lo_dup.
    let kept_dup = remap.kept(twin_lo_dup).expect("not replaced by pinned twin");
    assert_eq!(remap.image(twin_lo_dup2), Image::Replaced(kept_dup));
}

#[test]
fn anchors_and_serial_blocks_are_never_hoisted_or_csed() {
    // 1) Rendezvous anchor in SplitExchange stays pinned even when dominated by identical op.
    let Diamond { mut b, lid, yes, no, merge, .. } = make_diamond(Width::W64);
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let dup_pred_entry = b.value(0, Ty::BOOL, cmp_lt(lid, k1));
    let anchor_yes = b.value(yes, Ty::BOOL, cmp_lt(lid, k1));
    let anchor_no = b.value(no, Ty::BOOL, cmp_lt(lid, k1));
    let sel_y = b.value(yes, Ty::U32, Op::Select { condition: anchor_yes, yes: lid, no: k1 });
    let sel_n = b.value(no, Ty::U32, Op::Select { condition: anchor_no, yes: lid, no: k1 });
    b.effect(yes, |a| lds_store(a, sel_y, dup_pred_entry));
    b.effect(no, |a| lds_store(a, sel_n, k1));
    b.close_effect_phis();

    let mut host = split_host(b);
    host.lowered_rendezvous.push(LoweredRendezvousIf {
        header: BlockId(0),
        yes_entry: BlockId(yes),
        no_entry: BlockId(no),
        merge: BlockId(merge),
        after_yes: None,
        yes_blocks: vec![BlockId(yes)],
        no_blocks: vec![BlockId(no)],
        take_yes: anchor_yes,
        take_no: anchor_no,
        one_barrier: false,
        per_wave_vote: false,
    });
    let remap = run_default(&mut host);
    assert!(remap.kept(anchor_yes).is_some() && remap.kept(anchor_no).is_some());

    // 2) LoweredSerialStore blocks in LanePairs never have values hoisted out or CSE'd away.
    let mut b2 = Build::cs(Width::W64, [32, 1, 1]);
    let sgpr = b2.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k0 = b2.value(0, Ty::U32, Op::Bits(0));
    let pre = b2.block();
    let elected = b2.block();
    let merge2 = b2.block();
    b2.jump(0, pre);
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
    // Duplicate entry-invariant and pure op inside serial `elected` block.
    let serial_use = b2.value(elected, Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry: 3, word: 4 }));
    let serial_use2 = b2.value(elected, Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry: 3, word: 4 }));
    let serial_a = b2.value(elected, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k0])));
    let serial_b = b2.value(elected, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k0])));
    let host_st = b2.effect(elected, |a| lds_store(a, serial_a, serial_b));
    b2.effect(elected, |a| lds_store(a, serial_use, serial_use2));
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
    b2.close_effect_phis();
    b2.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::If {
            header: BlockId(pre),
            yes: vec![StructuredNode::Block(BlockId(elected))],
            no: Vec::new(),
            merge: BlockId(merge2),
        },
        StructuredNode::Return(BlockId(merge2)),
    ];

    let n2 = b2.m.values.len();
    let origin2 = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n2];
    let mut host2 = lane_pairs_host(b2, origin2, FxMap::default());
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

    let r2 = run_default(&mut host2);
    for id in [serial_use, serial_use2, serial_a, serial_b] {
        let kept = r2.kept(id).expect("serial block value pinned");
        assert_eq!(block_of(&host2, kept), Some(elected), "serial block value must not hoist");
    }
}

#[test]
fn post_remap_and_sealed_mem_meta_stay_consistent_after_compaction() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let off = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let m1 = b.effect(0, |a| buffer_load(a, cbv, off, ValueId(0), false));
    let l1 = b.value(0, Ty::U32, Op::Loaded(EffectId(m1)));
    let m2 = b.effect(0, |a| buffer_load(a, cbv, off, ValueId(0), false));
    let l2 = b.value(0, Ty::U32, Op::Loaded(EffectId(m2)));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l1, l2])));
    let sum_dup = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l2, l1])));
    let store = b.effect(0, |a| lds_store(a, sum, sum_dup));

    let mut host = native_host(b);
    let old_len = host.module.values.len();
    let mut desc_repr = vec![None; old_len];
    desc_repr[cbv.index()] = Some(DescRepr::Bda);
    let mut desc_flags = vec![DescFlags::NONE; old_len];
    desc_flags[cbv.index()] = DescFlags::IMMUTABLE_CBV.union(DescFlags::UNIFORM_SLOT);
    let mut mem_plan = conservative_mem_plans(&host.module);
    let plan = MemEmitPlan { ssbo_ro: true, rba2_load: true, wide_width: 1, live_word_mask: 0, ..Default::default() };
    mem_plan.insert(m1, plan);
    mem_plan.insert(m2, plan);
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr,
        desc_flags,
        mem_plan,
        constant_reads: Vec::new(),
        ..Default::default()
    };

    let remap = run_default(&mut host);
    assert_eq!(remap.old_len(), old_len);
    assert_eq!(remap.new_len(), host.module.values.len());
    assert_eq!(remap.new_len(), old_len - 3);
    let kept_m1 = remap.kept(m1).unwrap();
    let kept_l1 = remap.kept(l1).unwrap();
    let kept_sum = remap.kept(sum).unwrap();
    let kept_cbv = remap.kept(cbv).unwrap();
    assert_eq!(remap.image(m1), Image::Kept(kept_m1));
    assert_eq!(remap.image(m2), Image::Replaced(kept_m1));
    assert_eq!(remap.image(l2), Image::Replaced(kept_l1));
    assert_eq!(remap.image(sum_dup), Image::Replaced(kept_sum));
    assert_eq!(host.mem_meta.desc_repr.len(), host.module.values.len());
    assert_eq!(host.mem_meta.desc_flags.len(), host.module.values.len());
    assert_eq!(host.mem_meta.desc_repr[kept_cbv.index()], Some(DescRepr::Bda));
    assert!(host.mem_meta.desc_flags[kept_cbv.index()].contains(DescFlags::IMMUTABLE_CBV));
    assert_eq!(host.mem_meta.mem_plan.len(), 2);
    assert_eq!(host.mem_meta.mem_plan.get(&kept_m1), Some(&plan));
    assert_eq!(host.mem_meta.mem_plan[&remap.kept(store).unwrap()], MemEmitPlan::default());
}
