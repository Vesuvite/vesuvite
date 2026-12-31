use super::*;
use crate::v2::cfg::{BlockId, EdgeId, StructuredNode};
use crate::v2::contracts::{
    BarrierTrace, Convergence, EntryFp32Mode, Execution, Remap, WaveModel,
};
use crate::v2::host::{HalfOrigin, HostModule, HostRemap, MemEmitPlan};
use crate::v2::ir::{
    DeadArm, FpMode, FxMap, HandleKey, ImageDim, ImageShape, NanPolicy, Precision, Rounding, Scale,
    ViewKey, Width,
};
use crate::v2::opt::post::{PostCtx, PostDomCache, PostPass, run_pipeline};
use crate::v2::pass::{PassEvent, PassRunner};
use crate::v2::wave::barriers::{BarrierPlan, Uniformity};
use crate::v2::wave::build::*;
use crate::v2::wave::dependence::PinnedReads;
use crate::v2::wave::pairs::PairPlan;
use crate::v2::wave::{Fp32Plan, RoutePlan};

/// Constants from here on go by slot; nearer ones by address, which have no view to plan.
const FAR: i32 = 65_536;
pub(in crate::v2::opt::post) static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

pub(in crate::v2::opt::post) fn host_native(b: Build) -> HostModule {
    let guest = b.m.guest;
    let physical = b.m.workgroup_size;
    HostModule {
        module: b.m,
        width: guest,
        model: WaveModel::Native(guest),
        physical,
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

pub(in crate::v2::opt::post) fn exec_and_route(
    host: &HostModule,
    pinned: Option<Width>,
    pairs: Option<PairPlan>,
) -> (Execution, RoutePlan) {
    let remap = match host.model {
        WaveModel::LanePairs => Remap::PairBy32,
        _ => Remap::Identity,
    };
    let exec = Execution {
        stage: host.module.stage,
        guest: host.module.guest,
        effective: pinned.unwrap_or(host.width),
        pinned,
        model: host.model,
        logical: host.module.workgroup_size,
        physical: host.physical,
        remap,
        barriers: BarrierTrace(Vec::new()),
        convergence: Convergence::Independent,
        maximal: true,
        quad_derivatives: false,
        fp32_mode: EntryFp32Mode::Unconstrained,
        depth: Default::default(),
    };
    let route = RoutePlan {
        model: host.model,
        pin: pinned,
        remap,
        physical: host.physical,
        convergence: Convergence::Independent,
        quad_derivatives: false,
        barriers: BarrierPlan { visits: Vec::new(), elided: Vec::new() },
        dead: Vec::new(),
        fp32: Fp32Plan { mode: EntryFp32Mode::Unconstrained, sites: Vec::new(), software: Vec::new() },
        pairs,
        exchange: None,
        native_lds: Default::default(),
        refused_first: None,
        choice: None,
        zero_init_workgroup_memory: false,
        pinned: PinnedReads::default(), threads: Default::default(),
    };
    (exec, route)
}

pub(super) fn run_pass(
    host: &mut HostModule,
    pinned: Option<Width>,
    pairs: Option<PairPlan>,
    robust: bool,
) -> Result<HostRemap, V2Error> {
    let guest_values = host.module.values.len();
    let (exec, route) = exec_and_route(host, pinned, pairs);
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, guest_values);
    if robust { run_with_robust(host, &ctx, true) } else { run(host, &ctx) }
}

pub(super) fn desc_table(
    b: &mut Build,
    blk: usize,
    ty: Ty,
    slot: u8,
    index: ValueId,
    kind: ResourceType,
    bounds: TableBounds,
) -> ValueId {
    b.value(blk, ty, Op::Descriptor(ResourceProvenance::Table { slot, index, kind, bounds }))
}

pub(super) fn desc_heap(
    b: &mut Build,
    blk: usize,
    ty: Ty,
    index: ValueId,
    kind: ResourceType,
) -> ValueId {
    b.value(blk, ty, Op::Descriptor(ResourceProvenance::Heap { index, kind }))
}

pub(super) fn desc_root(
    b: &mut Build,
    blk: usize,
    ty: Ty,
    slot: u8,
    kind: ResourceType,
) -> ValueId {
    b.value(blk, ty, Op::Descriptor(ResourceProvenance::Root { slot, kind }))
}

pub(super) fn desc_phi(
    b: &mut Build,
    blk: usize,
    ty: Ty,
    arms: Vec<(EdgeId, DescriptorArm)>,
) -> ValueId {
    let id = ValueId(b.m.values.len() as u32);
    b.m.values.push(Value { offset: id.index(), ty, op: Op::DescriptorPhi(arms), guard: None });
    let list = &mut b.m.blocks[blk].instructions;
    let at = list
        .iter()
        .take_while(|x| matches!(b.m.values[x.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)))
        .count();
    list.insert(at, id);
    id
}

pub(super) fn buf_load_ty(
    after: EffectId,
    desc: ValueId,
    space: MemSpace,
    result: Ty,
    offset: Option<ValueId>,
    constant: i32,
) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index: None, offset, soffset: None, constant },
        data: args(&[]),
        result: Some(result),
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

pub(super) fn buf_store(
    after: EffectId,
    desc: ValueId,
    space: MemSpace,
    offset: Option<ValueId>,
    data: ValueId,
) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Store,
        space,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index: None, offset, soffset: None, constant: 0 },
        data: args(&[data]),
        result: None,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

pub(super) fn img2d_ty() -> Ty {
    Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }))
}

pub(super) fn img_mem(
    after: EffectId,
    descs: (ValueId, Option<ValueId>),
    op: MemOp,
    coords: Vec<ValueId>,
    data: &[ValueId],
    result: Option<Ty>,
    view: Option<ViewKey>,
) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op,
        space: MemSpace::Image,
        descriptor: Some(descs.0),
        sampler: descs.1,
        address: Address::Image {
            coords,
            offset: None,
            bias: None,
            compare: None,
            lod: None,
            gradients: Vec::new(),
        },
        data: args(data),
        result,
        format: None,
        dmask: 0xf,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view,
    }))
}

pub(super) fn fp_mode() -> FpMode {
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
        dx10_clamp: false,
    }
}

#[test]
fn empty_non_memory_module_seals_via_pipeline() {
    #[derive(Default)]
    struct Obs(Vec<&'static str>);
    impl crate::v2::driver::Observer for Obs {
        const RECORDS_PASSES: bool = true;
        fn pass_event(&mut self, event: &PassEvent) {
            self.0.push(event.pass);
        }
    }

    fn pass_seal(
        host: &mut HostModule,
        ctx: &PostCtx<'_>,
        _cache: &mut PostDomCache,
    ) -> Result<HostRemap, V2Error> {
        run(host, ctx)
    }

    const PIPELINE: &[PostPass] = &[PostPass { spec: SPEC, run: pass_seal }];

    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let _sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[k1, k2])));
    let mut host = host_native(b);
    let n_val = host.module.values.len();
    let n_blk = host.module.blocks.len();
    let (exec, route) = exec_and_route(&host, Some(Width::W32), None);
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, n_val);
    let mut obs = Obs::default();
    let mut runner = PassRunner::new(&mut obs, 0, host.module.stage);
    let remap = run_pipeline(&mut host, &ctx, &mut runner, PIPELINE, false).unwrap();
    assert_eq!(remap, HostRemap::identity(n_val, n_blk));
    assert_eq!(obs.0, vec!["post::seal_mem_meta"]);
    assert!(host.mem_meta.sealed);
    assert!(host.mem_meta.read_only_buffers);
    assert_eq!(host.mem_meta.desc_repr.len(), n_val);
    assert_eq!(host.mem_meta.desc_flags.len(), n_val);
    assert!(host.mem_meta.mem_plan.is_empty());
    assert!(host.mem_meta.view_texels.is_empty());
    assert!(host.mem_meta.half_views.is_empty());
    assert!(host.mem_meta.constant_reads.is_empty());
    assert!(host.lowering_meta.access_provenance.is_empty());
    host.verify().unwrap();
}

#[test]
fn desc_repr_solves_carriers_dead_phis_and_dead_mixed_joins() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let cond = b.value(0, Ty::BOOL, Op::Bits(1));
    let d_root = desc_root(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, ResourceType::Srv);
    let d_table = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 1, k0, ResourceType::Srv, TableBounds::Static(4));
    let d_heap = desc_heap(&mut b, 0, Ty::Desc(DescKind::Buffer), k0, ResourceType::Srv);
    let d_imm = b.value(0, Ty::Desc(DescKind::Sampler), Op::Descriptor(ResourceProvenance::ImmediateSampler([0; 4])));
    let d_bind = b.value(0, Ty::Desc(DescKind::Sampler), Op::Host(HostOp::BindHandle { slot: k0, key: HandleKey::Sampler }));

    let b1 = b.block();
    let b2 = b.block();
    let merge = b.block();
    b.branch(0, cond, b1, b2);
    b.effect_phi(b1);
    b.jump(b1, merge);
    b.effect_phi(b2);
    b.jump(b2, merge);
    b.effect_phi(merge);
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(b1))],
            no: vec![StructuredNode::Block(BlockId(b2))],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    let dead_arm = || DescriptorArm::Dead(DeadArm::new(WaveModel::Native(Width::W32)));
    let phi_all_dead_bda = desc_phi(&mut b, merge, Ty::Desc(DescKind::Buffer), vec![(edge_id(b1, 0), dead_arm()), (edge_id(b2, 0), dead_arm())]);
    let phi_all_dead_slot = desc_phi(&mut b, merge, Ty::Desc(DescKind::Buffer), vec![(edge_id(b1, 0), dead_arm()), (edge_id(b2, 0), dead_arm())]);
    let phi_all_dead_default = desc_phi(&mut b, merge, Ty::Desc(DescKind::Buffer), vec![(edge_id(b1, 0), dead_arm()), (edge_id(b2, 0), dead_arm())]);
    let sel_bda = b.value(merge, Ty::Desc(DescKind::Buffer), Op::Select { condition: cond, yes: d_root, no: phi_all_dead_bda });
    let sel_slot = b.value(merge, Ty::Desc(DescKind::Buffer), Op::Select { condition: cond, yes: d_table, no: phi_all_dead_slot });
    let dead_mixed = b.value(merge, Ty::Desc(DescKind::Buffer), Op::Select { condition: cond, yes: d_root, no: d_table });
    b.effect(merge, |a| buf_load_ty(a, sel_bda, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    b.effect(merge, |a| buf_load_ty(a, sel_slot, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    b.close_effect_phis();

    let mut host = host_native(b);
    run_pass(&mut host, Some(Width::W32), None, false).unwrap();
    host.verify().unwrap();
    assert_eq!(host.mem_meta.desc_repr[k0.index()], None);
    assert_eq!(host.mem_meta.desc_repr[d_root.index()], Some(DescRepr::Bda));
    assert_eq!(host.mem_meta.desc_repr[d_table.index()], Some(DescRepr::Slot));
    assert_eq!(host.mem_meta.desc_repr[d_heap.index()], Some(DescRepr::Slot));
    assert_eq!(host.mem_meta.desc_repr[d_imm.index()], Some(DescRepr::Slot));
    assert_eq!(host.mem_meta.desc_repr[d_bind.index()], Some(DescRepr::Slot));
    assert_eq!(host.mem_meta.desc_repr[phi_all_dead_bda.index()], Some(DescRepr::Bda));
    assert_eq!(host.mem_meta.desc_repr[phi_all_dead_slot.index()], Some(DescRepr::Slot));
    assert_eq!(host.mem_meta.desc_repr[phi_all_dead_default.index()], Some(DescRepr::Slot));
    assert_eq!(host.mem_meta.desc_repr[sel_bda.index()], Some(DescRepr::Bda));
    assert_eq!(host.mem_meta.desc_repr[sel_slot.index()], Some(DescRepr::Slot));
    assert!(host.mem_meta.desc_repr[dead_mixed.index()].is_some());
}

#[test]
fn read_only_buffers_ssbo_ro_and_cbv_flags() {
    // Pure read-only buffer shader with a 2D image store: still read_only_buffers = true.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let uav_buf = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Uav, TableBounds::Header);
    let img2d = desc_table(&mut b, 0, img2d_ty(), 1, k0, ResourceType::Uav, TableBounds::Static(2));
    let coord2 = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![k0, k0]));
    let load_uav = b.effect(0, |a| buf_load_ty(a, uav_buf, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    b.effect(0, |a| img_mem(a, (img2d, None), MemOp::Image(ImageOp::Store { mip: false }), vec![coord2], &[k0], None, None));
    let mut host = host_native(b);
    run_pass(&mut host, Some(Width::W32), None, false).unwrap();
    host.verify().unwrap();
    assert!(host.mem_meta.read_only_buffers);
    assert!(host.mem_meta.mem_plan[&load_uav].ssbo_ro);

    // Live UAV buffer write: only Static CBV gets IMMUTABLE_CBV/ssbo_ro; the Header CBV is no less unshifted.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let cbv_static = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Cbv, TableBounds::Static(4));
    let cbv_header = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 1, k0, ResourceType::Cbv, TableBounds::Header);
    let uav = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 2, k0, ResourceType::Uav, TableBounds::Header);
    let load_static = b.effect(0, |a| buf_load_ty(a, cbv_static, MemSpace::Scalar, Ty::U32, Some(k0), FAR));
    let load_header = b.effect(0, |a| buf_load_ty(a, cbv_header, MemSpace::Scalar, Ty::U32, Some(k0), FAR));
    b.effect(0, |a| buf_store(a, uav, MemSpace::Buffer, Some(k0), k0));
    let mut host = host_native(b);
    run_pass(&mut host, Some(Width::W32), None, false).unwrap();
    host.verify().unwrap();
    assert!(!host.mem_meta.read_only_buffers);
    assert!(host.mem_meta.desc_flags[cbv_static.index()].contains(DescFlags::IMMUTABLE_CBV));
    assert!(host.mem_meta.desc_flags[cbv_static.index()].contains(DescFlags::SHIFT_ZERO));
    assert!(host.mem_meta.desc_flags[cbv_static.index()].contains(DescFlags::READ_ONLY));
    assert!(!host.mem_meta.desc_flags[cbv_header.index()].contains(DescFlags::IMMUTABLE_CBV));
    assert!(host.mem_meta.desc_flags[cbv_header.index()].contains(DescFlags::SHIFT_ZERO));
    assert!(!host.mem_meta.desc_flags[uav.index()].contains(DescFlags::SHIFT_ZERO));
    assert!(host.mem_meta.desc_flags[cbv_header.index()].contains(DescFlags::READ_ONLY));
    assert!(!host.mem_meta.desc_flags[uav.index()].contains(DescFlags::READ_ONLY));
    assert!(host.mem_meta.mem_plan[&load_static].ssbo_ro);
    assert!(!host.mem_meta.mem_plan[&load_header].ssbo_ro);

    // Dead buffer write in unreachable block still forces read_only_buffers = false (H11).
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let uav = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Uav, TableBounds::Header);
    let load_live = b.effect(0, |a| buf_load_ty(a, uav, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    let dead_blk = b.block();
    let dead_ephi = b.effect_phi(dead_blk);
    let dead_store = b.effect(dead_blk, |a| buf_store(a, uav, MemSpace::Buffer, Some(k0), k0));
    b.jump(dead_blk, dead_blk);
    b.set_phi(dead_ephi, vec![(edge_id(dead_blk, 0), dead_store)]);
    let mut host = host_native(b);
    run_pass(&mut host, Some(Width::W32), None, false).unwrap();
    host.verify().unwrap();
    assert!(!host.mem_meta.read_only_buffers);
    assert!(!host.mem_meta.mem_plan[&load_live].ssbo_ro);

    // TypedBuffer image write forces read_only_buffers = false.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let tbuf = desc_table(&mut b, 0, Ty::Desc(DescKind::TypedBuffer), 0, k0, ResourceType::Uav, TableBounds::Header);
    b.effect(0, |a| img_mem(a, (tbuf, None), MemOp::Image(ImageOp::Store { mip: false }), vec![k0], &[k0], None, None));
    let mut host = host_native(b);
    run_pass(&mut host, Some(Width::W32), None, false).unwrap();
    host.verify().unwrap();
    assert!(!host.mem_meta.read_only_buffers);
}

#[test]
fn uniform_slot_distinguishes_const_sgpr_local_id_readfirst_and_divergent_phi() {
    let build_cs = |wg: [u32; 3]| {
        let mut b = Build::cs(Width::W32, wg);
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let k1 = b.value(0, Ty::U32, Op::Bits(1));
        let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let rf = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
        let d_const = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Static(4));
        let d_sgpr = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, sgpr, ResourceType::Srv, TableBounds::Static(4));
        let d_lid = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, lid, ResourceType::Srv, TableBounds::Static(4));
        let d_rf = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, rf, ResourceType::Srv, TableBounds::Static(4));
        let cond = b.value(0, Ty::BOOL, cmp_eq(lid, k0));
        let b1 = b.block();
        let b2 = b.block();
        let merge = b.block();
        b.branch(0, cond, b1, b2);
        b.effect_phi(b1);
        b.jump(b1, merge);
        b.effect_phi(b2);
        b.jump(b2, merge);
        b.effect_phi(merge);
        let phi_idx = b.phi(merge, Ty::U32);
        b.set_phi(phi_idx, vec![(edge_id(b1, 0), k0), (edge_id(b2, 0), k1)]);
        let d_phi = desc_table(&mut b, merge, Ty::Desc(DescKind::Buffer), 0, phi_idx, ResourceType::Srv, TableBounds::Static(4));
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(b1))],
                no: vec![StructuredNode::Block(BlockId(b2))],
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.close_effect_phis();
        (host_native(b), [d_const, d_sgpr, d_lid, d_rf, d_phi])
    };

    let (mut host_single, [d_const, d_sgpr, d_lid, d_rf, d_phi]) = build_cs([32, 1, 1]);
    run_pass(&mut host_single, Some(Width::W32), None, false).unwrap();
    host_single.verify().unwrap();
    let u = |h: &HostModule, d: ValueId| h.mem_meta.desc_flags[d.index()].contains(DescFlags::UNIFORM_SLOT);
    assert!(u(&host_single, d_const));
    assert!(u(&host_single, d_sgpr));
    assert!(!u(&host_single, d_lid));
    assert!(u(&host_single, d_rf), "ReadFirst is uniform on a single-subgroup workgroup");
    assert!(!u(&host_single, d_phi), "divergent phi stays non-uniform");

    let (mut host_multi, [d_const, d_sgpr, d_lid, d_rf, d_phi]) = build_cs([64, 1, 1]);
    run_pass(&mut host_multi, Some(Width::W32), None, false).unwrap();
    host_multi.verify().unwrap();
    assert!(u(&host_multi, d_const));
    assert!(u(&host_multi, d_sgpr));
    assert!(!u(&host_multi, d_lid));
    assert!(!u(&host_multi, d_rf), "ReadFirst is not uniform across multiple subgroups");
    assert!(!u(&host_multi, d_phi));

    // A pixel shader has no workgroup, but a constant entry and user data are one per draw.
    let mut b = Build::ps(Width::W32);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let d_const = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Static(4));
    let d_sgpr = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, sgpr, ResourceType::Srv, TableBounds::Static(4));
    let mut host_ps = host_native(b);
    run_pass(&mut host_ps, Some(Width::W32), None, false).unwrap();
    host_ps.verify().unwrap();
    assert!(u(&host_ps, d_const));
    assert!(u(&host_ps, d_sgpr));
}

#[test]
fn atomic64_img_flags_same_and_sibling_origins_with_compatible_wide_rw() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let v64 = b.value(0, Ty::U64, Op::Bits(7));
    let v2x32 = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![k0, k1]));
    let coord = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![k0, k0]));
    let d_a64 = desc_table(&mut b, 0, img2d_ty(), 0, k0, ResourceType::Uav, TableBounds::Static(4));
    let d_sibling = desc_table(&mut b, 0, img2d_ty(), 0, k0, ResourceType::Uav, TableBounds::Static(4));
    let d_a32 = desc_table(&mut b, 0, img2d_ty(), 0, k1, ResourceType::Uav, TableBounds::Static(4));
    let d_dead64 = desc_table(&mut b, 0, img2d_ty(), 0, k2, ResourceType::Uav, TableBounds::Static(4));
    b.effect(0, |a| img_mem(a, (d_a64, None), MemOp::Atomic { op: AtomicOp::Add, returns: true }, vec![coord], &[v64], Some(Ty::U64), None));
    b.effect(0, |a| {
        let mut op = img_mem(a, (d_sibling, None), MemOp::Image(ImageOp::Load { mip: false }), vec![coord], &[], Some(Ty::U64), None);
        if let Op::Mem(m) = &mut op {
            m.dmask = 0x3;
        }
        op
    });
    b.effect(0, |a| {
        let mut op = img_mem(a, (d_sibling, None), MemOp::Image(ImageOp::Load { mip: false }), vec![coord], &[], Some(Ty::V(Scalar::U32, 2)), None);
        if let Op::Mem(m) = &mut op {
            m.dmask = 0x3;
        }
        op
    });
    b.effect(0, |a| {
        let mut op = img_mem(a, (d_sibling, None), MemOp::Image(ImageOp::Store { mip: false }), vec![coord], &[v2x32], None, None);
        if let Op::Mem(m) = &mut op {
            m.dmask = 0x3;
        }
        op
    });
    b.effect(0, |a| img_mem(a, (d_a32, None), MemOp::Atomic { op: AtomicOp::Add, returns: true }, vec![coord], &[k0], Some(Ty::U32), None));
    let dead_blk = b.block();
    let dead_ephi = b.effect_phi(dead_blk);
    let dead_atomic = b.effect(dead_blk, |a| {
        img_mem(a, (d_dead64, None), MemOp::Atomic { op: AtomicOp::Add, returns: true }, vec![coord], &[v64], Some(Ty::U64), None)
    });
    b.jump(dead_blk, dead_blk);
    b.set_phi(dead_ephi, vec![(edge_id(dead_blk, 0), dead_atomic)]);

    let mut host = host_native(b);
    run_pass(&mut host, Some(Width::W32), None, false).unwrap();
    host.verify().unwrap();
    let f = |d: ValueId| host.mem_meta.desc_flags[d.index()].contains(DescFlags::ATOMIC64_IMG);
    assert!(f(d_a64));
    assert!(f(d_sibling), "sibling descriptor sharing (Table, entry) inherits ATOMIC64_IMG");
    assert!(!f(d_a32), "32-bit image atomic does not set ATOMIC64_IMG");
    assert!(!f(d_dead64), "dead 64-bit image atomic does not set ATOMIC64_IMG");
}

#[test]
fn mem_plan_branchless_d3_wide_width_live_word_mask_and_lane_pairs() {
    let make_host = || {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let cbv_static = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Cbv, TableBounds::Static(4));
        let cbv_header = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 1, k0, ResourceType::Cbv, TableBounds::Header);
        let bda = desc_root(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, ResourceType::Cbv);
        let body = b.block();
        b.jump(0, body);
        b.effect_phi(body);
        b.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(body))];
        let ld_x2 = b.effect(body, |a| buf_load_ty(a, cbv_static, MemSpace::Buffer, Ty::V(Scalar::U32, 2), None, FAR + 16));
        let ld_x4 = b.effect(body, |a| buf_load_ty(a, cbv_static, MemSpace::Buffer, Ty::V(Scalar::U32, 4), None, FAR + 16));
        let ld_x8 = b.effect(body, |a| buf_load_ty(a, cbv_static, MemSpace::Buffer, Ty::V(Scalar::U32, 8), None, FAR + 16));
        let ld_x16 = b.effect(body, |a| buf_load_ty(a, cbv_static, MemSpace::Buffer, Ty::V(Scalar::U32, 16), None, FAR + 16));
        let ld_hdr = b.effect(body, |a| buf_load_ty(a, cbv_header, MemSpace::Buffer, Ty::V(Scalar::U32, 4), None, FAR + 16));
        let ld_unaligned = b.effect(body, |a| buf_load_ty(a, cbv_static, MemSpace::Buffer, Ty::V(Scalar::U32, 4), None, FAR + 4));
        let ld_bda = b.effect(body, |a| buf_load_ty(a, bda, MemSpace::Buffer, Ty::V(Scalar::U32, 4), None, 16));
        let ld_partial4 = b.effect(body, |a| buf_load_ty(a, cbv_static, MemSpace::Buffer, Ty::V(Scalar::U32, 4), None, FAR + 16));
        let ld_partial12 = b.effect(body, |a| buf_load_ty(a, cbv_static, MemSpace::Buffer, Ty::V(Scalar::U32, 12), None, FAR + 16));
        for ld in [ld_x2, ld_x4, ld_x8, ld_x16, ld_hdr, ld_unaligned, ld_bda] {
            let ty = match &b.m.values[ld.index()].op {
                Op::Mem(a) => a.result.unwrap(),
                _ => unreachable!(),
            };
            let loaded = b.value(body, ty, Op::Loaded(EffectId(ld)));
            let bc = b.value(body, ty, Op::Bitcast(loaded));
            let e0 = b.value(body, Ty::U32, Op::Extract { value: bc, index: 0 });
            b.effect(body, |a| lds_store(a, k0, e0));
        }
        let p4_val = b.value(body, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ld_partial4)));
        let p4_e0 = b.value(body, Ty::U32, Op::Extract { value: p4_val, index: 0 });
        let p4_e2 = b.value(body, Ty::U32, Op::Extract { value: p4_val, index: 2 });
        b.effect(body, |a| lds_store(a, p4_e0, p4_e2));
        let p12_val = b.value(body, Ty::V(Scalar::U32, 12), Op::Loaded(EffectId(ld_partial12)));
        let p12_e0 = b.value(body, Ty::U32, Op::Extract { value: p12_val, index: 0 });
        b.effect(body, |a| lds_store(a, k0, p12_e0));
        b.m.lds_bytes = 64;
        b.close_effect_phis();
        (host_native(b), [ld_x2, ld_x4, ld_x8, ld_x16, ld_hdr, ld_unaligned, ld_bda, ld_partial4, ld_partial12])
    };

    let (mut host_no_rba, [_, ld_x4, _, _, _, _, ld_bda, _, _]) = make_host();
    host_no_rba.mem_meta.mem_plan.insert(
        ld_x4,
        MemEmitPlan { already_guarded: true, ..Default::default() },
    );
    run_pass(&mut host_no_rba, Some(Width::W32), None, false).unwrap();
    host_no_rba.verify().unwrap();
    assert!(!host_no_rba.mem_meta.mem_plan[&ld_x4].rba2_load);
    assert!(!host_no_rba.mem_meta.mem_plan[&ld_x4].branchless_d3);
    assert!(host_no_rba.mem_meta.mem_plan[&ld_x4].already_guarded, "already_guarded is preserved across sealing");
    assert_eq!(host_no_rba.mem_meta.mem_plan[&ld_x4].wide_width, 0, "Slot wide load requires robust_ssbo_loads");
    assert_eq!(host_no_rba.mem_meta.mem_plan[&ld_bda].wide_width, 4, "BDA wide load works without robust_ssbo_loads");
    assert!(!host_no_rba.mem_meta.mem_plan[&ld_bda].rba2_load);
    assert!(!host_no_rba.mem_meta.mem_plan[&ld_bda].branchless_d3);

    let (mut host_rba, [ld_x2, ld_x4, ld_x8, ld_x16, ld_hdr, ld_unaligned, ld_bda, ld_partial4, ld_partial12]) = make_host();
    run_pass(&mut host_rba, Some(Width::W32), None, true).unwrap();
    host_rba.verify().unwrap();
    let plan = &host_rba.mem_meta.mem_plan;
    assert!(plan[&ld_x2].rba2_load && plan[&ld_x2].branchless_d3 && plan[&ld_x2].wide_width == 2);
    assert!(plan[&ld_x4].rba2_load && plan[&ld_x4].branchless_d3 && plan[&ld_x4].wide_width == 4 && !plan[&ld_x4].already_guarded);
    assert!(plan[&ld_x8].rba2_load && plan[&ld_x8].branchless_d3 && plan[&ld_x8].wide_width == 4);
    assert!(plan[&ld_x16].rba2_load && plan[&ld_x16].branchless_d3 && plan[&ld_x16].wide_width == 4);
    assert!(plan[&ld_hdr].rba2_load && plan[&ld_hdr].branchless_d3 && plan[&ld_hdr].wide_width == 4 && plan[&ld_hdr].rows);
    assert!(plan[&ld_unaligned].rows && plan[&ld_partial12].rows && !plan[&ld_bda].rows);
    assert!(plan[&ld_unaligned].rba2_load && plan[&ld_unaligned].branchless_d3 && plan[&ld_unaligned].wide_width == 0);
    assert!(!plan[&ld_bda].rba2_load && !plan[&ld_bda].branchless_d3 && plan[&ld_bda].wide_width == 4);
    assert_eq!(plan[&ld_partial4].live_word_mask, 0b0101);
    assert_eq!(plan[&ld_partial4].wide_width, 0, "partial extract suppresses wide_width");
    assert_eq!(plan[&ld_partial12].live_word_mask, 0b1);
    assert_eq!(plan[&ld_partial12].wide_width, 0, "partial extract on dwords > 8 suppresses wide_width");

    // LanePairs: Buffer load is paired (not native lanes), shared Scalar load is native lanes.
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let cbv = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Cbv, TableBounds::Static(4));
    let ld_buf = b.effect(0, |a| buf_load_ty(a, cbv, MemSpace::Buffer, Ty::V(Scalar::U32, 4), None, FAR + 16));
    let ld_scalar_shared = b.effect(0, |a| buf_load_ty(a, cbv, MemSpace::Scalar, Ty::V(Scalar::U32, 4), None, FAR + 16));
    let ld_scalar_unshared = b.effect(0, |a| buf_load_ty(a, cbv, MemSpace::Scalar, Ty::V(Scalar::U32, 4), None, FAR + 16));
    for ld in [ld_buf, ld_scalar_shared, ld_scalar_unshared] {
        let loaded = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ld)));
        let bc = b.value(0, Ty::V(Scalar::U32, 4), Op::Bitcast(loaded));
        let e0 = b.value(0, Ty::U32, Op::Extract { value: bc, index: 0 });
        b.effect(0, |a| lds_store(a, k0, e0));
    }
    b.m.lds_bytes = 32;
    let n = b.m.values.len();
    let mut shared = vec![true; n];
    shared[ld_scalar_unshared.index()] = false;
    let half_origin: Vec<HalfOrigin> = (0..n as u32)
        .map(|i| HalfOrigin { guest: Some(ValueId(i)), owner: SliceOwner::Shared })
        .collect();
    let pairs = PairPlan {
        logical: [64, 1, 1],
        physical: [32, 1, 1],
        shared,
        ordered: Vec::new(),
        coalesced: Vec::new(),
        serial: Vec::new(),
        stores: Vec::new(),
        lane_proofs: Vec::new(),
    };
    let mut host_lp = HostModule {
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
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    };
    run_pass(&mut host_lp, Some(Width::W32), Some(pairs), true).unwrap();
    host_lp.verify().unwrap();
    let lp_plan = &host_lp.mem_meta.mem_plan;
    assert!(lp_plan[&ld_buf].rba2_load && !lp_plan[&ld_buf].branchless_d3 && lp_plan[&ld_buf].wide_width == 0);
    assert!(lp_plan[&ld_scalar_shared].rba2_load && lp_plan[&ld_scalar_shared].branchless_d3 && lp_plan[&ld_scalar_shared].wide_width == 4);
    assert!(lp_plan[&ld_scalar_unshared].rba2_load && !lp_plan[&ld_scalar_unshared].branchless_d3 && lp_plan[&ld_scalar_unshared].wide_width == 0);
}

#[test]
fn entry_liveness_tracks_io_guards_and_paired_high_twin() {
    let mut b = Build::ps(Width::W32);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let cbv = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Cbv, TableBounds::Static(4));
    let ld = b.effect(0, |a| buf_load_ty(a, cbv, MemSpace::Buffer, Ty::V(Scalar::U32, 4), None, 0));
    let loaded = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ld)));
    let w2 = b.value(0, Ty::U32, Op::Extract { value: loaded, index: 2 });
    let guard = b.value(0, Ty::BOOL, cmp_eq(w2, k0));
    b.effect(0, |a| {
        let mut op = export(a, k0);
        if let Op::Io(io) = &mut op {
            io.guard = Some(guard);
        }
        op
    });

    let mut host = host_native(b);
    host.lowering_meta.predicates_lowered = true;
    run_pass(&mut host, Some(Width::W32), None, false).unwrap();
    host.verify().unwrap();
    assert_eq!(host.mem_meta.mem_plan[&ld].live_word_mask, 1 << 2);

    host.mem_meta.mem_plan.get_mut(&ld).unwrap().live_word_mask = 0b1111;
    refresh_live_word_masks(&mut host);
    assert_eq!(host.mem_meta.mem_plan[&ld].live_word_mask, 1 << 2);

    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let cbv = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Cbv, TableBounds::Static(4));
    let ld = b.effect(0, |a| buf_load_ty(a, cbv, MemSpace::Scalar, Ty::V(Scalar::U32, 4), None, 0));
    let loaded = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ld)));
    let w0 = b.value(0, Ty::U32, Op::Extract { value: loaded, index: 0 });
    let w2 = b.value(0, Ty::U32, Op::Extract { value: loaded, index: 2 });
    let g_lo = b.value(0, Ty::BOOL, cmp_eq(w0, k0));
    let g_hi = b.value(0, Ty::BOOL, cmp_eq(w2, k0));
    b.effect(0, |a| {
        let mut op = export(a, k0);
        if let Op::Io(io) = &mut op {
            io.guard = Some(g_lo);
        }
        op
    });
    let n = b.m.values.len();
    let mut half_origin: Vec<HalfOrigin> = (0..n as u32)
        .map(|i| HalfOrigin { guest: Some(ValueId(i)), owner: SliceOwner::Shared })
        .collect();
    half_origin[g_lo.index()] = HalfOrigin { guest: Some(g_lo), owner: SliceOwner::Slice(0) };
    half_origin[g_hi.index()] = HalfOrigin { guest: Some(g_lo), owner: SliceOwner::Slice(1) };
    let mut high_twin = FxMap::default();
    high_twin.insert(g_lo, g_hi);
    let pairs = PairPlan {
        logical: [64, 1, 1],
        physical: [32, 1, 1],
        shared: vec![true; n],
        ordered: Vec::new(),
        coalesced: Vec::new(),
        serial: Vec::new(),
        stores: Vec::new(),
        lane_proofs: Vec::new(),
    };
    let mut host_lp = HostModule {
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
    };
    host_lp.lowering_meta.predicates_lowered = true;
    run_pass(&mut host_lp, Some(Width::W32), Some(pairs), false).unwrap();
    host_lp.verify().unwrap();
    assert_eq!(host_lp.mem_meta.mem_plan[&ld].live_word_mask, 0b0101);
    refresh_live_word_masks(&mut host_lp);
    assert_eq!(host_lp.mem_meta.mem_plan[&ld].live_word_mask, 0b0101);
}
