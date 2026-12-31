use super::{
    ChunkGeometry, DescFlags, DescRepr, HostLoweringMeta, HostMemMeta, HostModule,
    LoweredRendezvousIf, LoweredRendezvousLoop, MemEmitPlan, ScratchBounds, mem_writes_buffer,
};
use crate::{HwStage, ResourceType};
use crate::v2::cfg::{Block, BlockId, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{FloatContract, V2Error, WaveModel};
use crate::v2::ir::{
    Address, Args, BARRIER_WORKGROUP_SEMANTICS, BoolOp, CmpOp, CvtOp, DescKind, DppCtrl, EffectId,
    ExecMask, FetchGate, FpMode, FpOp, FxMap, HostOp, HostScope, ImageDim, ImageOp, ImageShape,
    Input, IntOp, IntRound, Interface, LaneOp, MaskOp, MemAccess, MemFlags, MemOp, MemSpace,
    Module, NanPolicy, Op, Precision, ResourceProvenance, Rounding, Scalar, Scale, ScratchLoadKind,
    ScratchStoreKind, ShuffleKind, TableBounds, Ty, Value, ValueId, Width,
};
use crate::v2::wave::build::Build;

pub(super) fn refusal_of(res: Result<(), V2Error>) -> &'static str {
    match res {
        Err(V2Error::Refused(r)) => r.obligation,
        other => panic!("expected V2Error::Refused, got {other:?}"),
    }
}

pub(super) fn host_with(model: WaveModel, extra: Vec<(Ty, Op)>) -> HostModule {
    let (guest, width, chunks) = match model {
        WaveModel::Native(w) => (w, w, 1),
        WaveModel::SplitExchange => (Width::W64, Width::W32, 2),
        WaveModel::LanePairs | WaveModel::IndependentHalves | WaveModel::LowHalfLaunched | WaveModel::Threads => {
            (Width::W64, Width::W32, 1)
        }
        WaveModel::WidthIndependent => (Width::W32, Width::W32, 1),
    };
    let mut values = vec![
        Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None },
        Value { offset: 0, ty: Ty::Effect, op: Op::EntryEffect, guard: None },
    ];
    for (i, (ty, op)) in extra.into_iter().enumerate() {
        values.push(Value { offset: (i + 1) * 4, ty, op, guard: None });
    }
    let instructions: Vec<ValueId> = (0..values.len() as u32).map(ValueId).collect();
    let module = Module {
        stage: HwStage::Cs,
        guest,
        entry: BlockId(0),
        blocks: vec![Block::new(ExecMask(ValueId(0)), instructions, Terminator::Return)],
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        workgroup_size: Some([64, 1, 1]),
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    HostModule {
        module,
        width,
        model,
        physical: Some([64, 1, 1]),
        chunks,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: HostMemMeta::default(),
        lowering_meta: HostLoweringMeta::default(),
    }
}

fn canon_mode(precision: Precision) -> FpMode {
    FpMode {
        precision,
        rounding: Rounding::NearestEven,
        nan: NanPolicy::Canonical,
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

fn lds_load(after: ValueId, addr: ValueId) -> Op {
    Op::Mem(Box::new(MemAccess {
        after: EffectId(after),
        op: MemOp::Load,
        space: MemSpace::Lds,
        descriptor: None,
        sampler: None,
        address: Address::Lds { address: addr, offsets: [0, 0] },
        data: Args::new(&[]),
        result: Some(Ty::U32),
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

fn buf_load(after: ValueId, desc: ValueId, off: ValueId) -> Op {
    Op::Mem(Box::new(MemAccess {
        after: EffectId(after),
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index: None, offset: Some(off), soffset: None, constant: 0 },
        data: Args::new(&[]),
        result: Some(Ty::U32),
        format: None,
        dmask: 1,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

#[test]
fn p0_6_lanes_sealed_rejects_raw_lane_fetch_ops_and_allows_sealed_and_non_fetch() {
    let cases = [
        (LaneOp::Bpermute, Args::new(&[ValueId(2), ValueId(2)])),
        (
            LaneOp::Dpp {
                ctrl: DppCtrl::RowShl(1),
                row_mask: 0xf,
                bank_mask: 0xf,
                bound_ctrl: false,
                fetch_inactive: false,
            },
            Args::new(&[ValueId(2), ValueId(2)]),
        ),
        (LaneOp::Swizzle(0), Args::new(&[ValueId(2)])),
        (
            LaneOp::Permlane16 { cross: false, fetch_inactive: false, bound_ctrl: false },
            Args::new(&[ValueId(2), ValueId(2), ValueId(2)]),
        ),
    ];
    for (op, args) in cases {
        let mut h = host_with(
            WaveModel::Native(Width::W32),
            vec![(Ty::U32, Op::Bits(0)), (Ty::U32, Op::Lane(op, args))],
        );
        h.verify().unwrap();
        h.lowering_meta.lanes_sealed = true;
        assert_eq!(refusal_of(h.verify()), "unsealed lane fetch op survived lane sealing");
    }

    let mut ok = host_with(
        WaveModel::Native(Width::W32),
        vec![
            (Ty::U32, Op::Bits(0)),
            (Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[ValueId(2)]))),
            (
                Ty::U32,
                Op::Host(HostOp::LaneFetch {
                    op: LaneOp::Swizzle(0),
                    args: Args::new(&[ValueId(2)]),
                    gate: FetchGate::RUN,
                }),
            ),
        ],
    );
    ok.lowering_meta.lanes_sealed = true;
    ok.verify().unwrap();
}

#[test]
fn sealed_mem_meta_requires_complete_metadata() {
    let mut h = host_with(
        WaveModel::Native(Width::W32),
        vec![
            (Ty::U32, Op::Bits(0)),
            (Ty::U32, Op::Bits(5)),
            (Ty::Desc(DescKind::Buffer), Op::Host(HostOp::SlotDesc { slot: ValueId(3), kind: DescKind::Buffer })),
            (Ty::Effect, buf_load(ValueId(1), ValueId(4), ValueId(2))),
            (Ty::U32, Op::Loaded(EffectId(ValueId(5)))),
            (Ty::Effect, lds_load(ValueId(5), ValueId(6))),
        ],
    );
    let n = h.module.values.len();
    h.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; n],
        desc_flags: vec![DescFlags::NONE; n],
        ..HostMemMeta::default()
    };
    assert_eq!(refusal_of(h.verify()), "live memory op missing mem_plan");
    h.mem_meta.mem_plan.insert(ValueId(5), MemEmitPlan::default());
    h.mem_meta.mem_plan.insert(ValueId(7), MemEmitPlan::default());
    h.verify().unwrap();

    let mut missing_repr = host_with(
        WaveModel::Native(Width::W32),
        vec![
            (Ty::U32, Op::Bits(0)),
            (
                Ty::Desc(DescKind::Buffer),
                Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: ResourceType::Cbv }),
            ),
            (Ty::Effect, buf_load(ValueId(1), ValueId(3), ValueId(2))),
        ],
    );
    let m = missing_repr.module.values.len();
    missing_repr.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; m],
        desc_flags: vec![DescFlags::NONE; m],
        ..HostMemMeta::default()
    };
    missing_repr.mem_meta.mem_plan.insert(ValueId(4), MemEmitPlan::default());
    assert_eq!(refusal_of(missing_repr.verify()), "live descriptor missing desc_repr");

    missing_repr.mem_meta.desc_repr[3] = Some(DescRepr::Bda);
    missing_repr.verify().unwrap();

    missing_repr.lowering_meta.desc_lowered = true;
    assert!(!missing_repr.lowering_meta.lanes_sealed);
    assert_eq!(refusal_of(missing_repr.verify()), "unlowered descriptor survived descriptor lowering");

    let mut dead_desc = host_with(
        WaveModel::Native(Width::W32),
        vec![
            (Ty::U32, Op::Bits(0)),
            (
                Ty::Desc(DescKind::Buffer),
                Op::Descriptor(ResourceProvenance::Table {
                    slot: 0,
                    index: ValueId(2),
                    bounds: TableBounds::Static(4),
                    kind: ResourceType::Srv,
                }),
            ),
        ],
    );
    let dn = dead_desc.module.values.len();
    dead_desc.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr: vec![None; dn],
        desc_flags: vec![DescFlags::NONE; dn],
        ..HostMemMeta::default()
    };
    dead_desc.lowering_meta.desc_lowered = true;
    dead_desc.verify().unwrap();
}

#[test]
fn image_writes_require_proof_to_exclude_buffer_aliases() {
    let image = DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false });
    let h = host_with(
        WaveModel::Native(Width::W32),
        vec![
            (Ty::U32, Op::Bits(0)),
            (
                Ty::Desc(image),
                Op::Descriptor(ResourceProvenance::Table {
                    slot: 0,
                    index: ValueId(2),
                    bounds: TableBounds::Static(4),
                    kind: ResourceType::Uav,
                }),
            ),
            (
                Ty::Effect,
                Op::Mem(Box::new(MemAccess {
                    after: EffectId(ValueId(1)),
                    op: MemOp::Image(ImageOp::Store { mip: false }),
                    space: MemSpace::Image,
                    descriptor: Some(ValueId(3)),
                    sampler: None,
                    address: Address::Image {
                        coords: vec![ValueId(2); 2],
                        offset: None,
                        bias: None,
                        compare: None,
                        lod: None,
                        gradients: Vec::new(),
                    },
                    data: Args::new(&[ValueId(2)]),
                    result: None,
                    format: None,
                    dmask: 1,
                    flags: MemFlags::default(),
                    lanes: ExecMask(ValueId(0)),
                    guard: None,
                    view: None,
                })),
            ),
        ],
    );
    h.verify().unwrap();
    let Op::Mem(access) = &h.module.values[4].op else { unreachable!() };
    assert!(!mem_writes_buffer(&h.module, access));
    let mut access = access.clone();
    for descriptor in [None, Some(ValueId(2)), Some(ValueId(5))] {
        access.descriptor = descriptor;
        assert!(mem_writes_buffer(&h.module, &access));
    }
}

#[test]
fn p1_6_collective_host_ops_require_converges() {
    let ops: Vec<(Ty, HostOp)> = vec![
        (Ty::BOOL, HostOp::SubgroupAnyBool { pred: ValueId(3) }),
        (Ty::V(Scalar::U32, 4), HostOp::SubgroupBallot { pred: ValueId(3) }),
        (Ty::BOOL, HostOp::Elect),
        (Ty::U32, HostOp::BallotFindLsb { ballot: ValueId(4) }),
        (Ty::U32, HostOp::BallotFindMsb { ballot: ValueId(4) }),
        (Ty::U32, HostOp::SubgroupBroadcast { value: ValueId(2), lane: ValueId(2) }),
        (Ty::U32, HostOp::SubgroupBroadcastFirst { value: ValueId(2) }),
        (Ty::U32, HostOp::SubgroupIAdd { scan: false, value: ValueId(2) }),
        (Ty::U32, HostOp::SubgroupReduce { op: IntOp::Add, value: ValueId(2) }),
        (
            Ty::U32,
            HostOp::LaneFetch {
                op: LaneOp::Swizzle(0),
                args: Args::new(&[ValueId(2)]),
                gate: FetchGate::RUN,
            },
        ),
    ];
    for (ty, hop) in ops {
        let mut h = host_with(
            WaveModel::Native(Width::W32),
            vec![
                (Ty::U32, Op::Bits(0)),
                (Ty::BOOL, Op::Bits(1)),
                (Ty::V(Scalar::U32, 4), Op::Compose(vec![ValueId(2); 4])),
                (ty, Op::Host(hop)),
            ],
        );
        h.converges = false;
        assert_eq!(refusal_of(h.verify()), "collective host op without a certified reconvergence mode");
    }

    let mut shfl = host_with(
        WaveModel::Native(Width::W32),
        vec![
            (Ty::U32, Op::Bits(0)),
            (Ty::U32, Op::Host(HostOp::Shuffle { kind: ShuffleKind::Idx, value: ValueId(2), lane: ValueId(2) })),
        ],
    );
    shfl.converges = false;
    assert_eq!(refusal_of(shfl.verify()), "shuffle without a certified reconvergence mode");
}

#[test]
fn subgroup_barrier_requires_convergence() {
    let mut h = host_with(
        WaveModel::LanePairs,
        vec![(
            Ty::Effect,
            Op::Host(HostOp::WorkgroupBarrier {
                after: EffectId(ValueId(1)),
                slot: None,
                scope: HostScope::Subgroup,
                semantics: BARRIER_WORKGROUP_SEMANTICS,
            }),
        )],
    );
    h.verify().unwrap();
    h.converges = false;
    assert_eq!(refusal_of(h.verify()), "collective host op without a certified reconvergence mode");
}

#[test]
fn scratch_epoch_retires_at_the_next_publish_barrier() {
    let geom = ChunkGeometry::new(64, 32, 64).unwrap();
    let store_kind = ScratchStoreKind::MaskWords { mask: ValueId(0) };
    let load_kind = ScratchLoadKind::MaskWords { op: MaskOp::Any, extra: None };
    let make = |second_slot: u32, load_after_next_publish: bool| {
        let mut h = host_with(
            WaveModel::SplitExchange,
            vec![
                (Ty::U32, Op::Host(HostOp::ScratchStore { site: 0, slot: 0, kind: store_kind })),
                (
                    Ty::Effect,
                    Op::Host(HostOp::WorkgroupBarrier {
                        after: EffectId(ValueId(1)),
                        slot: Some(ValueId(2)),
                        scope: HostScope::Workgroup,
                        semantics: BARRIER_WORKGROUP_SEMANTICS,
                    }),
                ),
                (Ty::U32, Op::Host(HostOp::ScratchStore { site: 1, slot: second_slot, kind: store_kind })),
                (Ty::BOOL, Op::Host(HostOp::ScratchLoad { site: 0, slot: ValueId(2), kind: load_kind })),
                (
                    Ty::Effect,
                    Op::Host(HostOp::WorkgroupBarrier {
                        after: EffectId(ValueId(3)),
                        slot: Some(ValueId(4)),
                        scope: HostScope::Workgroup,
                        semantics: BARRIER_WORKGROUP_SEMANTICS,
                    }),
                ),
            ],
        );
        h.scratch = Some(ScratchBounds { geometry: geom, cap: 4096 });
        h.converges = false;
        if load_after_next_publish {
            h.module.blocks[0].instructions.swap(5, 6);
        }
        h
    };
    make(0, false).verify().unwrap();
    make(4, false).verify().unwrap();
    make(16, false).verify().unwrap();
    assert_eq!(refusal_of(make(16, true).verify()), "scratch load after its publish epoch retired");
}

#[test]
fn p1_8_verify_fp_canonical_rejects_unlowered_fp_and_cvt_shapes() {
    let f32_mode = canon_mode(Precision::Single);
    let mut bad_round = host_with(
        WaveModel::Native(Width::W32),
        vec![
            (Ty::F32, Op::Bits(0)),
            (
                Ty::F32,
                Op::Fp(FpOp::Add, Args::new(&[ValueId(2), ValueId(2)]), FpMode { rounding: Rounding::Zero, ..f32_mode }),
            ),
        ],
    );
    bad_round.lowering_meta.fp.canonicalized = true;
    assert_eq!(refusal_of(bad_round.verify()), "non-canonical fp rounding after fp canonicalization");

    let mut ok_round_free = host_with(
        WaveModel::Native(Width::W32),
        vec![
            (Ty::F32, Op::Bits(0)),
            (
                Ty::BOOL,
                Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[ValueId(2), ValueId(2)]), FpMode { rounding: Rounding::Zero, ..f32_mode }),
            ),
        ],
    );
    ok_round_free.lowering_meta.fp.canonicalized = true;
    ok_round_free.verify().unwrap();

    let mut bad_f32 = host_with(
        WaveModel::Native(Width::W32),
        vec![
            (Ty::F32, Op::Bits(0)),
            (Ty::F32, Op::Fp(FpOp::Sin, Args::new(&[ValueId(2)]), f32_mode)),
        ],
    );
    bad_f32.lowering_meta.fp.canonicalized = true;
    assert_eq!(refusal_of(bad_f32.verify()), "unlowered float op after fp canonicalization");

    let mut bad_packed = host_with(
        WaveModel::Native(Width::W32),
        vec![
            (Ty::F16X2, Op::Bits(0)),
            (Ty::F16X2, Op::Fp(FpOp::Sqrt, Args::new(&[ValueId(2)]), canon_mode(Precision::PackedHalf))),
        ],
    );
    bad_packed.lowering_meta.fp.canonicalized = true;
    assert_eq!(refusal_of(bad_packed.verify()), "unlowered float op after fp canonicalization");

    let mut bad_half_bits = host_with(
        WaveModel::Native(Width::W32),
        vec![
            (Ty::U32, Op::Bits(0)),
            (Ty::F32, Op::Cvt(CvtOp::FromHalfBits, Args::new(&[ValueId(2)]), f32_mode)),
        ],
    );
    bad_half_bits.lowering_meta.fp.canonicalized = true;
    assert_eq!(refusal_of(bad_half_bits.verify()), "unlowered cvt op after fp canonicalization");

    let mut bad_to_int = host_with(
        WaveModel::Native(Width::W32),
        vec![
            (Ty::F16, Op::Bits(0)),
            (
                Ty::U32,
                Op::Cvt(CvtOp::ToInt { signed: false, round: IntRound::Trunc }, Args::new(&[ValueId(2)]), canon_mode(Precision::Half)),
            ),
        ],
    );
    bad_to_int.lowering_meta.fp.canonicalized = true;
    assert_eq!(refusal_of(bad_to_int.verify()), "unlowered cvt op after fp canonicalization");

    let mut bad_from_int = host_with(
        WaveModel::Native(Width::W32),
        vec![
            (Ty::U32, Op::Bits(0)),
            (Ty::F16, Op::Cvt(CvtOp::FromInt { signed: false }, Args::new(&[ValueId(2)]), canon_mode(Precision::Half))),
        ],
    );
    bad_from_int.lowering_meta.fp.canonicalized = true;
    assert_eq!(refusal_of(bad_from_int.verify()), "unlowered cvt op after fp canonicalization");
}

#[test]
fn verify_post_gates_nv_observation_ftz_pos_zero_sign_mod_and_trig() {
    let f32_mode = canon_mode(Precision::Single);
    let nv_only: Vec<(&str, Op)> = vec![
        ("pos_zero_ftz32", Op::Host(HostOp::Ftz32 { value: ValueId(2), inline: true, pos_zero: true, nonneg: false })),
        ("nonneg_ftz32", Op::Host(HostOp::Ftz32 { value: ValueId(2), inline: true, pos_zero: false, nonneg: true })),
        ("sign_mod_abs", Op::Host(HostOp::FpSignMod { value: ValueId(2), abs: true, neg: false })),
        ("sign_mod_neg", Op::Host(HostOp::FpSignMod { value: ValueId(2), abs: false, neg: true })),
        ("sign_mod_both", Op::Host(HostOp::FpSignMod { value: ValueId(2), abs: true, neg: true })),
        ("native_sin", Op::Fp(FpOp::Sin, Args::new(&[ValueId(2)]), f32_mode)),
        ("native_cos", Op::Fp(FpOp::Cos, Args::new(&[ValueId(2)]), f32_mode)),
    ];
    for (name, op) in nv_only {
        let mut h = host_with(WaveModel::Native(Width::W32), vec![(Ty::F32, Op::Bits(0)), (Ty::F32, op)]);
        h.lowering_meta.fp.canonicalized = true;
        h.lowering_meta.fp.contract = FloatContract::Exact;
        assert!(h.verify().is_err(), "{name} must fail closed under Exact");
        h.lowering_meta.fp.contract = FloatContract::NvObservation;
        h.verify().unwrap_or_else(|e| panic!("{name} must pass under NvObservation: {e:?}"));
    }

    let mut empty_sm = host_with(
        WaveModel::Native(Width::W32),
        vec![(Ty::F32, Op::Bits(0)), (Ty::F32, Op::Host(HostOp::FpSignMod { value: ValueId(2), abs: false, neg: false }))],
    );
    empty_sm.lowering_meta.fp.canonicalized = true;
    empty_sm.lowering_meta.fp.contract = FloatContract::NvObservation;
    assert!(empty_sm.verify().is_err(), "empty FpSignMod must fail verify");
}

fn capped_rendezvous_loop_host(steer_break: bool) -> HostModule {
    let edge = |from: usize, successor: usize| EdgeId { from: BlockId(from), successor };
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let entry_cond = b.value(0, Ty::BOOL, Op::Bits(1));
    let k0_f32 = b.value(0, Ty::F32, Op::Bits(0));
    let live_neg0 = b.value(0, Ty::F32, Op::Bits(u64::from((-0.0f32).to_bits())));
    let cond_in = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero_u = b.value(0, Ty::U32, Op::Bits(0));
    let one_u = b.value(0, Ty::U32, Op::Bits(1));
    let lim_u = b.value(0, Ty::U32, Op::Bits(4096));
    let [head, body_if, brk, after_brk, cont, merge] = [(); 6].map(|_| b.block());
    b.jump(0, head);
    let act_h = b.phi(head, Ty::BOOL);
    let latch_h = b.phi(head, Ty::F32);
    let count = b.phi(head, Ty::U32);
    let next = b.value(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[count, one_u])));
    let hit = b.value(head, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[next, lim_u])));
    b.jump(head, body_if);
    let stay_in_loop = b.value(
        body_if,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[cond_in, zero_u])),
    );
    let body_cond = if steer_break {
        let not_hit = b.value(body_if, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: hit, rhs: None }));
        b.value(body_if, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: stay_in_loop, rhs: Some(not_hit) }))
    } else {
        stay_in_loop
    };
    b.branch(body_if, body_cond, after_brk, brk);
    let not_act = b.value(brk, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: act_h, rhs: None }));
    let act_cleared = b.value(brk, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_h, rhs: Some(not_act) }));
    let latched = b.value(brk, Ty::F32, Op::Select { condition: act_h, yes: live_neg0, no: latch_h });
    b.jump(brk, after_brk);
    let act_m = b.phi(after_brk, Ty::BOOL);
    let latch_m = b.phi(after_brk, Ty::F32);
    b.set_phi(act_m, vec![(edge(body_if, 0), act_h), (edge(brk, 0), act_cleared)]);
    b.set_phi(latch_m, vec![(edge(body_if, 0), latch_h), (edge(brk, 0), latched)]);
    b.jump(after_brk, cont);
    let wg_cont = b.value(cont, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_m, rhs: Some(act_m) }));
    let stay_cap = b.value(cont, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: hit, rhs: None }));
    let cont_cond = b.value(cont, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: wg_cont, rhs: Some(stay_cap) }));
    b.branch(cont, cont_cond, head, merge);
    b.set_phi(act_h, vec![(edge(0, 0), entry_cond), (edge(cont, 0), act_m)]);
    b.set_phi(latch_h, vec![(edge(0, 0), k0_f32), (edge(cont, 0), latch_m)]);
    b.set_phi(count, vec![(edge(0, 0), zero_u), (edge(cont, 0), next)]);
    let out_phi = b.phi(merge, Ty::F32);
    b.set_phi(out_phi, vec![(edge(cont, 1), latch_m)]);
    for blk in [head, body_if, brk, after_brk, cont, merge] {
        b.effect_phi(blk);
    }
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If {
                    header: BlockId(body_if),
                    yes: Vec::new(),
                    no: vec![StructuredNode::Block(BlockId(brk))],
                    merge: BlockId(after_brk),
                },
                StructuredNode::Block(BlockId(after_brk)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();
    HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::SplitExchange,
        physical: Some([64, 1, 1]),
        chunks: 2,
        converges: true,
        scratch: Some(ScratchBounds {
            geometry: ChunkGeometry::new(64, 32, 64).unwrap(),
            cap: 1024,
        }),
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: vec![LoweredRendezvousLoop {
            header: BlockId(head),
            continuing: BlockId(cont),
            merge: BlockId(merge),
            blocks: vec![BlockId(head), BlockId(body_if), BlockId(brk), BlockId(after_brk), BlockId(cont)],
            breaks: vec![(BlockId(brk), BlockId(after_brk))],
            merge_overrides: Vec::new(),
            active_header: act_h,
            active_continuing: act_m,
            one_barrier: true,
            per_wave_vote: false,
        }],
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: HostMemMeta::default(),
        lowering_meta: HostLoweringMeta::default(),
    }
}

#[test]
fn capped_rendezvous_loop_bypassing_break_capture_fails_verify() {
    let host = capped_rendezvous_loop_host(false);
    assert_eq!(
        refusal_of(host.verify()),
        "capped lowered rendezvous loop bypasses live-out capture before cap exit",
    );
}

#[test]
fn capped_rendezvous_loop_with_steered_break_capture_passes_verify() {
    let host = capped_rendezvous_loop_host(true);
    host.verify().unwrap();
}

#[derive(Clone, Copy)]
enum RvWrapCapMode {
    UnsteeredArmAndBreak,
    UnsteeredArmSteeredBreak,
    SteeredBranchUnsteeredCapture,
    SteeredVoteAndCapture,
    SteeredBranchAndCapture,
}

fn capped_rv_if_wrapped_rendezvous_loop_host(mode: RvWrapCapMode) -> HostModule {
    let edge = |from: usize, successor: usize| EdgeId { from: BlockId(from), successor };
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let entry_cond = b.value(0, Ty::BOOL, Op::Bits(1));
    let k0_f32 = b.value(0, Ty::F32, Op::Bits(0));
    let live_neg0 = b.value(0, Ty::F32, Op::Bits(u64::from((-0.0f32).to_bits())));
    let cond_in = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let arm_in = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let zero_u = b.value(0, Ty::U32, Op::Bits(0));
    let one_u = b.value(0, Ty::U32, Op::Bits(1));
    let lim_u = b.value(0, Ty::U32, Op::Bits(4096));
    let [head, rv_hdr, yes_if, brk, after_brk, after_yes, no_body, rv_merge, cont, merge] =
        [(); 10].map(|_| b.block());
    b.jump(0, head);
    let act_h = b.phi(head, Ty::BOOL);
    let latch_h = b.phi(head, Ty::F32);
    let count = b.phi(head, Ty::U32);
    let next = b.value(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[count, one_u])));
    let hit = b.value(
        head,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[next, lim_u])),
    );
    b.jump(head, rv_hdr);
    let arm_cond = b.value(
        rv_hdr,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[arm_in, zero_u])),
    );
    let take_yes_cond = if matches!(mode, RvWrapCapMode::SteeredVoteAndCapture) {
        b.value(
            rv_hdr,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: arm_cond, rhs: Some(hit) }),
        )
    } else {
        arm_cond
    };
    let take_yes = b.value(
        rv_hdr,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_h, rhs: Some(take_yes_cond) }),
    );
    let not_arm = b.value(
        rv_hdr,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: arm_cond, rhs: None }),
    );
    let take_no = b.value(
        rv_hdr,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_h, rhs: Some(not_arm) }),
    );
    let wg_yes_raw = b.value(
        rv_hdr,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: take_yes, rhs: Some(take_yes) }),
    );
    let wg_yes = if matches!(
        mode,
        RvWrapCapMode::SteeredBranchUnsteeredCapture | RvWrapCapMode::SteeredBranchAndCapture
    ) {
        b.value(
            rv_hdr,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: wg_yes_raw, rhs: Some(hit) }),
        )
    } else {
        wg_yes_raw
    };
    let wg_no = b.value(
        rv_hdr,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: take_no, rhs: Some(take_no) }),
    );
    b.branch(rv_hdr, wg_yes, yes_if, after_yes);
    let stay_in_loop = b.value(
        yes_if,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[cond_in, zero_u])),
    );
    let body_cond = if !matches!(mode, RvWrapCapMode::UnsteeredArmAndBreak) {
        let not_hit = b.value(
            yes_if,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: hit, rhs: None }),
        );
        b.value(
            yes_if,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: stay_in_loop, rhs: Some(not_hit) }),
        )
    } else {
        stay_in_loop
    };
    b.branch(yes_if, body_cond, after_brk, brk);
    let cap_pred = if matches!(mode, RvWrapCapMode::SteeredBranchAndCapture) {
        let act_hit = b.value(
            brk,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_h, rhs: Some(hit) }),
        );
        b.value(
            brk,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: take_yes, rhs: Some(act_hit) }),
        )
    } else {
        take_yes
    };
    let not_ty = b.value(
        brk,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: cap_pred, rhs: None }),
    );
    let act_cleared = b.value(
        brk,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_h, rhs: Some(not_ty) }),
    );
    let latched = b.value(brk, Ty::F32, Op::Select { condition: cap_pred, yes: live_neg0, no: latch_h });
    b.jump(brk, after_brk);
    let act_y = b.phi(after_brk, Ty::BOOL);
    let latch_y = b.phi(after_brk, Ty::F32);
    b.set_phi(act_y, vec![(edge(yes_if, 0), act_h), (edge(brk, 0), act_cleared)]);
    b.set_phi(latch_y, vec![(edge(yes_if, 0), latch_h), (edge(brk, 0), latched)]);
    b.jump(after_brk, after_yes);
    let act_ay = b.phi(after_yes, Ty::BOOL);
    let latch_ay = b.phi(after_yes, Ty::F32);
    b.set_phi(act_ay, vec![(edge(rv_hdr, 1), act_h), (edge(after_brk, 0), act_y)]);
    b.set_phi(latch_ay, vec![(edge(rv_hdr, 1), latch_h), (edge(after_brk, 0), latch_y)]);
    b.branch(after_yes, wg_no, no_body, rv_merge);
    b.jump(no_body, rv_merge);
    let act_m = b.phi(rv_merge, Ty::BOOL);
    let latch_m = b.phi(rv_merge, Ty::F32);
    b.set_phi(act_m, vec![(edge(after_yes, 1), act_ay), (edge(no_body, 0), act_ay)]);
    b.set_phi(latch_m, vec![(edge(after_yes, 1), latch_ay), (edge(no_body, 0), latch_ay)]);
    b.jump(rv_merge, cont);
    let wg_cont = b.value(
        cont,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_m, rhs: Some(act_m) }),
    );
    let stay_cap = b.value(
        cont,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: hit, rhs: None }),
    );
    let cont_cond = b.value(
        cont,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: wg_cont, rhs: Some(stay_cap) }),
    );
    b.branch(cont, cont_cond, head, merge);
    b.set_phi(act_h, vec![(edge(0, 0), entry_cond), (edge(cont, 0), act_m)]);
    b.set_phi(latch_h, vec![(edge(0, 0), k0_f32), (edge(cont, 0), latch_m)]);
    b.set_phi(count, vec![(edge(0, 0), zero_u), (edge(cont, 0), next)]);
    let out_phi = b.phi(merge, Ty::F32);
    b.set_phi(out_phi, vec![(edge(cont, 1), latch_m)]);
    for blk in [head, rv_hdr, yes_if, brk, after_brk, after_yes, no_body, rv_merge, cont, merge] {
        b.effect_phi(blk);
    }
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If {
                    header: BlockId(rv_hdr),
                    yes: vec![
                        StructuredNode::If {
                            header: BlockId(yes_if),
                            yes: Vec::new(),
                            no: vec![StructuredNode::Block(BlockId(brk))],
                            merge: BlockId(after_brk),
                        },
                        StructuredNode::Block(BlockId(after_brk)),
                    ],
                    no: Vec::new(),
                    merge: BlockId(after_yes),
                },
                StructuredNode::If {
                    header: BlockId(after_yes),
                    yes: vec![StructuredNode::Block(BlockId(no_body))],
                    no: Vec::new(),
                    merge: BlockId(rv_merge),
                },
                StructuredNode::Block(BlockId(rv_merge)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();
    HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::SplitExchange,
        physical: Some([64, 1, 1]),
        chunks: 2,
        converges: true,
        scratch: Some(ScratchBounds {
            geometry: ChunkGeometry::new(64, 32, 64).unwrap(),
            cap: 1024,
        }),
        lowered_rendezvous: vec![LoweredRendezvousIf {
            header: BlockId(rv_hdr),
            yes_entry: BlockId(yes_if),
            no_entry: BlockId(no_body),
            merge: BlockId(rv_merge),
            after_yes: Some(BlockId(after_yes)),
            yes_blocks: vec![BlockId(yes_if), BlockId(brk), BlockId(after_brk)],
            no_blocks: vec![BlockId(no_body)],
            take_yes,
            take_no,
            one_barrier: true,
            per_wave_vote: false,
        }],
        lowered_rendezvous_loops: vec![LoweredRendezvousLoop {
            header: BlockId(head),
            continuing: BlockId(cont),
            merge: BlockId(merge),
            blocks: vec![
                BlockId(head),
                BlockId(rv_hdr),
                BlockId(yes_if),
                BlockId(brk),
                BlockId(after_brk),
                BlockId(after_yes),
                BlockId(no_body),
                BlockId(rv_merge),
                BlockId(cont),
            ],
            breaks: vec![(BlockId(brk), BlockId(after_brk))],
            merge_overrides: Vec::new(),
            active_header: act_h,
            active_continuing: act_m,
            one_barrier: true,
            per_wave_vote: false,
        }],
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: HostMemMeta::default(),
        lowering_meta: HostLoweringMeta::default(),
    }
}

#[test]
fn capped_rendezvous_loop_with_rv_if_wrapped_steered_arm_and_capture_passes_verify() {
    capped_rv_if_wrapped_rendezvous_loop_host(RvWrapCapMode::SteeredVoteAndCapture)
        .verify()
        .unwrap();
    capped_rv_if_wrapped_rendezvous_loop_host(RvWrapCapMode::SteeredBranchAndCapture)
        .verify()
        .unwrap();
}

#[test]
fn capped_rendezvous_loop_with_rv_if_wrapped_unsteered_arm_or_capture_fails_verify() {
    for mode in [
        RvWrapCapMode::UnsteeredArmAndBreak,
        RvWrapCapMode::UnsteeredArmSteeredBreak,
        RvWrapCapMode::SteeredBranchUnsteeredCapture,
    ] {
        let host = capped_rv_if_wrapped_rendezvous_loop_host(mode);
        assert_eq!(
            refusal_of(host.verify()),
            "capped lowered rendezvous loop bypasses live-out capture before cap exit",
        );
    }
}
