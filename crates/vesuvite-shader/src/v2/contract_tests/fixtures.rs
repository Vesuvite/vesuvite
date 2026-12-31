use super::super::cfg::*;
use super::super::contracts::*;
use super::super::ir::*;
use crate::{HwStage, ResourceType};

pub(super) fn value(ty: Ty, op: Op) -> Value {
    Value {
        offset: 0,
        ty,
        op,
        guard: None,
    }
}
pub(super) fn exec() -> ExecMask {
    ExecMask(ValueId(0))
}
pub(super) fn edge(to: usize) -> Edge {
    Edge {
        to: BlockId(to),
        exec: exec(),
    }
}
pub(super) fn from(block: usize, successor: usize) -> EdgeId {
    EdgeId {
        from: BlockId(block),
        successor,
    }
}
pub(super) fn ids(ids: &[u32]) -> Vec<ValueId> {
    ids.iter().copied().map(ValueId).collect()
}
pub(super) fn block(list: &[u32], terminator: Terminator) -> Block {
    Block::new(exec(), ids(list), terminator)
}
pub(super) fn args(list: &[u32]) -> Args {
    Args::new(&ids(list))
}
pub(super) fn desc() -> Ty {
    Ty::Desc(DescKind::Buffer)
}
pub(super) fn simple() -> Module {
    Module {
        stage: HwStage::Cs,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: Some([128, 1, 1]),
        blocks: vec![block(&[0], Terminator::Return)],
        values: vec![value(Ty::Mask, Op::EntryExec)],
        regions: vec![StructuredNode::Return(BlockId(0))],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    }
}
pub(super) fn mem(op: MemOp, after: u32, descriptor: u32, offset: u32, data: &[u32], lanes: u32) -> Op {
    Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(after)),
        op,
        space: MemSpace::Buffer,
        descriptor: Some(ValueId(descriptor)),
        sampler: None,
        address: Address::Offset {
            index: None,
            offset: Some(ValueId(offset)),
            soffset: None,
            constant: 0,
        },
        data: args(data),
        result: None,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(lanes)),
        guard: None,
        view: None,
    }))
}
pub(super) fn io(op: IoOp, after: u32) -> Op {
    Op::Io(Box::new(IoAccess {
        after: EffectId(ValueId(after)),
        op,
        lanes: exec(),
        guard: None,
    }))
}
pub(super) fn barrier(after: u32) -> Op {
    io(
        IoOp::Barrier {
            scope: BarrierScope::Workgroup,
        },
        after,
    )
}

pub(super) fn options() -> V2Options {
    V2Options::for_tests(TargetCaps {
        pin32_stages: 1 << 7,
        profile: SpirvProfile::new(true, false, true, false, false, false),
        compute: crate::v2::contracts::ComputeLimits::device(true, 48 * 1024),
        ..TargetCaps::for_tests(Width::W32)
    })
}
pub(super) fn halves() -> RouteRequest {
    RouteRequest {
        model: WaveModel::IndependentHalves,
        pin: None,
        remap: Remap::IndependentHalves,
        physical: Some([128, 1, 1]),
        barriers: BarrierTrace(vec![]),
        convergence: Convergence::Independent,
        quad_derivatives: false,
        dead: vec![],
        fp32_mode: EntryFp32Mode::Unconstrained,
    }
}
pub(super) fn pairs() -> RouteRequest {
    RouteRequest {
        model: WaveModel::LanePairs,
        pin: Some(Width::W32),
        remap: Remap::PairBy32,
        physical: Some([64, 1, 1]),
        convergence: Convergence::Maximal,
        ..halves()
    }
}
pub(super) fn plan(m: Module, req: RouteRequest) -> Result<WavePlan, V2Error> {
    CertifiedRoute::certify(crate::v2::records_fixture::on_records(m), options(), req).map(WavePlan::seal)
}
pub(super) fn host() -> HostKey {
    HostKey {
        device_uuid: [1; 16],
        pipeline_cache_uuid: [2; 16],
        vendor_id: 0x10de,
        driver_id: 4,
        driver_version: 0x9b40_0000,
    }
}

pub(super) fn fp32() -> FpMode {
    FpMode {
        precision: Precision::Single,
        rounding: Rounding::NearestEven,
        nan: NanPolicy::PreservePayload,
        flush_input: false,
        flush_output: true,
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

pub(super) fn parallel() -> Module {
    let mut m = simple();
    let arms = |a, b| vec![(from(0, 0), ValueId(a)), (from(0, 1), ValueId(b))];
    m.values.extend([
        value(Ty::BOOL, Op::Bits(1)),
        value(Ty::U32, Op::Bits(7)),
        value(Ty::U32, Op::Bits(9)),
        value(Ty::U32, Op::Phi(arms(2, 3))),
        value(
            desc(),
            Op::Descriptor(ResourceProvenance::Root {
                slot: 1,
                kind: ResourceType::Uav,
            }),
        ),
        value(
            desc(),
            Op::DescriptorPhi(vec![
                (from(0, 0), DescriptorArm::Bound(ValueId(5))),
                (from(0, 1), DescriptorArm::Pending("unknown slot")),
            ]),
        ),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::Effect, Op::Phi(arms(7, 7))),
        value(Ty::Effect, mem(MemOp::Store, 8, 6, 4, &[4], 11)),
        value(Ty::Mask, Op::Mask(MaskOp::And, args(&[0, 0]))),
        value(Ty::Mask, Op::Phi(arms(0, 10))),
    ]);
    m.blocks = vec![
        block(
            &[0, 1, 2, 3, 5, 7, 10],
            Terminator::If {
                condition: ValueId(1),
                yes: edge(1),
                no: Edge {
                    exec: ExecMask(ValueId(10)),
                    ..edge(1)
                },
            },
        ),
        block(&[4, 6, 8, 11, 9], Terminator::Return),
    ];
    m.blocks[1].exec = ExecMask(ValueId(11));
    m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![],
            no: vec![],
            merge: BlockId(1),
        },
        StructuredNode::Return(BlockId(1)),
    ];
    m
}

/// Offsets into `FixtureEmitter`'s base words.
pub(super) const NAME: usize = 22;
pub(super) const LOCAL_X: usize = 27;
pub(super) const MAXIMAL: usize = 30;
pub(super) const MODE_WORD: usize = 32;
pub(super) const TYPES_END: usize = 38;

pub(super) fn string_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn base_words() -> Vec<u32> {
    let ext = string_words("SPV_KHR_maximal_reconvergence");
    let mut w = vec![0x07230203, 0x00010600, 0, 32, 0, (2 << 16) | 17, 1];
    w.push(((1 + ext.len() as u32) << 16) | 10);
    w.extend(ext);
    w.extend([
        (3 << 16) | 14,
        0,
        1,
        (5 << 16) | 15,
        5,
        1,
        0x6e69616d,
        0,
        (6 << 16) | 16,
        1,
        17,
        64,
        1,
        1,
        (3 << 16) | 16,
        1,
        6023,
        (2 << 16) | 19,
        2,
        (3 << 16) | 33,
        3,
        2,
        (5 << 16) | 54,
        2,
        1,
        0,
        3,
        (2 << 16) | 248,
        4,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ]);
    assert_eq!(
        (w[NAME], w[LOCAL_X], w[MODE_WORD], w[TYPES_END] >> 16),
        (0x6e69616d, 64, 6023, 5)
    );
    w
}

pub(super) struct FixtureEmitter(pub(super) fn(&mut Encoded));

impl SpirvEmitter for FixtureEmitter {
    fn encode(&self, _: &WavePlan) -> Result<Encoded, V2Error> {
        let mut out = Encoded {
            paired_effects: vec![],
            stage: HwStage::Cs,
            entry_point: "main",
            wave: WaveModel::LanePairs,
            words: base_words(),
            reflection: Reflection {
                workgroup_size: Some([64, 1, 1]),
                required_subgroup_size: Some(32),
                ..Default::default()
            },
            loop_caps: vec![],
            uniform_left: vec![],
            layout: EmittedLayout::default(),
        };
        (self.0)(&mut out);
        Ok(out)
    }
}

pub(crate) fn output() -> V2Output {
    plan(simple(), pairs())
        .unwrap()
        .emit(&FixtureEmitter(|_| {}))
        .unwrap()
}

pub(super) fn inst(op: u16, args: &[u32]) -> Vec<u32> {
    let mut w = vec![((args.len() as u32 + 1) << 16) | u32::from(op)];
    w.extend_from_slice(args);
    w
}

/// Hands one prepared payload to the sealed plan.
struct Once(std::cell::RefCell<Option<Encoded>>);

impl SpirvEmitter for Once {
    fn encode(&self, _: &WavePlan) -> Result<Encoded, V2Error> {
        self.0
            .borrow_mut()
            .take()
            .ok_or_else(|| refuse(Phase::Emit, "emitted twice"))
    }
}

/// `WavePlan::emit` with an accepting validator: everything but spirv-val itself.
pub(super) fn through_emit(p: &WavePlan, out: Encoded) -> Result<V2Output, V2Error> {
    p.emit_validated(&Once(std::cell::RefCell::new(Some(out))), |_, _| {
        Some(Ok(()))
    })
}

pub(super) fn root_uav() -> Value {
    value(
        desc(),
        Op::Descriptor(ResourceProvenance::Root {
            slot: 1,
            kind: ResourceType::Uav,
        }),
    )
}

/// Block 0 adds and jumps to block 1, which copies the sum and returns; returns the words and the add's index.
pub(super) fn branch_fixture(p: &WavePlan) -> (Encoded, usize) {
    let mut out = FixtureEmitter(|_| {}).encode(p).unwrap();
    out.wave = p.model();
    out.reflection.required_subgroup_size = None;
    out.reflection.workgroup_size = p.execution().physical;
    out.layout.blocks = vec![(BlockId(0), 4), (BlockId(1), 5)];
    out.words[LOCAL_X] = 128;
    let types = if p.execution().maximal {
        MAXIMAL + 3
    } else {
        out.words.drain(MAXIMAL..MAXIMAL + 3);
        MAXIMAL
    };
    out.words.splice(
        types..types,
        [inst(21, &[6, 32, 0]), inst(43, &[6, 7, 1])].concat(),
    );
    let ret = out.words.len() - 2;
    let body = [
        inst(128, &[6, 8, 7, 7]),
        inst(249, &[5]),
        inst(248, &[5]),
        inst(83, &[6, 9, 8]),
    ]
    .concat();
    out.words.splice(ret..ret, body);
    (out, ret)
}

pub(super) fn branch_plan() -> WavePlan {
    let mut m = simple();
    m.blocks[0].terminator = Terminator::Jump(edge(1));
    m.blocks.push(block(&[], Terminator::Return));
    m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Return(BlockId(1)),
    ];
    plan(m, halves()).unwrap()
}

/// Instruction start offsets of every `op` in the function section of `words`.
pub(super) fn positions(words: &[u32], op: u16) -> Vec<usize> {
    let mut at = 5;
    let mut found = Vec::new();
    while let Some(&w) = words.get(at) {
        if w as u16 == op {
            found.push(at);
        }
        at += ((w >> 16) as usize).max(1);
    }
    found
}

pub(super) fn trace_refusal(p: &WavePlan, out: &Encoded) -> bool {
    matches!(p.check_emission(out), Err(V2Error::Refused(r)) if r.obligation == "emitted instructions disagree with the certified effect trace")
}
