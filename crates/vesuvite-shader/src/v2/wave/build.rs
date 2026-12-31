use crate::HwStage;
use crate::v2::cfg::test_regions::FixtureRegions;
use crate::v2::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{SpirvProfile, TargetCaps, V2Options};
pub use crate::v2::ir::*;
pub(in crate::v2) use crate::v2::records_fixture::on_records;

/// Test modules with one effect chain per block; effect phis close over every incoming edge.
pub struct Build {
    pub m: Module,
    regions: FixtureRegions,
    tails: Vec<Option<ValueId>>,
    effect_phis: Vec<(usize, ValueId)>,
}

impl Build {
    pub fn new(stage: HwStage, guest: Width, size: Option<[u32; 3]>) -> Self {
        let value = |ty, op| Value {
            offset: 0,
            ty,
            op,
            guard: None,
        };
        let m = Module {
            stage,
            guest,
            entry: BlockId(0),
            blocks: vec![Block::new(
                ExecMask(ValueId(0)),
                vec![ValueId(0), ValueId(1)],
                Terminator::Return,
            )],
            values: vec![
                value(Ty::Mask, Op::EntryExec),
                value(Ty::Effect, Op::EntryEffect),
            ],
            regions: vec![StructuredNode::Return(BlockId(0))],
            workgroup_size: size,
            lds_bytes: 0,
            private_words: 0,
            code_consts: None,
            interface: Interface::default(),
        };
        let regions = FixtureRegions::new(&m);
        Self {
            m,
            regions,
            tails: vec![Some(ValueId(1))],
            effect_phis: Vec::new(),
        }
    }
    pub fn cs(guest: Width, size: [u32; 3]) -> Self {
        Self::new(HwStage::Cs, guest, Some(size))
    }
    pub fn ps(guest: Width) -> Self {
        Self::new(HwStage::Ps, guest, None)
    }
    fn push(&mut self, ty: Ty, op: Op) -> ValueId {
        let id = ValueId(self.m.values.len() as u32);
        self.m.values.push(Value {
            offset: id.index(),
            ty,
            op,
            guard: None,
        });
        id
    }
    pub fn value(&mut self, block: usize, ty: Ty, op: Op) -> ValueId {
        let id = self.push(ty, op);
        self.m.blocks[block].instructions.push(id);
        id
    }
    pub fn effect(&mut self, block: usize, make: impl FnOnce(EffectId) -> Op) -> ValueId {
        let after = self.tails[block].expect("block has an effect chain");
        let id = self.value(block, Ty::Effect, make(EffectId(after)));
        self.tails[block] = Some(id);
        id
    }
    pub fn block(&mut self) -> usize {
        self.m.blocks.push(Block::new(
            ExecMask(ValueId(0)),
            Vec::new(),
            Terminator::Return,
        ));
        self.tails.push(None);
        self.m.blocks.len() - 1
    }
    fn edge(to: usize) -> Edge {
        Edge {
            to: BlockId(to),
            exec: ExecMask(ValueId(0)),
        }
    }
    pub fn jump(&mut self, from: usize, to: usize) {
        self.m.blocks[from].terminator = Terminator::Jump(Self::edge(to));
    }
    pub fn branch(&mut self, from: usize, condition: ValueId, yes: usize, no: usize) {
        self.m.blocks[from].terminator = Terminator::If {
            condition,
            yes: Self::edge(yes),
            no: Self::edge(no),
        };
    }
    pub fn effect_phi(&mut self, block: usize) -> ValueId {
        let id = self.push(Ty::Effect, Op::Phi(Vec::new()));
        self.m.blocks[block].instructions.insert(0, id);
        self.tails[block] = Some(id);
        self.effect_phis.push((block, id));
        id
    }
    pub fn phi(&mut self, block: usize, ty: Ty) -> ValueId {
        let id = self.push(ty, Op::Phi(Vec::new()));
        let list = &mut self.m.blocks[block].instructions;
        let at = list
            .iter()
            .take_while(|x| matches!(self.m.values[x.index()].op, Op::Phi(_)))
            .count();
        list.insert(at, id);
        id
    }
    pub fn set_phi(&mut self, id: ValueId, arms: Vec<(EdgeId, ValueId)>) {
        self.m.values[id.index()].op = Op::Phi(arms);
    }
    pub fn close_effect_phis(&mut self) {
        let mut incoming = vec![Vec::new(); self.m.blocks.len()];
        for (from, b) in self.m.blocks.iter().enumerate() {
            for (successor, e) in b.terminator.edges().enumerate() {
                incoming[e.to.0].push((edge_id(from, successor), from));
            }
        }
        for &(block, id) in &self.effect_phis {
            let arms = incoming[block]
                .iter()
                .map(|&(edge, from)| (edge, self.tails[from].expect("predecessor tail")))
                .collect();
            self.m.values[id.index()].op = Op::Phi(arms);
        }
        self.regions.refresh(&mut self.m);
    }
}

pub fn args(ids: &[ValueId]) -> Args {
    Args::new(ids)
}
pub fn edge_id(from: usize, successor: usize) -> EdgeId {
    EdgeId {
        from: BlockId(from),
        successor,
    }
}
pub fn cmp_lt(a: ValueId, b: ValueId) -> Op {
    Op::Int(
        IntOp::Cmp {
            op: CmpOp::Lt,
            signed: false,
        },
        args(&[a, b]),
    )
}
pub fn cmp_eq(a: ValueId, b: ValueId) -> Op {
    Op::Int(
        IntOp::Cmp {
            op: CmpOp::Eq,
            signed: false,
        },
        args(&[a, b]),
    )
}
pub fn mem(after: EffectId, op: MemOp, space: MemSpace, address: Address, data: &[ValueId]) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op,
        space,
        descriptor: None,
        sampler: None,
        address,
        data: args(data),
        result: (op == MemOp::Load).then_some(Ty::U32),
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}
pub fn lds_store(after: EffectId, address: ValueId, data: ValueId) -> Op {
    let at = Address::Lds {
        address,
        offsets: [0, 0],
    };
    mem(after, MemOp::Store, MemSpace::Lds, at, &[data])
}
pub fn lds_load(after: EffectId, address: ValueId) -> Op {
    let at = Address::Lds {
        address,
        offsets: [0, 0],
    };
    mem(after, MemOp::Load, MemSpace::Lds, at, &[])
}
/// `ds_add_rtn_u32`: every lane's return depends on the lanes ordered before it.
pub fn lds_atomic_add(after: EffectId, address: ValueId, data: ValueId) -> Op {
    let at = Address::Lds { address, offsets: [0, 0] };
    let mut op = mem(after, MemOp::Atomic { op: AtomicOp::Add, returns: true }, MemSpace::Lds, at, &[data]);
    if let Op::Mem(a) = &mut op {
        a.result = Some(Ty::U32);
    }
    op
}
pub fn global_store(after: EffectId, address: ValueId, data: ValueId) -> Op {
    let at = Address::Pointer {
        address,
        offset: None,
        constant: 0,
    };
    mem(after, MemOp::Store, MemSpace::Global, at, &[data])
}
pub fn buffer_load(
    after: EffectId,
    descriptor: ValueId,
    offset: ValueId,
    lanes: ValueId,
    scalar: bool,
) -> Op {
    let at = Address::Offset {
        index: None,
        offset: Some(offset),
        soffset: None,
        constant: 0,
    };
    let space = if scalar {
        MemSpace::Scalar
    } else {
        MemSpace::Buffer
    };
    let Op::Mem(mut a) = mem(after, MemOp::Load, space, at, &[]) else {
        unreachable!()
    };
    a.descriptor = Some(descriptor);
    a.lanes = ExecMask(lanes);
    Op::Mem(a)
}
pub fn barrier(after: EffectId) -> Op {
    Op::Io(Box::new(IoAccess {
        after,
        op: IoOp::Barrier {
            scope: BarrierScope::Workgroup,
        },
        lanes: ExecMask(ValueId(0)),
        guard: None,
    }))
}
pub fn export(after: EffectId, data: ValueId) -> Op {
    Op::Io(Box::new(IoAccess {
        after,
        op: IoOp::Export {
            target: ExportTarget::Mrt(0),
            format: ExportFormat::Full32,
            data: vec![data],
            channels: 1,
            done: true,
            valid_mask: true,
            slot: None,
        },
        lanes: ExecMask(ValueId(0)),
        guard: None,
    }))
}
pub fn caps(default_width: Width, maximal: bool) -> TargetCaps {
    let stages = (1 << HwStage::Cs as u32) | (1 << HwStage::Ms as u32);
    TargetCaps {
        pin32_stages: stages | (1 << HwStage::Ps as u32),
        profile: SpirvProfile::new(maximal, false, maximal, false, true, true),
        compute: crate::v2::contracts::ComputeLimits::device(true, 48 * 1024),
        ..TargetCaps::for_tests(default_width)
    }
}
/// `options` asking for lane pairs before a split exchange.
pub fn paired(target: TargetCaps) -> V2Options {
    V2Options { pair_lanes: true, ..options(target) }
}
pub fn options(target: TargetCaps) -> V2Options {
    V2Options::for_tests(target)
}

/// `lds[(lane & 1) << 2] = lane` (or a `ds_write2_b32` pair at byte offsets 0 and 4) whose lanes collide, in a wave-divergent arm when `divergent`.
pub fn colliding_lds_store(size: u32, pair: bool, divergent: bool) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [size, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, one])));
    let address = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[slot, two])));
    let data = if pair { b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lane, lane])) } else { lane };
    let at = if divergent {
        let wave = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let first = b.value(0, Ty::BOOL, cmp_eq(wave, zero));
        let (arm, merge) = (b.block(), b.block());
        b.branch(0, first, arm, merge);
        b.effect_phi(arm);
        b.jump(arm, merge);
        b.effect_phi(merge);
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(arm))],
                no: Vec::new(),
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        arm
    } else {
        0
    };
    let store = b.effect(at, |after| {
        let mut op = lds_store(after, address, data);
        if pair && let Op::Mem(a) = &mut op {
            a.address = Address::Lds { address, offsets: [0, 4] };
        }
        op
    });
    b.m.lds_bytes = 16;
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, store)
}
