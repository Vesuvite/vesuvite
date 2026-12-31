use super::super::cfg::test_regions::FixtureRegions;
use super::super::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use super::super::ir::*;
use crate::HwStage;

pub struct Build {
    pub m: Module,
    regions: FixtureRegions,
}

pub const EXEC: ValueId = ValueId(0);

impl Build {
    pub fn new(guest: Width) -> Self {
        let m = Module {
            stage: HwStage::Cs,
            guest,
            entry: BlockId(0),
            blocks: vec![Block::new(ExecMask(EXEC), vec![], Terminator::Return)],
            values: vec![],
            regions: vec![StructuredNode::Return(BlockId(0))],
            workgroup_size: Some([64, 1, 1]),
            lds_bytes: 0,
            private_words: 0,
            code_consts: None,
            interface: Interface::default(),
        };
        let regions = FixtureRegions::new(&m);
        Self { m, regions }.with(0, Ty::Mask, Op::EntryExec)
    }

    fn with(mut self, b: usize, ty: Ty, op: Op) -> Self {
        self.add(b, ty, op);
        self
    }

    pub fn add(&mut self, b: usize, ty: Ty, op: Op) -> ValueId {
        let offset = self.m.values.len();
        let id = super::push(&mut self.m, offset, ty, op);
        self.m.blocks[b].instructions.push(id);
        id
    }

    pub fn bits(&mut self, b: usize, ty: Ty, k: u64) -> ValueId {
        self.add(b, ty, Op::Bits(k))
    }

    pub fn block(&mut self) -> usize {
        self.m
            .blocks
            .push(Block::new(ExecMask(EXEC), vec![], Terminator::Return));
        self.m.blocks.len() - 1
    }

    pub fn term(&mut self, b: usize, t: Terminator) {
        self.m.blocks[b].terminator = t;
        self.refresh_regions();
    }

    pub fn refresh_regions(&mut self) {
        self.regions.refresh(&mut self.m);
    }

    pub fn op(&self, v: ValueId) -> &Op {
        &self.m.values[v.index()].op
    }

    pub fn count(&self, f: impl Fn(&Op) -> bool) -> usize {
        self.m.values.iter().filter(|v| f(&v.op)).count()
    }

    pub fn run(&mut self, optional: bool) {
        use super::super::contracts::IrPass;
        self.refresh_regions();
        if let Err(e) = (super::Optimize { optional }).run(&mut self.m) {
            panic!("optimize failed: {e:?}");
        }
    }
}

pub fn edge(to: usize) -> Edge {
    Edge {
        to: BlockId(to),
        exec: ExecMask(EXEC),
    }
}

pub fn from(block: usize, successor: usize) -> EdgeId {
    EdgeId {
        from: BlockId(block),
        successor,
    }
}

pub fn mode() -> FpMode {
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

pub fn access(op: MemOp, space: MemSpace, after: ValueId, lanes: ValueId) -> MemAccess {
    MemAccess {
        after: EffectId(after),
        op,
        space,
        descriptor: None,
        sampler: None,
        address: Address::None,
        data: Args::new(&[]),
        result: None,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(lanes),
        guard: None,
        view: None,
    }
}

pub fn private(op: MemOp, after: ValueId, byte: i32, lanes: ValueId) -> MemAccess {
    MemAccess {
        address: Address::Offset {
            index: None,
            offset: None,
            soffset: None,
            constant: byte,
        },
        ..access(op, MemSpace::Private, after, lanes)
    }
}
