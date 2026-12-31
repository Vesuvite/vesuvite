use super::super::super::cfg::{Block, Edge, StructuredNode, Terminator};
use super::super::super::ir::{
    AccessRole, Address, Args, AtomicOp, CmpOp, CompType, DescWord, DescriptorArm, EffectId, ExecMask, ImageDim,
    ImageOp, ImageShape, Input, IntOp, Interface, LaneOp, MaskOp, MemAccess, MemFlags, MemOp, MemSpace, Module, Op,
    OriginKey, ResourceProvenance, Scalar, SysValue, TableBounds, Ty, Value, ViewKey, Width,
};
use super::*;
use crate::HwStage;

pub fn v(ty: Ty, op: Op) -> Value {
    Value {
        offset: 0,
        ty,
        op,
        guard: None,
    }
}

fn table(slot: u8, index: u32) -> Op {
    Op::Descriptor(ResourceProvenance::Table {
        slot,
        index: ValueId(index),
        kind: ResourceType::Uav,
        bounds: TableBounds::Header,
    })
}

fn store(after: u32, desc: u32, data: u32) -> Op {
    Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(after)),
        op: MemOp::Store,
        space: MemSpace::Buffer,
        descriptor: Some(ValueId(desc)),
        sampler: None,
        address: Address::Offset {
            index: None,
            offset: None,
            soffset: None,
            constant: 0,
        },
        data: Args::new(&[ValueId(data)]),
        result: None,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

fn edge(to: usize) -> Edge {
    Edge {
        to: BlockId(to),
        exec: ExecMask(ValueId(0)),
    }
}

fn native() -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: crate::StageIo::None,
        code: Vec::new(),
    }
}

fn from(block: usize) -> EdgeId {
    EdgeId {
        from: BlockId(block),
        successor: 0,
    }
}

/// Diamond: b0 branches on `cond` to b1/b2, each defines one arm, b3 joins and stores twice. Values: 0 exec, 1 effect, 2 cond, 3 i0, 4 i1, 5 d0 (b1), 6 d1 (b2), 7 dphi (b3), 8 uint data, 9 float data, 10 float as bits, 11 store uint, 12 store, 13-15 effect phis.
pub fn diamond(guest: Width, arms: [Op; 2], second_float: bool) -> Module {
    let desc = Ty::Desc(DescKind::Buffer);
    let [a0, a1] = arms;
    let data = if second_float { 10 } else { 8 };
    let values = vec![
        v(Ty::Mask, Op::EntryExec),
        v(Ty::Effect, Op::EntryEffect),
        v(Ty::BOOL, Op::Bits(1)),
        v(Ty::U32, Op::Bits(3)),
        v(Ty::U32, Op::Bits(4)),
        v(desc, a0),
        v(desc, a1),
        v(
            desc,
            Op::DescriptorPhi(vec![
                (from(1), DescriptorArm::Bound(ValueId(5))),
                (from(2), DescriptorArm::Bound(ValueId(6))),
            ]),
        ),
        v(Ty::U32, Op::Bits(7)),
        v(Ty::F32, Op::Bits(0x3f80_0000)),
        v(Ty::U32, Op::Bitcast(ValueId(9))),
        v(Ty::Effect, store(15, 7, 8)),
        v(Ty::Effect, store(11, 7, data)),
        v(
            Ty::Effect,
            Op::Phi(vec![(
                EdgeId {
                    from: BlockId(0),
                    successor: 0,
                },
                ValueId(1),
            )]),
        ),
        v(
            Ty::Effect,
            Op::Phi(vec![(
                EdgeId {
                    from: BlockId(0),
                    successor: 1,
                },
                ValueId(1),
            )]),
        ),
        v(
            Ty::Effect,
            Op::Phi(vec![(from(1), ValueId(13)), (from(2), ValueId(14))]),
        ),
    ];
    let block = |list: &[u32], t| {
        Block::new(
            ExecMask(ValueId(0)),
            list.iter().map(|&i| ValueId(i)).collect(),
            t,
        )
    };
    Module {
        stage: HwStage::Cs,
        guest,
        entry: BlockId(0),
        blocks: vec![
            block(
                &[0, 1, 2, 3, 4],
                Terminator::If {
                    condition: ValueId(2),
                    yes: edge(1),
                    no: edge(2),
                },
            ),
            block(&[13, 5], Terminator::Jump(edge(3))),
            block(&[14, 6], Terminator::Jump(edge(3))),
            block(&[7, 15, 8, 9, 10, 11, 12], Terminator::Return),
        ],
        values,
        regions: vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(1))],
                no: vec![StructuredNode::Block(BlockId(2))],
                merge: BlockId(3),
            },
            StructuredNode::Return(BlockId(3)),
        ],
        workgroup_size: Some([64, 1, 1]),
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    }
}

fn views(m: &Module) -> Vec<Option<ViewKey>> {
    m.values
        .iter()
        .filter_map(|v| match &v.op {
            Op::Mem(a) => Some(a.view),
            _ => None,
        })
        .collect()
}

fn count(m: &Module, f: impl Fn(&Value) -> bool) -> usize {
    m.values
        .iter()
        .enumerate()
        .filter(|(i, v)| {
            f(v) && m
                .blocks
                .iter()
                .any(|b| b.instructions.contains(&ValueId(*i as u32)))
        })
        .count()
}

fn index_phis(m: &Module) -> usize {
    count(m, |v| v.ty == Ty::U32 && matches!(v.op, Op::Phi(_)))
}

fn desc_phis(m: &Module) -> usize {
    count(m, |v| matches!(v.op, Op::DescriptorPhi(_)))
}


mod binding;
mod code_addr;
mod origins;
mod tracer;
mod waterfall;

use code_addr::{int, values};
use origins::{fetch8, phi_join, sampler_words};
use tracer::{branch, if_else_with_a_data_loop, masked_loop_write};
use waterfall::{cfg, out};
