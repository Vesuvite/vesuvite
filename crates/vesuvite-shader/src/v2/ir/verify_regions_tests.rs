use super::*;
use crate::v2::cfg::{Block, BlockId, Edge, StructuredNode, Terminator};

fn edge(to: usize) -> Edge {
    Edge { to: BlockId(to), exec: ExecMask(ValueId(0)) }
}

fn cfg_module(terms: Vec<Terminator>, extra: Vec<(usize, Ty, Op)>, regions: Vec<StructuredNode>) -> Module {
    let mut values = vec![Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None }];
    let mut insts = vec![Vec::new(); terms.len()];
    insts[0].push(ValueId(0));
    for (i, (blk, ty, op)) in extra.into_iter().enumerate() {
        insts[blk].push(ValueId(values.len() as u32));
        values.push(Value { offset: (i + 1) * 4, ty, op, guard: None });
    }
    let blocks = terms.into_iter().zip(insts).map(|(t, ins)| Block::new(ExecMask(ValueId(0)), ins, t)).collect();
    Module {
        stage: HwStage::Cs,
        guest: Width::W64,
        entry: BlockId(0),
        blocks,
        values,
        regions,
        workgroup_size: Some([64, 1, 1]),
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    }
}

#[test]
fn verify_regions_rejects_oob_duplicate_and_missing_blocks() {
    let oob_return = cfg_module(vec![Terminator::Return], vec![], vec![StructuredNode::Return(BlockId(5))]);
    assert_eq!(oob_return.verify(), Err(Invalid::Region(BlockId(5))));

    let oob_merge = cfg_module(
        vec![
            Terminator::If { condition: ValueId(1), yes: edge(1), no: edge(1) },
            Terminator::Return,
        ],
        vec![(0, Ty::BOOL, Op::Bits(1))],
        vec![
            StructuredNode::If { header: BlockId(0), yes: vec![], no: vec![], merge: BlockId(9) },
            StructuredNode::Return(BlockId(1)),
        ],
    );
    assert_eq!(oob_merge.verify(), Err(Invalid::Region(BlockId(9))));

    let dup = cfg_module(
        vec![Terminator::Jump(edge(1)), Terminator::Return],
        vec![],
        vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Return(BlockId(1)),
        ],
    );
    assert_eq!(dup.verify(), Err(Invalid::Region(BlockId(0))));

    let missing = cfg_module(
        vec![Terminator::Jump(edge(1)), Terminator::Return],
        vec![],
        vec![StructuredNode::Block(BlockId(0))],
    );
    assert_eq!(missing.verify(), Err(Invalid::Region(BlockId(1))));
}

#[test]
fn verify_regions_checks_terminators_and_loop_nesting() {
    let bad_ret = cfg_module(
        vec![Terminator::Jump(edge(1)), Terminator::Return],
        vec![],
        vec![StructuredNode::Return(BlockId(0)), StructuredNode::Return(BlockId(1))],
    );
    assert_eq!(bad_ret.verify(), Err(Invalid::Region(BlockId(0))));

    let bad_if = cfg_module(
        vec![Terminator::Jump(edge(1)), Terminator::Return],
        vec![],
        vec![
            StructuredNode::If { header: BlockId(0), yes: vec![], no: vec![], merge: BlockId(1) },
            StructuredNode::Return(BlockId(1)),
        ],
    );
    assert_eq!(bad_if.verify(), Err(Invalid::Region(BlockId(0))));

    let bad_switch = cfg_module(
        vec![Terminator::Jump(edge(1)), Terminator::Return],
        vec![],
        vec![
            StructuredNode::Switch { header: BlockId(0), arms: vec![], merge: BlockId(1) },
            StructuredNode::Return(BlockId(1)),
        ],
    );
    assert_eq!(bad_switch.verify(), Err(Invalid::Region(BlockId(0))));

    let break_outside = cfg_module(
        vec![Terminator::Break(edge(1)), Terminator::Return],
        vec![],
        vec![StructuredNode::Break(BlockId(0)), StructuredNode::Return(BlockId(1))],
    );
    assert_eq!(break_outside.verify(), Err(Invalid::Region(BlockId(0))));

    let cont_outside = cfg_module(
        vec![Terminator::Continue(edge(1)), Terminator::Return],
        vec![],
        vec![StructuredNode::Continue(BlockId(0)), StructuredNode::Return(BlockId(1))],
    );
    assert_eq!(cont_outside.verify(), Err(Invalid::Region(BlockId(0))));
}

#[test]
fn verify_regions_checks_loop_backedge_and_dominance() {
    let ok_loop = cfg_module(
        vec![
            Terminator::Jump(edge(1)),
            Terminator::If { condition: ValueId(1), yes: edge(2), no: edge(3) },
            Terminator::Continue(edge(1)),
            Terminator::Return,
        ],
        vec![(0, Ty::BOOL, Op::Bits(1))],
        vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop {
                header: BlockId(1),
                body: vec![StructuredNode::Continue(BlockId(2))],
                exit: vec![],
                continuing: BlockId(2),
                merge: BlockId(3),
            },
            StructuredNode::Return(BlockId(3)),
        ],
    );
    assert_eq!(ok_loop.verify(), Ok(()));

    let ok_cond_latch = cfg_module(
        vec![
            Terminator::Jump(edge(1)),
            Terminator::Jump(edge(2)),
            Terminator::If { condition: ValueId(1), yes: edge(3), no: edge(1) },
            Terminator::Return,
        ],
        vec![(0, Ty::BOOL, Op::Bits(1))],
        vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop {
                header: BlockId(1),
                body: vec![StructuredNode::Continue(BlockId(2))],
                exit: vec![],
                continuing: BlockId(2),
                merge: BlockId(3),
            },
            StructuredNode::Return(BlockId(3)),
        ],
    );
    assert_eq!(ok_cond_latch.verify(), Ok(()));

    let no_backedge = cfg_module(
        vec![
            Terminator::Jump(edge(1)),
            Terminator::If { condition: ValueId(1), yes: edge(2), no: edge(3) },
            Terminator::Jump(edge(3)),
            Terminator::Return,
        ],
        vec![(0, Ty::BOOL, Op::Bits(1))],
        vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop {
                header: BlockId(1),
                body: vec![StructuredNode::Block(BlockId(2))],
                exit: vec![],
                continuing: BlockId(2),
                merge: BlockId(3),
            },
            StructuredNode::Return(BlockId(3)),
        ],
    );
    assert_eq!(no_backedge.verify(), Err(Invalid::Region(BlockId(2))));

    let bad_dom = cfg_module(
        vec![
            Terminator::If { condition: ValueId(1), yes: edge(1), no: edge(2) },
            Terminator::Jump(edge(3)),
            Terminator::Continue(edge(1)),
            Terminator::Return,
        ],
        vec![(0, Ty::BOOL, Op::Bits(1))],
        vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop {
                header: BlockId(1),
                body: vec![StructuredNode::Continue(BlockId(2))],
                exit: vec![],
                continuing: BlockId(2),
                merge: BlockId(3),
            },
            StructuredNode::Return(BlockId(3)),
        ],
    );
    assert_eq!(bad_dom.verify(), Err(Invalid::Region(BlockId(2))));
}
