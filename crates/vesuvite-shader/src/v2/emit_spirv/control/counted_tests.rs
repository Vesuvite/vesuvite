use super::super::super::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use super::super::super::ir::*;
use super::super::super::opt::post::loop_caps::counted::passes;
use crate::HwStage;

const ACT: ValueId = ValueId(8);
const STAY: ValueId = ValueId(6);
const LEAVE: ValueId = ValueId(7);
const UNRELATED: ValueId = ValueId(9);
const TRUE: ValueId = ValueId(11);
const FALSE: ValueId = ValueId(12);
const STAY_2: ValueId = ValueId(13);
const FIRST: u32 = 14;

fn cmp(op: CmpOp, a: ValueId, b: ValueId) -> Op {
    Op::Int(IntOp::Cmp { op, signed: false }, Args::new(&[a, b]))
}

fn logic(op: BoolOp, lhs: ValueId, rhs: Option<ValueId>) -> Op {
    Op::Host(HostOp::BoolLogic { op, lhs, rhs })
}

fn select(yes: ValueId, no: ValueId) -> Op {
    Op::Select { condition: ACT, yes, no }
}

/// `i` counts 0, 1, … in the header; the exit block tests `next = i + 1` through `wrap`, its last value the condition.
/// `STAY` is `next < 4`, `LEAVE` is `next >= 4`, `STAY_2` is `next < 2`; `ACT` and `UNRELATED` count nothing.
fn passes_through(wrap: &[Op], leave_yes: bool) -> Option<u32> {
    let v = |ty: Ty, op: Op| Value { offset: 0, ty, op, guard: None };
    let at = |n: u32| ValueId(n);
    let (zero, one, four, two) = (at(1), at(2), at(3), at(10));
    let mut values = vec![
        v(Ty::Mask, Op::EntryExec),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::U32, Op::Bits(1)),
        v(Ty::U32, Op::Bits(4)),
        v(Ty::U32, Op::Phi(vec![(EdgeId { from: BlockId(0), successor: 0 }, zero), (EdgeId { from: BlockId(3), successor: 0 }, at(5))])),
        v(Ty::U32, Op::Int(IntOp::Add, Args::new(&[at(4), one]))),
        v(Ty::BOOL, cmp(CmpOp::Lt, at(5), four)),
        v(Ty::BOOL, cmp(CmpOp::Ge, at(5), four)),
        v(Ty::BOOL, Op::Input(Input::UserSgpr(0))),
        v(Ty::BOOL, cmp(CmpOp::Lt, at(14 + wrap.len() as u32), four)),
        v(Ty::U32, Op::Bits(2)),
        v(Ty::BOOL, Op::Bits(1)),
        v(Ty::BOOL, Op::Bits(0)),
        v(Ty::BOOL, cmp(CmpOp::Lt, at(5), two)),
    ];
    assert_eq!(values.len() as u32, FIRST);
    values.extend(wrap.iter().cloned().map(|op| v(Ty::BOOL, op)));
    let condition = ValueId(values.len() as u32 - 1);
    values.push(v(Ty::U32, Op::Input(Input::UserSgpr(1))));
    let exec = ExecMask(ValueId(0));
    let to = |b: usize| Edge { to: BlockId(b), exec };
    let blocks = vec![
        Block::new(exec, (0..4).chain(8..13).map(ValueId).collect(), Terminator::Jump(to(1))),
        Block::new(exec, vec![at(4)], Terminator::Jump(to(2))),
        Block::new(exec, [5, 6, 7, 9, 13].into_iter().map(ValueId).chain((FIRST..=condition.0).map(ValueId)).collect(), Terminator::If { condition, yes: to(3), no: to(4) }),
        Block::new(exec, vec![], Terminator::Jump(to(1))),
        Block::new(exec, vec![], Terminator::Return),
    ];
    let m = Module {
        stage: HwStage::Cs,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: Some([64, 1, 1]),
        blocks,
        values,
        regions: vec![StructuredNode::Return(BlockId(4))],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    passes(&m, BlockId(1), BlockId(3), BlockId(2), leave_yes)
}

#[test]
fn bare_and_negated_compares_count() {
    assert_eq!(passes_through(&[cmp(CmpOp::Lt, ValueId(5), ValueId(3))], false), Some(4));
    assert_eq!(passes_through(&[cmp(CmpOp::Gt, ValueId(3), ValueId(5))], false), Some(4), "4 > next mirrors next < 4");
    assert_eq!(passes_through(&[cmp(CmpOp::Ge, ValueId(5), ValueId(3))], true), Some(4));
    assert_eq!(passes_through(&[logic(BoolOp::Not, STAY, None)], true), Some(4), "BoolLogic Not");
    assert_eq!(passes_through(&[Op::Int(IntOp::Not, Args::new(&[STAY]))], true), Some(4), "Int Not");
}

#[test]
fn exit_implying_selects_count() {
    assert_eq!(passes_through(&[select(LEAVE, TRUE)], true), Some(4), "Select(act, cmp, true) leaving on true");
    assert_eq!(passes_through(&[select(STAY, FALSE)], false), Some(4), "Select(act, cmp, false) leaving on false");
    assert_eq!(passes_through(&[select(TRUE, LEAVE)], true), Some(4), "Select(act, true, cmp) leaving on true");
}

#[test]
fn exit_implying_and_or_count_through_either_side() {
    assert_eq!(passes_through(&[logic(BoolOp::And, UNRELATED, Some(STAY))], false), Some(4), "And(unrelated, counted)");
    assert_eq!(passes_through(&[logic(BoolOp::And, STAY, Some(UNRELATED))], false), Some(4), "And(counted, unrelated)");
    let not_act = ValueId(FIRST);
    assert_eq!(
        passes_through(&[logic(BoolOp::Not, ACT, None), logic(BoolOp::Or, not_act, Some(LEAVE))], true),
        Some(4),
        "Or(Not(act), counted)"
    );
    assert_eq!(passes_through(&[logic(BoolOp::And, STAY, Some(STAY_2))], false), Some(2), "the fewest passes of two counts");
    assert_eq!(passes_through(&[logic(BoolOp::And, TRUE, Some(LEAVE))], true), Some(4), "And(true, cmp) is cmp");
    assert_eq!(passes_through(&[logic(BoolOp::Or, STAY, Some(FALSE))], false), Some(4), "Or(cmp, false) is cmp");
}

#[test]
fn exit_weakening_wrappers_never_count() {
    assert_eq!(passes_through(&[select(LEAVE, FALSE)], true), None, "Select(act, cmp, false) leaving on true");
    assert_eq!(passes_through(&[select(STAY, TRUE)], false), None, "Select(act, cmp, true) leaving on false");
    assert_eq!(passes_through(&[logic(BoolOp::And, ACT, Some(LEAVE))], true), None, "And(act, cmp) leaving on true");
    assert_eq!(passes_through(&[logic(BoolOp::Or, ACT, Some(STAY))], false), None, "Or(act, cmp) leaving on false");
    assert_eq!(passes_through(&[logic(BoolOp::Or, UNRELATED, Some(STAY))], false), None);
}
