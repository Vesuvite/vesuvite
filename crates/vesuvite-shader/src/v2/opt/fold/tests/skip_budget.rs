use super::super::{Subsets, bounded_loops};
use super::skips::{Region, skip_region};
use super::*;
use crate::v2::cfg::{BlockId, StructuredNode};

/// Loops counting to each of `bounds`, outermost first, entered from `pre` and storing under `x` in the innermost; the
/// block after the outermost, its effect, and the loop node.
fn counted_nest(b: &mut Build, bounds: &[u64], pre: usize, before: ValueId, [id, x]: [ValueId; 2]) -> (usize, ValueId, StructuredNode) {
    let (&bound, inner) = bounds.split_first().expect("a loop bound");
    let [zero, one, bound] = [0, 1, bound].map(|k| b.bits(0, Ty::U32, k));
    let head = b.block();
    b.term(pre, Terminator::Jump(edge(head)));
    let eh = effect_phi(b, head, vec![(from(pre, 0), before)]);
    let c = b.add(head, Ty::U32, Op::Phi(vec![(from(pre, 0), zero)]));
    let (test, acted, mut body) = if inner.is_empty() {
        let test = b.block();
        b.term(head, Terminator::Jump(edge(test)));
        let e = effect_phi(b, test, vec![(from(head, 0), eh)]);
        (test, b.add(test, Ty::Effect, store(e, id, x)), vec![])
    } else {
        let (after, e, node) = counted_nest(b, inner, head, eh, [id, x]);
        (after, e, vec![node])
    };
    let next = b.add(test, Ty::U32, Op::Int(IntOp::Add, Args::new(&[c, one])));
    let done = compare(b, test, CmpOp::Eq, false, next, bound);
    let [cont, brk, after] = [(); 3].map(|_| b.block());
    for blk in [head, test, cont, brk, after] {
        b.m.blocks[blk].exec = ExecMask(x);
    }
    b.term(test, Terminator::If { condition: done, yes: edge(brk), no: edge(cont) });
    let ec = effect_phi(b, cont, vec![(from(test, 1), acted)]);
    b.term(cont, Terminator::Continue(edge(head)));
    let ek = effect_phi(b, brk, vec![(from(test, 0), acted)]);
    b.term(brk, Terminator::Break(edge(after)));
    let ea = effect_phi(b, after, vec![(from(brk, 0), ek)]);
    for (phi, back) in [(eh, ec), (c, next)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms.push((from(cont, 0), back));
    }
    body.extend([
        StructuredNode::If {
            header: BlockId(test),
            yes: vec![StructuredNode::Break(BlockId(brk))],
            no: vec![],
            merge: BlockId(cont),
        },
        StructuredNode::Continue(BlockId(cont)),
    ]);
    let node = StructuredNode::Loop {
        header: BlockId(head),
        body,
        exit: vec![],
        continuing: BlockId(cont),
        merge: BlockId(after),
    };
    (after, ea, node)
}

/// `if Any(x) { [barrier;] counted_nest(bounds) }` with `x = EXEC & Ballot(id < 3)`, and `x`.
fn skip_over_nest(bounds: &[u64], barrier: bool) -> (Build, ValueId) {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = local_id(&mut b);
    let three = b.bits(0, Ty::U32, 3);
    let below = cmp(&mut b, CmpOp::Lt, false, id, three);
    let vcc = ballot(&mut b, 0, below);
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let [pre, join] = [(); 2].map(|_| b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(pre), no: edge(join) });
    b.m.blocks[pre].exec = ExecMask(x);
    let mut ep = effect_phi(&mut b, pre, vec![(from(0, 0), e0)]);
    if barrier {
        let op = IoOp::Barrier { scope: BarrierScope::Workgroup };
        ep = b.add(pre, Ty::Effect, Op::Io(Box::new(IoAccess { after: EffectId(ep), op, lanes: ExecMask(x), guard: None })));
    }
    let (after, ea, looped) = counted_nest(&mut b, bounds, pre, ep, [id, x]);
    b.term(after, Terminator::Jump(edge(join)));
    effect_phi(&mut b, join, vec![(from(0, 1), e0), (from(after, 0), ea)]);
    let block = |k: usize| StructuredNode::Block(BlockId(k));
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![block(pre), looped, block(after)], no: vec![], merge: BlockId(join) },
        StructuredNode::Return(BlockId(join)),
    ];
    b.m.verify().expect("fixture verifies");
    (b, x)
}

fn skipped(b: &Build) -> &[StructuredNode] {
    let StructuredNode::If { yes, .. } = &b.m.regions[0] else { panic!("the skip is the first region") };
    yes
}

/// Whether optimizing removes the `Any(x)` skip over the nest; `bounded_loops` must agree.
fn skip_goes(bounds: &[u64]) -> bool {
    skip_goes_with(bounds, false)
}

fn skip_goes_with(bounds: &[u64], barrier: bool) -> bool {
    let (mut b, x) = skip_over_nest(bounds, barrier);
    let bounded = bounded_loops(&b.m, skipped(&b), &Subsets::just(x));
    b.run(true);
    b.m.verify().expect("optimized module verifies");
    let gone = branches(&b) == bounds.len();
    assert!(gone || branches(&b) == bounds.len() + 1, "{bounds:?}: every loop keeps its exit test");
    assert_eq!(gone, bounded, "{bounds:?}: the pass follows the budget");
    gone
}

#[test]
fn a_small_counted_loop_lets_its_skip_go_and_a_long_one_keeps_it() {
    assert!(skip_goes(&[16]));
    assert!(!skip_goes(&[4096]), "an empty wave would run 4096 passes");
}

#[test]
fn nested_loops_spend_the_budget_by_the_product_of_their_passes() {
    assert!(skip_goes(&[4, 4]));
    assert!(skip_goes(&[40]), "40 passes alone fit");
    assert!(!skip_goes(&[40, 40]), "1600 inner passes do not");
    assert!(!skip_goes(&[4, 4, 100]), "the product runs through every level");
}

#[test]
fn a_loop_that_drains_on_an_empty_wave_costs_one_pass_whatever_its_count() {
    let mut b = skip_region(Region::Drain);
    b.m.verify().expect("fixture verifies");
    assert!(!bounded_loops(&b.m, skipped(&b), &Subsets::just(EXEC)), "no constant states its count");
    b.run(true);
    assert_eq!(branches(&b), 1, "only the drain loop's own exit test is left");
}

/// 17c0/b974's shape: `s_cbranch_execz` over a whole bitonic sort whose passes are fenced by `s_barrier`. Keeping that
/// skip leaves the barrier under control that differs between waves, which refuses the shader.
#[test]
fn a_skipped_barrier_goes_whatever_its_proven_loops_cost_but_not_past_an_unproven_one() {
    assert!(!skip_goes_with(&[40, 40], false));
    assert!(skip_goes_with(&[40, 40], true));
    let mut varying = skip_region(Region::VaryingBound);
    varying.run(true);
    assert_eq!(branches(&varying), 2, "a barrier does not excuse a loop nothing bounds");
}
