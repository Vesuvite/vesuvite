//! Loops a wave runs until its last lane is done.
use super::*;
use crate::v2::cfg::BlockId;
use crate::v2::wave::build::edge_id;

/// What a loop's body adds to `while lanes are left { own += 1; pass += 1; if noise(own + lane * 64) .. leave }`.
pub(super) struct Pass {
    pub body: usize,
    pub exit: usize,
    /// Lanes still in the loop in this pass.
    pub live: ValueId,
    /// The lane's own number of passes, before and after this one.
    pub own: ValueId,
    /// The wave's.
    pass: ValueId,
    next_pass: ValueId,
}

/// `narrow`: a lane that leaves stays out.
pub(super) fn looped(k: &mut Kit, narrow: bool) -> Pass {
    let (zero, one, wide) = (k.k(0), k.k(1), k.k(64));
    let (body, exit) = (k.block(), k.block());
    k.b.jump(0, body);
    let (live, own, pass) = (k.b.phi(body, Ty::Mask), k.b.phi(body, Ty::U32), k.b.phi(body, Ty::U32));
    let more = k.add(body, own, one);
    let next_own = k.pick(body, live, more, own);
    let next_pass = k.add(body, pass, one);
    let base = k.int(body, IntOp::Mul, &[k.lane, wide]);
    let seed = k.add(body, base, next_pass);
    let again = k.chance(body, seed);
    // Eight passes at most, so that no seed runs for ever.
    let eight = k.k(8);
    let short = k.b.value(body, Ty::BOOL, crate::v2::wave::build::cmp_lt(next_pass, eight));
    let no = k.b.value(body, Ty::BOOL, Op::Bits(0));
    let again = k.b.value(body, Ty::BOOL, Op::Select { condition: short, yes: again, no });
    let stay = k.mask(body, MaskOp::Ballot, &[again]);
    let next = if narrow { k.mask(body, MaskOp::And, &[live, stay]) } else { stay };
    let left = k.any(body, next);
    k.b.branch(body, left, body, exit);
    let all = k.all;
    k.b.set_phi(live, vec![(edge_id(0, 0), all), (edge_id(body, 0), next)]);
    k.b.set_phi(own, vec![(edge_id(0, 0), zero), (edge_id(body, 0), next_own)]);
    k.b.set_phi(pass, vec![(edge_id(0, 0), zero), (edge_id(body, 0), next_pass)]);
    Pass { body, exit, live, own: next_own, pass, next_pass }
}

#[test]
fn a_loop_may_leave_what_each_lane_counted_itself() {
    let mut k = Kit::new(100);
    let p = looped(&mut k, true);
    k.keep(p.body, 0, p.own, p.live);
    k.keep(p.exit, 1, p.own, k.all);
    accepted_apart(&k.done());
}

/// `s_add_u32` once per pass of the wave: a lane that left early reads the count of the last one.
#[test]
fn a_scalar_register_counts_the_waves_passes() {
    let mut k = Kit::new(64);
    let p = looped(&mut k, true);
    k.keep(p.exit, 0, p.next_pass, k.all);
    refused(&k.done(), Reason::WrongValueEscapes, &["operand"]);
    // The same count is the lane's own as long as the lane is in the loop.
    let mut k = Kit::new(64);
    let p = looped(&mut k, true);
    k.keep(p.body, 0, p.pass, p.live);
    accepted_apart(&k.done());
}

/// A value of the last pass read below the loop without a phi.
#[test]
fn a_value_of_the_last_pass_is_the_waves() {
    let mut k = Kit::new(64);
    let p = looped(&mut k, true);
    let base = k.add(p.body, p.pass, k.lane);
    let x = k.noise(p.body, base);
    k.keep(p.exit, 0, x, k.all);
    refused(&k.done(), Reason::WrongValueEscapes, &["operand"]);
}

/// The next pass asks afresh, so a lane that answered no can come back.
#[test]
fn a_lane_that_wakes_up_again_keeps_the_loop() {
    let mut k = Kit::new(64);
    let p = looped(&mut k, false);
    k.keep(p.body, 0, p.own, p.live);
    refused(&k.done(), Reason::EffectOutsideMask, &["missing", "operand"]);
}

/// The wave leaves with its first lane; a thread that says no would go on alone.
#[test]
fn a_thread_may_not_stay_where_its_wave_leaves() {
    let mut k = Kit::new(64);
    let (zero, one) = (k.k(0), k.k(1));
    let (body, exit) = (k.block(), k.block());
    k.b.jump(0, body);
    let pass = k.b.phi(body, Ty::U32);
    let next = k.add(body, pass, one);
    let seed = k.add(body, k.lane, next);
    let found = k.some_lanes(body, seed);
    let ask = k.any(body, found);
    k.b.branch(body, ask, exit, body);
    k.b.set_phi(pass, vec![(edge_id(0, 0), zero), (edge_id(body, 1), next)]);
    k.keep(exit, 0, next, k.all);
    refused(&k.done(), Reason::ThreadStaysInLoop, &["operand", "missing", "endless"]);
}

/// Two stores of one lane in a loop: their order is the thread's own.
#[test]
fn a_loop_in_a_skipped_region_is_one_region() {
    let mut k = Kit::new(100);
    let p = looped(&mut k, true);
    let x = k.noise(p.body, p.own);
    let inner = k.some_lanes(p.body, x);
    let both = k.mask(p.body, MaskOp::And, &[p.live, inner]);
    k.keep(p.body, 0, x, both);
    k.keep(p.body, 0, p.own, p.live);
    accepted_apart(&k.done());
}

/// `again: if any(some lanes) goto next; seen += 1; flag = 1; next: if flag { store pass }; pass += 1; if seen < 3 goto again`. The block the
/// wave skips to also runs behind the skipped one, and there each thread still counts its own passes.
#[test]
fn a_block_of_the_skipped_region_may_run_behind_it_as_well() {
    use crate::v2::cfg::{Edge, StructuredNode as Node, Terminator};
    let mut k = Kit::new(64);
    let (zero, one, three, eight, wide) = (k.k(0), k.k(1), k.k(3), k.k(8), k.k(64));
    let [no, yes] = [0, 1].map(|x| k.b.value(0, Ty::BOOL, Op::Bits(x)));
    let [head, ask, skip, work, on, out, next, exit] = [(); 8].map(|()| k.block());
    k.b.jump(0, head);
    let (pass, seen) = (k.b.phi(head, Ty::U32), k.b.phi(head, Ty::U32));
    k.b.jump(head, ask);
    let base = k.int(ask, IntOp::Mul, &[k.lane, wide]);
    let seed = k.add(ask, base, pass);
    let some = k.chance(ask, seed);
    let short = k.b.value(ask, Ty::BOOL, crate::v2::wave::build::cmp_lt(pass, eight));
    let some = k.b.value(ask, Ty::BOOL, Op::Select { condition: short, yes: some, no });
    let some = k.mask(ask, MaskOp::Ballot, &[some]);
    let any = k.any(ask, some);
    k.b.branch(ask, any, skip, work);
    k.b.jump(skip, next);
    let more = k.add(work, seen, one);
    let go = k.b.value(work, Ty::BOOL, crate::v2::wave::build::cmp_lt(more, three));
    k.b.branch(work, go, on, out);
    k.b.jump(on, next);
    let edge = |to| Edge { to: BlockId(to), exec: ExecMask(ValueId(0)) };
    k.b.m.blocks[out].terminator = Terminator::Break(edge(exit));
    let (flag, count) = (k.b.phi(next, Ty::BOOL), k.b.phi(next, Ty::U32));
    k.b.set_phi(flag, vec![(edge_id(skip, 0), no), (edge_id(on, 0), yes)]);
    k.b.set_phi(count, vec![(edge_id(skip, 0), seen), (edge_id(on, 0), more)]);
    let worked = k.mask(next, MaskOp::Ballot, &[flag]);
    k.keep(next, 0, pass, worked);
    let after = k.add(next, pass, one);
    k.b.m.blocks[next].terminator = Terminator::Continue(edge(head));
    k.b.set_phi(pass, vec![(edge_id(0, 0), zero), (edge_id(next, 0), after)]);
    k.b.set_phi(seen, vec![(edge_id(0, 0), zero), (edge_id(next, 0), count)]);
    let leave = Node::If { header: BlockId(work), yes: Vec::new(), no: vec![Node::Break(BlockId(out))], merge: BlockId(on) };
    let choose = Node::If { header: BlockId(ask), yes: vec![Node::Block(BlockId(skip))], no: vec![leave, Node::Block(BlockId(on))], merge: BlockId(next) };
    let body = vec![choose, Node::Continue(BlockId(next))];
    let looped = Node::Loop { header: BlockId(head), body, exit: Vec::new(), continuing: BlockId(next), merge: BlockId(exit) };
    k.b.m.regions = vec![Node::Block(BlockId(0)), looped, Node::Return(BlockId(exit))];
    refused(&k.done(), Reason::WrongValueEscapes, &["operand"]);
}

/// Four passes of `store old, where not c; if any(some lanes) x = noise; old = c ? x : 0`. What `c` was when `old` was made says nothing about the
/// `c` of the next pass.
#[test]
fn a_fact_of_one_pass_does_not_hold_in_the_next() {
    let build = |merged: bool| {
        let mut k = Kit::new(64);
        let (zero, one, four, wide) = (k.k(0), k.k(1), k.k(4), k.k(64));
        let [head, ask, arm, join, exit] = [(); 5].map(|()| k.block());
        k.b.jump(0, head);
        let (pass, old) = (k.b.phi(head, Ty::U32), k.b.phi(head, Ty::U32));
        let base = k.int(head, IntOp::Mul, &[k.lane, wide]);
        let seed = k.add(head, base, pass);
        let c = k.chance(head, seed);
        k.b.jump(head, ask);
        let others = k.mask(ask, MaskOp::Ballot, &[c]);
        let others = k.mask(ask, MaskOp::Not, &[others]);
        k.keep(ask, 0, old, others);
        let seed = k.add(ask, seed, four);
        let start = k.noise(ask, seed);
        let some = k.some_lanes(ask, start);
        let any = k.any(ask, some);
        k.b.branch(ask, any, arm, join);
        let new = k.noise(arm, start);
        k.b.jump(arm, join);
        let x = k.b.phi(join, Ty::U32);
        k.b.set_phi(x, vec![(edge_id(ask, 1), start), (edge_id(arm, 0), new)]);
        let x = if merged { k.pick(join, some, x, start) } else { x };
        let kept = k.b.value(join, Ty::U32, Op::Select { condition: c, yes: x, no: zero });
        let after = k.add(join, pass, one);
        let more = k.b.value(join, Ty::BOOL, crate::v2::wave::build::cmp_lt(after, four));
        k.b.branch(join, more, head, exit);
        k.b.set_phi(pass, vec![(edge_id(0, 0), zero), (edge_id(join, 0), after)]);
        k.b.set_phi(old, vec![(edge_id(0, 0), zero), (edge_id(join, 0), kept)]);
        k.done()
    };
    accepted_apart(&build(true));
    refused(&build(false), Reason::WrongValueEscapes, &["operand"]);
}
