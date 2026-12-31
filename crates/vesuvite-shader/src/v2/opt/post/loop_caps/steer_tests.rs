use super::cap_tests::{cap_with, condition, limits};
use super::fixtures::*;
use super::*;
use crate::HwStage;
use crate::v2::host::LoweredRendezvousIf;
use crate::v2::wave::build::*;

const FUEL: usize = 1 << 21;
const UNSTEERED: &str = "loop cap guard lacks steered loop cap";

fn at(k: usize) -> BlockId {
    BlockId(k)
}

/// `if (user1 == 0) { if (user0 == 0) return; continue; } if (user2 == 0) break;`: `[head, abort, ret, merge]`.
fn abort_or_continue() -> (HostModule, [usize; 4]) {
    let mut l = Loops::new(HwStage::Cs, Width::W32);
    let (abort, first, done) = (l.flag(0), l.flag(1), l.flag(2));
    let [head, pick, one, ret, again] = [(); 5].map(|_| l.b.block());
    let [two, brk, latch, cont, merge] = [(); 5].map(|_| l.b.block());
    l.b.jump(0, head);
    let i = l.b.phi(head, Ty::U32);
    l.b.jump(head, pick);
    l.b.branch(pick, first, one, two);
    l.b.branch(one, abort, ret, again);
    l.end(again, Terminator::Continue, cont);
    l.b.branch(two, done, brk, latch);
    l.end(brk, Terminator::Break, merge);
    l.b.jump(latch, cont);
    l.end(cont, Terminator::Continue, head);
    l.count(head, i, (0, 0), &[(cont, 0)]);
    let body = vec![
        StructuredNode::If {
            header: at(pick),
            yes: vec![StructuredNode::If {
                header: at(one), yes: vec![StructuredNode::Return(at(ret))], no: vec![StructuredNode::Continue(at(again))], merge: at(two),
            }],
            no: Vec::new(),
            merge: at(two),
        },
        StructuredNode::If { header: at(two), yes: vec![StructuredNode::Break(at(brk))], no: Vec::new(), merge: at(latch) },
        StructuredNode::Block(at(latch)),
        StructuredNode::Continue(at(cont)),
    ];
    l.regions(head, body, cont, merge);
    (l.done(merge, i), [head, one, ret, merge])
}

#[test]
fn a_cap_leaves_by_the_merge_and_not_by_an_abort() {
    for report_slot in [None, Some(5)] {
        let (mut host, [head, abort, ret, merge]) = abort_or_continue();
        let guest = condition(&host.module, at(abort));
        assert_eq!(run_lane(&host.module, &[1, 0, 1], FUEL), None);
        cap_with(&mut host, LoopPolicy { report_slot, ..LoopPolicy::DEFAULT }).unwrap();
        assert_eq!(limits(&host), [4096]);
        assert_eq!(condition(&host.module, at(abort)), guest);
        // Whichever arm the loop is stuck in, what follows it still runs.
        for stuck in [[1, 0, 1], [1, 1, 1]] {
            let runs = run_lane(&host.module, &stuck, FUEL).expect("the cap ends it");
            assert_eq!((runs[head], runs[ret], runs[merge]), (4096, 0, 1), "{stuck:?}");
        }
        let runs = run_lane(&host.module, &[0, 0, 1], FUEL).expect("aborts");
        assert_eq!((runs[head], runs[ret], runs[merge]), (1, 1, 0));
    }
}

/// `if (user0 == 0) return;`, then `if (user1 == 0) break;` when `breaks`; otherwise only `user1 == 0` before the loop gets past it: `[head, gate, ret, merge]`.
fn return_first(breaks: bool) -> (HostModule, [usize; 4]) {
    let mut l = Loops::new(HwStage::Cs, Width::W32);
    let (abort, done) = (l.flag(0), l.flag(1));
    let [head, gate, ret, cont, merge] = [(); 5].map(|_| l.b.block());
    l.b.jump(0, head);
    let i = l.b.phi(head, Ty::U32);
    l.b.jump(head, gate);
    let mut body = vec![StructuredNode::If { header: at(gate), yes: vec![StructuredNode::Return(at(ret))], no: Vec::new(), merge: at(cont) }];
    if breaks {
        let (test, brk) = (l.b.block(), l.b.block());
        l.b.branch(gate, abort, ret, test);
        l.b.branch(test, done, brk, cont);
        l.end(brk, Terminator::Break, merge);
        body.push(StructuredNode::If { header: at(test), yes: vec![StructuredNode::Break(at(brk))], no: Vec::new(), merge: at(cont) });
    } else {
        l.b.branch(gate, abort, ret, cont);
        l.b.branch(0, done, merge, head);
    }
    body.push(StructuredNode::Continue(at(cont)));
    l.end(cont, Terminator::Continue, head);
    l.count(head, i, (0, usize::from(!breaks)), &[(cont, 0)]);
    l.regions(head, body, cont, merge);
    if !breaks {
        let no = vec![l.b.m.regions.remove(1)];
        l.b.m.regions[0] = StructuredNode::If { header: at(0), yes: Vec::new(), no, merge: at(merge) };
    }
    (l.done(if breaks { merge } else { ret }, i), [head, gate, ret, merge])
}

#[test]
fn a_return_before_the_break_stays_the_guests_choice() {
    let (mut host, [head, gate, ret, merge]) = return_first(true);
    let guest = condition(&host.module, at(gate));
    cap_with(&mut host, LoopPolicy::DEFAULT).unwrap();
    assert_eq!(limits(&host), [4096]);
    assert_eq!(condition(&host.module, at(gate)), guest);
    let runs = run_lane(&host.module, &[1, 1], FUEL).expect("the cap ends it");
    assert_eq!((runs[head], runs[ret], runs[merge]), (4096, 0, 1));
    let runs = run_lane(&host.module, &[0, 1], FUEL).expect("returns");
    assert_eq!((runs[head], runs[ret], runs[merge]), (1, 1, 0));
}

#[test]
fn a_loop_that_only_returns_is_capped_by_returning() {
    for report_slot in [None, Some(5)] {
        let (mut host, [head, _, ret, merge]) = return_first(false);
        assert_eq!(run_lane(&host.module, &[1, 1], FUEL), None);
        cap_with(&mut host, LoopPolicy { report_slot, ..LoopPolicy::DEFAULT }).unwrap();
        assert_eq!(limits(&host), [4096]);
        let runs = run_lane(&host.module, &[1, 1], FUEL).expect("the cap ends it");
        assert_eq!((runs[head], runs[ret], runs[merge]), (4096, 1, 0));
    }
}

#[test]
fn guards_are_matched_to_loops_by_moving_earlier_picks() {
    // The loop with fewer limits looks better for 4096, but it is the only one that has 2048.
    let limits = [vec![4096, 6000, 7000], vec![4096, 2048]];
    for guards in [[4096, 2048], [2048, 4096]] {
        assert!(detail::each_guard_has_a_loop(guards, &limits), "{guards:?}");
    }
    assert!(!detail::each_guard_has_a_loop([4096, 4096, 2048], &limits));
    assert!(!detail::each_guard_has_a_loop([2048, 2048], &limits));
    assert!(!detail::each_guard_has_a_loop([5], &limits));
    // Every pick has to move one loop along.
    let chain = [vec![1, 2, 8, 9], vec![2, 3, 9], vec![3, 4]];
    assert!(detail::each_guard_has_a_loop([3, 2, 1], &chain) && detail::each_guard_has_a_loop([2, 3, 4], &chain));
}

#[test]
fn guard_matching_agrees_with_trying_every_assignment() {
    fn fits(guards: &[u32], limits: &[Vec<u32>], used: u32) -> bool {
        let Some((guard, rest)) = guards.split_first() else { return true };
        (0..limits.len()).any(|i| used & 1 << i == 0 && limits[i].contains(guard) && fits(rest, limits, used | 1 << i))
    }
    let of_bits = |bits: u32| (0..3).filter(|b| bits & 1 << b != 0).collect::<Vec<u32>>();
    let mut fitting = 0;
    for shape in 0..512 {
        let limits = [of_bits(shape & 7), of_bits(shape >> 3 & 7), of_bits(shape >> 6)];
        for code in 0..27 {
            let guards = [code % 3, code / 3 % 3, code / 9];
            let want = fits(&guards, &limits, 0);
            assert_eq!(detail::each_guard_has_a_loop(guards, &limits), want, "{guards:?} {limits:?}");
            fitting += usize::from(want);
        }
    }
    assert!(fitting > 1000 && fitting < 512 * 27);
}

#[test]
fn a_guest_exit_cannot_stand_in_for_another_loops_broken_cap() {
    let mut l = Loops::new(HwStage::Cs, Width::W32);
    let (limit, bound) = (l.k(4096), l.user(0));
    // The guest's own `if (++n == 4096) break;` in a header looks exactly like a cap.
    let [guest, brk, cont, merge] = [(); 4].map(|_| l.b.block());
    l.b.jump(0, guest);
    let n = l.b.phi(guest, Ty::U32);
    let next = l.b.value(guest, Ty::U32, Op::Int(IntOp::Add, args(&[n, l.one])));
    let full = l.bool(guest, cmp_eq(next, limit));
    l.b.branch(guest, full, brk, cont);
    l.end(brk, Terminator::Break, merge);
    l.end(cont, Terminator::Continue, guest);
    l.b.set_phi(n, vec![(edge_id(0, 0), l.zero), (edge_id(cont, 0), next)]);
    let capped = l.below(merge, bound);
    let mut host = l.done(capped.merge, capped.i);
    let exit = condition(&host.module, at(capped.test));
    cap_with(&mut host, LoopPolicy::DEFAULT).unwrap();
    assert_eq!(limits(&host), [4096], "only the second loop is capped");

    let m = &host.module;
    let hit = m.blocks[capped.head].instructions.iter().copied()
        .find(|&v| detail::is_cap_hit(m, at(capped.head), at(capped.cont), v).is_some())
        .expect("cap hit");
    let own = [(at(capped.head), hit, 4096)];
    detail::verify_placed_caps(&host, &own).unwrap();
    let refused = |host: &HostModule, placed: &[(BlockId, ValueId, u32)]| match detail::verify_placed_caps(host, placed) {
        Err(V2Error::Refused(r)) => r.obligation,
        other => panic!("expected a refusal, got {other:?}"),
    };
    assert_eq!(refused(&host, &[(at(capped.head), hit, 128)]), UNSTEERED);
    assert_eq!(refused(&host, &[(at(guest), hit, 4096)]), UNSTEERED);

    let Terminator::If { condition, .. } = &mut host.module.blocks[capped.test].terminator else { panic!() };
    *condition = exit;
    host.verify().unwrap();
    verify_loop_caps(&host).expect("by limit alone the guest's loop passes for the capped one");
    assert_eq!(refused(&host, &own), UNSTEERED);
}

#[test]
fn a_vote_steers_its_arm_through_the_subgroup_vote_on_it() {
    let mut l = Loops::new(HwStage::Cs, Width::W64);
    let (active, hit) = (l.flag(0), l.flag(1));
    let no = l.bool(0, Op::Bits(0));
    let clear = l.b.value(0, Ty::U32, Op::Host(HostOp::VoteClear));
    let publish = l.b.value(0, Ty::U32, Op::Host(HostOp::VotePublish { clear, take_yes: active, take_no: no }));
    let read = l.b.value(0, Ty::U32, Op::Host(HostOp::VoteRead { clear, publish }));
    let decoded = |l: &mut Loops, word: ValueId| {
        let bit = l.b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[word, l.one])));
        let set = l.bool(0, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, args(&[bit, l.zero])));
        (set, l.bool(0, Op::Host(HostOp::SubgroupAnyBool { pred: set })))
    };
    let (voted, any_voted) = decoded(&mut l, read);
    // One lane's own bit says nothing about the arm, nor does a vote on it.
    let (found, any_found) = decoded(&mut l, publish);
    let at = BlockId(0);
    let rv = LoweredRendezvousIf {
        header: at, yes_entry: at, no_entry: at, merge: at, after_yes: None, yes_blocks: vec![at], no_blocks: Vec::new(),
        take_yes: active, take_no: no, one_barrier: true, per_wave_vote: false,
    };
    let forces = |cond, yes| rendezvous::vote_forces_arm_for_active(&l.b.m, &rv, cond, yes, &[active], hit);
    assert!(forces(voted, true) && forces(any_voted, true), "an active lane voted for the arm");
    assert!(!forces(any_voted, false));
    assert!(!forces(found, true) && !forces(any_found, true));
}
