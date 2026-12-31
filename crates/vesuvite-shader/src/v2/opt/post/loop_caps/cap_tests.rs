use super::fixtures::*;
use super::tests::{assert_report_remap, build_loop_with_early_continue, dummy_plan, host_from};
use super::*;
use crate::HwStage;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::*;

const FUEL: usize = 1 << 21;
const REPORT: LoopPolicy = LoopPolicy { report_slot: Some(5), ..LoopPolicy::DEFAULT };
static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

pub(super) fn cap_with(host: &mut HostModule, policy: LoopPolicy) -> Result<HostRemap, V2Error> {
    let plan = dummy_plan(HwStage::Cs);
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, host.module.values.len());
    let remap = run_with_policy(host, &ctx, policy)?;
    host.module.verify().unwrap();
    host.verify().unwrap();
    verify_loop_caps(host).unwrap();
    Ok(remap)
}

pub(super) fn limits(host: &HostModule) -> Vec<u32> {
    host.lowering_meta.loop_cap_guards.iter().map(|g| g.limit).collect()
}

fn top_tested(stage: HwStage, n: u32) -> (HostModule, TopTested) {
    let mut l = Loops::new(stage, Width::W32);
    let n = l.k(n);
    let t = l.below(0, n);
    (l.done(t.merge, t.i), t)
}

#[test]
fn a_top_tested_count_to_4096_keeps_no_cap_in_any_stage() {
    for (stage, stage_limit) in [(HwStage::Ps, 128), (HwStage::Vs, 256), (HwStage::Cs, 4096)] {
        let (mut host, t) = top_tested(stage, 4096);
        assert_eq!(proven(&host.module, t.head), Some(4097));
        cap_with(&mut host, LoopPolicy::DEFAULT).unwrap();
        assert!(limits(&host).is_empty(), "{stage:?} i < 4096");
        let (mut host, t) = top_tested(stage, 4097);
        cap_with(&mut host, LoopPolicy::DEFAULT).unwrap();
        assert_eq!(limits(&host), [stage_limit], "{stage:?} i < 4097");
        assert_eq!(run_lane(&host.module, &[], FUEL).expect("ends")[t.head], stage_limit);
    }
}

#[test]
fn a_custom_limit_counts_header_passes_exactly() {
    let policy = LoopPolicy { limit: 17, report_slot: None };
    let (mut host, _) = top_tested(HwStage::Cs, 16);
    cap_with(&mut host, policy).unwrap();
    assert!(limits(&host).is_empty());
    let (mut host, _) = top_tested(HwStage::Cs, 17);
    cap_with(&mut host, policy).unwrap();
    assert_eq!(limits(&host), [17]);
    // The nest budget is for nests: one loop alone keeps the limit that was asked for.
    let (mut host, _) = top_tested(HwStage::Cs, 500_000);
    cap_with(&mut host, LoopPolicy { limit: 600_000, report_slot: None }).unwrap();
    assert!(limits(&host).is_empty());
}

/// One loop in another, outermost first; `None` runs to a user SGPR.
fn nest(counts: &[Option<u32>]) -> (HostModule, Vec<TopTested>) {
    fn inside(l: &mut Loops, from: usize, bounds: &[ValueId], out: &mut Vec<TopTested>) -> usize {
        let Some((&n, rest)) = bounds.split_first() else { return from };
        let t = l.below(from, n);
        out.push(t);
        if !rest.is_empty() { l.nest(t, |l, entry| inside(l, entry, rest, out)); }
        t.merge
    }
    let mut l = Loops::new(HwStage::Cs, Width::W32);
    let bounds: Vec<ValueId> = counts.iter().map(|n| match n { Some(n) => l.k(*n), None => l.user(0) }).collect();
    let mut loops = Vec::new();
    let last = inside(&mut l, 0, &bounds, &mut loops);
    let i = loops[0].i;
    (l.done(last, i), loops)
}

#[test]
fn a_nest_of_proven_loops_stays_within_the_pass_budget() {
    let budget = u64::from(detail::PROVEN_NEST_PASS_BUDGET);
    // A bound of `n` runs the header `n + 1` times.
    let cases: [(&[Option<u32>], &[u32]); 10] = [
        (&[Some(255), Some(15)], &[]),
        (&[Some(256), Some(256)], &[]),
        (&[Some(511), Some(511)], &[]),
        (&[Some(511), Some(512)], &[512]),
        (&[Some(4095), Some(4095)], &[64]),
        (&[Some(63), Some(63), Some(63)], &[]),
        (&[Some(63), Some(63), Some(64)], &[64]),
        // Capping the middle loop leaves nothing for the innermost.
        (&[Some(4095), Some(4095), Some(4095)], &[64, 1]),
        // An unproven loop's own count is unknown and takes no share.
        (&[None, Some(4095)], &[4096]),
        // Over the counted limit, the outer loop's cap is what its inner loop is multiplied by.
        (&[Some(9999), Some(4095)], &[4096, 64]),
    ];
    for (counts, want) in cases {
        let (mut host, loops) = nest(counts);
        cap_with(&mut host, LoopPolicy::DEFAULT).unwrap();
        assert_eq!(limits(&host), want, "{counts:?}");
        if counts.iter().all(Option::is_some) {
            let runs = run_lane(&host.module, &[], FUEL).unwrap_or_else(|| panic!("{counts:?} ends"));
            let innermost = runs[loops.last().unwrap().head];
            assert!(u64::from(innermost) <= budget, "{counts:?}: {innermost}");
        }
    }
}

#[test]
fn loops_after_a_nested_loop_do_not_share_its_budget() {
    let mut l = Loops::new(HwStage::Cs, Width::W32);
    let (outer_n, n) = (l.k(63), l.k(4095));
    let outer = l.below(0, outer_n);
    l.nest(outer, |l, entry| {
        let a = l.below(entry, n);
        l.below(a.merge, n).merge
    });
    let mut host = l.done(outer.merge, outer.i);
    cap_with(&mut host, LoopPolicy::DEFAULT).unwrap();
    assert!(limits(&host).is_empty(), "64 * 4096 each");
}

#[test]
fn capped_nests_leave_every_loop_in_time_with_and_without_reports() {
    for policy in [LoopPolicy::DEFAULT, REPORT] {
        let (mut host, loops) = nest(&[None, None]);
        let remap = cap_with(&mut host, policy).unwrap();
        assert_eq!(limits(&host), [4096, 4096]);
        if policy.report_slot.is_some() { assert_report_remap(&mut host, BlockId(loops[0].head), &remap.blocks); }
        let runs = run_lane(&host.module, &[9], FUEL).expect("ends");
        assert_eq!((runs[loops[0].head], runs[loops[1].head]), (10, 90));
        let runs = run_lane(&host.module, &[5000], FUEL << 6).expect("ends");
        assert_eq!((runs[loops[0].head], runs[loops[1].head]), (4096, 4095 * 4096), "the pass that hits the cap leaves before the inner loop");
    }
}

#[test]
fn caps_on_loops_with_an_early_continue_cannot_be_bypassed() {
    for early_to_header in [false, true] {
        for policy in [LoopPolicy::DEFAULT, REPORT] {
            let (m, head, _, _) = build_loop_with_early_continue(early_to_header);
            let mut host = host_from(m);
            assert_eq!(run_lane(&host.module, &[0], FUEL), None, "the early continue repeats forever");
            let remap = cap_with(&mut host, policy).unwrap();
            assert_eq!(limits(&host), [4096]);
            let runs = run_lane(&host.module, &[0], FUEL).expect("the cap ends it");
            assert_eq!(runs[head.0], 4096, "early_to_header={early_to_header}");
            assert_eq!(run_lane(&host.module, &[1], FUEL).expect("ends")[head.0], 16);
            if policy.report_slot.is_some() { assert_report_remap(&mut host, head, &remap.blocks); }
        }
    }
}

pub(super) fn condition(m: &Module, b: BlockId) -> ValueId {
    match m.blocks[b.0].terminator { Terminator::If { condition, .. } => condition, _ => panic!() }
}

fn refused(host: &HostModule) -> &'static str {
    host.module.verify().unwrap();
    host.verify().unwrap();
    match verify_loop_caps(host) {
        Err(V2Error::Refused(r)) => r.obligation,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn the_verifier_rejects_a_cap_behind_an_early_continue() {
    let (m, _, _, body) = build_loop_with_early_continue(false);
    let guard = match m.regions[1] {
        StructuredNode::Loop { ref body, .. } => match body[0] { StructuredNode::If { header, .. } => header, _ => panic!() },
        _ => panic!(),
    };
    let (guest_guard, guest_exit) = (condition(&m, guard), condition(&m, body));
    let mut host = host_from(m);
    cap_with(&mut host, LoopPolicy::DEFAULT).unwrap();
    assert_ne!(condition(&host.module, body), guest_exit, "the exit test is steered");
    let Terminator::If { condition, .. } = &mut host.module.blocks[guard.0].terminator else { panic!() };
    *condition = guest_guard;
    assert_eq!(run_lane(&host.module, &[0], FUEL), None, "the skipped cap no longer ends the loop");
    assert_eq!(refused(&host), "loop cap guard lacks steered loop cap");
}

#[test]
fn the_verifier_rejects_a_counter_reset_on_a_second_backedge() {
    let (m, head, cont, _) = build_loop_with_early_continue(true);
    let mut host = host_from(m);
    cap_with(&mut host, LoopPolicy::DEFAULT).unwrap();
    let count = host.module.blocks[head.0].instructions.iter()
        .find_map(|&v| detail::cap_hit_parts(&host.module, head, cont, v).map(|(count, ..)| count))
        .expect("cap counter");
    let Op::Phi(arms) = &mut host.module.values[count.index()].op else { panic!() };
    let zero = arms.iter().find(|(e, _)| e.from == BlockId(0)).expect("entry arm").1;
    arms.iter_mut().filter(|(e, _)| e.from != BlockId(0) && e.from != cont).for_each(|arm| arm.1 = zero);
    assert_eq!(run_lane(&host.module, &[0], FUEL), None, "the reset counter never reaches the limit");
    assert_eq!(refused(&host), "loop cap guard lacks steered loop cap");
}

/// `do { if (user0 != 0) { x } } while (user0 == 0)` whose header is also its only block when `self_loop`, else heads the exit test of a two-block loop.
fn header_exit(self_loop: bool) -> (HostModule, usize) {
    let mut l = Loops::new(HwStage::Cs, Width::W32);
    let again = l.flag(0);
    let (head, merge) = (l.b.block(), l.b.block());
    l.b.jump(0, head);
    let i = l.b.phi(head, Ty::U32);
    if self_loop {
        l.b.branch(head, again, head, merge);
        l.count(head, i, (0, 0), &[(head, 0)]);
        l.b.m.regions = vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop { header: BlockId(head), body: Vec::new(), exit: Vec::new(), continuing: BlockId(head), merge: BlockId(merge) },
            StructuredNode::Return(BlockId(merge)),
        ];
    } else {
        let cont = l.b.block();
        l.b.branch(head, again, cont, merge);
        l.end(cont, Terminator::Continue, head);
        l.count(head, i, (0, 0), &[(cont, 0)]);
    }
    (l.done(merge, i), head)
}

#[test]
fn a_split_header_keeps_counting_its_own_backedge() {
    for self_loop in [false, true] {
        for policy in [LoopPolicy::DEFAULT, REPORT] {
            let (mut host, head) = header_exit(self_loop);
            assert_eq!(run_lane(&host.module, &[0], FUEL), None);
            cap_with(&mut host, policy).unwrap();
            assert_eq!(limits(&host), [4096]);
            assert_eq!(run_lane(&host.module, &[0], FUEL).expect("the cap ends it")[head], 4096, "self_loop={self_loop}");
            assert_eq!(run_lane(&host.module, &[1], FUEL).expect("ends")[head], 1);
        }
    }
}

#[test]
fn an_outer_cap_does_not_force_a_nested_loops_own_exit() {
    // The nested loop can return from the shader, so steering it towards that return would be a way out as well.
    let mut l = Loops::new(HwStage::Cs, Width::W32);
    let (n, other) = (l.k(8), l.flag(0));
    let bound = l.user(1);
    let outer = l.below(0, bound);
    l.nest_with_return(outer, |l, from| l.below(from, n), |_, _| other);
    let mut host = l.done(outer.merge, outer.i);
    cap_with(&mut host, LoopPolicy::DEFAULT).unwrap();
    assert_eq!(limits(&host), [4096]);
    assert_eq!(run_lane(&host.module, &[1, 5000], FUEL).expect("the cap ends it")[outer.head], 4096);
    assert_eq!(run_lane(&host.module, &[0, 5000], FUEL).expect("returns")[outer.head], 1);
}

#[test]
fn each_capped_loop_reports_its_own_guest_address() {
    let mut l = Loops::new(HwStage::Cs, Width::W32);
    let n = l.user(0);
    let first = l.below(0, n);
    let second = l.below(first.merge, n);
    let guests = [first, second].map(|t| l.b.m.blocks[t.test].instructions[0]);
    for t in [first, second] { l.b.value(t.test, Ty::U32, Op::Bits(7)); }
    let mut host = l.done(second.merge, second.i);
    for value in &mut host.module.values { value.offset = 0; }
    for (guest, address) in guests.into_iter().zip([0x960, 0x1a40]) { host.module.values[guest.index()].offset = address; }
    cap_with(&mut host, REPORT).unwrap();
    let mut at: Vec<u32> = host.lowering_meta.loop_cap_guards.iter().map(|g| g.offset).collect();
    at.sort_unstable();
    assert_eq!(at, [0x960, 0x1a40]);
}
