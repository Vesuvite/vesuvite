//! Route-specific witness, dispatch-flag, back-edge, and skipped-mask tests.
use super::*;

fn high_only(b: &mut Build) -> ValueId {
    let launch = b.value(0, Ty::Mask, Op::Mask(MaskOp::Launch, args(&[])));
    let hi = b.value(0, Ty::U64, Op::Bits(0xFFFF_FFFF_0000_0000));
    let bits = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[hi])));
    b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[launch, bits])))
}

#[test]
fn dead_edge_requires_route_specific_witness() {
    let any = |b: &mut Build| {
        let m = high_only(b);
        b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[m])))
    };
    let (m, _) = shape(32, any, exec, false);
    let found = witnesses(&m);
    assert!(matches!(found[..], [Witness::EmptyAny { .. }]), "{found:?}");
    assert!(verify(&m, found[0]));
    let (m, _) = shape(64, any, exec, false);
    assert!(witnesses(&m).is_empty(), "upper lanes launch");
    let constant = |b: &mut Build| b.value(0, Ty::BOOL, Op::Bits(0));
    let (m, _) = shape(64, constant, exec, false);
    let found = witnesses(&m);
    assert!(matches!(found[..], [Witness::Constant { .. }]));
    assert_eq!(
        dead_edges(WaveModel::LanePairs, &found)[0].edge,
        edge_id(0, 0)
    );
}

#[test]
fn f266_empty_exec_alone_never_kills_scalar_work() {
    let user = |b: &mut Build| {
        let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let z = b.value(0, Ty::U32, Op::Bits(0));
        b.value(0, Ty::BOOL, cmp_lt(z, u))
    };
    let (m, phi) = shape(32, user, high_only, true);
    assert!(witnesses(&m).is_empty(), "scalar load ignores EXEC");
    let forged = Witness::DeadAccess {
        phi,
        edge: edge_id(0, 0),
    };
    assert!(!verify(&m, forged));
    let (m, phi) = shape(32, user, high_only, false);
    let found = witnesses(&m);
    assert_eq!(
        found,
        vec![Witness::DeadAccess {
            phi,
            edge: edge_id(0, 0)
        }]
    );
    let (m, _) = shape(64, user, high_only, false);
    assert!(witnesses(&m).is_empty());
}

#[test]
fn dispatch_flag_routing_past_every_reader_discharges_the_pending_arm() {
    for nested in [false, true] {
        let (m, phi) = dispatch(Flag::Skips, nested, false);
        let found = witnesses(&m);
        let edge = edge_id(2, 0);
        assert_eq!(found, vec![Witness::DeadAccess { phi, edge }], "nested {nested}");
        assert!(verify(&m, found[0]));
        let place = Placement::of(&m);
        assert!(!dead_access(&Cx::new(&m, &place), phi, &LaunchShape::of(&m)), "the reader runs on the bound path");
    }
}

#[test]
fn reachable_pending_arms_stay_refused() {
    for (flag, before) in [
        (Flag::Reads, false),
        (Flag::Unknown, false),
        (Flag::Skips, true),
    ] {
        for nested in [false, true] {
            let (m, phi) = dispatch(flag, nested, before);
            assert!(witnesses(&m).is_empty(), "nested {nested}, read before branch {before}");
            let forged = Witness::DeadAccess {
                phi,
                edge: edge_id(2, 0),
            };
            assert!(!verify(&m, forged));
        }
    }
}

/// `head: p = phi(pending, bound d, latch carry); f = phi(1, 0, 0); if f -> latch else body;`
/// `body: load(p) -> latch; latch: again = root; if user -> head else exit`.
fn replaced_on_back_edge(keep: bool) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let cond = b.value(0, Ty::BOOL, cmp_lt(zero, user));
    let (off, on) = (
        b.value(0, Ty::BOOL, Op::Bits(0)),
        b.value(0, Ty::BOOL, Op::Bits(1)),
    );
    let root = |slot| {
        Op::Descriptor(ResourceProvenance::Root {
            slot,
            kind: ResourceType::Srv,
        })
    };
    let [pending, bound, head, body, latch, exit] = [(); 6].map(|_| b.block());
    b.branch(0, cond, pending, bound);
    for x in [pending, bound, head, body, latch, exit] {
        b.effect_phi(x);
    }
    b.jump(pending, head);
    b.jump(bound, head);
    let d = b.value(bound, desc(), root(0));
    let phi = b.phi(head, desc());
    let f = b.phi(head, Ty::BOOL);
    let again = b.value(latch, desc(), root(1));
    let carry = if keep { phi } else { again };
    b.m.values[phi.index()].op = Op::DescriptorPhi(vec![
        (edge_id(pending, 0), DescriptorArm::Pending("unbound table entry")),
        (edge_id(bound, 0), DescriptorArm::Bound(d)),
        (edge_id(latch, 0), DescriptorArm::Bound(carry)),
    ]);
    b.set_phi(f, vec![(edge_id(pending, 0), on), (edge_id(bound, 0), off), (edge_id(latch, 0), off)]);
    b.branch(head, f, latch, body);
    b.effect(body, |after| buffer_load(after, phi, zero, ValueId(0), false));
    b.jump(body, latch);
    b.branch(latch, cond, head, exit);
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, phi)
}

#[test]
fn a_pending_value_replaced_on_the_back_edge_is_never_read() {
    let (m, phi) = replaced_on_back_edge(false);
    assert_eq!(
        witnesses(&m),
        vec![Witness::DeadAccess {
            phi,
            edge: edge_id(1, 0)
        }]
    );
    let (m, _) = replaced_on_back_edge(true);
    assert!(witnesses(&m).is_empty(), "the carried value reaches the read on the next iteration");
}

/// `n` diamonds after `from`, each merging a fresh lane-data `Bool`; with `reset`, the first one also merges `f` against 0.
/// Returns the last merge and the flag that leaves it.
fn diamonds(b: &mut Build, mut from: usize, n: usize, mut f: ValueId, reset: bool) -> (usize, ValueId) {
    for i in 0..n {
        let c = unknown(b, from, (i % 15 + 1) as u8);
        let [l, r, merge] = [(); 3].map(|_| b.block());
        for x in [l, r, merge] {
            b.effect_phi(x);
        }
        b.branch(from, c, l, r);
        b.jump(l, merge);
        b.jump(r, merge);
        let (off, on) = (b.value(l, Ty::BOOL, Op::Bits(0)), b.value(r, Ty::BOOL, Op::Bits(1)));
        let g = b.phi(merge, Ty::BOOL);
        b.set_phi(g, vec![(edge_id(l, 0), off), (edge_id(r, 0), on)]);
        if reset && i == 0 {
            let ty = b.m.values[f.index()].ty;
            let zero = b.value(r, ty, Op::Bits(0));
            let kept = b.phi(merge, ty);
            b.set_phi(kept, vec![(edge_id(l, 0), f), (edge_id(r, 0), zero)]);
            f = kept;
        }
        from = merge;
    }
    (from, f)
}

/// `from: if skip -> exit else reader: load(p)`; closes and verifies the module.
fn read_unless(mut b: Build, from: usize, skip: ValueId, p: ValueId) -> Module {
    let [reader, exit] = [(); 2].map(|_| b.block());
    for x in [reader, exit] {
        b.effect_phi(x);
    }
    b.branch(from, skip, exit, reader);
    let zero = b.value(reader, Ty::U32, Op::Bits(0));
    b.effect(reader, |after| buffer_load(after, p, zero, ValueId(0), false));
    b.jump(reader, exit);
    b.close_effect_phis();
    b.m.verify().unwrap();
    b.m
}

#[test]
fn path_count_costs_nothing_when_one_flag_routes_the_arm_away() {
    // 2^40 wave paths: a path-splitting search gives up long before it proves this.
    let (mut b, p, f, join) = flagged(Ty::BOOL, 0, 1);
    let (end, f) = diamonds(&mut b, join, 40, f, false);
    assert!(proven(&read_unless(b, end, f, p), p));
}

#[test]
fn a_flag_reset_on_one_path_through_many_merges_stays_refused() {
    for n in [1, 6, 40] {
        let (mut b, p, f, join) = flagged(Ty::BOOL, 0, 1);
        let (end, f) = diamonds(&mut b, join, n, f, true);
        assert!(!proven(&read_unless(b, end, f, p), p), "{n} diamonds");
    }
}

#[test]
fn u32_dispatch_flags_route_by_comparison() {
    let max = u64::from(u32::MAX);
    for (test, skips) in [(max, true), (0, false)] {
        let (mut b, p, f, join) = flagged(Ty::U32, 0, max);
        let (end, f) = diamonds(&mut b, join, 8, f, false);
        let k = b.value(end, Ty::U32, Op::Bits(test));
        let skip = b.value(end, Ty::BOOL, cmp_eq(f, k));
        assert_eq!(proven(&read_unless(b, end, skip, p), p), skips, "skip on f == {test:#x}");
    }
}

#[test]
fn the_branch_that_chose_the_arm_decides_it_again() {
    // The arm's edge leaves block 0 on its `no` side, so the same condition is false wherever the arm's value lives.
    for read_on_yes in [true, false] {
        let (mut b, p, _, join) = flagged(Ty::BOOL, 0, 1);
        let Terminator::If { condition, .. } = b.m.blocks[0].terminator else {
            unreachable!()
        };
        let [reader, exit] = [(); 2].map(|_| b.block());
        for x in [reader, exit] {
            b.effect_phi(x);
        }
        let (yes, no) = if read_on_yes { (reader, exit) } else { (exit, reader) };
        b.branch(join, condition, yes, no);
        let zero = b.value(reader, Ty::U32, Op::Bits(0));
        b.effect(reader, |after| buffer_load(after, p, zero, ValueId(0), false));
        b.jump(reader, exit);
        b.close_effect_phis();
        b.m.verify().unwrap();
        assert_eq!(proven(&b.m, p), read_on_yes);
    }
}

/// `join: if c -> A else B; A, B -> M: f = phi(A 1, B 0), g = phi(A 0, B g_b); M: if f -> exit else R; R: if g -> exit else load(p)`.
fn two_classes(g_b: u64) -> (Module, ValueId) {
    let (mut b, p, _, join) = flagged(Ty::BOOL, 0, 1);
    let c = unknown(&mut b, join, 1);
    let [a, bb, merge, r] = [(); 4].map(|_| b.block());
    for x in [a, bb, merge, r] {
        b.effect_phi(x);
    }
    b.branch(join, c, a, bb);
    b.jump(a, merge);
    b.jump(bb, merge);
    let bits = |b: &mut Build, at, v| b.value(at, Ty::BOOL, Op::Bits(v));
    let (fa, fb, ga, gb) = (bits(&mut b, a, 1), bits(&mut b, bb, 0), bits(&mut b, a, 0), bits(&mut b, bb, g_b));
    let f = b.phi(merge, Ty::BOOL);
    b.set_phi(f, vec![(edge_id(a, 0), fa), (edge_id(bb, 0), fb)]);
    let g = b.phi(merge, Ty::BOOL);
    b.set_phi(g, vec![(edge_id(a, 0), ga), (edge_id(bb, 0), gb)]);
    let exit = b.block();
    b.effect_phi(exit);
    b.branch(merge, f, exit, r);
    (read_unless_to(b, r, g, p, exit), p)
}

/// `from: if skip -> exit else reader: load(p) -> exit`, into an existing `exit`.
fn read_unless_to(mut b: Build, from: usize, skip: ValueId, p: ValueId, exit: usize) -> Module {
    let reader = b.block();
    b.effect_phi(reader);
    b.branch(from, skip, exit, reader);
    let zero = b.value(reader, Ty::U32, Op::Bits(0));
    b.effect(reader, |after| buffer_load(after, p, zero, ValueId(0), false));
    b.jump(reader, exit);
    b.close_effect_phis();
    b.m.verify().unwrap();
    b.m
}

#[test]
fn path_classes_keep_their_own_flags_across_a_merge() {
    // Each class skips the reader on a different flag; their shared facts alone prove nothing.
    let (m, p) = two_classes(1);
    assert!(proven(&m, p));
    let (m, p) = two_classes(0);
    assert!(!proven(&m, p), "the B path reaches the reader with f = g = 0");
}

#[test]
fn graphics_launch_is_unknown_and_proves_nothing_but_constants() {
    let mut b = Build::ps(Width::W64);
    let launch = b.value(0, Ty::Mask, Op::Mask(MaskOp::Launch, args(&[])));
    let none = b.value(
        0,
        Ty::Mask,
        Op::Mask(MaskOp::AndN2, args(&[launch, launch])),
    );
    let helpers = b.value(0, Ty::Mask, Op::Mask(MaskOp::Helpers, args(&[])));
    b.m.verify().unwrap();
    let shape = LaunchShape::of(&b.m);
    assert!(!empty(&b.m, launch, &shape));
    assert!(
        !empty(&b.m, none, &shape),
        "AndN2(x, x) needs symbolic reasoning"
    );
    assert!(!empty(&b.m, helpers, &shape));
}

/// How the join reaches the pending arm's reader.
#[derive(Clone, Copy)]
enum Skipped {
    /// A load of the arm under `lanes(id < 3 or 5)`, or under EXEC when `None`.
    Read(Option<u64>),
    /// `if Any(Ballot(id < k)) -> reader (load under EXEC) else exit`.
    Branch(u64),
}

/// `0: x = Ballot(id < 3); if Any(x) -> 1 else 2; 1: d = root -> 2; 2: phi(0.1 Pending, 1.0 d)`, then `how`.
fn skipped_pending(how: Skipped) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let id = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
    let consts = [3, 5].map(|k| (k, b.value(0, Ty::U32, Op::Bits(k))));
    let lane_below = |b: &mut Build, at: usize, k: u64| {
        let k = consts.iter().find(|c| c.0 == k).unwrap().1;
        let c = b.value(at, Ty::BOOL, cmp_lt(id, k));
        b.value(at, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])))
    };
    let x = lane_below(&mut b, 0, 3);
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[x])));
    let [bound, join] = [(); 2].map(|_| b.block());
    b.effect_phi(bound);
    b.effect_phi(join);
    b.branch(0, any, bound, join);
    let d = b.value(bound, desc(), root(0));
    b.jump(bound, join);
    let phi = b.phi(join, desc());
    b.m.values[phi.index()].op = Op::DescriptorPhi(vec![
        (edge_id(0, 1), DescriptorArm::Pending("unbound table entry")),
        (edge_id(bound, 0), DescriptorArm::Bound(d)),
    ]);
    let zero = b.value(join, Ty::U32, Op::Bits(0));
    match how {
        Skipped::Read(k) => {
            let lanes = match k {
                Some(k) => {
                    let y = lane_below(&mut b, join, k);
                    b.value(join, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), y])))
                }
                None => ValueId(0),
            };
            b.effect(join, |after| buffer_load(after, phi, zero, lanes, false));
        }
        Skipped::Branch(k) => {
            let y = lane_below(&mut b, join, k);
            let any_y = b.value(join, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[y])));
            let [reader, exit] = [(); 2].map(|_| b.block());
            b.effect_phi(reader);
            b.effect_phi(exit);
            b.branch(join, any_y, reader, exit);
            b.effect(reader, |after| buffer_load(after, phi, zero, ValueId(0), false));
            b.jump(reader, exit);
        }
    }
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, phi)
}

fn skip_arm_unread(how: Skipped) -> bool {
    let (m, phi) = skipped_pending(how);
    let found = witnesses(&m);
    let w = Witness::DeadAccess { phi, edge: edge_id(0, 1) };
    let hit = found.contains(&w);
    assert!(!hit || verify(&m, w));
    hit
}

#[test]
fn a_read_within_the_skipped_mask_executes_for_no_lane_on_the_skip_edge() {
    assert!(skip_arm_unread(Skipped::Read(Some(3))), "And(EXEC, Ballot(id < 3)) is empty where Any(Ballot(id < 3)) is false");
    assert!(!skip_arm_unread(Skipped::Read(None)), "EXEC still holds lanes on the skip edge");
    assert!(!skip_arm_unread(Skipped::Read(Some(5))), "id < 5 may hold where id < 3 does not");
}

#[test]
fn a_branch_on_a_mask_within_the_skipped_one_never_enters_on_the_skip_edge() {
    assert!(skip_arm_unread(Skipped::Branch(3)), "Any(Ballot(id < 3)) is false again");
    assert!(!skip_arm_unread(Skipped::Branch(5)), "Any(Ballot(id < 5)) may hold");
}

/// How the mesh export reads the count it compares lanes against.
#[derive(Clone, Copy, PartialEq)]
enum Export {
    /// `Ballot(id < rfl(x))`, the skipped mask itself on the path where `x` is uniform.
    Under,
    /// `Ballot(id < rfl(x) + 1)`, one lane wider.
    Wider,
    /// As `Under`, but `x` is lane-varying on both paths.
    Varying,
}

/// 83a0240e43e84222 b21.1: `0: if s -> 1 else 2; 1, 2 -> 3; 3: x = phi(1 count, 2 id); if s -> 4 else 7;
/// 4: if Any(Ballot(id < x)) -> 5 else 6; 5: live -> 6; 6: p = phi(4.1 Refused, 5.0 live); export p under how`.
fn mesh_skip(how: Export) -> (Module, ValueId) {
    let mut b = Build::new(HwStage::Ms, Width::W64, Some([128, 1, 1]));
    let refused = b.value(0, Ty::U32, Op::Refused("merged-stage system VGPR"));
    let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let [zero, one] = [0, 1].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let id = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
    let s = b.value(0, Ty::BOOL, cmp_lt(zero, u));
    let count = match how {
        Export::Varying => b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[id, one]))),
        _ => b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1))),
    };
    let [uniform, varying, merge, head, live, join, exit] = [(); 7].map(|_| b.block());
    for k in [uniform, varying, merge, head, live, join, exit] {
        b.effect_phi(k);
    }
    b.branch(0, s, uniform, varying);
    b.jump(uniform, merge);
    b.jump(varying, merge);
    let x = b.phi(merge, Ty::U32);
    b.set_phi(x, vec![(edge_id(uniform, 0), count), (edge_id(varying, 0), id)]);
    b.branch(merge, s, head, exit);
    let below = b.value(head, Ty::BOOL, cmp_lt(id, x));
    let lanes = b.value(head, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[below])));
    let any = b.value(head, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[lanes])));
    b.branch(head, any, live, join);
    let d = b.value(live, desc(), root(0));
    let e = b.effect(live, |after| buffer_load(after, d, zero, ValueId(0), true));
    let ld = b.value(live, Ty::U32, Op::Loaded(EffectId(e)));
    b.jump(live, join);
    let p = b.phi(join, Ty::U32);
    b.set_phi(p, vec![(edge_id(head, 1), refused), (edge_id(live, 0), ld)]);
    let first = b.value(join, Ty::U32, Op::Lane(crate::v2::ir::LaneOp::Read, args(&[x, zero])));
    let bound = match how {
        Export::Wider => b.value(join, Ty::U32, Op::Int(IntOp::Add, args(&[first, one]))),
        _ => first,
    };
    let within = b.value(join, Ty::BOOL, cmp_lt(id, bound));
    let rows = b.value(join, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[within])));
    b.effect(join, |after| match export(after, p) {
        Op::Io(mut io) => {
            io.lanes = ExecMask(rows);
            Op::Io(io)
        }
        op => op,
    });
    b.jump(join, exit);
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, p)
}

#[test]
fn a_mesh_export_under_the_skipped_count_reads_no_lane_on_the_skip_edge() {
    let route_of = |how| {
        let (m, p) = mesh_skip(how);
        route(&m, &Placement::of(&m), p, edge_id(4, 1))
    };
    assert_eq!(route_of(Export::Under), Ok(()), "s steers x to the uniform count, so rfl(x) = x and no lane is below it");
    let export = |r: Result<(), Option<Observed>>| matches!(r, Err(Some(Observed::Read { block: 6, .. })));
    assert!(export(route_of(Export::Wider)), "lane x itself is below rfl(x) + 1");
    assert!(export(route_of(Export::Varying)), "rfl(x) is lane 0's count, below which other lanes may sit");
}
