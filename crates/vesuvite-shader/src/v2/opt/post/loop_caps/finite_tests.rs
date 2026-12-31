use super::fixtures::*;
use super::*;
use crate::HwStage;
use crate::v2::wave::build::*;

const FUEL: usize = 1 << 12;

fn mask(l: &mut Loops, at: usize, op: MaskOp, a: &[ValueId]) -> ValueId {
    l.b.value(at, Ty::Mask, Op::Mask(op, args(a)))
}

fn ballot(l: &mut Loops, at: usize, c: ValueId) -> ValueId {
    mask(l, at, MaskOp::Ballot, &[c])
}

fn any(l: &mut Loops, at: usize, m: ValueId) -> ValueId {
    l.bool(at, Op::Mask(MaskOp::Any, args(&[m])))
}

fn any_bool(l: &mut Loops, at: usize, pred: ValueId) -> ValueId {
    l.bool(at, Op::Host(HostOp::SubgroupAnyBool { pred }))
}

fn logic(l: &mut Loops, at: usize, op: BoolOp, lhs: ValueId, rhs: ValueId) -> ValueId {
    l.bool(at, Op::Host(HostOp::BoolLogic { op, lhs, rhs: Some(rhs) }))
}

fn cmp(rel: CmpOp, a: ValueId, b: ValueId) -> Op {
    Op::Int(IntOp::Cmp { op: rel, signed: false }, args(&[a, b]))
}

/// The mask's bits compared against zero, at the guest's width.
fn bits_cmp(l: &mut Loops, at: usize, rel: CmpOp, m: ValueId) -> ValueId {
    let ty = Ty::S(if l.b.m.guest == Width::W64 { Scalar::U64 } else { Scalar::U32 });
    let bits = l.b.value(at, ty, Op::Mask(MaskOp::ToBits, args(&[m])));
    let zero = l.b.value(0, ty, Op::Bits(0));
    l.bool(at, cmp(rel, bits, zero))
}

/// Gets the exit block, `i < 16`, `i >= 16` and an unrelated predicate; gives the condition and whether its true leaves.
type Form = fn(&mut Loops, usize, [ValueId; 3]) -> (ValueId, bool);

fn vote_loop(guest: Width, form: Form) -> (HostModule, usize) {
    let mut l = Loops::new(HwStage::Cs, guest);
    let (n, other) = (l.k(16), l.flag(0));
    let t = l.top_tested(0, |l, at, i| {
        let stay = l.bool(at, cmp_lt(i, n));
        let leave = l.bool(at, cmp(CmpOp::Ge, i, n));
        form(l, at, [stay, leave, other])
    });
    (l.done(t.merge, t.i), t.head)
}

#[test]
fn votes_over_a_uniform_counter_are_exit_tests() {
    let forms: [(&str, Form); 14] = [
        ("Any(Ballot(stay))", |l, at, [stay, ..]| { let m = ballot(l, at, stay); (any(l, at, m), false) }),
        ("Any(exec & Ballot(stay))", |l, at, [stay, ..]| { let m = ballot(l, at, stay); let m = mask(l, at, MaskOp::And, &[ValueId(0), m]); (any(l, at, m), false) }),
        ("Any(Ballot(stay) & exec)", |l, at, [stay, ..]| { let m = ballot(l, at, stay); let m = mask(l, at, MaskOp::And, &[m, ValueId(0)]); (any(l, at, m), false) }),
        ("Any(Ballot(stay) & !Ballot(other))", |l, at, [stay, _, other]| {
            let (m, o) = (ballot(l, at, stay), ballot(l, at, other));
            let m = mask(l, at, MaskOp::AndN2, &[m, o]);
            (any(l, at, m), false)
        }),
        ("!Any(Ballot(stay))", |l, at, [stay, ..]| {
            let m = ballot(l, at, stay);
            let v = any(l, at, m);
            (l.bool(at, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: v, rhs: None })), true)
        }),
        ("bits != 0", |l, at, [stay, ..]| { let m = ballot(l, at, stay); (bits_cmp(l, at, CmpOp::Lg, m), false) }),
        ("bits == 0", |l, at, [stay, ..]| { let m = ballot(l, at, stay); (bits_cmp(l, at, CmpOp::Eq, m), true) }),
        ("Any(FromBits(ToBits(Ballot(stay))))", |l, at, [stay, ..]| {
            let m = ballot(l, at, stay);
            let ty = Ty::S(if l.b.m.guest == Width::W64 { Scalar::U64 } else { Scalar::U32 });
            let bits = l.b.value(at, ty, Op::Mask(MaskOp::ToBits, args(&[m])));
            let bits = l.b.value(at, ty, Op::Bitcast(bits));
            let m = mask(l, at, MaskOp::FromBits, &[bits]);
            (any(l, at, m), false)
        }),
        ("AnyBool(stay)", |l, at, [stay, ..]| (any_bool(l, at, stay), false)),
        ("AnyBool(other && stay)", |l, at, [stay, _, other]| { let p = logic(l, at, BoolOp::And, other, stay); (any_bool(l, at, p), false) }),
        ("AnyBool(leave) leaving on true", |l, at, [_, leave, _]| (any_bool(l, at, leave), true)),
        ("AnyBool(other || leave) leaving on true", |l, at, [_, leave, other]| { let p = logic(l, at, BoolOp::Or, other, leave); (any_bool(l, at, p), true) }),
        ("other && Any(Ballot(stay))", |l, at, [stay, _, other]| { let m = ballot(l, at, stay); let v = any(l, at, m); (logic(l, at, BoolOp::And, other, v), false) }),
        ("LaneBit(Ballot(stay))", |l, at, [stay, ..]| { let m = ballot(l, at, stay); (l.bool(at, Op::Mask(MaskOp::LaneBit, args(&[m]))), false) }),
    ];
    for guest in [Width::W32, Width::W64] {
        for (name, form) in &forms {
            let (host, head) = vote_loop(guest, *form);
            assert_eq!(proven(&host.module, head), Some(17), "{name} {guest:?}");
            let longest = [0, 1].map(|w| run_lane(&host.module, &[w], FUEL).unwrap_or_else(|| panic!("{name} ends"))[head]);
            assert!(longest.iter().all(|&n| n <= 17) && longest.contains(&17), "{name} {guest:?}: {longest:?}");
        }
    }
    let (host, head) = vote_loop(Width::W32, |l, at, [stay, ..]| {
        let m = ballot(l, at, stay);
        (l.bool(at, Op::Host(HostOp::SubgroupAny { exec: m })), false)
    });
    assert_eq!(proven(&host.module, head), Some(17), "SubgroupAny");
}

#[test]
fn votes_that_an_empty_exec_or_another_lane_can_hold_up_prove_nothing() {
    let forms: [(&str, Form); 9] = [
        ("Any(Ballot(leave)) leaving on true", |l, at, [_, leave, _]| { let m = ballot(l, at, leave); (any(l, at, m), true) }),
        ("SubgroupAny leaving on true", |l, at, [_, leave, _]| { let m = ballot(l, at, leave); (l.bool(at, Op::Host(HostOp::SubgroupAny { exec: m })), true) }),
        ("bits != 0 leaving on true", |l, at, [_, leave, _]| { let m = ballot(l, at, leave); (bits_cmp(l, at, CmpOp::Lg, m), true) }),
        ("bits == 0 staying on true", |l, at, [_, leave, _]| { let m = ballot(l, at, leave); (bits_cmp(l, at, CmpOp::Eq, m), false) }),
        ("Any(Ballot(stay) | Ballot(other))", |l, at, [stay, _, other]| {
            let (m, o) = (ballot(l, at, stay), ballot(l, at, other));
            let m = mask(l, at, MaskOp::Or, &[m, o]);
            (any(l, at, m), false)
        }),
        ("Any(Ballot(other) & !Ballot(leave))", |l, at, [_, leave, other]| {
            let (o, m) = (ballot(l, at, other), ballot(l, at, leave));
            let m = mask(l, at, MaskOp::AndN2, &[o, m]);
            (any(l, at, m), false)
        }),
        ("AnyBool(stay || other)", |l, at, [stay, _, other]| { let p = logic(l, at, BoolOp::Or, stay, other); (any_bool(l, at, p), false) }),
        ("AnyBool(leave && other) leaving on true", |l, at, [_, leave, other]| { let p = logic(l, at, BoolOp::And, leave, other); (any_bool(l, at, p), true) }),
        ("AnyBool(stay) leaving on true", |l, at, [stay, ..]| (any_bool(l, at, stay), true)),
    ];
    for guest in [Width::W32, Width::W64] {
        for (name, form) in &forms[..8] {
            let (host, head) = vote_loop(guest, *form);
            assert_eq!(proven(&host.module, head), None, "{name} {guest:?}");
        }
    }
    let (host, head) = vote_loop(Width::W32, forms[8].1);
    assert_eq!(proven(&host.module, head), Some(1), "the first pass already votes to leave");
}

#[test]
fn a_vote_over_a_guarded_or_per_lane_counter_proves_nothing() {
    for guard_counter in [false, true] {
        let mut l = Loops::new(HwStage::Cs, Width::W32);
        let n = l.k(16);
        let empty = l.b.value(0, Ty::Mask, Op::Bits(0));
        let mut stay = ValueId(0);
        let t = l.top_tested(0, |l, at, i| {
            stay = l.bool(at, cmp_lt(i, n));
            let m = ballot(l, at, stay);
            (any(l, at, m), false)
        });
        let guarded = if guard_counter { t.i } else { stay };
        l.b.m.values[guarded.index()].guard = Some(ExecMask(empty));
        let host = l.done(t.merge, t.i);
        assert_eq!(proven(&host.module, t.head), None, "guard_counter={guard_counter}");
    }

    let mut l = Loops::new(HwStage::Cs, Width::W32);
    let (n, lane) = (l.k(16), l.flag(0));
    let t = l.top_tested(0, |l, at, i| {
        let stay = l.bool(at, cmp_lt(i, n));
        let m = ballot(l, at, stay);
        (any(l, at, m), false)
    });
    let Op::Phi(mut arms) = l.b.m.values[t.i.index()].op.clone() else { panic!() };
    let next = arms[1].1;
    arms[1].1 = l.b.value(t.head, Ty::U32, Op::Select { condition: lane, yes: next, no: t.i });
    l.b.set_phi(t.i, arms);
    let host = l.done(t.merge, t.i);
    assert_eq!(proven(&host.module, t.head), None, "lanes that skip the step count behind");
    assert_eq!(run_lane(&host.module, &[1], FUEL), None);
}

/// How the counted exit reaches the flag that the latch tests.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Latch {
    /// `flag = phi(true from the repeat setter, false from the exit setter)`, as `restructure_loop` funnels exits.
    Setters,
    /// The arms join in a block before the latch, which negates and rejoins them.
    Nested,
    /// The compare itself is the flag's repeat arm.
    Compare,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shortcut {
    None,
    /// An uncounted path that leaves before the test.
    Leaves,
    /// An uncounted path that repeats without the test.
    Repeats,
}

/// `for (i = 0; ; i++) { if (user0 == 0) shortcut; repeat = i < 16; if (!repeat) break; }`, leaving through one flag latch.
fn flag_latch(kind: Latch, shortcut: Shortcut, latch_is_continuing: bool) -> (HostModule, usize) {
    let mut l = Loops::new(HwStage::Cs, Width::W32);
    let (n, other) = (l.k(16), l.flag(0));
    let (yes, no) = (l.bool(0, Op::Bits(1)), l.bool(0, Op::Bits(0)));
    let [head, first, short, test] = [(); 4].map(|_| l.b.block());
    let [repeat, exit, latch, merge] = [(); 4].map(|_| l.b.block());
    l.b.jump(0, head);
    let i = l.b.phi(head, Ty::U32);
    l.b.jump(head, first);
    let never = if shortcut == Shortcut::None { no } else { other };
    l.b.branch(first, never, short, test);
    let stay = l.bool(test, cmp_lt(i, n));
    l.b.branch(test, stay, repeat, exit);
    let exit_arm = if shortcut == Shortcut::Repeats { yes } else { no };
    let mut arms = vec![(edge_id(short, 0), exit_arm), (edge_id(repeat, 0), if kind == Latch::Compare { stay } else { yes }), (edge_id(exit, 0), no)];
    let join = if kind == Latch::Nested { l.b.block() } else { latch };
    for k in [short, repeat, exit] { l.b.jump(k, join); }
    if kind == Latch::Nested {
        let early = l.b.phi(join, Ty::BOOL);
        l.b.set_phi(early, arms);
        let left = l.bool(join, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: early, rhs: None }));
        l.b.jump(join, latch);
        arms = vec![(edge_id(join, 0), left)];
    }
    let flag = l.b.phi(latch, Ty::BOOL);
    l.b.set_phi(flag, arms);
    let nested = kind == Latch::Nested;
    if latch_is_continuing {
        let (y, n) = if nested { (merge, head) } else { (head, merge) };
        l.b.branch(latch, flag, y, n);
        l.count(head, i, (0, 0), &[(latch, usize::from(nested))]);
    } else {
        let (cont, brk) = (l.b.block(), l.b.block());
        let (y, n) = if nested { (brk, cont) } else { (cont, brk) };
        l.b.branch(latch, flag, y, n);
        l.end(cont, Terminator::Continue, head);
        l.end(brk, Terminator::Break, merge);
        l.count(head, i, (0, 0), &[(cont, 0)]);
    }
    (l.done(merge, i), head)
}

#[test]
fn a_flag_latch_is_bounded_by_the_test_that_every_repeat_passes() {
    for kind in [Latch::Setters, Latch::Nested, Latch::Compare] {
        for latch_is_continuing in [false, true] {
            for (shortcut, want) in [(Shortcut::None, Some(17)), (Shortcut::Leaves, Some(17)), (Shortcut::Repeats, None)] {
                let (host, head) = flag_latch(kind, shortcut, latch_is_continuing);
                host.verify().unwrap();
                let at = format!("{kind:?} {shortcut:?} latch_is_continuing={latch_is_continuing}");
                assert_eq!(proven(&host.module, head), want, "{at}");
                assert_eq!(run_lane(&host.module, &[1], FUEL).expect("ends")[head], 17, "{at}");
                let shorted = run_lane(&host.module, &[0], FUEL).map(|runs| runs[head]);
                let expected = match shortcut { Shortcut::None => Some(17), Shortcut::Leaves => Some(1), Shortcut::Repeats => None };
                assert_eq!(shorted, expected, "{at}");
            }
        }
    }
}

/// `if (i & 1) repeat = i != a; else repeat = i != b;` funnelled into one flag latch.
fn alternating(a: u32, b: u32) -> (HostModule, usize) {
    let mut l = Loops::new(HwStage::Cs, Width::W32);
    let (a, b) = (l.k(a), l.k(b));
    let (yes, no) = (l.bool(0, Op::Bits(1)), l.bool(0, Op::Bits(0)));
    let [head, pick, odd, even, stay_a, exit_a, stay_b, exit_b] = [(); 8].map(|_| l.b.block());
    let [join_a, join_b, latch, cont, brk, merge] = [(); 6].map(|_| l.b.block());
    l.b.jump(0, head);
    let i = l.b.phi(head, Ty::U32);
    l.b.jump(head, pick);
    let low = l.b.value(pick, Ty::U32, Op::Int(IntOp::And, args(&[i, l.one])));
    let is_odd = l.bool(pick, cmp(CmpOp::Lg, low, l.zero));
    l.b.branch(pick, is_odd, odd, even);
    let mut arms = Vec::new();
    for (at, k, stay, exit, join) in [(odd, a, stay_a, exit_a, join_a), (even, b, stay_b, exit_b, join_b)] {
        let hit = l.bool(at, cmp_eq(i, k));
        l.b.branch(at, hit, exit, stay);
        l.b.jump(stay, join);
        l.b.jump(exit, join);
        let flag = l.b.phi(join, Ty::BOOL);
        l.b.set_phi(flag, vec![(edge_id(stay, 0), yes), (edge_id(exit, 0), no)]);
        l.b.jump(join, latch);
        arms.push((edge_id(join, 0), flag));
    }
    let flag = l.b.phi(latch, Ty::BOOL);
    l.b.set_phi(flag, arms);
    l.b.branch(latch, flag, cont, brk);
    l.end(cont, Terminator::Continue, head);
    l.end(brk, Terminator::Break, merge);
    l.count(head, i, (0, 0), &[(cont, 0)]);
    (l.done(merge, i), head)
}

#[test]
fn two_equality_exits_that_can_alternate_prove_nothing() {
    let (host, head) = alternating(6, 9);
    assert_eq!(proven(&host.module, head), None);
    assert_eq!(run_lane(&host.module, &[], FUEL), None, "odd passes test for 6, even ones for 9");
    let (host, head) = alternating(7, 10);
    assert_eq!(proven(&host.module, head), None, "each test alone sees only half the passes");
    assert_eq!(run_lane(&host.module, &[], FUEL).expect("ends")[head], 8);
}

#[test]
fn a_test_inside_a_nested_loop_bounds_the_outer_loop_it_gates() {
    // `for (i = 0; user0 == 0; i++) { do { if (i >= 16) return; } while (false); }`
    let mut l = Loops::new(HwStage::Cs, Width::W32);
    let (n, other, never) = (l.k(16), l.flag(0), l.bool(0, Op::Bits(0)));
    let outer = l.top_tested(0, |_, _, _| (other, false));
    let inner = |l: &mut Loops, from: usize| l.top_tested(from, |_, _, _| (never, false));
    l.nest_with_return(outer, inner, |l, at| l.bool(at, cmp(CmpOp::Ge, outer.i, n)));
    let host = l.done(outer.merge, outer.i);
    host.verify().unwrap();
    assert_eq!(proven(&host.module, outer.head), Some(17));
    assert_eq!(run_lane(&host.module, &[0], FUEL).expect("returns")[outer.head], 17);
    assert_eq!(run_lane(&host.module, &[1], FUEL).expect("leaves")[outer.head], 1);
}

/// The lifted module with its loop header, and how many caps the lowered host module ends with.
#[derive(Default)]
struct Seen {
    lifted: Option<(Module, usize)>,
    caps: usize,
}

impl crate::v2::driver::Observer for Seen {
    fn lowered(&mut self, host: &HostModule) {
        self.caps = host.lowering_meta.loop_cap_guards.len();
    }
    fn module(&mut self, at: crate::v2::driver::Checkpoint, m: &Module) {
        if at == crate::v2::driver::Checkpoint::Lift {
            let head = m.regions.iter().find_map(|n| match n { StructuredNode::Loop { header, .. } => Some(header.0), _ => None });
            self.lifted = Some((crate::v2::wave::lower::clone_module(m), head.expect("a loop")));
        }
    }
}

#[test]
fn a_lifted_two_exit_loop_is_proven_through_its_latch() {
    let (eq, ne, scc1, jump) = (6u32, 7u32, 5u32, 2u32);
    let sopp = |op: u32, imm: i16| 0xBF80_0000 | op << 16 | u32::from(imm as u16);
    let sopc = |op: u32, a: u32, b: u32| 0xBF00_0000 | op << 16 | b << 8 | a;
    let mov = |dst: u32, src: u32| 0xBE80_0000 | dst << 16 | 3 << 8 | src;
    // s2 counts from 0; the loop leaves when s2 == s3, or when s2 == 16.
    let words = [
        mov(2, 128),
        0x8000_0000 | 2 << 23 | 2 << 16 | 129 << 8 | 2,
        sopc(eq, 2, 3),
        sopp(scc1, 3),
        sopc(ne, 2, 128 + 16),
        sopp(scc1, -5),
        sopp(jump, 2),
        mov(5, 2),
        sopp(jump, 1),
        mov(5, 129),
        0xBF81_0000,
    ];
    let native = crate::NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: Vec::new(),
        used: Vec::new(),
        io: crate::StageIo::Cs(crate::ComputeIo { rsrc2: 0, threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut seen = Seen { caps: usize::MAX, ..Seen::default() };
    crate::v2::driver::run(&[], &native, options(caps(Width::W32, false)), &mut seen).unwrap_or_else(|e| panic!("{e:?}"));
    let (m, head) = seen.lifted.expect("lifted");
    assert_eq!(proven(&m, head), Some(16));
    assert_eq!(seen.caps, 0);
}
