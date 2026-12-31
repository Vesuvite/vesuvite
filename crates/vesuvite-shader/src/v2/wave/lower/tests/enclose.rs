//! Skip branches of the thread form: the same memory with and without them, and none where a skipping thread reads what it would miss.
use super::threads::{LANES, slot, thread_options};
use super::workgroup_oracle::{Ran, run_workgroup};
use super::*;
use crate::v2::ir::EffectId;
use crate::v2::thread_form::enclose::{self, Kept, Report};
use std::collections::BTreeMap;

/// Lanes below this one hold the bit.
const COUNT: u32 = 70;

/// A thread module under construction: row `r` of shared memory holds one word per lane from byte `r * 512`.
struct Kit {
    b: Build,
    lane: ValueId,
    bit: ValueId,
}

impl Kit {
    fn new(rows: u32) -> Self {
        let mut b = Build::cs(Width::W64, [LANES, 1, 1]);
        b.m.lds_bytes = rows * 4 * LANES;
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let count = b.value(0, Ty::U32, Op::Bits(u64::from(COUNT)));
        let bit = b.value(0, Ty::BOOL, cmp_lt(lane, count));
        Self { b, lane, bit }
    }

    fn k(&mut self, at: usize, x: u32) -> ValueId {
        self.b.value(at, Ty::U32, Op::Bits(u64::from(x)))
    }

    fn int(&mut self, at: usize, op: IntOp, x: ValueId, y: ValueId) -> ValueId {
        self.b.value(at, Ty::U32, Op::Int(op, args(&[x, y])))
    }

    fn add(&mut self, at: usize, x: ValueId, y: ValueId) -> ValueId {
        self.int(at, IntOp::Add, x, y)
    }

    fn odd(&mut self, at: usize, x: ValueId) -> ValueId {
        let (zero, one) = (self.k(at, 0), self.k(at, 1));
        let low = self.int(at, IntOp::And, x, one);
        self.b.value(at, Ty::BOOL, cmp_lt(zero, low))
    }

    fn select(&mut self, at: usize, condition: ValueId, yes: ValueId, no: ValueId) -> ValueId {
        let ty = self.b.m.values[yes.index()].ty;
        self.b.value(at, ty, Op::Select { condition, yes, no })
    }

    fn effect(&mut self, at: usize, bit: Option<ValueId>, make: impl FnOnce(EffectId) -> Op) -> ValueId {
        let lanes = bit.map(|bit| self.b.value(at, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[bit]))));
        let id = self.b.effect(at, make);
        if let (Some(lanes), Op::Mem(a)) = (lanes, &mut self.b.m.values[id.index()].op) {
            a.lanes = ExecMask(lanes);
        }
        id
    }

    /// The word of lane `lane` in row `row`, zero without the bit.
    fn read_of(&mut self, at: usize, row: u32, lane: ValueId, bit: Option<ValueId>) -> ValueId {
        let address = slot(&mut self.b, at, lane, u64::from(row * 4 * LANES));
        let e = self.effect(at, bit, |after| lds_load(after, address));
        self.b.value(at, Ty::U32, Op::Loaded(EffectId(e)))
    }

    fn read(&mut self, at: usize, row: u32, bit: Option<ValueId>) -> ValueId {
        self.read_of(at, row, self.lane, bit)
    }

    fn write(&mut self, at: usize, row: u32, data: ValueId, bit: Option<ValueId>) {
        let address = slot(&mut self.b, at, self.lane, u64::from(row * 4 * LANES));
        self.effect(at, bit, |after| lds_store(after, address, data));
    }

    fn block(&mut self) -> usize {
        let b = self.b.block();
        self.b.effect_phi(b);
        b
    }

    fn done(mut self) -> Module {
        self.b.close_effect_phis();
        self.b.m.verify().unwrap();
        self.b.m
    }
}

/// What row `row` holds before a run.
fn given(row: u32, lane: u32) -> u32 {
    (row * 1000 + lane).wrapping_mul(0x9E37_79B1)
}

/// The rows `t` leaves with and without its skip branches, which have to be the same and `want`, and what the search did.
fn both(name: &str, t: Module, want: impl Fn(u32) -> Vec<u32>) -> (Module, Report) {
    let (made, report) = enclose::run(clone_module(&t));
    made.verify().unwrap_or_else(|e| panic!("{name}: {e:?}"));
    let rows = t.lds_bytes / (4 * LANES);
    let before: Vec<u32> = (0..rows).flat_map(|r| (0..LANES).map(move |l| given(r, l))).collect();
    let mut after = before.clone();
    for lane in 0..LANES {
        let outputs = want(lane);
        let first = rows - outputs.len() as u32;
        for (r, x) in (first..).zip(outputs) {
            after[(r * LANES + lane) as usize] = x;
        }
    }
    for (form, m) in [("single tests", t), ("skip branches", clone_module(&made))] {
        let plan = WavePlan::lower_threads_observed(m, thread_options(), 0, &mut ()).unwrap_or_else(|e| panic!("{name}, {form}: {e:?}"));
        encode_and_validate(&plan, name);
        for seed in 0..6 {
            let Ran { lds, races, .. } = run_workgroup(plan.host(), seed, &before, &BTreeMap::new());
            assert_eq!(races, 0, "{name}, {form}");
            assert_eq!(lds, after, "{name}, {form}, seed {seed}");
        }
    }
    (made, report)
}

fn branches(r: &Report) -> usize {
    r.tried.iter().filter(|t| t.done.is_ok()).count()
}

/// Accesses that still ask for a bit of their own.
fn tested(m: &Module) -> usize {
    let everyone = m.blocks[m.entry.0].exec;
    m.blocks.iter().flat_map(|b| &b.instructions).filter(|v| matches!(&m.values[v.index()].op, Op::Mem(a) if a.lanes != everyone)).count()
}

fn unchanged(name: &str, t: Module, want: impl Fn(u32) -> Vec<u32>) -> Report {
    let (made, report) = both(name, clone_module(&t), want);
    assert_eq!((made.blocks, made.values, made.regions), (t.blocks, t.values, t.regions), "{name}");
    report
}

#[test]
fn accesses_that_wait_for_one_bit_share_one_branch() {
    let mut k = Kit::new(4);
    let bit = k.bit;
    let (x, y) = (k.read(0, 0, Some(bit)), k.read(0, 1, Some(bit)));
    let three = k.k(0, 3);
    let more = k.int(0, IntOp::Mul, k.lane, three);
    let sum = k.add(0, x, y);
    let sum = k.add(0, sum, more);
    k.write(0, 2, sum, Some(bit));
    // Every thread wants this one, so it has to be computed in front.
    k.write(0, 3, more, None);
    let want = |l: u32| vec![if l < COUNT { given(0, l).wrapping_add(given(1, l)).wrapping_add(l * 3) } else { given(2, l) }, l * 3];
    let (made, report) = both("one branch", k.done(), want);
    assert_eq!((branches(&report), tested(&made)), (1, 0), "{:?}", report.lines());
    assert!(matches!(report.tried[0].done, Ok((0, moved)) if moved > 0), "{:?}", report.lines());
}

/// `x = lds[lane] for the bit; p = odd(lane) ? x + 7 : lane; y = lds[128 + lane] for the bit; lds[256 + lane] = y for the bit`, and `p` stored for `reader`.
fn meets_inside(reader: impl FnOnce(&Kit) -> Option<ValueId>) -> Module {
    let mut k = Kit::new(4);
    let bit = k.bit;
    let x = k.read(0, 0, Some(bit));
    let odd = k.odd(0, k.lane);
    let (arm, join) = (k.block(), k.block());
    k.b.branch(0, odd, arm, join);
    let seven = k.k(arm, 7);
    let more = k.add(arm, x, seven);
    k.b.jump(arm, join);
    let p = k.b.phi(join, Ty::U32);
    k.b.set_phi(p, vec![(edge_id(arm, 0), more), (edge_id(0, 1), k.lane)]);
    let y = k.read(join, 1, Some(bit));
    k.write(join, 2, y, Some(bit));
    let reader = reader(&k);
    k.write(join, 3, p, reader);
    k.done()
}

fn met(l: u32) -> u32 {
    let x = if l < COUNT { given(0, l) } else { 0 };
    if l % 2 == 1 { x.wrapping_add(7) } else { l }
}

#[test]
fn a_value_a_skipping_thread_reads_keeps_the_stretch_from_growing_around_it() {
    let copied = |l: u32| if l < COUNT { given(1, l) } else { given(2, l) };
    let (made, report) = both("read by all", meets_inside(|_| None), |l| vec![copied(l), met(l)]);
    let Some(Err(Kept::Read(_))) = report.tried.first().map(|t| t.done) else { panic!("{:?}", report.lines()) };
    // The two accesses behind the meeting still share a branch; the load in front of it stays on its own.
    assert_eq!((branches(&report), tested(&made)), (1, 1), "{:?}", report.lines());

    let (made, report) = both("read with the bit", meets_inside(|k| Some(k.bit)), |l| vec![copied(l), if l < COUNT { met(l) } else { given(3, l) }]);
    assert_eq!((branches(&report), tested(&made)), (1, 0), "{:?}", report.lines());
}

#[test]
fn what_every_thread_reads_of_a_load_leaves_no_branch() {
    let mut k = Kit::new(3);
    let bit = k.bit;
    let (x, y) = (k.read(0, 0, Some(bit)), k.read(0, 1, Some(bit)));
    let sum = k.add(0, x, y);
    let sum = k.add(0, sum, k.lane);
    k.write(0, 2, sum, None);
    let report = unchanged("sum of loads", k.done(), |l| vec![if l < COUNT { given(0, l).wrapping_add(given(1, l)) } else { 0 }.wrapping_add(l)]);
    assert!(!report.tried.is_empty() && branches(&report) == 0, "{:?}", report.lines());
}

#[test]
fn a_barrier_ends_a_stretch() {
    let mut k = Kit::new(4);
    let bit = k.bit;
    let (x, y) = (k.read(0, 0, Some(bit)), k.read(0, 1, Some(bit)));
    let sum = k.add(0, x, y);
    k.write(0, 2, sum, Some(bit));
    k.effect(0, None, barrier);
    let (one, wrap) = (k.k(0, 1), k.k(0, LANES - 1));
    let next = k.add(0, k.lane, one);
    let next = k.int(0, IntOp::And, next, wrap);
    let theirs = k.read_of(0, 2, next, Some(bit));
    let z = k.add(0, theirs, sum);
    k.write(0, 3, z, Some(bit));
    let sum = |l: u32| given(0, l).wrapping_add(given(1, l));
    let row = move |l: u32| if l < COUNT { sum(l) } else { given(2, l) };
    let want = move |l: u32| vec![row(l), if l < COUNT { row((l + 1) % LANES).wrapping_add(sum(l)) } else { given(3, l) }];
    let (made, report) = both("barrier", k.done(), want);
    assert_eq!((branches(&report), tested(&made)), (2, 0), "{:?}", report.lines());
}

#[test]
fn a_stronger_bit_gets_a_branch_inside() {
    let mut k = Kit::new(6);
    let bit = k.bit;
    let odd = k.odd(0, k.lane);
    let no = k.b.value(0, Ty::BOOL, Op::Bits(0));
    let strong = k.select(0, bit, odd, no);
    let x = k.read(0, 0, Some(bit));
    let y = k.read(0, 1, Some(strong));
    let z = k.read(0, 2, Some(strong));
    let sum = k.add(0, y, z);
    k.write(0, 4, sum, Some(strong));
    let w = k.add(0, x, k.lane);
    k.write(0, 5, w, Some(bit));
    let want = |l: u32| {
        let inner = if l < COUNT && l % 2 == 1 { given(1, l).wrapping_add(given(2, l)) } else { given(4, l) };
        vec![inner, if l < COUNT { given(0, l).wrapping_add(l) } else { given(5, l) }]
    };
    let (made, report) = both("nested", k.done(), want);
    assert_eq!((branches(&report), tested(&made)), (2, 0), "{:?}", report.lines());
}

/// `for pass in 0..4 { body }` between block 0 and the last block returned; `body` gets the latch, the pass and what it carries and gives the next.
fn loop_of_four(k: &mut Kit, first: ValueId, body: impl FnOnce(&mut Kit, usize, ValueId, ValueId) -> ValueId) -> (usize, ValueId) {
    let (zero, one, four) = (k.k(0, 0), k.k(0, 1), k.k(0, 4));
    let [head, test, latch, brk, exit] = [(); 5].map(|()| k.block());
    k.b.jump(0, head);
    let (pass, carried) = (k.b.phi(head, Ty::U32), k.b.phi(head, Ty::U32));
    k.b.jump(head, test);
    let going = k.b.value(test, Ty::BOOL, cmp_lt(pass, four));
    k.b.branch(test, going, latch, brk);
    let new = body(k, latch, pass, carried);
    let next = k.add(latch, pass, one);
    let edge = |to| Edge { to: BlockId(to), exec: ExecMask(ValueId(0)) };
    k.b.m.blocks[latch].terminator = Terminator::Continue(edge(head));
    k.b.m.blocks[brk].terminator = Terminator::Break(edge(exit));
    k.b.set_phi(pass, vec![(edge_id(0, 0), zero), (edge_id(latch, 0), next)]);
    k.b.set_phi(carried, vec![(edge_id(0, 0), first), (edge_id(latch, 0), new)]);
    (exit, carried)
}

#[test]
fn a_loop_goes_behind_the_branch_as_a_whole() {
    let mut k = Kit::new(3);
    let bit = k.bit;
    let first = k.read(0, 0, Some(bit));
    let (exit, sum) = loop_of_four(&mut k, first, |k, at, pass, sum| {
        let wrap = k.k(at, LANES - 1);
        let from = k.add(at, k.lane, pass);
        let from = k.int(at, IntOp::And, from, wrap);
        let x = k.read_of(at, 1, from, Some(bit));
        k.add(at, sum, x)
    });
    k.write(exit, 2, sum, Some(bit));
    let want = |l: u32| vec![if l < COUNT { (0..4).fold(given(0, l), |s, p| s.wrapping_add(given(1, (l + p) % LANES))) } else { given(2, l) }];
    let (made, report) = both("loop inside", k.done(), want);
    assert_eq!((branches(&report), tested(&made)), (1, 0), "{:?}", report.lines());
}

#[test]
fn a_branch_in_a_latch_leaves_the_skipping_thread_what_it_had() {
    let mut k = Kit::new(3);
    let lane = k.lane;
    let (exit, sum) = loop_of_four(&mut k, lane, |k, at, pass, sum| {
        let turn = k.add(at, k.lane, pass);
        let mine = k.odd(at, turn);
        let (x, y) = (k.read(at, 0, Some(mine)), k.read_of(at, 1, k.lane, Some(mine)));
        let added = k.add(at, x, y);
        let added = k.add(at, added, sum);
        let added = k.int(at, IntOp::Xor, added, pass);
        k.select(at, mine, added, sum)
    });
    k.write(exit, 2, sum, None);
    let want = |l: u32| vec![(0..4).filter(|p| (l + p) % 2 == 1).fold(l, |s, p| given(0, l).wrapping_add(given(1, l)).wrapping_add(s) ^ p)];
    let (made, report) = both("latch", k.done(), want);
    assert_eq!((branches(&report), tested(&made)), (1, 0), "{:?}", report.lines());
    assert!(matches!(report.tried[0].done, Ok((0, _))), "the old sum is no guess: {:?}", report.lines());
}
