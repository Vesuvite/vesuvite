mod memory;

use super::super::testkit::*;
use crate::v2::cfg::Terminator;
use crate::v2::ir::*;

fn use_all(b: &mut Build, block: usize, values: &[ValueId], tail: Option<ValueId>) {
    let mut acc = values[0];
    for &v in &values[1..] {
        acc = b.add(block, Ty::U32, Op::Int(IntOp::Or, Args::new(&[acc, v])));
    }
    let zero = b.bits(block, Ty::U32, 0);
    let k = b.add(
        block,
        Ty::BOOL,
        Op::Int(
            IntOp::Cmp {
                op: CmpOp::Lt,
                signed: false,
            },
            Args::new(&[acc, zero]),
        ),
    );
    let (p, q) = (b.block(), b.block());
    b.term(
        block,
        Terminator::If {
            condition: k,
            yes: edge(p),
            no: edge(q),
        },
    );
    if let Some(tail) = tail {
        b.add(p, Ty::Effect, Op::Phi(vec![(from(block, 0), tail)]));
        b.add(q, Ty::Effect, Op::Phi(vec![(from(block, 1), tail)]));
    }
}

#[test]
fn gvn_merges_pure_duplicates_across_dominance() {
    let mut b = Build::new(Width::W32);
    let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let s1 = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, y])));
    let next = b.block();
    b.term(0, Terminator::Jump(edge(next)));
    let s2 = b.add(next, Ty::U32, Op::Int(IntOp::Add, Args::new(&[y, x])));
    let x2 = b.add(next, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let s3 = b.add(next, Ty::U32, Op::Int(IntOp::Mul, Args::new(&[x2, s2])));
    let s4 = b.add(next, Ty::U32, Op::Int(IntOp::Mul, Args::new(&[s1, x])));
    use_all(&mut b, next, &[s1, s3, s4], None);
    b.run(false);
    assert_eq!(b.count(|op| matches!(op, Op::Int(IntOp::Add, _))), 1);
    assert_eq!(b.count(|op| matches!(op, Op::Int(IntOp::Mul, _))), 1);
    assert_eq!(b.count(|op| matches!(op, Op::Input(Input::UserSgpr(0)))), 1);
}

#[test]
fn gvn_never_merges_volatile_derivative_or_different_fp_modes() {
    let mut b = Build::new(Width::W32);
    let mut effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let x = b.add(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let rtz = FpMode {
        rounding: Rounding::Zero,
        ..mode()
    };
    let a1 = b.add(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, x]), mode()));
    let a2 = b.add(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, x]), rtz));
    let ftz = FpMode {
        flush_input: true,
        ..mode()
    };
    let a3 = b.add(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, x]), ftz));
    let quad = LaneOp::Dpp {
        ctrl: DppCtrl::Quad(QuadPerm([1, 0, 3, 2])),
        row_mask: 0xF,
        bank_mask: 0xF,
        bound_ctrl: false,
        fetch_inactive: false,
    };
    let d1 = b.add(0, Ty::F32, Op::Lane(quad, Args::new(&[x, x])));
    let d2 = b.add(0, Ty::F32, Op::Lane(quad, Args::new(&[x, x])));
    let r1 = b.add(0, Ty::F32, Op::Lane(LaneOp::ReadFirst, Args::new(&[x])));
    let r2 = b.add(0, Ty::F32, Op::Lane(LaneOp::ReadFirst, Args::new(&[x])));
    let sampler = |after| {
        let mut s = access(
            MemOp::Image(ImageOp::Sample {
                kind: SampleKind::Plain,
                lod: LodMode::Implicit,
                clamp: false,
            }),
            MemSpace::Image,
            after,
            EXEC,
        );
        s.address = Address::Image {
            coords: vec![x, x],
            offset: None,
            bias: None,
            compare: None,
            lod: None,
            gradients: vec![],
        };
        s.result = Some(Ty::F32);
        s
    };
    let mut samples = Vec::new();
    for _ in 0..2 {
        effect = b.add(0, Ty::Effect, Op::Mem(Box::new(sampler(effect))));
        samples.push(b.add(0, Ty::F32, Op::Loaded(EffectId(effect))));
    }
    for _ in 0..2 {
        let mut st = access(MemOp::Store, MemSpace::Global, effect, EXEC);
        st.address = Address::Pointer {
            address: x,
            offset: None,
            constant: 0,
        };
        st.data = Args::new(&[x]);
        effect = b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
    }
    let all = [a1, a2, a3, d1, d2, r1, r2, samples[0], samples[1]];
    let mut casts = Vec::new();
    for v in all {
        casts.push(b.add(0, Ty::U32, Op::Bitcast(v)));
    }
    use_all(&mut b, 0, &casts, Some(effect));
    b.run(false);
    assert_eq!(b.count(|op| matches!(op, Op::Fp(FpOp::Add, ..))), 3);
    assert_eq!(
        b.count(|op| matches!(op, Op::Lane(LaneOp::Dpp { .. }, _))),
        2
    );
    assert_eq!(
        b.count(|op| matches!(op, Op::Lane(LaneOp::ReadFirst, _))),
        2
    );
    assert_eq!(
        b.count(|op| matches!(op, Op::Mem(a) if matches!(a.op, MemOp::Image(_)))),
        2
    );
    assert_eq!(
        b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Store)),
        2
    );
}

#[test]
fn gvn_merges_loads_only_on_the_same_memory_version() {
    let mut b = Build::new(Width::W32);
    let mut effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let addr = b.add(0, Ty::U64, Op::Input(Input::UserSgpr(0)));
    let load = |after| {
        let mut l = access(MemOp::Load, MemSpace::Global, after, EXEC);
        l.address = Address::Pointer {
            address: addr,
            offset: None,
            constant: 0,
        };
        l.result = Some(Ty::U32);
        l
    };
    let mut values = Vec::new();
    for i in 0..4 {
        if i == 2 {
            let mut st = access(MemOp::Store, MemSpace::Global, effect, EXEC);
            st.address = Address::Pointer {
                address: addr,
                offset: None,
                constant: 0,
            };
            st.data = Args::new(&[values[0]]);
            effect = b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
        }
        effect = b.add(0, Ty::Effect, Op::Mem(Box::new(load(effect))));
        if i != 3 {
            values.push(b.add(0, Ty::U32, Op::Loaded(EffectId(effect))));
        }
    }
    let tail = b.add(0, Ty::U32, Op::Loaded(EffectId(effect)));
    values.push(tail);
    use_all(&mut b, 0, &values, Some(effect));
    b.run(false);
    let loads = b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load));
    assert_eq!(loads, 2, "one load per memory version");
    assert_eq!(b.count(|op| matches!(op, Op::Loaded(_))), 2);
}

fn compose(b: &mut Build, block: usize, parts: &[ValueId]) -> ValueId {
    b.add(block, Ty::V(Scalar::U32, parts.len() as u8), Op::Compose(parts.to_vec()))
}

/// The value each `Extract` reader reads after GVN rewrote its operand.
fn extracted(b: &Build, readers: &[ValueId]) -> Vec<ValueId> {
    readers
        .iter()
        .map(|&r| match b.op(r) {
            Op::Extract { value, .. } => *value,
            op => panic!("{op:?}"),
        })
        .collect()
}

#[test]
fn gvn_merges_spilled_operand_lists_only_when_every_operand_matches() {
    let mut b = Build::new(Width::W32);
    let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let parts: Vec<ValueId> = (0..11).map(|k| if k % 3 == 0 { y } else { x }).collect();
    let mut late = parts.clone();
    late[10] = y;
    let c1 = compose(&mut b, 0, &parts);
    let next = b.block();
    b.term(0, Terminator::Jump(edge(next)));
    let cs = [c1, compose(&mut b, next, &parts), compose(&mut b, next, &late), compose(&mut b, next, &late)];
    let readers = cs.map(|c| b.add(next, Ty::U32, Op::Extract { value: c, index: 10 }));
    let tree = super::Tree::of(&b.m);
    assert!(super::run(&mut b.m, &tree).expect("gvn"));
    assert_eq!(extracted(&b, &readers), vec![c1, c1, cs[2], cs[2]]);
}

#[test]
fn gvn_never_reuses_a_value_from_a_sibling_branch() {
    let mut b = Build::new(Width::W32);
    let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let c = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[x, y])));
    let (p, q, join) = (b.block(), b.block(), b.block());
    b.term(0, Terminator::If { condition: c, yes: edge(p), no: edge(q) });
    b.term(p, Terminator::Jump(edge(join)));
    b.term(q, Terminator::Jump(edge(join)));
    let mul = |b: &mut Build, at| b.add(at, Ty::U32, Op::Int(IntOp::Mul, Args::new(&[x, y])));
    let (m1, m1b, m2, m3) = (mul(&mut b, p), mul(&mut b, p), mul(&mut b, q), mul(&mut b, join));
    let readers = [m1, m1b, m2, m3].map(|v| {
        let pair = compose(&mut b, join, &[v, v]);
        b.add(join, Ty::U32, Op::Extract { value: pair, index: 0 })
    });
    let tree = super::Tree::of(&b.m);
    super::run(&mut b.m, &tree).expect("gvn");
    let operand = |v: ValueId| match b.op(v) {
        Op::Compose(p) => p[0],
        op => panic!("{op:?}"),
    };
    let pairs: Vec<ValueId> = extracted(&b, &readers);
    assert_eq!(pairs.iter().map(|&p| operand(p)).collect::<Vec<_>>(), vec![m1, m1, m2, m3]);
}

#[test]
fn gvn_forwards_each_phi_to_its_earliest_twin_in_block_order() {
    let mut b = Build::new(Width::W32);
    let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let c = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[x, y])));
    let (p, join) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: c, yes: edge(p), no: edge(join) });
    b.term(p, Terminator::Jump(edge(join)));
    let phi = |b: &mut Build, ty, a, z| b.add(join, ty, Op::Phi(vec![(from(0, 1), a), (from(p, 0), z)]));
    let swapped = |b: &mut Build, a, z| b.add(join, Ty::U32, Op::Phi(vec![(from(p, 0), z), (from(0, 1), a)]));
    let p0 = phi(&mut b, Ty::U32, x, y);
    let p1 = phi(&mut b, Ty::U32, y, x);
    let p2 = phi(&mut b, Ty::F32, x, y);
    let p3 = swapped(&mut b, y, x);
    let p4 = phi(&mut b, Ty::U32, x, y);
    let p5 = phi(&mut b, Ty::F32, x, y);
    let p6 = phi(&mut b, Ty::U32, y, y);
    let all = [p0, p1, p2, p3, p4, p5, p6];
    let pair = |b: &mut Build, v: ValueId| {
        let ty = b.m.values[v.index()].ty;
        b.add(join, ty, Op::Bitcast(v))
    };
    let casts = all.map(|v| pair(&mut b, v));
    let tree = super::Tree::of(&b.m);
    super::run(&mut b.m, &tree).expect("gvn");
    let read: Vec<ValueId> = casts
        .iter()
        .map(|&k| match b.op(k) {
            Op::Bitcast(v) => *v,
            op => panic!("{op:?}"),
        })
        .collect();
    assert_eq!(read, vec![p0, p1, p2, p1, p0, p2, p6]);
}

/// An effect chain threaded through blocks: each block starts with an effect phi over its predecessors' tails.
struct Chain {
    b: Build,
    tail: Vec<Option<ValueId>>,
}

/// What a chain step does.
#[derive(Clone, Copy)]
enum Step {
    /// Load dword 0 through the descriptor, under `lanes`, in `space`.
    Load(ValueId, ValueId, MemSpace),
    /// Write through the descriptor.
    Write(Write, ValueId),
}

#[derive(Clone, Copy, Debug)]
enum Write {
    Store,
    Atomic,
    Image,
}

impl Chain {
    fn new(guest: Width) -> Self {
        let mut b = Build::new(guest);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        Self { b, tail: vec![Some(e0)] }
    }

    /// A new block entered from `preds` (`(block, successor)`), whose effect phi reads each tail.
    fn block(&mut self, preds: &[(usize, usize)]) -> usize {
        let at = self.b.block();
        self.tail.resize(at + 1, None);
        let arms = preds.iter().map(|&(p, s)| (from(p, s), self.tail[p].expect("pred tail"))).collect();
        self.tail[at] = Some(self.b.add(at, Ty::Effect, Op::Phi(arms)));
        at
    }

    fn step(&mut self, at: usize, step: Step) -> Option<ValueId> {
        let after = self.tail[at].expect("tail");
        let word = |a: &mut MemAccess| a.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
        let (access, result) = match step {
            Step::Load(d, lanes, space) => {
                let mut a = access(MemOp::Load, space, after, lanes);
                a.descriptor = (space != MemSpace::CodeConst).then_some(d);
                a.result = Some(Ty::U32);
                word(&mut a);
                (a, true)
            }
            Step::Write(kind, d) => {
                let data = self.b.bits(at, Ty::U32, 7);
                let op = match kind {
                    Write::Store => MemOp::Store,
                    Write::Atomic => MemOp::Atomic { op: AtomicOp::Add, returns: false },
                    Write::Image => MemOp::Image(ImageOp::Store { mip: false }),
                };
                let space = if matches!(kind, Write::Image) { MemSpace::Image } else { MemSpace::Buffer };
                let mut a = access(op, space, after, EXEC);
                a.descriptor = Some(d);
                a.data = Args::new(&[data]);
                match kind {
                    Write::Image => {
                        a.address = Address::Image { coords: vec![data, data], offset: None, bias: None, compare: None, lod: None, gradients: vec![] };
                        a.dmask = 1;
                    }
                    _ => word(&mut a),
                }
                (a, false)
            }
        };
        let e = self.b.add(at, Ty::Effect, Op::Mem(Box::new(access)));
        self.tail[at] = Some(e);
        result.then(|| self.b.add(at, Ty::U32, Op::Loaded(EffectId(e))))
    }

    fn load(&mut self, at: usize, d: ValueId) -> ValueId {
        self.step(at, Step::Load(d, EXEC, MemSpace::Buffer)).expect("loaded")
    }

    /// A uniform `Bool` from user data.
    fn flag(&mut self) -> ValueId {
        let u = self.b.add(0, Ty::U32, Op::Input(Input::UserSgpr(3)));
        let zero = self.b.bits(0, Ty::U32, 0);
        self.b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[u, zero])))
    }

    /// Stores the OR of `read` to a fresh pointer in `at` (so DCE keeps every read), then optimizes.
    fn run(mut self, at: usize, read: &[ValueId]) -> Build {
        let mut acc = read[0];
        for &v in &read[1..] {
            acc = self.b.add(at, Ty::U32, Op::Int(IntOp::Or, Args::new(&[acc, v])));
        }
        let pointer = self.b.add(at, Ty::U64, Op::Input(Input::UserSgpr(4)));
        let mut sink = access(MemOp::Store, MemSpace::Global, self.tail[at].expect("tail"), EXEC);
        sink.address = Address::Pointer { address: pointer, offset: None, constant: 0 };
        sink.data = Args::new(&[acc]);
        self.b.add(at, Ty::Effect, Op::Mem(Box::new(sink)));
        self.b.run(false);
        self.b
    }

    /// The effect phi `block` starts with.
    fn tail_phi(&self, block: usize) -> ValueId {
        self.b.m.blocks[block].instructions[0]
    }
}

fn root(b: &mut Build, slot: u8, kind: DescKind) -> ValueId {
    b.add(0, Ty::Desc(kind), Op::Descriptor(ResourceProvenance::Root { slot, kind: crate::ResourceType::Uav }))
}

fn image(b: &mut Build) -> ValueId {
    let shape = ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false };
    root(b, 2, DescKind::Image(shape))
}

/// `0: x = load d0; <write through an aliasing view>; -> 1: y = load d0`: the second load must stay.
#[test]
fn a_load_never_merges_past_a_write_through_any_other_descriptor() {
    for guest in [Width::W32, Width::W64] {
        for kind in [Write::Store, Write::Atomic, Write::Image] {
            let mut c = Chain::new(guest);
            // Two root descriptors the guest may point at one allocation.
            let d0 = root(&mut c.b, 0, DescKind::Buffer);
            let d1 = root(&mut c.b, 1, DescKind::Buffer);
            let img = image(&mut c.b);
            let x = c.load(0, d0);
            c.step(0, Step::Write(kind, if matches!(kind, Write::Image) { img } else { d1 }));
            c.b.term(0, Terminator::Jump(edge(1)));
            let next = c.block(&[(0, 0)]);
            let y = c.load(next, d0);
            let b = c.run(next, &[x, y]);
            assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "{guest:?} {kind:?}");
        }
    }
}

/// The same shape with no write between: the dominated load merges into the first across blocks.
#[test]
fn a_load_merges_across_blocks_on_one_memory_version() {
    for guest in [Width::W32, Width::W64] {
        let mut c = Chain::new(guest);
        let d0 = root(&mut c.b, 0, DescKind::Buffer);
        let x = c.load(0, d0);
        c.b.term(0, Terminator::Jump(edge(1)));
        let next = c.block(&[(0, 0)]);
        let d0b = root(&mut c.b, 0, DescKind::Buffer);
        c.b.m.blocks[0].instructions.retain(|&v| v != d0b);
        c.b.m.blocks[next].instructions.insert(1, d0b);
        let y = c.load(next, d0b);
        let b = c.run(next, &[x, y]);
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 1, "{guest:?}");
        assert_eq!(b.count(|op| matches!(op, Op::Descriptor(ResourceProvenance::Root { slot: 0, .. }))), 1);
    }
}

/// `0: x = load; if c -> 1 (store) else 2; 1, 2 -> 3: y = load`: the join sees the store; the sibling arm does not.
#[test]
fn a_write_on_one_arm_fences_the_join_but_not_the_other_arm() {
    for guest in [Width::W32, Width::W64] {
        let mut c = Chain::new(guest);
        let d0 = root(&mut c.b, 0, DescKind::Buffer);
        let d1 = root(&mut c.b, 1, DescKind::Buffer);
        let cond = c.flag();
        let x = c.load(0, d0);
        c.b.term(0, Terminator::If { condition: cond, yes: edge(1), no: edge(2) });
        let (yes, no) = (c.block(&[(0, 0)]), c.block(&[(0, 1)]));
        c.step(yes, Step::Write(Write::Store, d1));
        let z = c.load(no, d0);
        c.b.term(yes, Terminator::Jump(edge(3)));
        c.b.term(no, Terminator::Jump(edge(3)));
        let join = c.block(&[(yes, 0), (no, 0)]);
        let zj = c.b.add(join, Ty::U32, Op::Phi(vec![(from(yes, 0), x), (from(no, 0), z)]));
        let y = c.load(join, d0);
        let b = c.run(join, &[x, zj, y]);
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "{guest:?}: x+z merge, y stays");
    }
}

/// A load in a loop whose body writes keeps its own read; without the write it merges with the preheader's.
#[test]
fn a_write_anywhere_in_a_loop_fences_its_header() {
    for guest in [Width::W32, Width::W64] {
        for write in [true, false] {
            let mut c = Chain::new(guest);
            let d0 = root(&mut c.b, 0, DescKind::Buffer);
            let d1 = root(&mut c.b, 1, DescKind::Buffer);
            let cond = c.flag();
            let x = c.load(0, d0);
            c.b.term(0, Terminator::Jump(edge(1)));
            let header = c.block(&[(0, 0)]);
            let y = c.load(header, d0);
            c.b.term(header, Terminator::Jump(edge(2)));
            let body = c.block(&[(header, 0)]);
            if write {
                c.step(body, Step::Write(Write::Store, d1));
            }
            let exit_at = c.b.m.blocks.len();
            c.b.term(body, Terminator::If { condition: cond, yes: edge(header), no: edge(exit_at) });
            let (back, phi) = (c.tail[body].expect("tail"), c.tail_phi(header));
            if let Op::Phi(arms) = &mut c.b.m.values[phi.index()].op {
                arms.push((from(body, 0), back));
            }
            let exit = c.block(&[(body, 1)]);
            let b = c.run(exit, &[x, y]);
            let want = if write { 2 } else { 1 };
            assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), want, "{guest:?} write={write}");
        }
    }
}

/// Wave-level reads ignore lanes, so they merge under different EXEC; per-lane reads keep their lanes apart.
#[test]
fn only_wave_level_loads_merge_across_lane_masks() {
    for guest in [Width::W32, Width::W64] {
        for (space, want) in [(MemSpace::Scalar, 1), (MemSpace::Buffer, 2)] {
            let mut c = Chain::new(guest);
            let d0 = root(&mut c.b, 0, DescKind::Buffer);
            let flag = c.flag();
            let some = c.b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[flag])));
            let x = c.step(0, Step::Load(d0, EXEC, space)).expect("x");
            let y = c.step(0, Step::Load(d0, some, space)).expect("y");
            let b = c.run(0, &[x, y]);
            let n = b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load && a.space == space));
            assert_eq!(n, want, "{guest:?} {space:?}");
        }
    }
}

/// Descriptor tables and heaps are host-immutable: identical provenance+index deduplicate across writes.
#[test]
fn table_and_heap_descriptors_merge_across_writes() {
    for guest in [Width::W32, Width::W64] {
        for write in [false, true] {
            let mut c = Chain::new(guest);
            let d1 = root(&mut c.b, 1, DescKind::Buffer);
            let table_entry = |c: &mut Chain, at: usize| {
                let k = c.b.bits(at, Ty::U32, 3);
                let src = ResourceProvenance::Table { slot: 1, index: k, kind: crate::ResourceType::Srv, bounds: TableBounds::Header };
                c.b.add(at, Ty::Desc(DescKind::Buffer), Op::Descriptor(src))
            };
            let heap_entry = |c: &mut Chain, at: usize| {
                let k = c.b.bits(at, Ty::U32, 5);
                let src = ResourceProvenance::Heap { index: k, kind: crate::ResourceType::Srv };
                c.b.add(at, Ty::Desc(DescKind::Buffer), Op::Descriptor(src))
            };
            let t0 = table_entry(&mut c, 0);
            let h0 = heap_entry(&mut c, 0);
            let x = c.load(0, t0);
            let hx = c.load(0, h0);
            if write {
                c.step(0, Step::Write(Write::Store, d1));
            }
            c.b.term(0, Terminator::Jump(edge(1)));
            let next = c.block(&[(0, 0)]);
            let t1 = table_entry(&mut c, next);
            let h1 = heap_entry(&mut c, next);
            let y = c.load(next, t1);
            let hy = c.load(next, h1);
            let r = root(&mut c.b, 1, DescKind::Buffer);
            c.b.m.blocks[0].instructions.retain(|&v| v != r);
            c.b.m.blocks[next].instructions.push(r);
            let z = c.load(next, r);
            let b = c.run(next, &[x, hx, y, hy, z]);
            let tables = b.count(|op| matches!(op, Op::Descriptor(ResourceProvenance::Table { .. })));
            assert_eq!(tables, 1, "{guest:?} write={write}: table lookups are host-immutable");
            let heaps = b.count(|op| matches!(op, Op::Descriptor(ResourceProvenance::Heap { .. })));
            assert_eq!(heaps, 1, "{guest:?} write={write}: heap lookups are host-immutable");
            let roots = b.count(|op| matches!(op, Op::Descriptor(ResourceProvenance::Root { slot: 1, .. })));
            assert_eq!(roots, 1, "{guest:?} write={write}: a root descriptor is user data");
        }
    }
}

fn desc_root(b: &mut Build, at: usize, slot: u8, kind: crate::ResourceType, dk: DescKind) -> ValueId {
    b.add(at, Ty::Desc(dk), Op::Descriptor(ResourceProvenance::Root { slot, kind }))
}

fn desc_table(b: &mut Build, at: usize, slot: u8, idx: ValueId, kind: crate::ResourceType, dk: DescKind) -> ValueId {
    b.add(at, Ty::Desc(dk), Op::Descriptor(ResourceProvenance::Table { slot, index: idx, kind, bounds: TableBounds::Header }))
}

fn desc_heap(b: &mut Build, at: usize, idx: ValueId, kind: crate::ResourceType, dk: DescKind) -> ValueId {
    b.add(at, Ty::Desc(dk), Op::Descriptor(ResourceProvenance::Heap { index: idx, kind }))
}

fn buf_load(b: &mut Build, at: usize, effect: &mut ValueId, space: MemSpace, d: ValueId) -> ValueId {
    let mut a = access(MemOp::Load, space, *effect, EXEC);
    a.descriptor = Some(d);
    a.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
    a.result = Some(Ty::U32);
    *effect = b.add(at, Ty::Effect, Op::Mem(Box::new(a)));
    b.add(at, Ty::U32, Op::Loaded(EffectId(*effect)))
}

fn bda_load(b: &mut Build, at: usize, effect: &mut ValueId, space: MemSpace, addr: ValueId) -> ValueId {
    let mut a = access(MemOp::Load, space, *effect, EXEC);
    a.address = Address::Pointer { address: addr, offset: None, constant: 0 };
    a.result = Some(Ty::U32);
    *effect = b.add(at, Ty::Effect, Op::Mem(Box::new(a)));
    b.add(at, Ty::U32, Op::Loaded(EffectId(*effect)))
}

fn lds_store(b: &mut Build, at: usize, effect: &mut ValueId, addr: ValueId, val: ValueId) {
    let mut st = access(MemOp::Store, MemSpace::Lds, *effect, EXEC);
    st.address = Address::Lds { address: addr, offsets: [0, 0] };
    st.data = Args::new(&[val]);
    *effect = b.add(at, Ty::Effect, Op::Mem(Box::new(st)));
}

fn barrier(b: &mut Build, at: usize, effect: &mut ValueId) {
    *effect = b.add(at, Ty::Effect, Op::Io(Box::new(IoAccess {
        after: EffectId(*effect),
        op: IoOp::Barrier { scope: BarrierScope::Workgroup },
        lanes: ExecMask(EXEC),
        guard: None,
    })));
}

fn export_mrt(b: &mut Build, at: usize, effect: &mut ValueId, val: ValueId) {
    *effect = b.add(at, Ty::Effect, Op::Io(Box::new(IoAccess {
        after: EffectId(*effect),
        op: IoOp::Export {
            target: ExportTarget::Mrt(0),
            format: ExportFormat::Full32,
            data: vec![val],
            channels: 1,
            done: false,
            valid_mask: false,
            slot: None,
        },
        lanes: ExecMask(EXEC),
        guard: None,
    })));
}
