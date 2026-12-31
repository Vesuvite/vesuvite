//! For each rule one module the prover accepts and one it refuses; the referee has to clear the first and fault the second, forced through.
mod group;
mod loops;
mod memory;
mod votes;

use super::referee::{Report, judge};
use super::*;
use crate::HwStage;
use crate::v2::ir::*;
use crate::v2::wave::build::{Build, args, cmp_eq, lds_load, lds_store};

const SEEDS: std::ops::RangeInclusive<u64> = 1..=48;

fn mode() -> FpMode {
    FpMode {
        precision: Precision::Single,
        rounding: Rounding::NearestEven,
        nan: NanPolicy::PreservePayload,
        flush_input: true,
        flush_output: true,
        absolute: [false; 3],
        negate: [false; 3],
        negate_hi: [false; 3],
        scale: Scale::One,
        clamp: false,
        legacy: false,
        ieee: true,
        dx10_clamp: true,
    }
}

/// A module under construction. Block 0 holds the constants and each lane's number.
struct Kit {
    b: Build,
    lane: ValueId,
    all: ValueId,
}

impl Kit {
    fn new(size: u32) -> Self {
        Self::of(HwStage::Cs, size)
    }

    fn of(stage: HwStage, size: u32) -> Self {
        let mut b = Build::new(stage, Width::W64, Some([size, 1, 1]));
        b.m.lds_bytes = 4096;
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        Self { b, lane, all: ValueId(0) }
    }

    fn k(&mut self, x: u32) -> ValueId {
        self.b.value(0, Ty::U32, Op::Bits(u64::from(x)))
    }

    fn int(&mut self, at: usize, op: IntOp, a: &[ValueId]) -> ValueId {
        self.b.value(at, Ty::U32, Op::Int(op, args(a)))
    }

    fn add(&mut self, at: usize, x: ValueId, y: ValueId) -> ValueId {
        self.int(at, IntOp::Add, &[x, y])
    }

    /// A float nobody can predict made of `x`; the same for the same `x`.
    fn float(&mut self, at: usize, x: ValueId) -> ValueId {
        let f = self.b.value(at, Ty::F32, Op::Cvt(CvtOp::FromInt { signed: false }, args(&[x]), mode()));
        self.b.value(at, Ty::F32, Op::Fp(FpOp::Sqrt, args(&[f]), mode()))
    }

    fn noise(&mut self, at: usize, x: ValueId) -> ValueId {
        let f = self.float(at, x);
        self.b.value(at, Ty::U32, Op::Bitcast(f))
    }

    /// A yes or no nobody can predict made of `x`.
    fn chance(&mut self, at: usize, x: ValueId) -> ValueId {
        let f = self.float(at, x);
        self.b.value(at, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), args(&[f, f]), mode()))
    }

    fn mask(&mut self, at: usize, op: MaskOp, a: &[ValueId]) -> ValueId {
        self.b.value(at, Ty::Mask, Op::Mask(op, args(a)))
    }

    /// The lanes for which `chance(x)` is yes.
    fn some_lanes(&mut self, at: usize, x: ValueId) -> ValueId {
        let c = self.chance(at, x);
        self.mask(at, MaskOp::Ballot, &[c])
    }

    fn any(&mut self, at: usize, mask: ValueId) -> ValueId {
        self.b.value(at, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask])))
    }

    /// `yes` for the lanes in `mask`, `no` for the others.
    fn pick(&mut self, at: usize, mask: ValueId, yes: ValueId, no: ValueId) -> ValueId {
        let condition = self.b.value(at, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask])));
        let ty = self.b.m.values[yes.index()].ty;
        self.b.value(at, ty, Op::Select { condition, yes, no })
    }

    fn block(&mut self) -> usize {
        let b = self.b.block();
        self.b.effect_phi(b);
        b
    }

    /// `if condition { arm }`, both sides meeting in the second block returned.
    fn arm(&mut self, at: usize, condition: ValueId) -> (usize, usize) {
        let (arm, join) = (self.block(), self.block());
        self.b.branch(at, condition, arm, join);
        self.b.jump(arm, join);
        (arm, join)
    }

    /// Where the two sides of `arm` meet: `inside` from the arm, `skip` past it.
    fn meet(&mut self, head: usize, arm: usize, join: usize, inside: ValueId, skip: ValueId) -> ValueId {
        let ty = self.b.m.values[inside.index()].ty;
        let phi = self.b.phi(join, ty);
        self.b.set_phi(phi, vec![(crate::v2::wave::build::edge_id(head, 1), skip), (crate::v2::wave::build::edge_id(arm, 0), inside)]);
        phi
    }

    fn lanes(&mut self, effect: ValueId, lanes: ValueId) {
        match &mut self.b.m.values[effect.index()].op {
            Op::Mem(a) => a.lanes = ExecMask(lanes),
            Op::Io(a) => a.lanes = ExecMask(lanes),
            _ => panic!("no effect"),
        }
    }

    /// Each lane in `lanes` stores `data` to a word of its own in row `row`.
    fn keep(&mut self, at: usize, row: u32, data: ValueId, lanes: ValueId) -> ValueId {
        let (four, base) = (self.k(4), self.k(row * 1024));
        let own = self.int(at, IntOp::Mul, &[self.lane, four]);
        let address = self.add(at, own, base);
        self.write(at, address, data, lanes)
    }

    fn write(&mut self, at: usize, address: ValueId, data: ValueId, lanes: ValueId) -> ValueId {
        let id = self.b.effect(at, |after| lds_store(after, address, data));
        self.lanes(id, lanes);
        id
    }

    fn read(&mut self, at: usize, address: ValueId, lanes: ValueId) -> ValueId {
        let id = self.b.effect(at, |after| lds_load(after, address));
        self.lanes(id, lanes);
        self.b.value(at, Ty::U32, Op::Loaded(EffectId(id)))
    }

    fn exec(&mut self, block: usize, mask: ValueId) {
        self.b.m.blocks[block].exec = ExecMask(mask);
    }

    fn done(mut self) -> Module {
        // Constants made late still belong to the front of the entry.
        let m = &mut self.b.m;
        let (mut front, rest): (Vec<_>, Vec<_>) = m.blocks[0].instructions.iter().copied().partition(|v| matches!(m.values[v.index()].op, Op::EntryExec | Op::EntryEffect | Op::Bits(_)));
        front.extend(rest);
        m.blocks[0].instructions = front;
        self.b.close_effect_phis();
        self.b.m.verify().unwrap();
        self.b.m
    }
}

/// The thread form of `m`, which the referee finds to do what `m` does.
fn accepted(m: &Module) -> (Module, Report) {
    let t = of(m, FloatContract::NvObservation).unwrap_or_else(|why| panic!("refused: {why:?}"));
    t.verify().unwrap();
    let r = judge(m, &t, SEEDS).unwrap();
    assert!(r.clean() && r.unfinished.is_empty() && r.effects > 0, "{r:#?}");
    (t, r)
}

/// The same for a module that asks its lanes something: threads of one wave went both ways.
fn accepted_apart(m: &Module) -> Module {
    let (t, r) = accepted(m);
    assert!(!r.branches.is_empty() && r.untried() == 0, "a branch never parts its lanes: {r:?}");
    t
}

/// The thread form as it stands before anything is held against it.
fn forced(m: &Module) -> Module {
    let mut m = m.clone();
    let idle = output_counts::for_everyone(&mut m);
    output_counts::drop_effects(&mut m, &idle).unwrap();
    attempt(m, FloatContract::NvObservation).t
}

fn refusals(m: &Module) -> Vec<Reason> {
    of(m, FloatContract::NvObservation).expect_err("the prover accepts it").iter().map(|r| r.reason).collect()
}

/// `m` is refused for `reason`, and rightly: forced through, some seed shows a difference of one of the kinds `seen`.
fn refused(m: &Module, reason: Reason, seen: &[&str]) {
    let why = refusals(m);
    assert!(why.contains(&reason), "refused for {why:?}");
    let r = judge(m, &forced(m), SEEDS).unwrap();
    assert!(r.differences.iter().any(|(_, o)| seen.contains(&o.what)), "the referee sees nothing of it: {r:#?}");
}
