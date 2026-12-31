use super::super::testkit::*;
use crate::v2::cfg::Terminator;
use crate::v2::contracts::V2Error;
use crate::HwStage;
use crate::v2::ir::*;

mod basic_and_refused;
mod ballots_and_lanes;
mod skips;
mod stale_webs;
mod stale_loops;
mod algebra_and_masks;
mod guarded_and_discharged;
mod halves_and_covers;
mod uniform_and_bounds;
mod prune_and_diamonds;
mod nonempty_and_uniform_cache;
mod settle_and_reach_cache;
mod skip_budget;
mod load_stability;

const MERGED: &str = "merged-stage system VGPR";

fn optimize(b: &mut Build, optional: bool) -> Result<(), V2Error> {
    use crate::v2::contracts::IrPass;
    crate::v2::opt::Optimize { optional }.run(&mut b.m)
}

fn obligation(r: Result<(), V2Error>) -> &'static str {
    match r {
        Err(V2Error::Refused(r)) => r.obligation,
        other => panic!("{other:?}"),
    }
}

/// Export one `U32` as MRT 0 under `lanes`.
fn export_u32(b: &mut Build, block: usize, after: ValueId, x: ValueId, lanes: ValueId) {
    let f = b.add(block, Ty::F32, Op::Bitcast(x));
    let export = IoAccess {
        after: EffectId(after),
        op: IoOp::Export {
            target: ExportTarget::Mrt(0),
            format: ExportFormat::Full32,
            data: vec![f],
            channels: 1,
            done: true,
            valid_mask: true,
            slot: None,
        },
        lanes: ExecMask(lanes),
        guard: None,
    };
    b.add(block, Ty::Effect, Op::Io(Box::new(export)));
}

const WORDS: &str = "descriptor words used as data";

fn store(after: ValueId, data: ValueId, lanes: ValueId) -> Op {
    Op::Mem(Box::new(MemAccess { data: Args::new(&[data]), ..access(MemOp::Store, MemSpace::Global, after, lanes) }))
}

fn branches(b: &Build) -> usize {
    b.m.blocks.iter().filter(|blk| matches!(blk.terminator, Terminator::If { .. })).count()
}

/// `lo(Pc(0x48)) + id`, the low half of a code-constant address.
fn pc_address(b: &mut Build, id: ValueId) -> ValueId {
    let pc = b.add(0, Ty::U64, Op::Sys(SysValue::Pc(0x48)));
    let parts = b.add(0, Ty::V(Scalar::U32, 2), Op::Bitcast(pc));
    let lo = b.add(0, Ty::U32, Op::Extract { value: parts, index: 0 });
    b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[lo, id])))
}

/// Chain one `If` per condition and return the branching blocks in order.
fn branch_chain(b: &mut Build, conds: &[ValueId]) -> Vec<usize> {
    let mut at = 0;
    let mut out = Vec::new();
    for &c in conds {
        let (yes, no) = (b.block(), b.block());
        b.term(at, Terminator::If { condition: c, yes: edge(yes), no: edge(no) });
        out.push(at);
        at = yes;
    }
    out
}

fn condition(b: &Build, block: usize) -> ValueId {
    let Terminator::If { condition, .. } = b.m.blocks[block].terminator else {
        panic!("no branch")
    };
    condition
}

fn cmp(b: &mut Build, op: CmpOp, signed: bool, p: ValueId, q: ValueId) -> ValueId {
    b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op, signed }, Args::new(&[p, q])))
}

fn ballot(b: &mut Build, block: usize, c: ValueId) -> ValueId {
    b.add(block, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])))
}

fn unknown_bool(b: &mut Build, at: usize, sgpr: u8) -> ValueId {
    let u = b.add(at, Ty::U32, Op::Input(Input::UserSgpr(sgpr)));
    let zero = b.bits(at, Ty::U32, 0);
    b.add(at, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[u, zero])))
}

fn effect_phi(b: &mut Build, at: usize, arms: Vec<(crate::v2::cfg::EdgeId, ValueId)>) -> ValueId {
    b.add(at, Ty::Effect, Op::Phi(arms))
}

fn export_data(b: &mut Build, at: usize, after: ValueId, x: ValueId, lanes: ValueId) -> ValueId {
    let f = b.add(at, Ty::F32, Op::Bitcast(x));
    let export = IoAccess {
        after: EffectId(after),
        op: IoOp::Export {
            target: ExportTarget::Mrt(0),
            format: ExportFormat::Full32,
            data: vec![f],
            channels: 1,
            done: false,
            valid_mask: false,
            slot: None,
        },
        lanes: ExecMask(lanes),
        guard: None,
    };
    b.add(at, Ty::Effect, Op::Io(Box::new(export)))
}

fn compare(b: &mut Build, at: usize, op: CmpOp, signed: bool, p: ValueId, q: ValueId) -> ValueId {
    b.add(at, Ty::BOOL, Op::Int(IntOp::Cmp { op, signed }, Args::new(&[p, q])))
}

/// `0: -> 1; 1: phi(0.0 => init, 2.0 => next), if phi < k -> 2 else 3; 2: next = phi + 1 -> 1`; returns the
/// module, the phi's arms, and `(invariant, varying, blind, deep invariant, deep varying)`.
fn counted_loop() -> (Build, Vec<(crate::v2::cfg::EdgeId, ValueId)>, [ValueId; 5]) {
    let mut b = Build::new(Width::W64);
    let (init, one, k) = (b.bits(0, Ty::U32, 0), b.bits(0, Ty::U32, 1), b.bits(0, Ty::U32, 9));
    let (head, body, exit) = (b.block(), b.block(), b.block());
    b.term(0, Terminator::Jump(edge(head)));
    let add = |b: &mut Build, at: usize, x: ValueId, y: ValueId| b.add(at, Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, y])));
    let phi = b.add(head, Ty::U32, Op::Phi(vec![]));
    let c = b.add(head, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[phi, k])));
    b.term(head, Terminator::If { condition: c, yes: edge(body), no: edge(exit) });
    let next = add(&mut b, body, phi, one);
    b.term(body, Terminator::Jump(edge(head)));
    let arms = vec![(from(0, 0), init), (from(body, 0), next)];
    b.m.values[phi.index()].op = Op::Phi(arms.clone());
    let invariant = add(&mut b, 0, init, one);
    let varying = add(&mut b, body, next, one);
    let unplaced = super::super::push(&mut b.m, 0, Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[init])));
    let blind = add(&mut b, 0, unplaced, one);
    let (mut deep_inv, mut deep_var) = (invariant, varying);
    for _ in 0..=super::INVARIANT_BUDGET {
        deep_inv = add(&mut b, exit, deep_inv, one);
        deep_var = add(&mut b, exit, deep_var, one);
    }
    (b, arms, [invariant, varying, blind, deep_inv, deep_var])
}

fn local_id(b: &mut Build) -> ValueId {
    b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)))
}

