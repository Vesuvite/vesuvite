use super::unguarded_value;
use crate::v2::cfg::{BlockId, Terminator};
use crate::v2::ir::{BoolOp, CmpOp, FxSet, HostOp, IntOp, MaskOp, Module, Op, Ty, ValueId};

const PEEL_DEPTH: u32 = 16;
const PEEL_NODES: usize = 256;
const MOD32: u64 = 1u64 << 32;

/// `value <rel> k` having outcome `leaves` is enough to leave the loop.
struct Test {
    rel: CmpOp,
    signed: bool,
    k: u32,
    value: ValueId,
    leaves: bool,
}

/// What makes the loop leave: a predicate's value in every active lane, or a mask or word being all zero.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Goal {
    Is(ValueId, bool),
    Zero(ValueId),
}

fn konst(m: &Module, v: ValueId) -> Option<u32> {
    let val = unguarded_value(m, v)?;
    match val.op { Op::Bits(b) if val.ty == Ty::U32 => Some(b as u32), _ => None }
}

fn plus(m: &Module, mut v: ValueId) -> Option<(ValueId, u32)> {
    let mut by = 0u32;
    for _ in 0..64 {
        let (from, step) = match &unguarded_value(m, v)?.op {
            Op::Int(IntOp::Add, a) => match *a.as_slice() {
                [x, y] => match (konst(m, x), konst(m, y)) {
                    (_, Some(k)) => (x, k),
                    (Some(k), _) => (y, k),
                    _ => break,
                },
                _ => break,
            },
            Op::Int(IntOp::Sub, a) => match *a.as_slice() {
                [x, y] => match konst(m, y) { Some(k) => (x, k.wrapping_neg()), None => break },
                _ => break,
            },
            _ => break,
        };
        by = by.wrapping_add(step);
        v = from;
    }
    Some((v, by))
}

fn negate_rel(rel: CmpOp) -> Option<CmpOp> {
    Some(match rel {
        CmpOp::False => CmpOp::True,
        CmpOp::True => CmpOp::False,
        CmpOp::Lt => CmpOp::Ge,
        CmpOp::Ge => CmpOp::Lt,
        CmpOp::Le => CmpOp::Gt,
        CmpOp::Gt => CmpOp::Le,
        CmpOp::Eq => CmpOp::Lg,
        CmpOp::Lg => CmpOp::Eq,
        _ => return None,
    })
}

// Smallest t >= 1 with lo <= (t * a) % m <= hi, given 0 < a < m and 1 <= lo <= hi < m.
pub(super) fn first_hit(a: u64, m: u64, lo: u64, hi: u64) -> Option<u64> {
    let t0 = lo.div_ceil(a);
    if t0 * a <= hi {
        return Some(t0);
    }
    let next_a = m % a;
    if next_a == 0 {
        return None;
    }
    let q = first_hit(next_a, a, a - (hi % a), a - (lo % a))?;
    Some(((u128::from(q) * u128::from(m) + u128::from(hi)) / u128::from(a)) as u64)
}

pub(super) fn count_wrapping(
    start: u32,
    ahead: u32,
    step: u32,
    rel: CmpOp,
    signed: bool,
    k: u32,
    stays: bool,
) -> Option<u32> {
    let exit_rel = if stays {
        negate_rel(rel)?
    } else {
        match rel {
            CmpOp::False | CmpOp::True | CmpOp::Lt | CmpOp::Eq | CmpOp::Le | CmpOp::Gt | CmpOp::Lg | CmpOp::Ge => rel,
            _ => return None,
        }
    };
    let bias = if signed { 0x8000_0000u32 } else { 0 };
    let x0 = start.wrapping_add(ahead).wrapping_add(bias);
    let k = k.wrapping_add(bias);
    let k64 = u64::from(k);
    let (lo_start, width) = match exit_rel {
        CmpOp::False => (0u32, 0u64),
        CmpOp::True => (0u32, MOD32),
        CmpOp::Eq => (k, 1u64),
        CmpOp::Lg => (k.wrapping_add(1), MOD32 - 1),
        CmpOp::Lt => (0u32, k64),
        CmpOp::Le => (0u32, k64 + 1),
        CmpOp::Ge => (k, MOD32 - k64),
        CmpOp::Gt => (k.wrapping_add(1), MOD32 - 1 - k64),
        _ => return None,
    };
    if width == 0 {
        return None;
    }
    if width == MOD32 {
        return Some(1);
    }
    let s = u64::from(x0.wrapping_sub(lo_start));
    if s < width {
        return Some(1);
    }
    if step == 0 {
        return None;
    }
    let lo = MOD32 - s;
    let hi = lo + width - 1;
    let t = first_hit(u64::from(step), MOD32, lo, hi)?;
    u32::try_from(t + 1).ok()
}

fn mirrored(rel: CmpOp) -> CmpOp {
    match rel { CmpOp::Lt => CmpOp::Gt, CmpOp::Gt => CmpOp::Lt, CmpOp::Le => CmpOp::Ge, CmpOp::Ge => CmpOp::Le, r => r }
}

fn const_bool(m: &Module, v: ValueId) -> Option<bool> {
    let val = unguarded_value(m, v)?;
    match val.op { Op::Bits(b) if val.ty == Ty::BOOL => Some(b != 0), _ => None }
}

fn is_zero(m: &Module, v: ValueId) -> bool {
    unguarded_value(m, v).is_some_and(|val| val.op == Op::Bits(0))
}

/// Compares against constants, any one of which is enough to give `c` the value `leaves_when`.
fn tests(m: &Module, c: ValueId, leaves_when: bool) -> Vec<Test> {
    let first = Goal::Is(c, leaves_when);
    let (mut out, mut queue, mut at) = (Vec::new(), vec![(first, 0u32)], 0);
    let mut seen: FxSet<Goal> = [first].into_iter().collect();
    while let Some(&(goal, depth)) = queue.get(at) {
        at += 1;
        let mut go = |next: Goal| {
            if depth < PEEL_DEPTH && queue.len() < PEEL_NODES && seen.insert(next) { queue.push((next, depth + 1)); }
        };
        match goal {
            Goal::Is(v, want) => peel_bool(m, v, want, &mut go, &mut out),
            Goal::Zero(v) => peel_zero(m, v, &mut go),
        }
    }
    out
}

fn peel_bool(m: &Module, v: ValueId, want: bool, go: &mut impl FnMut(Goal), out: &mut Vec<Test>) {
    let Some(val) = unguarded_value(m, v).filter(|val| val.ty == Ty::BOOL) else { return };
    match &val.op {
        Op::Int(IntOp::Not, a) => if let [x] = *a.as_slice() { go(Goal::Is(x, !want)); }
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }) => go(Goal::Is(*lhs, !want)),
        Op::Select { yes, no, .. } => {
            if const_bool(m, *no) == Some(want) { go(Goal::Is(*yes, want)); }
            else if const_bool(m, *yes) == Some(want) { go(Goal::Is(*no, want)); }
        }
        Op::Host(HostOp::BoolLogic { op: op @ (BoolOp::And | BoolOp::Or), lhs, rhs: Some(rhs) }) => {
            let (lhs, rhs, neutral) = (*lhs, *rhs, *op == BoolOp::And);
            if want != neutral { go(Goal::Is(lhs, want)); go(Goal::Is(rhs, want)); }
            else if const_bool(m, lhs) == Some(neutral) || lhs == rhs { go(Goal::Is(rhs, want)); }
            else if const_bool(m, rhs) == Some(neutral) { go(Goal::Is(lhs, want)); }
        }
        // EXEC may be empty, so a mask vote is only ever proven false.
        Op::Mask(MaskOp::Any | MaskOp::LaneBit, a) if !want => if let [mask] = *a.as_slice() { go(Goal::Zero(mask)); }
        Op::Host(HostOp::SubgroupAny { exec: mask } | HostOp::LaneBit { mask, .. }) if !want => go(Goal::Zero(*mask)),
        // The evaluating invocation is active, so its own true makes the vote true.
        Op::Host(HostOp::SubgroupAnyBool { pred }) => go(Goal::Is(*pred, want)),
        Op::Int(IntOp::Cmp { op, signed }, a) => if let [x, y] = *a.as_slice() {
            let (rel, signed) = (*op, *signed);
            match (konst(m, x), konst(m, y)) {
                (_, Some(k)) => out.push(Test { rel, signed, k, value: x, leaves: want }),
                (Some(k), None) => out.push(Test { rel: mirrored(rel), signed, k, value: y, leaves: want }),
                (None, None) => {}
            }
            if matches!((rel, want), (CmpOp::Eq, true) | (CmpOp::Lg, false)) {
                if is_zero(m, y) { go(Goal::Zero(x)); }
                else if is_zero(m, x) { go(Goal::Zero(y)); }
            }
        }
        _ => {}
    }
}

fn peel_zero(m: &Module, v: ValueId, go: &mut impl FnMut(Goal)) {
    let Some(val) = unguarded_value(m, v) else { return };
    match &val.op {
        Op::Mask(MaskOp::Ballot, a) => if let [pred] = *a.as_slice() { go(Goal::Is(pred, false)); }
        Op::Mask(MaskOp::And, a) | Op::Int(IntOp::And, a) => a.as_slice().iter().for_each(|&x| go(Goal::Zero(x))),
        Op::Mask(MaskOp::AndN2, a) => if let [kept, _] = *a.as_slice() { go(Goal::Zero(kept)); }
        Op::Mask(MaskOp::ToBits | MaskOp::FromBits | MaskOp::Half { .. } | MaskOp::Count, a) => {
            if let [x] = *a.as_slice() { go(Goal::Zero(x)); }
        }
        Op::Bitcast(x) | Op::Extract { value: x, .. } => go(Goal::Zero(*x)),
        Op::Host(HostOp::SubgroupBallot { pred }) => go(Goal::Is(*pred, false)),
        Op::Host(HostOp::PairBallot { lo, hi }) if lo == hi => go(Goal::Is(*lo, false)),
        _ => {}
    }
}

pub(in crate::v2) fn passes(m: &Module, header: BlockId, continuing: BlockId, exit: BlockId, leave_yes: bool) -> Option<u32> {
    let Terminator::If { condition, .. } = m.blocks[exit.0].terminator else { return None };
    passes_until(m, header, continuing, condition, leave_yes)
}

/// The first pass of the header, from 1, in which `condition` is sure to be `leaves_when`.
pub(super) fn passes_until(m: &Module, header: BlockId, continuing: BlockId, condition: ValueId, leaves_when: bool) -> Option<u32> {
    tests(m, condition, leaves_when).into_iter().filter_map(|t| count(m, header, continuing, t)).min()
}

fn count(m: &Module, header: BlockId, continuing: BlockId, t: Test) -> Option<u32> {
    let (join, ahead) = plus(m, t.value)?;
    if !m.blocks[header.0].instructions.contains(&join) { return None; }
    let (start, step) = counter(m, continuing, join)?;
    count_wrapping(start, ahead, step, t.rel, t.signed, t.k, !t.leaves)
}

/// The constant start and step of a header phi that every lane counts alike.
pub(super) fn counter(m: &Module, continuing: BlockId, join: ValueId) -> Option<(u32, u32)> {
    let Op::Phi(arms) = &unguarded_value(m, join)?.op else { return None };
    let (mut start, mut step) = (None, None);
    for &(edge, arg) in arms {
        if edge.from == continuing {
            let (from, by) = plus(m, arg)?;
            if from != join || by == 0 || step.is_some() { return None; }
            step = Some(by);
        } else {
            let c = konst(m, arg)?;
            if start.is_some_and(|s| s != c) { return None; }
            start = Some(c);
        }
    }
    Some((start?, step?))
}
