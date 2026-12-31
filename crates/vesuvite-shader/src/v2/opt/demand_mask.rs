//! E: backward demand masks: `Within(d)` on `v` (with `d` dominating `v`) means no lane outside `d` observes `v`.
mod solver;
#[cfg(test)]
mod tests;

use super::super::ir::{Address, MaskOp, Module, Op, Ty, ValueId};
use super::{Dirty, Tree};
use super::fold::{self, SettleState};
use solver::Solver;

/// Times one value's mask may widen before its demand saturates to `Any`.
const MASK_STEPS: u8 = 8;
/// Proof depth of the `demand ⊆ LaneBit mask` query that decides a select.
const DECIDE_DEPTH: u32 = 6;
/// Proof depth of the joins, refinements and disjointness side queries.
const JOIN_DEPTH: u32 = 4;
/// Select and bitcast layers `lane_cond` peels off a select condition.
const COND_DEPTH: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Demand {
    Unread,
    Within(ValueId),
    Any,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Yes,
    No,
}

#[derive(Default)]
pub(super) struct DemandScratch {
    block: Vec<u32>,
    ord: Vec<u32>,
    order: Vec<ValueId>,
    demand: Vec<Demand>,
    steps: Vec<u8>,
    picks: Vec<Option<Arm>>,
    picked: Vec<ValueId>,
    work: Vec<ValueId>,
    queued: Vec<bool>,
    seeds: Vec<ValueId>,
    monotone_exec: Vec<u32>,
}

/// Point the unread arm of every data select whose demanded lanes all take one arm at the other; true if any changed.
#[cfg(test)]
pub(super) fn run(m: &mut Module, tree: &Tree) -> bool {
    let mut state = SettleState::new();
    !run_with_state(m, tree, &mut state).is_empty()
}

pub(super) fn run_with_state(m: &mut Module, tree: &Tree, state: &mut SettleState) -> Dirty {
    let mut has_candidate = false;
    for v in &m.values {
        // Rule 4 keeps a select a refusal route proof reads while any refused or Rule 12 stale value remains; so does this.
        if fold::stale_seed(m, &v.op) {
            return Dirty::NONE;
        }
        if !has_candidate && candidate(m, v) {
            has_candidate = true;
        }
    }
    if !has_candidate {
        return Dirty::NONE;
    }
    let track_settled = state.has_rule4_settled();
    let loops = state.take_loops(m, tree);
    let mut scratch = state.take_demand_scratch();
    {
        let _frozen = loops.freeze(m, &tree.dom);
        let mut s = Solver::new(m, tree, &loops, &mut scratch);
        s.solve();
    }
    state.put_loops(loops);
    let mut dirty = Dirty::NONE;
    scratch.seeds.clear();
    for u in scratch.picked.drain(..) {
        let i = u.index();
        let Some(arm) = scratch.picks[i].take() else {
            continue;
        };
        let ty = m.values[i].ty;
        if let Op::Select { yes, no, .. } = &mut m.values[i].op
            && yes != no
        {
            let dropped = match arm {
                Arm::Yes => {
                    let d = *no;
                    *no = *yes;
                    d
                }
                Arm::No => {
                    let d = *yes;
                    *yes = *no;
                    d
                }
            };
            if track_settled {
                scratch.seeds.push(u);
                scratch.seeds.push(dropped);
            }
            dirty.set(Dirty::SELECTS);
            if ty == Ty::BOOL {
                dirty.set(Dirty::MASKS);
            }
        }
    }
    if !dirty.is_empty() {
        state.note_dirty_with_seeds(m, dirty, false, &scratch.seeds);
    }
    state.put_demand_scratch(scratch);
    dirty
}

/// An unguarded data select with distinct arms and a `LaneBit` condition.
fn candidate(m: &Module, v: &super::super::ir::Value) -> bool {
    let Op::Select { condition, yes, no } = &v.op else {
        return false;
    };
    *yes != *no && v.guard.is_none() && v.ty.is_data() && lane_cond(m, *condition).is_some()
}

fn bits(m: &Module, x: ValueId) -> Option<u64> {
    let v = &m.values[x.index()];
    match (&v.op, v.guard) {
        (Op::Bits(k), None) => Some(*k),
        _ => None,
    }
}

/// `(x, negated)` when `c` is `LaneBit(x)`, through same-type bitcasts and `Select(c, 1, 0)` / `Select(c, 0, 1)` bools.
fn lane_cond(m: &Module, mut c: ValueId) -> Option<(ValueId, bool)> {
    let mut negated = false;
    for _ in 0..COND_DEPTH {
        let v = &m.values[c.index()];
        if v.guard.is_some() {
            return None;
        }
        match &v.op {
            Op::Bitcast(x) if m.values[x.index()].ty == v.ty => c = *x,
            Op::Select { condition, yes, no } if v.ty == Ty::BOOL => {
                match (bits(m, *yes), bits(m, *no)) {
                    (Some(1), Some(0)) => c = *condition,
                    (Some(0), Some(1)) => {
                        negated = !negated;
                        c = *condition;
                    }
                    _ => return None,
                }
            }
            Op::Mask(MaskOp::LaneBit, args) => {
                return args.as_slice().first().map(|&x| (x, negated));
            }
            _ => return None,
        }
    }
    None
}

/// Per-lane pure ops: lane `l` of the result reads only lane `l` of each operand.
#[inline]
fn lanewise(op: &Op) -> bool {
    matches!(
        op,
        Op::Int(..)
            | Op::Fp(..)
            | Op::Cvt(..)
            | Op::Bitcast(_)
            | Op::Compose(_)
            | Op::Extract { .. }
            | Op::Select { .. }
    )
}

/// Every address operand; a host access may run its address on lanes it does not perform (robust loads), so all stay read.
fn address_operands(address: &Address, mut f: impl FnMut(ValueId)) {
    match address {
        Address::None => {}
        Address::Offset {
            index,
            offset,
            soffset,
            ..
        } => [index, offset, soffset]
            .into_iter()
            .flatten()
            .for_each(|&x| f(x)),
        Address::BufferSlot { slot, byte } => {
            f(*slot);
            f(*byte);
        }
        Address::Pointer {
            address, offset, ..
        } => {
            f(*address);
            if let Some(o) = offset {
                f(*o);
            }
        }
        Address::Lds { address, .. } => f(*address),
        Address::Image {
            coords,
            offset,
            bias,
            compare,
            lod,
            gradients,
        } => {
            coords.iter().chain(gradients).for_each(|&x| f(x));
            [offset, bias, compare, lod]
                .into_iter()
                .flatten()
                .for_each(|&x| f(x));
        }
        Address::Ray(parts) => parts.iter().for_each(|&x| f(x)),
    }
}

/// Values whose `transfer` raises operands even while their own demand is still `Unread`.
pub(super) fn is_always_root(v: &super::super::ir::Value) -> bool {
    always_roots(v)
}

fn always_roots(v: &super::super::ir::Value) -> bool {
    if v.guard.is_some() {
        return true;
    }
    match &v.op {
        Op::Mem(_) | Op::Io(_) => true,
        Op::Bits(_)
        | Op::Input(_)
        | Op::Sys(_)
        | Op::Slot(_)
        | Op::EntryEffect
        | Op::EntryExec
        | Op::Refused(_) => false,
        Op::Phi(_) if v.ty.is_data() => false,
        Op::Mask(
            MaskOp::Ballot
            | MaskOp::And
            | MaskOp::AndN2
            | MaskOp::Or
            | MaskOp::Xor
            | MaskOp::Not
            | MaskOp::Nand
            | MaskOp::Nor
            | MaskOp::Xnor
            | MaskOp::OrN2
            | MaskOp::LaneBit
            | MaskOp::Launch
            | MaskOp::Helpers,
            _,
        ) => false,
        op if lanewise(op) => false,
        _ => true,
    }
}

#[inline]
fn is_leaf(v: &super::super::ir::Value) -> bool {
    v.guard.is_none()
        && matches!(
            v.op,
            Op::Bits(_)
                | Op::Input(_)
                | Op::Sys(_)
                | Op::Slot(_)
                | Op::EntryEffect
                | Op::EntryExec
                | Op::Refused(_)
        )
}
