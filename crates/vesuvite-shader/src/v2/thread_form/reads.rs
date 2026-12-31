//! Reads of one lane that every asking lane could answer itself.
use super::super::ir::{FxSet, Input, LaneOp, MaskOp, MemOp, MemSpace, Module, Op, SysValue, ValueId};
use super::super::wave::dependence::{for_each_addressing, mask_sub};
use super::bits::Twins;

/// `read` gives every lane the value `source` has in one lane of `among`, or in any lane at all when that is `None`.
#[derive(Clone, Copy, Debug)]
pub(super) struct OneLane {
    pub read: ValueId,
    pub source: ValueId,
    pub among: Option<ValueId>,
}

/// The mask whose first lane `index` names.
fn first_lane_of(m: &Module, twins: &Twins, index: ValueId) -> Option<ValueId> {
    let op = |v: ValueId| &m.values[v.index()].op;
    match op(index) {
        Op::Mask(MaskOp::FindLsb, a) => Some(a.as_slice()[0]),
        Op::Select { condition, yes, .. } => match (op(*condition), op(*yes)) {
            (Op::Mask(MaskOp::Any, a), Op::Mask(MaskOp::FindLsb, b)) if twins.of.get(&a.as_slice()[0]) == twins.of.get(&b.as_slice()[0]) => Some(b.as_slice()[0]),
            _ => None,
        },
        _ => None,
    }
}

/// Every one-lane read of the module, with the value that keeps its source from being the same in the asked lanes.
pub(super) fn one_lane_reads(m: &Module, twins: &Twins) -> Vec<(OneLane, Option<ValueId>)> {
    let mut out = Vec::new();
    for block in &m.blocks {
        for &read in &block.instructions {
            let value = &m.values[read.index()];
            if value.guard.is_some() {
                continue;
            }
            let (source, mask) = match &value.op {
                Op::Lane(LaneOp::ReadFirst, a) => (a.as_slice()[0], Some(block.exec.0)),
                Op::Lane(LaneOp::Read, a) => (a.as_slice()[0], first_lane_of(m, twins, a.as_slice()[1])),
                _ => continue,
            };
            out.push(match (unequal(m, twins, source, None), mask) {
                (None, _) => (OneLane { read, source, among: None }, None),
                (Some(why), None) => (OneLane { read, source, among: None }, Some(why)),
                (Some(_), Some(w)) => (OneLane { read, source, among: mask }, unequal(m, twins, source, Some(w))),
            });
        }
    }
    out
}

/// What may make `v` differ between the lanes of one wave, those in `within` or all of them. The wave's own branches never part them.
pub(super) fn unequal(m: &Module, twins: &Twins, v: ValueId, within: Option<ValueId>) -> Option<ValueId> {
    let mut seen: FxSet<(ValueId, bool)> = FxSet::default();
    // Every value reached has to hold, so a cycle holds if all that enters it does.
    let mut work = vec![(v, true)];
    while let Some((v, now)) = work.pop() {
        if !seen.insert((v, now)) {
            continue;
        }
        let value = &m.values[v.index()];
        if value.guard.is_some() {
            return Some(v);
        }
        match &value.op {
            Op::Bits(_) | Op::Input(Input::UserSgpr(_)) => {}
            Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::WaveInGroup | SysValue::Pc(_)) => {}
            Op::Lane(LaneOp::ReadFirst | LaneOp::Read, _) => {}
            Op::Mask(MaskOp::Any | MaskOp::Count | MaskOp::FindLsb | MaskOp::ToBits | MaskOp::Half { .. }, _) => {}
            Op::Loaded(e) => match &m.values[e.0.index()].op {
                Op::Mem(a) if a.op == MemOp::Load && a.space != MemSpace::Private && a.guard.is_none() => {
                    let covered = a.space == MemSpace::Scalar
                        || twins.of.get(&a.lanes.0) == Some(&twins.yes)
                        || now && within.is_some_and(|w| mask_sub(m, w, a.lanes.0));
                    if !covered {
                        return Some(v);
                    }
                    for_each_addressing(a, |x| work.push((x, now)));
                }
                _ => return Some(v),
            },
            // The mask is that of now; an arm may come from an earlier turn, so it has to hold for all lanes.
            Op::Phi(arms) => work.extend(arms.iter().map(|a| (a.1, false))),
            op @ (Op::Select { .. } | Op::Compose(_) | Op::Extract { .. } | Op::Bitcast(_) | Op::Int(..) | Op::Fp(..) | Op::Cvt(..)
            | Op::Descriptor(_) | Op::DescWord { .. }) => work.extend(op.operands().map(|x| (x, now))),
            _ => return Some(v),
        }
    }
    None
}
