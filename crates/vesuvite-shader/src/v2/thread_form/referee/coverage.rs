//! How much of what could part the lanes the runs have to reach.
use crate::v2::cfg::Terminator;
use crate::v2::ir::{FxSet, Input, IoOp, MaskOp, MemSpace, Module, Op, SysValue, Ty, ValueId};

/// Where the threads run each branch a thread may leave its wave at: its block there, the offset of its condition, and whether the wave has no such branch.
pub(super) fn branches(s: &Module, t: &Module) -> Vec<(usize, usize, bool)> {
    // A pass may cut a block in two, but a branch keeps the blocks it leads to.
    let sides = |b: &crate::v2::cfg::Block| match b.terminator {
        Terminator::If { condition, yes, no } => Some((condition, yes.to, no.to)),
        _ => None,
    };
    let of = |m: &Module| -> Vec<(usize, ValueId, [crate::v2::cfg::BlockId; 2])> {
        m.blocks.iter().enumerate().filter_map(|(i, b)| sides(b).map(|(c, y, n)| (i, c, [y, n]))).collect()
    };
    let (wave, threads) = (of(s), of(t));
    let mut out: Vec<(usize, usize, bool)> = vote_branches(s)
        .into_iter()
        .map(|(block, offset)| {
            let to = wave.iter().find(|w| w.0 == block).map(|w| w.2);
            (threads.iter().find(|x| Some(x.2) == to).map_or(usize::MAX, |x| x.0), offset, false)
        })
        .collect();
    let added = threads.iter().filter(|x| wave.iter().all(|w| w.2 != x.2));
    out.extend(added.map(|&(block, condition, _)| (block, t.values[condition.index()].offset, true)));
    out
}

/// Blocks whose branch may go another way for each thread of a wave: its condition is made of something a thread has for itself.
pub(super) fn own_branches(t: &Module) -> FxSet<usize> {
    if t.workgroup_size.is_none_or(|d| d.iter().product::<u32>() < 2) {
        return FxSet::default();
    }
    let mut own: Vec<bool> = t
        .values
        .iter()
        .map(|v| match &v.op {
            Op::Sys(s) => !matches!(s, SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::WaveInGroup | SysValue::Pc(_)),
            Op::Input(i) => !matches!(i, Input::UserSgpr(_)),
            Op::Mask(MaskOp::Mbcnt { .. }, _) => true,
            Op::Mem(a) => matches!(a.op, crate::v2::ir::MemOp::Atomic { .. }) || a.space == MemSpace::Private,
            _ => false,
        })
        .collect();
    let mut behind = vec![false; t.blocks.len()];
    let mut branches = FxSet::default();
    loop {
        let mut changed = false;
        for (b, block) in t.blocks.iter().enumerate() {
            for &id in &block.instructions {
                let v = &t.values[id.index()];
                let load = matches!(v.op, Op::Mem(_) | Op::Io(_));
                let scalar = matches!(&v.op, Op::Mem(a) if a.space == MemSpace::Scalar);
                // Behind a branch that parts the threads even equal arms may meet as different values.
                let mut now = own[id.index()] || behind[b] && v.op.is_phi() && v.ty != Ty::Effect;
                v.op.for_each_operand(|o| {
                    let ty = t.values[o.index()].ty;
                    now |= own[o.index()] && !(load && ty == Ty::Effect) && !(scalar && ty == Ty::Mask);
                });
                changed |= now && !std::mem::replace(&mut own[id.index()], now);
            }
            let Terminator::If { condition, .. } = block.terminator else { continue };
            if own[condition.index()] && branches.insert(b) {
                changed = true;
                let mut work: Vec<usize> = block.terminator.edges().map(|e| e.to.0).collect();
                while let Some(x) = work.pop() {
                    if !std::mem::replace(&mut behind[x], true) {
                        work.extend(t.blocks[x].terminator.edges().map(|e| e.to.0));
                    }
                }
            }
        }
        if !changed {
            return branches;
        }
    }
}

/// Blocks whose branch follows, through choices and arithmetic, from a question to the whole wave.
fn vote_branches(s: &Module) -> Vec<(usize, usize)> {
    let asks = |v: ValueId| match &s.values[v.index()].op {
        Op::Mask(MaskOp::Any | MaskOp::Count | MaskOp::ToBits | MaskOp::Half { .. }, a) => !everyone(s, a.as_slice()[0]),
        _ => false,
    };
    let votes = |c: ValueId| {
        let (mut seen, mut work) = (FxSet::default(), vec![c]);
        while let Some(v) = work.pop() {
            if asks(v) {
                return true;
            }
            if seen.insert(v) && matches!(s.values[v.index()].op, Op::Phi(_) | Op::Select { .. } | Op::Int(..) | Op::Bitcast(_) | Op::Extract { .. } | Op::Compose(_)) {
                s.values[v.index()].op.for_each_operand(|o| work.push(o));
            }
        }
        false
    };
    let branch = |(i, b): (usize, &crate::v2::cfg::Block)| match b.terminator {
        Terminator::If { condition, .. } if votes(condition) => Some((i, s.values[condition.index()].offset)),
        _ => None,
    };
    s.blocks.iter().enumerate().filter_map(branch).collect()
}

/// Whether `mask` is all lanes by definition: asking it something parts nobody.
pub(super) fn everyone(m: &Module, mask: ValueId) -> bool {
    matches!(m.values[mask.index()].op, Op::EntryExec | Op::Mask(MaskOp::Launch, _))
}

/// Up to `most` copies of `t` with one merge each that lets the first arm's value through for every thread; harmless where no other thread reads it.
pub(super) fn planted(t: &Module, most: usize) -> Vec<(usize, Module)> {
    let mut live = vec![false; t.values.len()];
    let mut work: Vec<ValueId> = Vec::new();
    for b in &t.blocks {
        if let Terminator::If { condition, .. } | Terminator::Switch { selector: condition, .. } = b.terminator {
            work.push(condition);
        }
        let acts = |v: &&ValueId| match &t.values[v.index()].op {
            Op::Io(io) => !matches!(io.op, IoOp::Barrier { .. }),
            op => op.traits().volatile,
        };
        work.extend(b.instructions.iter().filter(acts));
    }
    while let Some(v) = work.pop() {
        if !std::mem::replace(&mut live[v.index()], true) {
            // The order of effects makes nothing live, a load does through what it brings back.
            let effect = matches!(t.values[v.index()].op, Op::Mem(_) | Op::Io(_));
            t.values[v.index()].op.for_each_operand(|o| {
                if !(effect && t.values[o.index()].ty == Ty::Effect) {
                    work.push(o);
                }
            });
        }
    }
    let merges: Vec<usize> = (0..t.values.len())
        .filter(|&i| live[i] && t.values[i].ty != Ty::BOOL && matches!(t.values[i].op, Op::Select { yes, no, .. } if yes != no))
        .collect();
    let step = merges.len().div_ceil(most.max(1)).max(1);
    let plant = |&i: &usize| {
        let mut wrong = t.clone();
        if let Op::Select { yes, no, .. } = &mut wrong.values[i].op {
            *no = *yes;
        }
        (t.values[i].offset, wrong)
    };
    merges.iter().step_by(step).map(plant).collect()
}
