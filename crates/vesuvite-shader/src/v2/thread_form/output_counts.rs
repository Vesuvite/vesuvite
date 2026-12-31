//! A mesh group's output allocation: only its first thread asks for it, though every thread could name the same counts.
use super::super::cfg::{Dominance, Terminator};
use super::super::contracts::V2Error;
use super::super::ir::{EffectId, FxMap, IoAccess, IoOp, Module, Op, Ty, Value, ValueId};
use super::super::opt::remove;
use super::super::wave::barriers::{export_tail, is_barrier, positions};

fn live_effect(m: &Module, id: ValueId, is: impl Fn(&IoOp) -> bool) -> bool {
    matches!(&m.values[id.index()].op, Op::Io(io) if is(&io.op))
}

/// Whatever followed `old` in its block, or in the blocks after it, follows `new` instead.
pub(super) fn follow(m: &mut Module, block: usize, old: ValueId, new: ValueId, next: Option<ValueId>) {
    match next.map(|n| &mut m.values[n.index()].op) {
        Some(Op::Mem(a)) => a.after = EffectId(new),
        Some(Op::Io(a)) => a.after = EffectId(new),
        _ => {
            for v in &mut m.values {
                if let (Ty::Effect, Op::Phi(arms)) = (v.ty, &mut v.op) {
                    arms.iter_mut().filter(|(e, a)| e.from.0 == block && *a == old).for_each(|(_, a)| *a = new);
                }
            }
        }
    }
}

/// Moves the allocation of the first thread's arm in front of the branch around it, where the whole wave says the same, and drops the barriers
/// that order nothing but exports. The wave's module means what it did. Leaves everything as it is where the shape or the counts do not allow it.
pub(super) fn for_everyone(m: &mut Module) -> Vec<ValueId> {
    let placed: Vec<ValueId> = m.blocks.iter().flat_map(|b| b.instructions.iter().copied()).collect();
    let mut allocations = placed.iter().copied().filter(|&id| live_effect(m, id, |op| matches!(op, IoOp::GsAllocReq { .. })));
    let (Some(alloc), None) = (allocations.next(), allocations.next()) else { return Vec::new() };
    let at = positions(m);
    // Dropping one leaves the other waves waiting for nothing, so both go, or none.
    let mut idle = Vec::new();
    for id in placed.into_iter().filter(|&id| is_barrier(&m.values[id.index()].op)) {
        if let Some((_, last)) = export_tail(m, &at, id) {
            idle.extend([id, last]);
        }
    }
    idle.sort_unstable();
    idle.dedup();

    let dom = Dominance::forward(m);
    let Some((arm, _)) = at[alloc.index()] else { return idle };
    let Some(head) = dom.idom(arm) else { return idle };
    let Terminator::If { yes, no, .. } = m.blocks[head].terminator else { return idle };
    if yes.to == no.to || yes.to.0 != arm && no.to.0 != arm {
        return idle;
    }
    let Op::Io(io) = &m.values[alloc.index()].op else { return idle };
    let IoOp::GsAllocReq { vertices, primitives } = io.op else { return idle };
    // What the counts need of the arm: arithmetic only.
    let (mut need, mut work, mut seen) = (Vec::new(), vec![vertices, primitives], FxMap::default());
    while let Some(v) = work.pop() {
        let Some((b, i)) = at[v.index()] else { return idle };
        if dom.dominates(b, head) || seen.insert(v, ()).is_some() {
            continue;
        }
        let value = &m.values[v.index()];
        let plain = matches!(value.op, Op::Bits(_) | Op::Int(..) | Op::Select { .. } | Op::Extract { .. } | Op::Compose(_) | Op::Bitcast(_));
        if b != arm || !plain || value.guard.is_some() {
            return idle;
        }
        need.push((i, v));
        work.extend(value.op.operands());
    }
    need.sort_unstable();
    let mut copy: FxMap<ValueId, ValueId> = FxMap::default();
    let mut new = Vec::new();
    for (_, v) in need {
        let id = ValueId(m.values.len() as u32);
        m.values.push(m.values[v.index()].clone());
        m.for_each_value_use_mut(id, |_, o| *o = copy.get(o).copied().unwrap_or(*o));
        copy.insert(v, id);
        new.push(id);
    }
    let named = |v: ValueId| copy.get(&v).copied().unwrap_or(v);
    let Some(before) = m.blocks[head].instructions.iter().rev().copied().find(|v| m.values[v.index()].ty == Ty::Effect) else { return idle };
    let op = IoOp::GsAllocReq { vertices: named(vertices), primitives: named(primitives) };
    let moved = IoAccess { after: EffectId(before), op, lanes: m.blocks[m.entry.0].exec, guard: None };
    let offset = m.values[alloc.index()].offset;
    m.values.push(Value { offset, ty: Ty::Effect, op: Op::Io(Box::new(moved)), guard: None });
    let id = ValueId(m.values.len() as u32 - 1);
    new.push(id);
    follow(m, head, before, id, None);
    m.blocks[head].instructions.extend(new);
    idle.push(alloc);
    idle
}

/// Takes the effects in `idle` out of `m`.
pub(super) fn drop_effects(m: &mut Module, idle: &[ValueId]) -> Result<(), V2Error> {
    let mut dead = vec![false; m.values.len()];
    for &id in idle {
        if let Op::Io(io) = &m.values[id.index()].op {
            let after = io.after.0;
            m.replace_all_uses(id, after);
            dead[id.index()] = true;
        }
    }
    remove(m, &dead).map(|_| ())
}
