//! Group barriers where a wave's lanes had only the order of its instructions. A barrier more changes nothing the wave's module means.
use super::super::cfg::Dominance;
use super::super::ir::{BarrierScope, EffectId, IoAccess, IoOp, Module, Op, Ty, Value, ValueId};
use super::super::wave::barriers::{Uniformity, is_barrier, positions};
use super::super::wave::dependence::{lanes_unordered_atomic, lanes_unordered_store};
use super::output_counts::follow;

/// A place in a block: in front of the instruction there, or at the end.
type Place = (usize, usize);

/// The same in terms that outlive the values a try adds: in front of the value, or at the end.
pub(super) type Cut = (usize, Option<ValueId>);

/// Whether some path leads from behind `from` to `to` past no barrier and none of `cuts`.
fn open(m: &Module, cuts: &[Place], from: Place, to: Place) -> bool {
    let mut seen = vec![false; m.blocks.len()];
    let mut work = vec![(from.0, from.1 + 1)];
    while let Some((b, start)) = work.pop() {
        let list = &m.blocks[b].instructions;
        let mut through = true;
        for i in start..=list.len() {
            if cuts.contains(&(b, i)) {
                through = false;
                break;
            }
            if (b, i) == to {
                return true;
            }
            if i < list.len() && is_barrier(&m.values[list[i].index()].op) {
                through = false;
                break;
            }
        }
        if through {
            for e in m.blocks[b].terminator.edges() {
                if !std::mem::replace(&mut seen[e.to.0], true) {
                    work.push((e.to.0, 0));
                }
            }
        }
    }
    false
}

/// Where the order of each of `pairs` can be made by barriers every thread of the group passes. `t` is `m` as threads run it.
/// `given` is how many values the module had before the try.
pub(super) fn places(m: &Module, t: &Module, given: usize, pairs: &[(ValueId, ValueId)]) -> Vec<Cut> {
    let (at, dom, uniform) = (positions(m), Dominance::forward(m), Uniformity::analyze(t));
    let mut cuts: Vec<Place> = Vec::new();
    let mut ways: Vec<(Place, Place)> = pairs
        .iter()
        .filter_map(|&(a, b)| Some((at[a.index()]?, at[b.index()]?)))
        .flat_map(|(a, b)| [(a, b), (b, a)])
        .collect();
    ways.sort_unstable_by_key(|&(_, to)| (dom.reachable(to.0).then(|| dom.rpo(to.0)), to.1));
    ways.dedup();
    for (from, to) in ways {
        if !open(m, &cuts, from, to) {
            continue;
        }
        // The nearest place in front of the later access.
        let mut place = Some(to);
        while let Some(p) = place {
            if uniform.block[p.0] && !open(m, &[p], from, to) {
                cuts.push(p);
                break;
            }
            place = dom.idom(p.0).filter(|&up| up != p.0 && up < m.blocks.len()).map(|up| (up, m.blocks[up].instructions.len()));
        }
    }
    let named = |(b, i): Place| (b, m.blocks[b].instructions[i..].iter().copied().find(|v| v.index() < given && !m.values[v.index()].op.is_phi()));
    let mut cuts: Vec<Cut> = cuts.into_iter().map(named).collect();
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

/// Puts a barrier at each of `cuts`.
pub(super) fn fence(m: &mut Module, cuts: &[Cut]) {
    let lanes = m.blocks[m.entry.0].exec;
    for &(b, front) in cuts {
        let list = &m.blocks[b].instructions;
        let i = front.and_then(|v| list.iter().position(|&x| x == v)).unwrap_or(list.len());
        let effect = |v: &&ValueId| m.values[v.index()].ty == Ty::Effect;
        let Some(before) = list[..i].iter().rev().find(effect).copied() else { continue };
        let after = list[i..].iter().find(effect).copied();
        let offset = list.get(i).or(list.last()).map_or(0, |v| m.values[v.index()].offset);
        let op = IoOp::Barrier { scope: BarrierScope::Workgroup };
        m.values.push(Value { offset, ty: Ty::Effect, op: Op::Io(Box::new(IoAccess { after: EffectId(before), op, lanes, guard: None })), guard: None });
        let id = ValueId(m.values.len() as u32 - 1);
        follow(m, b, before, id, after);
        m.blocks[b].instructions.insert(i, id);
    }
}

/// A barrier separates every pass over `a` from the next over `b` and the other way round. One instruction that several lanes write one place with
/// needs more: only for buffers and images have lanes no order there.
pub(super) fn ordered(m: &Module, at: &[Option<Place>], a: ValueId, b: ValueId) -> bool {
    let (Some(x), Some(y)) = (at[a.index()], at[b.index()]) else { return false };
    let free = a != b || matches!(&m.values[a.index()].op, Op::Mem(x) if lanes_unordered_store(x) || lanes_unordered_atomic(x));
    free && !open(m, &[], x, y) && !open(m, &[], y, x)
}
