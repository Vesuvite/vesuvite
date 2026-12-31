use super::super::alloc_value;
use super::{Frozen, apply_insert_before, owner, positions, published_once, store_readers_of};
use crate::v2::cfg::{Dominance, Terminator};
use crate::v2::contracts::WaveModel;
use crate::v2::ir::{FxMap, FxSet, HostOp, MaskOp, Module, Op, ScratchLoadKind, ScratchStoreKind, Ty, Value, ValueId};
use crate::v2::opt::post::PostCtx;
use crate::v2::wave::lower::HostModule;

/// A pure op whose result in a lane depends only on its operands' values in that same lane.
fn lanewise(host: &HostModule, v: &Value) -> bool {
    hoistable(host, v) && !matches!(v.op, Op::Bits(_) | Op::Host(HostOp::SubgroupLocalId | HostOp::LaneExists { .. }))
}

/// Values every live lane of the guest wave holds alike: constants, guest-uniform values, wave-wide scratch reads and lanewise ops of them.
fn wave_uniform(host: &HostModule, ctx: &PostCtx<'_>) -> Vec<bool> {
    let m = &host.module;
    let mut out = vec![false; m.values.len()];
    loop {
        let mut changed = false;
        for (i, v) in m.values.iter().enumerate() {
            if out[i] || v.guard.is_some() || matches!(v.ty, Ty::Mask | Ty::Effect) {
                continue;
            }
            let uniform = match v.op {
                Op::Bits(_) => true,
                Op::Host(HostOp::ScratchLoad { kind, .. }) => match kind {
                    ScratchLoadKind::LaneScalar { .. } | ScratchLoadKind::FirstLane { .. } => true,
                    ScratchLoadKind::MaskWords { op, extra } => {
                        !matches!(op, MaskOp::Mbcnt { .. } | MaskOp::LaneBit) && extra.is_none_or(|e| out[e.index()])
                    }
                    ScratchLoadKind::Lanes { .. } => false,
                },
                _ => {
                    let mut all = lanewise(host, v);
                    v.op.for_each_operand(|u| all &= out[u.index()]);
                    all
                }
            };
            if uniform || ctx.guest_uniform(host, ValueId(i as u32)) {
                out[i] = true;
                changed = true;
            }
        }
        if !changed {
            return out;
        }
    }
}

/// The operands of a lanewise op `lane_scalar_chain` peels, in the order `with_operand` indexes them.
fn step_operands(op: &Op) -> Option<Vec<ValueId>> {
    match op {
        Op::Int(_, a) | Op::Fp(_, a, _) | Op::Cvt(_, a, _) => Some(a.as_slice().to_vec()),
        &Op::Select { condition, yes, no } => Some(vec![condition, yes, no]),
        _ => None,
    }
}

/// `op` with its `at`-th `step_operands` entry replaced by `new`.
fn with_operand(op: &Op, at: usize, new: ValueId) -> Op {
    let mut op = op.clone();
    match &mut op {
        Op::Int(_, a) | Op::Fp(_, a, _) | Op::Cvt(_, a, _) => a.as_mut_slice()[at] = new,
        Op::Select { condition, yes, no } => *[condition, yes, no].into_iter().nth(at).expect("a select operand") = new,
        _ => unreachable!("only step_operands ops are peeled"),
    }
    op
}

const PEEL_DEPTH: usize = 8;

/// Values that read some `ScratchLoad` through their operands.
fn reads_exchange(m: &Module) -> Vec<bool> {
    let mut out: Vec<bool> = m.values.iter().map(|v| matches!(v.op, Op::Host(HostOp::ScratchLoad { .. }))).collect();
    loop {
        let mut changed = false;
        for (i, v) in m.values.iter().enumerate() {
            let mut any = false;
            v.op.for_each_operand(|u| any |= out[u.index()]);
            if any && !out[i] {
                out[i] = true;
                changed = true;
            }
        }
        if !changed {
            return out;
        }
    }
}

/// `src` as lanewise 32-bit steps (outermost first, with the one varying operand's index) over a varying 32-bit leaf; bitcasts pass through and peeling stops at the first value reading no exchange.
fn lane_scalar_chain(host: &HostModule, uniform: &[bool], exchanged: &[bool], src: ValueId) -> Option<(Vec<(ValueId, usize)>, ValueId)> {
    let m = &host.module;
    let (mut steps, mut leaf, mut x) = (Vec::new(), src, src);
    for _ in 0..PEEL_DEPTH {
        let v = &m.values[x.index()];
        if !exchanged[x.index()] || uniform[x.index()] || v.ty.bits() != Some(32) || !lanewise(host, v) {
            break;
        }
        if let Op::Bitcast(inner) = v.op {
            x = inner;
            continue;
        }
        let Some(operands) = step_operands(&v.op) else { break };
        let mut varying = operands.iter().enumerate().filter(|(_, u)| !uniform[u.index()]);
        let (Some((at, &inner)), None) = (varying.next(), varying.next()) else { break };
        if m.values[inner.index()].ty.bits() != Some(32) {
            break;
        }
        steps.push((x, at));
        (leaf, x) = (inner, inner);
    }
    (!steps.is_empty()).then_some((steps, leaf))
}

/// SplitExchange `readlane(f(u, x), L)` → `f(u, readlane(x, L))` for wave-uniform `u`: the publish no longer reads earlier exchanges, so `scratch_coalesce` can batch them.
pub(super) fn hoist_lane_scalar(host: &mut HostModule, ctx: &PostCtx<'_>, frozen: &Frozen) {
    if host.model != WaveModel::SplitExchange
        || !host
            .module
            .values
            .iter()
            .any(|v| matches!(v.op, Op::Host(HostOp::ScratchLoad { kind: ScratchLoadKind::LaneScalar { dwords: 1 }, .. })))
    {
        return;
    }
    let n = host.module.values.len();
    let mut uniform = wave_uniform(host, ctx);
    let exchanged = reads_exchange(&host.module);
    let readers = store_readers_of(&host.module);
    let placed = positions(&host.module);
    let mut before: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    let mut dirty = vec![false; host.module.blocks.len()];
    let mut new_casts: FxMap<(usize, ValueId, Ty), Vec<(usize, ValueId)>> = FxMap::default();
    for i in 0..n {
        let load = ValueId(i as u32);
        let Op::Host(HostOp::ScratchLoad { site, slot, kind: kind @ ScratchLoadKind::LaneScalar { dwords: 1 } }) = host.module.values[i].op else {
            continue;
        };
        let Op::Host(HostOp::ScratchStore { site: store_site, slot: region, kind: ScratchStoreKind::LaneScalar { src, lane, dwords: 1 } }) =
            host.module.values[slot.index()].op
        else {
            continue;
        };
        let (lty, sty) = (host.module.values[i].ty, host.module.values[src.index()].ty);
        if lty != sty || lty.bits() != Some(32) || host.module.values[slot.index()].guard.is_some() {
            continue;
        }
        let Some((block, _, _)) = published_once(host, frozen, &readers, &placed, load, slot) else { continue };
        let Some((steps, leaf)) = lane_scalar_chain(host, &uniform, &exchanged, src) else { continue };
        let Some((_, slot_at)) = placed[slot.index()] else { continue };
        let (offset, o) = (host.module.values[i].offset, owner(host, load));
        let mut add = |host: &mut HostModule, ty: Ty, op: Op, uni: bool| {
            let id = alloc_value(host, Value { offset, ty, op, guard: None }, o);
            uniform.push(uni);
            id
        };
        let new_src = if host.module.values[leaf.index()].ty == sty {
            leaf
        } else {
            let existing = {
                let m = &host.module;
                m.blocks[block].instructions[..slot_at].iter().copied().find(|&c| {
                    let c = &m.values[c.index()];
                    c.guard.is_none() && c.ty == sty && c.op == Op::Bitcast(leaf)
                })
            }
            .or_else(|| {
                new_casts
                    .get(&(block, leaf, sty))
                    .and_then(|list| list.iter().find(|&&(p, _)| p <= slot_at).map(|&(_, c)| c))
            });
            existing.unwrap_or_else(|| {
                let c = add(host, sty, Op::Bitcast(leaf), false);
                before.entry(slot).or_default().push(c);
                dirty[block] = true;
                new_casts.entry((block, leaf, sty)).or_default().push((slot_at, c));
                c
            })
        };
        let store = ScratchStoreKind::LaneScalar { src: new_src, lane, dwords: 1 };
        host.module.values[slot.index()].op = Op::Host(HostOp::ScratchStore { site: store_site, slot: region, kind: store });
        let mut ins = Vec::new();
        let mut cur = add(host, lty, Op::Host(HostOp::ScratchLoad { site, slot, kind }), true);
        ins.push(cur);
        let mut done = false;
        for (k, &(step, at)) in steps.iter().enumerate().rev() {
            let step = host.module.values[step.index()].clone();
            let operand = step_operands(&step.op).expect("a peeled step")[at];
            let need = host.module.values[operand.index()].ty;
            if host.module.values[cur.index()].ty != need {
                cur = add(host, need, Op::Bitcast(cur), true);
                ins.push(cur);
            }
            let op = with_operand(&step.op, at, cur);
            if k == 0 && step.ty == lty {
                host.module.values[i].op = op;
                done = true;
                break;
            }
            cur = add(host, step.ty, op, true);
            ins.push(cur);
        }
        if !done {
            host.module.values[i].op = Op::Bitcast(cur);
        }
        before.entry(load).or_default().extend(ins);
        dirty[block] = true;
    }
    apply_insert_before(host, &dirty, &mut before);
}

/// A pure, non-trapping, exec-independent op LICM may compute in a loop's preheader instead.
pub(super) fn hoistable(host: &HostModule, v: &Value) -> bool {
    let m = &host.module;
    let pure = matches!(
        v.op,
        Op::Bits(_)
            | Op::Select { .. }
            | Op::Extract { .. }
            | Op::Bitcast(_)
            | Op::Compose(_)
            | Op::Int(..)
            | Op::Fp(..)
            | Op::Cvt(..)
            | Op::Host(HostOp::BoolLogic { .. } | HostOp::SubgroupLocalId | HostOp::LaneExists { .. })
    );
    let t = v.op.traits();
    let mut mask_operand = false;
    v.op.for_each_operand(|u| mask_operand |= matches!(m.values[u.index()].ty, Ty::Mask | Ty::Effect));
    pure && v.guard.is_none()
        && !matches!(v.ty, Ty::Mask | Ty::Effect)
        && !mask_operand
        && t.effect.is_none()
        && !(t.collective || t.derivative || t.helper_sensitive || t.volatile || t.may_trap || t.wave_level)
        && !v.op.uses_quad_derivatives(m.stage)
}

/// One natural loop: its blocks, reachable blocks in RPO, and the single outside predecessor that jumps to the header.
struct Loop {
    blocks: FxSet<usize>,
    rpo_blocks: Vec<usize>,
    preheader: usize,
}

fn loops(host: &HostModule, dom: &Dominance) -> Vec<Loop> {
    let m = &host.module;
    let mut back_edges = Vec::new();
    for (latch, blk) in m.blocks.iter().enumerate() {
        if !dom.reachable(latch) {
            continue;
        }
        for e in blk.terminator.edges() {
            let header = e.to.0;
            if dom.dominates(header, latch) {
                back_edges.push((latch, header));
            }
        }
    }
    if back_edges.is_empty() {
        return Vec::new();
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); m.blocks.len()];
    for (b, blk) in m.blocks.iter().enumerate() {
        for e in blk.terminator.edges() {
            preds[e.to.0].push(b);
        }
    }
    let mut out: Vec<Loop> = Vec::new();
    let mut work = Vec::new();
    for (latch, header) in back_edges {
        let mut blocks: FxSet<usize> = [header].into_iter().collect();
        work.clear();
        work.push(latch);
        while let Some(b) = work.pop() {
            if blocks.insert(b) {
                work.extend(preds[b].iter().copied());
            }
        }
        let mut preheader = None;
        let mut multi = false;
        for &p in &preds[header] {
            if !blocks.contains(&p) {
                if preheader.is_some() {
                    multi = true;
                    break;
                }
                preheader = Some(p);
            }
        }
        let Some(preheader) = preheader.filter(|_| !multi) else { continue };
        let jumps = matches!(m.blocks[preheader].terminator, Terminator::Jump(j) if j.to.0 == header);
        if jumps && !out.iter().any(|l: &Loop| l.blocks == blocks) {
            let mut rpo_blocks: Vec<usize> = blocks.iter().copied().filter(|&b| dom.reachable(b)).collect();
            rpo_blocks.sort_unstable_by_key(|&b| dom.rpo(b));
            out.push(Loop { blocks, rpo_blocks, preheader });
        }
    }
    out.sort_by_key(|l| l.blocks.len());
    out
}

#[cfg(test)]
pub(super) fn licm(host: &mut HostModule, frozen: &Frozen) {
    let dom = Dominance::forward(&host.module);
    licm_with_dom(host, frozen, &dom);
}

/// Hoists pure loop-invariant host values to their loop's preheader, innermost loop first; no CFG edit.
pub(super) fn licm_with_dom(host: &mut HostModule, frozen: &Frozen, dom: &Dominance) {
    let found = loops(host, dom);
    if found.is_empty() {
        return;
    }
    let mut home = vec![u32::MAX; host.module.values.len()];
    for (b, blk) in host.module.blocks.iter().enumerate() {
        for &id in &blk.instructions {
            home[id.index()] = b as u32;
        }
    }
    let mut in_loop = vec![0u32; host.module.blocks.len()];
    let mut epoch = 0u32;
    for l in found {
        if frozen.block(l.preheader) {
            continue;
        }
        epoch += 1;
        for &b in &l.blocks {
            in_loop[b] = epoch;
        }
        let mut hoisted = Vec::new();
        // RPO visits every in-loop definition before its in-loop readers, so one pass hoists whole invariant chains.
        for &b in &l.rpo_blocks {
            if frozen.block(b) {
                continue;
            }
            let mut insts = std::mem::take(&mut host.module.blocks[b].instructions);
            insts.retain(|&id| {
                if frozen.value(id) {
                    return true;
                }
                let v = &host.module.values[id.index()];
                if !hoistable(host, v) {
                    return true;
                }
                let mut inv = true;
                v.op.for_each_operand(|u| {
                    let d = home[u.index()];
                    inv &= d == u32::MAX || (in_loop[d as usize] != epoch && dom.dominates(d as usize, l.preheader));
                });
                if inv {
                    home[id.index()] = l.preheader as u32;
                    hoisted.push(id);
                    false
                } else {
                    true
                }
            });
            host.module.blocks[b].instructions = insts;
        }
        host.module.blocks[l.preheader].instructions.extend(hoisted);
    }
}
