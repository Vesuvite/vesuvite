use crate::v2::cfg::{BlockId, EdgeId};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::ir::{
    BARRIER_WORKGROUP_SEMANTICS, EffectId, FxMap, HostOp, HostScope, MemSpace, Module, Op, Ty, Value, ValueId,
};
use crate::v2::wave::barriers::positions;

/// Per block, each site's optional scratch publication and the barrier placed before the site.
pub(super) type BarrierInserts = FxMap<usize, FxMap<ValueId, (Option<ValueId>, ValueId)>>;

/// An unplaced barrier; `insert_barriers` places it and sets its `after`.
pub(super) fn alloc_barrier(m: &mut Module, offset: usize, slot: Option<ValueId>, scope: HostScope, semantics: u32) -> ValueId {
    let id = ValueId(m.values.len() as u32);
    m.values.push(Value {
        offset,
        ty: Ty::Effect,
        op: Op::Host(HostOp::WorkgroupBarrier { after: EffectId(ValueId(0)), slot, scope, semantics }),
        guard: None,
    });
    id
}

/// Places every barrier before its site and threads it into the block's effect chain and the successors' effect phis.
pub(super) fn insert_barriers(m: &mut Module, by_block: &BarrierInserts) -> Result<(), V2Error> {
    let mut blocks: Vec<usize> = by_block.keys().copied().collect();
    blocks.sort_unstable();
    for block in blocks {
        let inserts = &by_block[&block];
        let old_insts = std::mem::take(&mut m.blocks[block].instructions);
        let mut new_insts = Vec::with_capacity(old_insts.len() + inserts.len() * 2);
        let mut found = 0usize;
        let mut prev_eff: Option<ValueId> = None;
        let mut old_tail_eff: Option<ValueId> = None;
        let mut pending_after = false;
        for id in old_insts {
            if let Some(&(opt_store, bar_id)) = inserts.get(&id) {
                found += 1;
                let pe = prev_eff.ok_or_else(|| refuse(Phase::Wave, "exchange barrier without prior effect"))?;
                if let Some(store_id) = opt_store {
                    new_insts.push(store_id);
                }
                if let Op::Host(HostOp::WorkgroupBarrier { after, .. }) = &mut m.values[bar_id.index()].op {
                    *after = EffectId(pe);
                }
                new_insts.push(bar_id);
                prev_eff = Some(bar_id);
                pending_after = true;
            }
            new_insts.push(id);
            if m.values[id.index()].ty == Ty::Effect {
                old_tail_eff = Some(id);
                if pending_after {
                    let pe = prev_eff.expect("barrier set prev_eff");
                    match &mut m.values[id.index()].op {
                        Op::Mem(a) => a.after = EffectId(pe),
                        Op::Io(io) => io.after = EffectId(pe),
                        Op::Host(HostOp::WorkgroupBarrier { after, .. }) => *after = EffectId(pe),
                        _ => return Err(refuse(Phase::Wave, "unexpected effect op after exchange barrier")),
                    }
                    pending_after = false;
                }
                prev_eff = Some(id);
            }
        }
        if found != inserts.len() {
            return Err(refuse(Phase::Wave, "exchange site missing from block"));
        }
        m.blocks[block].instructions = new_insts;
        if pending_after {
            let old_eff = old_tail_eff.expect("prior effect existed before barrier");
            let new_eff = prev_eff.expect("barrier set prev_eff");
            let edges: Vec<(usize, BlockId)> = m.blocks[block]
                .terminator
                .edges()
                .enumerate()
                .map(|(s, e)| (s, e.to))
                .collect();
            for (successor, to) in edges {
                let edge = EdgeId { from: BlockId(block), successor };
                for idx in 0..m.blocks[to.0].instructions.len() {
                    let id = m.blocks[to.0].instructions[idx];
                    if m.values[id.index()].ty != Ty::Effect {
                        continue;
                    }
                    if let Op::Phi(arms) = &mut m.values[id.index()].op {
                        for (e, arg) in arms.iter_mut() {
                            if *e == edge && *arg == old_eff {
                                *arg = new_eff;
                            }
                        }
                    }
                    break;
                }
            }
        }
    }
    Ok(())
}

/// Subgroup fences before a Native route's `sites`; each block already threads an effect, since the module accesses LDS.
pub(super) fn fence_native_lds(m: &mut Module, sites: &[ValueId]) -> Result<(), V2Error> {
    let at = positions(m);
    let mut by_block = BarrierInserts::default();
    for &site in sites {
        let (block, _) = at
            .get(site.index())
            .copied()
            .flatten()
            .ok_or_else(|| refuse(Phase::Wave, "LDS fence site outside any block"))?;
        if !matches!(&m.values[site.index()].op, Op::Mem(a) if a.space == MemSpace::Lds) {
            return Err(refuse(Phase::Wave, "LDS fence before a non-LDS op"));
        }
        // A workgroup-scope barrier would hang where control flow is uniform only within a wave.
        let offset = m.values[site.index()].offset;
        let barrier = alloc_barrier(m, offset, None, HostScope::Subgroup, BARRIER_WORKGROUP_SEMANTICS);
        by_block.entry(block).or_default().insert(site, (None, barrier));
    }
    insert_barriers(m, &by_block)
}
