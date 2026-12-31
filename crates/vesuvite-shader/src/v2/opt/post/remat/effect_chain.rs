use crate::v2::host::HostModule;
use crate::v2::ir::{EffectId, FxSet, HostOp, IntOp, MemAccess, Module, Op, Ty, ValueId};
use crate::v2::opt::post::mem_ssa;

pub(super) use mem_ssa::{
    Clobber, MemDomain, blocks_domain, classify_clobber, module_read_only_buffers,
    module_read_only_images,
};

pub(super) const MAX_LOAD_CONSUMERS: usize = 64;

pub(super) fn is_const_composite(m: &Module, id: ValueId) -> bool {
    let Some(v) = m.values.get(id.index()) else {
        return false;
    };
    match &v.op {
        Op::Bits(_) => true,
        Op::Compose(elems) => {
            !elems.is_empty()
                && elems
                    .iter()
                    .all(|e| m.values.get(e.index()).is_some_and(|ev| matches!(ev.op, Op::Bits(_))))
        }
        _ => false,
    }
}

pub(super) fn is_load_proj(
    m: &Module,
    op: &Op,
    prod_set: &FxSet<ValueId>,
    allow_bit_unpack: bool,
    cond_before_eff: impl Fn(ValueId) -> bool,
) -> bool {
    match op {
        Op::Extract { value, .. } => prod_set.contains(value),
        Op::Bitcast(src) => prod_set.contains(src),
        Op::Host(HostOp::Ftz32 { value, .. } | HostOp::FpSignMod { value, .. }) => {
            prod_set.contains(value)
        }
        Op::Cvt(_, args, _) => args.as_slice().len() == 1 && prod_set.contains(&args.as_slice()[0]),
        Op::Int(IntOp::And | IntOp::Lshr | IntOp::Ashr | IntOp::Shl | IntOp::Bfe { .. }, args)
            if allow_bit_unpack =>
        {
            let s = args.as_slice();
            !s.is_empty()
                && s.iter().any(|u| prod_set.contains(u))
                && s.iter().all(|u| prod_set.contains(u) || is_const_composite(m, *u))
        }
        Op::Select { condition, yes, no } => {
            !prod_set.contains(condition)
                && m.values.get(condition.index()).is_some_and(|c| c.ty == Ty::BOOL)
                && cond_before_eff(*condition)
                && ((prod_set.contains(yes) && is_const_composite(m, *no))
                    || (prod_set.contains(no) && is_const_composite(m, *yes)))
        }
        _ => false,
    }
}

pub(super) fn load_domain(
    host: &HostModule,
    mem_id: ValueId,
    a: &MemAccess,
    ro_buffers: bool,
) -> Option<MemDomain> {
    mem_ssa::remat_load_domain(host, mem_id, a, ro_buffers, None)
}

pub(super) fn sinkable_load_domain(
    host: &HostModule,
    mem_id: ValueId,
    a: &MemAccess,
    ro_buffers: bool,
    ro_images: bool,
) -> Option<MemDomain> {
    mem_ssa::remat_load_domain(host, mem_id, a, ro_buffers, Some(ro_images))
}

pub(super) struct EffectChain {
    effect_phi_of: Vec<Option<ValueId>>,
}

impl EffectChain {
    pub(super) fn new(m: &Module) -> Option<Self> {
        if !m.values.iter().any(|v| v.ty == Ty::Effect) {
            return None;
        }
        let mut effect_phi_of = vec![None; m.blocks.len()];
        for (b, blk) in m.blocks.iter().enumerate() {
            effect_phi_of[b] = blk
                .instructions
                .iter()
                .copied()
                .find(|&id| m.values[id.index()].ty == Ty::Effect && matches!(m.values[id.index()].op, Op::Phi(_)));
        }
        Some(Self { effect_phi_of })
    }

    pub(super) fn has_effect_before(&self, m: &Module, b: usize, insert_pos: usize) -> bool {
        m.blocks[b].instructions[..insert_pos].iter().any(|&id| m.values[id.index()].ty == Ty::Effect)
    }

    pub(super) fn splice_out_effect_at(
        &mut self,
        m: &mut Module,
        b: usize,
        eff_pos: usize,
        eff_id: ValueId,
    ) -> bool {
        let Some(prev_eff) = m.values[eff_id.index()].op.traits().effect.map(|e| e.0) else {
            return false;
        };
        if m.blocks[b].instructions.get(eff_pos).copied() != Some(eff_id) {
            return false;
        }
        if let Some(next_id) = m.blocks[b].instructions[eff_pos + 1..]
            .iter()
            .copied()
            .find(|&id| m.values[id.index()].ty == Ty::Effect)
        {
            set_effect_after(&mut m.values[next_id.index()].op, EffectId(prev_eff));
        } else {
            self.retarget_succ_effect_phis(m, b, eff_id, prev_eff);
        }
        true
    }

    pub(super) fn splice_in_effect(&mut self, m: &mut Module, b: usize, insert_pos: usize, eff_id: ValueId) -> bool {
        let Some(prev_id) = m.blocks[b].instructions[..insert_pos]
            .iter()
            .rev()
            .copied()
            .find(|&id| m.values[id.index()].ty == Ty::Effect)
        else {
            return false;
        };
        let next_eff = m.blocks[b].instructions[insert_pos..]
            .iter()
            .copied()
            .find(|&id| m.values[id.index()].ty == Ty::Effect);
        set_effect_after(&mut m.values[eff_id.index()].op, EffectId(prev_id));
        if let Some(next_id) = next_eff {
            set_effect_after(&mut m.values[next_id.index()].op, EffectId(eff_id));
        } else {
            self.retarget_succ_effect_phis(m, b, prev_id, eff_id);
        }
        true
    }

    pub(super) fn repair_block_effect_chain(&self, m: &mut Module, b: usize, old_tail: Option<ValueId>) {
        let mut prev_eff: Option<ValueId> = None;
        for &id in &m.blocks[b].instructions {
            let v = &mut m.values[id.index()];
            if v.ty != Ty::Effect {
                continue;
            }
            if !matches!(v.op, Op::EntryEffect | Op::Phi(_))
                && let Some(prev) = prev_eff
            {
                set_effect_after(&mut v.op, EffectId(prev));
            }
            prev_eff = Some(id);
        }
        if let (Some(old), Some(new)) = (old_tail, prev_eff)
            && old != new
        {
            self.retarget_succ_effect_phis(m, b, old, new);
        }
    }

    fn retarget_succ_effect_phis(&self, m: &mut Module, b: usize, old_tail: ValueId, new_tail: ValueId) {
        let succs: Vec<usize> = m.blocks[b].terminator.edges().map(|e| e.to.0).collect();
        for s in succs {
            if let Some(phi_id) = self.effect_phi_of.get(s).copied().flatten()
                && let Op::Phi(arms) = &mut m.values[phi_id.index()].op
            {
                for (edge, arg) in arms.iter_mut() {
                    if edge.from.0 == b && *arg == old_tail {
                        *arg = new_tail;
                    }
                }
            }
        }
    }
}

fn set_effect_after(op: &mut Op, new_after: EffectId) {
    match op {
        Op::Mem(a) => a.after = new_after,
        Op::Io(io) => io.after = new_after,
        Op::Host(
            HostOp::WorkgroupBarrier { after, .. }
            | HostOp::LeaderBroadcastStore { after, .. }
            | HostOp::LeaderBroadcastLoad { after, .. }
            | HostOp::LoopReport { after, .. },
        ) => *after = new_after,
        _ => {}
    }
}
