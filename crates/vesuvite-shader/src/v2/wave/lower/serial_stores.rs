use crate::v2::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::ir::{
    Address, Args, BARRIER_WORKGROUP_SEMANTICS, BoolOp, EffectId, ExecMask, HostOp, HostScope,
    MemAccess, Module, Op, Scalar, Ty, Value, ValueId,
};
use crate::v2::schedule::predicate_parts;
use crate::v2::wave::pairs::{store_key_shift, uniform_serial_store};
use super::{HalfOrigin, LoweredSerialStore, SliceOwner};
use super::cfg_split::rewrite_phi_predecessors;
use super::exchange_sites::leading_phi_count;
use super::lane_pairs::{
    SerialCtx, build_active_predicates, insert_host_val_at, pair_const, push_host_val,
};
use super::region_edits::replace_pre_with_if_in_regions;
use super::serial_stores_waterfall::{WaterfallStoreInputs, lower_waterfall_store_group};

/// The subgroup barrier pair ordering one elected LDS region against every invocation's earlier and later accesses.
#[derive(Clone, Copy, Debug)]
pub(super) struct Handoff {
    pub(super) entry: ValueId,
    pub(super) exit: ValueId,
}

fn handoff_barrier(after: ValueId) -> Op {
    Op::Host(HostOp::WorkgroupBarrier {
        after: EffectId(after),
        slot: None,
        scope: HostScope::Subgroup,
        semantics: BARRIER_WORKGROUP_SEMANTICS,
    })
}

/// `prev_eff` is a handoff barrier of `pre` with no effect after it.
fn ends_in_handoff(m: &Module, pre: BlockId, prev_eff: ValueId) -> bool {
    let last = m.blocks[pre.0].instructions.iter().rev().find(|v| m.values[v.index()].ty == Ty::Effect);
    last == Some(&prev_eff)
        && matches!(m.values[prev_eff.index()].op, Op::Host(HostOp::WorkgroupBarrier {
            slot: None, scope: HostScope::Subgroup, semantics: BARRIER_WORKGROUP_SEMANTICS, ..
        }))
}

impl Handoff {
    /// Orders `pre` before the region, reusing a handoff barrier `pre` already ends its effects with, and points every user of `anchor` at the exit barrier, which `close` places.
    pub(super) fn open(
        m: &mut Module,
        half_origin: &mut Vec<HalfOrigin>,
        pre: BlockId,
        offset: usize,
        prev_eff: ValueId,
        anchor: ValueId,
    ) -> Self {
        let entry = if ends_in_handoff(m, pre, prev_eff) {
            prev_eff
        } else {
            push_host_val(m, half_origin, pre, offset, Ty::Effect, handoff_barrier(prev_eff), SliceOwner::Shared)
        };
        let exit = ValueId(m.values.len() as u32);
        m.values.push(Value { offset, ty: Ty::Effect, op: handoff_barrier(entry), guard: None });
        half_origin.push(HalfOrigin { guest: None, owner: SliceOwner::Shared });
        m.replace_all_uses(anchor, exit);
        Self { entry, exit }
    }

    /// Places the exit barrier behind `merge`'s phis, after its effect phi `eff_m`.
    pub(super) fn close(self, m: &mut Module, merge: BlockId, eff_m: ValueId) {
        m.values[self.exit.index()].op = handoff_barrier(eff_m);
        let at = leading_phi_count(m, merge);
        m.blocks[merge.0].instructions.insert(at, self.exit);
    }
}

pub(super) fn lower_serial_store_group(
    ctx: &mut SerialCtx<'_>,
    cur_block: BlockId,
    group: Vec<ValueId>,
) -> Result<BlockId, V2Error> {
    let anchor = *group.last().expect("non-empty store group");
    let first = group[0];
    let m = &mut *ctx.m;
    let pairs = ctx.pairs;
    let uniform = ctx.uniform;
    let half_origin = &mut *ctx.half_origin;
    let high_twin = &mut *ctx.high_twin;
    let lowered_serial_stores = &mut *ctx.lowered_serial_stores;
    let entry_exec = ctx.entry_exec;
    let consts = &mut *ctx.consts;
    let offset = m.values[anchor.index()].offset;
    let (masks, guard) = predicate_parts(m, first);
    let is_uniform = uniform_serial_store(m, first, uniform);
    let key_shift = if is_uniform {
        None
    } else {
        let Op::Mem(a0) = &m.values[first.index()].op else {
            return Err(refuse(Phase::Wave, "serial store without Mem op"));
        };
        let &[d0] = a0.data.as_slice() else {
            return Err(refuse(Phase::Wave, "serial store without one data value"));
        };
        store_key_shift(a0, m.values[d0.index()].ty)
    };
    let mut store_specs: Vec<(ValueId, ValueId, [u16; 2], ValueId, Ty, MemAccess)> =
        Vec::with_capacity(group.len());
    for &sid in &group {
        let Op::Mem(a) = &m.values[sid.index()].op else {
            return Err(refuse(Phase::Wave, "serial store without Mem op"));
        };
        let (Address::Lds { address, offsets }, &[data]) = (&a.address, a.data.as_slice()) else {
            return Err(refuse(Phase::Wave, "serial store without LDS address and data"));
        };
        let (address, offsets) = (*address, *offsets);
        let ty = m.values[data.index()].ty;
        store_specs.push((sid, address, offsets, data, ty, (**a).clone()));
    }
    // Splice out earlier fused stores from cur_block and repair any intervening pure_read's `after` link.
    for &sid in &group[..group.len() - 1] {
        let prev_after = match &m.values[sid.index()].op {
            Op::Mem(a) => a.after.0,
            _ => unreachable!(),
        };
        if let Some(pos) = m.blocks[cur_block.0].instructions.iter().position(|&x| x == sid) {
            m.blocks[cur_block.0].instructions.remove(pos);
        }
        for &inst in &m.blocks[cur_block.0].instructions {
            if let Op::Mem(a) = &mut m.values[inst.index()].op
                && a.after.0 == sid
            {
                a.after = EffectId(prev_after);
            }
        }
    }
    let prev_eff = match &m.values[anchor.index()].op {
        Op::Mem(a) => a.after.0,
        _ => unreachable!(),
    };
    let anchor_pos = m.blocks[cur_block.0]
        .instructions
        .iter()
        .position(|&x| x == anchor)
        .ok_or_else(|| refuse(Phase::Wave, "serial store anchor missing from block"))?;
    let tail_insts = m.blocks[cur_block.0].instructions.split_off(anchor_pos + 1);
    m.blocks[cur_block.0].instructions.pop();
    let blk_exec = m.blocks[cur_block.0].exec;
    let orig_term = std::mem::replace(&mut m.blocks[cur_block.0].terminator, Terminator::Return);
    let pre = cur_block;
    let merge = BlockId(m.blocks.len());
    rewrite_phi_predecessors(m, pre, merge, &orig_term);
    m.blocks.push(Block::new(blk_exec, tail_insts, orig_term));

    let active = build_active_predicates(
        m,
        half_origin,
        &high_twin,
        consts,
        pairs,
        pre,
        offset,
        &masks,
        guard,
    );
    let handoff = Handoff::open(m, half_origin, pre, offset, prev_eff, anchor);

    if is_uniform {
        let elected = BlockId(m.blocks.len());
        m.blocks.push(Block::new(
            blk_exec,
            Vec::new(),
            Terminator::Jump(Edge { to: merge, exec: blk_exec }),
        ));
        let left = push_host_val(
            m,
            half_origin,
            pre,
            offset,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: active[0], rhs: Some(active[1]) }),
            SliceOwner::Shared,
        );
        let any = push_host_val(
            m,
            half_origin,
            pre,
            offset,
            Ty::BOOL,
            Op::Host(HostOp::SubgroupAnyBool { pred: left }),
            SliceOwner::Shared,
        );
        let upper = push_host_val(
            m,
            half_origin,
            pre,
            offset,
            Ty::BOOL,
            Op::Host(HostOp::SubgroupAnyBool { pred: active[1] }),
            SliceOwner::Shared,
        );
        let from = push_host_val(
            m,
            half_origin,
            pre,
            offset,
            Ty::BOOL,
            Op::Select { condition: upper, yes: active[1], no: active[0] },
            SliceOwner::Shared,
        );
        let ballot = push_host_val(
            m,
            half_origin,
            pre,
            offset,
            Ty::V(Scalar::U32, 4),
            Op::Host(HostOp::SubgroupBallot { pred: from }),
            SliceOwner::Shared,
        );
        let raw_source = push_host_val(
            m,
            half_origin,
            pre,
            offset,
            Ty::U32,
            Op::Host(HostOp::BallotFindMsb { ballot }),
            SliceOwner::Shared,
        );
        let zero = pair_const(m, half_origin, consts, Ty::U32, 0);
        let source = push_host_val(
            m,
            half_origin,
            pre,
            offset,
            Ty::U32,
            Op::Select { condition: any, yes: raw_source, no: zero },
            SliceOwner::Shared,
        );
        let mut served_datas = Vec::with_capacity(store_specs.len());
        for &(_, _, _, data, ty, _) in &store_specs {
            let d_hi = high_twin.get(&data).copied().unwrap_or(data);
            let picked = push_host_val(
                m,
                half_origin,
                pre,
                offset,
                ty,
                Op::Select { condition: upper, yes: d_hi, no: data },
                SliceOwner::Shared,
            );
            let served = push_host_val(
                m,
                half_origin,
                pre,
                offset,
                ty,
                Op::Host(HostOp::SubgroupBroadcast { value: picked, lane: source }),
                SliceOwner::Shared,
            );
            served_datas.push(served);
        }
        let elect = push_host_val(
            m,
            half_origin,
            pre,
            offset,
            Ty::BOOL,
            Op::Host(HostOp::Elect),
            SliceOwner::Shared,
        );
        let pred = push_host_val(
            m,
            half_origin,
            pre,
            offset,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: any, rhs: Some(elect) }),
            SliceOwner::Shared,
        );
        m.blocks[pre.0].terminator = Terminator::If {
            condition: pred,
            yes: Edge { to: elected, exec: blk_exec },
            no: Edge { to: merge, exec: blk_exec },
        };

        let eff_el = push_host_val(
            m,
            half_origin,
            elected,
            offset,
            Ty::Effect,
            Op::Phi(vec![(EdgeId { from: pre, successor: 0 }, handoff.entry)]),
            SliceOwner::Shared,
        );
        let mut cur_eff = eff_el;
        let mut host_stores = Vec::with_capacity(store_specs.len());
        for ((sid, address, offsets, _, _, mut access), served) in
            store_specs.into_iter().zip(served_datas)
        {
            access.after = EffectId(cur_eff);
            access.address = Address::Lds { address, offsets };
            access.data = Args::new(&[served]);
            access.lanes = ExecMask(entry_exec);
            access.guard = None;
            m.values[sid.index()].op = Op::Mem(Box::new(access));
            m.values[sid.index()].guard = None;
            m.blocks[elected.0].instructions.push(sid);
            cur_eff = sid;
            host_stores.push(sid);
        }
        let eff_m = insert_host_val_at(
            m,
            half_origin,
            merge,
            0,
            offset,
            Ty::Effect,
            Op::Phi(vec![
                (EdgeId { from: elected, successor: 0 }, cur_eff),
                (EdgeId { from: pre, successor: 1 }, handoff.entry),
            ]),
            SliceOwner::Shared,
        );
        handoff.close(m, merge, eff_m);
        let serial_node = StructuredNode::If {
            header: pre,
            yes: vec![StructuredNode::Block(elected)],
            no: Vec::new(),
            merge,
        };
        // Replace pre directly with If(pre -> elected -> merge), then merge.
        if !replace_pre_with_if_in_regions(&mut m.regions, pre, serial_node, merge) {
            return Err(refuse(Phase::Wave, "uniform serial store block missing from regions"));
        }
        lowered_serial_stores.push(LoweredSerialStore {
            guest_stores: group,
            host_stores,
            entry_barrier: handoff.entry,
            exit_barrier: handoff.exit,
            pre,
            header: None,
            body: None,
            elected,
            joined: merge,
            continuing: None,
            merge,
            remaining: active,
            hits: None,
            source_lane: raw_source,
            elect_pred: pred,
            key_shift: None,
            uniform: true,
        });
    } else {
        lower_waterfall_store_group(
            ctx,
            WaterfallStoreInputs {
                group,
                offset,
                key_shift,
                store_specs,
                blk_exec,
                pre,
                merge,
                active,
                handoff,
            },
        )?;
    }
    if let Some(blocks) = ctx.blocks.as_deref_mut() {
        blocks.record_split(pre, merge, ctx.m.blocks.len());
    }
    Ok(merge)
}

#[cfg(test)]
mod handoff_tests;
