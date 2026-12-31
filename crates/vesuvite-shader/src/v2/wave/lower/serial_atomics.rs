use crate::v2::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::ir::{
    Address, Args, BoolOp, CmpOp, EffectId, ExecMask, HostOp, IntOp, Op, Scalar, Ty, ValueId,
};
use crate::v2::schedule::predicate_parts;
use super::{LoweredSerialAtomic, SliceOwner};
use super::cfg_split::{rewrite_phi_predecessors, splice_serial_node_in_regions};
use super::lane_pairs::{SerialCtx, build_active_predicates, insert_host_val_at, pair_const, push_host_val};
use super::serial_stores::Handoff;

pub(super) fn lower_serial_atomic(
    ctx: &mut SerialCtx<'_>,
    cur_block: BlockId,
    rmw: ValueId,
) -> Result<BlockId, V2Error> {
    let m = &mut *ctx.m;
    let pairs = ctx.pairs;
    let half_origin = &mut *ctx.half_origin;
    let high_twin = &mut *ctx.high_twin;
    let lowered_serial_atomics = &mut *ctx.lowered_serial_atomics;
    let entry_exec = ctx.entry_exec;
    let consts = &mut *ctx.consts;
    let offset = m.values[rmw.index()].offset;
    let (masks, guard) = predicate_parts(m, rmw);
    let Op::Mem(orig_a) = &m.values[rmw.index()].op else {
        return Err(refuse(Phase::Wave, "serial atomic without Mem op"));
    };
    let (Address::Lds { address: addr_lo, offsets }, Some(res_ty)) = (&orig_a.address, orig_a.result) else {
        return Err(refuse(Phase::Wave, "serial atomic without LDS address and result"));
    };
    let (addr_lo, offsets) = (*addr_lo, *offsets);
    let prev_eff = orig_a.after.0;
    let orig_data: Vec<ValueId> = orig_a.data.as_slice().to_vec();
    let mut host_access = (**orig_a).clone();

    let loaded_lo = (0..m.values.len())
        .find(|&i| {
            matches!(m.values[i].op, Op::Loaded(EffectId(e)) if e == rmw)
                && half_origin.get(i).is_none_or(|o| o.owner != SliceOwner::Slice(1))
        })
        .map(|i| ValueId(i as u32));
    let loaded_hi = loaded_lo.and_then(|lo| high_twin.get(&lo).copied());

    let anchor_pos = m.blocks[cur_block.0]
        .instructions
        .iter()
        .position(|&x| x == rmw)
        .ok_or_else(|| refuse(Phase::Wave, "serial atomic missing from block"))?;
    let tail_insts = m.blocks[cur_block.0].instructions.split_off(anchor_pos + 1);
    m.blocks[cur_block.0].instructions.pop();
    let blk_exec = m.blocks[cur_block.0].exec;
    let orig_term = std::mem::replace(&mut m.blocks[cur_block.0].terminator, Terminator::Return);
    let pre = cur_block;
    let merge = BlockId(m.blocks.len());
    rewrite_phi_predecessors(m, pre, merge, &orig_term);
    m.blocks.push(Block::new(blk_exec, tail_insts, orig_term));

    // Remove reused Loaded(rmw) and its high twin from their old block so they move to header phis.
    for id in [loaded_lo, loaded_hi].into_iter().flatten() {
        for b in &mut m.blocks {
            if let Some(p) = b.instructions.iter().position(|&x| x == id) {
                b.instructions.remove(p);
                break;
            }
        }
    }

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
    let handoff = Handoff::open(m, half_origin, pre, offset, prev_eff, rmw);
    let header = BlockId(m.blocks.len());
    let body = BlockId(m.blocks.len() + 1);
    let elected = BlockId(m.blocks.len() + 2);
    let joined = BlockId(m.blocks.len() + 3);
    let cont = BlockId(m.blocks.len() + 4);
    m.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Return));
    m.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Return));
    m.blocks.push(Block::new(
        blk_exec,
        Vec::new(),
        Terminator::Jump(Edge { to: joined, exec: blk_exec }),
    ));
    m.blocks.push(Block::new(
        blk_exec,
        Vec::new(),
        Terminator::Jump(Edge { to: cont, exec: blk_exec }),
    ));
    m.blocks.push(Block::new(
        blk_exec,
        Vec::new(),
        Terminator::Continue(Edge { to: header, exec: blk_exec }),
    ));
    m.blocks[pre.0].terminator = Terminator::Jump(Edge { to: header, exec: blk_exec });

    let eff_h = push_host_val(
        m,
        half_origin,
        header,
        offset,
        Ty::Effect,
        Op::Phi(Vec::new()),
        SliceOwner::Shared,
    );
    let eff_m = insert_host_val_at(
        m,
        half_origin,
        merge,
        0,
        offset,
        Ty::Effect,
        Op::Phi(vec![(EdgeId { from: header, successor: 1 }, eff_h)]),
        SliceOwner::Shared,
    );
    handoff.close(m, merge, eff_m);

    let rem_lo = push_host_val(
        m,
        half_origin,
        header,
        offset,
        Ty::BOOL,
        Op::Phi(Vec::new()),
        SliceOwner::Slice(0),
    );
    let rem_hi = push_host_val(
        m,
        half_origin,
        header,
        offset,
        Ty::BOOL,
        Op::Phi(Vec::new()),
        SliceOwner::Slice(1),
    );
    let ret_lo = match loaded_lo {
        Some(id) => {
            m.values[id.index()].op = Op::Phi(Vec::new());
            m.values[id.index()].guard = None;
            m.blocks[header.0].instructions.push(id);
            id
        }
        None => push_host_val(
            m,
            half_origin,
            header,
            offset,
            res_ty,
            Op::Phi(Vec::new()),
            SliceOwner::Slice(0),
        ),
    };
    let ret_hi = match loaded_hi {
        Some(id) => {
            m.values[id.index()].op = Op::Phi(Vec::new());
            m.values[id.index()].guard = None;
            m.blocks[header.0].instructions.push(id);
            id
        }
        None => push_host_val(
            m,
            half_origin,
            header,
            offset,
            res_ty,
            Op::Phi(Vec::new()),
            SliceOwner::Slice(1),
        ),
    };
    if half_origin[ret_lo.index()].owner == SliceOwner::Slice(0)
        && half_origin[ret_hi.index()].owner == SliceOwner::Slice(1)
    {
        high_twin.insert(ret_lo, ret_hi);
    }

    let left = push_host_val(
        m,
        half_origin,
        header,
        offset,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: rem_lo, rhs: Some(rem_hi) }),
        SliceOwner::Shared,
    );
    let any = push_host_val(
        m,
        half_origin,
        header,
        offset,
        Ty::BOOL,
        Op::Host(HostOp::SubgroupAnyBool { pred: left }),
        SliceOwner::Shared,
    );
    m.blocks[header.0].terminator = Terminator::If {
        condition: any,
        yes: Edge { to: body, exec: blk_exec },
        no: Edge { to: merge, exec: blk_exec },
    };

    let eff_b = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::Effect,
        Op::Phi(vec![(EdgeId { from: header, successor: 0 }, eff_h)]),
        SliceOwner::Shared,
    );
    let low = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::BOOL,
        Op::Host(HostOp::SubgroupAnyBool { pred: rem_lo }),
        SliceOwner::Shared,
    );
    let pick = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::BOOL,
        Op::Select { condition: low, yes: rem_lo, no: rem_hi },
        SliceOwner::Shared,
    );
    let ballot = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::V(Scalar::U32, 4),
        Op::Host(HostOp::SubgroupBallot { pred: pick }),
        SliceOwner::Shared,
    );
    let first = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::U32,
        Op::Host(HostOp::BallotFindLsb { ballot }),
        SliceOwner::Shared,
    );
    let addr_hi = high_twin.get(&addr_lo).copied().unwrap_or(addr_lo);
    let addr_pick = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::U32,
        Op::Select { condition: low, yes: addr_lo, no: addr_hi },
        SliceOwner::Shared,
    );
    let served_addr = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::U32,
        Op::Host(HostOp::SubgroupBroadcast { value: addr_pick, lane: first }),
        SliceOwner::Shared,
    );
    let mut served_data = Vec::with_capacity(orig_data.len());
    for d_lo in orig_data {
        let d_ty = m.values[d_lo.index()].ty;
        let d_hi = high_twin.get(&d_lo).copied().unwrap_or(d_lo);
        let d_pick = push_host_val(
            m,
            half_origin,
            body,
            offset,
            d_ty,
            Op::Select { condition: low, yes: d_lo, no: d_hi },
            SliceOwner::Shared,
        );
        let d_bcast = push_host_val(
            m,
            half_origin,
            body,
            offset,
            d_ty,
            Op::Host(HostOp::SubgroupBroadcast { value: d_pick, lane: first }),
            SliceOwner::Shared,
        );
        served_data.push(d_bcast);
    }
    let elect = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::BOOL,
        Op::Host(HostOp::Elect),
        SliceOwner::Shared,
    );
    m.blocks[body.0].terminator = Terminator::If {
        condition: elect,
        yes: Edge { to: elected, exec: blk_exec },
        no: Edge { to: joined, exec: blk_exec },
    };

    let eff_el = push_host_val(
        m,
        half_origin,
        elected,
        offset,
        Ty::Effect,
        Op::Phi(vec![(EdgeId { from: body, successor: 0 }, eff_b)]),
        SliceOwner::Shared,
    );
    host_access.after = EffectId(eff_el);
    host_access.address = Address::Lds { address: served_addr, offsets };
    host_access.data = Args::new(&served_data);
    host_access.lanes = ExecMask(entry_exec);
    host_access.guard = None;
    m.values[rmw.index()].op = Op::Mem(Box::new(host_access));
    m.values[rmw.index()].guard = None;
    m.blocks[elected.0].instructions.push(rmw);
    let old_val = push_host_val(
        m,
        half_origin,
        elected,
        offset,
        res_ty,
        Op::Loaded(EffectId(rmw)),
        SliceOwner::Shared,
    );

    let zero_res = pair_const(m, half_origin, consts, res_ty, 0);
    let eff_j = push_host_val(
        m,
        half_origin,
        joined,
        offset,
        Ty::Effect,
        Op::Phi(vec![
            (EdgeId { from: elected, successor: 0 }, rmw),
            (EdgeId { from: body, successor: 1 }, eff_b),
        ]),
        SliceOwner::Shared,
    );
    let elected_old = push_host_val(
        m,
        half_origin,
        joined,
        offset,
        res_ty,
        Op::Phi(vec![
            (EdgeId { from: elected, successor: 0 }, old_val),
            (EdgeId { from: body, successor: 1 }, zero_res),
        ]),
        SliceOwner::Shared,
    );
    let bcast_old = push_host_val(
        m,
        half_origin,
        joined,
        offset,
        res_ty,
        Op::Host(HostOp::SubgroupBroadcastFirst { value: elected_old }),
        SliceOwner::Shared,
    );
    let lane = push_host_val(
        m,
        half_origin,
        joined,
        offset,
        Ty::U32,
        Op::Host(HostOp::SubgroupLocalId),
        SliceOwner::Shared,
    );
    let me = push_host_val(
        m,
        half_origin,
        joined,
        offset,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[lane, first])),
        SliceOwner::Shared,
    );
    let not_low = push_host_val(
        m,
        half_origin,
        joined,
        offset,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: low, rhs: None }),
        SliceOwner::Shared,
    );
    let hits_lo = push_host_val(
        m,
        half_origin,
        joined,
        offset,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: me, rhs: Some(low) }),
        SliceOwner::Slice(0),
    );
    let hits_hi = push_host_val(
        m,
        half_origin,
        joined,
        offset,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: me, rhs: Some(not_low) }),
        SliceOwner::Slice(1),
    );

    let eff_c = push_host_val(
        m,
        half_origin,
        cont,
        offset,
        Ty::Effect,
        Op::Phi(vec![(EdgeId { from: joined, successor: 0 }, eff_j)]),
        SliceOwner::Shared,
    );
    let miss_lo = push_host_val(
        m,
        half_origin,
        cont,
        offset,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: hits_lo, rhs: None }),
        SliceOwner::Slice(0),
    );
    let next_rem_lo = push_host_val(
        m,
        half_origin,
        cont,
        offset,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: rem_lo, rhs: Some(miss_lo) }),
        SliceOwner::Slice(0),
    );
    let miss_hi = push_host_val(
        m,
        half_origin,
        cont,
        offset,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: hits_hi, rhs: None }),
        SliceOwner::Slice(1),
    );
    let next_rem_hi = push_host_val(
        m,
        half_origin,
        cont,
        offset,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: rem_hi, rhs: Some(miss_hi) }),
        SliceOwner::Slice(1),
    );
    let next_ret_lo = push_host_val(
        m,
        half_origin,
        cont,
        offset,
        res_ty,
        Op::Select { condition: hits_lo, yes: bcast_old, no: ret_lo },
        SliceOwner::Slice(0),
    );
    let next_ret_hi = push_host_val(
        m,
        half_origin,
        cont,
        offset,
        res_ty,
        Op::Select { condition: hits_hi, yes: bcast_old, no: ret_hi },
        SliceOwner::Slice(1),
    );
    m.values[eff_h.index()].op = Op::Phi(vec![
        (EdgeId { from: pre, successor: 0 }, handoff.entry),
        (EdgeId { from: cont, successor: 0 }, eff_c),
    ]);
    m.values[rem_lo.index()].op = Op::Phi(vec![
        (EdgeId { from: pre, successor: 0 }, active[0]),
        (EdgeId { from: cont, successor: 0 }, next_rem_lo),
    ]);
    m.values[rem_hi.index()].op = Op::Phi(vec![
        (EdgeId { from: pre, successor: 0 }, active[1]),
        (EdgeId { from: cont, successor: 0 }, next_rem_hi),
    ]);
    m.values[ret_lo.index()].op = Op::Phi(vec![
        (EdgeId { from: pre, successor: 0 }, zero_res),
        (EdgeId { from: cont, successor: 0 }, next_ret_lo),
    ]);
    m.values[ret_hi.index()].op = Op::Phi(vec![
        (EdgeId { from: pre, successor: 0 }, zero_res),
        (EdgeId { from: cont, successor: 0 }, next_ret_hi),
    ]);

    let serial_node = StructuredNode::Loop {
        header,
        body: vec![
            StructuredNode::If {
                header: body,
                yes: vec![StructuredNode::Block(elected)],
                no: Vec::new(),
                merge: joined,
            },
            StructuredNode::Block(joined),
            StructuredNode::Continue(cont),
        ],
        exit: Vec::new(),
        continuing: cont,
        merge,
    };
    if !splice_serial_node_in_regions(&mut m.regions, pre, serial_node, merge) {
        return Err(refuse(Phase::Wave, "serial atomic block missing from structured regions"));
    }
    lowered_serial_atomics.push(LoweredSerialAtomic {
        guest_atomic: rmw,
        host_atomic: rmw,
        entry_barrier: handoff.entry,
        exit_barrier: handoff.exit,
        pre,
        header,
        body,
        elected,
        joined,
        continuing: cont,
        merge,
        remaining: [rem_lo, rem_hi],
        returned: [ret_lo, ret_hi],
        low_pred: low,
        served_lane: first,
        elect_pred: elect,
        broadcast_old: bcast_old,
    });
    if let Some(blocks) = ctx.blocks.as_deref_mut() {
        blocks.record_split(pre, merge, ctx.m.blocks.len());
    }
    Ok(merge)
}
