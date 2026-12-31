use crate::v2::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::ir::{
    Address, Args, BoolOp, CmpOp, EffectId, ExecMask, HostOp, IntOp, MemAccess, Module, Op,
    Scalar, Ty, ValueId,
};
use crate::v2::wave::pairs::decompose_lds_addr;
use super::{HalfOrigin, LoweredSerialStore, SliceOwner};
use super::cfg_split::splice_serial_node_in_regions;
use super::lane_pairs::{SerialCtx, insert_host_val_at, pair_const, push_host_val};
use super::serial_stores::Handoff;

pub(super) struct WaterfallStoreInputs {
    pub(super) group: Vec<ValueId>,
    pub(super) offset: usize,
    pub(super) key_shift: Option<u32>,
    pub(super) store_specs: Vec<(ValueId, ValueId, [u16; 2], ValueId, Ty, MemAccess)>,
    pub(super) blk_exec: ExecMask,
    pub(super) pre: BlockId,
    pub(super) merge: BlockId,
    pub(super) active: [ValueId; 2],
    pub(super) handoff: Handoff,
}

pub(super) fn lower_waterfall_store_group(
    ctx: &mut SerialCtx<'_>,
    inputs: WaterfallStoreInputs,
) -> Result<(), V2Error> {
    let m = &mut *ctx.m;
    let uniform = ctx.uniform;
    let half_origin = &mut *ctx.half_origin;
    let high_twin = &mut *ctx.high_twin;
    let lowered_serial_stores = &mut *ctx.lowered_serial_stores;
    let entry_exec = ctx.entry_exec;
    let consts = &mut *ctx.consts;
    let WaterfallStoreInputs {
        group,
        offset,
        key_shift,
        store_specs,
        blk_exec,
        pre,
        merge,
        active,
        handoff,
    } = inputs;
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
    let ballot1 = push_host_val(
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
        Op::Host(HostOp::BallotFindLsb { ballot: ballot1 }),
        SliceOwner::Shared,
    );
    let addr0_lo = store_specs[0].1;
    let addr0_hi = high_twin.get(&addr0_lo).copied().unwrap_or(addr0_lo);
    let cand0 = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::U32,
        Op::Select { condition: low, yes: addr0_lo, no: addr0_hi },
        SliceOwner::Shared,
    );
    let current0 = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::U32,
        Op::Host(HostOp::SubgroupBroadcast { value: cand0, lane: first }),
        SliceOwner::Shared,
    );
    let (_, _, c0) = decompose_lds_addr(m, addr0_lo, uniform);
    let mut currents = vec![current0];
    for &(_, addr_j, _, _, _, _) in &store_specs[1..] {
        let cur_j = if addr_j == addr0_lo {
            current0
        } else if key_shift.is_some() {
            let (_, _, cj) = decompose_lds_addr(m, addr_j, uniform);
            let delta = cj.wrapping_sub(c0);
            if delta == 0 {
                current0
            } else {
                let dk = pair_const(m, half_origin, consts, Ty::U32, u64::from(delta));
                push_host_val(
                    m,
                    half_origin,
                    body,
                    offset,
                    Ty::U32,
                    Op::Int(IntOp::Add, Args::new(&[current0, dk])),
                    SliceOwner::Shared,
                )
            }
        } else {
            let aj_hi = high_twin.get(&addr_j).copied().unwrap_or(addr_j);
            let cand_j = push_host_val(
                m,
                half_origin,
                body,
                offset,
                Ty::U32,
                Op::Select { condition: low, yes: addr_j, no: aj_hi },
                SliceOwner::Shared,
            );
            push_host_val(
                m,
                half_origin,
                body,
                offset,
                Ty::U32,
                Op::Host(HostOp::SubgroupBroadcast { value: cand_j, lane: first }),
                SliceOwner::Shared,
            )
        };
        currents.push(cur_j);
    }

    let (hits_lo, hits_hi) = if let Some(shift) = key_shift {
        let off0 = u64::from(store_specs[0].2[0]);
        let shift_c = pair_const(m, half_origin, consts, Ty::U32, u64::from(shift));
        let mut field = |m: &mut Module, half_origin: &mut Vec<HalfOrigin>, x: ValueId, owner: SliceOwner| {
            let byte = if off0 == 0 {
                x
            } else {
                let ok = pair_const(m, half_origin, consts, Ty::U32, off0);
                push_host_val(
                    m,
                    half_origin,
                    body,
                    offset,
                    Ty::U32,
                    Op::Int(IntOp::Add, Args::new(&[x, ok])),
                    owner,
                )
            };
            push_host_val(
                m,
                half_origin,
                body,
                offset,
                Ty::U32,
                Op::Int(IntOp::Lshr, Args::new(&[byte, shift_c])),
                owner,
            )
        };
        let target = field(m, half_origin, current0, SliceOwner::Shared);
        let own_lo = field(m, half_origin, addr0_lo, SliceOwner::Slice(0));
        let same_lo = push_host_val(
            m,
            half_origin,
            body,
            offset,
            Ty::BOOL,
            Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[own_lo, target])),
            SliceOwner::Slice(0),
        );
        let h_lo = push_host_val(
            m,
            half_origin,
            body,
            offset,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: rem_lo, rhs: Some(same_lo) }),
            SliceOwner::Slice(0),
        );
        let own_hi = field(m, half_origin, addr0_hi, SliceOwner::Slice(1));
        let same_hi = push_host_val(
            m,
            half_origin,
            body,
            offset,
            Ty::BOOL,
            Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[own_hi, target])),
            SliceOwner::Slice(1),
        );
        let h_hi = push_host_val(
            m,
            half_origin,
            body,
            offset,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: rem_hi, rhs: Some(same_hi) }),
            SliceOwner::Slice(1),
        );
        (h_lo, h_hi)
    } else {
        let lane = push_host_val(
            m,
            half_origin,
            body,
            offset,
            Ty::U32,
            Op::Host(HostOp::SubgroupLocalId),
            SliceOwner::Shared,
        );
        let me = push_host_val(
            m,
            half_origin,
            body,
            offset,
            Ty::BOOL,
            Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[lane, first])),
            SliceOwner::Shared,
        );
        let not_low = push_host_val(
            m,
            half_origin,
            body,
            offset,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: low, rhs: None }),
            SliceOwner::Shared,
        );
        let me_lo = push_host_val(
            m,
            half_origin,
            body,
            offset,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: me, rhs: Some(low) }),
            SliceOwner::Slice(0),
        );
        let h_lo = push_host_val(
            m,
            half_origin,
            body,
            offset,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: rem_lo, rhs: Some(me_lo) }),
            SliceOwner::Slice(0),
        );
        let me_hi = push_host_val(
            m,
            half_origin,
            body,
            offset,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: me, rhs: Some(not_low) }),
            SliceOwner::Slice(1),
        );
        let h_hi = push_host_val(
            m,
            half_origin,
            body,
            offset,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: rem_hi, rhs: Some(me_hi) }),
            SliceOwner::Slice(1),
        );
        (h_lo, h_hi)
    };

    let upper = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::BOOL,
        Op::Host(HostOp::SubgroupAnyBool { pred: hits_hi }),
        SliceOwner::Shared,
    );
    let from = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::BOOL,
        Op::Select { condition: upper, yes: hits_hi, no: hits_lo },
        SliceOwner::Shared,
    );
    let ballot2 = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::V(Scalar::U32, 4),
        Op::Host(HostOp::SubgroupBallot { pred: from }),
        SliceOwner::Shared,
    );
    let source = push_host_val(
        m,
        half_origin,
        body,
        offset,
        Ty::U32,
        Op::Host(HostOp::BallotFindMsb { ballot: ballot2 }),
        SliceOwner::Shared,
    );
    let mut served_datas = Vec::with_capacity(store_specs.len());
    for &(_, _, _, data, ty, _) in &store_specs {
        let d_hi = high_twin.get(&data).copied().unwrap_or(data);
        let picked = push_host_val(
            m,
            half_origin,
            body,
            offset,
            ty,
            Op::Select { condition: upper, yes: d_hi, no: data },
            SliceOwner::Shared,
        );
        let served = push_host_val(
            m,
            half_origin,
            body,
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
    let mut cur_eff = eff_el;
    let mut host_stores = Vec::with_capacity(store_specs.len());
    for (((sid, _, offsets, _, _, mut access), cur_addr), served) in
        store_specs.into_iter().zip(currents).zip(served_datas)
    {
        access.after = EffectId(cur_eff);
        access.address = Address::Lds { address: cur_addr, offsets };
        access.data = Args::new(&[served]);
        access.lanes = ExecMask(entry_exec);
        access.guard = None;
        m.values[sid.index()].op = Op::Mem(Box::new(access));
        m.values[sid.index()].guard = None;
        m.blocks[elected.0].instructions.push(sid);
        cur_eff = sid;
        host_stores.push(sid);
    }
    let eff_j = push_host_val(
        m,
        half_origin,
        joined,
        offset,
        Ty::Effect,
        Op::Phi(vec![
            (EdgeId { from: elected, successor: 0 }, cur_eff),
            (EdgeId { from: body, successor: 1 }, eff_b),
        ]),
        SliceOwner::Shared,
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
        return Err(refuse(Phase::Wave, "serial store block missing from structured regions"));
    }
    lowered_serial_stores.push(LoweredSerialStore {
        guest_stores: group,
        host_stores,
        entry_barrier: handoff.entry,
        exit_barrier: handoff.exit,
        pre,
        header: Some(header),
        body: Some(body),
        elected,
        joined,
        continuing: Some(cont),
        merge,
        remaining: [rem_lo, rem_hi],
        hits: Some([hits_lo, hits_hi]),
        source_lane: source,
        elect_pred: elect,
        key_shift,
        uniform: false,
    });
    Ok(())
}
