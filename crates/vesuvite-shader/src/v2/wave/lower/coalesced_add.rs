use crate::v2::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, WaveModel, refuse};
use crate::v2::host::{HostModule, SliceOwner};
use crate::v2::ir::{
    Address, Args, AtomicOp, BoolOp, CmpOp, EffectId, ExecMask, FxMap, FxSet, HostOp, IntOp, MemOp,
    MemSpace, Op, Scalar, Ty, ValueId,
};
use crate::v2::schedule::predicate_parts;
use crate::v2::wave::pairs::PairPlan;
#[cfg(test)]
use crate::v2::wave::pairs::coalescable;
use super::ballot_add::{BallotAdd, lower_ballot_add, note_address_loop, plan_keys};
use super::cfg_split::{
    BlockRemapTracker, ensure_not_loop_header_host, note_host_block_split,
    splice_serial_node_in_regions, split_host_block_at,
};
use super::exchange_sites::LoweringConsts;
#[cfg(test)]
use super::lane_pairs::may_be_absent_for_size;
use super::lane_pairs::{
    build_lane_bit_predicates, entry_exec_of, host_const_locked, insert_host_val_locked,
    push_host_val_locked,
};
use super::region_edits::replace_pre_with_if_in_regions;
use super::serial_stores::Handoff;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::v2) struct LoweredCoalescedAdd {
    pub host_atomic: ValueId,
    /// The high half's own atomic, where each half has one.
    pub high_atomic: Option<ValueId>,
    #[cfg(test)]
    pub uniform: bool,
    #[cfg(test)]
    pub returned: [ValueId; 2],
}

#[cfg(test)]
pub(in crate::v2) fn lower_coalesced_adds(host: &mut HostModule) -> Result<(), V2Error> {
    if host.model != WaveModel::LanePairs || host.half_origin.is_empty() {
        return Ok(());
    }
    let targets: FxSet<ValueId> = (0..host.module.values.len())
        .map(|i| ValueId(i as u32))
        .filter(|&id| !host.is_lowered_serial_effect(id) && coalescable(&host.module, id))
        .collect();
    if targets.is_empty() {
        return Ok(());
    }
    let may_be_absent = [
        may_be_absent_for_size(host.module.workgroup_size, false),
        may_be_absent_for_size(host.module.workgroup_size, true),
    ];
    lower_coalesced_targets(host, &targets, may_be_absent, None)?;
    Ok(())
}

#[cfg(test)]
pub(in crate::v2) fn lower_coalesced_adds_for(
    host: &mut HostModule,
    pairs: &PairPlan,
) -> Result<Vec<LoweredCoalescedAdd>, V2Error> {
    lower_coalesced_adds_tracked(host, pairs, None)
}

pub(super) fn lower_coalesced_adds_tracked(
    host: &mut HostModule,
    pairs: &PairPlan,
    blocks: Option<&mut BlockRemapTracker>,
) -> Result<Vec<LoweredCoalescedAdd>, V2Error> {
    if host.model != WaveModel::LanePairs || host.half_origin.is_empty() || pairs.coalesced.is_empty() {
        return Ok(Vec::new());
    }
    let guest_set: FxSet<ValueId> = pairs.coalesced.iter().copied().collect();
    let targets: FxSet<ValueId> = (0..host.module.values.len())
        .map(|i| ValueId(i as u32))
        .filter(|&id| {
            !host.is_lowered_serial_effect(id)
                && (guest_set.contains(&id) || host.guest_key(id).is_some_and(|g| guest_set.contains(&g)))
        })
        .collect();
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    let may_be_absent = [pairs.may_be_absent(false), pairs.may_be_absent(true)];
    lower_coalesced_targets(host, &targets, may_be_absent, blocks)
}

fn lower_coalesced_targets(
    host: &mut HostModule,
    targets: &FxSet<ValueId>,
    may_be_absent: [bool; 2],
    mut blocks: Option<&mut BlockRemapTracker>,
) -> Result<Vec<LoweredCoalescedAdd>, V2Error> {
    let orig_blocks = host.module.blocks.len();
    let mut jobs_by_block: Vec<(BlockId, Vec<ValueId>)> = Vec::new();
    for bi in 0..orig_blocks {
        let jobs: Vec<ValueId> = host.module.blocks[bi]
            .instructions
            .iter()
            .copied()
            .filter(|id| targets.contains(id))
            .collect();
        if !jobs.is_empty() {
            jobs_by_block.push((BlockId(bi), jobs));
        }
    }
    if jobs_by_block.is_empty() {
        return Ok(Vec::new());
    }
    let mut loaded_by_effect: FxMap<ValueId, ValueId> = FxMap::with_capacity_and_hasher(targets.len(), Default::default());
    for (i, v) in host.module.values.iter().enumerate() {
        let id = ValueId(i as u32);
        if let Op::Loaded(EffectId(e)) = v.op
            && targets.contains(&e)
            && host.origin_of(id).is_none_or(|o| o.owner != SliceOwner::Slice(1))
        {
            loaded_by_effect.entry(e).or_insert(id);
        }
    }
    let entry_exec = entry_exec_of(&host.module)?;
    let mut consts = LoweringConsts::default();
    let mut lowered = Vec::with_capacity(targets.len());
    for (orig_block, jobs) in jobs_by_block {
        let mut cur_block = ensure_not_loop_header_host(host, orig_block, blocks.as_deref_mut())?;
        for rmw in jobs {
            let loaded_lo = loaded_by_effect.get(&rmw).copied();
            let (merge, rec) = lower_one_coalesced_add(host, &mut consts, entry_exec, may_be_absent, cur_block, rmw, loaded_lo, blocks.as_deref_mut())?;
            lowered.push(rec);
            cur_block = merge;
        }
    }
    Ok(lowered)
}

fn remove_from_blocks(host: &mut HostModule, id: ValueId) {
    for b in &mut host.module.blocks {
        if let Some(p) = b.instructions.iter().position(|&x| x == id) {
            b.instructions.remove(p);
            break;
        }
    }
}

fn bind_twin_if_compatible(host: &mut HostModule, lo: ValueId, hi: ValueId) {
    if let (Some(lo_o), Some(hi_o)) = (host.origin_of(lo), host.origin_of(hi))
        && lo_o.owner == SliceOwner::Slice(0)
        && hi_o.owner == SliceOwner::Slice(1)
        && lo_o.guest == hi_o.guest
    {
        host.high_twin.insert(lo, hi);
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_one_coalesced_add(
    host: &mut HostModule,
    consts: &mut LoweringConsts,
    entry_exec: ValueId,
    may_be_absent: [bool; 2],
    cur_block: BlockId,
    rmw: ValueId,
    loaded_lo: Option<ValueId>,
    blocks: Option<&mut BlockRemapTracker>,
) -> Result<(BlockId, LoweredCoalescedAdd), V2Error> {
    if !host.converges {
        return Err(refuse(Phase::Wave, "coalesced add without a certified reconvergence mode"));
    }
    let words = host.module.lds_bytes / 4;
    if words == 0 {
        return Err(refuse(Phase::Wave, "LDS access without an LDS allocation"));
    }
    let offset = host.module.values[rmw.index()].offset;
    let (masks, guard) = predicate_parts(&host.module, rmw);
    let Op::Mem(orig_a) = &host.module.values[rmw.index()].op else {
        return Err(refuse(Phase::Wave, "coalesced add without Mem op"));
    };
    if orig_a.space != MemSpace::Lds
        || !matches!(orig_a.op, MemOp::Atomic { op: AtomicOp::Add, returns: true })
        || orig_a.result != Some(Ty::U32)
    {
        return Err(refuse(Phase::Wave, "coalesced add that is not a 32-bit returning LDS add"));
    }
    let (Address::Lds { address: addr_lo, offsets }, &[src_lo]) = (&orig_a.address, orig_a.data.as_slice()) else {
        return Err(refuse(Phase::Wave, "coalesced add without an LDS address and one source"));
    };
    let (addr_lo, offsets) = (*addr_lo, *offsets);
    if host.module.values[src_lo.index()].ty != Ty::U32 {
        return Err(refuse(Phase::Wave, "coalesced add that is not a 32-bit add"));
    }
    let prev_eff = orig_a.after.0;
    let mut host_access = (**orig_a).clone();
    let src_hi = host.try_high_of(src_lo)?;
    let addr_hi = host.try_high_of(addr_lo)?;
    let is_uniform = host.origin_of(addr_lo).is_some_and(|o| o.owner == SliceOwner::Shared);
    let loaded_hi = loaded_lo.and_then(|lo| host.high_twin.get(&lo).copied());

    let anchor_pos = host.module.blocks[cur_block.0]
        .instructions
        .iter()
        .position(|&x| x == rmw)
        .ok_or_else(|| refuse(Phase::Wave, "coalesced add missing from block"))?;
    let pre = cur_block;
    let blk_exec = host.module.blocks[pre.0].exec;
    let merge = split_host_block_at(host, pre, anchor_pos);

    for id in [loaded_lo, loaded_hi].into_iter().flatten() {
        remove_from_blocks(host, id);
    }

    let mut pre_end = host.module.blocks[pre.0].instructions.len();
    let active = build_lane_bit_predicates(
        host, consts, may_be_absent, pre, &mut pre_end, offset, &masks, guard,
    )?;
    let zero = host_const_locked(host, consts, Ty::U32, 0);
    let two = host_const_locked(host, consts, Ty::U32, 2);
    let words_c = host_const_locked(host, consts, Ty::U32, u64::from(words));
    let off0 = (offsets[0] != 0).then(|| host_const_locked(host, consts, Ty::U32, u64::from(offsets[0])));

    let keys = if is_uniform { None } else {
        plan_keys(host, [addr_lo, addr_hi], [src_lo, src_hi], words)
            .map_err(|reason| note_address_loop(host, rmw, reason))
            .ok()
    };
    let mut high_atomic = None;

    let handoff = Handoff::open(&mut host.module, &mut host.half_origin, pre, offset, prev_eff, rmw);

    let returned = if is_uniform {
        let byte = match off0 {
            Some(o) => push_host_val_locked(host, pre, offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[addr_lo, o])), SliceOwner::Shared),
            None => addr_lo,
        };
        let dword = push_host_val_locked(host, pre, offset, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[byte, two])), SliceOwner::Shared);
        let ok = push_host_val_locked(
            host, pre, offset, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[dword, words_c])), SliceOwner::Shared,
        );
        let mut halves = [(ValueId(0), ValueId(0)); 2];
        for k in 0..2usize {
            let owner = SliceOwner::Slice(k as u8);
            let src_k = if k == 0 { src_lo } else { src_hi };
            let live_k = push_host_val_locked(
                host, pre, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: active[k], rhs: Some(ok) }), owner,
            );
            let term_k = push_host_val_locked(
                host, pre, offset, Ty::U32, Op::Select { condition: live_k, yes: src_k, no: zero }, owner,
            );
            let prefix_k = push_host_val_locked(
                host, pre, offset, Ty::U32, Op::Host(HostOp::SubgroupIAdd { scan: true, value: term_k }), owner,
            );
            let sum_k = push_host_val_locked(
                host, pre, offset, Ty::U32, Op::Host(HostOp::SubgroupIAdd { scan: false, value: term_k }), SliceOwner::Shared,
            );
            halves[k] = (prefix_k, sum_k);
        }
        let [(low_prefix, low_sum), (high_prefix, high_sum)] = halves;
        let total = push_host_val_locked(host, pre, offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[low_sum, high_sum])), SliceOwner::Shared);
        let any_act = push_host_val_locked(
            host, pre, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: active[0], rhs: Some(active[1]) }), SliceOwner::Shared,
        );
        let any = push_host_val_locked(host, pre, offset, Ty::BOOL, Op::Host(HostOp::SubgroupAnyBool { pred: any_act }), SliceOwner::Shared);
        let elect = push_host_val_locked(host, pre, offset, Ty::BOOL, Op::Host(HostOp::Elect), SliceOwner::Shared);
        let pred = push_host_val_locked(
            host, pre, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: elect, rhs: Some(any) }), SliceOwner::Shared,
        );

        let elected = BlockId(host.module.blocks.len());
        host.module.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Jump(Edge { to: merge, exec: blk_exec })));
        host.module.blocks[pre.0].terminator = Terminator::If {
            condition: pred,
            yes: Edge { to: elected, exec: blk_exec },
            no: Edge { to: merge, exec: blk_exec },
        };

        let eff_m = insert_host_val_locked(host, merge, 0, offset, Ty::Effect, Op::Phi(Vec::new()), SliceOwner::Shared);

        let eff_el = push_host_val_locked(
            host, elected, offset, Ty::Effect, Op::Phi(vec![(EdgeId { from: pre, successor: 0 }, handoff.entry)]), SliceOwner::Shared,
        );
        host_access.after = EffectId(eff_el);
        host_access.address = Address::Lds { address: addr_lo, offsets };
        host_access.data = Args::new(&[total]);
        host_access.lanes = ExecMask(entry_exec);
        host_access.guard = None;
        host.module.values[rmw.index()].op = Op::Mem(Box::new(host_access));
        host.module.values[rmw.index()].guard = None;
        host.module.blocks[elected.0].instructions.push(rmw);
        let old_val = push_host_val_locked(host, elected, offset, Ty::U32, Op::Loaded(EffectId(rmw)), SliceOwner::Shared);

        host.module.values[eff_m.index()].op = Op::Phi(vec![
            (EdgeId { from: elected, successor: 0 }, rmw),
            (EdgeId { from: pre, successor: 1 }, handoff.entry),
        ]);
        let mut mpos = 1;
        let elected_old = insert_host_val_locked(
            host, merge, mpos, offset, Ty::U32,
            Op::Phi(vec![(EdgeId { from: elected, successor: 0 }, old_val), (EdgeId { from: pre, successor: 1 }, zero)]),
            SliceOwner::Shared,
        );
        mpos += 1;
        handoff.close(&mut host.module, merge, eff_m);
        mpos += 1;
        let base = insert_host_val_locked(host, merge, mpos, offset, Ty::U32, Op::Host(HostOp::SubgroupBroadcastFirst { value: elected_old }), SliceOwner::Shared);
        mpos += 1;
        let low_res = insert_host_val_locked(host, merge, mpos, offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[base, low_prefix])), SliceOwner::Slice(0));
        mpos += 1;
        let past_low = insert_host_val_locked(host, merge, mpos, offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[base, low_sum])), SliceOwner::Shared);
        mpos += 1;
        let high_res = insert_host_val_locked(host, merge, mpos, offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[past_low, high_prefix])), SliceOwner::Slice(1));
        mpos += 1;
        let low_sel_op = Op::Select { condition: active[0], yes: low_res, no: zero };
        let low_final = match loaded_lo {
            Some(id) => {
                host.module.values[id.index()].op = low_sel_op;
                host.module.values[id.index()].guard = None;
                host.module.blocks[merge.0].instructions.insert(mpos, id);
                id
            }
            None => insert_host_val_locked(host, merge, mpos, offset, Ty::U32, low_sel_op, SliceOwner::Slice(0)),
        };
        mpos += 1;
        let high_sel_op = Op::Select { condition: active[1], yes: high_res, no: zero };
        let high_final = match loaded_hi {
            Some(id) => {
                host.module.values[id.index()].op = high_sel_op;
                host.module.values[id.index()].guard = None;
                host.module.blocks[merge.0].instructions.insert(mpos, id);
                id
            }
            None => insert_host_val_locked(host, merge, mpos, offset, Ty::U32, high_sel_op, SliceOwner::Slice(1)),
        };
        bind_twin_if_compatible(host, low_final, high_final);
        let if_node = StructuredNode::If {
            header: pre,
            yes: vec![StructuredNode::Block(elected)],
            no: Vec::new(),
            merge,
        };
        if !replace_pre_with_if_in_regions(&mut host.module.regions, pre, if_node, merge) {
            return Err(refuse(Phase::Wave, "coalesced add block missing from structured regions"));
        }
        note_host_block_split(host, pre, &[merge, elected], merge, blocks);
        [low_final, high_final]
    } else if let Some(keys) = keys {
        let add = BallotAdd {
            rmw,
            access: host_access,
            address: [addr_lo, addr_hi],
            offsets,
            added: [src_lo, src_hi],
            active,
            loaded: [loaded_lo, loaded_hi],
            keys,
        };
        let (atomics, results) = lower_ballot_add(host, consts, entry_exec, pre, merge, handoff, add, blocks)?;
        bind_twin_if_compatible(host, results[0], results[1]);
        high_atomic = Some(atomics[1]);
        results
    } else {
        let one = host_const_locked(host, consts, Ty::U32, 1);
        let max_rounds = host_const_locked(host, consts, Ty::U32, u64::from(host.module.guest.lanes()));
        let header = BlockId(host.module.blocks.len());
        let guard_blk = BlockId(header.0 + 1);
        let exit_brk = BlockId(header.0 + 2);
        let body = BlockId(header.0 + 3);
        let elected = BlockId(header.0 + 4);
        let joined = BlockId(header.0 + 5);
        let cont = BlockId(header.0 + 6);
        host.module.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Jump(Edge { to: guard_blk, exec: blk_exec })));
        host.module.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Return));
        host.module.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Break(Edge { to: merge, exec: blk_exec })));
        host.module.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Return));
        host.module.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Jump(Edge { to: joined, exec: blk_exec })));
        host.module.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Jump(Edge { to: cont, exec: blk_exec })));
        host.module.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Continue(Edge { to: header, exec: blk_exec })));
        host.module.blocks[pre.0].terminator = Terminator::Jump(Edge { to: header, exec: blk_exec });

        let eff_h = push_host_val_locked(host, header, offset, Ty::Effect, Op::Phi(Vec::new()), SliceOwner::Shared);
        let iter = push_host_val_locked(host, header, offset, Ty::U32, Op::Phi(Vec::new()), SliceOwner::Shared);
        let rem_lo = push_host_val_locked(host, header, offset, Ty::BOOL, Op::Phi(Vec::new()), SliceOwner::Slice(0));
        let rem_hi = push_host_val_locked(host, header, offset, Ty::BOOL, Op::Phi(Vec::new()), SliceOwner::Slice(1));
        let ret_lo = match loaded_lo {
            Some(id) => {
                host.module.values[id.index()].op = Op::Phi(Vec::new());
                host.module.values[id.index()].guard = None;
                host.module.blocks[header.0].instructions.push(id);
                id
            }
            None => push_host_val_locked(host, header, offset, Ty::U32, Op::Phi(Vec::new()), SliceOwner::Slice(0)),
        };
        let ret_hi = match loaded_hi {
            Some(id) => {
                host.module.values[id.index()].op = Op::Phi(Vec::new());
                host.module.values[id.index()].guard = None;
                host.module.blocks[header.0].instructions.push(id);
                id
            }
            None => push_host_val_locked(host, header, offset, Ty::U32, Op::Phi(Vec::new()), SliceOwner::Slice(1)),
        };
        bind_twin_if_compatible(host, ret_lo, ret_hi);

        let eff_g = push_host_val_locked(
            host, guard_blk, offset, Ty::Effect, Op::Phi(vec![(EdgeId { from: header, successor: 0 }, eff_h)]), SliceOwner::Shared,
        );
        let left = push_host_val_locked(
            host, guard_blk, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: rem_lo, rhs: Some(rem_hi) }), SliceOwner::Shared,
        );
        let any = push_host_val_locked(host, guard_blk, offset, Ty::BOOL, Op::Host(HostOp::SubgroupAnyBool { pred: left }), SliceOwner::Shared);
        let in_bound = push_host_val_locked(
            host, guard_blk, offset, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[iter, max_rounds])), SliceOwner::Shared,
        );
        let keep_go = push_host_val_locked(
            host, guard_blk, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: any, rhs: Some(in_bound) }), SliceOwner::Shared,
        );
        host.module.blocks[guard_blk.0].terminator = Terminator::If {
            condition: keep_go,
            yes: Edge { to: body, exec: blk_exec },
            no: Edge { to: exit_brk, exec: blk_exec },
        };

        let eff_x = push_host_val_locked(
            host, exit_brk, offset, Ty::Effect, Op::Phi(vec![(EdgeId { from: guard_blk, successor: 1 }, eff_g)]), SliceOwner::Shared,
        );
        let eff_m = insert_host_val_locked(
            host, merge, 0, offset, Ty::Effect, Op::Phi(vec![(EdgeId { from: exit_brk, successor: 0 }, eff_x)]), SliceOwner::Shared,
        );
        handoff.close(&mut host.module, merge, eff_m);

        let eff_b = push_host_val_locked(
            host, body, offset, Ty::Effect, Op::Phi(vec![(EdgeId { from: guard_blk, successor: 0 }, eff_g)]), SliceOwner::Shared,
        );
        let ballot = push_host_val_locked(host, body, offset, Ty::V(Scalar::U32, 4), Op::Host(HostOp::SubgroupBallot { pred: left }), SliceOwner::Shared);
        let first = push_host_val_locked(host, body, offset, Ty::U32, Op::Host(HostOp::BallotFindLsb { ballot }), SliceOwner::Shared);
        let cand = push_host_val_locked(host, body, offset, Ty::U32, Op::Select { condition: rem_lo, yes: addr_lo, no: addr_hi }, SliceOwner::Shared);
        let current = push_host_val_locked(host, body, offset, Ty::U32, Op::Host(HostOp::SubgroupBroadcast { value: cand, lane: first }), SliceOwner::Shared);
        let cur_byte = match off0 {
            Some(o) => push_host_val_locked(host, body, offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[current, o])), SliceOwner::Shared),
            None => current,
        };
        let target = push_host_val_locked(host, body, offset, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[cur_byte, two])), SliceOwner::Shared);
        let ok = push_host_val_locked(
            host, body, offset, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[target, words_c])), SliceOwner::Shared,
        );
        let mut hits = [ValueId(0); 2];
        let mut halves = [(ValueId(0), ValueId(0)); 2];
        for k in 0..2usize {
            let owner = SliceOwner::Slice(k as u8);
            let (addr_k, rem_k, src_k) = if k == 0 { (addr_lo, rem_lo, src_lo) } else { (addr_hi, rem_hi, src_hi) };
            let own_byte = match off0 {
                Some(o) => push_host_val_locked(host, body, offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[addr_k, o])), owner),
                None => addr_k,
            };
            let own_k = push_host_val_locked(host, body, offset, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[own_byte, two])), owner);
            let same_k = push_host_val_locked(
                host, body, offset, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[own_k, target])), owner,
            );
            let hits_k = push_host_val_locked(
                host, body, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: rem_k, rhs: Some(same_k) }), owner,
            );
            let live_k = push_host_val_locked(
                host, body, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: hits_k, rhs: Some(ok) }), owner,
            );
            let term_k = push_host_val_locked(host, body, offset, Ty::U32, Op::Select { condition: live_k, yes: src_k, no: zero }, owner);
            let prefix_k = push_host_val_locked(host, body, offset, Ty::U32, Op::Host(HostOp::SubgroupIAdd { scan: true, value: term_k }), owner);
            let sum_k = push_host_val_locked(
                host, body, offset, Ty::U32, Op::Host(HostOp::SubgroupIAdd { scan: false, value: term_k }), SliceOwner::Shared,
            );
            hits[k] = hits_k;
            halves[k] = (prefix_k, sum_k);
        }
        let [(low_prefix, low_sum), (high_prefix, high_sum)] = halves;
        let total = push_host_val_locked(host, body, offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[low_sum, high_sum])), SliceOwner::Shared);
        let hits_any = push_host_val_locked(
            host, body, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: hits[0], rhs: Some(hits[1]) }), SliceOwner::Shared,
        );
        let round_any = push_host_val_locked(host, body, offset, Ty::BOOL, Op::Host(HostOp::SubgroupAnyBool { pred: hits_any }), SliceOwner::Shared);
        let elect = push_host_val_locked(host, body, offset, Ty::BOOL, Op::Host(HostOp::Elect), SliceOwner::Shared);
        let round_pred = push_host_val_locked(
            host, body, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: elect, rhs: Some(round_any) }), SliceOwner::Shared,
        );
        host.module.blocks[body.0].terminator = Terminator::If {
            condition: round_pred,
            yes: Edge { to: elected, exec: blk_exec },
            no: Edge { to: joined, exec: blk_exec },
        };

        let eff_el = push_host_val_locked(
            host, elected, offset, Ty::Effect, Op::Phi(vec![(EdgeId { from: body, successor: 0 }, eff_b)]), SliceOwner::Shared,
        );
        host_access.after = EffectId(eff_el);
        host_access.address = Address::Lds { address: current, offsets };
        host_access.data = Args::new(&[total]);
        host_access.lanes = ExecMask(entry_exec);
        host_access.guard = None;
        host.module.values[rmw.index()].op = Op::Mem(Box::new(host_access));
        host.module.values[rmw.index()].guard = None;
        host.module.blocks[elected.0].instructions.push(rmw);
        let old_val = push_host_val_locked(host, elected, offset, Ty::U32, Op::Loaded(EffectId(rmw)), SliceOwner::Shared);

        let eff_j = push_host_val_locked(
            host, joined, offset, Ty::Effect,
            Op::Phi(vec![(EdgeId { from: elected, successor: 0 }, rmw), (EdgeId { from: body, successor: 1 }, eff_b)]),
            SliceOwner::Shared,
        );
        let elected_old = push_host_val_locked(
            host, joined, offset, Ty::U32,
            Op::Phi(vec![(EdgeId { from: elected, successor: 0 }, old_val), (EdgeId { from: body, successor: 1 }, zero)]),
            SliceOwner::Shared,
        );
        let base = push_host_val_locked(host, joined, offset, Ty::U32, Op::Host(HostOp::SubgroupBroadcastFirst { value: elected_old }), SliceOwner::Shared);
        let low_res = push_host_val_locked(host, joined, offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[base, low_prefix])), SliceOwner::Slice(0));
        let past_low = push_host_val_locked(host, joined, offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[base, low_sum])), SliceOwner::Shared);
        let high_res = push_host_val_locked(host, joined, offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[past_low, high_prefix])), SliceOwner::Slice(1));

        let eff_c = push_host_val_locked(
            host, cont, offset, Ty::Effect, Op::Phi(vec![(EdgeId { from: joined, successor: 0 }, eff_j)]), SliceOwner::Shared,
        );
        let next_iter = push_host_val_locked(host, cont, offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[iter, one])), SliceOwner::Shared);
        let miss_lo = push_host_val_locked(host, cont, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: hits[0], rhs: None }), SliceOwner::Slice(0));
        let next_rem_lo = push_host_val_locked(host, cont, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: rem_lo, rhs: Some(miss_lo) }), SliceOwner::Slice(0));
        let miss_hi = push_host_val_locked(host, cont, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: hits[1], rhs: None }), SliceOwner::Slice(1));
        let next_rem_hi = push_host_val_locked(host, cont, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: rem_hi, rhs: Some(miss_hi) }), SliceOwner::Slice(1));
        let next_ret_lo = push_host_val_locked(host, cont, offset, Ty::U32, Op::Select { condition: hits[0], yes: low_res, no: ret_lo }, SliceOwner::Slice(0));
        let next_ret_hi = push_host_val_locked(host, cont, offset, Ty::U32, Op::Select { condition: hits[1], yes: high_res, no: ret_hi }, SliceOwner::Slice(1));

        host.module.values[eff_h.index()].op = Op::Phi(vec![(EdgeId { from: pre, successor: 0 }, handoff.entry), (EdgeId { from: cont, successor: 0 }, eff_c)]);
        host.module.values[iter.index()].op = Op::Phi(vec![(EdgeId { from: pre, successor: 0 }, zero), (EdgeId { from: cont, successor: 0 }, next_iter)]);
        host.module.values[rem_lo.index()].op = Op::Phi(vec![(EdgeId { from: pre, successor: 0 }, active[0]), (EdgeId { from: cont, successor: 0 }, next_rem_lo)]);
        host.module.values[rem_hi.index()].op = Op::Phi(vec![(EdgeId { from: pre, successor: 0 }, active[1]), (EdgeId { from: cont, successor: 0 }, next_rem_hi)]);
        host.module.values[ret_lo.index()].op = Op::Phi(vec![(EdgeId { from: pre, successor: 0 }, zero), (EdgeId { from: cont, successor: 0 }, next_ret_lo)]);
        host.module.values[ret_hi.index()].op = Op::Phi(vec![(EdgeId { from: pre, successor: 0 }, zero), (EdgeId { from: cont, successor: 0 }, next_ret_hi)]);

        let loop_node = StructuredNode::Loop {
            header,
            body: vec![
                StructuredNode::If {
                    header: guard_blk,
                    yes: Vec::new(),
                    no: vec![StructuredNode::Break(exit_brk)],
                    merge: body,
                },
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
        if !splice_serial_node_in_regions(&mut host.module.regions, pre, loop_node, merge) {
            return Err(refuse(Phase::Wave, "coalesced add block missing from structured regions"));
        }
        note_host_block_split(host, pre, &[merge, header, guard_blk, exit_brk, body, elected, joined, cont], merge, blocks);
        [ret_lo, ret_hi]
    };

    #[cfg(not(test))]
    let _ = returned;
    Ok((
        merge,
        LoweredCoalescedAdd {
            host_atomic: rmw,
            high_atomic,
            #[cfg(test)]
            uniform: is_uniform,
            #[cfg(test)]
            returned,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::contracts::{WaveLowering, WavePlan};
    use crate::v2::ir::{Module, SysValue, Width};
    use crate::v2::wave::Wave;
    use crate::v2::wave::build::*;
    use super::super::lane_pairs::{lower_lane_pairs, verify_single_owner_postconditions};

    fn raw_lane_pairs_host(m: Module) -> (HostModule, PairPlan) {
        let mut target = caps(Width::W32, true);
        target.zero_init_workgroup_memory = true;
        let mut o = options(target);
        o.pair_lanes = true;
        let plan = WavePlan::seal(Wave.lower(m, o).unwrap());
        let pairs = plan.guest_route().pairs.clone().unwrap();
        let mut guest = super::super::clone_module(plan.guest());
        let lp = lower_lane_pairs(&mut guest, &pairs).unwrap();
        let exec = plan.guest_execution();
        let host = HostModule {
            module: guest,
            width: exec.effective,
            model: exec.model,
            physical: exec.physical,
            chunks: 1,
            converges: exec.collectives_converge(),
            scratch: None,
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin: lp.half_origin,
            high_twin: lp.high_twin,
            lowered_serial_stores: lp.lowered_serial_stores,
            lowered_serial_atomics: lp.lowered_serial_atomics,
            mem_meta: Default::default(),
            lowering_meta: Default::default(),
        };
        (host, pairs)
    }

    fn lower_pairs_host(m: Module) -> (HostModule, PairPlan) {
        let mut target = caps(Width::W32, true);
        target.zero_init_workgroup_memory = true;
        let mut o = options(target);
        o.pair_lanes = true;
        let plan = WavePlan::seal(Wave.lower(m, o).unwrap());
        let pairs = plan.guest_route().pairs.clone().unwrap();
        let host = super::super::lower(
            super::super::clone_module(plan.guest()),
            plan.guest_execution(),
            plan.guest_route(),
        )
        .unwrap();
        (host, pairs)
    }

    #[test]
    fn uniform_coalesced_add_lowers_and_verifies() {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let k2 = b.value(0, Ty::U32, Op::Bits(2));
        let add = b.effect(0, |a| lds_atomic_add(a, zero, lid));
        let old = b.value(0, Ty::U32, Op::Loaded(EffectId(add)));
        let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
        b.effect(0, |a| lds_store(a, off, old));
        b.m.lds_bytes = 512;
        b.m.verify().unwrap();

        let (mut raw, pairs) = raw_lane_pairs_host(super::super::clone_module(&b.m));
        assert_eq!(pairs.coalesced.len(), 1);
        let lowered = lower_coalesced_adds_for(&mut raw, &pairs).unwrap();
        assert_eq!(lowered.len(), 1);
        assert!(lowered[0].uniform);
        assert!(raw.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::SubgroupIAdd { scan: true, .. }))));
        assert!(raw.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::SubgroupIAdd { scan: false, .. }))));
        raw.verify().unwrap();

        let (host, _) = lower_pairs_host(b.m);
        assert!(host.lowering_meta.single_owner_values);
        assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::SubgroupIAdd { scan: true, .. }))));
        assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::SubgroupIAdd { scan: false, .. }))));
        host.verify().unwrap();
    }

    #[test]
    fn waterfall_coalesced_add_lowers_for_varying_address() {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k3 = b.value(0, Ty::U32, Op::Bits(3));
        let k2 = b.value(0, Ty::U32, Op::Bits(2));
        let bucket = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lid, k3])));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[bucket, k2])));
        // Too many bits for ballots: the add keeps its loop.
        let k17 = b.value(0, Ty::U32, Op::Bits(17));
        let high = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k17])));
        let wide = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[high, lid])));
        let add = b.effect(0, |a| lds_atomic_add(a, addr, wide));
        let old = b.value(0, Ty::U32, Op::Loaded(EffectId(add)));
        let out_off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
        b.effect(0, |a| lds_store(a, out_off, old));
        b.m.lds_bytes = 512;
        b.m.verify().unwrap();

        let (mut raw, pairs) = raw_lane_pairs_host(super::super::clone_module(&b.m));
        assert_eq!(pairs.coalesced.len(), 1);
        let lowered = lower_coalesced_adds_for(&mut raw, &pairs).unwrap();
        assert_eq!(lowered.len(), 1);
        assert!(!lowered[0].uniform);
        assert!(raw.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::SubgroupBroadcast { .. }))));
        raw.verify().unwrap();

        let (host, _) = lower_pairs_host(b.m);
        assert!(host.lowering_meta.single_owner_values);
        assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::SubgroupBroadcast { .. }))));
        host.verify().unwrap();
    }

    #[test]
    fn partial_wave_coalesced_adds_gate_absent_halves_for_96_and_48_and_16() {
        for size in [[96, 1, 1], [48, 1, 1]] {
            let mut b = Build::cs(Width::W64, size);
            let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let k2 = b.value(0, Ty::U32, Op::Bits(2));
            let add = b.effect(0, |a| lds_atomic_add(a, zero, lid));
            let old = b.value(0, Ty::U32, Op::Loaded(EffectId(add)));
            let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
            b.effect(0, |a| lds_store(a, off, old));
            b.m.lds_bytes = 512;
            b.m.verify().unwrap();

            let (mut host, _) = raw_lane_pairs_host(b.m);
            lower_coalesced_adds(&mut host).unwrap();
            assert!(!host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LaneExists { half: 0 }))));
            assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LaneExists { half: 1 }))));
            host.verify().unwrap();
        }
        // Exercise rest < 32 (both halves may be absent) via standalone lower_coalesced_adds.
        let mut b = Build::cs(Width::W64, [96, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let k2 = b.value(0, Ty::U32, Op::Bits(2));
        let add = b.effect(0, |a| lds_atomic_add(a, zero, lid));
        let old = b.value(0, Ty::U32, Op::Loaded(EffectId(add)));
        let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
        b.effect(0, |a| lds_store(a, off, old));
        b.m.lds_bytes = 512;
        let (mut host, _) = raw_lane_pairs_host(b.m);
        host.module.workgroup_size = Some([80, 1, 1]);
        lower_coalesced_adds(&mut host).unwrap();
        assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LaneExists { half: 0 }))));
        assert!(host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LaneExists { half: 1 }))));
        host.verify().unwrap();
    }

    #[test]
    fn multiple_coalesced_adds_in_one_block_and_in_loop_header_verify() {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let k1 = b.value(0, Ty::U32, Op::Bits(1));
        let k2 = b.value(0, Ty::U32, Op::Bits(2));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let hdr = b.block();
        let cont = b.block();
        let exit = b.block();
        b.jump(0, hdr);
        b.effect_phi(hdr);
        let iv = b.phi(hdr, Ty::U32);
        let a1 = b.effect(hdr, |a| lds_atomic_add(a, zero, lid));
        let o1 = b.value(hdr, Ty::U32, Op::Loaded(EffectId(a1)));
        let a2 = b.effect(hdr, |a| lds_atomic_add(a, k4, o1));
        let o2 = b.value(hdr, Ty::U32, Op::Loaded(EffectId(a2)));
        let next = b.value(hdr, Ty::U32, Op::Int(IntOp::Add, args(&[iv, k1])));
        let keep = b.value(hdr, Ty::BOOL, cmp_lt(next, k2));
        b.branch(hdr, keep, cont, exit);
        b.effect_phi(cont);
        b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(hdr), exec: ExecMask(ValueId(0)) });
        b.effect_phi(exit);
        let off = b.value(exit, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
        b.effect(exit, |a| lds_store(a, off, o2));
        b.set_phi(iv, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
        b.close_effect_phis();
        b.m.regions = vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop {
                header: BlockId(hdr),
                body: vec![StructuredNode::Continue(BlockId(cont))],
                exit: Vec::new(),
                continuing: BlockId(cont),
                merge: BlockId(exit),
            },
            StructuredNode::Return(BlockId(exit)),
        ];
        b.m.lds_bytes = 512;
        b.m.verify().unwrap();

        let (mut host, pairs) = raw_lane_pairs_host(super::super::clone_module(&b.m));
        assert_eq!(pairs.coalesced.len(), 2);
        let lowered = lower_coalesced_adds_for(&mut host, &pairs).unwrap();
        assert_eq!(lowered.len(), 2);
        host.verify().unwrap();

        let (full, _) = lower_pairs_host(b.m);
        assert!(full.lowering_meta.single_owner_values);
        full.verify().unwrap();
    }

    #[test]
    fn coalesced_add_negative_checks_and_h14() {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let k2 = b.value(0, Ty::U32, Op::Bits(2));
        let add = b.effect(0, |a| lds_atomic_add(a, zero, lid));
        let old = b.value(0, Ty::U32, Op::Loaded(EffectId(add)));
        let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
        b.effect(0, |a| lds_store(a, off, old));
        b.m.lds_bytes = 512;
        b.m.verify().unwrap();

        let (mut host, pairs) = raw_lane_pairs_host(b.m);
        host.lowering_meta.single_owner_values = true;
        assert!(
            verify_single_owner_postconditions(&host, Some(&pairs), &FxSet::default(), &FxSet::default()).is_err(),
            "single-owner postconditions must reject unlowered dual-half loaded twin before coalesced_add",
        );
        host.lowering_meta.single_owner_values = false;

        host.module.lds_bytes = 0;
        assert!(lower_coalesced_adds_for(&mut host, &pairs).is_err());
        host.module.lds_bytes = 512;

        host.converges = false;
        assert!(lower_coalesced_adds_for(&mut host, &pairs).is_err());
    }

    #[test]
    fn waterfall_coalesced_add_is_counted_and_uncapped_across_distinct_dwords() {
        use crate::v2::opt::post::loop_caps::{counted, leaves};
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k1 = b.value(0, Ty::U32, Op::Bits(1));
        let k2 = b.value(0, Ty::U32, Op::Bits(2));
        let bucket = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lid, k1])));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[bucket, k2])));
        // Too many bits for ballots: the add keeps its loop.
        let k17 = b.value(0, Ty::U32, Op::Bits(17));
        let high = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k17])));
        let wide = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[high, lid])));
        let add = b.effect(0, |a| lds_atomic_add(a, addr, wide));
        let old = b.value(0, Ty::U32, Op::Loaded(EffectId(add)));
        let out_off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
        b.effect(0, |a| lds_store(a, out_off, old));
        b.m.lds_bytes = 512;
        b.m.verify().unwrap();

        let (mut host, pairs) = raw_lane_pairs_host(b.m);
        let lowered = lower_coalesced_adds_for(&mut host, &pairs).unwrap();
        assert_eq!(lowered.len(), 1);
        assert!(!lowered[0].uniform);
        host.verify().unwrap();

        let (header, body, continuing, merge) = host.module.regions.iter().find_map(|n| match n {
            StructuredNode::Loop { header, body, continuing, merge, .. } => Some((*header, body.as_slice(), *continuing, *merge)),
            _ => None,
        }).expect("waterfall loop node");
        let guard_blk = body.iter().find_map(|n| match n {
            StructuredNode::If { header: g, .. } if leaves(&host.module, *g, merge).is_some() => Some(*g),
            _ => None,
        }).expect("top-level guard If");
        assert_eq!(leaves(&host.module, guard_blk, merge), Some(false));
        assert_eq!(counted::passes(&host.module, header, continuing, guard_blk, false), Some(65));

        // Execute the lowered waterfall loop IR over 32 host lanes (64 guest lanes targeting 2 dwords).
        let m = &host.module;
        let mut vals: Vec<[u32; 32]> = vec![[0; 32]; m.values.len()];
        let mut lds = [0u32; 128];
        let mut last_old = [0u32; 32];
        let eval_inst = |id: ValueId, from_blk: BlockId, vals: &mut [[u32; 32]], lds: &mut [u32; 128], last_old: &mut [u32; 32]| {
            let v = &m.values[id.index()];
            let owner = host.origin_of(id).map_or(SliceOwner::Shared, |o| o.owner);
            let out: [u32; 32] = match &v.op {
                Op::Bits(k) => [*k as u32; 32],
                Op::Sys(SysValue::LocalId(0)) => std::array::from_fn(|l| l as u32 + if owner == SliceOwner::Slice(1) { 32 } else { 0 }),
                Op::Phi(arms) => {
                    let src = arms.iter().find(|(e, _)| e.from == from_blk).map(|(_, a)| *a).expect("phi arm");
                    vals[src.index()]
                }
                Op::Int(op, a) => {
                    let s = a.as_slice();
                    std::array::from_fn(|l| match op {
                        IntOp::Add => vals[s[0].index()][l].wrapping_add(vals[s[1].index()][l]),
                        IntOp::And => vals[s[0].index()][l] & vals[s[1].index()][l],
                        IntOp::Shl => vals[s[0].index()][l].wrapping_shl(vals[s[1].index()][l]),
                        IntOp::Lshr => vals[s[0].index()][l].wrapping_shr(vals[s[1].index()][l]),
                        IntOp::Cmp { op: CmpOp::Lt, signed: false } => u32::from(vals[s[0].index()][l] < vals[s[1].index()][l]),
                        IntOp::Cmp { op: CmpOp::Eq, signed: false } => u32::from(vals[s[0].index()][l] == vals[s[1].index()][l]),
                        other => panic!("unexpected int op {other:?}"),
                    })
                }
                Op::Select { condition, yes, no } => std::array::from_fn(|l| if vals[condition.index()][l] != 0 { vals[yes.index()][l] } else { vals[no.index()][l] }),
                Op::Host(h) => match *h {
                    HostOp::BoolLogic { op, lhs, rhs } => std::array::from_fn(|l| match op {
                        BoolOp::And => u32::from(vals[lhs.index()][l] != 0 && vals[rhs.unwrap().index()][l] != 0),
                        BoolOp::Or => u32::from(vals[lhs.index()][l] != 0 || vals[rhs.unwrap().index()][l] != 0),
                        BoolOp::Not => u32::from(vals[lhs.index()][l] == 0),
                    }),
                    HostOp::SubgroupAnyBool { pred } => [u32::from(vals[pred.index()].iter().any(|&x| x != 0)); 32],
                    HostOp::SubgroupBallot { pred } => {
                        let mask: u32 = (0..32).fold(0, |acc, l| acc | (u32::from(vals[pred.index()][l] != 0) << l));
                        [mask; 32]
                    }
                    HostOp::BallotFindLsb { ballot } => [vals[ballot.index()][0].trailing_zeros(); 32],
                    HostOp::SubgroupBroadcast { value, lane } => [vals[value.index()][vals[lane.index()][0] as usize]; 32],
                    HostOp::SubgroupBroadcastFirst { value } => [vals[value.index()][0]; 32],
                    HostOp::WorkgroupBarrier { .. } => [0; 32],
                    HostOp::Elect => std::array::from_fn(|l| u32::from(l == 0)),
                    HostOp::SubgroupIAdd { scan: false, value } => [vals[value.index()].iter().copied().fold(0u32, u32::wrapping_add); 32],
                    HostOp::SubgroupIAdd { scan: true, value } => {
                        let mut acc = 0u32;
                        std::array::from_fn(|l| { let prev = acc; acc = acc.wrapping_add(vals[value.index()][l]); prev })
                    }
                    other => panic!("unexpected host op {other:?}"),
                },
                Op::Mem(a) if a.space == MemSpace::Lds && matches!(a.op, MemOp::Atomic { op: AtomicOp::Add, returns: true }) => {
                    let Address::Lds { address, offsets } = a.address else { panic!("lds addr") };
                    let dw = ((vals[address.index()][0].wrapping_add(u32::from(offsets[0]))) >> 2) as usize;
                    let prev = lds[dw];
                    lds[dw] = prev.wrapping_add(vals[a.data.as_slice()[0].index()][0]);
                    *last_old = [prev; 32];
                    [0; 32]
                }
                Op::Loaded(_) => *last_old,
                Op::EntryExec | Op::EntryEffect => [0; 32],
                other => panic!("unexpected op {other:?}"),
            };
            vals[id.index()] = out;
        };
        let mut cur = m.entry;
        let mut prev = m.entry;
        let mut rounds = 0u32;
        while cur != merge {
            assert!(rounds <= 64, "waterfall loop exceeded 64 rounds");
            if cur == header && prev == continuing { rounds += 1; }
            for &id in &m.blocks[cur.0].instructions {
                eval_inst(id, prev, &mut vals, &mut lds, &mut last_old);
            }
            let next = match m.blocks[cur.0].terminator {
                Terminator::Jump(e) | Terminator::Break(e) | Terminator::Continue(e) => e.to,
                Terminator::If { condition, yes, no } => if vals[condition.index()][0] != 0 { yes.to } else { no.to },
                Terminator::Return | Terminator::Switch { .. } => panic!("unexpected terminator"),
            };
            prev = cur;
            cur = next;
        }
        assert_eq!(rounds, 2, "two distinct dwords must finish in exactly 2 waterfall rounds");
        let added = |g: u32| (g << 17) + g;
        assert_eq!(lds[0], (0..64u32).filter(|g| g % 2 == 0).map(added).sum::<u32>());
        assert_eq!(lds[1], (0..64u32).filter(|g| g % 2 == 1).map(added).sum::<u32>());
        let [ret_lo, ret_hi] = lowered[0].returned;
        let mut expected = [0u32; 2];
        for g in 0..64usize {
            let dw = g & 1;
            let got = if g < 32 { vals[ret_lo.index()][g] } else { vals[ret_hi.index()][g - 32] };
            assert_eq!(got, expected[dw], "guest lane {g} old value mismatch");
            expected[dw] += added(g as u32);
        }
    }
}
