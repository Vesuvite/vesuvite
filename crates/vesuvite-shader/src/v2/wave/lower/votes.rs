use crate::v2::cfg::{BlockId, EdgeId, Terminator};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::ir::{
    Args, BARRIER_WORKGROUP_SEMANTICS, CmpOp, EffectId, FxMap, HostOp, HostScope, IntOp, IoOp,
    MaskOp, Module, Op, ScratchLoadKind, ScratchStoreKind, SysValue, Ty, Value, ValueId,
};
use super::exchange_sites::{LoweringConsts, append_val, bool_and, ensure_effect_chain};
use super::region_edits::IfTopology;

fn is_vote_host_op(op: &Op) -> bool {
    matches!(op, Op::Host(HostOp::VoteClear | HostOp::VotePublish { .. } | HostOp::VoteRead { .. }))
}

fn is_any_barrier_op(op: &Op) -> bool {
    matches!(op, Op::Host(HostOp::WorkgroupBarrier { .. }))
        || matches!(op, Op::Io(io) if matches!(io.op, IoOp::Barrier { .. }))
}

pub(super) fn fusable_mask_any_store(m: &Module, block: BlockId, cond: ValueId) -> Option<(ValueId, ValueId, ValueId)> {
    let Op::Host(HostOp::ScratchLoad {
        slot: store_id,
        kind: ScratchLoadKind::MaskWords { op: MaskOp::Any, extra: None },
        ..
    }) = m.values[cond.index()].op
    else {
        return None;
    };
    let Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { mask }, .. }) = m.values[store_id.index()].op else {
        return None;
    };
    let insts = &m.blocks[block.0].instructions;
    if insts.iter().any(|&id| is_vote_host_op(&m.values[id.index()].op)) {
        return None;
    }
    let store_pos = insts.iter().position(|&id| id == store_id)?;
    let cond_pos = insts.iter().position(|&id| id == cond)?;
    if store_pos >= cond_pos {
        return None;
    }
    let bar_pos = (store_pos + 1..cond_pos).find(|&i| {
        matches!(
            m.values[insts[i].index()].op,
            Op::Host(HostOp::WorkgroupBarrier { slot: Some(s), scope: HostScope::Workgroup, semantics, .. })
                if s == store_id && semantics & BARRIER_WORKGROUP_SEMANTICS == BARRIER_WORKGROUP_SEMANTICS
        )
    })?;
    if insts[store_pos + 1..bar_pos].iter().any(|&id| is_any_barrier_op(&m.values[id.index()].op)) {
        return None;
    }
    if insts[bar_pos + 1..].iter().any(|&id| {
        let op = &m.values[id.index()].op;
        is_any_barrier_op(op) || matches!(op, Op::Host(HostOp::ScratchStore { .. }))
    }) {
        return None;
    }
    Some((store_id, insts[bar_pos], mask))
}

pub(super) fn is_exclusive_mask_any_store(
    m: &Module,
    header: BlockId,
    store_id: ValueId,
    bar_id: ValueId,
    cond: ValueId,
    if_topos: &FxMap<BlockId, IfTopology>,
) -> bool {
    if m.values[store_id.index()].guard.is_some() || m.values[cond.index()].guard.is_some() {
        return false;
    }
    let insts = &m.blocks[header.0].instructions;
    let Some(bar_pos) = insts.iter().position(|&id| id == bar_id) else {
        return false;
    };
    let epoch_start = (0..bar_pos)
        .rev()
        .find(|&i| {
            matches!(
                m.values[insts[i].index()].op,
                Op::Host(HostOp::WorkgroupBarrier { scope: HostScope::Workgroup, .. })
            )
        })
        .map_or(0, |i| i + 1);
    if insts[epoch_start..bar_pos].iter().any(|&id| {
        id != store_id && matches!(m.values[id.index()].op, Op::Host(HostOp::ScratchStore { .. }))
    }) {
        return false;
    }
    for (vi, v) in m.values.iter().enumerate() {
        let vid = ValueId(vi as u32);
        let mut bad = false;
        v.op.for_each_operand(|u| {
            if u == cond || (u == store_id && vid != bar_id && vid != cond) {
                bad = true;
            }
        });
        if bad || v.guard.is_some_and(|g| g.0 == cond || g.0 == store_id) {
            return false;
        }
    }
    for (bi, blk) in m.blocks.iter().enumerate() {
        if blk.exec.0 == cond || blk.exec.0 == store_id {
            return false;
        }
        match blk.terminator {
            Terminator::If { condition, .. } => {
                if condition == store_id || (condition == cond && bi != header.0) {
                    return false;
                }
            }
            Terminator::Switch { selector, .. } => {
                if selector == cond || selector == store_id {
                    return false;
                }
            }
            _ => {}
        }
        if blk.terminator.edges().any(|e| e.exec.0 == cond || e.exec.0 == store_id) {
            return false;
        }
    }
    !if_topos
        .iter()
        .any(|(&h, t)| h != header && (t.orig_cond == cond || t.orig_cond == store_id))
}

// Returns an insertion index before an existing WG barrier in `block[..limit]` so `!one_barrier` can hoist `VoteClear`.
fn clear_hoist_pos(m: &Module, block: BlockId, limit: usize) -> Option<usize> {
    let insts = &m.blocks[block.0].instructions;
    if insts.iter().any(|&id| is_vote_host_op(&m.values[id.index()].op)) {
        return None;
    }
    let bar_pos = (0..limit).rev().find(|&i| {
        matches!(
            m.values[insts[i].index()].op,
            Op::Host(HostOp::WorkgroupBarrier { scope: HostScope::Workgroup, semantics, .. })
                if semantics & BARRIER_WORKGROUP_SEMANTICS == BARRIER_WORKGROUP_SEMANTICS
        )
    })?;
    if let Op::Host(HostOp::WorkgroupBarrier { slot: Some(s), .. }) = m.values[insts[bar_pos].index()].op
        && let Some(s_pos) = insts[..bar_pos].iter().position(|&id| id == s)
        && !insts[s_pos + 1..bar_pos].iter().any(|&id| is_any_barrier_op(&m.values[id.index()].op))
    {
        return Some(s_pos);
    }
    Some(bar_pos)
}

fn decode_vote_any_wg(
    m: &mut Module,
    block: BlockId,
    offset: usize,
    voted: ValueId,
    need_no: bool,
    per_wave_vote: bool,
    consts: &mut LoweringConsts,
) -> (ValueId, Option<ValueId>) {
    let zero = consts.bits(m, Ty::U32, 0);
    if !per_wave_vote {
        let one = consts.bits(m, Ty::U32, 1);
        let y_bit = append_val(m, block, offset, Ty::U32, Op::Int(IntOp::And, Args::new(&[voted, one])));
        let wg_yes = append_val(
            m,
            block,
            offset,
            Ty::BOOL,
            Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[y_bit, zero])),
        );
        let wg_no = need_no.then(|| {
            let two = consts.bits(m, Ty::U32, 2);
            let n_bit = append_val(m, block, offset, Ty::U32, Op::Int(IntOp::And, Args::new(&[voted, two])));
            append_val(
                m,
                block,
                offset,
                Ty::BOOL,
                Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[n_bit, zero])),
            )
        });
        return (wg_yes, wg_no);
    }
    let mask4 = consts.bits(m, Ty::U32, 0xF);
    let y_bits = append_val(m, block, offset, Ty::U32, Op::Int(IntOp::And, Args::new(&[voted, mask4])));
    let wg_yes = append_val(
        m,
        block,
        offset,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[y_bits, zero])),
    );
    let wg_no = need_no.then(|| {
        let four = consts.bits(m, Ty::U32, 4);
        let hi = append_val(m, block, offset, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[voted, four])));
        let raw_n = append_val(m, block, offset, Ty::U32, Op::Int(IntOp::And, Args::new(&[hi, mask4])));
        let n_bits = append_val(m, block, offset, Ty::U32, Op::Int(IntOp::AndN2, Args::new(&[raw_n, y_bits])));
        append_val(
            m,
            block,
            offset,
            Ty::BOOL,
            Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[n_bits, zero])),
        )
    });
    (wg_yes, wg_no)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_vote_any_wg_fused(
    m: &mut Module,
    block: BlockId,
    offset: usize,
    store_id: ValueId,
    mask: ValueId,
    outer_act: Option<ValueId>,
    need_no: bool,
    one_barrier: bool,
    per_wave_vote: bool,
    elide: Option<(ValueId, ValueId)>,
    consts: &mut LoweringConsts,
) -> (ValueId, Option<ValueId>, Option<ValueId>) {
    let entry_eff = m.blocks[m.entry.0]
        .instructions
        .iter()
        .copied()
        .find(|&id| matches!(m.values[id.index()].op, Op::EntryEffect))
        .unwrap_or(ValueId(0));
    let pub_no = if !need_no {
        consts.bits(m, Ty::BOOL, 0)
    } else {
        outer_act.unwrap_or_else(|| consts.bits(m, Ty::BOOL, 1))
    };
    let mut store_pos = m.blocks[block.0]
        .instructions
        .iter()
        .position(|&id| id == store_id)
        .expect("fusable scratch store in block");
    let alloc = |m: &mut Module, ty: Ty, op: Op| -> ValueId {
        let id = ValueId(m.values.len() as u32);
        m.values.push(Value { offset, ty, op, guard: None });
        id
    };
    let mut pre_store = Vec::with_capacity(5);
    let clear = alloc(m, Ty::U32, Op::Host(HostOp::VoteClear));
    if !one_barrier {
        if let Some(hoist_pos) = clear_hoist_pos(m, block, store_pos) {
            m.blocks[block.0].instructions.insert(hoist_pos, clear);
            store_pos += 1;
        } else {
            pre_store.push(clear);
            let bar_clear = alloc(
                m,
                Ty::Effect,
                Op::Host(HostOp::WorkgroupBarrier {
                    after: EffectId(entry_eff),
                    slot: None,
                    scope: HostScope::Workgroup,
                    semantics: BARRIER_WORKGROUP_SEMANTICS,
                }),
            );
            pre_store.push(bar_clear);
        }
    } else {
        pre_store.push(clear);
    }
    let sub_any = alloc(m, Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: mask }));
    pre_store.push(sub_any);
    let pub_yes = match outer_act {
        None => sub_any,
        Some(act) => {
            let y = alloc(m, Ty::BOOL, bool_and(act, sub_any));
            pre_store.push(y);
            y
        }
    };
    let publish = alloc(m, Ty::U32, Op::Host(HostOp::VotePublish { clear, take_yes: pub_yes, take_no: pub_no }));
    pre_store.push(publish);
    if let Some((bar_id, cond)) = elide {
        if let Op::Host(HostOp::WorkgroupBarrier { slot, .. }) = &mut m.values[bar_id.index()].op {
            *slot = None;
        }
        m.blocks[block.0].instructions.splice(store_pos..=store_pos, pre_store);
        let cond_pos = m.blocks[block.0]
            .instructions
            .iter()
            .position(|&id| id == cond)
            .expect("fusable cond in block");
        m.blocks[block.0].instructions.remove(cond_pos);
    } else {
        m.blocks[block.0].instructions.splice(store_pos..store_pos, pre_store);
    }
    let voted = append_val(m, block, offset, Ty::U32, Op::Host(HostOp::VoteRead { clear, publish }));
    let (wg_yes, wg_no) = decode_vote_any_wg(m, block, offset, voted, need_no, per_wave_vote, consts);
    let elided_yes = elide.map(|(_, cond)| {
        let one = consts.bits(m, Ty::U32, 1);
        let zero = consts.bits(m, Ty::U32, 0);
        m.values[store_id.index()].op = Op::Sys(SysValue::WaveInGroup);
        m.values[store_id.index()].offset = offset;
        m.blocks[block.0].instructions.push(store_id);
        let wave_bit = append_val(m, block, offset, Ty::U32, Op::Int(IntOp::Shl, Args::new(&[one, store_id])));
        let wave_hit = append_val(m, block, offset, Ty::U32, Op::Int(IntOp::And, Args::new(&[voted, wave_bit])));
        m.values[cond.index()].op = Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[wave_hit, zero]));
        m.values[cond.index()].offset = offset;
        m.blocks[block.0].instructions.push(cond);
        cond
    });
    (wg_yes, wg_no, elided_yes)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_vote_any_wg(
    m: &mut Module,
    block: BlockId,
    offset: usize,
    take_yes: ValueId,
    take_no: ValueId,
    need_no: bool,
    one_barrier: bool,
    per_wave_vote: bool,
    consts: &mut LoweringConsts,
) -> (ValueId, Option<ValueId>) {
    let entry_eff = m.blocks[m.entry.0]
        .instructions
        .iter()
        .copied()
        .find(|&id| matches!(m.values[id.index()].op, Op::EntryEffect))
        .unwrap_or(ValueId(0));
    let (clear, before_publish) = if !one_barrier
        && let Some(hoist_pos) = clear_hoist_pos(m, block, m.blocks[block.0].instructions.len())
    {
        let clear = ValueId(m.values.len() as u32);
        m.values.push(Value { offset, ty: Ty::U32, op: Op::Host(HostOp::VoteClear), guard: None });
        m.blocks[block.0].instructions.insert(hoist_pos, clear);
        (clear, entry_eff)
    } else {
        let clear = append_val(m, block, offset, Ty::U32, Op::Host(HostOp::VoteClear));
        let before_publish = if one_barrier {
            entry_eff
        } else {
            append_val(
                m,
                block,
                offset,
                Ty::Effect,
                Op::Host(HostOp::WorkgroupBarrier {
                    after: EffectId(entry_eff),
                    slot: None,
                    scope: HostScope::Workgroup,
                    semantics: BARRIER_WORKGROUP_SEMANTICS,
                }),
            )
        };
        (clear, before_publish)
    };
    let pub_no = if need_no { take_no } else { consts.bits(m, Ty::BOOL, 0) };
    let publish = append_val(
        m,
        block,
        offset,
        Ty::U32,
        Op::Host(HostOp::VotePublish { clear, take_yes, take_no: pub_no }),
    );
    let _bar2 = append_val(
        m,
        block,
        offset,
        Ty::Effect,
        Op::Host(HostOp::WorkgroupBarrier {
            after: EffectId(before_publish),
            slot: None,
            scope: HostScope::Workgroup,
            semantics: BARRIER_WORKGROUP_SEMANTICS,
        }),
    );
    let voted = append_val(m, block, offset, Ty::U32, Op::Host(HostOp::VoteRead { clear, publish }));
    decode_vote_any_wg(m, block, offset, voted, need_no, per_wave_vote, consts)
}

pub(super) fn rebuild_effect_chain(m: &mut Module) -> Result<(), V2Error> {
    ensure_effect_chain(m)?;
    let n = m.blocks.len();
    let mut incoming: Vec<Vec<EdgeId>> = vec![Vec::new(); n];
    for (bi, b) in m.blocks.iter().enumerate() {
        for (successor, e) in b.terminator.edges().enumerate() {
            incoming[e.to.0].push(EdgeId { from: BlockId(bi), successor });
        }
    }
    let mut tails = vec![ValueId(0); n];
    let mut eff_phis: Vec<(usize, ValueId)> = Vec::new();
    for bi in 0..n {
        if bi != m.entry.0 {
            let has_phi = m.blocks[bi]
                .instructions
                .iter()
                .take_while(|&&id| matches!(m.values[id.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)))
                .any(|&id| m.values[id.index()].ty == Ty::Effect);
            if !has_phi {
                let phi_id = ValueId(m.values.len() as u32);
                m.values.push(Value { offset: 0, ty: Ty::Effect, op: Op::Phi(Vec::new()), guard: None });
                m.blocks[bi].instructions.insert(0, phi_id);
            }
        }
        let mut prev: Option<ValueId> = None;
        for idx in 0..m.blocks[bi].instructions.len() {
            let id = m.blocks[bi].instructions[idx];
            if m.values[id.index()].ty != Ty::Effect {
                continue;
            }
            match &mut m.values[id.index()].op {
                Op::EntryEffect if bi == m.entry.0 && prev.is_none() => {}
                Op::Phi(_) if bi != m.entry.0 && prev.is_none() => eff_phis.push((bi, id)),
                Op::Mem(a) => {
                    let after = prev.ok_or_else(|| refuse(Phase::Wave, "effect op without prior token"))?;
                    a.after = EffectId(after);
                }
                Op::Io(io) => {
                    let after = prev.ok_or_else(|| refuse(Phase::Wave, "effect op without prior token"))?;
                    io.after = EffectId(after);
                }
                Op::Host(HostOp::WorkgroupBarrier { after, .. }) => {
                    let p = prev.ok_or_else(|| refuse(Phase::Wave, "barrier without prior token"))?;
                    *after = EffectId(p);
                }
                _ => return Err(refuse(Phase::Wave, "unexpected effect op during effect chain rebuild")),
            }
            prev = Some(id);
        }
        tails[bi] = prev.ok_or_else(|| refuse(Phase::Wave, "block missing effect token"))?;
    }
    for (bi, phi_id) in eff_phis {
        let arms: Vec<(EdgeId, ValueId)> = incoming[bi].iter().map(|&e| (e, tails[e.from.0])).collect();
        m.values[phi_id.index()].op = Op::Phi(arms);
    }
    Ok(())
}
