use super::Lowerer;
use super::materialize::{OwnedLaneBool, classify_lane_bool, mask_zero_on_absent};
use crate::v2::certify::{Reached, Roots, live_values};
use crate::v2::cfg::BlockId;
use crate::v2::contracts::V2Error;
use crate::v2::host::SliceOwner;
use crate::v2::ir::{Args, FxMap, FxSet, HostOp, MaskOp, Module, Op, ScratchStoreKind, Ty, Value, ValueId};

const MASK_CONE_LIMIT: usize = 256;

fn const_lane_bool(m: &Module, v: ValueId, depth: u8) -> Option<bool> {
    if depth == 0 { return None; }
    let next = depth - 1;
    let bool_lit = |id: ValueId| match &m.values[id.index()] {
        Value { ty, op: Op::Bits(b), .. } if *ty == Ty::BOOL => Some(*b != 0),
        _ => None,
    };
    match classify_lane_bool(m, v)? {
        OwnedLaneBool::Const(b) => Some(b),
        OwnedLaneBool::Lane(c) | OwnedLaneBool::PairLane(c, _) => bool_lit(c),
        OwnedLaneBool::Node(MaskOp::Not, args, 1) => const_lane_bool(m, args[0], next).map(|b| !b),
        OwnedLaneBool::Node(mop, args, 2) => {
            let (a, b) = (args[0], args[1]);
            if a == b && matches!(mop, MaskOp::AndN2 | MaskOp::Xor | MaskOp::OrN2) {
                return Some(mop == MaskOp::OrN2);
            }
            let (la, lb) = (const_lane_bool(m, a, next), const_lane_bool(m, b, next));
            let rhs = if matches!(mop, MaskOp::AndN2 | MaskOp::OrN2) { lb.map(|x| !x) } else { lb };
            match mop {
                MaskOp::And | MaskOp::AndN2 => match (la, rhs) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), r) | (r, Some(true)) => r,
                    _ => None,
                },
                MaskOp::Or | MaskOp::OrN2 => match (la, rhs) {
                    (Some(true), _) | (_, Some(true)) => Some(true),
                    (Some(false), r) | (r, Some(false)) => r,
                    _ => None,
                },
                MaskOp::Xor => Some(la? ^ lb?),
                _ => None,
            }
        }
        OwnedLaneBool::Select(cond, yes, no) => match bool_lit(cond) {
            Some(true) => const_lane_bool(m, yes, next),
            Some(false) => const_lane_bool(m, no, next),
            None => match (const_lane_bool(m, yes, next), const_lane_bool(m, no, next)) {
                (Some(a), Some(b)) if a == b => Some(a),
                _ => None,
            },
        },
        _ => None,
    }
}

fn push_mask_materialized_leaves(m: &Module, root: ValueId, out: &mut Reached) {
    let (mut seen, mut work) = (FxSet::default(), vec![root]);
    while let Some(v) = work.pop() {
        if !seen.insert(v) { continue; }
        match classify_lane_bool(m, v) {
            Some(OwnedLaneBool::Const(_)) => {}
            Some(OwnedLaneBool::Lane(c) | OwnedLaneBool::PairLane(c, _)) => out.push(c),
            Some(OwnedLaneBool::Node(_, args, len)) => work.extend_from_slice(&args[..len]),
            Some(OwnedLaneBool::Select(c, y, n)) => { out.push(c); work.extend([y, n]); }
            Some(OwnedLaneBool::Join) => {
                if let Op::Phi(arms) = &m.values[v.index()].op { work.extend(arms.iter().map(|&(_, a)| a)); }
            }
            Some(OwnedLaneBool::Word) | None => out.push(v),
        }
    }
}

fn walk_mask_cone(m: &Module, root: ValueId, kept: &[bool], ballots: &mut Vec<ValueId>, phis_selects: &mut Vec<ValueId>) {
    let (mut seen, mut work) = (FxSet::default(), vec![root]);
    while let Some(v) = work.pop() {
        if kept.get(v.index()).copied().unwrap_or(false) || !seen.insert(v) || seen.len() > MASK_CONE_LIMIT { continue; }
        let val = &m.values[v.index()];
        if val.ty != Ty::Mask { continue; }
        match &val.op {
            Op::Mask(MaskOp::Ballot, _) => ballots.push(v),
            Op::Mask(MaskOp::And | MaskOp::Or | MaskOp::AndN2 | MaskOp::OrN2 | MaskOp::Xor | MaskOp::Not, a) => {
                work.extend_from_slice(a.as_slice());
            }
            Op::Select { yes, no, .. } => { phis_selects.push(v); work.extend([*yes, *no]); }
            Op::Phi(arms) => { phis_selects.push(v); work.extend(arms.iter().map(|&(_, a)| a)); }
            _ => {}
        }
    }
}

fn mark_kept_mask_cone(m: &Module, root: ValueId, kept: &mut [bool]) {
    let mut work = vec![root];
    while let Some(v) = work.pop() {
        let Some(slot) = kept.get_mut(v.index()) else { continue };
        if std::mem::replace(slot, true) { continue; }
        m.values[v.index()].op.for_each_operand(|u| {
            if m.values.get(u.index()).is_some_and(|uv| uv.ty == Ty::Mask) && !kept.get(u.index()).copied().unwrap_or(true) {
                work.push(u);
            }
        });
    }
}

fn recip_sum_ge_one(counts: impl Iterator<Item = u32>) -> bool {
    let (mut num, mut den) = (0u128, 1u128);
    for c in counts {
        if c <= 1 { return true; }
        let (d, mut a, mut b) = (u128::from(c), den, u128::from(c));
        while b != 0 { (a, b) = (b, a % b); }
        let factor = d / a;
        let (Some(new_den), Some(lhs)) = (den.checked_mul(factor), num.checked_mul(factor)) else { return false };
        (num, den) = (lhs + den / a, new_den);
        if num >= den { return true; }
    }
    false
}

impl Lowerer<'_, '_> {
    fn compute_kept_masks(&self, eligible_stores: &FxSet<ValueId>) -> Vec<bool> {
        let m = &self.host.module;
        let mut roots = Roots::ENTRY.of(m);
        roots.extend(self.host.lowered_serial_atomics.iter().map(|a| a.broadcast_old));
        let val_block = &self.val_block;
        let mut live = live_values(m.values.len(), roots, |v, out| {
            let value = &m.values[v.index()];
            if matches!(value.op, Op::Host(HostOp::WorkgroupBarrier { .. })) { return; }
            if eligible_stores.contains(&v) {
                if let Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { mask }, .. }) = value.op {
                    push_mask_materialized_leaves(m, mask, out);
                }
                if let Some(g) = value.guard { out.push(g.0); }
                return;
            }
            if matches!(value.op, Op::Lane(..)) && let Some(blk) = val_block.get(v.index()).copied().flatten() {
                out.push(m.blocks[blk.0].exec.0);
            }
            let (after, lanes) = match &value.op {
                Op::Mem(a) => (Some(a.after.0), Some(a.lanes.0)),
                Op::Io(io) => (Some(io.after.0), Some(io.lanes.0)),
                _ => (None, None),
            };
            let as_data = lanes.is_some_and(|l| {
                let mut count = 0u8;
                value.op.for_each_operand(|u| if u == l { count = count.saturating_add(1); });
                count > 1
            });
            value.op.for_each_operand(|u| {
                if Some(u) != after && (Some(u) != lanes || as_data) && m.values[u.index()].ty != Ty::Effect {
                    out.push(u);
                }
            });
            if after.is_none() && let Some(g) = value.guard { out.push(g.0); }
        });
        for (i, flag) in live.iter_mut().enumerate() {
            if *flag && m.values[i].ty != Ty::Mask { *flag = false; }
        }
        live
    }

    fn emit_scratch_mask(&mut self, blk: BlockId, id: ValueId, op: Op) -> Result<ValueId, V2Error> {
        let idx = self.orig_inst_index(blk, id, "scratch store missing from its block")?;
        let offset = self.host.module.values[id.index()].offset;
        Ok(self.push_before(blk, idx, Value { offset, ty: Ty::Mask, op, guard: None }, SliceOwner::Shared))
    }

    fn set_scratch_mask(&mut self, id: ValueId, new_mask: ValueId) {
        if let Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { mask }, .. }) =
            &mut self.host.module.values[id.index()].op
        { *mask = new_mask; }
    }

    pub(super) fn lower_all_scratch_mask_words(&mut self, stores: &[(BlockId, ValueId)]) -> Result<(), V2Error> {
        let (mut eligible_stores, mut candidates) = (FxSet::default(), Vec::new());
        for &(blk, id) in stores {
            let Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { mask }, .. }) =
                self.host.module.values[id.index()].op
            else { continue };
            let compound = matches!(classify_lane_bool(&self.host.module, mask), Some(OwnedLaneBool::Node(..) | OwnedLaneBool::Select(..) | OwnedLaneBool::Join));
            if !compound || !mask_zero_on_absent(&self.host.module, mask) { continue; }
            if const_lane_bool(&self.host.module, mask, 16) == Some(false) {
                let zero = self.emit_scratch_mask(blk, id, Op::Bits(0))?;
                self.set_scratch_mask(id, zero);
                continue;
            }
            eligible_stores.insert(id);
            candidates.push((blk, id, mask));
        }
        if candidates.is_empty() { return Ok(()); }

        let mut kept = self.compute_kept_masks(&eligible_stores);
        let (mut groups, mut group_idx) = (Vec::new(), FxMap::default());
        for &(blk, _, mask) in &candidates {
            group_idx.entry((blk, mask)).or_insert_with(|| { let gi = groups.len(); groups.push((blk, mask)); gi });
        }
        let mut active: Vec<bool> = groups.iter().map(|&(_, m)| !kept.get(m.index()).copied().unwrap_or(false)).collect();
        // Drop any group whose cone cannot pay for its fresh Ballot without increasing total ballot count.
        loop {
            let (mut cones, mut ballot_refs, mut ps_refs) = (Vec::with_capacity(groups.len()), FxMap::default(), FxMap::default());
            for (gi, &(_, mask)) in groups.iter().enumerate() {
                let (mut bs, mut ps) = (Vec::new(), Vec::new());
                if active[gi] {
                    walk_mask_cone(&self.host.module, mask, &kept, &mut bs, &mut ps);
                    for &b in &bs { *ballot_refs.entry(b).or_insert(0u32) += 1; }
                    for &p in &ps { *ps_refs.entry(p).or_insert(0u32) += 1; }
                }
                cones.push((bs, ps));
            }
            let mut changed = false;
            for (gi, &(_, mask)) in groups.iter().enumerate() {
                let (ref bs, ref ps) = cones[gi];
                if active[gi] && !recip_sum_ge_one(bs.iter().map(|b| ballot_refs[b])) && !recip_sum_ge_one(ps.iter().map(|p| ps_refs[p])) {
                    active[gi] = false;
                    mark_kept_mask_cone(&self.host.module, mask, &mut kept);
                    changed = true;
                }
            }
            if !changed { break; }
        }

        let mut emitted: FxMap<(BlockId, ValueId), ValueId> = FxMap::default();
        for (blk, id, mask) in candidates {
            if !active[group_idx[&(blk, mask)]] { continue; }
            let new_mask = if let Some(&existing) = emitted.get(&(blk, mask)) {
                existing
            } else {
                let pred = self.materialize(mask, 0)?;
                let pred = self.resolve_subst(pred);
                let op = if self.const_bool(pred) == Some(false) { Op::Bits(0) } else { Op::Mask(MaskOp::Ballot, Args::new(&[pred])) };
                let fresh = self.emit_scratch_mask(blk, id, op)?;
                emitted.insert((blk, mask), fresh);
                fresh
            };
            self.set_scratch_mask(id, new_mask);
        }
        Ok(())
    }
}
