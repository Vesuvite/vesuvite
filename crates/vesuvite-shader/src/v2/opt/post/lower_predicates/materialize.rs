use super::{Lowerer, PostCtx, TwinSite, owner_compatible, tests_existence};
use crate::v2::cfg::{BlockId, EdgeId};
use crate::v2::contracts::{Phase, V2Error, WaveModel, refuse};
use crate::v2::host::{HostModule, SliceOwner};
use crate::v2::ir::{BoolOp, FxMap, FxSet, HostOp, LaneOp, MaskOp, Module, Op, Ty, Value, ValueId};
use crate::v2::opt::Users;
use crate::v2::schedule::{LaneBool, lane_bool, whole_waves};
use crate::v2::wave::dependence::{LaneSet, compute, dead_when_empty_guards, index_lanes};

pub(super) enum OwnedLaneBool {
    Const(bool),
    Lane(ValueId),
    PairLane(ValueId, ValueId),
    Node(MaskOp, [ValueId; 2], usize),
    Join,
    Select(ValueId, ValueId, ValueId),
    Word,
}

pub(super) fn classify_lane_bool(m: &Module, mask: ValueId) -> Option<OwnedLaneBool> {
    Some(match lane_bool(m, mask)? {
        LaneBool::Const(b) => OwnedLaneBool::Const(b),
        LaneBool::Lane(c) => OwnedLaneBool::Lane(c),
        LaneBool::PairLane(lo, hi) => OwnedLaneBool::PairLane(lo, hi),
        LaneBool::Node(mop, args) => {
            let mut buf = [ValueId(0); 2];
            let len = args.len().min(2);
            buf[..len].copy_from_slice(&args[..len]);
            OwnedLaneBool::Node(mop, buf, len)
        }
        LaneBool::Join => OwnedLaneBool::Join,
        LaneBool::Select(c, y, n) => OwnedLaneBool::Select(c, y, n),
        LaneBool::Word => OwnedLaneBool::Word,
    })
}

pub(super) fn mask_zero_on_absent(m: &Module, root: ValueId) -> bool {
    if whole_waves(m) {
        return true;
    }
    struct Frame {
        v: ValueId,
        next: usize,
        cyclic: bool,
        any_ok: bool,
    }
    let child_of = |v: ValueId, idx: usize| -> Option<ValueId> {
        match &m.values[v.index()].op {
            Op::Mask(MaskOp::AndN2, args) if args.as_slice().len() == 2 => (idx == 0).then(|| args.as_slice()[0]),
            Op::Mask(MaskOp::And | MaskOp::Or | MaskOp::Xor, args) if args.as_slice().len() == 2 => {
                args.as_slice().get(idx).copied()
            }
            Op::Select { yes, no, .. } => match idx {
                0 => Some(*yes),
                1 => Some(*no),
                _ => None,
            },
            Op::Phi(arms) => arms.get(idx).map(|&(_, arm)| arm),
            _ => None,
        }
    };
    let mut memo: FxMap<ValueId, bool> = FxMap::default();
    let mut visiting: FxSet<ValueId> = FxSet::default();
    let mut stack: Vec<Frame> = Vec::new();
    let mut cur = Some(root);
    let mut ret: Option<(bool, bool)> = None;

    loop {
        if let Some(v) = cur.take() {
            if let Some(&ok) = memo.get(&v) {
                ret = Some((ok, false));
            } else if visiting.contains(&v) {
                ret = Some((true, true));
            } else {
                match &m.values[v.index()].op {
                    Op::EntryExec | Op::Bits(0) | Op::Mask(MaskOp::Launch | MaskOp::Ballot, _) => {
                        memo.insert(v, true);
                        ret = Some((true, false));
                    }
                    Op::Mask(MaskOp::And, args) if args.as_slice().len() == 2 => {
                        visiting.insert(v);
                        stack.push(Frame { v, next: 1, cyclic: false, any_ok: true });
                        cur = Some(args.as_slice()[0]);
                    }
                    Op::Mask(MaskOp::AndN2 | MaskOp::Or | MaskOp::Xor, args) if args.as_slice().len() == 2 => {
                        visiting.insert(v);
                        stack.push(Frame { v, next: 1, cyclic: false, any_ok: false });
                        cur = Some(args.as_slice()[0]);
                    }
                    Op::Select { yes, .. } => {
                        visiting.insert(v);
                        stack.push(Frame { v, next: 1, cyclic: false, any_ok: false });
                        cur = Some(*yes);
                    }
                    Op::Phi(arms) => {
                        if let Some(&(_, first)) = arms.first() {
                            visiting.insert(v);
                            stack.push(Frame { v, next: 1, cyclic: false, any_ok: false });
                            cur = Some(first);
                        } else {
                            memo.insert(v, true);
                            ret = Some((true, false));
                        }
                    }
                    _ => {
                        memo.insert(v, false);
                        ret = Some((false, false));
                    }
                }
            }
            continue;
        }
        let (child_ok, child_cyclic) = ret.take().expect("mask_zero_on_absent result");
        let Some(frame) = stack.last_mut() else {
            return child_ok;
        };
        frame.cyclic |= child_cyclic;
        let done = if child_ok == frame.any_ok {
            Some(frame.any_ok)
        } else if let Some(next_child) = child_of(frame.v, frame.next) {
            frame.next += 1;
            cur = Some(next_child);
            None
        } else {
            Some(!frame.any_ok)
        };
        if let Some(ok) = done {
            let finished = stack.pop().expect("active frame");
            visiting.remove(&finished.v);
            if !finished.cyclic {
                memo.insert(finished.v, ok);
            }
            ret = Some((ok, finished.cyclic));
        }
    }
}

pub(super) fn compute_preserved_lane_bits(host: &HostModule, ctx: &PostCtx<'_>) -> Vec<bool> {
    let active = matches!(host.model, WaveModel::Native(_) | WaveModel::LowHalfLaunched | WaveModel::IndependentHalves)
        && (!compute(host.module.stage) || !whole_waves(&host.module));
    if !active { return Vec::new(); }
    let n = host.module.values.len();
    let (mut work, mut fwd_roots) = (Vec::new(), Vec::new());
    for (i, v) in host.module.values.iter().enumerate() {
        let id = ValueId(i as u32);
        match &v.op {
            Op::Lane(lop, a) => {
                work.push(id);
                if *lop != LaneOp::ReadFirst
                    && let Some(&index) = a.as_slice().get(1)
                    && let Some((_, Some(s), _)) = index_lanes(&host.module, index)
                {
                    fwd_roots.push((id, s));
                }
            }
            Op::Host(HostOp::LaneFetch { .. }) => work.push(id),
            _ => {}
        }
    }
    if !fwd_roots.is_empty() {
        let users = Users::of(&host.module);
        for (root, s) in fwd_roots {
            dead_when_empty_guards(&host.module, &users, root, s, &mut work);
        }
    }
    let mut push_cur = |v: ValueId| {
        if let Some(cur) = ctx.current_value(v) && cur.index() < n { work.push(cur); }
    };
    for (&k, r) in &ctx.route.pinned.reads {
        push_cur(k);
        push_cur(r.source);
        if let LaneSet::First(v) | LaneSet::Bit(v) = r.lanes { push_cur(v); }
    }
    for &k in ctx.route.pinned.constants.keys() { push_cur(k); }
    if work.is_empty() { return Vec::new(); }
    let (mut seen, mut preserved, mut any) = (vec![false; n], vec![false; n], false);
    while let Some(id) = work.pop() {
        let idx = id.index();
        if idx >= n || seen[idx] { continue; }
        seen[idx] = true;
        let v = &host.module.values[idx];
        if matches!(v.op, Op::Mask(MaskOp::LaneBit, _) | Op::Host(HostOp::LaneBit { .. })) {
            preserved[idx] = true;
            any = true;
        }
        if v.ty == Ty::Effect || matches!(v.op, Op::Mem(_) | Op::Io(_) | Op::Loaded(_)) { continue; }
        v.op.for_each_operand(|u| if u.index() < n && !seen[u.index()] { work.push(u); });
        if let Some(g) = v.guard && g.0.index() < n && !seen[g.0.index()] { work.push(g.0); }
    }
    if !any { return Vec::new(); }
    for (&lo, &hi) in &host.high_twin {
        if preserved.get(lo.index()).copied().unwrap_or(false) || preserved.get(hi.index()).copied().unwrap_or(false) {
            if let Some(s) = preserved.get_mut(lo.index()) { *s = true; }
            if let Some(s) = preserved.get_mut(hi.index()) { *s = true; }
        }
    }
    preserved
}

impl<'a, 'b> Lowerer<'a, 'b> {
    pub(super) fn const_bool(&mut self, v: ValueId) -> Option<bool> {
        let v = self.resolve_subst(v);
        let val = self.host.module.values.get(v.index())?;
        match &val.op {
            Op::Bits(b) if val.ty == Ty::BOOL => Some(*b != 0),
            _ => None,
        }
    }

    fn not_inner(&mut self, v: ValueId) -> Option<ValueId> {
        let v = self.resolve_subst(v);
        let val = self.host.module.values.get(v.index())?;
        if val.guard.is_some() {
            return None;
        }
        let inner = match &val.op {
            Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }) => *lhs,
            _ => return None,
        };
        Some(self.resolve_subst(inner))
    }

    fn bool_logic_pair(&mut self, v: ValueId, target_op: BoolOp) -> Option<(ValueId, ValueId)> {
        let v = self.resolve_subst(v);
        let val = self.host.module.values.get(v.index())?;
        if val.guard.is_some() {
            return None;
        }
        let (lhs, rhs) = match &val.op {
            Op::Host(HostOp::BoolLogic { op, lhs, rhs: Some(rhs) }) if *op == target_op => (*lhs, *rhs),
            _ => return None,
        };
        Some((self.resolve_subst(lhs), self.resolve_subst(rhs)))
    }

    fn fold_logic_not(
        &mut self,
        block: BlockId,
        anchor: ValueId,
        half: u8,
        op: BoolOp,
        keep: ValueId,
        negated: ValueId,
    ) -> Result<Option<ValueId>, V2Error> {
        let dual_op = if op == BoolOp::And { BoolOp::Or } else { BoolOp::And };
        let short_const = op == BoolOp::Or;
        if keep == negated {
            return Ok(Some(self.ensure_bool_const(short_const)));
        }
        if self.not_inner(keep) == Some(negated) && !self.opposite_slice(half, keep) {
            return Ok(Some(keep));
        }
        if let Some((x, y)) = self.bool_logic_pair(negated, dual_op) && (x == keep || y == keep) {
            return Ok(Some(self.ensure_bool_const(short_const)));
        }
        if let Some((x, y)) = self.bool_logic_pair(negated, op) {
            let other = if x == keep { Some(y) } else if y == keep { Some(x) } else { None };
            if let Some(other) = other && !self.opposite_slice(half, other) {
                let not_other = self.emit_bool_logic(block, anchor, half, BoolOp::Not, other, None)?;
                return Ok(Some(self.emit_bool_logic(block, anchor, half, op, keep, Some(not_other))?));
            }
        }
        Ok(None)
    }

    fn emit_bool_logic(
        &mut self,
        block: BlockId,
        anchor: ValueId,
        half: u8,
        op: BoolOp,
        lhs: ValueId,
        rhs: Option<ValueId>,
    ) -> Result<ValueId, V2Error> {
        let lhs = self.resolve_subst(lhs);
        let rhs = rhs.map(|r| self.resolve_subst(r));
        match (op, rhs) {
            (BoolOp::Not, None) => {
                if let Some(b) = self.const_bool(lhs) {
                    return Ok(self.ensure_bool_const(!b));
                }
                if let Some(inner) = self.not_inner(lhs) && !self.opposite_slice(half, inner) {
                    return Ok(inner);
                }
            }
            (BoolOp::And | BoolOp::Or, Some(r)) => {
                let short = op == BoolOp::Or;
                let (lc, rc) = (self.const_bool(lhs), self.const_bool(r));
                if lc == Some(short) || rc == Some(short) {
                    return Ok(self.ensure_bool_const(short));
                }
                if lc == Some(!short) && !self.opposite_slice(half, r) {
                    return Ok(r);
                }
                if (rc == Some(!short) || lhs == r) && !self.opposite_slice(half, lhs) {
                    return Ok(lhs);
                }
                if let Some(inner) = self.not_inner(r)
                    && let Some(folded) = self.fold_logic_not(block, anchor, half, op, lhs, inner)?
                {
                    return Ok(folded);
                }
                if let Some(inner) = self.not_inner(lhs)
                    && let Some(folded) = self.fold_logic_not(block, anchor, half, op, r, inner)?
                {
                    return Ok(folded);
                }
                let dual_op = if op == BoolOp::And { BoolOp::Or } else { BoolOp::And };
                if let Some((x, y)) = self.bool_logic_pair(r, op)
                    && (x == lhs || y == lhs)
                    && !self.opposite_slice(half, r)
                {
                    return Ok(r);
                }
                if let Some((x, y)) = self.bool_logic_pair(lhs, op)
                    && (x == r || y == r)
                    && !self.opposite_slice(half, lhs)
                {
                    return Ok(lhs);
                }
                if let Some((x, y)) = self.bool_logic_pair(r, dual_op)
                    && (x == lhs || y == lhs)
                    && !self.opposite_slice(half, lhs)
                {
                    return Ok(lhs);
                }
                if let Some((x, y)) = self.bool_logic_pair(lhs, dual_op)
                    && (x == r || y == r)
                    && !self.opposite_slice(half, r)
                {
                    return Ok(r);
                }
            }
            _ => {}
        }
        let offset = self.host.module.values[anchor.index()].offset;
        let ops_buf = [anchor, lhs, rhs.unwrap_or(lhs)];
        let (owner_ops, deps) = if rhs.is_some() { (&ops_buf[..3], &ops_buf[1..3]) } else { (&ops_buf[..2], &ops_buf[1..2]) };
        let owner = self.owner_for(half, owner_ops);
        self.place_after(
            block,
            anchor,
            deps,
            Value { offset, ty: Ty::BOOL, op: Op::Host(HostOp::BoolLogic { op, lhs, rhs }), guard: None },
            owner,
        )
    }

    pub(super) fn materialize(&mut self, root_mask: ValueId, half: u8) -> Result<ValueId, V2Error> {
        enum MatFrame {
            Alias {
                mask: ValueId,
            },
            Select {
                mask: ValueId,
                mask_blk: BlockId,
                offset: usize,
                c: ValueId,
                no: ValueId,
                yes_val: Option<ValueId>,
            },
            UnaryNot {
                mask: ValueId,
                mask_blk: BlockId,
            },
            Binary {
                mask: ValueId,
                mask_blk: BlockId,
                mop: MaskOp,
                rhs: ValueId,
                lhs_val: Option<ValueId>,
            },
            Join {
                mask: ValueId,
                phi_blk: BlockId,
                phi_id: ValueId,
                arms: Vec<(EdgeId, ValueId)>,
                next: usize,
                new_arms: Vec<(EdgeId, ValueId)>,
                owner_ops: Vec<ValueId>,
            },
        }

        let mut stack: Vec<MatFrame> = Vec::new();
        let mut cur = Some(root_mask);
        let mut ret: Option<ValueId> = None;

        loop {
            if let Some(mask) = cur.take() {
                if let Some(&cached) = self.memo.get(&(mask, half)) {
                    ret = Some(self.resolve_subst(cached));
                    continue;
                }
                let mask_blk = self.val_block.get(mask.index()).copied().flatten()
                    .ok_or_else(|| refuse(Phase::Wave, "mask value not placed in any block"))?;
                let offset = self.host.module.values[mask.index()].offset;
                let leaf = match classify_lane_bool(&self.host.module, mask) {
                    Some(OwnedLaneBool::Const(b)) => Some(self.ensure_bool_const(b)),
                    Some(OwnedLaneBool::Lane(c)) | Some(OwnedLaneBool::PairLane(c, _)) if half == 0 => {
                        let c = self.resolve_subst(c);
                        Some(if self.opposite_slice(0, c) {
                            self.emit_lane_bit_fallback(mask, mask_blk, offset, 0)?
                        } else if tests_existence(self.host, &self.ctx, 0) {
                            let ex = self.ensure_lane_exists(0)?;
                            self.emit_bool_logic(mask_blk, mask, 0, BoolOp::And, c, Some(ex))?
                        } else {
                            c
                        })
                    }
                    Some(OwnedLaneBool::Lane(c)) => {
                        let c_half = self.resolve_for_half(c, half)?;
                        Some(if self.opposite_slice(half, c_half) {
                            self.emit_lane_bit_fallback(mask, mask_blk, offset, half)?
                        } else if tests_existence(self.host, &self.ctx, half) {
                            let ex = self.ensure_lane_exists(half)?;
                            self.emit_bool_logic(mask_blk, mask, half, BoolOp::And, c_half, Some(ex))?
                        } else {
                            c_half
                        })
                    }
                    Some(OwnedLaneBool::PairLane(_, hi)) => {
                        let hi = self.resolve_subst(hi);
                        Some(if self.opposite_slice(half, hi) {
                            self.emit_lane_bit_fallback(mask, mask_blk, offset, half)?
                        } else if tests_existence(self.host, &self.ctx, half) {
                            let ex = self.ensure_lane_exists(half)?;
                            self.emit_bool_logic(mask_blk, mask, half, BoolOp::And, hi, Some(ex))?
                        } else {
                            hi
                        })
                    }
                    Some(OwnedLaneBool::Node(mop, args, len)) => {
                        match (mop, &args[..len]) {
                            (MaskOp::Not, &[a0]) => {
                                stack.push(MatFrame::UnaryNot { mask, mask_blk });
                                cur = Some(a0);
                            }
                            (MaskOp::And | MaskOp::Or | MaskOp::AndN2 | MaskOp::OrN2 | MaskOp::Xor, &[a0, a1]) => {
                                stack.push(MatFrame::Binary { mask, mask_blk, mop, rhs: a1, lhs_val: None });
                                cur = Some(a0);
                            }
                            _ => return Err(refuse(Phase::Wave, "unsupported mask op in lane bool lowering")),
                        }
                        None
                    }
                    Some(OwnedLaneBool::Select(cond, yes, no)) => {
                        let c = self.resolve_for_half(cond, half)?;
                        if self.opposite_slice(half, c) {
                            Some(self.emit_lane_bit_fallback(mask, mask_blk, offset, half)?)
                        } else if let Some(b) = self.const_bool(c) {
                            stack.push(MatFrame::Alias { mask });
                            cur = Some(if b { yes } else { no });
                            None
                        } else {
                            stack.push(MatFrame::Select { mask, mask_blk, offset, c, no, yes_val: None });
                            cur = Some(yes);
                            None
                        }
                    }
                    Some(OwnedLaneBool::Join) => {
                        let arms: Vec<(EdgeId, ValueId)> = match &self.host.module.values[mask.index()].op {
                            Op::Phi(arms) => arms.clone(),
                            _ => return Err(refuse(Phase::Wave, "LaneBool::Join on non-Phi value")),
                        };
                        let init_owner = if !self.host.half_origin.is_empty() && half == 1 {
                            SliceOwner::Slice(1)
                        } else {
                            SliceOwner::Shared
                        };
                        let phi_id = self.push_phi(
                            mask_blk,
                            Value { offset, ty: Ty::BOOL, op: Op::Phi(Vec::new()), guard: None },
                            init_owner,
                        );
                        // Memoize before descending so loop-carried mask phi cycles resolve to this bool phi.
                        self.memo.insert((mask, half), phi_id);
                        let new_arms = Vec::with_capacity(arms.len());
                        let mut owner_ops = Vec::with_capacity(arms.len() + 1);
                        owner_ops.push(mask);
                        if let Some(&(_, first_arm)) = arms.first() {
                            stack.push(MatFrame::Join {
                                mask,
                                phi_blk: mask_blk,
                                phi_id,
                                arms,
                                next: 0,
                                new_arms,
                                owner_ops,
                            });
                            cur = Some(first_arm);
                        } else {
                            ret = Some(self.finish_join(mask, mask_blk, half, phi_id, new_arms, owner_ops));
                        }
                        None
                    }
                    Some(OwnedLaneBool::Word) | None => Some(self.emit_lane_bit_fallback(mask, mask_blk, offset, half)?),
                };
                if let Some(res) = leaf {
                    self.memo.insert((mask, half), res);
                    ret = Some(res);
                }
                continue;
            }

            let child_res = ret.take().expect("materialize child result");
            let Some(frame) = stack.pop() else {
                return Ok(child_res);
            };
            match frame {
                MatFrame::Alias { mask } => {
                    self.memo.insert((mask, half), child_res);
                    ret = Some(child_res);
                }
                MatFrame::Select { mask, mask_blk, offset, c, no, yes_val: None } => {
                    stack.push(MatFrame::Select { mask, mask_blk, offset, c, no, yes_val: Some(child_res) });
                    cur = Some(no);
                }
                MatFrame::Select { mask, mask_blk, offset, c, yes_val: Some(y), .. } => {
                    let (y, n) = (self.resolve_subst(y), self.resolve_subst(child_res));
                    let (yc, nc) = (self.const_bool(y), self.const_bool(n));
                    let res = if y == n && !self.opposite_slice(half, y) {
                        y
                    } else if yc == Some(true) && nc == Some(false) && !self.opposite_slice(half, c) {
                        c
                    } else if yc == Some(false) && nc == Some(true) {
                        self.emit_bool_logic(mask_blk, mask, half, BoolOp::Not, c, None)?
                    } else if nc == Some(false) {
                        self.emit_bool_logic(mask_blk, mask, half, BoolOp::And, c, Some(y))?
                    } else if yc == Some(true) {
                        self.emit_bool_logic(mask_blk, mask, half, BoolOp::Or, c, Some(n))?
                    } else {
                        let owner = self.owner_for(half, &[mask, c, y, n]);
                        self.place_after(
                            mask_blk,
                            mask,
                            &[c, y, n],
                            Value { offset, ty: Ty::BOOL, op: Op::Select { condition: c, yes: y, no: n }, guard: None },
                            owner,
                        )?
                    };
                    self.memo.insert((mask, half), res);
                    ret = Some(res);
                }
                MatFrame::UnaryNot { mask, mask_blk } => {
                    let res = self.emit_bool_logic(mask_blk, mask, half, BoolOp::Not, child_res, None)?;
                    self.memo.insert((mask, half), res);
                    ret = Some(res);
                }
                MatFrame::Binary { mask, mask_blk, mop, rhs, lhs_val: None } => {
                    stack.push(MatFrame::Binary { mask, mask_blk, mop, rhs, lhs_val: Some(child_res) });
                    cur = Some(rhs);
                }
                MatFrame::Binary { mask, mask_blk, mop, lhs_val: Some(p), .. } => {
                    let res = self.finish_binary_node(mask, mask_blk, half, mop, p, child_res)?;
                    self.memo.insert((mask, half), res);
                    ret = Some(res);
                }
                MatFrame::Join { mask, phi_blk, phi_id, arms, mut next, mut new_arms, mut owner_ops } => {
                    let edge = arms[next].0;
                    new_arms.push((edge, child_res));
                    if child_res != phi_id {
                        owner_ops.push(child_res);
                    }
                    next += 1;
                    if next < arms.len() {
                        let next_arm = arms[next].1;
                        stack.push(MatFrame::Join { mask, phi_blk, phi_id, arms, next, new_arms, owner_ops });
                        cur = Some(next_arm);
                    } else {
                        ret = Some(self.finish_join(mask, phi_blk, half, phi_id, new_arms, owner_ops));
                    }
                }
            }
        }
    }

    fn finish_binary_node(
        &mut self,
        mask: ValueId,
        mask_blk: BlockId,
        half: u8,
        mop: MaskOp,
        p: ValueId,
        q: ValueId,
    ) -> Result<ValueId, V2Error> {
        match mop {
            MaskOp::And | MaskOp::Or => {
                let op = if mop == MaskOp::And { BoolOp::And } else { BoolOp::Or };
                self.emit_bool_logic(mask_blk, mask, half, op, p, Some(q))
            }
            MaskOp::AndN2 => {
                let (p, q) = (self.resolve_subst(p), self.resolve_subst(q));
                let (pc, qc) = (self.const_bool(p), self.const_bool(q));
                if qc == Some(false) && !self.opposite_slice(half, p) {
                    return Ok(p);
                }
                if qc == Some(true) || pc == Some(false) || p == q {
                    return Ok(self.ensure_bool_const(false));
                }
                if let Some(folded) = self.fold_logic_not(mask_blk, mask, half, BoolOp::And, p, q)? {
                    return Ok(folded);
                }
                let nq = self.emit_bool_logic(mask_blk, mask, half, BoolOp::Not, q, None)?;
                self.emit_bool_logic(mask_blk, mask, half, BoolOp::And, p, Some(nq))
            }
            MaskOp::OrN2 => {
                let (p, q) = (self.resolve_subst(p), self.resolve_subst(q));
                let (pc, qc) = (self.const_bool(p), self.const_bool(q));
                if qc == Some(true) && !self.opposite_slice(half, p) {
                    return Ok(p);
                }
                if qc == Some(false) || pc == Some(true) || p == q {
                    return Ok(self.ensure_bool_const(true));
                }
                if let Some(folded) = self.fold_logic_not(mask_blk, mask, half, BoolOp::Or, p, q)? {
                    return Ok(folded);
                }
                let nq = self.emit_bool_logic(mask_blk, mask, half, BoolOp::Not, q, None)?;
                self.emit_bool_logic(mask_blk, mask, half, BoolOp::Or, p, Some(nq))
            }
            MaskOp::Xor => {
                let (p, q) = (self.resolve_subst(p), self.resolve_subst(q));
                if p == q {
                    return Ok(self.ensure_bool_const(false));
                }
                let (pc, qc) = (self.const_bool(p), self.const_bool(q));
                if pc == Some(false) && !self.opposite_slice(half, q) {
                    return Ok(q);
                }
                if qc == Some(false) && !self.opposite_slice(half, p) {
                    return Ok(p);
                }
                if pc == Some(true) {
                    return self.emit_bool_logic(mask_blk, mask, half, BoolOp::Not, q, None);
                }
                if qc == Some(true) {
                    return self.emit_bool_logic(mask_blk, mask, half, BoolOp::Not, p, None);
                }
                let nq = self.emit_bool_logic(mask_blk, mask, half, BoolOp::Not, q, None)?;
                let offset = self.host.module.values[mask.index()].offset;
                let owner = self.owner_for(half, &[mask, p, nq, q]);
                self.place_after(
                    mask_blk,
                    mask,
                    &[p, nq, q],
                    Value { offset, ty: Ty::BOOL, op: Op::Select { condition: p, yes: nq, no: q }, guard: None },
                    owner,
                )
            }
            _ => Err(refuse(Phase::Wave, "unsupported mask op in lane bool lowering")),
        }
    }

    fn finish_join(
        &mut self,
        mask: ValueId,
        phi_blk: BlockId,
        half: u8,
        phi_id: ValueId,
        new_arms: Vec<(EdgeId, ValueId)>,
        owner_ops: Vec<ValueId>,
    ) -> ValueId {
        if !self.host.half_origin.is_empty() {
            self.host.half_origin[phi_id.index()].owner = self.owner_for(half, &owner_ops);
        }
        let mut same: Option<ValueId> = None;
        let mut all_same = true;
        for &(_, arm_bool) in &new_arms {
            let arm_bool = self.resolve_subst(arm_bool);
            if arm_bool == phi_id {
                continue;
            }
            match same {
                None => same = Some(arm_bool),
                Some(prev) if prev == arm_bool => {}
                Some(_) => {
                    all_same = false;
                    break;
                }
            }
        }
        self.host.module.values[phi_id.index()].op = Op::Phi(new_arms);
        if all_same
            && let Some(same_v) = same
            && self.val_block.get(same_v.index()).copied().flatten() != Some(phi_blk)
            && (self.host.half_origin.is_empty() || owner_compatible(self.host, phi_id, same_v))
        {
            self.memo.insert((mask, half), same_v);
            self.record_subst(phi_id, same_v);
            return same_v;
        }
        phi_id
    }

    fn emit_slice_bool_copy(&mut self, site: TwinSite, half: u8, offset: usize, src: ValueId) -> Result<ValueId, V2Error> {
        let src = self.resolve_subst(src);
        let (op, has_dep) = match &self.host.module.values[src.index()].op {
            Op::Bits(b) => (Op::Bits(*b), false),
            _ => (Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: src, rhs: Some(src) }), true),
        };
        let value = Value { offset, ty: Ty::BOOL, op, guard: None };
        let owner = SliceOwner::Slice(half);
        match site {
            TwinSite::Before(blk, before) => {
                let idx = self.orig_inst_index(blk, before, "anchor value missing from its block")?;
                Ok(self.push_before(blk, idx, value, owner))
            }
            TwinSite::After(lo_blk, lo_anchor, hi_blk, hi_anchor) => {
                let (blk, anchor) = if half == 0 { (lo_blk, lo_anchor) } else { (hi_blk, hi_anchor) };
                let dep = [src];
                self.place_after(blk, anchor, if has_dep { &dep[..] } else { &[] }, value, owner)
            }
        }
    }

    pub(super) fn ensure_high_twin(&mut self, site: TwinSite, offset: usize, lo: ValueId, hi: ValueId) -> Result<(ValueId, ValueId), V2Error> {
        let lo = self.resolve_subst(lo);
        let hi = self.resolve_subst(hi);
        if lo == hi || self.host.high_twin.get(&lo) == Some(&hi) {
            return Ok((lo, hi));
        }
        let reuse_lo = self.host.origin_of(lo).is_some_and(|o| o.owner == SliceOwner::Slice(0) && o.guest.is_none())
            && !self.host.high_twin.contains_key(&lo);
        let twin_lo = if reuse_lo { lo } else { self.emit_slice_bool_copy(site, 0, offset, lo)? };
        let reuse_hi = self.host.origin_of(hi).is_some_and(|o| o.owner == SliceOwner::Slice(1) && o.guest.is_none());
        let twin_hi = if reuse_hi { hi } else { self.emit_slice_bool_copy(site, 1, offset, hi)? };
        self.host.high_twin.insert(twin_lo, twin_hi);
        Ok((twin_lo, twin_hi))
    }
}
