use super::detail::{
    block_forces_exit, forces_dir, is_cap_hit, leading_phi_count, push_val, refuse_at,
};
use crate::v2::cfg::{BlockId, Dominance, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::host::{HostModule, LoweredRendezvousIf, LoweredRendezvousLoop};
use crate::v2::ir::{BoolOp, CmpOp, FxMap, FxSet, HostOp, IntOp, Module, Op, Ty, Value, ValueId};

pub(super) const MAX_CAP_PATH_NODES: usize = 4096;
pub(super) const MAX_CAP_PATH_DEPTH: usize = 64;
const EVAL_DEPTH: u8 = 8;

pub(super) struct BreakSteerPlan {
    pub(super) steer: Vec<(BlockId, bool)>,
    pub(super) capture_break: BlockId,
}

fn arm_reaches_break_directly(nodes: &[StructuredNode], breaks: &FxSet<BlockId>) -> Option<BlockId> {
    nodes.iter().find_map(|n| match n {
        StructuredNode::Block(b) if breaks.contains(b) => Some(*b),
        _ => None,
    })
}

fn rendezvous_break_path(
    m: &Module,
    nodes: &[StructuredNode],
    breaks: &FxSet<BlockId>,
    rv_ifs: &FxSet<BlockId>,
    descend_rv_ifs: bool,
    depth: usize,
    budget: &mut usize,
) -> Option<BreakSteerPlan> {
    if depth == 0 || *budget == 0 {
        return None;
    }
    let mut best: Option<BreakSteerPlan> = None;
    for node in nodes.iter().rev() {
        if *budget == 0 {
            break;
        }
        *budget -= 1;
        match node {
            StructuredNode::Block(b) if breaks.contains(b) => {
                return Some(BreakSteerPlan { steer: Vec::new(), capture_break: *b });
            }
            StructuredNode::If { header, yes, no, .. } => {
                if rv_ifs.contains(header) && !descend_rv_ifs {
                    continue;
                }
                let direct = match &m.blocks[header.0].terminator {
                    Terminator::If { yes: ye, no: ne, .. } => {
                        if breaks.contains(&ye.to) {
                            Some(BreakSteerPlan { steer: vec![(*header, true)], capture_break: ye.to })
                        } else if let Some(brk) = arm_reaches_break_directly(yes, breaks) {
                            Some(BreakSteerPlan { steer: vec![(*header, true)], capture_break: brk })
                        } else if breaks.contains(&ne.to) {
                            Some(BreakSteerPlan { steer: vec![(*header, false)], capture_break: ne.to })
                        } else {
                            arm_reaches_break_directly(no, breaks)
                                .map(|brk| BreakSteerPlan { steer: vec![(*header, false)], capture_break: brk })
                        }
                    }
                    _ => None,
                };
                let found = direct.or_else(|| {
                    [(yes, true), (no, false)]
                        .into_iter()
                        .filter_map(|(arm, y)| {
                            let mut plan = rendezvous_break_path(
                                m,
                                arm,
                                breaks,
                                rv_ifs,
                                descend_rv_ifs,
                                depth - 1,
                                budget,
                            )?;
                            plan.steer.insert(0, (*header, y));
                            Some(plan)
                        })
                        .min_by_key(|p| p.steer.len())
                });
                if let Some(p) = found
                    && best.as_ref().is_none_or(|b| p.steer.len() < b.steer.len())
                {
                    best = Some(p);
                }
            }
            _ => {}
        }
    }
    best
}

pub(super) fn plan_rendezvous_break_steer(
    host: &HostModule,
    rl: &LoweredRendezvousLoop,
    body: &[StructuredNode],
    rv_ifs: &FxSet<BlockId>,
    offset: u32,
) -> Result<BreakSteerPlan, V2Error> {
    let m = &host.module;
    let breaks: FxSet<BlockId> = rl.breaks.iter().map(|&(brk, _)| brk).collect();
    let hdr_break = (!rv_ifs.contains(&rl.header))
        .then(|| match m.blocks[rl.header.0].terminator {
            Terminator::If { yes, .. } if breaks.contains(&yes.to) => {
                Some(BreakSteerPlan { steer: vec![(rl.header, true)], capture_break: yes.to })
            }
            Terminator::If { no, .. } if breaks.contains(&no.to) => {
                Some(BreakSteerPlan { steer: vec![(rl.header, false)], capture_break: no.to })
            }
            _ => None,
        })
        .flatten();
    let mut budget = MAX_CAP_PATH_NODES;
    let outside = rendezvous_break_path(m, body, &breaks, rv_ifs, false, MAX_CAP_PATH_DEPTH, &mut budget)
        .or(hdr_break);
    if let Some(plan) = outside {
        return Ok(plan);
    }
    let mut budget = MAX_CAP_PATH_NODES;
    rendezvous_break_path(m, body, &breaks, rv_ifs, true, MAX_CAP_PATH_DEPTH, &mut budget).ok_or_else(|| {
        refuse_at(offset, "capped lowered rendezvous loop has no steerable break capture path")
    })
}

pub(in crate::v2) fn eval_forced(
    m: &Module,
    v: ValueId,
    active_vals: &[ValueId],
    hit: ValueId,
    want: bool,
    depth: u8,
) -> bool {
    if v == hit || active_vals.contains(&v) {
        return want;
    }
    let Some(val) = m.values.get(v.index()) else {
        return false;
    };
    if val.guard.is_some() {
        return false;
    }
    if let Op::Bits(b) = val.op
        && val.ty == Ty::BOOL
    {
        return (b != 0) == want;
    }
    if depth == 0 {
        return false;
    }
    let d = depth - 1;
    match &val.op {
        Op::Host(HostOp::BoolLogic { op, lhs, rhs }) => match (*op, *lhs, *rhs) {
            (BoolOp::Not, l, None) => eval_forced(m, l, active_vals, hit, !want, d),
            (BoolOp::Or, l, Some(r)) => {
                if want {
                    eval_forced(m, l, active_vals, hit, true, d)
                        || eval_forced(m, r, active_vals, hit, true, d)
                } else {
                    eval_forced(m, l, active_vals, hit, false, d)
                        && eval_forced(m, r, active_vals, hit, false, d)
                }
            }
            (BoolOp::And, l, Some(r)) => {
                if !want {
                    eval_forced(m, l, active_vals, hit, false, d)
                        || eval_forced(m, r, active_vals, hit, false, d)
                } else {
                    eval_forced(m, l, active_vals, hit, true, d)
                        && eval_forced(m, r, active_vals, hit, true, d)
                }
            }
            _ => false,
        },
        Op::Select { condition, yes, no } if val.ty == Ty::BOOL => {
            if eval_forced(m, *condition, active_vals, hit, true, d) {
                eval_forced(m, *yes, active_vals, hit, want, d)
            } else if eval_forced(m, *condition, active_vals, hit, false, d) {
                eval_forced(m, *no, active_vals, hit, want, d)
            } else {
                eval_forced(m, *yes, active_vals, hit, want, d)
                    && eval_forced(m, *no, active_vals, hit, want, d)
            }
        }
        _ => false,
    }
}

struct RvLoopInfo {
    break_set: FxSet<BlockId>,
    def_block: FxMap<ValueId, BlockId>,
    active_phi_in_block: FxMap<BlockId, ValueId>,
    brk_act_out: FxMap<BlockId, ValueId>,
    brk_latch_selects: FxMap<BlockId, Vec<ValueId>>,
}

impl RvLoopInfo {
    fn analyze(m: &Module, rl: &LoweredRendezvousLoop) -> Self {
        let loop_set: FxSet<BlockId> = rl.blocks.iter().copied().collect();
        let break_set: FxSet<BlockId> = rl.breaks.iter().map(|&(brk, _)| brk).collect();
        let mut def_block: FxMap<ValueId, BlockId> = FxMap::default();
        for &b in &rl.blocks {
            if let Some(blk) = m.blocks.get(b.0) {
                for &id in &blk.instructions {
                    def_block.insert(id, b);
                }
            }
        }

        let mut active_phis: FxSet<ValueId> = FxSet::default();
        let mut active_phi_in_block: FxMap<BlockId, ValueId> = FxMap::default();
        let mut brk_act_out: FxMap<BlockId, ValueId> = FxMap::default();
        let mut seen: FxSet<ValueId> = FxSet::default();
        let mut work = vec![rl.active_continuing, rl.active_header];
        for &v in &work {
            seen.insert(v);
        }
        while let Some(v) = work.pop() {
            let Some(&db) = def_block.get(&v) else { continue };
            let Some(Op::Phi(arms)) = m.values.get(v.index()).map(|val| &val.op) else { continue };
            active_phis.insert(v);
            active_phi_in_block.insert(db, v);
            for &(edge, arg) in arms {
                if break_set.contains(&edge.from) {
                    brk_act_out.entry(edge.from).or_insert(arg);
                }
                if let Some(&arg_blk) = def_block.get(&arg)
                    && break_set.contains(&arg_blk)
                {
                    brk_act_out.entry(arg_blk).or_insert(arg);
                }
                if loop_set.contains(&edge.from) && seen.insert(arg) {
                    work.push(arg);
                }
            }
        }
        if let Some(&b) = def_block.get(&rl.active_continuing)
            && break_set.contains(&b)
        {
            brk_act_out.entry(b).or_insert(rl.active_continuing);
        }
        for &(brk, _) in &rl.breaks {
            if brk_act_out.contains_key(&brk) {
                continue;
            }
            let mut prev = brk;
            for _ in 0..rl.blocks.len() {
                let Some(Terminator::Jump(e)) = m.blocks.get(prev.0).map(|b| &b.terminator) else {
                    break;
                };
                if let Some(&phi) = active_phi_in_block.get(&e.to)
                    && let Some(Op::Phi(arms)) = m.values.get(phi.index()).map(|v| &v.op)
                    && let Some(&(_, arg)) = arms.iter().find(|&&(edge, _)| edge.from == prev)
                {
                    brk_act_out.insert(brk, arg);
                    break;
                }
                if e.to == rl.continuing {
                    brk_act_out.insert(brk, rl.active_continuing);
                    break;
                }
                prev = e.to;
            }
        }

        let mut live_seen: FxSet<ValueId> = FxSet::default();
        let mut live_work: Vec<ValueId> = Vec::new();
        let mut add_root = |u: ValueId| {
            if let Some(val) = m.values.get(u.index())
                && val.ty != Ty::Effect
                && u != rl.active_continuing
                && !active_phis.contains(&u)
                && def_block.contains_key(&u)
                && live_seen.insert(u)
            {
                live_work.push(u);
            }
        };
        if let Some(merge_blk) = m.blocks.get(rl.merge.0) {
            for &id in &merge_blk.instructions {
                let Some(val) = m.values.get(id.index()) else { continue };
                match &val.op {
                    Op::Phi(arms) => {
                        for &(edge, arg) in arms {
                            if edge.from == rl.continuing {
                                add_root(arg);
                            }
                        }
                    }
                    Op::DescriptorPhi(arms) => {
                        for (edge, arm) in arms {
                            if edge.from == rl.continuing
                                && let crate::v2::ir::DescriptorArm::Bound(arg) = arm
                            {
                                add_root(*arg);
                            }
                        }
                    }
                    _ => break,
                }
            }
        }
        for (bi, blk) in m.blocks.iter().enumerate() {
            let ub = BlockId(bi);
            if loop_set.contains(&ub) {
                continue;
            }
            add_root(blk.exec.0);
            for e in blk.terminator.edges() {
                add_root(e.exec.0);
            }
            match blk.terminator {
                Terminator::If { condition, .. } => add_root(condition),
                Terminator::Switch { selector, .. } => add_root(selector),
                _ => {}
            }
            for &inst in &blk.instructions {
                let Some(val) = m.values.get(inst.index()) else { continue };
                if ub == rl.merge && matches!(val.op, Op::Phi(_) | Op::DescriptorPhi(_)) {
                    continue;
                }
                val.op.for_each_operand(|u| add_root(u));
                if let Some(g) = val.guard {
                    add_root(g.0);
                }
            }
        }

        let mut brk_latch_selects: FxMap<BlockId, Vec<ValueId>> = FxMap::default();
        while let Some(v) = live_work.pop() {
            let Some(&db) = def_block.get(&v) else { continue };
            let Some(val) = m.values.get(v.index()) else { continue };
            match &val.op {
                Op::Phi(arms) => {
                    for &(edge, arg) in arms {
                        if loop_set.contains(&edge.from) && live_seen.insert(arg) {
                            live_work.push(arg);
                        }
                    }
                }
                Op::DescriptorPhi(arms) => {
                    for (edge, arm) in arms {
                        if loop_set.contains(&edge.from)
                            && let crate::v2::ir::DescriptorArm::Bound(arg) = arm
                            && live_seen.insert(*arg)
                        {
                            live_work.push(*arg);
                        }
                    }
                }
                Op::Select { no, .. } if break_set.contains(&db) => {
                    brk_latch_selects.entry(db).or_default().push(v);
                    if live_seen.insert(*no) {
                        live_work.push(*no);
                    }
                }
                _ => {}
            }
        }
        for (&brk, sels) in &mut brk_latch_selects {
            if let Some(blk) = m.blocks.get(brk.0) {
                sels.sort_unstable_by_key(|id| {
                    blk.instructions.iter().position(|x| x == id).unwrap_or(usize::MAX)
                });
                sels.dedup();
            }
        }

        Self {
            break_set,
            def_block,
            active_phi_in_block,
            brk_act_out,
            brk_latch_selects,
        }
    }

    fn dominating_active(&self, m: &Module, dom: &Dominance, b: BlockId) -> Option<ValueId> {
        let mut cur = Some(b.0);
        for _ in 0..m.blocks.len() {
            let c = cur?;
            let cb = BlockId(c);
            if cb != b
                && let Some(&out) = self.brk_act_out.get(&cb)
            {
                return Some(out);
            }
            if let Some(&phi) = self.active_phi_in_block.get(&cb) {
                return Some(phi);
            }
            cur = dom.idom(c);
        }
        None
    }

    fn break_captures_all_active(
        &self,
        m: &Module,
        dom: &Dominance,
        brk: BlockId,
        hit: ValueId,
    ) -> bool {
        let Some(&act_out) = self.brk_act_out.get(&brk) else {
            return false;
        };
        let Some(prev_act) = self.dominating_active(m, dom, brk) else {
            return false;
        };
        let active_vals = [prev_act];
        if !eval_forced(m, act_out, &active_vals, hit, false, EVAL_DEPTH) {
            return false;
        }
        if let Some(sels) = self.brk_latch_selects.get(&brk) {
            for &sel in sels {
                let Some(Op::Select { condition, .. }) = m.values.get(sel.index()).map(|v| &v.op) else {
                    return false;
                };
                if !eval_forced(m, *condition, &active_vals, hit, true, EVAL_DEPTH) {
                    return false;
                }
            }
        }
        true
    }
}

fn u32_const_unguarded(m: &Module, v: ValueId) -> Option<u32> {
    let val = m.values.get(v.index())?;
    (val.guard.is_none() && val.ty == Ty::U32)
        .then(|| match val.op {
            Op::Bits(b) => u32::try_from(b).ok(),
            _ => None,
        })
        .flatten()
}

fn vote_publish_of_read(m: &Module, v: ValueId) -> Option<(ValueId, ValueId)> {
    let val = m.values.get(v.index())?;
    if val.guard.is_some() {
        return None;
    }
    let Op::Host(HostOp::VoteRead { publish, .. }) = val.op else {
        return None;
    };
    let pub_val = m.values.get(publish.index())?;
    if pub_val.guard.is_some() {
        return None;
    }
    let Op::Host(HostOp::VotePublish { take_yes, take_no, .. }) = pub_val.op else {
        return None;
    };
    Some((take_yes, take_no))
}

/// The per-lane name of a branch condition `post::uniform_votes` wrapped; it holds only once the caller decodes it as a `VoteRead`.
fn vote_condition(m: &Module, cond: ValueId) -> ValueId {
    match m.values.get(cond.index()) {
        Some(&Value { op: Op::Host(HostOp::SubgroupAnyBool { pred }), guard: None, .. }) => pred,
        _ => cond,
    }
}

pub(super) fn vote_forces_arm_for_active(
    m: &Module,
    rv: &LoweredRendezvousIf,
    cond: ValueId,
    arm_is_yes: bool,
    active_vals: &[ValueId],
    hit: ValueId,
) -> bool {
    if eval_forced(m, cond, active_vals, hit, arm_is_yes, EVAL_DEPTH) {
        return true;
    }
    let cond = vote_condition(m, cond);
    let check_val = if arm_is_yes {
        cond
    } else if let Some(val) = m.values.get(cond.index())
        && val.guard.is_none()
        && let Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }) = val.op
    {
        lhs
    } else {
        return false;
    };
    let Some(cmp_val) = m.values.get(check_val.index()).filter(|v| v.guard.is_none()) else {
        return false;
    };
    let Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, args) = &cmp_val.op else {
        return false;
    };
    let [a, b] = *args.as_slice() else { return false };
    let masked = match (u32_const_unguarded(m, a), u32_const_unguarded(m, b)) {
        (None, Some(0)) => a,
        (Some(0), None) => b,
        _ => return false,
    };
    let Some(mask_val) = m.values.get(masked.index()).filter(|v| v.guard.is_none()) else {
        return false;
    };
    match &mask_val.op {
        Op::Int(IntOp::And, and_args) => {
            let [x, y] = *and_args.as_slice() else { return false };
            let (voted, bit) = match (u32_const_unguarded(m, x), u32_const_unguarded(m, y)) {
                (None, Some(k)) => (x, k),
                (Some(k), None) => (y, k),
                _ => return false,
            };
            let Some((take_yes, take_no)) = vote_publish_of_read(m, voted) else {
                return false;
            };
            if (!rv.per_wave_vote && bit == 1) || (rv.per_wave_vote && bit == 0xF) {
                eval_forced(m, take_yes, active_vals, hit, true, EVAL_DEPTH)
            } else if !rv.per_wave_vote && bit == 2 {
                eval_forced(m, take_no, active_vals, hit, true, EVAL_DEPTH)
            } else {
                false
            }
        }
        Op::Int(IntOp::AndN2, n2_args) if rv.per_wave_vote => {
            let [raw_n, _y_bits] = *n2_args.as_slice() else { return false };
            let Some(Op::Int(IntOp::And, raw_args)) =
                m.values.get(raw_n.index()).filter(|v| v.guard.is_none()).map(|v| &v.op)
            else {
                return false;
            };
            let [rx, ry] = *raw_args.as_slice() else { return false };
            let hi = match (u32_const_unguarded(m, rx), u32_const_unguarded(m, ry)) {
                (None, Some(0xF)) => rx,
                (Some(0xF), None) => ry,
                _ => return false,
            };
            let Some(Op::Int(IntOp::Lshr, sh_args)) =
                m.values.get(hi.index()).filter(|v| v.guard.is_none()).map(|v| &v.op)
            else {
                return false;
            };
            let [voted, sh] = *sh_args.as_slice() else { return false };
            if u32_const_unguarded(m, sh) != Some(4) {
                return false;
            }
            let Some((take_yes, take_no)) = vote_publish_of_read(m, voted) else {
                return false;
            };
            eval_forced(m, take_no, active_vals, hit, true, EVAL_DEPTH)
                && eval_forced(m, take_yes, active_vals, hit, false, EVAL_DEPTH)
        }
        _ => false,
    }
}

pub(super) fn steer_break_capture(
    host: &mut HostModule,
    header: BlockId,
    brk: BlockId,
    hit: ValueId,
    offset: u32,
) -> Result<(), V2Error> {
    let Some(rl) = host.lowered_rendezvous_loops.iter().find(|rl| rl.header == header).cloned() else {
        return Ok(());
    };
    let dom = Dominance::forward(&host.module);
    let info = RvLoopInfo::analyze(&host.module, &rl);
    if info.break_captures_all_active(&host.module, &dom, brk, hit) {
        return Ok(());
    }
    let err = || refuse_at(offset, "capped lowered rendezvous loop capture predicate cannot be steered");
    let Some(&act_out) = info.brk_act_out.get(&brk) else {
        return Err(err());
    };
    let Some(prev_act) = info.dominating_active(&host.module, &dom, brk) else {
        return Err(err());
    };
    let prev_val = host.module.values.get(prev_act.index()).ok_or_else(err)?;
    if prev_val.ty != Ty::BOOL || prev_val.guard.is_some() {
        return Err(err());
    }

    let off = offset as usize;
    let cap_hit_act = push_val(
        host,
        off,
        Ty::BOOL,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: prev_act, rhs: Some(hit) }),
    );
    let phi_end = leading_phi_count(&host.module, brk);
    host.module.blocks[brk.0].instructions.insert(phi_end, cap_hit_act);

    let mut widened: FxMap<ValueId, ValueId> = FxMap::default();
    let mut widen_before = |host: &mut HostModule, pred: ValueId, before_inst: ValueId| -> Result<ValueId, V2Error> {
        let Some(pos) = host.module.blocks[brk.0].instructions.iter().position(|&x| x == before_inst) else {
            return Err(err());
        };
        if let Some(&existing) = widened.get(&pred)
            && host.module.blocks[brk.0]
                .instructions
                .iter()
                .position(|&x| x == existing)
                .is_some_and(|ep| ep < pos)
        {
            return Ok(existing);
        }
        let pval = host.module.values.get(pred.index()).ok_or_else(err)?;
        if pval.ty != Ty::BOOL || pval.guard.is_some() {
            return Err(err());
        }
        let w = push_val(
            host,
            off,
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: pred, rhs: Some(cap_hit_act) }),
        );
        host.module.blocks[brk.0].instructions.insert(pos, w);
        widened.insert(pred, w);
        Ok(w)
    };

    let act_in_brk_and_not = (info.def_block.get(&act_out) == Some(&brk))
        .then(|| {
            let val = host.module.values.get(act_out.index())?;
            if val.guard.is_some() {
                return None;
            }
            let Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs, rhs: Some(rhs) }) = val.op else {
                return None;
            };
            let other = if lhs == prev_act {
                rhs
            } else if rhs == prev_act {
                lhs
            } else {
                return None;
            };
            let oval = host.module.values.get(other.index())?;
            if oval.guard.is_some() {
                return None;
            }
            let Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: pred, rhs: None }) = oval.op else {
                return None;
            };
            Some(pred)
        })
        .flatten();

    if !eval_forced(&host.module, act_out, &[prev_act], hit, false, EVAL_DEPTH) {
        if let Some(cap_pred) = act_in_brk_and_not {
            let w = widen_before(host, cap_pred, act_out)?;
            let stay_steered = push_val(
                host,
                off,
                Ty::BOOL,
                Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: w, rhs: None }),
            );
            let act_pos = host.module.blocks[brk.0]
                .instructions
                .iter()
                .position(|&x| x == act_out)
                .ok_or_else(err)?;
            host.module.blocks[brk.0].instructions.insert(act_pos, stay_steered);
            host.module.values[act_out.index()].op =
                Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: prev_act, rhs: Some(stay_steered) });
        } else {
            let aval = host.module.values.get(act_out.index()).ok_or_else(err)?;
            if aval.ty != Ty::BOOL || aval.guard.is_some() {
                return Err(err());
            }
            let not_hit = push_val(
                host,
                off,
                Ty::BOOL,
                Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: hit, rhs: None }),
            );
            let act_steered = push_val(
                host,
                off,
                Ty::BOOL,
                Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act_out, rhs: Some(not_hit) }),
            );
            host.module.blocks[brk.0].instructions.extend([not_hit, act_steered]);
            let mut rewired = false;
            let mut prev = brk;
            for _ in 0..rl.blocks.len() {
                let Some(Terminator::Jump(e)) = host.module.blocks.get(prev.0).map(|b| &b.terminator) else {
                    break;
                };
                if let Some(&phi) = info.active_phi_in_block.get(&e.to)
                    && let Op::Phi(arms) = &mut host.module.values[phi.index()].op
                {
                    for (edge, arg) in arms.iter_mut() {
                        if edge.from == prev && *arg == act_out {
                            *arg = act_steered;
                            rewired = true;
                        }
                    }
                    break;
                }
                prev = e.to;
            }
            if !rewired {
                return Err(err());
            }
        }
    }

    if let Some(sels) = info.brk_latch_selects.get(&brk) {
        for &sel in sels {
            let Some(Op::Select { condition, .. }) = host.module.values.get(sel.index()).map(|v| &v.op) else {
                return Err(err());
            };
            let cond = *condition;
            if eval_forced(&host.module, cond, &[prev_act], hit, true, EVAL_DEPTH) {
                continue;
            }
            let w = widen_before(host, cond, sel)?;
            if let Op::Select { condition, .. } = &mut host.module.values[sel.index()].op {
                *condition = w;
            }
        }
    }

    let post_info = RvLoopInfo::analyze(&host.module, &rl);
    if !post_info.break_captures_all_active(&host.module, &dom, brk, hit) {
        return Err(err());
    }
    Ok(())
}

pub(in crate::v2) fn verify_capped_rendezvous_loop(
    host: &HostModule,
    rl: &LoweredRendezvousLoop,
) -> Result<(), V2Error> {
    if rl.breaks.is_empty() {
        return Ok(());
    }
    let m = &host.module;
    let mut cap_hits = Vec::new();
    for &hit in &m.blocks[rl.header.0].instructions {
        if is_cap_hit(m, rl.header, rl.continuing, hit).is_some()
            && block_forces_exit(m, rl.continuing, rl.merge, hit)
        {
            cap_hits.push(hit);
        }
    }
    if cap_hits.is_empty() {
        return Ok(());
    }
    let dom = Dominance::forward(m);
    let info = RvLoopInfo::analyze(m, rl);
    let mut rv_arms: FxMap<BlockId, (bool, BlockId, BlockId, &LoweredRendezvousIf)> = FxMap::default();
    for r in &host.lowered_rendezvous {
        if let Some(ay) = r.after_yes {
            if r.yes_entry != ay {
                rv_arms.insert(r.header, (true, r.yes_entry, ay, r));
            }
            if r.no_entry != r.merge {
                rv_arms.insert(ay, (true, r.no_entry, r.merge, r));
            }
        } else if r.no_blocks.is_empty() && r.yes_entry != r.merge {
            rv_arms.insert(r.header, (true, r.yes_entry, r.merge, r));
        } else if r.yes_blocks.is_empty() && r.no_entry != r.merge {
            rv_arms.insert(r.header, (false, r.no_entry, r.merge, r));
        }
    }

    for hit in cap_hits {
        let mut visited = vec![false; m.blocks.len()];
        let mut worklist = vec![rl.header];
        let mut saw_full_capture = false;
        visited[rl.header.0] = true;
        while let Some(b) = worklist.pop() {
            if info.break_set.contains(&b) && info.break_captures_all_active(m, &dom, b, hit) {
                saw_full_capture = true;
                continue;
            }
            if b == rl.continuing {
                return Err(refuse(
                    Phase::Wave,
                    "capped lowered rendezvous loop bypasses live-out capture before cap exit",
                ));
            }
            let Some(blk) = m.blocks.get(b.0) else {
                continue;
            };
            let mut push = |to: BlockId| {
                if to != rl.header && to != rl.merge && to.0 < visited.len() && !visited[to.0] {
                    visited[to.0] = true;
                    worklist.push(to);
                }
            };
            match &blk.terminator {
                Terminator::If { condition, yes, no } => {
                    let forced_yes = forces_dir(m, *condition, hit, true);
                    let forced_no = forces_dir(m, *condition, hit, false);
                    if forced_yes && !forced_no {
                        push(yes.to);
                    } else if forced_no && !forced_yes {
                        push(no.to);
                    } else if let Some(&(arm_is_yes, arm_entry, skip_to, rv)) = rv_arms.get(&b)
                        && ((arm_is_yes && yes.to == arm_entry && no.to == skip_to)
                            || (!arm_is_yes && no.to == arm_entry && yes.to == skip_to))
                        && let Some(prev_act) = info.dominating_active(m, &dom, b)
                        && vote_forces_arm_for_active(m, rv, *condition, arm_is_yes, &[prev_act], hit)
                    {
                        push(arm_entry);
                    } else {
                        push(yes.to);
                        push(no.to);
                    }
                }
                Terminator::Jump(e) | Terminator::Continue(e) | Terminator::Break(e) => push(e.to),
                Terminator::Switch { default, cases, .. } => {
                    push(default.to);
                    for (_, e) in cases {
                        push(e.to);
                    }
                }
                Terminator::Return => {}
            }
        }
        if !saw_full_capture {
            return Err(refuse(
                Phase::Wave,
                "capped lowered rendezvous loop bypasses live-out capture before cap exit",
            ));
        }
    }
    Ok(())
}
