use super::{Action, Lanes, ScheduledBlock, Step};
use crate::v2::cfg::{Dominance, StructuredNode, Terminator};
use crate::v2::host::{HostModule, InputRows};
use crate::v2::ir::{FxMap, HostOp, IoOp, Module, Op, Ty, ValueId};

fn is_sinkable_host_op(h: &HostOp) -> bool {
    matches!(
        h,
        HostOp::Ftz32 { .. } | HostOp::FpSignMod { .. } | HostOp::Clamp01 { .. } | HostOp::BoolLogic { .. } | HostOp::LaneBit { .. }
            | HostOp::BufferLen { .. } | HostOp::BindHandle { .. }
            | HostOp::ImageExtent { .. } | HostOp::ImageLevels { .. }
            | HostOp::SamplerHeapSlot { .. }
            | HostOp::RecordCount { .. }
            | HostOp::SlotDesc { .. } | HostOp::PushWord { .. }
    )
}

fn is_pure_host_op(h: &HostOp) -> bool {
    is_sinkable_host_op(h)
        || matches!(
            h,
            HostOp::FpHelper { .. } | HostOp::Dot2Helper { .. } | HostOp::LogicalIndex { .. }
                | HostOp::GuestLaneId { .. } | HostOp::SubgroupLocalId | HostOp::LaneZero | HostOp::LaneExists { .. }
                // Reads of memory stay where they were placed; what they read may still sink to them.
                | HostOp::HostBlockAddress { .. } | HostOp::TableWord { .. } | HostOp::HeapWord { .. }
        )
}

fn is_sinkable_op(op: &Op) -> bool {
    let t = op.traits();
    if t.effect.is_some() || t.volatile || t.may_trap || t.derivative || t.helper_sensitive || t.collective || t.wave_level {
        return false;
    }
    match op {
        Op::Fp(..) | Op::Int(..) | Op::Cvt(..) | Op::Bitcast(_) | Op::Extract { .. } | Op::Select { .. } | Op::Compose(_) => true,
        Op::Host(h) => is_sinkable_host_op(h),
        _ => false,
    }
}

fn ty_words(ty: Ty) -> u32 {
    ty.bits().map_or(1, |b| b.div_ceil(32).max(1))
}

fn is_phi(m: &Module, v: ValueId) -> bool {
    matches!(m.values[v.index()].op, Op::Phi(_) | Op::DescriptorPhi(_))
}

fn fill_loop_nests(
    nodes: &[StructuredNode],
    enclosing: Option<usize>,
    block_loop: &mut [Option<usize>],
    loop_parent: &mut [Option<usize>],
) {
    let set = |out: &mut [Option<usize>], b: usize, h: Option<usize>| {
        if let Some(slot) = out.get_mut(b) {
            *slot = h;
        }
    };
    for node in nodes {
        match node {
            StructuredNode::Block(b) | StructuredNode::Return(b) => set(block_loop, b.0, enclosing),
            StructuredNode::If { header, yes, no, merge } => {
                set(block_loop, header.0, enclosing);
                fill_loop_nests(yes, enclosing, block_loop, loop_parent);
                fill_loop_nests(no, enclosing, block_loop, loop_parent);
                set(block_loop, merge.0, enclosing);
            }
            StructuredNode::Switch { header, arms, merge } => {
                set(block_loop, header.0, enclosing);
                for a in arms {
                    fill_loop_nests(a, enclosing, block_loop, loop_parent);
                }
                set(block_loop, merge.0, enclosing);
            }
            StructuredNode::Loop { header, body, exit, continuing, merge } => {
                let h = header.0;
                if let Some(slot) = loop_parent.get_mut(h) {
                    *slot = enclosing;
                }
                let inner = Some(h);
                set(block_loop, h, inner);
                fill_loop_nests(body, inner, block_loop, loop_parent);
                fill_loop_nests(exit, inner, block_loop, loop_parent);
                set(block_loop, continuing.0, inner);
                set(block_loop, merge.0, enclosing);
            }
            StructuredNode::Break(b) | StructuredNode::Continue(b) => set(block_loop, b.0, enclosing),
        }
    }
}

/// True iff every structured loop containing `to_block` also contains `from_block`.
fn same_or_outer_loop(
    from_block: usize,
    to_block: usize,
    block_loop: &[Option<usize>],
    loop_parent: &[Option<usize>],
) -> bool {
    let Some(target_loop) = block_loop.get(to_block).copied().flatten() else {
        return true;
    };
    let mut cur = block_loop.get(from_block).copied().flatten();
    while let Some(h) = cur {
        if h == target_loop {
            return true;
        }
        cur = loop_parent.get(h).copied().flatten();
    }
    false
}

fn rebuild_steps(
    steps: &[Step],
    sunk_into: &[u32],
    first_child: &[u32],
    next_sibling: &[u32],
    stack: &mut Vec<(usize, bool)>,
) -> Vec<Step> {
    let mut out = Vec::with_capacity(steps.len());
    for i in 0..steps.len() {
        if sunk_into[i] != u32::MAX {
            continue;
        }
        if first_child[i] == u32::MAX {
            out.push(steps[i]);
            continue;
        }
        stack.clear();
        stack.push((i, false));
        while let Some((node, expanded)) = stack.pop() {
            if expanded {
                out.push(steps[node]);
            } else {
                stack.push((node, true));
                let start = stack.len();
                let mut c = first_child[node];
                while c != u32::MAX {
                    stack.push((c as usize, false));
                    c = next_sibling[c as usize];
                }
                stack[start..].reverse();
            }
        }
    }
    debug_assert_eq!(out.len(), steps.len());
    out
}

fn apply_pending_before(
    m: &Module,
    blocks: &mut [ScheduledBlock],
    block_dirty: &[bool],
    pending_before: &mut FxMap<ValueId, Vec<Step>>,
) {
    if pending_before.is_empty() {
        return;
    }
    let mut stack: Vec<(Step, bool)> = Vec::new();
    for (ubi, sb) in blocks.iter_mut().enumerate() {
        if !block_dirty[ubi] {
            continue;
        }
        let first_non_phi = sb.steps.iter().position(|s| !is_phi(m, s.value)).unwrap_or(sb.steps.len());
        let mut rebuilt = Vec::with_capacity(sb.steps.len());
        rebuilt.extend_from_slice(&sb.steps[..first_non_phi]);
        for &step in &sb.steps[first_non_phi..] {
            if !pending_before.contains_key(&step.value) {
                rebuilt.push(step);
                continue;
            }
            stack.clear();
            stack.push((step, false));
            while let Some((cur, expanded)) = stack.pop() {
                if expanded {
                    rebuilt.push(cur);
                } else {
                    stack.push((cur, true));
                    if let Some(children) = pending_before.remove(&cur.value) {
                        for child in children {
                            stack.push((child, false));
                        }
                    }
                }
            }
        }
        sb.steps = rebuilt;
    }
    debug_assert!(pending_before.is_empty());
}

pub(super) fn sink_single_use_alu(
    m: &Module,
    host: Option<&HostModule>,
    blocks: &mut [ScheduledBlock],
    allow_cross_block: bool,
) {
    let n = m.values.len();
    if n == 0 || blocks.is_empty() {
        return;
    }
    let (mut total_uses, mut pinned, mut def_count) = (vec![0u32; n], vec![false; n], vec![0u8; n]);
    let mut single_user: Vec<Option<(usize, ValueId)>> = vec![None; n];
    let mut block_to_sched = vec![usize::MAX; m.blocks.len()];
    for (bi, sb) in blocks.iter().enumerate() {
        block_to_sched[sb.block.0] = bi;
        for step in &sb.steps {
            let vi = step.value.index();
            def_count[vi] = def_count[vi].saturating_add(1);
        }
    }

    let inputs = InputRows::of(n, |v, push| m.values[v.index()].for_each_input(push));
    for (b_idx, block) in m.blocks.iter().enumerate() {
        let sb_idx = block_to_sched[b_idx];
        for &vid in &block.instructions {
            let v = &m.values[vid.index()];
            let pin_user = match &v.op {
                Op::Phi(_) | Op::DescriptorPhi(_) | Op::Descriptor(_) | Op::Lane(..) | Op::Mask(..) => true,
                Op::Host(h) => !is_pure_host_op(h),
                _ => false,
            };
            let (after, lanes, guard) = match &v.op {
                Op::Mem(a) => (Some(a.after.0), Some(a.lanes.0), a.guard),
                Op::Io(io) => (Some(io.after.0), Some(io.lanes.0), io.guard),
                _ => (None, None, None),
            };
            let v_guard = v.guard.map(|g| g.0);
            if after.is_none() && v_guard.is_none() {
                let pin = pin_user || sb_idx == usize::MAX;
                for u in inputs.row(vid) {
                    let ui = u.index();
                    total_uses[ui] = total_uses[ui].saturating_add(1);
                    if pin {
                        pinned[ui] = true;
                    } else if single_user[ui].is_none() {
                        single_user[ui] = Some((sb_idx, vid));
                    }
                }
                continue;
            }
            v.op.for_each_operand(|u| {
                let ui = u.index();
                total_uses[ui] = total_uses[ui].saturating_add(1);
                if pin_user || sb_idx == usize::MAX || Some(u) == after || Some(u) == lanes || Some(u) == guard || Some(u) == v_guard {
                    pinned[ui] = true;
                } else if single_user[ui].is_none() {
                    single_user[ui] = Some((sb_idx, vid));
                }
            });
            if let Some(g) = v_guard {
                total_uses[g.index()] = total_uses[g.index()].saturating_add(1);
                pinned[g.index()] = true;
            }
        }
        match block.terminator {
            Terminator::If { condition: u, .. } | Terminator::Switch { selector: u, .. } => {
                total_uses[u.index()] = total_uses[u.index()].saturating_add(1);
                pinned[u.index()] = true;
            }
            _ => {}
        }
    }

    // Account for HostModule anchor references (`lowered_rendezvous*`, `lowered_serial_*`) so they never sink past consumers.
    if let Some(h) = host {
        for v in h.anchors() {
            let vi = v.index();
            if vi < n {
                total_uses[vi] = total_uses[vi].saturating_add(1);
                pinned[vi] = true;
            }
        }
    }

    let mut sinkable = vec![false; n];
    for sb in blocks.iter() {
        for step in &sb.steps {
            let vi = step.value.index();
            let val = &m.values[vi];
            if def_count[vi] == 1
                && step.lanes == Lanes::Native
                && step.action == Action::Compute
                && total_uses[vi] == 1
                && !pinned[vi]
                && single_user[vi].is_some()
                && val.guard.is_none()
                && !matches!(val.ty, Ty::Effect | Ty::Mask)
                && is_sinkable_op(&val.op)
            {
                sinkable[vi] = true;
            }
        }
    }

    let cross_pressure_ok = |v: ValueId| -> bool {
        let val = &m.values[v.index()];
        let out_words = ty_words(val.ty);
        if let Op::Extract { value: src, .. } = val.op
            && ty_words(m.values[src.index()].ty) > out_words
        {
            return false;
        }
        let mut seen_ops: Vec<ValueId> = Vec::new();
        let mut input_words = 0u32;
        for u in val.op.operands() {
            if matches!(m.values[u.index()].op, Op::Bits(_)) || seen_ops.contains(&u) {
                continue;
            }
            seen_ops.push(u);
            if !sinkable[u.index()] {
                input_words = input_words.saturating_add(ty_words(m.values[u.index()].ty));
            }
        }
        input_words <= out_words
    };

    let is_demote = |v: ValueId| {
        matches!(m.values[v.index()].op, Op::Io(ref io) if matches!(io.op, IoOp::Demote | IoOp::Kill { .. }))
    };
    let blocks_sinking = |s: &Step| {
        matches!(s.action, Action::Barrier | Action::Exchange { .. }) || is_demote(s.value)
    };
    let has_demote = blocks.iter().any(|sb| sb.steps.iter().any(|s| is_demote(s.value)));

    if allow_cross_block && !has_demote && blocks.len() > 1 {
        let dom = Dominance::forward(m);
        let mut block_loop = vec![None; m.blocks.len()];
        let mut loop_parent = vec![None; m.blocks.len()];
        fill_loop_nests(&m.regions, None, &mut block_loop, &mut loop_parent);
        let mut non_phi_block = vec![u32::MAX; n];
        for (bi, sb) in blocks.iter().enumerate() {
            let first_non_phi = sb.steps.iter().position(|s| !is_phi(m, s.value)).unwrap_or(sb.steps.len());
            for step in &sb.steps[first_non_phi..] {
                let vi = step.value.index();
                if non_phi_block[vi] == u32::MAX {
                    non_phi_block[vi] = bi as u32;
                }
            }
        }
        let mut pending_before: FxMap<ValueId, Vec<Step>> = FxMap::default();
        let mut block_dirty = vec![false; blocks.len()];
        let mut removed = Vec::new();
        for bi in (0..blocks.len()).rev() {
            let from_block = blocks[bi].block;
            let len = blocks[bi].steps.len();
            let mut any_removed = false;
            removed.clear();
            for si in (0..len).rev() {
                let step = blocks[bi].steps[si];
                let v = step.value;
                if !sinkable[v.index()] || !cross_pressure_ok(v) {
                    continue;
                }
                let Some((ubi, u)) = single_user[v.index()] else { continue };
                if ubi == bi || is_phi(m, u) || non_phi_block[u.index()] != ubi as u32 {
                    continue;
                }
                let to_block = blocks[ubi].block;
                if !dom.dominates(from_block.0, to_block.0)
                    || !same_or_outer_loop(from_block.0, to_block.0, &block_loop, &loop_parent)
                {
                    continue;
                }
                if !any_removed {
                    removed.resize(len, false);
                    any_removed = true;
                }
                removed[si] = true;
                non_phi_block[v.index()] = ubi as u32;
                pending_before.entry(u).or_default().push(step);
                block_dirty[ubi] = true;
            }
            if any_removed {
                let mut idx = 0usize;
                blocks[bi].steps.retain(|_| {
                    let keep = !removed[idx];
                    idx += 1;
                    keep
                });
            }
        }
        apply_pending_before(m, blocks, &block_dirty, &mut pending_before);
    }

    let mut external_uses = vec![0u32; n];
    if let Some(h) = host {
        for v in h.anchors() {
            if v.index() < n {
                external_uses[v.index()] = external_uses[v.index()].saturating_add(1);
            }
        }
    }
    for sb in blocks.iter() {
        for step in &sb.steps {
            for u in inputs.row(step.value) {
                external_uses[u.index()] = external_uses[u.index()].saturating_add(1);
            }
        }
        match m.blocks[sb.block.0].terminator {
            Terminator::If { condition: u, .. } | Terminator::Switch { selector: u, .. } => {
                external_uses[u.index()] = external_uses[u.index()].saturating_add(1);
            }
            _ => {}
        }
    }

    let (mut in_block_uses, mut val_step, mut max_use_anchor) = (vec![0u32; n], vec![u32::MAX; n], vec![0u32; n]);
    let (mut seen_ops, mut step_seg, mut anchor) = (Vec::new(), Vec::new(), Vec::new());
    let (mut sunk_into, mut first_child, mut next_sibling, mut stack) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for (bi, sb) in blocks.iter_mut().enumerate() {
        let steps = &sb.steps;
        let len = steps.len();
        let first_non_phi = steps.iter().position(|s| !is_phi(m, s.value)).unwrap_or(len);
        if len <= 1 || first_non_phi >= len {
            continue;
        }
        step_seg.clear();
        step_seg.reserve(len);
        let mut cur_seg = 0u32;
        for (i, step) in steps.iter().enumerate() {
            let vi = step.value.index();
            if val_step[vi] == u32::MAX {
                val_step[vi] = i as u32;
            }
            for u in inputs.row(step.value) {
                in_block_uses[u.index()] = in_block_uses[u.index()].saturating_add(1);
            }
            step_seg.push(cur_seg);
            if blocks_sinking(step) {
                cur_seg = cur_seg.saturating_add(1);
            }
        }
        anchor.clear();
        anchor.extend(0..len as u32);
        sunk_into.clear();
        sunk_into.resize(len, u32::MAX);
        first_child.clear();
        first_child.resize(len, u32::MAX);
        next_sibling.clear();
        next_sibling.resize(len, u32::MAX);
        let mut any_sunk = false;

        for si in (first_non_phi..len).rev() {
            let vi = steps[si].value.index();
            let mut sunk_target = None;
            if sinkable[vi]
                && let Some((ubi, u)) = single_user[vi]
                && ubi == bi
                && val_step[u.index()] != u32::MAX
            {
                let u_idx = val_step[u.index()] as usize;
                if u_idx > si && (sunk_into[u_idx] != u32::MAX || u_idx > si + 1) && step_seg[si] == step_seg[u_idx] {
                    let target_anchor = anchor[u_idx];
                    let val = &m.values[vi];
                    let out_words = ty_words(val.ty);
                    seen_ops.clear();
                    let (mut dying_words, mut bad_extract) = (0u32, false);
                    val.op.for_each_operand(|opnd| {
                        if bad_extract || matches!(m.values[opnd.index()].op, Op::Bits(_)) || seen_ops.contains(&opnd) {
                            return;
                        }
                        seen_ops.push(opnd);
                        let oi = opnd.index();
                        // `max_use_anchor` stores `anchor + 1` of the latest use seen so far (`0` = none).
                        if external_uses[oi] <= in_block_uses[oi] && max_use_anchor[oi] <= target_anchor {
                            let w = ty_words(m.values[oi].ty);
                            if matches!(val.op, Op::Extract { .. }) && w > out_words {
                                bad_extract = true;
                                return;
                            }
                            if !sinkable[oi] {
                                dying_words = dying_words.saturating_add(w);
                            }
                        }
                    });
                    if !bad_extract && dying_words <= out_words {
                        sunk_target = Some((u_idx, target_anchor));
                    }
                }
            }
            if let Some((u_idx, target_anchor)) = sunk_target {
                anchor[si] = target_anchor;
                sunk_into[si] = u_idx as u32;
                next_sibling[si] = first_child[u_idx];
                first_child[u_idx] = si as u32;
                any_sunk = true;
            }
            let use_anchor = anchor[si] + 1;
            for opnd in inputs.row(steps[si].value) {
                let slot = &mut max_use_anchor[opnd.index()];
                if use_anchor > *slot {
                    *slot = use_anchor;
                }
            }
        }

        for step in steps {
            let vi = step.value.index();
            val_step[vi] = u32::MAX;
            for u in inputs.row(step.value) {
                in_block_uses[u.index()] = 0;
                max_use_anchor[u.index()] = 0;
            }
        }
        if any_sunk {
            sb.steps = rebuild_steps(steps, &sunk_into, &first_child, &next_sibling, &mut stack);
        }
    }
}

#[cfg(test)]
mod records_tests;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::HwStage;
    use crate::v2::cfg::{Block, BlockId, Edge};
    use crate::v2::ir::{
        Args, BARRIER_WORKGROUP_SEMANTICS, BarrierScope, BoolOp, EffectId, ExecMask, FpMode, FpOp,
        HostScope, Input, IntOp, Interface, IoAccess, NanPolicy, Precision, Rounding, Scale,
        SysValue, Value, Width,
    };

    pub(super) fn val(ty: Ty, op: Op) -> Value {
        Value { offset: 0, ty, op, guard: None }
    }

    fn fp32() -> FpMode {
        FpMode {
            precision: Precision::Single, rounding: Rounding::NearestEven, nan: NanPolicy::Canonical,
            flush_input: false, flush_output: false, absolute: [false; 3], negate: [false; 3],
            negate_hi: [false; 3], scale: Scale::One, clamp: false, legacy: false, ieee: true, dx10_clamp: false,
        }
    }

    pub(super) fn sink_block(values: Vec<Value>) -> Vec<ValueId> {
        let e0 = ExecMask(ValueId(0));
        let insts: Vec<ValueId> = (0..values.len() as u32).map(ValueId).collect();
        let steps = insts.iter().map(|&value| {
            let action = Action::of(&values[value.index()].op);
            let wg = matches!(action, Action::Barrier | Action::Exchange { .. });
            Step { value, lanes: if wg { Lanes::Workgroup } else { Lanes::Native }, action, exec: (!wg).then_some(e0), guard: values[value.index()].guard }
        }).collect();
        let m = Module {
            stage: HwStage::Cs, guest: Width::W64, entry: BlockId(0),
            blocks: vec![Block::new(e0, insts, Terminator::Return)], values,
            regions: vec![StructuredNode::Return(BlockId(0))], workgroup_size: Some([64, 1, 1]),
            lds_bytes: 0, private_words: 0, code_consts: None, interface: Interface::default(),
        };
        let mut blocks = vec![ScheduledBlock { block: BlockId(0), steps }];
        sink_single_use_alu(&m, None, &mut blocks, true);
        blocks[0].steps.iter().map(|s| s.value).collect()
    }

    pub(super) fn pos(order: &[ValueId], id: u32) -> usize {
        order.iter().position(|&v| v == ValueId(id)).expect("value present")
    }

    #[test]
    fn fp_feeding_ftz32_sinks_to_user() {
        let order = sink_block(vec![
            val(Ty::Mask, Op::EntryExec),
            val(Ty::Effect, Op::EntryEffect),
            val(Ty::F32, Op::Sys(SysValue::FragCoord(0))),
            val(Ty::F32, Op::Bits(0x3f80_0000)),
            val(Ty::F32, Op::Fp(FpOp::Add, Args::new(&[ValueId(2), ValueId(3)]), fp32())),
            val(Ty::U32, Op::Bits(99)),
            val(Ty::F32, Op::Host(HostOp::Ftz32 { value: ValueId(4), inline: true, pos_zero: false, nonneg: false })),
            val(Ty::U32, Op::Bits(100)),
            val(Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[ValueId(6), ValueId(2)]), fp32())),
        ]);
        assert!(pos(&order, 7) < pos(&order, 4), "Fp+Ftz32 chain sinks past filler");
        assert_eq!(pos(&order, 4) + 1, pos(&order, 6), "Fp sinks directly before Ftz32");
        assert_eq!(pos(&order, 6) + 1, pos(&order, 8), "Ftz32 sinks directly before its user");
    }

    #[test]
    fn pure_host_and_select_respect_barriers_and_pressure() {
        let e0 = ExecMask(ValueId(0));
        let order = sink_block(vec![
            val(Ty::Mask, Op::EntryExec),
            val(Ty::Effect, Op::EntryEffect),
            val(Ty::BOOL, Op::Sys(SysValue::FrontFacing)),
            val(Ty::U32, Op::Input(Input::UserSgpr(0))),
            val(Ty::U32, Op::Input(Input::UserSgpr(1))),
            val(Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: ValueId(2), rhs: None })),
            val(Ty::F32, Op::Bits(0x3f80_0000)),
            val(Ty::F32, Op::Host(HostOp::Ftz32 { value: ValueId(6), inline: true, pos_zero: false, nonneg: false })),
            val(Ty::U32, Op::Select { condition: ValueId(2), yes: ValueId(3), no: ValueId(4) }),
            val(Ty::U32, Op::Bits(77)),
            val(Ty::U32, Op::Select { condition: ValueId(5), yes: ValueId(8), no: ValueId(9) }),
            val(Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: ValueId(2), rhs: Some(ValueId(2)) })),
            val(Ty::Effect, Op::Io(Box::new(IoAccess { after: EffectId(ValueId(1)), op: IoOp::Barrier { scope: BarrierScope::Workgroup }, lanes: e0, guard: None }))),
            val(Ty::F32, Op::Fp(FpOp::Add, Args::new(&[ValueId(7), ValueId(6)]), fp32())),
            val(Ty::F32, Op::Host(HostOp::Ftz32 { value: ValueId(6), inline: true, pos_zero: false, nonneg: false })),
            val(Ty::Effect, Op::Host(HostOp::WorkgroupBarrier { after: EffectId(ValueId(12)), slot: None, scope: HostScope::Workgroup, semantics: BARRIER_WORKGROUP_SEMANTICS })),
            val(Ty::F32, Op::Fp(FpOp::Add, Args::new(&[ValueId(14), ValueId(6)]), fp32())),
            val(Ty::U32, Op::Select { condition: ValueId(2), yes: ValueId(9), no: ValueId(9) }),
            val(Ty::U32, Op::Bits(88)),
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(17), ValueId(18)]))),
        ]);
        assert_eq!(pos(&order, 5) + 1, pos(&order, 10), "BoolLogic sinks to Select user");
        assert_eq!(pos(&order, 17) + 1, pos(&order, 19), "Select sinks when dying_words <= out_words");
        assert!(pos(&order, 8) < pos(&order, 9), "Select does not sink when dying_words > out_words");
        assert!(pos(&order, 7) < pos(&order, 12), "Ftz32 does not sink across Barrier");
        assert!(pos(&order, 14) < pos(&order, 15), "Ftz32 does not sink across Exchange");
    }

    #[test]
    fn non_pure_host_pins_operands_and_mid_block_death_blocks_sink() {
        let order = sink_block(vec![
            val(Ty::Mask, Op::EntryExec),
            val(Ty::Effect, Op::EntryEffect),
            val(Ty::F32, Op::Bits(0x3f80_0000)),
            val(Ty::F32, Op::Fp(FpOp::Add, Args::new(&[ValueId(2), ValueId(2)]), fp32())),
            val(Ty::U32, Op::Bits(11)),
            val(Ty::F32, Op::Host(HostOp::SubgroupBroadcastFirst { value: ValueId(3) })),
            val(Ty::U32, Op::Input(Input::UserSgpr(0))),
            val(Ty::U32, Op::Input(Input::UserSgpr(1))),
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(6), ValueId(7)]))),
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(6), ValueId(4)]))),
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(8), ValueId(4)]))),
        ]);
        assert!(pos(&order, 3) < pos(&order, 4), "non-pure HostOp keeps operand pinned");
        assert!(pos(&order, 8) < pos(&order, 9), "operand dying before target still counts toward pressure");
    }

    #[test]
    fn io_guard_predicate_shared_with_later_select_never_sinks_past_export() {
        use crate::v2::WavePlan;
        use crate::v2::contracts::{WaveLowering, WaveModel};
        use crate::v2::emit_spirv::Emitter;
        use crate::v2::host::{HostLoweringMeta, HostMemMeta, HostModule};
        use crate::v2::ir::{ExportFormat, ExportTarget, MaskOp};
        use crate::v2::wave::Wave;
        use crate::v2::wave::build::*;

        // 1. Direct scheduler test: BoolLogic predicate referenced by IoAccess.guard + later Select.
        let e0 = ExecMask(ValueId(0));
        let values = vec![
            val(Ty::Mask, Op::EntryExec),
            val(Ty::Effect, Op::EntryEffect),
            val(Ty::BOOL, Op::Sys(SysValue::FrontFacing)),
            val(Ty::F32, Op::Bits(0x3f80_0000)),
            val(Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: ValueId(2), rhs: None })),
            val(
                Ty::Effect,
                Op::Io(Box::new(IoAccess {
                    after: EffectId(ValueId(1)),
                    op: IoOp::Export {
                        target: ExportTarget::Mrt(0),
                        format: ExportFormat::Full32,
                        data: vec![ValueId(3); 4],
                        channels: 0xf,
                        done: true,
                        valid_mask: false,
                        slot: None,
                    },
                    lanes: e0,
                    guard: Some(ValueId(4)),
                })),
            ),
            val(Ty::U32, Op::Bits(1)),
            val(Ty::U32, Op::Bits(2)),
            val(Ty::U32, Op::Select { condition: ValueId(4), yes: ValueId(6), no: ValueId(7) }),
        ];
        let insts: Vec<ValueId> = (0..values.len() as u32).map(ValueId).collect();
        let steps: Vec<Step> = insts
            .iter()
            .map(|&value| Step { value, lanes: Lanes::Native, action: Action::of(&values[value.index()].op), exec: Some(e0), guard: None })
            .collect();
        let m = Module {
            stage: HwStage::Ps,
            guest: Width::W32,
            entry: BlockId(0),
            blocks: vec![Block::new(e0, insts, Terminator::Return)],
            values,
            regions: vec![StructuredNode::Return(BlockId(0))],
            workgroup_size: None,
            lds_bytes: 0,
            private_words: 0,
            code_consts: None,
            interface: Interface::default(),
        };
        let host = HostModule {
            module: m,
            width: Width::W32,
            model: WaveModel::Native(Width::W32),
            physical: None,
            chunks: 1,
            converges: true,
            scratch: None,
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin: Vec::new(),
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: HostMemMeta::default(),
            lowering_meta: HostLoweringMeta::default(),
        };
        let mut blocks = vec![ScheduledBlock { block: BlockId(0), steps }];
        sink_single_use_alu(&host.module, Some(&host), &mut blocks, true);
        let order: Vec<ValueId> = blocks[0].steps.iter().map(|s| s.value).collect();
        assert!(
            pos(&order, 4) < pos(&order, 5),
            "BoolLogic predicate used by IoAccess.guard must not sink past export: {order:?}"
        );

        // 2. End-to-end Wave -> Schedule -> emit_spirv + spirv-val test with a shared export predicate.
        let mut b = Build::ps(Width::W32);
        let ff = b.value(0, Ty::BOOL, Op::Sys(SysValue::FrontFacing));
        let k0 = b.value(0, Ty::F32, Op::Bits(0));
        let k1 = b.value(0, Ty::F32, Op::Bits(0x3f80_0000));
        let narrow = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[ff])));
        let exp0 = b.effect(0, |a| {
            Op::Io(Box::new(IoAccess {
                after: a,
                op: IoOp::Export {
                    target: ExportTarget::Mrt(0),
                    format: ExportFormat::Full32,
                    data: vec![k1; 4],
                    channels: 0xf,
                    done: false,
                    valid_mask: false,
                    slot: None,
                },
                lanes: ExecMask(narrow),
                guard: None,
            }))
        });
        let lane_pred = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[narrow])));
        let sel = b.value(0, Ty::F32, Op::Select { condition: lane_pred, yes: k1, no: k0 });
        let _exp1 = b.effect(0, |a| {
            let _ = exp0;
            Op::Io(Box::new(IoAccess {
                after: a,
                op: IoOp::Export {
                    target: ExportTarget::Mrt(1),
                    format: ExportFormat::Full32,
                    data: vec![sel; 4],
                    channels: 0xf,
                    done: true,
                    valid_mask: false,
                    slot: None,
                },
                lanes: ExecMask(ValueId(0)),
                guard: None,
            }))
        });
        b.m.verify().unwrap();
        let plan = WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap());
        plan.host().verify().unwrap();
        assert!(
            plan.host().module.values.iter().any(|v| matches!(&v.op, Op::Io(io) if io.guard.is_some())),
            "expected lowered io.guard on narrowed export"
        );
        let spirv = plan.emit(&Emitter).expect("emit_spirv must pass for shared io_guard predicate");
        crate::spirv_val::validate_words(&spirv.view().words, "vulkan1.3")
            .expect("spirv-val must accept shared io_guard export");
    }

    #[test]
    fn break_and_continue_blocks_keep_enclosing_loop_nest() {
        let e0 = ExecMask(ValueId(0));
        let edge = |to| Edge { to: BlockId(to), exec: e0 };
        let values = vec![
            val(Ty::Mask, Op::EntryExec),
            val(Ty::Effect, Op::EntryEffect),
            val(Ty::BOOL, Op::Sys(SysValue::FrontFacing)),
            val(Ty::U32, Op::Input(Input::UserSgpr(0))),
            val(Ty::U32, Op::Bits(7)),
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(3), ValueId(4)]))),
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(3), ValueId(4)]))),
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(3), ValueId(4)]))),
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(3), ValueId(4)]))),
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(5), ValueId(7)]))),
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(6), ValueId(8)]))),
        ];
        let block_insts = [
            vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4), ValueId(5), ValueId(6)],
            vec![ValueId(7), ValueId(8)],
            vec![ValueId(9)],
            vec![ValueId(10)],
            vec![],
            vec![],
        ];
        let blocks_ir = vec![
            Block::new(e0, block_insts[0].clone(), Terminator::Jump(edge(1))),
            Block::new(e0, block_insts[1].clone(), Terminator::If { condition: ValueId(2), yes: edge(2), no: edge(3) }),
            Block::new(e0, block_insts[2].clone(), Terminator::Break(edge(5))),
            Block::new(e0, block_insts[3].clone(), Terminator::Continue(edge(4))),
            Block::new(e0, block_insts[4].clone(), Terminator::Jump(edge(1))),
            Block::new(e0, block_insts[5].clone(), Terminator::Return),
        ];
        let regions = vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop {
                header: BlockId(1),
                body: vec![StructuredNode::Continue(BlockId(3))],
                exit: vec![StructuredNode::Break(BlockId(2))],
                continuing: BlockId(4),
                merge: BlockId(5),
            },
            StructuredNode::Return(BlockId(5)),
        ];

        let mut block_loop = vec![None; blocks_ir.len()];
        let mut loop_parent = vec![None; blocks_ir.len()];
        fill_loop_nests(&regions, None, &mut block_loop, &mut loop_parent);
        assert_eq!(block_loop[0], None);
        assert_eq!(block_loop[1], Some(1));
        assert_eq!(block_loop[2], Some(1));
        assert_eq!(block_loop[3], Some(1));
        assert_eq!(block_loop[4], Some(1));
        assert_eq!(block_loop[5], None);
        assert!(!same_or_outer_loop(0, 2, &block_loop, &loop_parent));
        assert!(!same_or_outer_loop(0, 3, &block_loop, &loop_parent));
        assert!(same_or_outer_loop(1, 2, &block_loop, &loop_parent));
        assert!(same_or_outer_loop(1, 3, &block_loop, &loop_parent));

        let mut scheduled: Vec<ScheduledBlock> = block_insts
            .iter()
            .enumerate()
            .map(|(bi, insts)| ScheduledBlock {
                block: BlockId(bi),
                steps: insts
                    .iter()
                    .map(|&value| Step {
                        value,
                        lanes: Lanes::Native,
                        action: Action::of(&values[value.index()].op),
                        exec: Some(e0),
                        guard: None,
                    })
                    .collect(),
            })
            .collect();
        let m = Module {
            stage: HwStage::Cs,
            guest: Width::W64,
            entry: BlockId(0),
            blocks: blocks_ir,
            values,
            regions,
            workgroup_size: Some([64, 1, 1]),
            lds_bytes: 0,
            private_words: 0,
            code_consts: None,
            interface: Interface::default(),
        };
        sink_single_use_alu(&m, None, &mut scheduled, true);
        let step_vals = |bi: usize| -> Vec<ValueId> { scheduled[bi].steps.iter().map(|s| s.value).collect() };
        assert!(step_vals(0).contains(&ValueId(5)), "outer ALU must not sink into loop Break block");
        assert!(step_vals(0).contains(&ValueId(6)), "outer ALU must not sink into loop Continue block");
        assert!(!step_vals(2).contains(&ValueId(5)), "Break block must not receive outer ALU");
        assert!(!step_vals(3).contains(&ValueId(6)), "Continue block must not receive outer ALU");
        assert_eq!(step_vals(2), vec![ValueId(7), ValueId(9)], "same-loop ALU still sinks into Break block");
        assert_eq!(step_vals(3), vec![ValueId(8), ValueId(10)], "same-loop ALU still sinks into Continue block");
        assert!(step_vals(1).is_empty(), "same-loop ALU moved out of header");

        let nested = vec![StructuredNode::Loop {
            header: BlockId(0),
            body: vec![StructuredNode::Loop {
                header: BlockId(1),
                body: vec![StructuredNode::Continue(BlockId(3))],
                exit: vec![StructuredNode::Break(BlockId(2))],
                continuing: BlockId(4),
                merge: BlockId(5),
            }],
            exit: vec![],
            continuing: BlockId(6),
            merge: BlockId(7),
        }];
        let (mut nested_loop, mut nested_parent) = (vec![None; 8], vec![None; 8]);
        fill_loop_nests(&nested, None, &mut nested_loop, &mut nested_parent);
        assert_eq!(nested_loop[2], Some(1));
        assert_eq!(nested_loop[3], Some(1));
        assert!(!same_or_outer_loop(0, 2, &nested_loop, &nested_parent));
        assert!(!same_or_outer_loop(0, 3, &nested_loop, &nested_parent));
        assert!(same_or_outer_loop(1, 2, &nested_loop, &nested_parent));
        assert!(same_or_outer_loop(1, 3, &nested_loop, &nested_parent));
    }

    #[test]
    fn cross_block_linear_sink_rebuilds_multiple_sunk_values_after_phi() {
        use crate::v2::cfg::EdgeId;
        let e0 = ExecMask(ValueId(0));
        let edge = |to| Edge { to: BlockId(to), exec: e0 };
        let mut values = vec![
            val(Ty::Mask, Op::EntryExec),
            val(Ty::Effect, Op::EntryEffect),
            val(Ty::U32, Op::Input(Input::UserSgpr(0))),
        ];
        let mut b0_insts = vec![ValueId(0), ValueId(1), ValueId(2)];
        let mut sunk_pairs = Vec::new();
        for k in 0..16u64 {
            let c1 = ValueId(values.len() as u32);
            values.push(val(Ty::U32, Op::Bits(k + 1)));
            b0_insts.push(c1);
            let c2 = ValueId(values.len() as u32);
            values.push(val(Ty::U32, Op::Bits(k + 100)));
            b0_insts.push(c2);
            let a = ValueId(values.len() as u32);
            values.push(val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(2), c1]))));
            b0_insts.push(a);
            let b = ValueId(values.len() as u32);
            values.push(val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(2), c2]))));
            b0_insts.push(b);
            sunk_pairs.push((a, b));
        }

        let phi_eff = ValueId(values.len() as u32);
        values.push(val(
            Ty::Effect,
            Op::Phi(vec![(EdgeId { from: BlockId(0), successor: 0 }, ValueId(1))]),
        ));
        let mut b1_insts = vec![phi_eff];
        let mut users = Vec::new();
        let mut acc = ValueId(2);
        for &(a, b) in &sunk_pairs {
            let u = ValueId(values.len() as u32);
            values.push(val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[a, b]))));
            b1_insts.push(u);
            users.push((a, b, u));
            let next = ValueId(values.len() as u32);
            values.push(val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[acc, u]))));
            b1_insts.push(next);
            acc = next;
        }
        let total_before = b0_insts.len() + b1_insts.len();
        let block_insts = [b0_insts.clone(), b1_insts.clone()];
        let m = Module {
            stage: HwStage::Cs,
            guest: Width::W64,
            entry: BlockId(0),
            blocks: vec![
                Block::new(e0, b0_insts, Terminator::Jump(edge(1))),
                Block::new(e0, b1_insts, Terminator::Return),
            ],
            values,
            regions: vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(1))],
            workgroup_size: Some([64, 1, 1]),
            lds_bytes: 0,
            private_words: 0,
            code_consts: None,
            interface: Interface::default(),
        };
        m.verify().expect("synthetic module must verify");
        let mut scheduled: Vec<ScheduledBlock> = block_insts
            .iter()
            .enumerate()
            .map(|(bi, insts)| ScheduledBlock {
                block: BlockId(bi),
                steps: insts
                    .iter()
                    .map(|&value| Step {
                        value,
                        lanes: Lanes::Native,
                        action: Action::of(&m.values[value.index()].op),
                        exec: Some(e0),
                        guard: None,
                    })
                    .collect(),
            })
            .collect();
        sink_single_use_alu(&m, None, &mut scheduled, true);
        let b0: Vec<ValueId> = scheduled[0].steps.iter().map(|s| s.value).collect();
        let b1: Vec<ValueId> = scheduled[1].steps.iter().map(|s| s.value).collect();
        assert_eq!(b0.len() + b1.len(), total_before, "step count must be conserved");
        assert_eq!(b1[0], phi_eff, "leading phi must remain first in target block");
        assert_eq!(b1.last().copied(), Some(acc), "final accumulator stays at end of target block");
        for &(a, b, u) in &users {
            assert!(!b0.contains(&a) && !b0.contains(&b), "sunk operands must leave block 0");
            let pa = pos(&b1, a.0);
            let pb = pos(&b1, b.0);
            let pu = pos(&b1, u.0);
            assert!(pa > 0 && pb > 0 && pa < pu && pb < pu, "sunk operands must precede user after phi");
        }
    }
}
