use crate::v2::cfg::{Block, BlockId, Dominance, Edge, StructuredNode, Terminator};
use crate::v2::ir::{
    BoolOp, FxMap, FxSet, HostOp, IntOp, MaskOp, Module, Op, ScratchLoadKind, ScratchStoreKind,
    Ty, ValueId,
};
use crate::v2::wave::exchange::{RendezvousIf, RendezvousLoop};
use super::cfg_split::{BlockRemapTracker, rewrite_phi_predecessors};
use super::region_edits::{IfTopology, LoopSnapshot, replace_merge_body_in_regions};

pub(super) fn any_mask_of(m: &Module, cond: ValueId) -> Option<ValueId> {
    let v = m.values.get(cond.index())?;
    if v.guard.is_some() {
        return None;
    }
    match &v.op {
        Op::Mask(MaskOp::Any, args) if args.as_slice().len() == 1 => Some(args.as_slice()[0]),
        Op::Host(HostOp::SubgroupAny { exec }) => Some(*exec),
        Op::Host(HostOp::ScratchLoad {
            slot,
            kind: ScratchLoadKind::MaskWords { op: MaskOp::Any, extra: None },
            ..
        }) => {
            let sv = m.values.get(slot.index())?;
            if sv.guard.is_some() {
                return None;
            }
            match sv.op {
                Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { mask }, .. }) => Some(mask),
                _ => None,
            }
        }
        _ => None,
    }
}

fn negated_bool_of(m: &Module, c: ValueId) -> Option<ValueId> {
    let val = m.values.get(c.index())?;
    if val.ty != Ty::BOOL || val.guard.is_some() {
        return None;
    }
    match &val.op {
        Op::Int(IntOp::Not, a) => a.as_slice().first().copied(),
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }) => Some(*lhs),
        Op::Select { condition, yes, no }
            if matches!(m.values.get(yes.index()).map(|v| &v.op), Some(Op::Bits(0)))
                && matches!(m.values.get(no.index()).map(|v| &v.op), Some(Op::Bits(1))) =>
        {
            Some(*condition)
        }
        _ => None,
    }
}

fn lane_bit_of(m: &Module, c: ValueId) -> Option<(ValueId, bool)> {
    let v = m.values.get(c.index())?;
    if v.guard.is_some() {
        return None;
    }
    match &v.op {
        Op::Mask(MaskOp::LaneBit, a) => a.as_slice().first().copied().map(|x| (x, false)),
        _ => {
            let inner = negated_bool_of(m, c)?;
            let iv = m.values.get(inner.index())?;
            if iv.guard.is_some() {
                return None;
            }
            match &iv.op {
                Op::Mask(MaskOp::LaneBit, b) => b.as_slice().first().copied().map(|y| (y, true)),
                _ => None,
            }
        }
    }
}

fn is_forbidden_for_preservation(
    v: ValueId,
    op: &Op,
    in_any_loop: &FxSet<BlockId>,
    rl_merges: &FxSet<BlockId>,
    def_block: &[Option<usize>],
) -> bool {
    let Some(bi) = def_block.get(v.index()).copied().flatten() else {
        return true;
    };
    let b = BlockId(bi);
    in_any_loop.contains(&b) || (matches!(op, Op::Phi(_) | Op::DescriptorPhi(_)) && rl_merges.contains(&b))
}

pub(super) fn collect_all_loop_headers(nodes: &[StructuredNode], out: &mut FxSet<BlockId>) {
    for node in nodes {
        match node {
            StructuredNode::If { yes, no, .. } => {
                collect_all_loop_headers(yes, out);
                collect_all_loop_headers(no, out);
            }
            StructuredNode::Switch { arms, .. } => {
                for a in arms {
                    collect_all_loop_headers(a, out);
                }
            }
            StructuredNode::Loop { header, body, exit, .. } => {
                out.insert(*header);
                collect_all_loop_headers(body, out);
                collect_all_loop_headers(exit, out);
            }
            _ => {}
        }
    }
}

/// Proves `a ⊆ b` for masks (`Op::Bits(0)`, `And`, `AndN2`, `Or`, `Xor`, `Phi`, `Select`),
/// using Tarjan-safe cycle memoization so tentative cycle assumptions never poison `proved`.
#[allow(clippy::too_many_arguments)]
pub(super) fn mask_sub_ext(
    m: &Module,
    a: ValueId,
    b: ValueId,
    in_any_loop: &FxSet<BlockId>,
    rl_merges: &FxSet<BlockId>,
    def_block: &[Option<usize>],
    dom: &Dominance,
    dom_blocks: usize,
    loop_headers: &FxSet<BlockId>,
) -> bool {
    #[allow(clippy::too_many_arguments)]
    fn walk(
        m: &Module,
        a: ValueId,
        b: ValueId,
        in_any_loop: &FxSet<BlockId>,
        rl_merges: &FxSet<BlockId>,
        def_block: &[Option<usize>],
        dom: &Dominance,
        dom_blocks: usize,
        loop_headers: &FxSet<BlockId>,
        depth: u8,
        budget: &mut usize,
        visiting: &mut FxMap<ValueId, usize>,
        proved: &mut FxSet<ValueId>,
    ) -> Result<usize, ()> {
        if a == b || proved.contains(&a) {
            return Ok(usize::MAX);
        }
        if let Some(&idx) = visiting.get(&a) {
            return Ok(idx);
        }
        if depth == 0 || *budget == 0 {
            return Err(());
        }
        *budget -= 1;
        let v = m.values.get(a.index()).ok_or(())?;
        if v.guard.is_some() || is_forbidden_for_preservation(a, &v.op, in_any_loop, rl_merges, def_block) {
            return Err(());
        }
        let my_idx = visiting.len();
        visiting.insert(a, my_idx);
        let res = (|| match &v.op {
            Op::Bits(0) => Ok(usize::MAX),
            Op::Mask(MaskOp::And, args) => {
                let mut best = Err(());
                for &x in args.as_slice() {
                    if let Ok(d) = walk(
                        m,
                        x,
                        b,
                        in_any_loop,
                        rl_merges,
                        def_block,
                        dom,
                        dom_blocks,
                        loop_headers,
                        depth - 1,
                        budget,
                        visiting,
                        proved,
                    ) {
                        best = Ok(d);
                        if d == usize::MAX {
                            break;
                        }
                    }
                }
                best
            }
            Op::Mask(MaskOp::AndN2, args) => match args.as_slice().first() {
                Some(&x) => walk(
                    m,
                    x,
                    b,
                    in_any_loop,
                    rl_merges,
                    def_block,
                    dom,
                    dom_blocks,
                    loop_headers,
                    depth - 1,
                    budget,
                    visiting,
                    proved,
                ),
                None => Err(()),
            },
            Op::Mask(MaskOp::Or | MaskOp::Xor, args) if !args.as_slice().is_empty() => {
                let mut min_d = usize::MAX;
                for &x in args.as_slice() {
                    min_d = min_d.min(walk(
                        m,
                        x,
                        b,
                        in_any_loop,
                        rl_merges,
                        def_block,
                        dom,
                        dom_blocks,
                        loop_headers,
                        depth - 1,
                        budget,
                        visiting,
                        proved,
                    )?);
                }
                Ok(min_d)
            }
            Op::Phi(arms) if !arms.is_empty() => {
                let phi_bi = def_block.get(a.index()).copied().flatten().ok_or(())?;
                let is_loop_phi = loop_headers.contains(&BlockId(phi_bi))
                    || arms
                        .iter()
                        .any(|&(e, _)| phi_bi < dom_blocks && e.from.0 < dom_blocks && dom.dominates(phi_bi, e.from.0));
                if is_loop_phi {
                    // Reject loop-carried phis unless `b` is loop-invariant (strictly dominates the loop header).
                    let b_invariant = def_block
                        .get(b.index())
                        .copied()
                        .flatten()
                        .is_some_and(|b_bi| b_bi != phi_bi && b_bi < dom_blocks && phi_bi < dom_blocks && dom.dominates(b_bi, phi_bi));
                    if !b_invariant {
                        return Err(());
                    }
                }
                let mut min_d = usize::MAX;
                for &(_, x) in arms {
                    if x != a {
                        min_d = min_d.min(walk(
                            m,
                            x,
                            b,
                            in_any_loop,
                            rl_merges,
                            def_block,
                            dom,
                            dom_blocks,
                            loop_headers,
                            depth - 1,
                            budget,
                            visiting,
                            proved,
                        )?);
                    }
                }
                Ok(min_d)
            }
            Op::Select { yes, no, .. } => {
                let d1 = walk(
                    m,
                    *yes,
                    b,
                    in_any_loop,
                    rl_merges,
                    def_block,
                    dom,
                    dom_blocks,
                    loop_headers,
                    depth - 1,
                    budget,
                    visiting,
                    proved,
                )?;
                let d2 = walk(
                    m,
                    *no,
                    b,
                    in_any_loop,
                    rl_merges,
                    def_block,
                    dom,
                    dom_blocks,
                    loop_headers,
                    depth - 1,
                    budget,
                    visiting,
                    proved,
                )?;
                Ok(d1.min(d2))
            }
            _ => Err(()),
        })();
        visiting.remove(&a);
        match res {
            Ok(min_d) if min_d >= my_idx => {
                proved.insert(a);
                Ok(usize::MAX)
            }
            other => other,
        }
    }
    let mut budget = 256usize;
    walk(
        m,
        a,
        b,
        in_any_loop,
        rl_merges,
        def_block,
        dom,
        dom_blocks,
        loop_headers,
        24,
        &mut budget,
        &mut FxMap::default(),
        &mut FxSet::default(),
    )
    .is_ok()
}

/// Strictly proves that `taken == hdr_val` on every lane whenever `LaneBit(exec_inner) == false`.
/// Never elides `Ty::Mask`, `Ty::Desc`, SGPR/unguarded defs, or values flowing through `RendezvousLoop` latches.
#[allow(clippy::too_many_arguments)]
pub(super) fn val_preserves_hdr_outside_mask(
    m: &Module,
    taken: ValueId,
    hdr_val: ValueId,
    exec_inner: ValueId,
    active_set: &FxSet<BlockId>,
    in_any_loop: &FxSet<BlockId>,
    rl_merges: &FxSet<BlockId>,
    def_block: &[Option<usize>],
    dom: &Dominance,
    dom_blocks: usize,
    loop_headers: &FxSet<BlockId>,
) -> bool {
    struct Ctx<'a> {
        m: &'a Module,
        exec_inner: ValueId,
        active_set: &'a FxSet<BlockId>,
        in_any_loop: &'a FxSet<BlockId>,
        rl_merges: &'a FxSet<BlockId>,
        def_block: &'a [Option<usize>],
        dom: &'a Dominance,
        dom_blocks: usize,
        loop_headers: &'a FxSet<BlockId>,
        budget: usize,
        visiting: FxMap<(ValueId, ValueId), usize>,
        proved: FxSet<(ValueId, ValueId)>,
        ex_visiting: FxSet<(ValueId, u8, ValueId)>,
    }

    impl<'a> Ctx<'a> {
        fn walk_extract(&mut self, cur: ValueId, index: u8, skip: ValueId, depth: u8) -> Result<usize, ()> {
            if depth == 0 || self.budget == 0 || !self.ex_visiting.insert((cur, index, skip)) {
                return Err(());
            }
            self.budget -= 1;
            let res = (|| {
                let sv = self.m.values.get(skip.index()).ok_or(())?;
                if let Op::Extract { value: s_val, index: s_idx } = sv.op
                    && s_idx == index
                    && sv.guard.is_none()
                    && let Ok(d) = self.walk(cur, s_val, depth - 1)
                {
                    return Ok(d);
                }
                let v = self.m.values.get(cur.index()).ok_or(())?;
                if v.guard.is_some()
                    || is_forbidden_for_preservation(cur, &v.op, self.in_any_loop, self.rl_merges, self.def_block)
                {
                    return Err(());
                }
                match &v.op {
                    Op::Compose(elems) => match elems.get(index as usize) {
                        Some(&e) => self.walk(e, skip, depth - 1),
                        None => Err(()),
                    },
                    Op::Select { condition, yes, no } => match lane_bit_of(self.m, *condition) {
                        Some((mask, false))
                            if mask_sub_ext(
                                self.m,
                                mask,
                                self.exec_inner,
                                self.in_any_loop,
                                self.rl_merges,
                                self.def_block,
                                self.dom,
                                self.dom_blocks,
                                self.loop_headers,
                            ) =>
                        {
                            self.walk_extract(*no, index, skip, depth - 1)
                        }
                        Some((mask, true))
                            if mask_sub_ext(
                                self.m,
                                mask,
                                self.exec_inner,
                                self.in_any_loop,
                                self.rl_merges,
                                self.def_block,
                                self.dom,
                                self.dom_blocks,
                                self.loop_headers,
                            ) =>
                        {
                            self.walk_extract(*yes, index, skip, depth - 1)
                        }
                        _ => {
                            let d1 = self.walk_extract(*yes, index, skip, depth - 1)?;
                            let d2 = self.walk_extract(*no, index, skip, depth - 1)?;
                            Ok(d1.min(d2))
                        }
                    },
                    Op::Phi(arms)
                        if !arms.is_empty()
                            && self.def_block.get(cur.index()).copied().flatten().is_some_and(|bi| self.active_set.contains(&BlockId(bi))) =>
                    {
                        let mut min_d = usize::MAX;
                        for &(_, x) in arms {
                            if x != cur {
                                min_d = min_d.min(self.walk_extract(x, index, skip, depth - 1)?);
                            }
                        }
                        Ok(min_d)
                    }
                    _ => Err(()),
                }
            })();
            self.ex_visiting.remove(&(cur, index, skip));
            res
        }

        fn walk(&mut self, cur: ValueId, skip: ValueId, depth: u8) -> Result<usize, ()> {
            if cur == skip || self.proved.contains(&(cur, skip)) {
                return Ok(usize::MAX);
            }
            if let Some(&idx) = self.visiting.get(&(cur, skip)) {
                return Ok(idx);
            }
            if depth == 0 || self.budget == 0 {
                return Err(());
            }
            self.budget -= 1;
            let (Some(v), Some(sv)) = (self.m.values.get(cur.index()), self.m.values.get(skip.index())) else {
                return Err(());
            };
            if v.ty != sv.ty || !v.ty.is_data() || v.guard.is_some() {
                return Err(());
            }
            if let (Op::Bits(a), Op::Bits(b)) = (&v.op, &sv.op)
                && a == b
            {
                return Ok(usize::MAX);
            }
            if is_forbidden_for_preservation(cur, &v.op, self.in_any_loop, self.rl_merges, self.def_block) {
                return Err(());
            }
            let my_idx = self.visiting.len();
            self.visiting.insert((cur, skip), my_idx);
            let res = (|| match &v.op {
                Op::Select { condition, yes, no } => match lane_bit_of(self.m, *condition) {
                    Some((mask, false))
                        if mask_sub_ext(
                            self.m,
                            mask,
                            self.exec_inner,
                            self.in_any_loop,
                            self.rl_merges,
                            self.def_block,
                            self.dom,
                            self.dom_blocks,
                            self.loop_headers,
                        ) =>
                    {
                        self.walk(*no, skip, depth - 1)
                    }
                    Some((mask, true))
                        if mask_sub_ext(
                            self.m,
                            mask,
                            self.exec_inner,
                            self.in_any_loop,
                            self.rl_merges,
                            self.def_block,
                            self.dom,
                            self.dom_blocks,
                            self.loop_headers,
                        ) =>
                    {
                        self.walk(*yes, skip, depth - 1)
                    }
                    _ => {
                        let d1 = self.walk(*yes, skip, depth - 1)?;
                        let d2 = self.walk(*no, skip, depth - 1)?;
                        Ok(d1.min(d2))
                    }
                },
                Op::Phi(arms)
                    if !arms.is_empty()
                        && self.def_block.get(cur.index()).copied().flatten().is_some_and(|bi| self.active_set.contains(&BlockId(bi))) =>
                {
                    let mut min_d = usize::MAX;
                    for &(_, x) in arms {
                        if x != cur {
                            min_d = min_d.min(self.walk(x, skip, depth - 1)?);
                        }
                    }
                    Ok(min_d)
                }
                Op::Extract { value, index } => self.walk_extract(*value, *index, skip, depth - 1),
                Op::Bitcast(x) => match sv.op {
                    Op::Bitcast(sy)
                        if self.m.values.get(x.index()).map(|u| u.ty) == self.m.values.get(sy.index()).map(|u| u.ty) =>
                    {
                        self.walk(*x, sy, depth - 1)
                    }
                    _ => match self.m.values.get(x.index()) {
                        Some(xv) if xv.guard.is_none() => match xv.op {
                            Op::Bitcast(y) if self.m.values.get(y.index()).map(|u| u.ty) == Some(v.ty) => {
                                self.walk(y, skip, depth - 1)
                            }
                            _ => Err(()),
                        },
                        _ => Err(()),
                    },
                },
                Op::Compose(xs) => match &sv.op {
                    Op::Compose(ys) if xs.len() == ys.len() => {
                        let mut min_d = usize::MAX;
                        for (&x, &y) in xs.iter().zip(ys) {
                            min_d = min_d.min(self.walk(x, y, depth - 1)?);
                        }
                        Ok(min_d)
                    }
                    _ => Err(()),
                },
                _ => Err(()),
            })();
            self.visiting.remove(&(cur, skip));
            match res {
                Ok(min_d) if min_d >= my_idx => {
                    self.proved.insert((cur, skip));
                    Ok(usize::MAX)
                }
                other => other,
            }
        }
    }

    let mut ctx = Ctx {
        m,
        exec_inner,
        active_set,
        in_any_loop,
        rl_merges,
        def_block,
        dom,
        dom_blocks,
        loop_headers,
        budget: 256,
        visiting: FxMap::default(),
        proved: FxSet::default(),
        ex_visiting: FxSet::default(),
    };
    ctx.walk(taken, hdr_val, 32).is_ok()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn split_merge_for_exec_select(
    m: &mut Module,
    header: BlockId,
    merge: BlockId,
    selects_end: usize,
    planned_ifs: &mut [RendezvousIf],
    if_topos: &mut FxMap<BlockId, IfTopology>,
    planned_loops: &mut [RendezvousLoop],
    snapshots: &mut [LoopSnapshot],
    mut def_block: Option<&mut Vec<Option<usize>>>,
    blocks: &mut BlockRemapTracker,
) {
    let body_blk = BlockId(m.blocks.len());
    let body_exec = m.blocks[merge.0].exec;
    let body_term = std::mem::replace(
        &mut m.blocks[merge.0].terminator,
        Terminator::Jump(Edge { to: body_blk, exec: body_exec }),
    );
    let body_insts = m.blocks[merge.0].instructions.split_off(selects_end);
    if let Some(db) = def_block.as_deref_mut() {
        for &id in &body_insts {
            if let Some(slot) = db.get_mut(id.index()) {
                *slot = Some(body_blk.0);
            }
        }
    }
    m.blocks[merge.0].exec = m.blocks[header.0].exec;
    rewrite_phi_predecessors(m, merge, body_blk, &body_term);
    m.blocks.push(Block::new(body_exec, body_insts, body_term));
    let moved_loop_header = replace_merge_body_in_regions(&mut m.regions, merge, body_blk) == Some(true);
    if moved_loop_header {
        blocks.record_split_moving_loop_header(merge, body_blk, m.blocks.len());
    } else {
        blocks.record_split(merge, body_blk, m.blocks.len());
    }
    for r in planned_ifs.iter_mut() {
        if r.header == merge {
            r.header = body_blk;
        }
        if r.yes_blocks.contains(&merge) {
            r.yes_blocks.push(body_blk);
        }
        if r.no_blocks.contains(&merge) {
            r.no_blocks.push(body_blk);
        }
    }
    if let Some(topo) = if_topos.remove(&merge) {
        if_topos.insert(body_blk, topo);
    }
    for topo in if_topos.values_mut() {
        if topo.yes_blocks.contains(&merge) {
            topo.yes_blocks.insert(body_blk);
        }
        if topo.no_blocks.contains(&merge) {
            topo.no_blocks.insert(body_blk);
        }
    }
    for (rl, snap) in planned_loops.iter_mut().zip(snapshots.iter_mut()) {
        if rl.header == merge {
            rl.header = body_blk;
        }
        if rl.continuing == merge {
            rl.continuing = body_blk;
        }
        for (brk, _) in &mut rl.breaks {
            if *brk == merge {
                *brk = body_blk;
            }
        }
        if snap.loop_set.contains(&merge) {
            snap.loop_set.insert(body_blk);
            rl.blocks.push(body_blk);
        }
    }
}
