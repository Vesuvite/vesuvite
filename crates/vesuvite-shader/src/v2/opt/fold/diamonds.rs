use super::*;

/// Rule 9: `If(Any(x))` whose untaken edge skips an acyclic region straight to its merge jumps into the region
/// instead, when the region is a no-op on an empty `x`: every effect is lane-predicated within `x`, nothing in it
/// is refused or a certified-dead descriptor arm (Bind still witnesses pending ones), nothing is wave-level but
/// barriers no later barrier follows, and every merge phi reads back its skip value or is read only within `x`. A skip over much arithmetic
/// stays (`skip_cost`).
#[cfg(test)]
pub(in crate::v2::opt) fn elide_skip_branches(m: &mut Module) -> bool {
    let mut state = SettleState::new();
    elide_skip_branches_with_state(m, &Tree::of(m), &mut state)
}

pub(super) fn has_skip_candidate(m: &Module, nodes: &[StructuredNode]) -> bool {
    nodes.iter().any(|node| match node {
        StructuredNode::If { header, yes, no, merge } => {
            (no.is_empty()
                && matches!(
                    m.blocks[header.0].terminator,
                    Terminator::If { condition, yes: into, no: skip }
                    if skip.to == *merge && into.to != *merge
                        && matches!(m.values[condition.index()].op, Op::Mask(MaskOp::Any, _))
                ))
                || has_skip_candidate(m, yes)
                || has_skip_candidate(m, no)
        }
        StructuredNode::Switch { arms, .. } => arms.iter().any(|a| has_skip_candidate(m, a)),
        StructuredNode::Loop { body, exit, .. } => has_skip_candidate(m, body) || has_skip_candidate(m, exit),
        _ => false,
    })
}

pub(in crate::v2::opt) fn elide_skip_branches_with_state(m: &mut Module, tree: &Tree, state: &mut SettleState) -> bool {
    if !has_skip_candidate(m, &m.regions) {
        return false;
    }
    let mut regions = std::mem::take(&mut m.regions);
    let mut skips = Skips::of_with_tree(m, tree);
    skips.loops = state.take_loops(m, tree);
    skips.initial_users = state.users.take();
    skips.initial_sole = state.sole_entries.take();
    skips.initial_skips = state.skip_edges.take();
    skips.cached_masks = state.select_masks.take();
    skips.initial_r4 = state.rule4_scratch.take();
    skips.ne_cache = Some(std::mem::take(&mut state.ne_cache));
    skips.users_pool = state.users_pool.take();
    skips.users_scratch = std::mem::take(&mut state.users_scratch);
    let changed = skips.walk(m, &mut regions);
    m.regions = regions;
    state.users_scratch = skips.users_scratch;
    if let Some(ne) = skips.ne_cache.take() {
        state.ne_cache = ne;
    }
    if !changed {
        if let Some(reads) = skips.reads.take() {
            let SkipReads { users, place, masks, graph, scratch } = *reads;
            let (blocks, loops) = place.into_parts();
            let mut r4 = skips.initial_r4.take().unwrap_or_default();
            if let Ok(b) = Rc::try_unwrap(blocks) {
                r4.blocks = b;
            }
            r4.wide = graph.wide;
            r4.fails = graph.fails;
            r4.u_kind = graph.u_kind;
            r4.reaches_exec = graph.reaches_exec;
            r4.within = scratch;
            state.rule4_scratch = Some(r4);
            state.sole_entries = Some(graph.into);
            state.skip_edges = Some(graph.skips);
            state.select_masks = Some(masks);
            state.loops = Some(loops);
            state.users = Some(users);
        } else {
            state.loops = Some(skips.loops);
            if skips.initial_users.is_some() {
                state.users = skips.initial_users;
            }
            if skips.initial_sole.is_some() {
                state.sole_entries = skips.initial_sole;
            }
            if skips.initial_skips.is_some() {
                state.skip_edges = skips.initial_skips;
            }
            if skips.cached_masks.is_some() {
                state.select_masks = skips.cached_masks;
            }
            if skips.initial_r4.is_some() {
                state.rule4_scratch = skips.initial_r4;
            }
        }
    } else if let Some(reads) = skips.reads.take().or_else(|| skips.stale_reads.take()) {
        let SkipReads { users, place, graph, scratch, .. } = *reads;
        let (blocks, _) = place.into_parts();
        let mut r4 = skips.initial_r4.take().unwrap_or_default();
        if let Ok(b) = Rc::try_unwrap(blocks) {
            r4.blocks = b;
        }
        r4.wide = graph.wide;
        r4.fails = graph.fails;
        r4.u_kind = graph.u_kind;
        r4.reaches_exec = graph.reaches_exec;
        r4.within = scratch;
        state.rule4_scratch = Some(r4);
        state.recycle_users_rc(users);
    } else {
        if let Some(u) = skips.initial_users.take() {
            state.recycle_users_rc(u);
        }
        if skips.initial_r4.is_some() {
            state.rule4_scratch = skips.initial_r4;
        }
    }
    if state.users_pool.is_none() && skips.users_pool.is_some() {
        state.users_pool = skips.users_pool;
    }
    changed
}

/// What a branch atom states of its value: nonzero (`Any`) or sign bit set; each value has one atom per test.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum BranchTest {
    Nonzero = 0,
    Sign = 1,
}

/// Any(a | b) = Any(a) | Any(b). The sign bit of a scalar OR has the same property.
pub(super) fn branch_union(m: &Module, logic: &mut MaskLogic, x: ValueId, test: BranchTest, budget: &mut usize) -> Option<u32> {
    *budget = budget.checked_sub(1)?;
    let value = &m.values[x.index()];
    if value.guard.is_none() {
        match &value.op {
            Op::Mask(MaskOp::Or, args) | Op::Int(IntOp::Or, args) => {
                let &[a, b] = args.as_slice() else { return None };
                let l = branch_union(m, logic, a, test, budget)?;
                let r = branch_union(m, logic, b, test, budget)?;
                return logic.apply(0b1110, l, r, 64);
            }
            Op::Bits(0) => return Some(0),
            _ => {}
        }
    }
    logic.node(x.0.checked_mul(2)? + test as u32, 0, 1)
}

/// `condition` as `(root, test, inverted)`: the branch goes `yes` exactly when `test(root)` differs from `inverted`.
pub(super) fn branch_test(m: &Module, condition: ValueId) -> Option<(ValueId, BranchTest, bool)> {
    let unguarded_bits = |x: ValueId| match &m.values[x.index()] {
        v if v.guard.is_some() => None,
        Value { op: Op::Bits(k), .. } => Some(*k),
        _ => None,
    };
    match &m.values[condition.index()].op {
        Op::Mask(MaskOp::Any, a) => Some((a.as_slice()[0], BranchTest::Nonzero, false)),
        Op::Int(IntOp::Cmp { op, signed }, a) => {
            let &[x, k] = a.as_slice() else { return None };
            let ty = m.values[x.index()].ty;
            match (op, signed, unguarded_bits(k)?) {
                (CmpOp::Lt, true, 0) if ty == Ty::U32 => Some((x, BranchTest::Sign, false)),
                (CmpOp::Gt, true, k) if ty == Ty::U32 && k == u64::from(u32::MAX) => Some((x, BranchTest::Sign, true)),
                (CmpOp::Eq, _, 0) if matches!(ty, Ty::U32 | Ty::U64 | Ty::Mask) => Some((x, BranchTest::Nonzero, true)),
                _ => None,
            }
        }
        _ => None,
    }
}

#[cfg(test)]
pub(super) fn fold_branch_paths(m: &mut Module) -> bool {
    fold_branch_paths_with_tree(m, &Tree::of(m))
}

/// Carry a branch outcome only into its unique successor edge. At joins inherit common dominator facts.
/// Returns whether a branch condition became constant.
pub(super) fn fold_branch_paths_with_tree(m: &mut Module, tree: &Tree) -> bool {
    let has_test = m.blocks.iter().any(|b| {
        matches!(
            b.terminator,
            Terminator::If { condition, .. }
                if m.values[condition.index()].guard.is_none() && branch_test(m, condition).is_some()
        )
    });
    if !has_test {
        return false;
    }
    let mut changed = false;
    let mut incoming = vec![0u8; m.blocks.len()];
    for block in &m.blocks {
        for edge in block.terminator.edges() {
            incoming[edge.to.0] = incoming[edge.to.0].saturating_add(1);
        }
    }
    let mut logic: Option<MaskLogic> = None;
    let mut path = vec![1; m.blocks.len()];
    let mut consts = Consts::of(m);
    for &b in &tree.preorder {
        // Facts from a dominator survive reconvergence, but never cross a loop backedge.
        if let Some(parent) = tree.dom.idom(b)
            && (incoming[b] != 1 || path[b] == 1)
        {
            path[b] = path[parent];
        }
        let Terminator::If { condition, yes, no } = m.blocks[b].terminator else { continue };
        if m.values[condition.index()].guard.is_some() {
            continue;
        }
        let Some((root, kind, inverted)) = branch_test(m, condition) else { continue };
        let logic = logic.get_or_insert_with(MaskLogic::default);
        let Some(test) = branch_union(m, logic, root, kind, &mut 32) else { continue };
        let taken = logic.apply(0b1000, path[b], test, 64);
        let skipped = logic.apply(0b0100, path[b], test, 64);
        let (on_yes, on_no) = if inverted { (skipped, taken) } else { (taken, skipped) };
        for (edge, fact) in [(yes, on_yes), (no, on_no)] {
            if incoming[edge.to.0] == 1 && edge.to != m.entry {
                path[edge.to.0] = fact.unwrap_or(1);
            }
        }
        if on_yes == Some(0) || on_no == Some(0) {
            let id = consts.get(m, Ty::BOOL, u64::from(on_no == Some(0)));
            m.blocks[b].terminator = Terminator::If { condition: id, yes, no };
            changed = true;
        }
    }
    consts.place(m);
    changed
}

/// What one `prune_empty_skips` round changed.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::v2::opt) enum Pruned {
    Unchanged,
    /// Only branch conditions became constants; CFG edges and blocks kept their identity.
    Conditions,
    /// Edges, phi arms or terminators changed; every block kept its number.
    Edges,
    /// Blocks were removed: the old → new block map.
    Blocks(Vec<usize>),
}

#[cfg(test)]
pub(in crate::v2::opt) fn prune_empty_skips(m: &mut Module, facts: &mut super::super::verify::Facts) -> Result<Pruned, V2Error> {
    prune_empty_skips_with_tree(m, facts, &Tree::of(m))
}

/// Remove closed, never-entered arms before skip flattening can turn them into unconditional work, and trim the dead
/// edges of constant branches.
pub(in crate::v2::opt) fn prune_empty_skips_with_tree(
    m: &mut Module,
    facts: &mut super::super::verify::Facts,
    tree: &Tree,
) -> Result<Pruned, V2Error> {
    if !m.blocks.iter().any(|b| matches!(b.terminator, Terminator::If { .. })) {
        return Ok(Pruned::Unchanged);
    }
    let folded = fold_branch_paths_with_tree(m, tree);
    if !folded && !m.blocks.iter().any(|b| super::super::verify::constant_taken(m, &b.terminator).is_some()) {
        return Ok(Pruned::Unchanged);
    }
    let dead = super::super::verify::DeadEdges::of(m);
    let mut trim = super::super::verify::EdgeTrim { into: (0..m.blocks.len()).collect(), ..Default::default() };
    let mut regions = std::mem::take(&mut m.regions);
    prune(m, &block_preds(m, &trim.into), &mut regions, &mut trim, false);
    let trimmed = !trim.is_empty();
    if trimmed {
        facts.trim(m, &dead, &trim)?;
    }
    m.regions = regions;
    if !(folded || trimmed) {
        return Ok(Pruned::Unchanged);
    }
    if !trimmed {
        return Ok(Pruned::Conditions);
    }
    if !trim.removes_blocks() {
        return Ok(Pruned::Edges);
    }
    Ok(Pruned::Blocks(remove_blocks(m, &trim.into)?))
}

/// Rule 15 over the whole module (bottom-up fixpoint); the old → new block map when any diamond was converted.
pub(super) fn regions_have_if(nodes: &[StructuredNode]) -> bool {
    nodes.iter().any(|n| match n {
        StructuredNode::If { .. } => true,
        StructuredNode::Loop { body, exit, .. } => regions_have_if(body) || regions_have_if(exit),
        StructuredNode::Switch { arms, .. } => arms.iter().any(|a| regions_have_if(a)),
        _ => false,
    })
}

#[cfg(test)]
pub(in crate::v2::opt) fn if_convert_diamonds(m: &mut Module) -> Result<Option<Vec<usize>>, V2Error> {
    let mut state = SettleState::new();
    if_convert_diamonds_with_state(m, &mut state)
}

pub(in crate::v2::opt) fn if_convert_diamonds_with_state(m: &mut Module, state: &mut SettleState) -> Result<Option<Vec<usize>>, V2Error> {
    if !regions_have_if(&m.regions) {
        return Ok(None);
    }
    let mut overall: Option<Vec<usize>> = None;
    for _ in 0..4 {
        let mut into: Vec<usize> = (0..m.blocks.len()).collect();
        let mut regions = std::mem::take(&mut m.regions);
        let owed = owed_values(m, state);
        let flags = branch_flags(m, &owed);
        let preds = block_preds(m, &into);
        let converted = if_convert(m, &Diamonds { preds, owed, flags }, &mut regions, &mut into);
        m.regions = regions;
        if !converted {
            break;
        }
        let remap = remove_blocks(m, &into)?;
        overall = Some(match overall {
            None => remap,
            Some(prev) => prev.into_iter().map(|b| remap[b]).collect(),
        });
        state.note_cfg_changed();
        if !regions_have_if(&m.regions) {
            break;
        }
        if let Some(mremap) = super::super::dce::merge_chains(m)? {
            overall = overall.map(|prev| prev.into_iter().map(|b| mremap[b]).collect());
            state.note_cfg_changed();
        }
    }
    Ok(overall)
}

/// Values a Bind obligation still reaches: refused values, descriptor joins with a pending arm, and all their readers.
/// Their discharge proofs route over branch edges, which if-conversion would erase.
pub(super) fn owed_values(m: &Module, state: &mut SettleState) -> Vec<bool> {
    let mut owed = vec![false; m.values.len()];
    let mut work: Vec<ValueId> = (0..m.values.len())
        .map(|i| ValueId(i as u32))
        .filter(|v| match &m.values[v.index()].op {
            Op::Refused(_) => true,
            Op::DescriptorPhi(arms) => arms.iter().any(|(_, a)| matches!(a, DescriptorArm::Pending(_))),
            _ => false,
        })
        .collect();
    if work.is_empty() {
        return owed;
    }
    let users = state.get_users(m);
    while let Some(v) = work.pop() {
        if !std::mem::replace(&mut owed[v.index()], true) {
            work.extend_from_slice(users.of_value(v));
        }
    }
    owed
}

/// Branch conditions and the phis they read through phi arms: kept for Wave64 path proofs or owed discharge proofs.
pub(super) fn branch_flags(m: &Module, owed: &[bool]) -> Vec<bool> {
    let mut flags = vec![false; m.values.len()];
    if m.guest == Width::W32 && !owed.iter().any(|&x| x) {
        return flags;
    }
    let mut work: Vec<ValueId> =
        m.blocks.iter().filter_map(|b| match b.terminator { Terminator::If { condition, .. } => Some(condition), _ => None }).collect();
    while let Some(v) = work.pop() {
        if !std::mem::replace(&mut flags[v.index()], true)
            && let Op::Phi(arms) = &m.values[v.index()].op
        {
            work.extend(arms.iter().map(|&(_, a)| a));
        }
    }
    flags
}

/// Module facts one `if_convert` walk reads.
pub(super) struct Diamonds {
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) owed: Vec<bool>,
    pub(super) flags: Vec<bool>,
}

/// Drops every block `into` merges away with its values; returns the old → new block map.
pub(super) fn remove_blocks(m: &mut Module, into: &[usize]) -> Result<Vec<usize>, V2Error> {
    let mut dead_values = vec![false; m.values.len()];
    for (b, &to) in into.iter().enumerate() {
        if b != to {
            for &v in &m.blocks[b].instructions {
                dead_values[v.index()] = true;
            }
        }
    }
    let remap = super::super::dce::compact(m, into);
    super::super::remove(m, &dead_values)?;
    Ok(remap)
}

/// Predecessor blocks of each block, over the blocks `into` keeps.
pub(super) fn block_preds(m: &Module, into: &[usize]) -> Vec<Vec<usize>> {
    let mut preds = vec![Vec::new(); m.blocks.len()];
    for (b, blk) in m.blocks.iter().enumerate().filter(|&(b, _)| into[b] == b) {
        for e in blk.terminator.edges() {
            preds[e.to.0].push(b);
        }
    }
    preds
}

/// `removed` is entered only from `h` and leaves only to `merge`.
pub(super) fn closed_arm(m: &Module, preds: &[Vec<usize>], removed: &[usize], h: usize, merge: BlockId) -> bool {
    match removed {
        [] => true,
        &[b] => {
            m.blocks[b].terminator.edges().all(|e| e.to == merge || e.to.0 == b)
                && preds[b].iter().all(|&p| p == h || p == b)
        }
        _ => {
            let inside: FxSet<_> = removed.iter().copied().collect();
            removed.iter().all(|&b| {
                m.blocks[b].terminator.edges().all(|e| e.to == merge || inside.contains(&e.to.0))
                    && preds[b].iter().all(|p| *p == h || inside.contains(p))
            })
        }
    }
}

/// Zero-allocation equivalent of `tree_blocks(nodes, &mut Vec::new(), loops)`.
pub(super) fn tree_closed(nodes: &[StructuredNode], loops: Option<u32>) -> bool {
    nodes.iter().all(|node| match node {
        StructuredNode::Block(_) => true,
        StructuredNode::If { yes, no, .. } => tree_closed(yes, loops) && tree_closed(no, loops),
        StructuredNode::Switch { arms, .. } => arms.iter().all(|a| tree_closed(a, loops)),
        StructuredNode::Loop { body, exit, .. } => {
            let Some(depth) = loops else {
                return false;
            };
            tree_closed(body, Some(depth + 1)) && tree_closed(exit, Some(depth + 1))
        }
        StructuredNode::Break(_) | StructuredNode::Continue(_) => loops.is_some_and(|d| d > 0),
        StructuredNode::Return(_) => false,
    })
}

/// Plans the constant-branch edits into `trim` and restructures `nodes`; the module itself is left to `Facts::trim`.
pub(super) fn prune(m: &Module, preds: &[Vec<usize>], nodes: &mut Vec<StructuredNode>, trim: &mut super::super::verify::EdgeTrim, live_ok: bool) {
    for mut node in std::mem::take(nodes) {
        match &mut node {
            StructuredNode::If { header, yes, no, merge } => {
                let h = header.0;
                let mut removed = Vec::new();
                let taken = super::super::verify::constant_taken(m, &m.blocks[h].terminator).filter(|&t| {
                    let (live, gone) = if t == 0 { (&*yes, &*no) } else { (&*no, &*yes) };
                    let dead_to = m.blocks[h].terminator.edges().nth(1 - t).map(|e| e.to);
                    (live_ok || tree_closed(live, Some(0)))
                        && tree_blocks(gone, &mut removed, Some(0))
                        && dead_to.is_some_and(|to| to == *merge || removed.contains(&to.0))
                        && closed_arm(m, preds, &removed, h, *merge)
                });
                if let Some(t) = taken {
                    for &b in &removed {
                        trim.into[b] = h;
                        let edges = m.blocks[b].terminator.edges().count();
                        trim.dropped.extend((0..edges).map(|successor| EdgeId { from: BlockId(b), successor }));
                    }
                    trim.dropped.insert(EdgeId { from: *header, successor: 1 - t });
                    trim.jumps.insert(h, t);
                    nodes.push(StructuredNode::Block(*header));
                    let live = if t == 0 { yes } else { no };
                    prune(m, preds, live, trim, true);
                    nodes.append(live);
                    continue;
                }
                prune(m, preds, yes, trim, live_ok);
                prune(m, preds, no, trim, live_ok);
            }
            StructuredNode::Loop { body, exit, .. } => {
                prune(m, preds, body, trim, false);
                prune(m, preds, exit, trim, false);
            }
            StructuredNode::Switch { arms, .. } => {
                for arm in arms {
                    prune(m, preds, arm, trim, live_ok);
                }
            }
            _ => {}
        }
        nodes.push(node);
    }
}

/// One side of an if-convertible diamond: its edge into the merge, that edge's EXEC, and the arm block it leaves.
pub(super) struct DiamondArm {
    pub(super) edge: EdgeId,
    pub(super) exec: ValueId,
    pub(super) block: Option<usize>,
}

impl DiamondArm {
    /// Header edge `s` straight into `merge`, or through one block of single-arm phis and pure data selects that only jumps to `merge`.
    pub(super) fn of(m: &Module, d: &Diamonds, h: usize, s: usize, arm: &[StructuredNode], merge: BlockId) -> Option<Self> {
        let e = m.blocks[h].terminator.edges().nth(s)?;
        match arm {
            [] if e.to == merge => Some(Self { edge: EdgeId { from: BlockId(h), successor: s }, exec: e.exec.0, block: None }),
            [StructuredNode::Block(b)] if e.to == *b && d.preds[b.0] == [h] => {
                let Terminator::Jump(j) = m.blocks[b.0].terminator else { return None };
                let mut selects = 0usize;
                let through = m.blocks[b.0].instructions.iter().all(|v| {
                    let val = &m.values[v.index()];
                    match &val.op {
                        Op::Phi(a) if a.len() == 1 => true,
                        Op::Select { .. }
                            if m.guest == Width::W32
                                && val.guard.is_none()
                                && val.ty.is_data()
                                && !d.owed[v.index()]
                                && !d.flags[v.index()] =>
                        {
                            selects += 1;
                            selects <= 32
                        }
                        _ => false,
                    }
                });
                (j.to == merge && through).then_some(Self { edge: EdgeId { from: *b, successor: 0 }, exec: j.exec.0, block: Some(b.0) })
            }
            _ => None,
        }
    }

    /// The value `v` read on this arm's merge edge stands for at the header: an arm phi's single arm.
    pub(super) fn source(&self, m: &Module, v: ValueId) -> ValueId {
        match (self.block, &m.values[v.index()].op) {
            (Some(b), Op::Phi(arms)) if m.blocks[b].instructions.contains(&v) => arms[0].1,
            _ => v,
        }
    }
}

/// Each merge phi's `(phi, yes value, no value)` when every one can become a header select: no descriptor phi, no
/// refused arm, and an effect, mask or other non-data phi only where both arms agree.
pub(super) fn diamond_phis(m: &Module, d: &Diamonds, merge: BlockId, y: &DiamondArm, n: &DiamondArm) -> Option<Vec<(ValueId, ValueId, ValueId)>> {
    let mut out = Vec::new();
    for &v in &m.blocks[merge.0].instructions {
        let value = &m.values[v.index()];
        let arms = match &value.op {
            Op::Phi(arms) => arms,
            Op::DescriptorPhi(_) => return None,
            _ => break,
        };
        let at = |arm: &DiamondArm| arms.iter().find(|(e, _)| *e == arm.edge).map(|&(_, a)| arm.source(m, a));
        let (a, b) = (at(y)?, at(n)?);
        if d.owed[a.index()] || d.owed[b.index()] {
            return None;
        }
        // A branch flag stays a phi, so path proofs keep correlating it with this diamond's outcome.
        if a != b && (!value.ty.is_data() || d.flags[v.index()]) {
            return None;
        }
        out.push((v, a, b));
    }
    Some(out)
}

/// Rule 15 (bottom-up): an `If` whose arms only pass values to its merge becomes a jump, each merge phi a header `Select`.
pub(super) fn if_convert(m: &mut Module, d: &Diamonds, nodes: &mut Vec<StructuredNode>, into: &mut [usize]) -> bool {
    let mut changed = false;
    for mut node in std::mem::take(nodes) {
        match &mut node {
            StructuredNode::If { header, yes, no, merge } => {
                changed |= if_convert(m, d, yes, into);
                changed |= if_convert(m, d, no, into);
                let h = header.0;
                let plan = match m.blocks[h].terminator {
                    Terminator::If { condition, .. } if super::super::verify::constant_taken(m, &m.blocks[h].terminator).is_none() => {
                        let arms = DiamondArm::of(m, d, h, 0, yes, *merge).zip(DiamondArm::of(m, d, h, 1, no, *merge));
                        // Both arms must reach the merge on one EXEC: lane masks never become selects, so wave proofs keep reading phis.
                        arms.filter(|(y, n)| y.source(m, y.exec) == n.source(m, n.exec))
                            .and_then(|(y, n)| diamond_phis(m, d, *merge, &y, &n).map(|phis| (condition, y, n, phis)))
                    }
                    _ => None,
                };
                if let Some((condition, y, n, phis)) = plan {
                    for b in [y.block, n.block].into_iter().flatten() {
                        let mut phi_map: FxMap<ValueId, ValueId> = FxMap::default();
                        let mut kept = Vec::new();
                        let mut moved = Vec::new();
                        for v in std::mem::take(&mut m.blocks[b].instructions) {
                            match &m.values[v.index()].op {
                                Op::Phi(arms) if arms.len() == 1 => {
                                    phi_map.insert(v, arms[0].1);
                                    kept.push(v);
                                }
                                Op::Select { .. } => moved.push(v),
                                _ => kept.push(v),
                            }
                        }
                        m.blocks[b].instructions = kept;
                        for v in moved {
                            if let Op::Select { condition: c, yes: ty, no: tn } = &mut m.values[v.index()].op {
                                if let Some(&r) = phi_map.get(c) { *c = r; }
                                if let Some(&r) = phi_map.get(ty) { *ty = r; }
                                if let Some(&r) = phi_map.get(tn) { *tn = r; }
                            }
                            m.blocks[h].instructions.push(v);
                        }
                    }
                    let offset = m.values[condition.index()].offset;
                    let select = |m: &mut Module, ty: Ty, a: ValueId, b: ValueId| {
                        if a == b {
                            return a;
                        }
                        let id = super::super::push(m, offset, ty, Op::Select { condition, yes: a, no: b });
                        m.blocks[h].instructions.push(id);
                        id
                    };
                    for (phi, a, b) in phis {
                        let x = select(m, m.values[phi.index()].ty, a, b);
                        if let Op::Phi(arms) = &mut m.values[phi.index()].op {
                            arms.retain(|(e, _)| *e != y.edge && *e != n.edge);
                            arms.push((EdgeId { from: *header, successor: 0 }, x));
                        }
                    }
                    let exec = y.source(m, y.exec);
                    m.blocks[h].terminator = Terminator::Jump(Edge { to: *merge, exec: ExecMask(exec) });
                    for b in [y.block, n.block].into_iter().flatten() {
                        into[b] = h;
                    }
                    nodes.push(StructuredNode::Block(*header));
                    changed = true;
                    continue;
                }
            }
            StructuredNode::Loop { body, exit, .. } => {
                changed |= if_convert(m, d, body, into);
                changed |= if_convert(m, d, exit, into);
            }
            StructuredNode::Switch { arms, .. } => {
                for arm in arms {
                    changed |= if_convert(m, d, arm, into);
                }
            }
            _ => {}
        }
        nodes.push(node);
    }
    changed
}
