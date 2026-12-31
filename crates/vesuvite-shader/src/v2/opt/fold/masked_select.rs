use super::*;

pub(in crate::v2::opt) struct Rule4Result {
    pub(in crate::v2::opt) rewrote: bool,
    pub(in crate::v2::opt) dirty: Dirty,
    pub(in crate::v2::opt) may_retrigger: bool,
}

/// Rule 4: `Select{LaneBit(x), n, o}` → `n`, or a refused or stale-root phi arm on a `!Any(x)` edge → unread, when every reader runs under a mask ⊆ `x`.
#[cfg(test)]
pub(in crate::v2::opt) fn elide_masked_selects(m: &mut Module) -> bool {
    elide_masked_selects_with_tree(m, &Tree::of(m))
}

#[cfg(test)]
pub(in crate::v2::opt) fn elide_masked_selects_with_tree(m: &mut Module, tree: &Tree) -> bool {
    let mut state = SettleState::new();
    elide_masked_selects_with_state(m, tree, &mut state)
}

#[cfg(test)]
pub(in crate::v2::opt) fn elide_masked_selects_with_state(m: &mut Module, tree: &Tree, state: &mut SettleState) -> bool {
    elide_masked_selects_tracked(m, tree, state).rewrote
}

/// Strictly whole-select: rewrites `*no = *yes` only when every reader is within the mask, never partial per-use rewrites.
pub(in crate::v2::opt) fn elide_masked_selects_tracked(m: &mut Module, tree: &Tree, state: &mut SettleState) -> Rule4Result {
    let mut has_stale_seed = false;
    let mut has_refused = false;
    let mut has_ballot = false;
    let mut need_select_masks = false;
    let mut has_unsettled_lane_bit = false;
    let mut unsettled_selects: Vec<u32> = Vec::new();
    let settled_slice = if state.rule4_settled_count > 0 { state.rule4_settled.as_slice() } else { &[] };
    for (i, v) in m.values.iter().enumerate() {
        if !has_refused && matches!(v.op, Op::Refused(_)) {
            has_refused = true;
            has_stale_seed = true;
        } else if !has_stale_seed && stale_seed(m, &v.op) {
            has_stale_seed = true;
        }
        if !has_ballot && matches!(v.op, Op::Mask(MaskOp::Ballot, _)) {
            has_ballot = true;
        }
        if let Op::Select { condition, yes, no } = v.op {
            let is_unsettled = yes != no
                && (v.ty.is_data() || matches!(v.ty, Ty::Desc(_)))
                && settled_slice.get(i).copied().unwrap_or(0) == 0;
            if is_unsettled {
                unsettled_selects.push(i as u32);
            }
            if !need_select_masks || (is_unsettled && !has_unsettled_lane_bit) {
                let lm = lane_mask(m, condition);
                if is_unsettled && lm.is_some() {
                    has_unsettled_lane_bit = true;
                }
                if !need_select_masks {
                    need_select_masks = match lm {
                        Some(x) => {
                            m.stage != HwStage::Ps
                                && matches!(&m.values[x.index()].op, Op::Mask(MaskOp::Ballot, args) if args.as_slice().len() == 1)
                        }
                        None => true,
                    };
                }
            }
        }
    }
    let has_unsettled_select = !unsettled_selects.is_empty();
    if !has_stale_seed && !has_unsettled_lane_bit && !(has_unsettled_select && has_ballot) {
        return Rule4Result { rewrote: false, dirty: Dirty::NONE, may_retrigger: false };
    }
    let users = state.take_users(m);
    let stale_list = if has_stale_seed { stale_roots(m, &users) } else { Vec::new() };
    let pending = has_stale_seed && (has_refused || !stale_list.is_empty());
    if !pending && !has_unsettled_lane_bit && !(has_unsettled_select && has_ballot) {
        state.put_users(users);
        return Rule4Result { rewrote: false, dirty: Dirty::NONE, may_retrigger: false };
    }
    let n = m.values.len();
    let mut r4_scratch = state.rule4_scratch.take().unwrap_or_default();
    let loops = state.take_loops(m, tree);
    let blocks = match loops.blocks_rc().filter(|b| b.len() == n) {
        Some(existing) => existing,
        None => {
            r4_scratch.blocks.clear();
            r4_scratch.blocks.resize(n, usize::MAX);
            for (b, blk) in m.blocks.iter().enumerate() {
                for &id in &blk.instructions {
                    r4_scratch.blocks[id.index()] = b;
                }
            }
            Rc::new(std::mem::take(&mut r4_scratch.blocks))
        }
    };
    let place = Placement::with_block_dom_loops(blocks, tree.dom.clone(), loops);
    let cyclic = tree.cyclic_rc(m);
    let cfg_reach = tree.cfg_reach(m);
    let mut sole = state.sole_entries.take().unwrap_or_else(|| sole_entries(m, &place));
    let mut branch_skips = state.branch_skips.take();
    let mut settled = std::mem::take(&mut state.rule4_settled);
    let mut settled_count = std::mem::take(&mut state.rule4_settled_count);
    let branches = BranchReads::of_with_cfg_blocks(m, &cyclic, cfg_reach.clone(), branch_skips.take(), Some(place.block.clone()));
    let stale: FxSet<ValueId> = stale_list.iter().copied().collect();
    let refused = |v: ValueId| matches!(m.values[v.index()].op, Op::Refused(_)) || (!stale.is_empty() && stale.contains(&v));
    if settled.len() < n {
        settled.resize(n, 0);
    }
    let masks_built = has_ballot && need_select_masks;
    let masks = if masks_built {
        state.select_masks.take().unwrap_or_else(|| SelectMasks::of(m))
    } else {
        SelectMasks::empty()
    };
    let skips = state.skip_edges.take().unwrap_or_else(|| SkipEdges::of(m));
    must_fail_and_kinds_into(m, &users, &branches, &mut r4_scratch.fails, &mut r4_scratch.u_kind, &mut r4_scratch.fail_work);
    let (entry_exec, full_mask) = compute_reaches_exec_into(
        m,
        &skips,
        &r4_scratch.u_kind,
        &r4_scratch.fails,
        &mut r4_scratch.reaches_exec,
        &mut r4_scratch.fail_work,
    );
    r4_scratch.wide.reset(n);
    r4_scratch.within.reset(n);
    let graph = ReaderGraph {
        cyclic: cyclic.clone(),
        into: sole,
        skips,
        wide: std::mem::take(&mut r4_scratch.wide),
        fails: std::mem::take(&mut r4_scratch.fails),
        u_kind: std::mem::take(&mut r4_scratch.u_kind),
        reaches_exec: std::mem::take(&mut r4_scratch.reaches_exec),
        entry_exec,
        full_mask,
    };
    let frozen = place.loops.freeze(m, &tree.dom);
    let mut w = Within::from_graph_with_scratch(m, &users, &place, &masks, graph, branches, std::mem::take(&mut r4_scratch.within));
    let mut grouped: Vec<(ValueId, ValueId)> = Vec::new();
    let mut multi_groups: FxMap<ValueId, (&[ValueId], Vec<ValueId>)> = FxMap::default();
    let mut phi_grouped: Vec<(ValueId, ValueId, usize)> = Vec::new();
    for &i_u32 in unsettled_selects.iter().rev() {
        let i = i_u32 as usize;
        if w.graph.fails[i] {
            if settled[i] == 0 {
                settled[i] = 1;
                settled_count += 1;
            }
            continue;
        }
        let id = ValueId(i_u32);
        let Op::Select { condition, no, .. } = m.values[i].op else {
            continue;
        };
        if pending && !refused(no) && w.graph.wide.test(m, &users, &w.graph.u_kind, id) {
            continue;
        }
        let cond_bool = match lane_mask(m, condition) {
            Some(x) => match &m.values[x.index()].op {
                Op::Mask(MaskOp::Ballot, args) if m.stage != HwStage::Ps && let &[c] = args.as_slice() => {
                    if masks.is_unique_ballot(x) {
                        grouped.push((x, id));
                        continue;
                    }
                    Some(c)
                }
                _ => {
                    grouped.push((x, id));
                    continue;
                }
            },
            None => Some(condition),
        };
        if let Some(cb) = cond_bool
            && !masks.is_empty()
        {
            let key = BoolKey::of(m, cb);
            if let Some(slice) = masks.get(&key) {
                match slice {
                    [] => {
                        settled[i] = 1;
                        settled_count += 1;
                    }
                    &[x] => grouped.push((x, id)),
                    slice => multi_groups.entry(slice[0]).or_insert_with(|| (slice, Vec::new())).1.push(id),
                }
            } else {
                settled[i] = 1;
                settled_count += 1;
            }
        } else {
            settled[i] = 1;
            settled_count += 1;
        }
    }
    if pending {
        for i in (0..n).rev() {
            if w.graph.fails[i] {
                continue;
            }
            let v = &m.values[i];
            if v.ty.is_data()
                && let Op::Phi(arms) = &v.op
            {
                let id = ValueId(i as u32);
                for (k, &(edge, a)) in arms.iter().enumerate() {
                    if !(matches!(m.values[a.index()].op, Op::Refused(_)) || (!stale.is_empty() && stale.contains(&a)))
                        || place.back_arm(m, id, a)
                    {
                        continue;
                    }
                    if let Some(x) = w.graph.skips.mask(m, edge) {
                        phi_grouped.push((x, id, k));
                    }
                }
            }
        }
    }
    let mut taken = Vec::new();
    let mut dead_arms = Vec::new();
    w.persist_verdicts = false;
    if !grouped.is_empty() {
        grouped.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        for (x, id) in grouped {
            if readers_within(&mut w, id, x) {
                taken.push(id);
            } else if settled[id.index()] == 0 {
                settled[id.index()] = 1;
                settled_count += 1;
            }
        }
    }
    if !multi_groups.is_empty() {
        let mut multi_sorted: Vec<(ValueId, &[ValueId], Vec<ValueId>)> =
            multi_groups.into_iter().map(|(first, (list, ids))| (first, list, ids)).collect();
        multi_sorted.sort_unstable_by_key(|&(first, _, _)| first);
        for (_, list, mut ids) in multi_sorted {
            debug_assert!(ids.windows(2).all(|w| w[0] > w[1]));
            for &x in list {
                ids.retain(|&id| {
                    if readers_within(&mut w, id, x) {
                        taken.push(id);
                        false
                    } else {
                        true
                    }
                });
                if ids.is_empty() {
                    break;
                }
            }
            for id in ids {
                if settled[id.index()] == 0 {
                    settled[id.index()] = 1;
                    settled_count += 1;
                }
            }
        }
    }
    if !phi_grouped.is_empty() {
        phi_grouped.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));
        for (x, id, k) in phi_grouped {
            if readers_within(&mut w, id, x) {
                dead_arms.push((id, k));
            }
        }
    }
    dead_arms.sort_unstable();

    if taken.is_empty() && dead_arms.is_empty() {
        let sites = if !stale_list.is_empty() {
            w.persist_verdicts = true;
            stale_webs(&mut w, &stale_list)
        } else {
            Vec::new()
        };
        let (graph, branches, within_scratch) = w.into_parts();
        drop(frozen);
        sole = graph.into;
        let skips = graph.skips;
        branch_skips = branches.regions;
        r4_scratch.wide = graph.wide;
        r4_scratch.fails = graph.fails;
        r4_scratch.u_kind = graph.u_kind;
        r4_scratch.reaches_exec = graph.reaches_exec;
        r4_scratch.within = within_scratch;
        let (blocks, loops) = place.into_parts();
        if let Ok(b) = Rc::try_unwrap(blocks) {
            r4_scratch.blocks = b;
        }
        state.rule4_scratch = Some(r4_scratch);
        state.loops = Some(loops);
        state.sole_entries = Some(sole);
        state.skip_edges = Some(skips);
        if masks_built {
            state.select_masks = Some(masks);
        }
        state.branch_skips = branch_skips;
        state.rule4_settled = settled;
        state.rule4_settled_count = settled_count;
        let mut stale_dirty = Dirty::NONE;
        for &(site, _) in &sites {
            if !matches!(m.values[site.index()].op, Op::Bitcast(_)) {
                stale_dirty.set(Dirty::SELECTS.union(Dirty::PURE));
                if m.values[site.index()].ty == Ty::BOOL {
                    stale_dirty.set(Dirty::MASKS);
                }
            }
        }
        let rewrote = unread_stale_roots(m, sites);
        if rewrote {
            drop(users);
            state.note_dirty(stale_dirty, false);
            return Rule4Result { rewrote: true, dirty: stale_dirty, may_retrigger: true };
        }
        state.put_users(users);
        return Rule4Result { rewrote: false, dirty: Dirty::NONE, may_retrigger: false };
    }

    let (graph, branches, within_scratch) = w.into_parts();
    drop(frozen);
    sole = graph.into;
    branch_skips = branches.regions;
    let skips = graph.skips;
    r4_scratch.wide = graph.wide;
    r4_scratch.fails = graph.fails;
    r4_scratch.u_kind = graph.u_kind;
    r4_scratch.reaches_exec = graph.reaches_exec;
    r4_scratch.within = within_scratch;
    let (mut block, mut loops) = place.into_parts();

    let mut dirty = Dirty::SELECTS.union(Dirty::PURE);
    let mut may_retrigger = !dead_arms.is_empty() || pending;
    for &id in &taken {
        let v = &m.values[id.index()];
        if v.ty == Ty::BOOL {
            dirty.set(Dirty::MASKS);
            may_retrigger = true;
        } else if matches!(v.ty, Ty::Desc(_)) {
            dirty.set(Dirty::LOADS);
        }
        if !may_retrigger
            && let Op::Select { condition, yes, no } = v.op
        {
            let no_v = &m.values[no.index()];
            let leaf_no = no_v.guard.is_none()
                && matches!(no_v.op, Op::Bits(_) | Op::Input(_) | Op::Sys(_))
                && !stale_seed(m, &no_v.op);
            let yes_v = &m.values[yes.index()];
            let sole_cond = !users.control[condition.index()] && users.of_value(condition).len() <= 1;
            if !leaf_no || sole_cond || rule4_select(yes_v) || matches!(yes_v.op, Op::Phi(_)) {
                may_retrigger = true;
            }
        }
    }
    state.recycle_users_rc(users);
    for &(phi, _) in &dead_arms {
        if m.values[phi.index()].ty == Ty::BOOL {
            dirty.set(Dirty::MASKS);
        }
    }

    let keep_settled = dead_arms.is_empty() && !dirty.intersects(Dirty::MASKS.union(Dirty::CFG));
    if keep_settled {
        state.rule4_settled = settled;
        state.rule4_settled_count = settled_count;
        state.un_settle_from(
            m,
            taken.iter().filter_map(|&id| match m.values[id.index()].op {
                Op::Select { no, .. } => Some(no),
                _ => None,
            }),
        );
    }

    for &id in &taken {
        if let Op::Select { yes, no, .. } = &mut m.values[id.index()].op {
            *no = *yes;
        }
    }
    let rule4 = super::super::unread_arms(m, dead_arms) || !taken.is_empty();
    let mut kept_users: Option<Rc<Users>> = None;
    let mut skips_slot = Some(skips);
    let stale_rewrote = if !stale_list.is_empty() {
        let users2 = state.build_users(m);
        let roots2 = stale_roots(m, &users2);
        if roots2.is_empty() {
            kept_users = Some(users2);
            false
        } else {
            let block2 = if block.len() == m.values.len() {
                block
            } else {
                let mut v = Rc::try_unwrap(block).unwrap_or_else(|rc| (*rc).clone());
                v.resize(m.values.len(), m.entry.0);
                Rc::new(v)
            };
            let place2 = Placement::with_block_dom_loops(block2, tree.dom.clone(), loops);
            let branches2 = BranchReads::of_with_cfg_blocks(m, &cyclic, cfg_reach, branch_skips.take(), Some(place2.block.clone()));
            must_fail_and_kinds_into(m, &users2, &branches2, &mut r4_scratch.fails, &mut r4_scratch.u_kind, &mut r4_scratch.fail_work);
            let skips2 = skips_slot.take().expect("skips present");
            let (entry_exec2, full_mask2) = compute_reaches_exec_into(
                m,
                &skips2,
                &r4_scratch.u_kind,
                &r4_scratch.fails,
                &mut r4_scratch.reaches_exec,
                &mut r4_scratch.fail_work,
            );
            r4_scratch.wide.reset(m.values.len());
            r4_scratch.within.reset(m.values.len());
            let graph2 = ReaderGraph {
                cyclic,
                into: sole,
                skips: skips2,
                wide: std::mem::take(&mut r4_scratch.wide),
                fails: std::mem::take(&mut r4_scratch.fails),
                u_kind: std::mem::take(&mut r4_scratch.u_kind),
                reaches_exec: std::mem::take(&mut r4_scratch.reaches_exec),
                entry_exec: entry_exec2,
                full_mask: full_mask2,
            };
            let sites = {
                let _frozen = place2.loops.freeze(m, &tree.dom);
                let mut w2 = Within::from_graph_with_scratch(
                    m,
                    &users2,
                    &place2,
                    &masks,
                    graph2,
                    branches2,
                    std::mem::take(&mut r4_scratch.within),
                );
                let sites = stale_webs(&mut w2, &roots2);
                let (graph, branches, within_scratch) = w2.into_parts();
                sole = graph.into;
                skips_slot = Some(graph.skips);
                branch_skips = branches.regions;
                r4_scratch.wide = graph.wide;
                r4_scratch.fails = graph.fails;
                r4_scratch.u_kind = graph.u_kind;
                r4_scratch.reaches_exec = graph.reaches_exec;
                r4_scratch.within = within_scratch;
                sites
            };
            let (b2, l2) = place2.into_parts();
            block = b2;
            loops = l2;
            for &(site, _) in &sites {
                if !matches!(m.values[site.index()].op, Op::Bitcast(_)) && m.values[site.index()].ty == Ty::BOOL {
                    dirty.set(Dirty::MASKS);
                }
            }
            let did = unread_stale_roots(m, sites);
            if !did {
                kept_users = Some(users2);
            } else {
                state.recycle_users_rc(users2);
                may_retrigger = true;
            }
            did
        }
    } else {
        false
    };
    if let Ok(b) = Rc::try_unwrap(block) {
        r4_scratch.blocks = b;
    }
    state.rule4_scratch = Some(r4_scratch);
    state.loops = Some(loops);
    state.sole_entries = Some(sole);
    state.skip_edges = skips_slot;
    state.branch_skips = branch_skips;
    if keep_settled && !stale_rewrote {
        state.note_dirty_core(dirty, false);
    } else {
        state.note_dirty(dirty, false);
    }
    if let Some(u) = kept_users {
        state.put_users(u);
    }
    Rule4Result { rewrote: stale_rewrote || rule4, dirty, may_retrigger }
}

/// A data or descriptor select with distinct arms: Rule 4's candidate.
#[inline(always)]
pub(super) fn rule4_select(v: &Value) -> bool {
    matches!(v.op, Op::Select { yes, no, .. } if yes != no) && (v.ty.is_data() || matches!(v.ty, Ty::Desc(_)))
}
