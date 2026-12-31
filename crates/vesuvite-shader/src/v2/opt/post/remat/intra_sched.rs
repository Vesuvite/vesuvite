use super::effect_chain::{
    EffectChain, MAX_LOAD_CONSUMERS, MemDomain, blocks_domain, classify_clobber, is_load_proj,
    module_read_only_buffers, module_read_only_images, sinkable_load_domain,
};
use super::load_remat::dead_mem_lanes;
use super::pressure::{PressureState, for_each_term_use};
use super::{
    LocalUsers, PinnedSet, RematConfig, block_insert_after_header, is_demote_or_kill,
    is_pure_movable,
};
use crate::v2::host::HostModule;
use crate::v2::ir::{EffectId, FxMap, FxSet, HostOp, Op, Ty, ValueId};

#[derive(Default)]
struct LoadSinkScratch {
    consumer_cone: Vec<ValueId>,
    out_set: FxSet<ValueId>,
    c_wl: Vec<ValueId>,
    addr_cone: Vec<ValueId>,
    addr_set: FxSet<ValueId>,
    cone_op_uses: FxMap<ValueId, u32>,
    a_wl: Vec<ValueId>,
    bundle_set: FxSet<ValueId>,
}

fn init_block_maps(
    host: &HostModule,
    b: usize,
    pressure: &PressureState,
    pos: &mut [u32],
    users_in_b: &mut LocalUsers,
    live_out_stamp: &mut [u32],
    live_out_mark: u32,
) {
    for (idx, &id) in host.module.blocks[b].instructions.iter().enumerate() {
        pos[id.index()] = idx as u32;
        if pressure.is_live_out_to_succ(&host.module, b, id)
            || pressure.used_by_term_or_phi_out[id.index()]
        {
            live_out_stamp[id.index()] = live_out_mark;
        }
    }
    for_each_term_use(&host.module.blocks[b].terminator, |u| {
        live_out_stamp[u.index()] = live_out_mark;
    });
    users_in_b.rebuild(host, b, &pressure.inputs);
}

pub(super) fn run(
    host: &mut HostModule,
    pinned: &PinnedSet,
    pressure: &PressureState,
    cfg: &RematConfig,
) -> bool {
    if pressure.hot_blocks.is_empty() {
        return false;
    }
    let effect_chain = EffectChain::new(&host.module);
    let ro_buffers = module_read_only_buffers(host);
    let ro_images = module_read_only_images(host);
    let mut loaded_of_mem: FxMap<ValueId, ValueId> = FxMap::default();
    let mut leader_load_effects: FxSet<ValueId> = FxSet::default();
    for (i, v) in host.module.values.iter().enumerate() {
        let id = ValueId(i as u32);
        if let Op::Loaded(EffectId(mem_id)) = v.op
            && loaded_of_mem.insert(mem_id, id).is_some()
        {
            leader_load_effects.insert(mem_id);
        }
        if let Op::Host(HostOp::LeaderBroadcastLoad { after, .. }) = v.op {
            leader_load_effects.insert(after.0);
        }
    }

    let n_vals = host.module.values.len();
    let paired = !host.half_origin.is_empty() && !host.lowering_meta.single_owner_values;
    let mut pos = vec![u32::MAX; n_vals];
    let mut max_use_anchor = vec![0u32; n_vals];
    let mut live_out_stamp = vec![0u32; n_vals];
    let mut live_out_mark = 0u32;
    let mut users_in_b = LocalUsers::new(n_vals);
    let mut load_scratch = LoadSinkScratch::default();
    let mut load_rewritten = false;

    for &b in &pressure.hot_blocks {
        if pinned.is_block(b) {
            continue;
        }
        if pressure.peak_total[b] <= cfg.target_total_dwords
            && pressure.peak_varying[b] <= cfg.target_varying_dwords
        {
            continue;
        }
        let header_end = block_insert_after_header(&host.module, b);
        let len = host.module.blocks[b].instructions.len();
        if len <= header_end + 2 {
            continue;
        }

        live_out_mark = live_out_mark.wrapping_add(1);
        if live_out_mark == 0 {
            live_out_stamp.fill(0);
            live_out_mark = 1;
        }
        init_block_maps(
            host,
            b,
            pressure,
            &mut pos,
            &mut users_in_b,
            &mut live_out_stamp,
            live_out_mark,
        );

        let moved_pure = sink_intra_pure(
            host,
            b,
            header_end,
            pinned,
            pressure,
            &users_in_b,
            &live_out_stamp,
            live_out_mark,
            &mut pos,
            &mut max_use_anchor,
        );
        if moved_pure {
            users_in_b.rebuild(host, b, &pressure.inputs);
        }

        let max_iters =
            if pressure.peak_total[b] > 128 || pressure.peak_varying[b] > 112 { 2 } else { 1 };
        for iter in 0..max_iters {
            let Some(ec) = effect_chain.as_ref() else {
                break;
            };
            let moved_load = sink_intra_loads(
                host,
                b,
                header_end,
                pinned,
                pressure,
                cfg,
                ro_buffers,
                ro_images,
                paired,
                &loaded_of_mem,
                &leader_load_effects,
                &users_in_b,
                &live_out_stamp,
                live_out_mark,
                &mut pos,
                &mut load_scratch,
                ec,
            );
            if !moved_load {
                break;
            }
            load_rewritten = true;
            users_in_b.rebuild(host, b, &pressure.inputs);
            let moved_pure_after = sink_intra_pure(
                host,
                b,
                header_end,
                pinned,
                pressure,
                &users_in_b,
                &live_out_stamp,
                live_out_mark,
                &mut pos,
                &mut max_use_anchor,
            );
            if iter + 1 < max_iters && moved_pure_after {
                users_in_b.rebuild(host, b, &pressure.inputs);
            }
        }

        for &id in &host.module.blocks[b].instructions {
            pos[id.index()] = u32::MAX;
        }
    }

    load_rewritten
}

#[allow(clippy::too_many_arguments)]
fn sink_intra_loads(
    host: &mut HostModule,
    b: usize,
    header_end: usize,
    pinned: &PinnedSet,
    pressure: &PressureState,
    cfg: &RematConfig,
    ro_buffers: bool,
    ro_images: bool,
    paired: bool,
    loaded_of_mem: &FxMap<ValueId, ValueId>,
    leader_load_effects: &FxSet<ValueId>,
    users_in_b: &LocalUsers,
    live_out_stamp: &[u32],
    live_out_mark: u32,
    pos: &mut [u32],
    scratch: &mut LoadSinkScratch,
    effect_chain: &EffectChain,
) -> bool {
    let is_live_out = |v: ValueId| live_out_stamp[v.index()] == live_out_mark;
    let block_len = host.module.blocks[b].instructions.len();
    if !host.module.blocks[b].instructions[..header_end]
        .iter()
        .any(|&id| host.module.values[id.index()].ty == Ty::Effect)
    {
        return false;
    }

    let mut moved = vec![false; block_len];
    let mut anchor: Vec<u32> = (0..block_len as u32).collect();
    let mut has_pending_before = vec![false; block_len + 1];
    let mut pending_before: FxMap<usize, Vec<Vec<ValueId>>> = FxMap::default();
    let mut next_imm_blk = block_len;
    let mut next_dev_blk = block_len;
    let mut next_lds_blk = block_len;
    let mut changed = false;

    let LoadSinkScratch {
        consumer_cone,
        out_set,
        c_wl,
        addr_cone,
        addr_set,
        cone_op_uses,
        a_wl,
        bundle_set,
    } = scratch;

    for eff_pos in (header_end..block_len).rev() {
        let eff_id = host.module.blocks[b].instructions[eff_pos];
        let ei = eff_id.index();

        let mut try_sink = || {
            if moved[eff_pos]
                || has_pending_before[eff_pos]
                || pinned.is_value(eff_id)
                || leader_load_effects.contains(&eff_id)
            {
                return;
            }
            let domain = match &host.module.values[ei].op {
                Op::Mem(a) => match sinkable_load_domain(host, eff_id, a, ro_buffers, ro_images) {
                    Some(d) if d != MemDomain::Other => d,
                    _ => return,
                },
                _ => return,
            };
            let Some(&loaded_id) = loaded_of_mem.get(&eff_id) else {
                return;
            };
            let li = loaded_id.index();
            if pinned.is_value(loaded_id) || pos[li] == u32::MAX {
                return;
            }
            let loaded_pos = pos[li] as usize;
            if moved[loaded_pos] || has_pending_before[loaded_pos] {
                return;
            }

            consumer_cone.clear();
            out_set.clear();
            c_wl.clear();
            out_set.insert(loaded_id);
            c_wl.push(loaded_id);
            while let Some(cur) = c_wl.pop() {
                users_in_b.for_each(cur, |u| {
                    if out_set.contains(&u) || consumer_cone.len() >= MAX_LOAD_CONSUMERS {
                        return;
                    }
                    let upos = pos[u.index()] as usize;
                    if moved[upos] || has_pending_before[upos] {
                        return;
                    }
                    if is_load_proj(&host.module, &host.module.values[u.index()].op, out_set, true, |c| {
                        pos[c.index()] == u32::MAX
                            || ((pos[c.index()] as usize) < eff_pos && !moved[pos[c.index()] as usize])
                    }) && is_pure_movable(host, pinned, u)
                    {
                        consumer_cone.push(u);
                        out_set.insert(u);
                        c_wl.push(u);
                    }
                });
            }

            let mut first_use = block_len;
            let mut has_any_use = false;
            for &x in out_set.iter() {
                if is_live_out(x) {
                    has_any_use = true;
                }
                users_in_b.for_each(x, |usr| {
                    if !out_set.contains(&usr) {
                        has_any_use = true;
                        first_use = first_use.min(anchor[pos[usr.index()] as usize] as usize);
                    }
                });
            }
            let clobber_pos = match domain {
                MemDomain::Immutable => next_imm_blk,
                MemDomain::Device => next_dev_blk,
                MemDomain::Lds => next_lds_blk,
                MemDomain::Other => return,
            };
            first_use = first_use.min(clobber_pos);
            if !has_any_use || first_use <= eff_pos + 1 || loaded_pos >= first_use {
                return;
            }

            consumer_cone.retain(|&c| (pos[c.index()] as usize) < first_use);
            out_set.clear();
            out_set.insert(loaded_id);
            for &c in consumer_cone.iter() {
                out_set.insert(c);
            }
            if first_use - eff_pos <= 2 + consumer_cone.len() {
                return;
            }

            addr_cone.clear();
            addr_set.clear();
            cone_op_uses.clear();
            a_wl.clear();
            let paired_eff = paired && !host.is_lowered_serial_effect(eff_id);
            let dead_lanes = dead_mem_lanes(host, eff_id);
            let mut skipped_lanes = false;

            host.module.values[ei].op.for_each_operand(|u| {
                if host.module.values[u.index()].ty == Ty::Effect {
                    return;
                }
                if dead_lanes == Some(u) && !std::mem::replace(&mut skipped_lanes, true) {
                    return;
                }
                *cone_op_uses.entry(u).or_insert(0) += 1;
                a_wl.push(u);
                if paired_eff {
                    let hi = host.high_of(u);
                    if hi != u {
                        *cone_op_uses.entry(hi).or_insert(0) += 1;
                    }
                }
            });

            for &c in consumer_cone.iter() {
                host.module.values[c.index()].op.for_each_operand(|u| {
                    if !out_set.contains(&u) {
                        *cone_op_uses.entry(u).or_insert(0) += 1;
                        a_wl.push(u);
                    }
                });
            }

            while addr_cone.len() < cfg.max_cone_nodes
                && let Some(u) = a_wl.pop()
            {
                let ui = u.index();
                if addr_set.contains(&u) || pos[ui] == u32::MAX {
                    continue;
                }
                let upos = pos[ui] as usize;
                if upos >= eff_pos || moved[upos] || has_pending_before[upos] {
                    continue;
                }
                if is_live_out(u) || !is_pure_movable(host, pinned, u) {
                    continue;
                }
                if cone_op_uses.get(&u).copied().unwrap_or(0) != pressure.use_count[ui] {
                    continue;
                }
                addr_cone.push(u);
                addr_set.insert(u);
                host.module.values[ui].op.for_each_operand(|w| {
                    *cone_op_uses.entry(w).or_insert(0) += 1;
                    a_wl.push(w);
                });
            }

            addr_cone.sort_unstable_by_key(|x| pos[x.index()]);
            consumer_cone.sort_unstable_by_key(|x| pos[x.index()]);
            let mut bundle: Vec<ValueId> =
                Vec::with_capacity(addr_cone.len() + 2 + consumer_cone.len());
            bundle.extend(addr_cone.iter().copied());
            bundle.push(eff_id);
            bundle.push(loaded_id);
            bundle.extend(consumer_cone.iter().copied());
            bundle_set.clear();
            bundle_set.extend(bundle.iter().copied());

            let mut bundle_out_dw = 0u32;
            for &x in out_set.iter() {
                let used_outside = is_live_out(x)
                    || users_in_b.any(x, |u| !bundle_set.contains(&u));
                if used_outside {
                    bundle_out_dw = bundle_out_dw.saturating_add(pressure.dwords[x.index()]);
                }
            }

            let mut dying_addr_dw = 0u32;
            for &w in cone_op_uses.keys() {
                if addr_set.contains(&w) {
                    continue;
                }
                let dw = pressure.dwords[w.index()];
                if dw == 0 {
                    continue;
                }
                let live_after = is_live_out(w)
                    || users_in_b.any(w, |usr| {
                        !bundle_set.contains(&usr)
                            && (anchor[pos[usr.index()] as usize] as usize) >= first_use
                    });
                if !live_after {
                    dying_addr_dw = dying_addr_dw.saturating_add(dw);
                }
            }
            let ok = bundle_out_dw > 0
                && if first_use == block_len {
                    dying_addr_dw < bundle_out_dw
                } else {
                    dying_addr_dw <= bundle_out_dw
                };
            if !ok {
                return;
            }

            for &x in &bundle {
                let xp = pos[x.index()] as usize;
                moved[xp] = true;
                anchor[xp] = first_use as u32;
            }
            has_pending_before[first_use] = true;
            pending_before.entry(first_use).or_default().push(bundle);
            changed = true;
        };
        try_sink();

        let c = classify_clobber(&host.module.values[ei].op);
        if c.demote || c.barrier {
            next_imm_blk = eff_pos;
            next_dev_blk = eff_pos;
            next_lds_blk = eff_pos;
        } else {
            if blocks_domain(c, MemDomain::Device) {
                next_dev_blk = eff_pos;
            }
            if blocks_domain(c, MemDomain::Lds) {
                next_lds_blk = eff_pos;
            }
        }
    }

    if !changed {
        return false;
    }

    let old_tail_eff = host.module.blocks[b]
        .instructions
        .iter()
        .rev()
        .copied()
        .find(|&id| host.module.values[id.index()].ty == Ty::Effect);

    let mut rebuilt = Vec::with_capacity(block_len);
    rebuilt.extend_from_slice(&host.module.blocks[b].instructions[..header_end]);
    for a in header_end..=block_len {
        if has_pending_before[a]
            && let Some(bundles) = pending_before.remove(&a)
        {
            for bundle in bundles.into_iter().rev() {
                rebuilt.extend(bundle);
            }
        }
        if a < block_len && !moved[a] {
            rebuilt.push(host.module.blocks[b].instructions[a]);
        }
    }
    debug_assert_eq!(rebuilt.len(), block_len);
    debug_assert!(pending_before.is_empty());
    for (k, &kid) in rebuilt.iter().enumerate() {
        pos[kid.index()] = k as u32;
    }
    host.module.blocks[b].instructions = rebuilt;
    effect_chain.repair_block_effect_chain(&mut host.module, b, old_tail_eff);
    true
}

#[allow(clippy::too_many_arguments)]
fn sink_intra_pure(
    host: &mut HostModule,
    b: usize,
    header_end: usize,
    pinned: &PinnedSet,
    pressure: &PressureState,
    users_in_b: &LocalUsers,
    live_out_stamp: &[u32],
    live_out_mark: u32,
    pos: &mut [u32],
    max_use_anchor: &mut [u32],
) -> bool {
    let is_live_out = |v: ValueId| live_out_stamp[v.index()] == live_out_mark;
    let len = host.module.blocks[b].instructions.len();
    if len <= header_end + 1 {
        return false;
    }
    let mut anchor: Vec<u32> = (0..len as u32).collect();
    let mut first_child = vec![u32::MAX; len + 1];
    let mut next_sibling = vec![u32::MAX; len];
    let mut next_demote = len;
    let mut seen_ops: Vec<ValueId> = Vec::new();
    let mut changed = false;

    for i in (header_end..len).rev() {
        let id = host.module.blocks[b].instructions[i];
        let ii = id.index();
        let dw = pressure.dwords[ii];
        let mut target_anchor = i;

        if dw > 0 && is_pure_movable(host, pinned, id) {
            let mut first_use = len;
            let mut has_use = is_live_out(id);
            users_in_b.for_each(id, |usr| {
                has_use = true;
                first_use = first_use.min(anchor[pos[usr.index()] as usize] as usize);
            });
            first_use = first_use.min(next_demote);
            if has_use && first_use > i + 1 {
                seen_ops.clear();
                let mut dying_dw = 0u32;
                host.module.values[ii].op.for_each_operand(|w| {
                    if seen_ops.contains(&w) {
                        return;
                    }
                    seen_ops.push(w);
                    let w_dw = pressure.dwords[w.index()];
                    if w_dw == 0 {
                        return;
                    }
                    let live_after = is_live_out(w)
                        || (max_use_anchor[w.index()] as usize) > first_use;
                    if !live_after {
                        dying_dw = dying_dw.saturating_add(w_dw);
                    }
                });

                let ok = if first_use == len { dying_dw < dw } else { dying_dw <= dw };
                if ok {
                    target_anchor = first_use;
                    anchor[i] = first_use as u32;
                    next_sibling[i] = first_child[first_use];
                    first_child[first_use] = i as u32;
                    changed = true;
                }
            }
        }

        let v = &host.module.values[ii];
        if is_demote_or_kill(&v.op) {
            next_demote = i;
        }
        let use_mark = (target_anchor + 1) as u32;
        for &w in pressure.inputs.row(id) {
            let slot = &mut max_use_anchor[w.index()];
            if use_mark > *slot {
                *slot = use_mark;
            }
        }
    }

    for &id in &host.module.blocks[b].instructions[header_end..] {
        for &w in pressure.inputs.row(id) {
            max_use_anchor[w.index()] = 0;
        }
    }

    if changed {
        let orig = &host.module.blocks[b].instructions;
        let mut rebuilt = Vec::with_capacity(len);
        rebuilt.extend_from_slice(&orig[..header_end]);
        for a in header_end..=len {
            let mut c = first_child[a];
            while c != u32::MAX {
                rebuilt.push(orig[c as usize]);
                c = next_sibling[c as usize];
            }
            if a < len && anchor[a] as usize == a {
                rebuilt.push(orig[a]);
            }
        }
        debug_assert_eq!(rebuilt.len(), len);
        for (k, &kid) in rebuilt.iter().enumerate() {
            pos[kid.index()] = k as u32;
        }
        host.module.blocks[b].instructions = rebuilt;
    }
    changed
}
