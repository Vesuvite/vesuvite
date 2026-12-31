//! E: sound cross-branch RO CBV/SRV & descriptor PRE / LCA hoisting and pure scalar LICM.
mod analysis;
#[cfg(test)]
mod tests;

use self::analysis::{
    classify_load, dominates_tail, hoisted_span, lowest_common_dominator, materialize_index, plan_descriptor,
};
pub(super) use self::analysis::CfgCache;
#[allow(unused_imports)]
pub(super) use self::analysis::LoopInfo;
use super::super::contracts::V2Error;
use super::super::ir::{
    DescKind, EffectId, ExecMask, FxMap, MemFlags, MemOp, MemSpace, Module, Op, ResourceProvenance, Ty, ValueId,
};
use super::gvn::{DescVn, desc_vn};
use super::{Consts, Forward, Tree, push, remove, verify};

/// Per-LCA wave-uniform hoisted dword budget (8 dwords, prevents uniform UR file overflow on large shaders).
const SCALAR_MAX_PER_LCA_DWORDS: u32 = 8;
/// Per-block live wave-uniform hoisted dword budget over each hoist's span (12 live dwords, prevents UR overflow).
const SCALAR_MAX_LIVE_DWORDS: u32 = 12;
const _: () = assert!(SCALAR_MAX_PER_LCA_DWORDS <= SCALAR_MAX_LIVE_DWORDS);
/// Wide wave-uniform load threshold (`V(U32, 16)`) requiring `span <= 16` blocks unless `count >= 3`.
const SCALAR_WIDE_DWORDS: u32 = 16;
const SCALAR_WIDE_MAX_SPAN_BLOCKS: usize = 16;
/// Strict lane-varying VGPR hoisted width, span, and per-block live dword budgets.
const BUFFER_MAX_LOAD_DWORDS: u32 = 4;
const BUFFER_MAX_SPAN_BLOCKS: usize = 8;
const BUFFER_MAX_LIVE_DWORDS: u32 = 4;

/// Grouping identity of a load's descriptor operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DescKey {
    CodeConst,
    Prov(DescVn),
    Value(ValueId),
}

/// Grouping identity of an eligible constant-offset RO load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct LoadKey {
    space: MemSpace,
    desc: DescKey,
    constant: i32,
    /// A wave-uniform byte offset dominating the hoist target; the emitter bounds every dynamic-offset buffer read.
    soffset: Option<ValueId>,
    result: Ty,
    dmask: u8,
    flags: MemFlags,
    /// `None` for wave-level `Scalar` loads; `Some(lanes)` for lane-predicated `Buffer`/`CodeConst` loads.
    lanes: Option<ExecMask>,
}

#[derive(Clone, Copy, Debug)]
struct Site {
    block: usize,
    pos: usize,
    mem: ValueId,
    desc: Option<ValueId>,
    lanes: ExecMask,
}

#[derive(Clone, Copy)]
enum LoadProjection {
    Missing,
    Single(ValueId),
    Multi,
}

impl LoadProjection {
    fn record(&mut self, id: ValueId) {
        *self = match *self {
            Self::Missing => Self::Single(id),
            Self::Single(first) if first == id => *self,
            _ => Self::Multi,
        };
    }

    fn eligible(self, m: &Module, result: Ty) -> bool {
        match self {
            Self::Missing => true,
            Self::Single(id) => {
                let val = &m.values[id.index()];
                val.guard.is_none() && val.ty == result
            }
            Self::Multi => false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum DescPlan {
    None,
    Existing(ValueId),
    Hoist(DescVn),
}

struct Candidate {
    key: LoadKey,
    dwords: u32,
    target: usize,
    is_licm: bool,
    loop_header: Option<usize>,
    desc_plan: DescPlan,
    sites: Vec<Site>,
}

/// Persistent per-module hoisting budget across `Optimize` rounds so caps never reset between rounds.
#[derive(Default)]
pub(super) struct Budget {
    scalar_at_lca: Vec<u32>,
    scalar_live: Vec<u32>,
    buffer_live: Vec<u32>,
}

impl Budget {
    pub(super) fn new(blocks: usize) -> Self {
        Self {
            scalar_at_lca: vec![0; blocks],
            scalar_live: vec![0; blocks],
            buffer_live: vec![0; blocks],
        }
    }

    pub(super) fn renumber(&mut self, remap: &[usize]) {
        let n = remap.iter().copied().filter(|&b| b != usize::MAX).max().map_or(0, |m| m + 1);
        let fold = |old: &[u32]| {
            let mut out = vec![0u32; n];
            for (b, &new) in remap.iter().enumerate() {
                if new < n
                    && let Some(&v) = old.get(b)
                {
                    out[new] = out[new].saturating_add(v);
                }
            }
            out
        };
        self.scalar_at_lca = fold(&self.scalar_at_lca);
        self.scalar_live = fold(&self.scalar_live);
        self.buffer_live = fold(&self.buffer_live);
    }
}

/// Runs cross-branch RO CBV/SRV & descriptor PRE / LCA hoisting and pure scalar LICM; returns true when any load was hoisted.
pub(super) fn run_with_state(
    m: &mut Module,
    tree: &Tree,
    facts: &mut verify::Facts,
    budget: &mut Budget,
    state: &mut super::fold::SettleState,
) -> Result<bool, V2Error> {
    let n_vals = m.values.len();
    let n_blocks = m.blocks.len();
    if n_blocks < 2 {
        return Ok(false);
    }
    let hoistable = |op: &Op| {
        matches!(op, Op::Mem(a) if a.op == MemOp::Load && matches!(a.space, MemSpace::Scalar | MemSpace::Buffer | MemSpace::CodeConst))
    };
    if !m.values.iter().any(|v| hoistable(&v.op)) {
        return Ok(false);
    }
    let writes = state.get_writes(m, tree);
    let has_global_write = writes.has_any_global_buffer_write();
    let mut grouped: FxMap<LoadKey, (u32, Vec<Site>)> = FxMap::default();
    for &b in &tree.preorder {
        if !tree.dom.reachable(b) {
            continue;
        }
        for (pos, &id) in m.blocks[b].instructions.iter().enumerate() {
            if let Some((key, dwords)) = classify_load(m, writes, has_global_write, id) {
                let Op::Mem(a) = &m.values[id.index()].op else {
                    continue;
                };
                grouped.entry(key).or_insert_with(|| (dwords, Vec::new())).1.push(Site {
                    block: b,
                    pos,
                    mem: id,
                    desc: a.descriptor,
                    lanes: a.lanes,
                });
            }
        }
    }
    if grouped.is_empty() {
        return Ok(false);
    }
    let mut def_block = vec![usize::MAX; n_vals];
    let mut loaded = vec![LoadProjection::Missing; n_vals];
    let need_descs = grouped.keys().any(|k| matches!(k.desc, DescKey::Prov(_)));
    let mut existing_descs: FxMap<DescVn, Vec<ValueId>> = FxMap::default();
    for &b in &tree.preorder {
        let collect_desc = need_descs && tree.dom.reachable(b);
        for &id in &m.blocks[b].instructions {
            def_block[id.index()] = b;
            let v = &m.values[id.index()];
            match &v.op {
                Op::Loaded(EffectId(e)) => loaded[e.index()].record(id),
                Op::Descriptor(prov) if collect_desc && v.ty == Ty::Desc(DescKind::Buffer) && v.guard.is_none() => {
                    existing_descs.entry(desc_vn(m, None, prov)).or_default().push(id);
                }
                _ => {}
            }
        }
    }
    let cfg = tree.pre_hoist_cfg(m);
    let preds = &cfg.preds;
    let loops = &cfg.loops;
    let cyclic = tree.cyclic(m);
    let mut merged: FxMap<(LoadKey, usize), Candidate> = FxMap::default();
    for (key, (dwords, sites)) in grouped {
        let mut parts: Vec<(Option<usize>, Vec<Site>)> = Vec::new();
        for s in sites {
            if !loaded[s.mem.index()].eligible(m, key.result) {
                continue;
            }
            let inner = loops.inner[s.block];
            match parts.iter_mut().find(|(l, _)| *l == inner) {
                Some((_, list)) => list.push(s),
                None => parts.push((inner, vec![s])),
            }
        }
        for (inner, mut part_sites) in parts {
            if part_sites.iter().all(|s| matches!(loaded[s.mem.index()], LoadProjection::Missing)) {
                continue;
            }
            if part_sites.iter().any(|s| cyclic[s.block] && inner.is_none()) {
                continue;
            }
            part_sites.sort_unstable_by_key(|s| (s.block, s.pos, s.mem));
            let soffset_at = |p: usize| key.soffset.is_none_or(|s| dominates_tail(&tree.dom, &def_block, s, p));
            let mut chosen: Option<(usize, bool, Option<usize>, DescPlan)> = None;
            if key.space == MemSpace::Scalar
                && let Some(mut cur_header) = inner
            {
                while let Some(p) = tree.dom.idom(cur_header) {
                    if !loops.strictly_encloses(loops.inner[p], Some(cur_header)) {
                        break;
                    }
                    if (cyclic[p] && loops.inner[p].is_none()) || !soffset_at(p) {
                        break;
                    }
                    if let Some(dp) = plan_descriptor(m, &tree.dom, &def_block, &existing_descs, p, key.desc, &part_sites) {
                        chosen = Some((p, true, Some(cur_header), dp));
                        match loops.inner[p] {
                            Some(outer_h) => cur_header = outer_h,
                            None => break,
                        }
                    } else {
                        break;
                    }
                }
            }
            if chosen.is_none() && part_sites.len() >= 2 {
                let Some(lca) = part_sites
                    .iter()
                    .try_fold(part_sites[0].block, |a, s| lowest_common_dominator(&tree.dom, a, s.block))
                else {
                    continue;
                };
                if loops.inner[lca] != inner || loops.depth[lca] != inner.map_or(0, |h| loops.depth[h]) {
                    continue;
                }
                if part_sites.iter().any(|s| s.block == lca) {
                    continue;
                }
                if cyclic[lca] && loops.inner[lca].is_none() {
                    continue;
                }
                if key.space != MemSpace::Scalar && !dominates_tail(&tree.dom, &def_block, part_sites[0].lanes.0, lca) {
                    continue;
                }
                if !soffset_at(lca) {
                    continue;
                }
                if let Some(dp) = plan_descriptor(m, &tree.dom, &def_block, &existing_descs, lca, key.desc, &part_sites) {
                    chosen = Some((lca, false, None, dp));
                }
            }
            let Some((target, is_licm, loop_header, desc_plan)) = chosen else {
                continue;
            };
            if !dominates_tail(&tree.dom, &def_block, m.blocks[target].exec.0, target) {
                continue;
            }
            match merged.entry((key, target)) {
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(Candidate {
                        key,
                        dwords,
                        target,
                        is_licm,
                        loop_header,
                        desc_plan,
                        sites: part_sites,
                    });
                }
                std::collections::hash_map::Entry::Occupied(mut slot) => {
                    let c = slot.get_mut();
                    c.is_licm |= is_licm;
                    if let (Some(new_h), Some(old_h)) = (loop_header, c.loop_header) {
                        if loops.bodies[&new_h].len() > loops.bodies[&old_h].len() {
                            c.loop_header = Some(new_h);
                        }
                    } else if loop_header.is_some() {
                        c.loop_header = loop_header;
                    }
                    c.sites.extend(part_sites);
                }
            }
        }
    }
    if merged.is_empty() {
        return Ok(false);
    }
    let mut candidates: Vec<Candidate> = merged.into_values().collect();
    for c in &mut candidates {
        c.sites.sort_unstable_by_key(|s| (s.block, s.pos, s.mem));
    }
    candidates.sort_unstable_by_key(|c| (!c.is_licm, std::cmp::Reverse(c.sites.len()), c.dwords, c.target, c.sites[0].mem));
    if budget.scalar_at_lca.len() < n_blocks {
        budget.scalar_at_lca.resize(n_blocks, 0);
    }
    if budget.scalar_live.len() < n_blocks {
        budget.scalar_live.resize(n_blocks, 0);
    }
    if budget.buffer_live.len() < n_blocks {
        budget.buffer_live.resize(n_blocks, 0);
    }
    let mut accepted = Vec::new();
    let mut span_stamp = vec![0u32; n_blocks];
    let mut span_mark = 0u32;
    let mut span = Vec::new();
    let mut span_work = Vec::new();
    for cand in candidates {
        let scalar = cand.key.space == MemSpace::Scalar;
        let (live, max_live) = if scalar {
            if budget.scalar_at_lca[cand.target] + cand.dwords > SCALAR_MAX_PER_LCA_DWORDS {
                continue;
            }
            (&mut budget.scalar_live, SCALAR_MAX_LIVE_DWORDS)
        } else {
            if cand.dwords > BUFFER_MAX_LOAD_DWORDS {
                continue;
            }
            (&mut budget.buffer_live, BUFFER_MAX_LIVE_DWORDS)
        };
        let max_span = match scalar {
            true if cand.dwords >= SCALAR_WIDE_DWORDS && cand.sites.len() < 3 => SCALAR_WIDE_MAX_SPAN_BLOCKS,
            true => usize::MAX,
            false => BUFFER_MAX_SPAN_BLOCKS,
        };
        let fits = hoisted_span(
            preds,
            &tree.dom,
            cand.target,
            &cand.sites,
            cand.loop_header.and_then(|h| loops.bodies.get(&h)),
            &mut span_stamp,
            &mut span_mark,
            &mut span,
            &mut span_work,
            |b, len| len <= max_span && live[b] + cand.dwords <= max_live,
        );
        if !fits {
            continue;
        }
        for &b in &span {
            live[b] += cand.dwords;
        }
        if scalar {
            budget.scalar_at_lca[cand.target] += cand.dwords;
        }
        accepted.push(cand);
    }
    if accepted.is_empty() {
        return Ok(false);
    }
    // Witness wave-level scalar hoists in `verify::Facts` before mutating the module.
    for cand in &accepted {
        if cand.key.space == MemSpace::Scalar {
            let from: Vec<(usize, usize)> = cand
                .sites
                .iter()
                .map(|s| (s.block, m.values[s.mem.index()].offset))
                .collect();
            facts.hoist_read(&tree.dom, cand.target, from[0].1, &from)?;
        }
    }
    let mut consts = Consts::of(m);
    let mut fwd = Forward::new(n_vals);
    let mut dead = vec![false; n_vals];
    let mut hoisted_descs: FxMap<(usize, DescVn), ValueId> = FxMap::default();
    let mut lca_descs: FxMap<usize, Vec<ValueId>> = FxMap::default();
    let mut lca_mems: FxMap<usize, Vec<(ValueId, ValueId)>> = FxMap::default();
    for cand in accepted {
        let target = cand.target;
        let hoist_offset = m.values[cand.sites[0].mem.index()].offset;
        let hoist_desc = match cand.desc_plan {
            DescPlan::None => None,
            DescPlan::Existing(d) => Some(d),
            DescPlan::Hoist(dvn) => {
                let id = match hoisted_descs.get(&(target, dvn)).copied() {
                    Some(existing) => existing,
                    None => {
                        let prov = match dvn {
                            DescVn::Root { slot, kind } => ResourceProvenance::Root { slot, kind },
                            DescVn::Table { slot, kind, bounds, index } => ResourceProvenance::Table {
                                slot,
                                index: materialize_index(m, &mut consts, index),
                                kind,
                                bounds,
                            },
                            DescVn::Heap { kind, index } => ResourceProvenance::Heap {
                                index: materialize_index(m, &mut consts, index),
                                kind,
                            },
                            DescVn::Immediate(_) => unreachable!(),
                        };
                        let d_new = push(m, hoist_offset, Ty::Desc(DescKind::Buffer), Op::Descriptor(prov));
                        hoisted_descs.insert((target, dvn), d_new);
                        lca_descs.entry(target).or_default().push(d_new);
                        d_new
                    }
                };
                Some(id)
            }
        };
        let mut access = match &m.values[cand.sites[0].mem.index()].op {
            Op::Mem(a) => (**a).clone(),
            _ => unreachable!(),
        };
        for s in &cand.sites[1..] {
            if let Op::Mem(a) = &m.values[s.mem.index()].op {
                access.flags.weaken(a.flags);
            }
        }
        access.after = EffectId(ValueId(0));
        access.descriptor = hoist_desc;
        access.lanes = if cand.key.space == MemSpace::Scalar {
            m.blocks[target].exec
        } else {
            cand.sites[0].lanes
        };
        let hoist_mem = push(m, hoist_offset, Ty::Effect, Op::Mem(Box::new(access)));
        let hoist_loaded = push(m, hoist_offset, cand.key.result, Op::Loaded(EffectId(hoist_mem)));
        lca_mems.entry(target).or_default().push((hoist_mem, hoist_loaded));
        for s in &cand.sites {
            if let LoadProjection::Single(orig_loaded) = loaded[s.mem.index()] {
                fwd.set_strict(orig_loaded, hoist_loaded);
                dead[orig_loaded.index()] = true;
            }
            let after = match &m.values[s.mem.index()].op {
                Op::Mem(a) => a.after.0,
                _ => unreachable!(),
            };
            fwd.set_strict(s.mem, after);
            dead[s.mem.index()] = true;
            if let (Some(hd), Some(orig_d)) = (hoist_desc, s.desc)
                && orig_d != hd
                && def_block[orig_d.index()] != target
                && tree.dom.dominates(target, def_block[orig_d.index()])
            {
                fwd.set(orig_d, hd);
            }
        }
    }
    dead.resize(m.values.len(), false);
    fwd.apply(m);
    let mut targets: Vec<usize> = lca_mems.keys().copied().collect();
    targets.sort_unstable();
    let mut rewire: Vec<Option<(ValueId, ValueId)>> = vec![None; n_blocks];
    let mut any_rewire = false;
    for target in targets {
        let Some(old_tail) = m.blocks[target]
            .instructions
            .iter()
            .rev()
            .copied()
            .find(|&id| !dead[id.index()] && m.values[id.index()].ty == Ty::Effect)
        else {
            continue;
        };
        if let Some(descs) = lca_descs.remove(&target) {
            m.blocks[target].instructions.extend(descs);
        }
        let mut cur_tail = old_tail;
        for (hoist_mem, hoist_loaded) in lca_mems.remove(&target).unwrap_or_default() {
            if let Op::Mem(a) = &mut m.values[hoist_mem.index()].op {
                a.after = EffectId(cur_tail);
            }
            m.blocks[target].instructions.push(hoist_mem);
            m.blocks[target].instructions.push(hoist_loaded);
            cur_tail = hoist_mem;
        }
        rewire[target] = Some((old_tail, cur_tail));
        any_rewire = true;
    }
    if any_rewire {
        for b in 0..n_blocks {
            for k in 0..m.blocks[b].instructions.len() {
                let id = m.blocks[b].instructions[k];
                let v = &mut m.values[id.index()];
                let ty = v.ty;
                match &mut v.op {
                    Op::Phi(arms) if ty == Ty::Effect => {
                        for (edge, arg) in arms {
                            if let Some((old_tail, cur_tail)) = rewire.get(edge.from.0).copied().flatten()
                                && *arg == old_tail
                            {
                                *arg = cur_tail;
                            }
                        }
                    }
                    Op::Phi(_) | Op::DescriptorPhi(_) => {}
                    _ => break,
                }
            }
        }
    }
    consts.place(m);
    remove(m, &dead)?;
    Ok(true)
}

#[cfg(test)]
mod projection_tests {
    use super::*;
    use crate::v2::cfg::{BlockId, StructuredNode};
    use crate::v2::ir::{Address, Input, Width};
    use crate::v2::opt::fold::SettleState;
    use crate::v2::opt::testkit::access;
    use crate::v2::wave::build::{Build, cmp_lt, lds_store};

    #[test]
    fn hoist_requires_unguarded_projections_with_unique_definitions_and_matching_types() {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        b.m.lds_bytes = 128;
        let exec = b.m.blocks[0].exec;
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let cond = b.value(0, Ty::BOOL, cmp_lt(zero, user));
        let (yes, no, merge) = (b.block(), b.block(), b.block());
        b.branch(0, cond, yes, no);
        let [yes_free, no_free] = [yes, no].map(|block| {
            b.effect_phi(block);
            let [guarded, free] = [4, 8].map(|constant| {
                let mem = b.effect(block, |after| {
                    let mut a = access(MemOp::Load, MemSpace::CodeConst, after.0, exec.0);
                    a.address = Address::Offset { index: None, offset: None, soffset: None, constant };
                    a.result = Some(Ty::U32);
                    Op::Mem(Box::new(a))
                });
                b.value(block, Ty::U32, Op::Loaded(EffectId(mem)))
            });
            if block == yes {
                b.m.values[guarded.index()].guard = Some(exec);
            }
            b.effect(block, |after| lds_store(after, zero, guarded));
            b.effect(block, |after| lds_store(after, zero, free));
            b.jump(block, merge);
            free
        });
        b.effect_phi(merge);
        b.close_effect_phis();
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(yes))],
                no: vec![StructuredNode::Block(BlockId(no))],
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.m.verify().unwrap();

        let mut projection = LoadProjection::Missing;
        projection.record(yes_free);
        projection.record(yes_free);
        assert!(projection.eligible(&b.m, Ty::U32));
        assert!(!projection.eligible(&b.m, Ty::F32));
        projection.record(no_free);
        projection.record(yes_free);
        assert!(!projection.eligible(&b.m, Ty::U32));

        let tree = Tree::of(&b.m);
        let mut facts = verify::Facts::of(&b.m);
        let mut budget = Budget::new(b.m.blocks.len());
        assert!(run_with_state(&mut b.m, &tree, &mut facts, &mut budget, &mut SettleState::new()).unwrap());
        b.m.verify().unwrap();

        for (block, want) in [(0, 8), (yes, 4), (no, 4)] {
            let offsets: Vec<_> = b.m.blocks[block]
                .instructions
                .iter()
                .filter_map(|id| match &b.m.values[id.index()].op {
                    Op::Mem(a) if a.op == MemOp::Load => match a.address {
                        Address::Offset { constant, .. } => Some(constant),
                        _ => panic!("expected a constant-offset load"),
                    },
                    _ => None,
                })
                .collect();
            assert_eq!(offsets, [want]);
        }
    }
}
