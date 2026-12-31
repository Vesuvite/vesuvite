use super::super::PostCtx;
use super::super::simplify::{AlgFold, algebraic_fold, invert_single_use_not_cmps};
use super::phi_cse::{PhiCseScratch, fold_block_phis};
use super::pressure::{CfgInfo, OpCost, PressureBudget, PressureModel, SpanScratch, classify_op_cost};
use super::{PinnedSet, PureKey, SmallIds, mark_dead_pure_ops, pure_key};
use crate::v2::cfg::Dominance;
use crate::v2::contracts::V2Error;
use crate::v2::host::{DescFlags, DescRepr, HostModule, PostRemap, RelaxedView, SliceOwner};
use crate::v2::ir::{
    Address, Args, EffectId, FxMap, HostOp, IntOp, MemAccess, MemFlags, MemOp, MemSpace, Module, Op, Ty, UseSite,
    ValueId, ViewKey,
};
use crate::v2::opt::post::mem_ssa::{
    Clobber, MemDomain, MemVersion, Versions, classify_clobber, compute_joins, load_domain, module_read_only_buffers,
};
use crate::v2::opt::post::{desc_meta, desc_meta_compatible, guest_owned, owner, owner_compatible};
use crate::v2::opt::remove_mapped;
use std::collections::hash_map::Entry;
use std::hash::Hash;

/// Values by key, each holding in the blocks its own dominates; the walk visits blocks in dominator-tree preorder, so one
/// whose block does not dominate the current block never holds again.
struct ScopedMap<K, V> {
    map: FxMap<K, u32>,
    /// Each value, its block, and the entry it shadows (`NO_ENTRY` for none).
    entries: Vec<(V, usize, u32)>,
}

const NO_ENTRY: u32 = u32::MAX;

impl<K: Eq + Hash, V: Copy> ScopedMap<K, V> {
    fn new() -> Self {
        Self { map: FxMap::default(), entries: Vec::new() }
    }

    fn lookup_and_update(
        &mut self,
        k: K,
        (dom, block): (&Dominance, usize),
        can_insert: bool,
        on_hit: impl FnOnce(V) -> Option<V>,
        on_miss: impl FnOnce() -> Option<V>,
    ) {
        let slot = self.map.entry(k);
        let mut at = match &slot {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(_) => NO_ENTRY,
        };
        while at != NO_ENTRY && !dom.dominates(self.entries[at as usize].1, block) {
            at = self.entries[at as usize].2;
        }
        let new = match at {
            NO_ENTRY if can_insert => on_miss(),
            NO_ENTRY => None,
            _ => on_hit(self.entries[at as usize].0),
        };
        if let Some(v) = new {
            self.entries.push((v, block, at));
            at = self.entries.len() as u32 - 1;
        }
        match slot {
            Entry::Occupied(mut e) => *e.get_mut() = at,
            Entry::Vacant(e) if at != NO_ENTRY => {
                e.insert(at);
            }
            Entry::Vacant(_) => {}
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum LoadAddr {
    None,
    Offset {
        index: Option<ValueId>,
        offset: Option<ValueId>,
        soffset: Option<ValueId>,
        constant: i32,
    },
    BufferSlot {
        slot: ValueId,
        byte: ValueId,
    },
    Pointer {
        address: ValueId,
        offset: Option<ValueId>,
        constant: i32,
    },
    Lds {
        address: ValueId,
        offsets: [u16; 2],
    },
    Image {
        coords: SmallIds,
        offset: Option<ValueId>,
        bias: Option<ValueId>,
        compare: Option<ValueId>,
        lod: Option<ValueId>,
        gradients: SmallIds,
    },
    Ray(SmallIds),
}

fn resolve_addr(addr: &Address, res: &impl Fn(ValueId) -> ValueId) -> LoadAddr {
    match addr {
        Address::None => LoadAddr::None,
        Address::Offset { index, offset, soffset, constant } => LoadAddr::Offset {
            index: index.map(res),
            offset: offset.map(res),
            soffset: soffset.map(res),
            constant: *constant,
        },
        Address::BufferSlot { slot, byte } => LoadAddr::BufferSlot { slot: res(*slot), byte: res(*byte) },
        Address::Pointer { address, offset, constant } => LoadAddr::Pointer {
            address: res(*address),
            offset: offset.map(res),
            constant: *constant,
        },
        Address::Lds { address, offsets } => LoadAddr::Lds { address: res(*address), offsets: *offsets },
        Address::Image { coords, offset, bias, compare, lod, gradients } => LoadAddr::Image {
            coords: SmallIds::from_mapped(coords, res),
            offset: offset.map(res),
            bias: bias.map(res),
            compare: compare.map(res),
            lod: lod.map(res),
            gradients: SmallIds::from_mapped(gradients, res),
        },
        Address::Ray(parts) => LoadAddr::Ray(SmallIds::from_mapped(parts, res)),
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LoadKey {
    domain: MemDomain,
    mem_version: MemVersion,
    barrier_version: MemVersion,
    space: MemSpace,
    op: MemOp,
    descriptor: Option<ValueId>,
    sampler: Option<ValueId>,
    address: LoadAddr,
    data: Args,
    format: Option<u8>,
    result: Option<Ty>,
    dmask: u8,
    flags: MemFlags,
    lanes: ValueId,
    mem_guard: Option<ValueId>,
    val_guard: Option<ValueId>,
    projection: ProjectionKey,
    view: Option<ViewKey>,
    owner: SliceOwner,
    already_guarded: bool,
    relaxed_view: Option<RelaxedView>,
    paired_highs: SmallIds,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ProjectionKey {
    guard: Option<ValueId>,
    desc: (Option<DescRepr>, DescFlags),
}

impl ProjectionKey {
    fn of(host: &HostModule, loaded: Option<ValueId>, resolved: &[ValueId]) -> Self {
        let Some(id) = loaded else {
            return Self { guard: None, desc: (None, DescFlags::NONE) };
        };
        Self {
            guard: host.module.values[id.index()].guard.map(|g| resolve(resolved, g.0)),
            desc: desc_meta(host, id),
        }
    }
}

type PureEntryKey = (PureKey, Ty, SliceOwner, Option<ValueId>, Option<DescRepr>, DescFlags);

#[inline]
fn resolve(resolved: &[ValueId], mut v: ValueId) -> ValueId {
    loop {
        let next = resolved[v.index()];
        if next == v {
            return v;
        }
        v = next;
    }
}

fn const_u32(m: &Module, v: ValueId) -> Option<u32> {
    let val = &m.values[v.index()];
    if val.ty == Ty::U32
        && val.guard.is_none()
        && let Op::Bits(k) = val.op
    {
        Some(k as u32)
    } else {
        None
    }
}

#[derive(Clone, Default)]
enum LoadedUsers {
    #[default]
    None,
    One(ValueId),
    Many(Vec<ValueId>),
}

impl LoadedUsers {
    fn push(&mut self, id: ValueId) {
        match self {
            Self::None => *self = Self::One(id),
            Self::One(first) => *self = Self::Many(vec![*first, id]),
            Self::Many(list) => list.push(id),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[ValueId] {
        match self {
            Self::None => &[],
            Self::One(id) => std::slice::from_ref(id),
            Self::Many(list) => list.as_slice(),
        }
    }
}

#[inline]
fn def_pos_of(def_pos: &[(u32, u32)], id: ValueId) -> Option<(usize, usize)> {
    let (b, p) = def_pos[id.index()];
    (b != u32::MAX).then_some((b as usize, p as usize))
}

#[allow(clippy::too_many_arguments)]
fn build_load_key(
    host: &HostModule,
    id: ValueId,
    a: &MemAccess,
    domain: MemDomain,
    versions: &Versions,
    paired: bool,
    resolved: &[ValueId],
    projection: ProjectionKey,
    paired_buf: &mut Vec<ValueId>,
) -> LoadKey {
    let res = |u: ValueId| resolve(resolved, u);
    let mut data = a.data;
    for d in data.as_mut_slice() {
        *d = res(*d);
    }
    let val_guard = host.module.values[id.index()].guard.map(|g| res(g.0));
    paired_buf.clear();
    if paired && !host.lowering_meta.single_owner_values && !host.is_lowered_serial_effect(id) {
        let mut skipped_after = false;
        host.module.values[id.index()].op.for_each_operand(|u| {
            if !std::mem::replace(&mut skipped_after, true) {
                return;
            }
            paired_buf.push(res(host.high_of(u)));
        });
        if let Some(g) = host.module.values[id.index()].guard {
            paired_buf.push(res(host.high_of(g.0)));
        }
    }
    let barrier_version = if domain == MemDomain::Immutable { MemVersion::Entry } else { versions.barrier };
    let plan = host.mem_meta.mem_plan.get(&id).copied().unwrap_or_default();
    LoadKey {
        domain,
        mem_version: versions.get(domain),
        barrier_version,
        space: a.space,
        op: a.op,
        descriptor: a.descriptor.map(res),
        sampler: a.sampler.map(res),
        address: resolve_addr(&a.address, &res),
        data,
        format: a.format,
        result: a.result,
        dmask: a.dmask,
        flags: a.flags.identity(),
        lanes: res(a.lanes.0),
        mem_guard: a.guard.map(res),
        val_guard,
        projection,
        view: a.view,
        owner: owner(host, id),
        already_guarded: plan.already_guarded,
        relaxed_view: plan.relaxed_view,
        paired_highs: SmallIds::from_slice(paired_buf),
    }
}

struct CseState<'a> {
    host: &'a mut HostModule,
    dom: &'a Dominance,
    cfg: &'a CfgInfo,
    pinned: &'a PinnedSet,
    pressure: &'a mut PressureModel,
    budget: &'a PressureBudget,
    def_pos: Vec<(u32, u32)>,
    loaded_users: Vec<LoadedUsers>,
    dead: Vec<bool>,
    resolved: Vec<ValueId>,
    replaced: Vec<Option<ValueId>>,
    effect_bypass: Vec<Option<ValueId>>,
    span_scratch: SpanScratch,
    end_blocks: Vec<usize>,
    any_rewrite: bool,
}

impl<'a> CseState<'a> {
    fn dominates_before(&self, target: ValueId, cur_block: usize, cur_pos: usize) -> Option<usize> {
        let t_blk = self.pressure.def_block(target)?;
        if t_blk == cur_block {
            def_pos_of(&self.def_pos, target)
                .is_some_and(|(tb, tp)| tb == cur_block && tp < cur_pos)
                .then_some(t_blk)
        } else {
            self.dom.dominates(t_blk, cur_block).then_some(t_blk)
        }
    }

    fn try_extend_to_block(&mut self, target: ValueId, t_blk: usize, cost: OpCost, cur_block: usize) -> bool {
        if t_blk == cur_block || cost == OpCost::Free || self.pressure.value_dwords(target) == 0 {
            return true;
        }
        let span = if let Some(limit) = self.pressure.max_span_for(target, cost, self.budget) {
            let pressure = &*self.pressure;
            let Some(span) = self.cfg.collect_span_bounded(
                self.dom,
                t_blk,
                &[cur_block],
                None,
                limit,
                |b| b != t_blk && !pressure.is_live_in(b, target),
                &mut self.span_scratch,
            ) else {
                return false;
            };
            span
        } else {
            self.cfg.collect_span(self.dom, t_blk, &[cur_block], None, &mut self.span_scratch)
        };
        if !self.pressure.can_extend(target, cost, span, false, self.budget) {
            return false;
        }
        self.pressure.record_extend(target, span);
        true
    }

    fn try_fold_to(&mut self, id: ValueId, cur_block: usize, cur_pos: usize, raw_target: ValueId) -> bool {
        if self.pinned.is_value(id) || self.pinned.is_block(cur_block) {
            return false;
        }
        let target = resolve(&self.resolved, raw_target);
        if target == id
            || self.dead[target.index()]
            || self.pinned.is_twin(target)
            || self.host.module.values[target.index()].ty != self.host.module.values[id.index()].ty
            || !owner_compatible(&*self.host, id, target)
            || !desc_meta_compatible(&*self.host, id, target)
        {
            return false;
        }
        let Some(t_blk) = self.dominates_before(target, cur_block, cur_pos) else {
            return false;
        };
        let cost = classify_op_cost(&self.host.module.values[id.index()].op);
        if !self.try_extend_to_block(target, t_blk, cost, cur_block) {
            return false;
        }
        self.dead[id.index()] = true;
        self.resolved[id.index()] = target;
        self.replaced[id.index()] = Some(target);
        true
    }

    fn try_commit_rewrite(&mut self, id: ValueId, cur_block: usize, cur_pos: usize, new_op: Op) -> bool {
        let mut old_ops = [ValueId(0); 8];
        let mut old_len = 0usize;
        self.host.module.values[id.index()].op.for_each_operand(|u| {
            let ru = resolve(&self.resolved, u);
            if old_len < old_ops.len() {
                old_ops[old_len] = ru;
                old_len += 1;
            }
        });
        let mut new_ext = [ValueId(0); 4];
        let mut new_ext_len = 0usize;
        let mut ok = true;
        new_op.for_each_operand(|u| {
            if !ok || old_ops[..old_len].contains(&u) {
                return;
            }
            let Some(t_blk) = self.dominates_before(u, cur_block, cur_pos) else {
                ok = false;
                return;
            };
            if t_blk != cur_block
                && self.pressure.value_dwords(u) > 0
                && !self.pressure.is_live_in(cur_block, u)
            {
                if new_ext_len >= new_ext.len() {
                    ok = false;
                    return;
                }
                if !new_ext[..new_ext_len].contains(&u) {
                    new_ext[new_ext_len] = u;
                    new_ext_len += 1;
                }
            }
        });
        if !ok {
            return false;
        }
        for &u in &new_ext[..new_ext_len] {
            let t_blk = self.pressure.def_block(u).unwrap();
            let can = if let Some(limit) = self.pressure.max_span_for(u, OpCost::Cheap, self.budget) {
                let pressure = &*self.pressure;
                self.cfg
                    .collect_span_bounded(
                        self.dom,
                        t_blk,
                        &[cur_block],
                        None,
                        limit,
                        |b| b != t_blk && !pressure.is_live_in(b, u),
                        &mut self.span_scratch,
                    )
                    .is_some_and(|span| pressure.can_extend(u, OpCost::Cheap, span, false, self.budget))
            } else {
                let span = self.cfg.collect_span(self.dom, t_blk, &[cur_block], None, &mut self.span_scratch);
                self.pressure.can_extend(u, OpCost::Cheap, span, false, self.budget)
            };
            if !can {
                return false;
            }
        }
        for &u in &new_ext[..new_ext_len] {
            let t_blk = self.pressure.def_block(u).unwrap();
            let span = self.cfg.collect_span(self.dom, t_blk, &[cur_block], None, &mut self.span_scratch);
            self.pressure.record_extend(u, span);
        }
        self.host.module.values[id.index()].op = new_op;
        self.any_rewrite = true;
        true
    }

    fn try_merge_load(
        &mut self,
        id: ValueId,
        after_val: ValueId,
        domain: MemDomain,
        cur_block: usize,
        cur_pos: usize,
        target: ValueId,
    ) -> bool {
        if self.pinned.is_value(id)
            || self.pinned.is_block(cur_block)
            || self.dead[target.index()]
            || self.pinned.is_twin(target)
        {
            return false;
        }
        let Some(target_block) = self.dominates_before(target, cur_block, cur_pos) else {
            return false;
        };
        let dom_ty = self.host.module.values[target.index()].ty;
        let target_key = ProjectionKey::of(self.host, Some(target), &self.resolved);
        let users = self.loaded_users[id.index()].as_slice();
        for &l in users {
            let Some((lb, lp)) = def_pos_of(&self.def_pos, l) else {
                return false;
            };
            if self.pinned.is_value(l)
                || self.host.module.values[l.index()].ty != dom_ty
                || !owner_compatible(self.host, l, target)
                || ProjectionKey::of(self.host, Some(l), &self.resolved) != target_key
                || self.pinned.is_block(lb)
                || self.dominates_before(target, lb, lp).is_none()
            {
                return false;
            }
        }
        if target_block != cur_block {
            let max_dist = if self.pressure.is_uniform(target) {
                self.budget.max_ro_load_dom_dist_uniform
            } else {
                self.budget.max_ro_load_dom_dist_varying
            };
            if CfgInfo::dom_dist(self.dom, target_block, cur_block) > max_dist {
                return false;
            }
            if domain != MemDomain::Immutable && self.cfg.inner_loop[target_block] != self.cfg.inner_loop[cur_block] {
                return false;
            }
            if self.pressure.value_dwords(target) > 0 {
                self.end_blocks.clear();
                self.end_blocks.push(cur_block);
                for &l in users {
                    if let Some((lb, _)) = def_pos_of(&self.def_pos, l)
                        && self.dom.reachable(lb)
                        && !self.end_blocks.contains(&lb)
                    {
                        self.end_blocks.push(lb);
                    }
                }
                let span = if let Some(limit) =
                    self.pressure.max_span_for(target, OpCost::Expensive, self.budget)
                {
                    let pressure = &*self.pressure;
                    let Some(span) = self.cfg.collect_span_bounded(
                        self.dom,
                        target_block,
                        &self.end_blocks,
                        None,
                        limit,
                        |b| b != target_block && !pressure.is_live_in(b, target),
                        &mut self.span_scratch,
                    ) else {
                        return false;
                    };
                    span
                } else {
                    self.cfg
                        .collect_span(self.dom, target_block, &self.end_blocks, None, &mut self.span_scratch)
                };
                if !self
                    .pressure
                    .can_extend(target, OpCost::Expensive, span, false, self.budget)
                {
                    return false;
                }
                self.pressure.record_extend(target, span);
            }
        }
        for &l in users {
            self.dead[l.index()] = true;
            self.resolved[l.index()] = target;
            self.replaced[l.index()] = Some(target);
        }
        self.dead[id.index()] = true;
        self.effect_bypass[id.index()] = Some(after_val);
        self.replaced[id.index()] = Some(after_val);
        true
    }
}

fn site_owner(site: UseSite) -> Option<ValueId> {
    match site {
        UseSite::Operand(v, _)
        | UseSite::Guard(v)
        | UseSite::PhiArm(v, _)
        | UseSite::DescArm(v, _)
        | UseSite::ProvenanceIndex(v)
        | UseSite::MemLanes(v)
        | UseSite::MemGuard(v) => Some(v),
        UseSite::BlockExec(_) | UseSite::Condition(_) | UseSite::EdgeExec(_) => None,
    }
}

pub(super) fn run(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    dom: &Dominance,
    children: &[Vec<usize>],
    cfg: &CfgInfo,
    pinned: &PinnedSet,
    pressure: &mut PressureModel,
    budget: &PressureBudget,
) -> Result<PostRemap, V2Error> {
    let n_vals = host.module.values.len();
    let n_blocks = host.module.blocks.len();
    let entry = host.module.entry.0;
    if n_blocks == 0 || !dom.reachable(entry) {
        return Ok(PostRemap::identity(n_vals));
    }

    let mut def_pos = vec![(u32::MAX, 0u32); n_vals];
    let mut loaded_users = vec![LoadedUsers::None; n_vals];
    let mut has_mem = false;
    for (b, blk) in host.module.blocks.iter().enumerate() {
        for (p, &id) in blk.instructions.iter().enumerate() {
            def_pos[id.index()] = (b as u32, p as u32);
            match host.module.values[id.index()].op {
                Op::Loaded(EffectId(mem_id)) => loaded_users[mem_id.index()].push(id),
                Op::Mem(_) => has_mem = true,
                _ => {}
            }
        }
    }

    let joins = has_mem.then(|| compute_joins(&host.module, dom));
    let ro_buffers = if has_mem { module_read_only_buffers(host) } else { false };
    let paired = !host.half_origin.is_empty() && !host.lowering_meta.single_owner_values;
    let mut exit_versions = if has_mem { vec![Versions::ENTRY; n_blocks] } else { Vec::new() };
    let mut paired_buf: Vec<ValueId> = Vec::new();

    let mut pure_table: ScopedMap<PureEntryKey, (ValueId, usize)> = ScopedMap::new();
    let mut load_table: ScopedMap<LoadKey, ValueId> = ScopedMap::new();
    // Each `base + constant` add seen, as its base, constant and block.
    let mut addc_origin: Vec<Option<(ValueId, u32, usize)>> = vec![None; n_vals];
    let mut phi_scratch = PhiCseScratch::default();

    let (mut dead, resolved, replaced, effect_bypass, any_rewrite, def_pos) = {
        let mut st = CseState {
            host,
            dom,
            cfg,
            pinned,
            pressure,
            budget,
            def_pos,
            loaded_users,
            dead: vec![false; n_vals],
            resolved: (0..n_vals as u32).map(ValueId).collect(),
            replaced: vec![None; n_vals],
            effect_bypass: vec![None; n_vals],
            span_scratch: SpanScratch::new(n_blocks),
            end_blocks: Vec::new(),
            any_rewrite: false,
        };

        let mut stack: Vec<usize> = Vec::with_capacity(n_blocks);
        stack.push(entry);

        while let Some(bi) = stack.pop() {
            let mut versions = joins
                .as_ref()
                .map_or(Versions::ENTRY, |j| Versions::at_block(bi, entry, dom.idom(bi), j, &exit_versions));
            let phi_end = fold_block_phis(
                st.host,
                st.dom,
                st.pinned,
                st.pressure,
                bi,
                &mut st.dead,
                &mut st.resolved,
                &mut st.replaced,
                &mut phi_scratch,
            );
            let inst_len = st.host.module.blocks[bi].instructions.len();
            for cur_pos in phi_end..inst_len {
                let id = st.host.module.blocks[bi].instructions[cur_pos];
                if st.dead[id.index()] {
                    continue;
                }
                if matches!(st.host.module.values[id.index()].op, Op::Mem(_)) {
                    let info = {
                        let Op::Mem(a) = &st.host.module.values[id.index()].op else { unreachable!() };
                        load_domain(&*st.host, id, a, ro_buffers).map(|domain| {
                            let loaded = st.loaded_users[id.index()].as_slice().first().copied();
                            let projection = ProjectionKey::of(st.host, loaded, &st.resolved);
                            let lk = build_load_key(
                                st.host,
                                id,
                                a,
                                domain,
                                &versions,
                                paired,
                                &st.resolved,
                                projection,
                                &mut paired_buf,
                            );
                            (domain, lk, a.after.0, a.result)
                        })
                    };
                    if let Some((domain, lk, after_val, res_ty)) = info {
                        let dom_loaded_cand = match st.loaded_users[id.index()].as_slice() {
                            &[dom_loaded]
                                if def_pos_of(&st.def_pos, dom_loaded).is_some_and(|(lb, _)| lb == bi)
                                    && Some(st.host.module.values[dom_loaded.index()].ty) == res_ty
                                    && !pinned.is_twin(dom_loaded) =>
                            {
                                Some(dom_loaded)
                            }
                            _ => None,
                        };
                        load_table.lookup_and_update(
                            lk,
                            (dom, bi),
                            dom_loaded_cand.is_some(),
                            |e| {
                                let merged = st.try_merge_load(id, after_val, domain, bi, cur_pos, e);
                                (!merged).then_some(()).and(dom_loaded_cand)
                            },
                            || dom_loaded_cand,
                        );
                    }
                    let clob = classify_clobber(&st.host.module.values[id.index()].op);
                    versions.advance(id, clob);
                    continue;
                }
                let clobber = classify_clobber(&st.host.module.values[id.index()].op);
                if clobber != Clobber::NONE {
                    if has_mem {
                        versions.advance(id, clobber);
                    }
                    continue;
                }
                let t = st.host.module.values[id.index()].op.traits();
                if t.effect.is_some() || t.volatile || t.collective || t.derivative || t.helper_sensitive {
                    continue;
                }

                if st.host.module.values[id.index()].guard.is_none()
                    && !pinned.is_value(id)
                    && !pinned.is_block(bi)
                {
                    let mut folded_away = false;
                    for _ in 0..4 {
                        let fold = {
                            let host = &*st.host;
                            let resolved = &st.resolved;
                            let dead = &st.dead;
                            let def_pos = &st.def_pos;
                            let pressure = &*st.pressure;
                            let dominates_before = |target: ValueId| -> bool {
                                let Some(t_blk) = pressure.def_block(target) else {
                                    return false;
                                };
                                if t_blk == bi {
                                    def_pos_of(def_pos, target).is_some_and(|(tb, tp)| tb == bi && tp < cur_pos)
                                } else {
                                    dom.dominates(t_blk, bi)
                                }
                            };
                            algebraic_fold(
                                host,
                                id,
                                &mut |u| resolve(resolved, u),
                                &mut |t| {
                                    t != id
                                        && !dead[t.index()]
                                        && !pinned.is_twin(t)
                                        && host.module.values[t.index()].ty == host.module.values[id.index()].ty
                                        && owner_compatible(host, id, t)
                                        && desc_meta_compatible(host, id, t)
                                        && dominates_before(t)
                                },
                                &|u| {
                                    u != id
                                        && !dead[u.index()]
                                        && !pinned.is_twin(u)
                                        && owner_compatible(host, id, u)
                                        && dominates_before(u)
                                },
                            )
                        };
                        match fold {
                            Some(AlgFold::Forward(target)) => {
                                if st.try_fold_to(id, bi, cur_pos, target) {
                                    folded_away = true;
                                }
                                break;
                            }
                            Some(AlgFold::Rewrite(Op::Bits(_))) if guest_owned(&*st.host, ctx, id) => {
                                break;
                            }
                            Some(AlgFold::Rewrite(new_op)) => {
                                if !st.try_commit_rewrite(id, bi, cur_pos, new_op) {
                                    break;
                                }
                            }
                            None => break,
                        }
                    }
                    if folded_away {
                        continue;
                    }
                }

                let mut pending_addc: Option<(ValueId, u32)> = None;
                {
                    let v = &st.host.module.values[id.index()];
                    if v.guard.is_none()
                        && v.ty == Ty::U32
                        && let Op::Int(IntOp::Add, args) = &v.op
                        && let &[a0, b0] = args.as_slice()
                    {
                        let a = resolve(&st.resolved, a0);
                        let b = resolve(&st.resolved, b0);
                        let add_k = match (const_u32(&st.host.module, a), const_u32(&st.host.module, b)) {
                            (None, Some(k)) => Some((a, k)),
                            (Some(k), None) => Some((b, k)),
                            _ => None,
                        };
                        if let Some((x, k)) = add_k {
                            let (base, off) = match addc_origin[x.index()] {
                                Some((orig, k0, b)) if dom.dominates(b, bi) => (orig, k0.wrapping_add(k)),
                                _ => (x, k),
                            };
                            pending_addc = Some((base, off));
                        }
                    }
                }
                if let Some((base, off)) = pending_addc {
                    if off == 0 && st.try_fold_to(id, bi, cur_pos, base) {
                        continue;
                    }
                    if off == 0 {
                        pending_addc = None;
                    }
                }

                let v = &st.host.module.values[id.index()];
                let guard = v.guard.map(|g| resolve(&st.resolved, g.0));
                let (repr, flags) = desc_meta(&*st.host, id);
                let entry_key: PureEntryKey = (
                    match pending_addc {
                        Some((base, off)) => PureKey::AddConst(base, off),
                        None => match pure_key(&v.op, |u| resolve(&st.resolved, u)) {
                            Some(pk) => pk,
                            None => continue,
                        },
                    },
                    v.ty,
                    owner(&*st.host, id),
                    guard,
                    repr,
                    flags,
                );
                let cost = classify_op_cost(&v.op);
                let cost = if matches!(entry_key.0, PureKey::Host(HostOp::BindHandle { .. }))
                    && flags.contains(DescFlags::UNIFORM_SLOT)
                {
                    OpCost::Free
                } else {
                    cost
                };
                let can_insert = !pinned.is_twin(id);
                pure_table.lookup_and_update(
                    entry_key,
                    (dom, bi),
                    can_insert,
                    |(dom_id, dom_block)| {
                        let can_replace = !pinned.is_value(id)
                            && !pinned.is_block(bi)
                            && !pinned.is_twin(dom_id)
                            && !st.dead[dom_id.index()];
                        let merged = if can_replace && st.try_extend_to_block(dom_id, dom_block, cost, bi) {
                            st.dead[id.index()] = true;
                            st.resolved[id.index()] = dom_id;
                            st.replaced[id.index()] = Some(dom_id);
                            true
                        } else {
                            false
                        };
                        (!merged && dom_block != bi && can_insert).then_some((id, bi))
                    },
                    || Some((id, bi)),
                );

                if !st.dead[id.index()]
                    && can_insert
                    && st.host.module.values[id.index()].guard.is_none()
                    && let Some((base, off)) = pending_addc
                {
                    addc_origin[id.index()] = Some((base, off, bi));
                }
            }

            if has_mem {
                exit_versions[bi] = versions;
            }
            for &c in children[bi].iter().rev() {
                stack.push(c);
            }
        }

        (st.dead, st.resolved, st.replaced, st.effect_bypass, st.any_rewrite, st.def_pos)
    };

    let any_cse_dead = dead.iter().any(|&d| d);
    if any_cse_dead {
        // Rewrite every live use (including provenance sites) before dead sweep and compaction.
        host.module.for_each_use_mut(|site, v| {
            if site_owner(site).is_some_and(|o| dead[o.index()]) {
                return;
            }
            let cur = *v;
            if !dead[cur.index()] {
                return;
            }
            if effect_bypass[cur.index()].is_some() {
                let mut target = cur;
                while let Some(next) = effect_bypass[target.index()] {
                    target = next;
                }
                *v = target;
            } else {
                *v = resolve(&resolved, cur);
            }
        });
    }

    let untouched_guest = ctx.guest_values > 0
        && host.module.values.len() <= ctx.guest_values
        && host.half_origin.is_empty()
        && !host.module.has_host_ops();
    if !untouched_guest || any_cse_dead || any_rewrite {
        mark_dead_pure_ops(host, ctx, pinned, &def_pos, &mut dead);
    }

    if !untouched_guest
        && invert_single_use_not_cmps(
            host,
            ctx,
            |v| dead[v.index()],
            |v| pinned.is_value(v),
            |v| pinned.is_twin(v),
        )
    {
        mark_dead_pure_ops(host, ctx, pinned, &def_pos, &mut dead);
    }

    if !dead.iter().any(|&d| d) {
        return Ok(PostRemap::identity(n_vals));
    }

    let Some(index) = remove_mapped(&mut host.module, &dead)? else {
        return Ok(PostRemap::identity(n_vals));
    };
    let remap = PostRemap::from_compaction(&index, &replaced);
    host.apply_remap(&remap)?;
    Ok(remap)
}
