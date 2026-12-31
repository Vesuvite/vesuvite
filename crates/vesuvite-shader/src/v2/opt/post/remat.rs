mod effect_chain;
mod intra_sched;
mod load_remat;
mod pressure;
mod pure_remat;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_extra;
#[cfg(test)]
mod tests_p1;
#[cfg(test)]
mod tests_tuning;
#[cfg(test)]
mod records_tests;

use super::{PostCtx, PostPinned, alloc_value, owner};
use crate::v2::cfg::{Dominance, Terminator};
use crate::v2::contracts::{Phase, V2Error};
use crate::v2::host::{HostModule, HostRemap, InputRows, PostRemap, SliceOwner};
use crate::v2::ir::{
    DescriptorArm, EffectId, FpOp, FxMap, FxSet, HostOp, ImageOp, IoOp, MemOp, Module, Op, Ty,
    UseSite, Value, ValueId,
};
use crate::v2::pass::PassSpec;
use pressure::{PressureState, UseBlocks};
pub(super) use pressure::{CfgAnalysis, CfgLoops};
use std::rc::Rc;

pub(in crate::v2) const SPEC: PassSpec = PassSpec::optional("post::remat_pressure", Phase::Wave);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) struct RematConfig {
    pub trigger_total_dwords: u32,
    pub trigger_varying_dwords: u32,
    pub target_total_dwords: u32,
    pub target_varying_dwords: u32,
    pub clone_trigger_total_dwords: u32,
    pub clone_trigger_varying_dwords: u32,
    pub max_clones_abs: usize,
    pub max_pure_clone_sites: usize,
    pub max_load_clone_sites: usize,
    pub max_cone_nodes: usize,
    pub max_clone_cone_nodes: usize,
    pub max_load_clone_dwords: u32,
}

impl Default for RematConfig {
    fn default() -> Self {
        Self {
            trigger_total_dwords: 96,
            trigger_varying_dwords: 72,
            target_total_dwords: 64,
            target_varying_dwords: 48,
            clone_trigger_total_dwords: 120,
            clone_trigger_varying_dwords: 96,
            max_clones_abs: 1024,
            max_pure_clone_sites: 4,
            max_load_clone_sites: 3,
            max_cone_nodes: 20,
            max_clone_cone_nodes: 16,
            max_load_clone_dwords: 16,
        }
    }
}

impl RematConfig {
    pub(super) fn clone_budget(&self, n_vals: usize) -> usize {
        self.max_clones_abs.min((n_vals / 6).max(128))
    }

    pub(super) fn effective_clone_budget(
        &self,
        n_vals: usize,
        peak_total: u32,
        peak_varying: u32,
    ) -> usize {
        if peak_varying <= 168 && peak_total <= 192 {
            self.clone_budget(n_vals)
        } else {
            self.max_clones_abs.saturating_mul(2).min((n_vals / 5).max(128))
        }
    }
}

pub(super) struct PinnedSet {
    base: PostPinned,
}

impl PinnedSet {
    pub(super) fn compute(host: &HostModule, ctx: &PostCtx<'_>) -> Self {
        let mut base = PostPinned::compute(host, ctx);
        let kept = base.kept_mut();
        for (i, v) in host.module.values.iter().enumerate() {
            let id = ValueId(i as u32);
            let structural = matches!(
                v.op,
                Op::EntryEffect
                    | Op::EntryExec
                    | Op::Input(_)
                    | Op::Slot(_)
                    | Op::Phi(_)
                    | Op::DescriptorPhi(_)
                    | Op::Refused(_)
            );
            let guarded_mem = matches!(v.op, Op::Mem(_))
                && host.mem_meta.mem_plan.get(&id).is_some_and(|p| p.already_guarded);
            let guarded_loaded = matches!(
                v.op,
                Op::Loaded(EffectId(e)) if host.mem_meta.mem_plan.get(&e).is_some_and(|p| p.already_guarded)
            );
            if structural || guarded_mem || guarded_loaded || v.guard.is_some() {
                kept[i] = true;
            }
        }
        Self { base }
    }

    #[inline]
    pub(super) fn is_value(&self, v: ValueId) -> bool {
        self.base.is_kept(v)
    }

    #[inline]
    pub(super) fn is_block(&self, b: usize) -> bool {
        self.base.is_block(b)
    }
}

pub(super) fn clone_value(host: &mut HostModule, orig: ValueId, value: Value, slice_owner: SliceOwner) -> ValueId {
    let id = alloc_value(host, value, slice_owner);
    if !host.mem_meta.desc_repr.is_empty() {
        let r = host.mem_meta.desc_repr.get(orig.index()).copied().flatten();
        host.mem_meta.desc_repr[id.index()] = r;
    }
    if !host.mem_meta.desc_flags.is_empty() {
        let f = host.mem_meta.desc_flags.get(orig.index()).copied().unwrap_or_default();
        host.mem_meta.desc_flags[id.index()] = f;
    }
    id
}

pub(super) fn block_insert_after_header(m: &Module, b: usize) -> usize {
    let is_entry = b == m.entry.0;
    m.blocks[b]
        .instructions
        .iter()
        .take_while(|&&id| {
            let op = &m.values[id.index()].op;
            if is_entry {
                matches!(
                    op,
                    Op::EntryEffect
                        | Op::EntryExec
                        | Op::Input(_)
                        | Op::Slot(_)
                        | Op::Phi(_)
                        | Op::DescriptorPhi(_)
                )
            } else {
                matches!(op, Op::Phi(_) | Op::DescriptorPhi(_))
            }
        })
        .count()
}

pub(super) struct LocalUsers {
    head: Vec<u32>,
    touched: Vec<u32>,
    next: Vec<u32>,
    val: Vec<ValueId>,
}

impl LocalUsers {
    pub(super) fn new(n_vals: usize) -> Self {
        Self { head: vec![u32::MAX; n_vals], touched: Vec::new(), next: Vec::new(), val: Vec::new() }
    }

    pub(super) fn rebuild(&mut self, host: &HostModule, b: usize, inputs: &InputRows) {
        if self.head.len() < host.module.values.len() {
            self.head.resize(host.module.values.len(), u32::MAX);
        }
        for ui in self.touched.drain(..) {
            self.head[ui as usize] = u32::MAX;
        }
        self.next.clear();
        self.val.clear();
        // Reverse push yields forward instruction order when walking head -> next.
        for &id in host.module.blocks[b].instructions.iter().rev() {
            for &u in inputs.row(id) {
                let ui = u.index();
                let cur = self.head[ui];
                if cur != u32::MAX && self.val[cur as usize] == id {
                    continue;
                }
                if cur == u32::MAX {
                    self.touched.push(ui as u32);
                }
                let idx = self.val.len() as u32;
                self.val.push(id);
                self.next.push(cur);
                self.head[ui] = idx;
            }
        }
    }

    #[inline]
    pub(super) fn for_each(&self, u: ValueId, mut f: impl FnMut(ValueId)) {
        let mut idx = self.head.get(u.index()).copied().unwrap_or(u32::MAX);
        while idx != u32::MAX {
            f(self.val[idx as usize]);
            idx = self.next[idx as usize];
        }
    }

    #[inline]
    pub(super) fn any(&self, u: ValueId, mut pred: impl FnMut(ValueId) -> bool) -> bool {
        let mut idx = self.head.get(u.index()).copied().unwrap_or(u32::MAX);
        while idx != u32::MAX {
            if pred(self.val[idx as usize]) {
                return true;
            }
            idx = self.next[idx as usize];
        }
        false
    }
}

pub(super) fn count_block_uses_into(
    host: &HostModule,
    b: usize,
    inputs: &InputRows,
    uses: &mut FxMap<ValueId, u32>,
) {
    uses.clear();
    let m = &host.module;
    let blk = &m.blocks[b];
    for &id in &blk.instructions {
        for &u in inputs.row(id) {
            *uses.entry(u).or_insert(0) += 1;
        }
    }
    pressure::for_each_term_use(&blk.terminator, |u| {
        *uses.entry(u).or_insert(0) += 1;
    });
    *uses.entry(blk.exec.0).or_insert(0) += 1;
    let mut seen_succs: Vec<usize> = Vec::new();
    for e in blk.terminator.edges() {
        let s = e.to.0;
        if s >= m.blocks.len() || seen_succs.contains(&s) {
            continue;
        }
        seen_succs.push(s);
        for &id in &m.blocks[s].instructions {
            match &m.values[id.index()].op {
                Op::Phi(arms) => {
                    for &(edge, arm) in arms {
                        if edge.from.0 == b {
                            *uses.entry(arm).or_insert(0) += 1;
                        }
                    }
                }
                Op::DescriptorPhi(arms) => {
                    for (edge, arm) in arms {
                        if edge.from.0 == b
                            && let DescriptorArm::Bound(val) = *arm
                        {
                            *uses.entry(val).or_insert(0) += 1;
                        }
                    }
                }
                _ => break,
            }
        }
    }
}

pub(super) fn collect_bundle_uses(
    host: &HostModule,
    paired: bool,
    bundle: &[ValueId],
    bundle_set: &FxSet<ValueId>,
    skip_effect_of: Option<ValueId>,
) -> (FxMap<ValueId, u32>, FxMap<ValueId, u32>) {
    let mut ext_uses: FxMap<ValueId, u32> = FxMap::default();
    let mut internal_uses: FxMap<ValueId, u32> = FxMap::default();
    for &n in bundle {
        let skip_eff = skip_effect_of == Some(n);
        pressure::for_each_inst_input(host, paired, n, &host.module.values[n.index()], |w| {
            if skip_eff && host.module.values[w.index()].ty == Ty::Effect {
                return;
            }
            if bundle_set.contains(&w) {
                *internal_uses.entry(w).or_insert(0) += 1;
            } else {
                *ext_uses.entry(w).or_insert(0) += 1;
            }
        });
    }
    (ext_uses, internal_uses)
}

pub(super) fn compute_sink_insert_pos(
    host: &HostModule,
    paired: bool,
    target: usize,
    bundle_set: &FxSet<ValueId>,
    ext_inputs: &FxMap<ValueId, u32>,
) -> Option<usize> {
    let mut min_insert = block_insert_after_header(&host.module, target);
    let insts = &host.module.blocks[target].instructions;
    let mut max_insert = insts.len();
    for (idx, &id) in insts.iter().enumerate() {
        if ext_inputs.contains_key(&id) {
            min_insert = min_insert.max(idx + 1);
        }
        let v = &host.module.values[id.index()];
        if matches!(v.op, Op::Phi(_) | Op::DescriptorPhi(_)) {
            continue;
        }
        let mut uses_bundle = false;
        pressure::for_each_inst_input(host, paired, id, v, |u| {
            if bundle_set.contains(&u) {
                uses_bundle = true;
            }
        });
        if uses_bundle {
            max_insert = max_insert.min(idx);
        }
    }
    (min_insert <= max_insert).then_some(min_insert)
}

fn update_use_blocks_after_sink(
    def_b: usize,
    target: usize,
    ext_uses: &FxMap<ValueId, u32>,
    local_uses: &mut FxMap<ValueId, u32>,
    use_blocks: &mut [UseBlocks],
) {
    for (&w, &cnt) in ext_uses {
        if let Some(rem) = local_uses.get_mut(&w) {
            *rem = rem.saturating_sub(cnt);
        }
        let wb = &mut use_blocks[w.index()];
        wb.push_unique(target);
        if local_uses.get(&w).copied().unwrap_or(0) == 0 {
            wb.remove(def_b);
        }
    }
}

pub(super) fn is_demote_or_kill(op: &Op) -> bool {
    matches!(op, Op::Io(io) if matches!(io.op, IoOp::Demote | IoOp::Kill { .. } | IoOp::GsAllocReq { .. }))
}

fn is_pure_op_kind(op: &Op) -> bool {
    // Read once, in the entry block, and that is what makes it cheap: neither moved to a reader nor repeated.
    if matches!(op, Op::Host(HostOp::TableWord { .. } | HostOp::HostBlockAddress { .. })) {
        return false;
    }
    matches!(
        op,
        Op::Bitcast(_)
            | Op::Extract { .. }
            | Op::Compose(_)
            | Op::Select { .. }
            | Op::Int(..)
            | Op::Fp(..)
            | Op::Cvt(..)
            | Op::Host(
                HostOp::BoolLogic { .. }
                    | HostOp::LaneBit { .. }
                    | HostOp::LogicalIndex { .. }
                    | HostOp::GuestLaneId { .. }
                    | HostOp::SubgroupLocalId
                    | HostOp::LaneExists { .. }
                    | HostOp::Ftz32 { .. }
                    | HostOp::FpSignMod { .. }
                    | HostOp::Clamp01 { .. }
                    | HostOp::FpHelper { .. }
                    | HostOp::Dot2Helper { .. }
                    | HostOp::SamplerHeapSlot { .. }
                    | HostOp::BufferLen { .. }
                    | HostOp::BindHandle { .. }
                    | HostOp::ImageExtent { .. }
                    | HostOp::ImageLevels { .. }
                    | HostOp::RecordCount { .. }
                    | HostOp::SlotDesc { .. }
                    | HostOp::PushWord { .. }
                    | HostOp::HeapWord { .. }
            )
    )
}

fn check_pure_traits_and_operands(host: &HostModule, id: ValueId) -> bool {
    let m = &host.module;
    let Some(v) = m.values.get(id.index()) else {
        return false;
    };
    if v.guard.is_some() || matches!(v.ty, Ty::Effect | Ty::Mask) || !is_pure_op_kind(&v.op) {
        return false;
    }
    let t = v.op.traits();
    if t.effect.is_some()
        || t.collective
        || t.derivative
        || t.helper_sensitive
        || t.volatile
        || t.may_trap
        || t.wave_level
        || v.op.uses_quad_derivatives(m.stage)
    {
        return false;
    }
    let allow_mask = matches!(v.op, Op::Host(HostOp::LaneBit { .. }));
    let paired = !host.half_origin.is_empty();
    let my_owner = if paired { owner(host, id) } else { SliceOwner::Shared };
    let mut ok = true;
    v.op.for_each_operand(|u| {
        let Some(uv) = m.values.get(u.index()) else {
            ok = false;
            return;
        };
        if uv.ty == Ty::Effect || (uv.ty == Ty::Mask && !allow_mask) {
            ok = false;
        }
        if paired {
            let uo = owner(host, u);
            if uo != SliceOwner::Shared && uo != my_owner {
                ok = false;
            }
        }
    });
    ok
}

pub(super) fn is_pure_movable(host: &HostModule, pinned: &PinnedSet, id: ValueId) -> bool {
    !pinned.is_value(id) && check_pure_traits_and_operands(host, id)
}

pub(super) fn is_pure_clonable(host: &HostModule, pinned: &PinnedSet, id: ValueId) -> bool {
    !pinned.is_value(id) && check_pure_traits_and_operands(host, id)
}

pub(super) fn is_cheap_remat_op(_m: &Module, op: &Op) -> bool {
    // Reads of memory are never made twice.
    if matches!(op, Op::Host(HostOp::TableWord { .. } | HostOp::HeapWord { .. } | HostOp::HostBlockAddress { .. })) {
        return false;
    }
    matches!(
        op,
        Op::Bitcast(_)
            | Op::Extract { .. }
            | Op::Compose(_)
            | Op::Select { .. }
            | Op::Int(..)
            | Op::Host(
                HostOp::BoolLogic { .. }
                    | HostOp::LaneBit { .. }
                    | HostOp::LogicalIndex { .. }
                    | HostOp::GuestLaneId { .. }
                    | HostOp::SubgroupLocalId
                    | HostOp::LaneExists { .. }
                    | HostOp::FpSignMod { .. }
                    | HostOp::SlotDesc { .. }
                    | HostOp::PushWord { .. }
            )
    )
}

fn is_cheap_remat_op_at(
    m: &Module,
    _pressure: &PressureState,
    op: &Op,
    _place: usize,
) -> bool {
    is_cheap_remat_op(m, op)
}

fn is_cheap_one_op_fp(op: &Op) -> bool {
    matches!(
        op,
        Op::Fp(
            FpOp::Add
                | FpOp::Sub
                | FpOp::Mul
                | FpOp::Fma
                | FpOp::Mad
                | FpOp::Min
                | FpOp::Max
                | FpOp::Min3
                | FpOp::Max3
                | FpOp::Med3
                | FpOp::Floor
                | FpOp::Ceil
                | FpOp::Trunc
                | FpOp::RoundEven
                | FpOp::Fract
                | FpOp::Cmp(_)
                | FpOp::FmaMix(_)
                | FpOp::Dot2 { .. },
            ..
        )
    )
}

pub(super) fn site_owner(site: UseSite) -> Option<ValueId> {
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

pub(in crate::v2) fn run_with_dom(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    dom: &Dominance,
    children: &[Vec<usize>],
) -> Result<HostRemap, V2Error> {
    run_with_dom_and_config(host, ctx, dom, children, RematConfig::default())
}

pub(super) fn module_dwords_within_trigger(m: &Module, cfg: &RematConfig) -> bool {
    let min_trigger = cfg.trigger_varying_dwords.min(cfg.trigger_total_dwords);
    let mut sum = 0u32;
    for i in 0..m.values.len() {
        sum = sum.saturating_add(pressure::value_dwords(m, ValueId(i as u32)));
        if sum > min_trigger {
            return false;
        }
    }
    true
}

pub(super) fn dead_affects_multiword_load(host: &HostModule, dead: &[bool]) -> bool {
    let mem_plan = &host.mem_meta.mem_plan;
    if !mem_plan.values().any(|p| p.live_word_mask != 0) {
        return false;
    }
    let m = &host.module;
    let has_mask = |mem_id: ValueId| mem_plan.get(&mem_id).is_some_and(|p| p.live_word_mask != 0);
    let is_masked_loaded = |u: ValueId| {
        m.values
            .get(u.index())
            .is_some_and(|v| matches!(v.op, Op::Loaded(EffectId(mem_id)) if has_mask(mem_id)))
    };
    for (i, &is_dead) in dead.iter().enumerate() {
        if !is_dead {
            continue;
        }
        let id = ValueId(i as u32);
        let Some(v) = m.values.get(i) else {
            continue;
        };
        match &v.op {
            Op::Mem(_) if has_mask(id) => return true,
            Op::Loaded(EffectId(mem_id)) if has_mask(*mem_id) => return true,
            _ => {
                let mut touches = v.guard.is_some_and(|g| is_masked_loaded(g.0));
                if !touches {
                    v.op.for_each_operand(|u| {
                        if is_masked_loaded(u) {
                            touches = true;
                        }
                    });
                }
                if touches {
                    return true;
                }
            }
        }
    }
    false
}

pub(in crate::v2) fn run_with_dom_and_config(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    dom: &Dominance,
    _children: &[Vec<usize>],
    cfg: RematConfig,
) -> Result<HostRemap, V2Error> {
    let old_len = host.module.values.len();
    let n_blocks = host.module.blocks.len();
    if n_blocks == 0 || !dom.reachable(host.module.entry.0) {
        return Ok(HostRemap::identity(old_len, n_blocks));
    }
    if module_dwords_within_trigger(&host.module, &cfg) {
        return Ok(HostRemap::identity(old_len, n_blocks));
    }

    let cfg_cache = Rc::new(CfgAnalysis::compute_base(&host.module, dom));
    let mut pressure = PressureState::analyze_with_cfg(host, ctx, dom, Rc::clone(&cfg_cache), cfg);
    if pressure.global_peak_total <= cfg.trigger_total_dwords
        && pressure.global_peak_varying <= cfg.trigger_varying_dwords
    {
        return Ok(HostRemap::identity(old_len, n_blocks));
    }

    let pinned = PinnedSet::compute(host, ctx);
    let mut clone_budget =
        cfg.effective_clone_budget(old_len, pressure.global_peak_total, pressure.global_peak_varying);
    let mut maybe_dead: Vec<ValueId> = Vec::new();
    let mut load_changed = false;

    if cfg_cache.rpo_blocks.len() > 1 {
        cfg_cache.ensure_loops(&host.module, dom);
        let mut use_blocks = pressure.build_use_blocks(host, dom);
        let p1 = pure_remat::run_sink_and_clone(
            host,
            dom,
            &pinned,
            &pressure,
            &mut use_blocks,
            &cfg,
            &mut clone_budget,
        );
        maybe_dead.extend(p1.maybe_dead);
        if p1.changed {
            pressure = PressureState::analyze_with_cfg(host, ctx, dom, Rc::clone(&cfg_cache), cfg);
            if pressure.is_hot(&cfg) && pressure.has_mem {
                use_blocks = pressure.build_use_blocks(host, dom);
            }
        }

        if pressure.is_hot(&cfg) && pressure.has_mem {
            let p2 = load_remat::run_sink_and_clone(
                host,
                dom,
                &pinned,
                &pressure,
                &mut use_blocks,
                &cfg,
                &mut clone_budget,
            );
            maybe_dead.extend(p2.maybe_dead);
            load_changed |= p2.load_rewritten;
            if p2.changed {
                pressure = PressureState::analyze_with_cfg(host, ctx, dom, Rc::clone(&cfg_cache), cfg);
            }
        }
    }

    if pressure.is_hot(&cfg) {
        load_changed |= intra_sched::run(host, &pinned, &pressure, &cfg);
    }

    let mid_len = host.module.values.len();
    let (dead, replaced, effect_bypass) = collect_dead_candidates(host, &pinned, &maybe_dead);
    let any_dead = dead.iter().any(|&d| d);
    let need_refresh_masks = load_changed || (any_dead && dead_affects_multiword_load(host, &dead));

    let post_remap = if any_dead {
        if effect_bypass.iter().any(|b| b.is_some()) {
            host.module.for_each_use_mut(|site, v| {
                if site_owner(site).is_some_and(|o| dead[o.index()]) {
                    return;
                }
                if effect_bypass.get(v.index()).and_then(|b| *b).is_some() {
                    let mut cur = *v;
                    while let Some(next) = effect_bypass.get(cur.index()).and_then(|b| *b) {
                        cur = next;
                    }
                    *v = cur;
                }
            });
        }
        if let Some(index) = super::super::remove_mapped(&mut host.module, &dead)? {
            let compact = PostRemap::from_compaction(&index, &replaced);
            host.apply_remap(&compact)?;
            PostRemap::grown(old_len, mid_len).compose(&compact)?
        } else if mid_len > old_len {
            PostRemap::grown(old_len, mid_len)
        } else {
            PostRemap::identity(old_len)
        }
    } else if mid_len > old_len {
        PostRemap::grown(old_len, mid_len)
    } else {
        PostRemap::identity(old_len)
    };

    if need_refresh_masks {
        super::seal_mem_meta::refresh_live_word_masks(host);
    }
    if load_changed {
        host.refresh_relaxed_views();
    }

    Ok(HostRemap::values_only(post_remap, n_blocks))
}

fn collect_dead_candidates(
    host: &HostModule,
    pinned: &PinnedSet,
    maybe_dead: &[ValueId],
) -> (Vec<bool>, Vec<Option<ValueId>>, Vec<Option<ValueId>>) {
    let n = host.module.values.len();
    let mut dead = vec![false; n];
    let mut replaced = vec![None; n];
    let mut effect_bypass = vec![None; n];
    if maybe_dead.is_empty() {
        return (dead, replaced, effect_bypass);
    }

    let m = &host.module;
    let paired = !host.half_origin.is_empty() && !host.lowering_meta.single_owner_values;
    let mut use_count = vec![0u32; n];
    let mut live_loaded_of_mem: FxMap<ValueId, u32> = FxMap::default();
    let mut leader_load_effects: FxSet<ValueId> = FxSet::default();

    for (i, v) in m.values.iter().enumerate() {
        let id = ValueId(i as u32);
        if let Op::Loaded(EffectId(mem_id)) = v.op {
            *live_loaded_of_mem.entry(mem_id).or_insert(0) += 1;
        }
        if let Op::Host(HostOp::LeaderBroadcastLoad { after, .. }) = v.op {
            leader_load_effects.insert(after.0);
        }
        let paired_eff = paired && matches!(v.op, Op::Mem(_) | Op::Io(_)) && !host.is_lowered_serial_effect(id);
        match &v.op {
            Op::Phi(arms) => {
                for &(_, arm) in arms {
                    use_count[arm.index()] = use_count[arm.index()].saturating_add(1);
                }
            }
            Op::DescriptorPhi(arms) => {
                for (_, arm) in arms {
                    if let DescriptorArm::Bound(val) = arm {
                        use_count[val.index()] = use_count[val.index()].saturating_add(1);
                    }
                }
            }
            _ => {
                v.op.for_each_operand(|u| {
                    use_count[u.index()] = use_count[u.index()].saturating_add(1);
                    if paired_eff {
                        let hi = host.high_of(u);
                        if hi != u {
                            use_count[hi.index()] = use_count[hi.index()].saturating_add(1);
                        }
                    }
                });
            }
        }
        if let Some(g) = v.guard {
            use_count[g.0.index()] = use_count[g.0.index()].saturating_add(1);
        }
    }
    for b in &m.blocks {
        use_count[b.exec.0.index()] = use_count[b.exec.0.index()].saturating_add(1);
        match b.terminator {
            Terminator::If { condition, .. } => {
                use_count[condition.index()] = use_count[condition.index()].saturating_add(1);
            }
            Terminator::Switch { selector, .. } => {
                use_count[selector.index()] = use_count[selector.index()].saturating_add(1);
            }
            _ => {}
        }
        for e in b.terminator.edges() {
            use_count[e.exec.0.index()] = use_count[e.exec.0.index()].saturating_add(1);
        }
    }

    let mut work: Vec<ValueId> = maybe_dead.to_vec();
    while let Some(id) = work.pop() {
        let idx = id.index();
        if idx >= n || dead[idx] || pinned.is_value(id) {
            continue;
        }
        let v = &m.values[idx];
        match &v.op {
            Op::Loaded(EffectId(mem_id)) => {
                if use_count[idx] != 0 {
                    continue;
                }
                dead[idx] = true;
                if let Some(rem) = live_loaded_of_mem.get_mut(mem_id) {
                    *rem = rem.saturating_sub(1);
                }
                use_count[mem_id.index()] = use_count[mem_id.index()].saturating_sub(1);
                work.push(*mem_id);
            }
            Op::Mem(a) => {
                let readable = matches!(a.op, MemOp::Load | MemOp::Image(ImageOp::Load { .. } | ImageOp::GetResinfo));
                let t = v.op.traits();
                if !readable || t.volatile || t.derivative || t.helper_sensitive || leader_load_effects.contains(&id) {
                    continue;
                }
                if live_loaded_of_mem.get(&id).copied().unwrap_or(0) > 0 {
                    continue;
                }
                dead[idx] = true;
                effect_bypass[idx] = Some(a.after.0);
                replaced[idx] = Some(a.after.0);
                let paired_eff = paired && !host.is_lowered_serial_effect(id);
                let mut skipped_after = false;
                v.op.for_each_operand(|u| {
                    if !std::mem::replace(&mut skipped_after, true) {
                        return;
                    }
                    use_count[u.index()] = use_count[u.index()].saturating_sub(1);
                    if use_count[u.index()] == 0 {
                        work.push(u);
                    }
                    if paired_eff {
                        let hi = host.high_of(u);
                        if hi != u {
                            use_count[hi.index()] = use_count[hi.index()].saturating_sub(1);
                            if use_count[hi.index()] == 0 {
                                work.push(hi);
                            }
                        }
                    }
                });
            }
            _ => {
                if use_count[idx] != 0 || !is_pure_movable(host, pinned, id) {
                    continue;
                }
                dead[idx] = true;
                v.op.for_each_operand(|u| {
                    use_count[u.index()] = use_count[u.index()].saturating_sub(1);
                    if use_count[u.index()] == 0 {
                        work.push(u);
                    }
                });
            }
        }
    }

    (dead, replaced, effect_bypass)
}
