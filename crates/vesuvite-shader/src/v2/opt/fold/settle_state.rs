use super::*;

/// Reusable scratch buffers for `elide_masked_selects_tracked` and `must_fail_and_kinds_into`.
#[derive(Default)]
pub(super) struct Rule4Scratch {
    pub(super) blocks: Vec<usize>,
    pub(super) fails: Vec<bool>,
    pub(super) u_kind: Vec<u8>,
    pub(super) reaches_exec: Vec<u8>,
    pub(super) fail_work: Vec<ValueId>,
    pub(super) wide: Wide,
    pub(super) within: WithinScratch,
}

/// Persistent caches and scratch buffers shared across all of `Optimize::run`.
pub(in crate::v2::opt) struct SettleState {
    pub(super) loops: Option<Loops>,
    pub(super) ne_cache: NonemptyCache,
    pub(super) sole_entries: Option<Vec<Option<EdgeId>>>,
    pub(super) skip_edges: Option<SkipEdges>,
    pub(super) select_masks: Option<SelectMasks>,
    pub(super) branch_skips: Option<Skips>,
    pub(super) users: Option<Rc<Users>>,
    pub(super) users_pool: Option<Users>,
    pub(super) users_scratch: UsersScratch,
    pub(super) uni: UniformCache,
    pub(super) writes: Option<super::super::gvn::WriteSummary>,
    pub(super) gvn_scratch: super::super::gvn::GvnScratch,
    pub(super) demand_scratch: super::super::demand_mask::DemandScratch,
    pub(super) local_foldable: Vec<ValueId>,
    pub(super) local_dirty: Vec<u8>,
    pub(super) local_work_stamp: Vec<u32>,
    pub(super) local_work_hops: Vec<u8>,
    pub(super) local_work_mark: u32,
    pub(super) rule4_scratch: Option<Rule4Scratch>,
    pub(super) rule4_settled: Vec<u8>,
    pub(super) rule4_settled_count: usize,
    pub(super) rule4_clean: bool,
    pub(super) un_settle_work: Vec<ValueId>,
    pub(super) un_settle_seen: Vec<u32>,
    pub(super) un_settle_mark: u32,
    pub(super) reconstruct_blocked_by_escape: bool,
    pub(super) no_wide_scalar_loads: bool,
    pub(super) no_fetch_inactive: bool,
    pub(super) no_ballot_eq: bool,
    pub(super) empty_masks_clean: bool,
}

impl SettleState {
    pub(in crate::v2::opt) fn new() -> Self {
        Self {
            loops: None,
            ne_cache: NonemptyCache::default(),
            sole_entries: None,
            skip_edges: None,
            select_masks: None,
            branch_skips: None,
            users: None,
            users_pool: None,
            users_scratch: UsersScratch::default(),
            uni: UniformCache::default(),
            writes: None,
            gvn_scratch: super::super::gvn::GvnScratch::default(),
            demand_scratch: super::super::demand_mask::DemandScratch::default(),
            local_foldable: Vec::new(),
            local_dirty: Vec::new(),
            local_work_stamp: Vec::new(),
            local_work_hops: Vec::new(),
            local_work_mark: 0,
            rule4_scratch: None,
            rule4_settled: Vec::new(),
            rule4_settled_count: 0,
            rule4_clean: false,
            un_settle_work: Vec::new(),
            un_settle_seen: Vec::new(),
            un_settle_mark: 0,
            reconstruct_blocked_by_escape: false,
            no_wide_scalar_loads: false,
            no_fetch_inactive: false,
            no_ballot_eq: false,
            empty_masks_clean: false,
        }
    }

    pub(super) fn recycle_users(&mut self) {
        if let Some(u) = self.users.take()
            && let Ok(owned) = Rc::try_unwrap(u)
        {
            self.users_pool = Some(owned);
        }
    }

    pub(super) fn recycle_users_rc(&mut self, u: Rc<Users>) {
        if let Ok(owned) = Rc::try_unwrap(u) {
            self.users_pool = Some(owned);
        }
    }

    pub(super) fn build_users(&mut self, m: &Module) -> Rc<Users> {
        let mut u = self.users_pool.take().unwrap_or_default();
        u.rebuild(m, &mut self.users_scratch);
        Rc::new(u)
    }

    pub(super) fn clear_rule4_settled(&mut self) {
        if self.rule4_settled_count > 0 {
            self.rule4_settled.fill(0);
            self.rule4_settled_count = 0;
        }
    }

    pub(in crate::v2::opt) fn has_rule4_settled(&self) -> bool {
        self.rule4_settled_count > 0
    }

    pub(in crate::v2::opt) fn is_rule4_clean(&self) -> bool {
        self.rule4_clean
    }

    pub(in crate::v2::opt) fn set_rule4_clean(&mut self) {
        self.rule4_clean = true;
    }

    pub(super) fn no_ballot_eq(&self) -> bool {
        self.no_ballot_eq
    }

    pub(super) fn set_no_ballot_eq(&mut self) {
        self.no_ballot_eq = true;
    }

    pub(in crate::v2::opt) fn is_empty_masks_clean(&self) -> bool {
        self.empty_masks_clean
    }

    pub(in crate::v2::opt) fn mark_empty_masks_clean(&mut self) {
        self.empty_masks_clean = true;
    }

    /// Invalidates all CFG- and value-dependent caches after a CFG edit while keeping all scratch capacities warm.
    pub(in crate::v2::opt) fn note_cfg_changed(&mut self) {
        self.loops = None;
        self.ne_cache.invalidate_cfg();
        self.sole_entries = None;
        self.skip_edges = None;
        self.select_masks = None;
        self.branch_skips = None;
        self.recycle_users();
        self.uni.clear();
        self.writes = None;
        self.clear_rule4_settled();
        self.rule4_clean = false;
        self.reconstruct_blocked_by_escape = false;
        self.no_wide_scalar_loads = false;
        self.no_fetch_inactive = false;
        self.no_ballot_eq = false;
        self.empty_masks_clean = false;
    }

    /// Invalidates only condition-sensitive caches (`Pruned::Conditions`) while keeping CFG caches and scratch warm.
    pub(in crate::v2::opt) fn note_conditions_changed(&mut self) {
        self.ne_cache.invalidate();
        self.skip_edges = None;
        self.select_masks = None;
        self.recycle_users();
        self.uni.clear();
        self.clear_rule4_settled();
        self.rule4_clean = false;
        self.reconstruct_blocked_by_escape = false;
        self.no_ballot_eq = false;
        self.empty_masks_clean = false;
    }

    pub(super) fn un_settle_from(&mut self, m: &Module, seeds: impl IntoIterator<Item = ValueId>) {
        if self.rule4_settled_count == 0 {
            return;
        }
        let n = m.values.len();
        if self.un_settle_seen.len() < n {
            self.un_settle_seen.resize(n, 0);
        }
        self.un_settle_mark = self.un_settle_mark.wrapping_add(1);
        if self.un_settle_mark == 0 {
            self.un_settle_seen.fill(0);
            self.un_settle_mark = 1;
        }
        let mark = self.un_settle_mark;
        self.un_settle_work.clear();
        for s in seeds {
            let idx = s.index();
            if idx < n && self.un_settle_seen[idx] != mark {
                self.un_settle_seen[idx] = mark;
                self.un_settle_work.push(s);
            }
        }
        while let Some(v) = self.un_settle_work.pop() {
            let idx = v.index();
            if let Some(slot) = self.rule4_settled.get_mut(idx)
                && *slot != 0
            {
                *slot = 0;
                self.rule4_settled_count -= 1;
                if self.rule4_settled_count == 0 {
                    break;
                }
            }
            m.values[idx].for_each_input(|x| {
                let xi = x.index();
                // Never walk backward through Ty::Effect chains: data/descriptor reader cones never cross Mem::after.
                if xi < n && m.values[xi].ty != Ty::Effect && self.un_settle_seen[xi] != mark {
                    self.un_settle_seen[xi] = mark;
                    self.un_settle_work.push(x);
                }
            });
        }
    }

    pub(in crate::v2::opt) fn un_settle_cone(&mut self, m: &Module, seeds: &[ValueId]) {
        if !seeds.is_empty() {
            self.un_settle_from(m, seeds.iter().copied());
        }
    }

    pub(in crate::v2::opt) fn un_settle_dead_cones(&mut self, m: &Module, dead: &[bool]) {
        if self.rule4_settled_count == 0 {
            return;
        }
        self.un_settle_from(
            m,
            dead.iter().enumerate().filter_map(|(i, &is_dead)| is_dead.then_some(ValueId(i as u32))),
        );
    }

    pub(super) fn note_dirty_core(&mut self, dirty: Dirty, compacted: bool) {
        if compacted || dirty.intersects(Dirty::MASKS.union(Dirty::CFG)) {
            self.loops = None;
            self.skip_edges = None;
            if dirty.intersects(Dirty::CFG) {
                self.ne_cache.invalidate_cfg();
            } else {
                self.ne_cache.invalidate();
            }
        }
        if compacted || dirty.intersects(Dirty::MASKS.union(Dirty::PURE).union(Dirty::CFG)) {
            self.select_masks = None;
        }
        if dirty.intersects(Dirty::MASKS.union(Dirty::CFG)) {
            self.no_ballot_eq = false;
            self.empty_masks_clean = false;
        }
        if compacted || !dirty.is_empty() {
            self.recycle_users();
            self.uni.clear();
            self.rule4_clean = false;
        }
        if dirty.intersects(Dirty::WRITES.union(Dirty::CFG))
            || (dirty.intersects(Dirty::LOADS)
                && self.writes.as_ref().is_some_and(super::super::gvn::WriteSummary::has_dynamic_image_write))
        {
            self.writes = None;
        }
        if dirty.intersects(Dirty::CFG) {
            self.sole_entries = None;
            self.branch_skips = None;
            self.no_fetch_inactive = false;
        }
        if dirty.intersects(Dirty::LOADS.union(Dirty::WRITES).union(Dirty::CFG)) {
            self.no_wide_scalar_loads = false;
        }
    }

    pub(in crate::v2::opt) fn note_dirty(&mut self, dirty: Dirty, compacted: bool) {
        self.note_dirty_core(dirty, compacted);
        if compacted || !dirty.is_empty() {
            self.clear_rule4_settled();
        }
    }

    pub(in crate::v2::opt) fn note_dirty_with_seeds(&mut self, m: &Module, dirty: Dirty, compacted: bool, seeds: &[ValueId]) {
        if compacted || dirty.intersects(Dirty::MASKS.union(Dirty::CFG).union(Dirty::WRITES)) {
            self.note_dirty(dirty, compacted);
        } else {
            self.note_dirty_core(dirty, false);
            self.un_settle_cone(m, seeds);
        }
    }

    pub(in crate::v2::opt) fn note_dirty_compact(&mut self, dirty: Dirty, remap: &[u32], new_len: usize) {
        debug_assert!(!dirty.intersects(Dirty::MASKS.union(Dirty::CFG)));
        self.loops = None;
        self.select_masks = None;
        self.ne_cache.remap_on_compact(remap, new_len);
        self.recycle_users();
        self.uni.clear();
        self.rule4_clean = false;
        if dirty.intersects(Dirty::WRITES)
            || (dirty.intersects(Dirty::LOADS)
                && self.writes.as_ref().is_some_and(super::super::gvn::WriteSummary::has_dynamic_image_write))
        {
            self.writes = None;
        }
        if dirty.intersects(Dirty::LOADS.union(Dirty::WRITES)) {
            self.no_wide_scalar_loads = false;
        }
        if let Some(skips) = &mut self.skip_edges {
            skips.remap(remap);
        }
        if self.rule4_settled_count > 0 {
            let mut next = vec![0u8; new_len];
            let mut count = 0usize;
            for (old, &flag) in self.rule4_settled.iter().enumerate() {
                if flag != 0
                    && let Some(&new_id) = remap.get(old)
                    && new_id != u32::MAX
                    && (new_id as usize) < new_len
                {
                    next[new_id as usize] = 1;
                    count += 1;
                }
            }
            self.rule4_settled = next;
            self.rule4_settled_count = count;
        } else {
            self.rule4_settled.clear();
        }
    }

    #[cfg(test)]
    pub(in crate::v2::opt) fn note_mutation(&mut self) {
        self.note_dirty(Dirty::ALL, true);
    }

    pub(in crate::v2::opt) fn take_loops(&mut self, m: &Module, tree: &Tree) -> Loops {
        self.loops.take().unwrap_or_else(|| Loops::with_tree(m, tree))
    }

    pub(in crate::v2::opt) fn put_loops(&mut self, loops: Loops) {
        self.loops = Some(loops);
    }

    pub(in crate::v2::opt) fn get_users(&mut self, m: &Module) -> &Users {
        if self.users.is_none() {
            let u = self.build_users(m);
            self.users = Some(u);
        }
        self.users.as_deref().expect("users populated")
    }

    pub(in crate::v2::opt) fn take_users(&mut self, m: &Module) -> Rc<Users> {
        self.users.take().unwrap_or_else(|| self.build_users(m))
    }

    pub(super) fn take_cached_users(&mut self) -> Option<Rc<Users>> {
        self.users.take()
    }

    pub(in crate::v2::opt) fn take_users_recycle(&mut self) -> (Option<Rc<Users>>, Option<Users>, UsersScratch) {
        (self.users.take(), self.users_pool.take(), std::mem::take(&mut self.users_scratch))
    }

    pub(in crate::v2::opt) fn put_users_recycle(&mut self, users: Option<Rc<Users>>, pool: Option<Users>, scratch: UsersScratch) {
        self.users = users;
        if pool.is_some() {
            self.users_pool = pool;
        }
        self.users_scratch = scratch;
    }

    pub(in crate::v2::opt) fn put_users(&mut self, users: Rc<Users>) {
        self.users = Some(users);
    }

    pub(in crate::v2::opt) fn take_gvn_scratch(&mut self) -> super::super::gvn::GvnScratch {
        std::mem::take(&mut self.gvn_scratch)
    }

    pub(in crate::v2::opt) fn put_gvn_scratch(&mut self, scratch: super::super::gvn::GvnScratch) {
        self.gvn_scratch = scratch;
    }

    pub(in crate::v2::opt) fn take_demand_scratch(&mut self) -> super::super::demand_mask::DemandScratch {
        std::mem::take(&mut self.demand_scratch)
    }

    pub(in crate::v2::opt) fn put_demand_scratch(&mut self, scratch: super::super::demand_mask::DemandScratch) {
        self.demand_scratch = scratch;
    }

    pub(in crate::v2::opt) fn get_writes(&mut self, m: &Module, tree: &Tree) -> &super::super::gvn::WriteSummary {
        self.writes.get_or_insert_with(|| super::super::gvn::WriteSummary::scan(m, tree))
    }

    pub(in crate::v2::opt) fn reconstruct_blocked_by_escape(&self) -> bool {
        self.reconstruct_blocked_by_escape
    }

    pub(in crate::v2::opt) fn no_wide_scalar_loads(&self) -> bool {
        self.no_wide_scalar_loads
    }

    pub(in crate::v2::opt) fn set_no_wide_scalar_loads(&mut self) {
        self.no_wide_scalar_loads = true;
    }
}
