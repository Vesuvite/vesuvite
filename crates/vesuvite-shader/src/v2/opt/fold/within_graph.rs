use super::*;

pub(super) const RE_EXEC_ZERO: u8 = 1 << 0;
pub(super) const RE_EXEC_WIDE: u8 = 1 << 1;
pub(super) const RE_FULL_ZERO: u8 = 1 << 2;
pub(super) const RE_FULL_WIDE: u8 = 1 << 3;

/// Rule 4's shared reader-walk state: one stamp array for every walk, and each reached value's extra skip masks.
pub(super) struct Within<'a> {
    pub(super) m: &'a Module,
    pub(super) users: &'a Users,
    pub(super) place: &'a Placement,
    pub(super) masks: &'a SelectMasks,
    pub(super) graph: ReaderGraph,
    pub(super) branches: BranchReads<'a>,
    pub(super) writes: BufferWrites,
    pub(super) stamp: Vec<u32>,
    pub(super) mark: u32,
    pub(super) extra_inline: Vec<u64>,
    pub(super) extra_wide: FxMap<ValueId, Rc<[u64]>>,
    pub(super) extras_spilled: bool,
    pub(super) extras: Extras,
    pub(super) extra_cache: [(u32, u32, u64, bool); 32],
    pub(super) visited: Vec<ValueId>,
    pub(super) work: Vec<ValueId>,
    pub(super) fresh: Vec<ValueId>,
    pub(super) steered: Vec<ValueId>,
    pub(super) zero_parent: Vec<u32>,
    pub(super) verdicts: FxMap<(ValueId, ValueId), Verdict>,
    pub(super) verdict_x: Option<ValueId>,
    pub(super) verdict_bare: Option<u32>,
    pub(super) verdict_stamp: Vec<u32>,
    pub(super) verdict_val: Vec<u8>,
    pub(super) verdict_mark: u32,
    pub(super) exec_fail_zero: u8,
    pub(super) exec_fail_wide: u8,
    pub(super) persist_verdicts: bool,
    pub(super) bare_cache: FxMap<u64, bool>,
    pub(super) fresh_memo: FreshMemo,
    pub(super) wide_steps: usize,
    pub(super) probes: std::cell::Cell<usize>,
}

/// What `Within::phi_arm` and `Within::fresh_of_no` found, under the `mark` of the `Within` that did.
#[derive(Default)]
pub(super) struct FreshMemo {
    /// By `Users` edge: `mark << 32 | (skip mask + 1) << 1 | back arm`.
    pub(super) arms: Vec<u64>,
    /// By select: `mark << 32 | mask + 2`, or `| 0` for no mask and `| 1` for several.
    pub(super) nos: Vec<u64>,
    pub(super) mark: u32,
}

impl FreshMemo {
    /// Forgets everything: the module or its users may have changed since.
    pub(super) fn renew(&mut self, values: usize, edges: usize) {
        self.mark = self.mark.wrapping_add(1);
        if self.mark == 0 {
            self.arms.clear();
            self.nos.clear();
            self.mark = 1;
        }
        self.arms.resize(edges.max(self.arms.len()), 0);
        self.nos.resize(values.max(self.nos.len()), 0);
    }

    #[inline(always)]
    pub(super) fn known(&self, entry: u64) -> Option<u32> {
        ((entry >> 32) as u32 == self.mark).then_some(entry as u32)
    }
}

/// Reusable `Within` scratch buffers and verdicts retained across walks and candidate skips.
#[derive(Default)]
pub(super) struct WithinScratch {
    pub(super) stamp: Vec<u32>,
    pub(super) mark: u32,
    pub(super) extra_inline: Vec<u64>,
    pub(super) extra_wide: FxMap<ValueId, Rc<[u64]>>,
    pub(super) extras_spilled: bool,
    pub(super) extras: Extras,
    pub(super) extra_cache: [(u32, u32, u64, bool); 32],
    pub(super) visited: Vec<ValueId>,
    pub(super) work: Vec<ValueId>,
    pub(super) fresh: Vec<ValueId>,
    pub(super) steered: Vec<ValueId>,
    pub(super) zero_parent: Vec<u32>,
    pub(super) verdicts: FxMap<(ValueId, ValueId), Verdict>,
    pub(super) verdict_x: Option<ValueId>,
    pub(super) verdict_bare: Option<u32>,
    pub(super) verdict_stamp: Vec<u32>,
    pub(super) verdict_val: Vec<u8>,
    pub(super) verdict_mark: u32,
    pub(super) bare_cache: FxMap<u64, bool>,
    pub(super) fresh_memo: FreshMemo,
}

impl WithinScratch {
    pub(super) fn new(n: usize) -> Self {
        Self {
            stamp: vec![0; n],
            mark: 0,
            extra_inline: vec![0; n],
            extra_wide: FxMap::default(),
            extras_spilled: false,
            extras: Extras::default(),
            extra_cache: [(0, 0, 0, false); 32],
            visited: Vec::new(),
            work: Vec::new(),
            fresh: Vec::new(),
            steered: Vec::new(),
            zero_parent: vec![u32::MAX; n],
            verdicts: FxMap::default(),
            verdict_x: None,
            verdict_bare: None,
            verdict_stamp: vec![0; n],
            verdict_val: vec![0; n],
            verdict_mark: 0,
            bare_cache: FxMap::default(),
            fresh_memo: FreshMemo::default(),
        }
    }

    pub(super) fn reset(&mut self, n: usize) {
        if self.stamp.len() < n {
            self.stamp.resize(n, 0);
        }
        self.mark = self.mark.wrapping_add(1);
        if self.mark == 0 {
            self.stamp.fill(0);
            self.extra_cache.fill((0, 0, 0, false));
            self.mark = 1;
        }
        if self.extra_inline.len() < n {
            self.extra_inline.resize(n, 0);
        }
        debug_assert!(self.extra_inline.iter().all(|&b| b == 0));
        if self.extras_spilled {
            self.extra_wide.clear();
            self.extras_spilled = false;
        }
        self.extras.clear();
        self.visited.clear();
        self.work.clear();
        self.fresh.clear();
        self.steered.clear();
        if self.zero_parent.len() < n {
            self.zero_parent.resize(n, u32::MAX);
        }
        if !self.verdicts.is_empty() {
            self.verdicts.clear();
        }
        self.verdict_x = None;
        self.verdict_bare = None;
        if self.verdict_stamp.len() < n {
            self.verdict_stamp.resize(n, 0);
            self.verdict_val.resize(n, 0);
        }
        self.verdict_mark = self.verdict_mark.wrapping_add(1);
        if self.verdict_mark == 0 {
            self.verdict_stamp.fill(0);
            self.verdict_mark = 1;
        }
        if !self.bare_cache.is_empty() {
            self.bare_cache.clear();
        }
    }
}

/// Computes per-value must-fail flags and 1-byte `u_kind` tags in one pass over `m.values`.
pub(super) fn must_fail_and_kinds(m: &Module, users: &Users, branches: &BranchReads) -> (Vec<bool>, Vec<u8>) {
    let mut fails = Vec::new();
    let mut u_kind = Vec::new();
    let mut work = Vec::new();
    must_fail_and_kinds_into(m, users, branches, &mut fails, &mut u_kind, &mut work);
    (fails, u_kind)
}

#[inline(always)]
fn push_fail(v: ValueId, fails: &mut [bool], u_kind: &[u8], work: &mut Vec<ValueId>) {
    let vi = v.index();
    if vi < fails.len() && !fails[vi] {
        fails[vi] = true;
        if u_kind[vi] <= EDGE_SELECT {
            work.push(v);
        }
    }
}

pub(super) fn must_fail_and_kinds_into(
    m: &Module,
    users: &Users,
    branches: &BranchReads,
    fails: &mut Vec<bool>,
    u_kind: &mut Vec<u8>,
    work: &mut Vec<ValueId>,
) {
    let n = m.values.len();
    fails.clear();
    fails.extend_from_slice(&users.control);
    if fails.len() < n {
        fails.resize(n, false);
    }
    if !branches.heads.is_empty() {
        for &v in branches.heads.keys() {
            let vi = v.index();
            if vi < n {
                fails[vi] = false;
            }
        }
    }
    u_kind.clear();
    u_kind.resize(n, EDGE_OTHER);
    let fails_slice = &mut fails[..n];
    let u_kind_slice = &mut u_kind[..n];
    for (u, value) in m.values.iter().enumerate() {
        match &value.op {
            Op::Int(..)
            | Op::Fp(..)
            | Op::Cvt(..)
            | Op::Bitcast(_)
            | Op::Compose(_)
            | Op::Extract { .. }
            | Op::DescWord { .. }
            | Op::Descriptor(_) => u_kind_slice[u] = EDGE_FOLLOW,
            Op::Phi(_) | Op::DescriptorPhi(_) => u_kind_slice[u] = EDGE_PHI,
            Op::Select { .. } => u_kind_slice[u] = EDGE_SELECT,
            Op::Mask(op, _) => match op {
                MaskOp::And => u_kind_slice[u] = EDGE_AND,
                MaskOp::Ballot
                | MaskOp::LaneBit
                | MaskOp::FromBits
                | MaskOp::ToBits
                | MaskOp::Or
                | MaskOp::Xor
                | MaskOp::AndN2
                | MaskOp::OrN2
                | MaskOp::Not
                | MaskOp::Nand
                | MaskOp::Nor
                | MaskOp::Xnor => u_kind_slice[u] = EDGE_FOLLOW,
                _ => value.for_each_input(|v| {
                    let vi = v.index();
                    if vi < n {
                        fails_slice[vi] = true;
                    }
                }),
            },
            Op::Bits(_)
            | Op::Input(_)
            | Op::Slot(_)
            | Op::Sys(_)
            | Op::EntryEffect
            | Op::EntryExec
            | Op::Refused(_) => {
                if let Some(g) = value.guard {
                    let gi = g.0.index();
                    if gi < n {
                        fails_slice[gi] = true;
                    }
                }
            }
            _ => {
                fail_operands(m, ValueId(u as u32), |v| {
                    let vi = v.index();
                    if vi < n {
                        fails_slice[vi] = true;
                    }
                });
            }
        }
    }
    work.clear();
    for (v, (&f, &k)) in fails_slice.iter().zip(u_kind_slice.iter()).enumerate() {
        if f && k <= EDGE_SELECT {
            work.push(ValueId(v as u32));
        }
    }
    let u_kind_ro: &[u8] = u_kind_slice;
    while let Some(u) = work.pop() {
        let ui = u.index();
        let k = u_kind_ro[ui];
        let value = &m.values[ui];
        if k == EDGE_SELECT
            && let Op::Select { condition, yes, no } = value.op
        {
            push_fail(condition, fails_slice, u_kind_ro, work);
            push_fail(no, fails_slice, u_kind_ro, work);
            if let Some(g) = value.guard
                && (g.0 != yes || g.0 == condition || g.0 == no)
            {
                push_fail(g.0, fails_slice, u_kind_ro, work);
            }
            continue;
        }
        match &value.op {
            Op::Int(_, args) | Op::Fp(_, args, _) | Op::Cvt(_, args, _) | Op::Mask(_, args) => {
                for &v in args.as_slice() {
                    push_fail(v, fails_slice, u_kind_ro, work);
                }
                if let Some(g) = value.guard {
                    push_fail(g.0, fails_slice, u_kind_ro, work);
                }
            }
            Op::Extract { value: a, .. } | Op::Bitcast(a) | Op::DescWord { desc: a, .. } => {
                push_fail(*a, fails_slice, u_kind_ro, work);
                if let Some(g) = value.guard {
                    push_fail(g.0, fails_slice, u_kind_ro, work);
                }
            }
            Op::Phi(arms) => {
                for &(_, a) in arms {
                    push_fail(a, fails_slice, u_kind_ro, work);
                }
                if let Some(g) = value.guard {
                    push_fail(g.0, fails_slice, u_kind_ro, work);
                }
            }
            Op::Compose(parts) => {
                for &a in parts {
                    push_fail(a, fails_slice, u_kind_ro, work);
                }
                if let Some(g) = value.guard {
                    push_fail(g.0, fails_slice, u_kind_ro, work);
                }
            }
            _ => value.for_each_input(|v| push_fail(v, fails_slice, u_kind_ro, work)),
        }
    }
}

/// The current walk's extra masks, numbered in first-seen order so each route's cover is a bitset.
#[derive(Default)]
pub(super) struct Extras {
    /// By value: `(mark + 1, id)` when numbered in the current walk.
    ids: Vec<(u32, u32)>,
    mark: u32,
    pub(super) masks: Vec<ValueId>,
    /// Members with an `AndN2` source, which `implies_union` grows from.
    pub(super) grows: Vec<u64>,
}

impl Extras {
    pub(super) fn clear(&mut self) {
        if !self.masks.is_empty() {
            self.mark += 1;
            if self.mark == u32::MAX {
                self.ids.clear();
                self.mark = 0;
            }
            self.masks.clear();
            self.grows.clear();
        }
    }

    pub(super) fn id(&mut self, m: &Module, z: ValueId) -> usize {
        if self.ids.len() < m.values.len() {
            self.ids.resize(m.values.len(), (0, 0));
        }
        let (mark, i) = self.ids[z.index()];
        if mark == self.mark + 1 {
            return i as usize;
        }
        let i = self.masks.len();
        self.ids[z.index()] = (self.mark + 1, i as u32);
        self.masks.push(z);
        if self.grows.len() * 64 <= i {
            self.grows.push(0);
        }
        if and_n2(m, z).is_some() {
            self.grows[i / 64] |= 1 << (i % 64);
        }
        i
    }

    /// `ys` with `fresh` added up to `EXTRA_CAP` members, sharing `ys` when nothing is added.
    pub(super) fn with(&mut self, m: &Module, ys: Option<&Rc<[u64]>>, fresh: &[ValueId]) -> Option<Rc<[u64]>> {
        let mut grown: Option<Vec<u64>> = None;
        for &z in fresh {
            let set = grown.as_deref().or(ys.map(|ys| &**ys)).unwrap_or_default();
            if set.iter().map(|w| w.count_ones() as usize).sum::<usize>() >= EXTRA_CAP {
                break;
            }
            let i = self.id(m, z);
            if set.get(i / 64).is_some_and(|w| w >> (i % 64) & 1 != 0) {
                continue;
            }
            let set = grown.get_or_insert_with(|| ys.map_or_else(Vec::new, |ys| ys.to_vec()));
            if set.len() <= i / 64 {
                set.resize(i / 64 + 1, 0);
            }
            set[i / 64] |= 1 << (i % 64);
        }
        grown.map(Into::into).or_else(|| ys.cloned())
    }
}

/// `old & reach`: `None` when unchanged, else the narrower set (`None` when empty).
pub(super) fn meet(old: &[u64], reach: &[u64]) -> Option<Option<Rc<[u64]>>> {
    let kept = |i: usize| old[i] & reach.get(i).copied().unwrap_or(0);
    if (0..old.len()).all(|i| kept(i) == old[i]) {
        return None;
    }
    let narrower: Vec<u64> = (0..old.len()).map(kept).collect();
    Some(narrower.iter().any(|&w| w != 0).then(|| narrower.into()))
}

/// `(p, q)` of a cover member that is `p \ q` behind its retypes, which `grown_cover` may add `p` for.
pub(super) fn and_n2(m: &Module, c: ValueId) -> Option<(ValueId, ValueId)> {
    match &m.values[same_type_source(m, c).index()].op {
        Op::Mask(MaskOp::AndN2, args) => match args.as_slice() {
            &[p, q] => Some((p, q)),
            _ => None,
        },
        _ => None,
    }
}

/// Every mask `grown_cover` could add to `cover`: first operands of its `AndN2` members and of those it adds; `None`
/// past 64 of them.
pub(super) fn growth(m: &Module, cover: &[ValueId]) -> Option<Vec<ValueId>> {
    let mut added: Vec<ValueId> = Vec::new();
    let mut work: Vec<ValueId> = cover.to_vec();
    while let Some(c) = work.pop() {
        let Some((p, _)) = and_n2(m, c) else {
            continue;
        };
        if cover.contains(&p) || added.contains(&p) {
            continue;
        }
        if added.len() == 64 {
            return None;
        }
        added.push(p);
        work.push(p);
    }
    Some(added)
}

/// Indices of the set bits of `set`, ascending.
pub(super) fn bits(set: &[u64]) -> impl Iterator<Item = usize> + '_ {
    set.iter().enumerate().flat_map(|(i, &w)| {
        std::iter::successors((w != 0).then_some(w), |&w| (w & (w - 1) != 0).then_some(w & (w - 1)))
            .map(move |w| i * 64 + w.trailing_zeros() as usize)
    })
}

pub(super) const WIDE_UNKNOWN: u16 = 0;
pub(super) const WIDE_OVER: u16 = u16::MAX;

/// Values whose `Follow` closure alone passes `READER_BUDGET`, tested lazily over `Users` + `u_kind`.
#[derive(Default)]
pub(super) struct Wide {
    /// `0` = unknown, `1..=READER_BUDGET` = valid upper bound on `|R(v)|` (narrow), `u16::MAX` = wide (`> READER_BUDGET`).
    pub(super) bound: Vec<u16>,
    pub(super) stamp: Vec<u32>,
    pub(super) mark: u32,
    pub(super) work: Vec<ValueId>,
    pub(super) visited: Vec<ValueId>,
    pub(super) deferred: Vec<ValueId>,
}

impl Wide {
    pub(super) fn new(n: usize) -> Self {
        Self {
            bound: vec![WIDE_UNKNOWN; n],
            stamp: vec![0; n],
            mark: 0,
            work: Vec::new(),
            visited: Vec::new(),
            deferred: Vec::new(),
        }
    }

    pub(super) fn reset(&mut self, n: usize) {
        self.bound.clear();
        self.bound.resize(n, WIDE_UNKNOWN);
        if self.stamp.len() < n {
            self.stamp.resize(n, 0);
        }
        self.mark = self.mark.wrapping_add(1);
        if self.mark == 0 {
            self.stamp.fill(0);
            self.mark = 1;
        }
        self.work.clear();
        self.visited.clear();
        self.deferred.clear();
    }

    #[inline(always)]
    pub(super) fn is_known_wide(&self, root: ValueId) -> bool {
        self.bound[root.index()] == WIDE_OVER
    }

    pub(super) fn test(&mut self, m: &Module, users: &Users, u_kind: &[u8], root: ValueId) -> bool {
        let b = self.bound[root.index()];
        if b != WIDE_UNKNOWN {
            return b == WIDE_OVER;
        }
        self.mark = self.mark.wrapping_add(1);
        if self.mark == 0 {
            self.stamp.fill(0);
            self.mark = 1;
        }
        let mark = self.mark;
        self.stamp[root.index()] = mark;
        let mut seen = 1usize;
        let mut skipped_upper = 0usize;
        self.work.clear();
        self.work.push(root);
        self.visited.clear();
        self.visited.push(root);
        self.deferred.clear();
        let mut wide = false;
        'search: loop {
            while let Some(v) = self.work.pop() {
                for &u in users.of_value(v) {
                    let ui = u.index();
                    let k = u_kind[ui];
                    if k > EDGE_SELECT || self.stamp[ui] == mark {
                        continue;
                    }
                    if k == EDGE_SELECT && !is_follow_select(m, u, v) {
                        continue;
                    }
                    let ub = self.bound[ui];
                    if ub == WIDE_OVER {
                        wide = true;
                        break 'search;
                    }
                    self.stamp[ui] = mark;
                    if ub != WIDE_UNKNOWN {
                        skipped_upper += usize::from(ub);
                        self.deferred.push(u);
                    } else {
                        seen += 1;
                        if seen > READER_BUDGET {
                            wide = true;
                            break 'search;
                        }
                        self.visited.push(u);
                        self.work.push(u);
                    }
                }
            }
            if seen + skipped_upper <= READER_BUDGET {
                break;
            }
            let Some(d) = self.deferred.pop() else {
                wide = true;
                break;
            };
            skipped_upper -= usize::from(self.bound[d.index()]);
            seen += 1;
            if seen > READER_BUDGET {
                wide = true;
                break;
            }
            self.visited.push(d);
            self.work.push(d);
        }
        if wide {
            self.bound[root.index()] = WIDE_OVER;
            self.spread(m, u_kind, root);
        } else {
            let ub = (seen + skipped_upper) as u16;
            for &v in &self.visited {
                let slot = &mut self.bound[v.index()];
                if *slot == WIDE_UNKNOWN || ub < *slot {
                    *slot = ub;
                }
            }
        }
        wide
    }

    /// Every value reaching wide `root` over `Follow` edges holds its closure, so it is wide too.
    pub(super) fn spread(&mut self, m: &Module, u_kind: &[u8], root: ValueId) {
        self.work.clear();
        self.work.push(root);
        let bound_len = self.bound.len();
        while let Some(u) = self.work.pop() {
            let k = u_kind[u.index()];
            if k > EDGE_SELECT {
                continue;
            }
            let value = &m.values[u.index()];
            if k == EDGE_SELECT
                && let Op::Select { condition, yes, no } = value.op
            {
                for v in [condition, no] {
                    let vi = v.index();
                    if vi < bound_len && self.bound[vi] != WIDE_OVER {
                        self.bound[vi] = WIDE_OVER;
                        self.work.push(v);
                    }
                }
                if let Some(g) = value.guard
                    && (g.0 != yes || g.0 == condition || g.0 == no)
                {
                    let vi = g.0.index();
                    if vi < bound_len && self.bound[vi] != WIDE_OVER {
                        self.bound[vi] = WIDE_OVER;
                        self.work.push(g.0);
                    }
                }
                continue;
            }
            value.for_each_input(|v| {
                let vi = v.index();
                if vi < bound_len && self.bound[vi] != WIDE_OVER {
                    self.bound[vi] = WIDE_OVER;
                    self.work.push(v);
                }
            });
        }
    }
}

#[inline(always)]
fn push_re(v: ValueId, bits: u8, fails: &[bool], u_kind: &[u8], reaches_exec: &mut [u8], work: &mut Vec<ValueId>) {
    let vi = v.index();
    if vi < reaches_exec.len() && !fails[vi] {
        let old = reaches_exec[vi];
        let next = old | bits;
        if next != old {
            reaches_exec[vi] = next;
            if u_kind[vi] <= EDGE_SELECT {
                work.push(v);
            }
        }
    }
}

pub(super) fn compute_reaches_exec_into(
    m: &Module,
    skips: &SkipEdges,
    u_kind: &[u8],
    fails: &[bool],
    reaches_exec: &mut Vec<u8>,
    work: &mut Vec<ValueId>,
) -> (Option<ValueId>, Option<ValueId>) {
    let n = m.values.len();
    reaches_exec.clear();
    reaches_exec.resize(n, 0);
    work.clear();
    let full = ones(m.guest);
    let mut entry_exec: Option<ValueId> = None;
    let mut full_mask: Option<ValueId> = None;
    let re_slice = &mut reaches_exec[..n];
    for (u, value) in m.values.iter().enumerate() {
        let (lanes, derivative) = match &value.op {
            Op::EntryExec => {
                entry_exec.get_or_insert(ValueId(u as u32));
                continue;
            }
            Op::Mem(a) => {
                let t = value.op.traits();
                if t.wave_level {
                    continue;
                }
                (a.lanes.0, t.derivative)
            }
            Op::Io(io) => {
                let t = value.op.traits();
                if t.wave_level {
                    continue;
                }
                (io.lanes.0, t.derivative)
            }
            _ => continue,
        };
        let src = same_type_source(m, lanes);
        let bits = match m.values[src.index()].op {
            Op::EntryExec => {
                entry_exec.get_or_insert(src);
                RE_EXEC_ZERO | RE_EXEC_WIDE
            }
            Op::Bits(k) if k == full => {
                full_mask.get_or_insert(src);
                RE_FULL_ZERO | RE_FULL_WIDE
            }
            _ => continue,
        };
        let uid = ValueId(u as u32);
        if derivative {
            if let Op::Mem(a) = &value.op {
                for d in [a.descriptor, a.sampler].into_iter().flatten() {
                    if own_descriptor_read(m, uid, d).is_some() {
                        push_re(d, bits, fails, u_kind, re_slice, work);
                    }
                }
            }
        } else {
            value.for_each_input(|v| push_re(v, bits, fails, u_kind, re_slice, work));
        }
    }
    while let Some(u) = work.pop() {
        let ui = u.index();
        let bits = re_slice[ui];
        let k = u_kind[ui];
        let value = &m.values[ui];
        if k == EDGE_SELECT
            && let Op::Select { condition, yes, no } = value.op
        {
            let wide_only = bits & (RE_EXEC_WIDE | RE_FULL_WIDE);
            push_re(condition, bits, fails, u_kind, re_slice, work);
            if no == yes || no == condition {
                push_re(no, bits, fails, u_kind, re_slice, work);
            } else if wide_only != 0 {
                push_re(no, wide_only, fails, u_kind, re_slice, work);
            }
            if let Some(g) = value.guard
                && (g.0 != yes || g.0 == condition || g.0 == no)
            {
                let g_bits = if g.0 == no && g.0 != condition && g.0 != yes { wide_only } else { bits };
                if g_bits != 0 {
                    push_re(g.0, g_bits, fails, u_kind, re_slice, work);
                }
            }
            continue;
        }
        if k == EDGE_PHI {
            let wide_only = bits & (RE_EXEC_WIDE | RE_FULL_WIDE);
            match &value.op {
                Op::Phi(arms) => {
                    for &(edge, a) in arms {
                        let a_bits = if skips.mask(m, edge).is_none() { bits } else { wide_only };
                        if a_bits != 0 {
                            push_re(a, a_bits, fails, u_kind, re_slice, work);
                        }
                    }
                }
                Op::DescriptorPhi(arms) => {
                    for (edge, arm) in arms {
                        if let DescriptorArm::Bound(a) = *arm {
                            let a_bits = if skips.mask(m, *edge).is_none() { bits } else { wide_only };
                            if a_bits != 0 {
                                push_re(a, a_bits, fails, u_kind, re_slice, work);
                            }
                        }
                    }
                }
                _ => {}
            }
            if let Some(g) = value.guard {
                push_re(g.0, bits, fails, u_kind, re_slice, work);
            }
            continue;
        }
        match &value.op {
            Op::Int(_, args) | Op::Fp(_, args, _) | Op::Cvt(_, args, _) | Op::Mask(_, args) => {
                for &v in args.as_slice() {
                    push_re(v, bits, fails, u_kind, re_slice, work);
                }
                if let Some(g) = value.guard {
                    push_re(g.0, bits, fails, u_kind, re_slice, work);
                }
            }
            Op::Extract { value: a, .. } | Op::Bitcast(a) | Op::DescWord { desc: a, .. } => {
                push_re(*a, bits, fails, u_kind, re_slice, work);
                if let Some(g) = value.guard {
                    push_re(g.0, bits, fails, u_kind, re_slice, work);
                }
            }
            Op::Compose(parts) => {
                for &a in parts {
                    push_re(a, bits, fails, u_kind, re_slice, work);
                }
                if let Some(g) = value.guard {
                    push_re(g.0, bits, fails, u_kind, re_slice, work);
                }
            }
            _ => value.for_each_input(|v| push_re(v, bits, fails, u_kind, re_slice, work)),
        }
    }
    (entry_exec, full_mask)
}

pub(super) struct ReaderGraph {
    pub(super) cyclic: Rc<[bool]>,
    pub(super) into: Vec<Option<EdgeId>>,
    pub(super) skips: SkipEdges,
    pub(super) wide: Wide,
    pub(super) fails: Vec<bool>,
    pub(super) u_kind: Vec<u8>,
    pub(super) reaches_exec: Vec<u8>,
    pub(super) entry_exec: Option<ValueId>,
    pub(super) full_mask: Option<ValueId>,
}
