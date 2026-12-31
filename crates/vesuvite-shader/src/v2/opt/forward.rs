use super::super::cfg::Dominance;
use super::super::contracts::{Phase, V2Error, refuse};
use super::super::ir::{FxMap, FxSet, Module, Op, Ty, UseSite, ValueId};
use super::{Dirty, fold, pre_hoist, push, value_dirty_domain};
use std::cell::OnceCell;
use std::rc::Rc;

pub(in crate::v2) fn provenance_site(site: UseSite) -> bool {
    matches!(site, UseSite::ProvenanceIndex(_) | UseSite::DescArm(..))
}

/// Pending value replacements, applied in one sweep over every use site.
pub(in crate::v2) struct Forward {
    to: Vec<ValueId>,
    /// Replaced values that are removed, so provenance sites must follow too; `false` past the end.
    strict: Vec<bool>,
    /// `(user, operand)` uses that keep their operand.
    pinned: FxSet<(ValueId, ValueId)>,
    any: bool,
}

impl Forward {
    /// `len` is the arena size; the map grows on the first `set`, so a pass that forwards nothing allocates nothing.
    pub(super) fn new(_len: usize) -> Self {
        Self {
            to: Vec::new(),
            strict: Vec::new(),
            pinned: FxSet::default(),
            any: false,
        }
    }

    pub(super) fn any(&self) -> bool {
        self.any
    }

    /// `user` keeps reading `operand` itself wherever `operand` is forwarded.
    pub(super) fn pin(&mut self, user: ValueId, operand: ValueId) {
        self.pinned.insert((user, operand));
    }

    #[inline]
    pub(super) fn get(&self, mut v: ValueId) -> ValueId {
        while let Some(&next) = self.to.get(v.index()) {
            if next == v {
                break;
            }
            v = next;
        }
        v
    }

    /// Returns false when the replacement would close a cycle.
    pub(super) fn set(&mut self, from: ValueId, to: ValueId) -> bool {
        let to = self.get(to);
        if to == from {
            return false;
        }
        if self.to.len() <= from.index() {
            self.to.extend((self.to.len() as u32..=from.0).map(ValueId));
        }
        self.to[from.index()] = to;
        self.any = true;
        true
    }

    pub(super) fn set_strict(&mut self, from: ValueId, to: ValueId) -> bool {
        let ok = self.set(from, to);
        if ok {
            if self.strict.len() <= from.index() {
                self.strict.resize(from.index() + 1, false);
            }
            self.strict[from.index()] = true;
        }
        ok
    }

    /// Points every use of a forwarded value at its replacement, reporting each rewritten site.
    fn rewrite_uses(&self, m: &mut Module, mut rewrote: impl FnMut(UseSite)) {
        if !self.any {
            return;
        }
        let has_pinned = !self.pinned.is_empty();
        let forwarded = |v: ValueId| self.to.get(v.index()).is_some_and(|&next| next != v);
        let mut visit = |site: UseSite, v: &mut ValueId| {
            if !forwarded(*v) || (has_pinned && matches!(site, UseSite::Operand(user, _) if self.pinned.contains(&(user, *v)))) {
                return;
            }
            let strict = self.strict.get(v.index()).copied().unwrap_or(false);
            if strict || !provenance_site(site) {
                let to = self.get(*v);
                if to != *v {
                    *v = to;
                    rewrote(site);
                }
            }
        };
        // Few values read a forwarded one, so find them before paying for the use sites.
        let mut readers = Vec::new();
        for (i, v) in m.values.iter().enumerate() {
            let mut hit = false;
            v.for_each_input(|x| hit |= forwarded(x));
            if hit {
                readers.push(ValueId(i as u32));
            }
        }
        for id in readers {
            m.for_each_value_use_mut(id, &mut visit);
        }
        for_each_block_use_mut(m, visit);
    }

    /// Fold, GVN and select elision leave descriptor provenance operands untouched (F266); true when a use was rewritten.
    pub(super) fn apply(&self, m: &mut Module) -> bool {
        let mut any = false;
        self.rewrite_uses(m, |_| any = true);
        any
    }

    /// Like `apply`, returning the exact `Dirty` domains touched by rewritten use sites.
    pub(super) fn apply_tracked(&self, m: &mut Module) -> Dirty {
        self.apply_tracked_with_phi(m).0
    }

    /// Like `apply_tracked`, also reporting whether any `UseSite::PhiArm` was rewritten.
    pub(super) fn apply_tracked_with_phi(&self, m: &mut Module) -> (Dirty, bool) {
        self.apply_tracked_inner(m, None)
    }

    /// Like `apply_tracked`, also appending every touched value owner into `touched_out`.
    pub(super) fn apply_tracked_touched(&self, m: &mut Module, touched_out: &mut Vec<ValueId>) -> Dirty {
        self.apply_tracked_inner(m, Some(touched_out)).0
    }

    fn apply_tracked_inner(&self, m: &mut Module, mut touched_out: Option<&mut Vec<ValueId>>) -> (Dirty, bool) {
        let mut dirty = Dirty::NONE;
        let mut rewrote_phi_arm = false;
        let mut touched: Vec<ValueId> = Vec::new();
        self.rewrite_uses(m, |site| {
            dirty.set(Dirty::PURE);
            match site {
                UseSite::BlockExec(_) | UseSite::EdgeExec(_) => dirty.set(Dirty::MASKS.union(Dirty::CFG)),
                UseSite::Condition(_) => dirty.set(Dirty::MASKS.union(Dirty::CFG).union(Dirty::SELECTS)),
                UseSite::Guard(owner) | UseSite::MemLanes(owner) | UseSite::MemGuard(owner) => {
                    dirty.set(Dirty::MASKS.union(Dirty::LOADS));
                    touched.push(owner);
                }
                UseSite::Operand(owner, _) => touched.push(owner),
                UseSite::PhiArm(owner, _) => {
                    rewrote_phi_arm = true;
                    touched.push(owner);
                }
                UseSite::DescArm(owner, _) | UseSite::ProvenanceIndex(owner) => {
                    dirty.set(Dirty::LOADS.union(Dirty::WRITES));
                    touched.push(owner);
                }
            }
        });
        for owner in touched {
            dirty.set(value_dirty_domain(&m.values[owner.index()]));
            if let Some(out) = touched_out.as_deref_mut() {
                out.push(owner);
            }
        }
        (dirty, rewrote_phi_arm)
    }
}

/// `Module::for_each_use_mut` over the block-level sites alone: with the arena taken out there is nothing else to visit.
fn for_each_block_use_mut(m: &mut Module, f: impl FnMut(UseSite, &mut ValueId)) {
    let values = std::mem::take(&mut m.values);
    m.for_each_use_mut(f);
    m.values = values;
}

/// Delete `dead` values and renumber the arena; refuses if a live use still names a dead value.
pub(in crate::v2) fn remove(m: &mut Module, dead: &[bool]) -> Result<bool, V2Error> {
    Ok(remove_mapped(m, dead)?.is_some())
}

/// `remove`, returning each old value's new index (`u32::MAX` when removed), or `None` when nothing was dead.
pub(in crate::v2) fn remove_mapped(m: &mut Module, dead: &[bool]) -> Result<Option<Vec<u32>>, V2Error> {
    let Some(first) = dead.iter().position(|&d| d) else {
        return Ok(None);
    };
    let n = m.values.len();
    let mut index: Vec<u32> = Vec::with_capacity(n);
    index.extend(0..first.min(n) as u32);
    let mut next = index.len() as u32;
    for i in index.len()..n {
        let is_dead = dead.get(i).copied().unwrap_or(false);
        index.push(if is_dead { u32::MAX } else { next });
        next += u32::from(!is_dead);
    }
    let mut dangling = false;
    let mut renumber = |v: &mut ValueId| match index.get(v.index()) {
        Some(&n) if n != u32::MAX => *v = ValueId(n),
        _ => dangling = true,
    };
    for (i, &new) in index.iter().enumerate() {
        if new != u32::MAX {
            m.for_each_value_use_mut(ValueId(i as u32), |_, v| renumber(v));
        }
    }
    for_each_block_use_mut(m, |_, v| renumber(v));
    if dangling {
        return Err(refuse(Phase::Optimize, "removed value still used"));
    }
    crate::v2::births::compacted(&index);
    let mut at = index.iter();
    m.values.retain(|_| at.next().is_some_and(|&n| n != u32::MAX));
    for b in &mut m.blocks {
        b.instructions.retain_mut(|v| match index[v.index()] {
            u32::MAX => false,
            n => {
                *v = ValueId(n);
                true
            }
        });
    }
    Ok(Some(index))
}

/// Dominator tree with a preorder over reachable blocks followed by the unreachable ones.
pub(in crate::v2) struct Tree {
    pub dom: Rc<Dominance>,
    pub preorder: Vec<usize>,
    pub children: Vec<Vec<usize>>,
    cyclic: OnceCell<Rc<[bool]>>,
    frontiers: OnceCell<(Vec<Vec<usize>>, bool)>,
    pre_hoist_cfg: OnceCell<pre_hoist::CfgCache>,
    cfg_reach: OnceCell<Option<Rc<fold::CfgReach>>>,
}

impl Tree {
    pub(super) fn of(m: &Module) -> Self {
        let dom = Rc::new(Dominance::forward(m));
        let n = m.blocks.len();
        let mut children = vec![Vec::new(); n];
        for b in 0..n {
            if let Some(d) = dom.idom(b).filter(|_| dom.reachable(b) && b != m.entry.0) {
                children[d].push(b);
            }
        }
        let mut preorder = Vec::with_capacity(n);
        let mut stack = vec![m.entry.0];
        while let Some(b) = stack.pop() {
            preorder.push(b);
            stack.extend(children[b].iter().rev().copied());
        }
        preorder.extend((0..n).filter(|&b| !dom.reachable(b)));
        Self {
            dom,
            preorder,
            children,
            cyclic: OnceCell::new(),
            frontiers: OnceCell::new(),
            pre_hoist_cfg: OnceCell::new(),
            cfg_reach: OnceCell::new(),
        }
    }

    pub(super) fn cfg_reach(&self, m: &Module) -> Option<Rc<fold::CfgReach>> {
        self.cfg_reach.get_or_init(|| fold::CfgReach::of(m)).clone()
    }

    pub(super) fn cyclic(&self, m: &Module) -> &[bool] {
        self.cyclic.get_or_init(|| Rc::from(cyclic_blocks(m)))
    }

    pub(super) fn cyclic_rc(&self, m: &Module) -> Rc<[bool]> {
        self.cyclic.get_or_init(|| Rc::from(cyclic_blocks(m))).clone()
    }

    pub(super) fn frontiers(&self, m: &Module) -> (&[Vec<usize>], bool) {
        let (f, entry_is_loop) = self.frontiers.get_or_init(|| {
            let frontier = self.dom.frontiers(m);
            let mut entry_is_loop = false;
            for b in 0..m.blocks.len() {
                if self.dom.reachable(b) && m.blocks[b].terminator.edges().any(|e| e.to.0 == m.entry.0) {
                    entry_is_loop = true;
                    break;
                }
            }
            (frontier, entry_is_loop)
        });
        (f, *entry_is_loop)
    }

    pub(super) fn pre_hoist_cfg(&self, m: &Module) -> &pre_hoist::CfgCache {
        self.pre_hoist_cfg.get_or_init(|| pre_hoist::CfgCache::compute(m, self))
    }
}

/// Bits constants interned at the start of the entry block, indexed lazily on first `get`.
pub(in crate::v2) struct Consts {
    known: FxMap<(Ty, u64), ValueId>,
    /// Every constant handed out, new or reused, in first-handed order; an existing one may sit after a forwarded use.
    handed: Vec<ValueId>,
    handed_set: FxSet<ValueId>,
    populated: bool,
}

impl Consts {
    pub(super) fn of(_m: &Module) -> Self {
        Self {
            known: FxMap::default(),
            handed: Vec::new(),
            handed_set: FxSet::default(),
            populated: false,
        }
    }

    pub(super) fn get(&mut self, m: &mut Module, ty: Ty, bits: u64) -> ValueId {
        if !self.populated {
            self.populated = true;
            for &id in &m.blocks[m.entry.0].instructions {
                let v = &m.values[id.index()];
                if let (Op::Bits(k), None) = (&v.op, v.guard) {
                    self.known.entry((v.ty, *k)).or_insert(id);
                }
            }
        }
        let id = match self.known.get(&(ty, bits)) {
            Some(&id) => id,
            None => {
                let id = push(m, 0, ty, Op::Bits(bits));
                self.known.insert((ty, bits), id);
                id
            }
        };
        if self.handed_set.insert(id) {
            self.handed.push(id);
        }
        id
    }

    /// Place every handed-out constant right after the entry block's leading phis, so it dominates all uses.
    pub(super) fn place(self, m: &mut Module) {
        if self.handed.is_empty() {
            return;
        }
        let entry = &mut m.blocks[m.entry.0].instructions;
        entry.retain(|v| !self.handed_set.contains(v));
        let at = entry
            .iter()
            .position(|v| !matches!(m.values[v.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)))
            .unwrap_or(entry.len());
        entry.splice(at..at, self.handed);
    }
}

pub(in crate::v2) fn nth_succ(term: &super::super::cfg::Terminator, k: usize) -> Option<usize> {
    match term {
        super::super::cfg::Terminator::Jump(e)
        | super::super::cfg::Terminator::Break(e)
        | super::super::cfg::Terminator::Continue(e) => (k == 0).then_some(e.to.0),
        super::super::cfg::Terminator::If { yes, no, .. } => match k {
            0 => Some(yes.to.0),
            1 => Some(no.to.0),
            _ => None,
        },
        super::super::cfg::Terminator::Switch { default, cases, .. } => {
            if k == 0 {
                Some(default.to.0)
            } else {
                cases.get(k - 1).map(|(_, e)| e.to.0)
            }
        }
        super::super::cfg::Terminator::Return => None,
    }
}

/// Blocks on some CFG cycle (a non-trivial strongly connected component or a self loop): iterative Tarjan.
pub(in crate::v2) fn cyclic_blocks(m: &Module) -> Vec<bool> {
    let n = m.blocks.len();
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut on = vec![false; n];
    let mut stack = Vec::new();
    let mut calls = Vec::new();
    let mut cyclic = vec![false; n];
    let mut next = 0;
    for root in 0..n {
        if index[root] != usize::MAX {
            continue;
        }
        calls.push((root, 0usize));
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root);
        on[root] = true;
        while let Some((b, k)) = calls.last_mut() {
            let b = *b;
            if let Some(s) = nth_succ(&m.blocks[b].terminator, *k) {
                *k += 1;
                if s == b {
                    cyclic[b] = true;
                }
                if index[s] == usize::MAX {
                    index[s] = next;
                    low[s] = next;
                    next += 1;
                    stack.push(s);
                    on[s] = true;
                    calls.push((s, 0));
                } else if on[s] {
                    low[b] = low[b].min(index[s]);
                }
                continue;
            }
            calls.pop();
            if let Some(&(p, _)) = calls.last() {
                low[p] = low[p].min(low[b]);
            }
            if low[b] == index[b] {
                let pos = stack.iter().rposition(|&x| x == b).unwrap_or(0);
                let multi = stack.len() - pos > 1;
                for &x in &stack[pos..] {
                    on[x] = false;
                    if multi {
                        cyclic[x] = true;
                    }
                }
                stack.truncate(pos);
            }
        }
    }
    cyclic
}
