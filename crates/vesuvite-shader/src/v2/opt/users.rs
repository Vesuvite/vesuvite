use super::super::cfg::Dominance;
use super::super::ir::{Module, Op, ValueId};
use super::fold;
use std::rc::Rc;

/// Where each placed value lives, with the dominator tree to compare placements.
pub(in crate::v2) struct Placement {
    pub(super) block: Rc<Vec<usize>>,
    dom: Rc<Dominance>,
    /// Loop-invariance memo for mask proofs over this snapshot.
    pub(in crate::v2) loops: fold::Loops,
}

impl Placement {
    pub(in crate::v2) fn of(m: &Module) -> Self {
        let mut block = vec![usize::MAX; m.values.len()];
        for (b, blk) in m.blocks.iter().enumerate() {
            for &id in &blk.instructions {
                block[id.index()] = b;
            }
        }
        let block = Rc::new(block);
        let dom = Rc::new(Dominance::forward(m));
        let loops = fold::Loops::with_dom_and_blocks(dom.clone(), block.clone());
        Self { block, dom, loops }
    }

    pub(super) fn with_dom_and_loops(m: &Module, dom: Rc<Dominance>, loops: fold::Loops) -> Self {
        let block = match loops.blocks_rc().filter(|b| b.len() == m.values.len()) {
            Some(existing) => existing,
            None => {
                let mut block = vec![usize::MAX; m.values.len()];
                for (b, blk) in m.blocks.iter().enumerate() {
                    for &id in &blk.instructions {
                        block[id.index()] = b;
                    }
                }
                let rc = Rc::new(block);
                loops.set_blocks(rc.clone());
                rc
            }
        };
        Self { block, dom, loops }
    }

    pub(super) fn with_block_dom_loops(block: Rc<Vec<usize>>, dom: Rc<Dominance>, loops: fold::Loops) -> Self {
        loops.set_blocks(block.clone());
        Self { block, dom, loops }
    }

    pub(super) fn into_parts(self) -> (Rc<Vec<usize>>, fold::Loops) {
        (self.block, self.loops)
    }

    pub(in crate::v2) fn rpo(&self, block: usize) -> usize {
        self.dom.rpo(block)
    }

    /// The immediate dominator of block `b`.
    pub(in crate::v2) fn idom(&self, b: usize) -> Option<usize> {
        self.dom.idom(b)
    }

    /// `v` is placed in a block that dominates `at`, so `at` and its successors may still read it.
    #[inline]
    pub(in crate::v2) fn dominates_here(&self, v: ValueId, at: usize) -> bool {
        self.block.get(v.index()).is_some_and(|&b| b != usize::MAX && self.dom.dominates(b, at))
    }

    /// `v` is placed in a block strictly dominating `user`'s, so a loop headed there never redefines it.
    #[inline]
    pub(in crate::v2) fn invariant_at(&self, v: ValueId, user: ValueId) -> bool {
        let (Some(&b), Some(&at)) = (self.block.get(v.index()), self.block.get(user.index())) else {
            return false;
        };
        b != usize::MAX && at != usize::MAX && b != at && self.dom.dominates(b, at)
    }

    /// `v` reaches phi `user` over a back edge, where a reader's lane mask is a later instance.
    #[inline]
    pub(in crate::v2) fn back_arm(&self, m: &Module, user: ValueId, v: ValueId) -> bool {
        let Op::Phi(arms) = &m.values[user.index()].op else {
            return false;
        };
        let at = self.block[user.index()];
        arms.iter()
            .any(|&(e, a)| a == v && (at == usize::MAX || self.dom.dominates(at, e.from.0)))
    }
}

/// Reusable scratch buffers for `Users::rebuild`, retained in `SettleState` across rebuilds.
#[derive(Default)]
pub(in crate::v2) struct UsersScratch {
    /// The last user recorded for each value, so a repeated operand counts once.
    last: Vec<u32>,
    /// `(used, user)`, users ascending.
    edges: Vec<(u32, u32)>,
}

/// Users of each value, plus whether a block-level site (exec, condition, edge) reads it.
#[derive(Default)]
pub(in crate::v2) struct Users {
    /// `flat[starts[v]..starts[v + 1]]`: the distinct users of `v`, ascending.
    starts: Vec<u32>,
    flat: Vec<ValueId>,
    pub control: Vec<bool>,
}

impl Users {
    pub(in crate::v2) fn of(m: &Module) -> Self {
        let mut u = Self::default();
        let mut scratch = UsersScratch::default();
        u.rebuild(m, &mut scratch);
        u
    }

    pub(super) fn rebuild(&mut self, m: &Module, scratch: &mut UsersScratch) {
        let n = m.values.len();
        self.control.clear();
        self.control.resize(n, false);
        self.starts.clear();
        // Counted two past `v` and prefix-summed, slot `v + 1` serves as row `v`'s fill cursor and ends up as its end.
        self.starts.resize(n + 2, 0);
        scratch.last.clear();
        scratch.last.resize(n, u32::MAX);
        scratch.edges.clear();
        let starts = self.starts.as_mut_slice();
        for (user, v) in m.values.iter().enumerate() {
            let user = user as u32;
            v.for_each_input(|used| {
                if let Some(last) = scratch.last.get_mut(used.index())
                    && *last != user
                {
                    *last = user;
                    starts[used.index() + 2] += 1;
                    scratch.edges.push((used.0, user));
                }
            });
        }
        let mut total = 0u32;
        for s in self.starts.iter_mut() {
            total += *s;
            *s = total;
        }
        self.flat.clear();
        self.flat.resize(total as usize, ValueId(0));
        for &(used, user) in &scratch.edges {
            let at = &mut self.starts[used as usize + 1];
            self.flat[*at as usize] = ValueId(user);
            *at += 1;
        }
        self.starts.truncate(n + 1);
        for b in &m.blocks {
            let mut mark = |v: ValueId| {
                if let Some(c) = self.control.get_mut(v.index()) {
                    *c = true;
                }
            };
            mark(b.exec.0);
            match &b.terminator {
                super::super::cfg::Terminator::If { condition: c, .. }
                | super::super::cfg::Terminator::Switch { selector: c, .. } => mark(*c),
                _ => {}
            }
            for e in b.terminator.edges() {
                mark(e.exec.0);
            }
        }
    }

    /// The distinct users of `v`, ascending.
    #[inline]
    pub(in crate::v2) fn of_value(&self, v: ValueId) -> &[ValueId] {
        &self.flat[self.starts[v.index()] as usize..self.starts[v.index() + 1] as usize]
    }

    /// The users of `v`, or `None` past the arena.
    #[inline]
    pub(in crate::v2) fn get(&self, v: ValueId) -> Option<&[ValueId]> {
        (v.index() < self.control.len()).then(|| self.of_value(v))
    }

    /// Each value with its users, in arena order.
    pub(in crate::v2) fn iter(&self) -> impl Iterator<Item = (ValueId, &[ValueId])> {
        (0..self.control.len() as u32).map(|i| (ValueId(i), self.of_value(ValueId(i))))
    }

    /// The user lists as `(starts, flat)`: `flat[starts[v]..starts[v + 1]]` are the users of `v`, so an index into `flat` names an edge.
    #[inline]
    pub(super) fn raw_csr(&self) -> (&[u32], &[ValueId]) {
        (&self.starts, &self.flat)
    }

    #[cfg(test)]
    pub(super) fn flat_capacity(&self) -> usize {
        self.flat.capacity()
    }
}
