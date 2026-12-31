//! Block live-in sets with one bit per value read outside its block, shared by the pressure analyses.
use super::rows::Rows;
use crate::v2::cfg::Dominance;
use crate::v2::ir::{Module, ValueId};

pub(super) const NO_SLOT: u32 = u32::MAX;

pub(super) struct LiveSlots {
    /// Each value's bit, or `NO_SLOT` when nothing outside its block reads it.
    pub slot: Vec<u32>,
    pub values: Vec<ValueId>,
    /// Words per block row.
    pub words: usize,
    pub live_in: Vec<u64>,
    defs: Vec<u32>,
    last_use: Vec<u32>,
    uses: Vec<(u32, u32)>,
    /// Each slot's dwords, and those that vary between lanes.
    weights: Vec<(u32, u32)>,
}

impl LiveSlots {
    pub(super) fn new(n_vals: usize) -> Self {
        Self {
            slot: vec![NO_SLOT; n_vals],
            values: Vec::new(),
            words: 0,
            live_in: Vec::new(),
            defs: Vec::new(),
            last_use: Vec::new(),
            uses: Vec::new(),
            weights: Vec::new(),
        }
    }

    /// `v`, defined in block `def`, is read in (or on an edge out of) another reachable block `at`.
    #[inline]
    pub(super) fn read(&mut self, v: ValueId, def: usize, at: usize) {
        if def == at {
            return;
        }
        let mut s = self.slot[v.index()];
        if s == NO_SLOT {
            s = self.values.len() as u32;
            self.slot[v.index()] = s;
            self.values.push(v);
            self.defs.push(def as u32);
            self.last_use.push(NO_SLOT);
        }
        if self.last_use[s as usize] != at as u32 {
            self.last_use[s as usize] = at as u32;
            self.uses.push((s, at as u32));
        }
    }

    /// Solve every row of `rpo` from the recorded reads: a value is live into each block a path from which reaches a
    /// read of it before its definition. `dwords` weighs each value for [`Self::total`].
    pub(super) fn solve(&mut self, m: &Module, rpo: &[usize], dwords: &[u32], uniform: &[bool]) {
        let words = self.values.len().div_ceil(64);
        self.words = words;
        if words == 0 {
            return;
        }
        self.live_in = vec![0; m.blocks.len() * words];
        let defined: Vec<(u32, u32)> = self.defs.iter().zip(0..).map(|(&b, s)| (b, s)).collect();
        let defined = Rows::of(m.blocks.len(), &defined);
        for &(s, b) in &self.uses {
            set_bit(&mut self.live_in[b as usize * words..], s as usize);
        }
        // Clock of each block's last solve and of its row's last growth.
        let (mut solved, mut grown) = (vec![0u32; m.blocks.len()], vec![1u32; m.blocks.len()]);
        let mut clock = 1;
        let mut out = Vec::new();
        loop {
            let mut again = false;
            for &b in rpo.iter().rev() {
                if m.blocks[b].terminator.edges().all(|e| grown[e.to.0] <= solved[b]) {
                    continue;
                }
                solved[b] = clock;
                self.live_out(m, b, &mut out);
                for &s in &defined[b] {
                    out[s >> 6] &= !(1 << (s & 63));
                }
                let mut added = 0;
                for (row, live) in self.live_in[b * words..(b + 1) * words].iter_mut().zip(&out) {
                    added |= live & !*row;
                    *row |= live;
                }
                if added != 0 {
                    clock += 1;
                    grown[b] = clock;
                    again = true;
                }
            }
            if !again {
                break;
            }
        }
        self.weights.extend(self.values.iter().map(|v| {
            let dw = dwords[v.index()];
            (dw, if uniform[v.index()] { 0 } else { dw })
        }));
    }

    pub(super) fn row(&self, block: usize) -> &[u64] {
        &self.live_in[block * self.words..(block + 1) * self.words]
    }

    /// The slots live out of `b` other than through a phi arm, into `out`.
    pub(super) fn live_out(&self, m: &Module, b: usize, out: &mut Vec<u64>) {
        out.clear();
        out.resize(self.words, 0);
        for e in m.blocks[b].terminator.edges() {
            for (o, w) in out.iter_mut().zip(self.row(e.to.0)) {
                *o |= w;
            }
        }
    }

    /// `v` has a slot and it is set in `row`.
    #[inline]
    pub(super) fn has(&self, row: &[u64], v: ValueId) -> bool {
        let s = self.slot[v.index()];
        s != NO_SLOT && has_bit(row, s as usize)
    }

    /// Dwords of `row`'s values, and those of its lane-varying ones.
    pub(super) fn total(&self, row: &[u64]) -> (u32, u32) {
        let (mut all, mut varying) = (0, 0);
        for (w, &live) in row.iter().enumerate() {
            let mut live = live;
            while live != 0 {
                let (dw, varies) = self.weights[w * 64 + live.trailing_zeros() as usize];
                all += dw;
                varying += varies;
                live &= live - 1;
            }
        }
        (all, varying)
    }

    /// Each slot's lowest common dominator over the `blocks` it is live into (`NO_SLOT` for none), and all those slots.
    pub(super) fn meet(&self, dom: &Dominance, blocks: &[usize]) -> (Vec<u32>, Vec<u64>) {
        let mut order = blocks.to_vec();
        order.sort_unstable_by_key(|&b| dom.preorder(b));
        let mut lca = vec![NO_SLOT; self.values.len()];
        let mut seen = vec![0u64; self.words];
        // The first and last block in dominator-tree preorder have the dominator all of them share.
        self.first_live(&order, &mut seen, |s, b| lca[s] = b as u32);
        order.reverse();
        self.first_live(&order, &mut vec![0u64; self.words], |s, b| {
            let mut a = lca[s] as usize;
            while !dom.dominates(a, b) {
                a = dom.idom(a).expect("reachable blocks share entry dominator");
            }
            lca[s] = a as u32;
        });
        (lca, seen)
    }

    fn first_live(&self, order: &[usize], seen: &mut [u64], mut visit: impl FnMut(usize, usize)) {
        if self.words == 0 {
            return;
        }
        for &b in order {
            for (w, (row, seen)) in self.row(b).iter().zip(seen.iter_mut()).enumerate() {
                let mut new = row & !*seen;
                *seen |= new;
                while new != 0 {
                    visit(w * 64 + new.trailing_zeros() as usize, b);
                    new &= new - 1;
                }
            }
        }
    }
}

#[inline]
fn set_bit(bits: &mut [u64], slot: usize) {
    bits[slot >> 6] |= 1 << (slot & 63);
}

#[inline]
pub(super) fn has_bit(bits: &[u64], slot: usize) -> bool {
    bits[slot >> 6] & (1 << (slot & 63)) != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::cfg::Terminator;
    use crate::v2::ir::{Ty, Width};
    use crate::v2::opt::testkit::{Build, edge};

    const BLOCKS: usize = 6;

    /// Diamond into a two-block loop, 0 -> {1, 2} -> 3 -> 4 -> {3, 5}, with `BLOCKS` values defined per block.
    fn module() -> Module {
        let mut b = Build::new(Width::W32);
        let condition = b.bits(0, Ty::BOOL, 0);
        while b.m.blocks.len() < BLOCKS {
            b.block();
        }
        for i in b.m.values.len()..BLOCKS * BLOCKS {
            b.bits(i / BLOCKS, Ty::U32, i as u64);
        }
        let branch = |yes, no| Terminator::If { condition, yes: edge(yes), no: edge(no) };
        let ends = [branch(1, 2), Terminator::Jump(edge(3)), Terminator::Jump(edge(3)), Terminator::Jump(edge(4)), branch(3, 5), Terminator::Return];
        for (at, end) in ends.into_iter().enumerate() {
            b.term(at, end);
        }
        b.m.verify().expect("ir verify");
        b.m
    }

    #[test]
    fn rows_totals_and_dominators_match_a_walk_per_value() {
        let blocks = BLOCKS;
        // One value per (definition, read) block pair whose definition dominates the read.
        let m = module();
        let dom = Dominance::forward(&m);
        let mut rpo: Vec<usize> = (0..blocks).collect();
        rpo.sort_unstable_by_key(|&b| dom.rpo(b));
        let pairs = || (0..blocks * blocks).map(|i| (ValueId(i as u32), i / blocks, i % blocks)).filter(|&(_, d, r)| d != r && dom.dominates(d, r));
        let dwords: Vec<u32> = (0..m.values.len()).map(|i| 1 + i as u32 % 5).collect();
        let uniform: Vec<bool> = (0..m.values.len()).map(|i| i % 3 == 0).collect();
        let mut live = LiveSlots::new(m.values.len());
        pairs().for_each(|(v, d, r)| live.read(v, d, r));
        live.solve(&m, &rpo, &dwords, &uniform);
        let ends: Vec<_> = m.blocks.iter().map(|b| &b.terminator).collect();
        let preds = |b: usize| (0..blocks).filter(|&p| ends[p].edges().any(|e| e.to.0 == b)).collect::<Vec<_>>();
        let walk = |d: usize, r: usize| {
            let (mut seen, mut work) = (vec![false; blocks], vec![r]);
            while let Some(b) = work.pop() {
                if b != d && !std::mem::replace(&mut seen[b], true) {
                    work.extend(preds(b));
                }
            }
            seen
        };
        for b in 0..blocks {
            let mut want = (0, 0);
            for (v, d, r) in pairs() {
                let expect = walk(d, r)[b];
                assert_eq!(live.has(live.row(b), v), expect, "{d} -> {r} into {b}");
                if expect {
                    want.0 += dwords[v.index()];
                    want.1 += if uniform[v.index()] { 0 } else { dwords[v.index()] };
                }
            }
            assert_eq!(live.total(live.row(b)), want, "block {b}");
        }
        let picked = [1, 2, 4];
        let (lca, seen) = live.meet(&dom, &picked);
        for (v, d, r) in pairs() {
            let s = live.slot[v.index()] as usize;
            let want = picked.iter().copied().filter(|&b| walk(d, r)[b]).reduce(|a, b| {
                let mut a = a;
                while !dom.dominates(a, b) {
                    a = dom.idom(a).unwrap();
                }
                a
            });
            assert_eq!(lca[s], want.map_or(NO_SLOT, |b| b as u32), "{d} -> {r}");
            assert_eq!(has_bit(&seen, s), want.is_some());
        }
    }
}
