//! Aligns two data-flow graphs from their roots towards the inputs.
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Node {
    /// What the node computes, without ids; equal labels mean the same operation.
    pub label: String,
    /// Known guest addresses.
    pub guest: Vec<u32>,
    pub operands: Vec<usize>,
    /// The first two operands commute.
    pub commutes: bool,
    /// Where the driver finds the operation, for operations it may fuse: readers in the whole module and own block.
    pub place: Option<Place>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub uses: u32,
    pub block: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub roots: Vec<usize>,
}

impl Graph {
    /// Every node the roots read, in no order.
    pub fn slice(&self) -> HashSet<usize> {
        let mut seen: HashSet<usize> = self.roots.iter().copied().collect();
        let mut work = self.roots.clone();
        while let Some(n) = work.pop() {
            for &o in &self.nodes[n].operands {
                if seen.insert(o) {
                    work.push(o);
                }
            }
        }
        seen
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Different operations at the same place.
    Changed,
    /// An operation only the first graph has on this path.
    OnlyA,
    /// An operation only the second graph has on this path.
    OnlyB,
    /// The same operation with its two commuting operands exchanged.
    Order,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Difference {
    pub kind: Kind,
    pub a: usize,
    pub b: usize,
}

/// Both lists are ordered inputs first, so the first difference has only aligned steps before it on its path.
#[derive(Clone, Debug, Default)]
pub struct Alignment {
    pub pairs: Vec<(usize, usize)>,
    pub differences: Vec<Difference>,
}

/// Levels of operands a similarity score looks at.
const SCORE_DEPTH: u8 = 4;
/// Operations one side may have extra on a path before the walk calls the two nodes different.
const SKIP_DEPTH: usize = 4;

struct Walk<'g> {
    a: &'g Graph,
    b: &'g Graph,
    seen: HashSet<(usize, usize)>,
    scores: HashMap<(usize, usize, u8), u32>,
    out: Alignment,
}

pub fn align(a: &Graph, b: &Graph) -> Alignment {
    let mut w = Walk { a, b, seen: HashSet::new(), scores: HashMap::new(), out: Alignment::default() };
    for (&x, &y) in a.roots.iter().zip(&b.roots) {
        w.visit(x, y);
    }
    w.out
}

impl Walk<'_> {
    /// How many nodes agree walking down from `x` and `y`.
    fn score(&mut self, x: usize, y: usize, depth: u8) -> u32 {
        if let Some(&s) = self.scores.get(&(x, y, depth)) {
            return s;
        }
        let (n, m) = (&self.a.nodes[x], &self.b.nodes[y]);
        let mut s = 0;
        if n.label == m.label && n.operands.len() == m.operands.len() {
            s = 1;
            if depth > 0 {
                let pairs: Vec<_> = n.operands.iter().copied().zip(m.operands.iter().copied()).collect();
                let straight = pairs.iter().map(|&(p, q)| self.score(p, q, depth - 1)).sum::<u32>();
                s += if n.commutes { straight.max(self.crossed(&pairs, depth - 1)) } else { straight };
            }
        }
        self.scores.insert((x, y, depth), s);
        s
    }

    /// The score of `pairs` with the first two operands of one side exchanged.
    fn crossed(&mut self, pairs: &[(usize, usize)], depth: u8) -> u32 {
        let [(a0, b0), (a1, b1), rest @ ..] = pairs else { return 0 };
        self.score(*a0, *b1, depth)
            + self.score(*a1, *b0, depth)
            + rest.iter().map(|&(p, q)| self.score(p, q, depth)).sum::<u32>()
    }

    fn visit(&mut self, x: usize, y: usize) {
        if !self.seen.insert((x, y)) {
            return;
        }
        let (n, m) = (&self.a.nodes[x], &self.b.nodes[y]);
        if n.label == m.label && n.operands.len() == m.operands.len() {
            let mut pairs: Vec<_> = n.operands.iter().copied().zip(m.operands.iter().copied()).collect();
            let crossed = n.commutes && {
                let straight = pairs.iter().map(|&(p, q)| self.score(p, q, SCORE_DEPTH)).sum::<u32>();
                self.crossed(&pairs, SCORE_DEPTH) > straight
            };
            if crossed {
                (pairs[0].1, pairs[1].1) = (pairs[1].1, pairs[0].1);
            }
            for (p, q) in pairs {
                self.visit(p, q);
            }
            if crossed {
                self.out.differences.push(Difference { kind: Kind::Order, a: x, b: y });
            }
            self.out.pairs.push((x, y));
            return;
        }
        let (in_a, in_b) = (self.skip(x, y, Kind::OnlyA), self.skip(x, y, Kind::OnlyB));
        let best = in_a.into_iter().chain(in_b).max_by_key(|s| (s.score, std::cmp::Reverse(s.extra.len())));
        if let Some(s) = best {
            self.visit(s.to.0, s.to.1);
            for e in s.extra.into_iter().rev() {
                let (a, b) = if s.kind == Kind::OnlyA { (e, s.to.1) } else { (s.to.0, e) };
                self.out.differences.push(Difference { kind: s.kind, a, b });
            }
            return;
        }
        // Nothing below matches as a whole: pair the operands that still agree on something.
        let mut free = m.operands.clone();
        for p in n.operands.clone() {
            let scored = free.iter().enumerate().map(|(i, &q)| (self.score(p, q, SCORE_DEPTH), std::cmp::Reverse(i))).max();
            if let Some((s, std::cmp::Reverse(i))) = scored
                && s > 0
            {
                self.visit(p, free.remove(i));
            }
        }
        self.out.differences.push(Difference { kind: Kind::Changed, a: x, b: y });
    }

    /// The best match for one side's node among the operands below the other side's, which has extra operations.
    fn skip(&mut self, x: usize, y: usize, kind: Kind) -> Option<Skip> {
        let (graph, from) = if kind == Kind::OnlyA { (self.a, x) } else { (self.b, y) };
        let mut best: Option<Skip> = None;
        let mut paths = vec![vec![from]];
        for _ in 0..SKIP_DEPTH {
            let mut next = Vec::new();
            for path in paths {
                for &o in &graph.nodes[path[path.len() - 1]].operands {
                    if path.contains(&o) {
                        continue;
                    }
                    let to = if kind == Kind::OnlyA { (o, y) } else { (x, o) };
                    let score = self.score(to.0, to.1, SCORE_DEPTH);
                    // A leaf that matches is a coincidence of inputs, not the same computation.
                    let leaf = self.a.nodes[to.0].operands.is_empty();
                    if score > 0 && (!leaf || path.len() == 1) && best.as_ref().is_none_or(|b| score > b.score) {
                        best = Some(Skip { kind, to, score, extra: path.clone() });
                    }
                    next.push([path.as_slice(), &[o]].concat());
                }
            }
            // The number of paths grows with fan-out; the shortest extra chains are the plausible ones.
            next.truncate(256);
            paths = next;
        }
        best
    }
}

struct Skip {
    kind: Kind,
    to: (usize, usize),
    score: u32,
    /// Operations passed over, from the output side.
    extra: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nodes in definition order, the last one the root.
    fn graph(nodes: &[(&str, &[usize])]) -> Graph {
        let node = |&(label, operands): &(&str, &[usize])| Node {
            label: label.into(),
            guest: Vec::new(),
            operands: operands.to_vec(),
            commutes: matches!(label, "add" | "mul"),
            place: None,
        };
        Graph { nodes: nodes.iter().map(node).collect(), roots: vec![nodes.len() - 1] }
    }

    const MAD: &[(&str, &[usize])] = &[("x", &[]), ("m", &[]), ("t", &[]), ("mul", &[0, 1]), ("add", &[3, 2])];

    #[test]
    fn equal_graphs_align_inputs_first() {
        let g = graph(MAD);
        let al = align(&g, &g);
        assert!(al.differences.is_empty());
        assert_eq!(al.pairs, [(0, 0), (1, 1), (3, 3), (2, 2), (4, 4)]);
    }

    #[test]
    fn an_extra_operation_is_named_and_the_rest_still_aligns() {
        let b = graph(&[("x", &[]), ("m", &[]), ("t", &[]), ("mul", &[0, 1]), ("add", &[3, 2]), ("c", &[]), ("select", &[5, 4, 2])]);
        let al = align(&graph(MAD), &b);
        assert_eq!(al.differences, [Difference { kind: Kind::OnlyB, a: 4, b: 6 }]);
        assert_eq!(al.pairs.len(), 5);
        let back = align(&b, &graph(MAD));
        assert_eq!(back.differences, [Difference { kind: Kind::OnlyA, a: 6, b: 4 }]);
    }

    #[test]
    fn exchanged_and_changed_operations_are_told_apart() {
        let swapped = graph(&[("x", &[]), ("m", &[]), ("t", &[]), ("mul", &[0, 1]), ("add", &[2, 3])]);
        assert_eq!(align(&graph(MAD), &swapped).differences, [Difference { kind: Kind::Order, a: 4, b: 4 }]);
        let sub = graph(&[("x", &[]), ("m", &[]), ("t", &[]), ("mul", &[0, 1]), ("sub", &[3, 2])]);
        let al = align(&graph(MAD), &sub);
        assert_eq!(al.differences, [Difference { kind: Kind::Changed, a: 4, b: 4 }]);
        assert_eq!(al.pairs.len(), 4, "the operands below a changed operation still align");
    }

    #[test]
    fn the_first_difference_is_the_one_nearest_the_inputs() {
        let b = graph(&[("x", &[]), ("n", &[]), ("t", &[]), ("mul", &[0, 1]), ("sub", &[3, 2])]);
        let kinds: Vec<_> = align(&graph(MAD), &b).differences.iter().map(|d| (d.kind, d.a)).collect();
        assert_eq!(kinds, [(Kind::Changed, 1), (Kind::Changed, 4)]);
    }

    #[test]
    fn a_loop_ends_the_walk() {
        let g = graph(&[("x", &[]), ("phi", &[0, 2]), ("add", &[1, 0])]);
        assert!(align(&g, &g).differences.is_empty());
    }
}
