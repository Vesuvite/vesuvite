use super::BlockId;
use super::super::ir::{Invalid, Module};

/// A directed graph over dense node indices.
pub trait Graph {
    fn node_count(&self) -> usize;
    fn successors(&self, node: usize, out: &mut Vec<usize>);
}

impl Graph for Module {
    fn node_count(&self) -> usize {
        self.blocks.len()
    }
    fn successors(&self, node: usize, out: &mut Vec<usize>) {
        out.extend(self.blocks[node].terminator.edges().map(|e| e.to.0));
    }
}

/// Reverse graph plus a virtual exit (index `len`) that precedes every exiting node.
pub(super) struct Reversed {
    pub(super) preds: Vec<Vec<usize>>,
}

impl Graph for Reversed {
    fn node_count(&self) -> usize {
        self.preds.len()
    }
    fn successors(&self, node: usize, out: &mut Vec<usize>) {
        out.extend_from_slice(&self.preds[node]);
    }
}

/// Cooper-Harvey-Kennedy dominators; unreachable nodes dominate nothing and are dominated by nothing.
#[derive(Debug, Clone)]
pub struct Dominance {
    idom: Vec<Option<usize>>,
    order: Vec<usize>,
    root: usize,
    /// 1-based dominator-tree Euler entry/exit stamps; 0 for unreachable nodes.
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl Dominance {
    pub fn new(g: &impl Graph, root: usize) -> Self {
        let n = g.node_count();
        let mut order = vec![usize::MAX; n];
        let mut post = Vec::with_capacity(n);
        let mut stack = vec![(root, 0usize)];
        let mut seen = vec![false; n];
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        if root < n {
            seen[root] = true;
        } else {
            stack.clear();
        }
        while let Some(&mut (node, ref mut next)) = stack.last_mut() {
            if *next == 0 {
                g.successors(node, &mut children[node]);
            }
            if let Some(&child) = children[node].get(*next) {
                *next += 1;
                if child < n && !seen[child] {
                    seen[child] = true;
                    stack.push((child, 0));
                }
            } else {
                post.push(node);
                stack.pop();
            }
        }
        let rpo: Vec<usize> = post.iter().rev().copied().collect();
        for (i, &node) in rpo.iter().enumerate() {
            order[node] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for &node in &rpo {
            for &child in &children[node] {
                if child < n && order[child] != usize::MAX {
                    preds[child].push(node);
                }
            }
        }
        let mut idom = vec![None; n];
        if root < n {
            idom[root] = Some(root);
        }
        let intersect = |idom: &[Option<usize>], mut a: usize, mut b: usize| {
            while a != b {
                while order[a] > order[b] {
                    a = idom[a].unwrap_or(root);
                }
                while order[b] > order[a] {
                    b = idom[b].unwrap_or(root);
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &node in rpo.iter().skip(1) {
                let mut new = None;
                for &p in &preds[node] {
                    if idom[p].is_some() {
                        new = Some(new.map_or(p, |cur| intersect(&idom, p, cur)));
                    }
                }
                if new.is_some() && idom[node] != new {
                    idom[node] = new;
                    changed = true;
                }
            }
        }
        let (tin, tout) = euler_tour(&idom, &rpo, root);
        Self {
            idom,
            order,
            root,
            tin,
            tout,
        }
    }

    pub fn forward(m: &Module) -> Self {
        Self::new(m, m.entry.0)
    }

    /// Post-dominators over the reverse graph; node `m.blocks.len()` is the virtual exit.
    pub fn post(m: &Module) -> Self {
        let n = m.blocks.len();
        let mut preds = vec![Vec::new(); n + 1];
        let mut succ = Vec::new();
        for node in 0..n {
            succ.clear();
            m.successors(node, &mut succ);
            if succ.is_empty() {
                preds[n].push(node);
            }
            for &s in &succ {
                preds[s].push(node);
            }
        }
        Self::new(&Reversed { preds }, n)
    }

    pub fn root(&self) -> usize {
        self.root
    }
    #[inline]
    pub fn reachable(&self, node: usize) -> bool {
        self.order.get(node).is_some_and(|&o| o != usize::MAX)
    }
    #[inline]
    pub fn idom(&self, node: usize) -> Option<usize> {
        self.idom
            .get(node)
            .copied()
            .flatten()
            .filter(|&d| node != self.root || d != node)
    }

    pub(in crate::v2) fn rpo(&self, node: usize) -> usize {
        self.order[node]
    }

    /// `node`'s place in a preorder walk of the dominator tree.
    pub(in crate::v2) fn preorder(&self, node: usize) -> u32 {
        self.tin[node]
    }

    /// Reflexive: `a` dominates `b`.
    #[inline]
    pub fn dominates(&self, a: usize, b: usize) -> bool {
        let (Some(&ta), Some(&tb)) = (self.tin.get(a), self.tin.get(b)) else {
            return false;
        };
        ta != 0 && tb != 0 && ta <= tb && self.tout[b] <= self.tout[a]
    }

    /// Dominance frontiers of `g` (the graph this was built from), each sorted ascending; the root is never a join.
    pub fn frontiers(&self, g: &impl Graph) -> Vec<Vec<usize>> {
        let n = g.node_count();
        let mut preds = vec![Vec::new(); n];
        let mut succ = Vec::new();
        for p in (0..n).filter(|&p| self.reachable(p)) {
            succ.clear();
            g.successors(p, &mut succ);
            for &s in &succ {
                if s < n {
                    preds[s].push(p);
                }
            }
        }
        let mut df = vec![Vec::new(); n];
        for (b, ps) in preds.iter_mut().enumerate() {
            ps.sort_unstable();
            ps.dedup();
            let Some(idom) = self.idom(b).filter(|_| ps.len() >= 2) else {
                continue;
            };
            for &p in ps.iter() {
                let mut runner = p;
                while runner != idom {
                    df[runner].push(b);
                    match self.idom(runner) {
                        Some(up) => runner = up,
                        None => break,
                    }
                }
            }
        }
        for f in &mut df {
            f.sort_unstable();
            f.dedup();
        }
        df
    }
}

/// Iterative Euler tour of the dominator tree over flat child/sibling lists (no per-node allocation).
fn euler_tour(idom: &[Option<usize>], rpo: &[usize], root: usize) -> (Vec<u32>, Vec<u32>) {
    const NONE: usize = usize::MAX;
    let n = idom.len();
    let mut tin = vec![0u32; n];
    let mut tout = vec![0u32; n];
    if root >= n {
        return (tin, tout);
    }
    let mut first_child = vec![NONE; n];
    let mut next_sibling = vec![NONE; n];
    for &node in rpo.iter().rev() {
        if node == root {
            continue;
        }
        if let Some(parent) = idom[node] {
            next_sibling[node] = first_child[parent];
            first_child[parent] = node;
        }
    }
    let mut clock = 0u32;
    let mut stack = Vec::with_capacity(n);
    clock += 1;
    tin[root] = clock;
    stack.push(root);
    while let Some(&v) = stack.last() {
        let c = first_child[v];
        if c == NONE {
            clock += 1;
            tout[v] = clock;
            stack.pop();
        } else {
            first_child[v] = next_sibling[c];
            clock += 1;
            tin[c] = clock;
            stack.push(c);
        }
    }
    (tin, tout)
}

/// Strongly connected components that contain a cycle (more than one node or a self edge), each in discovery order.
pub fn cyclic_sccs(succs: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = succs.len();
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0; n];
    let mut on = vec![false; n];
    let mut stack = Vec::new();
    let mut out = Vec::new();
    let mut next = 0;
    for root in 0..n {
        if index[root] != usize::MAX {
            continue;
        }
        let mut work = vec![(root, 0usize)];
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root);
        on[root] = true;
        while let Some(&mut (v, ref mut k)) = work.last_mut() {
            if let Some(&w) = succs[v].get(*k) {
                *k += 1;
                if index[w] == usize::MAX {
                    index[w] = next;
                    low[w] = next;
                    next += 1;
                    stack.push(w);
                    on[w] = true;
                    work.push((w, 0));
                } else if on[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            work.pop();
            if let Some(&(p, _)) = work.last() {
                low[p] = low[p].min(low[v]);
            }
            if low[v] != index[v] {
                continue;
            }
            let mut scc = Vec::new();
            loop {
                let w = stack.pop().unwrap_or(v);
                on[w] = false;
                scc.push(w);
                if w == v {
                    break;
                }
            }
            if scc.len() > 1 || succs[v].contains(&v) {
                scc.reverse();
                out.push(scc);
            }
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Loop {
    pub header: BlockId,
    pub latches: Vec<BlockId>,
    pub body: Vec<BlockId>,
}

/// Natural loops; a retreating edge whose target does not dominate its source is irreducible.
#[derive(Debug, Clone, Default)]
pub struct Loops {
    pub loops: Vec<Loop>,
}

impl Loops {
    pub fn new(m: &Module, dom: &Dominance) -> Result<Self, Invalid> {
        let n = m.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for (i, b) in m.blocks.iter().enumerate() {
            for e in b.terminator.edges() {
                preds[e.to.0].push(i);
            }
        }
        let mut state = vec![0u8; n];
        let mut stack = Vec::new();
        let mut latches: Vec<Vec<usize>> = vec![Vec::new(); n];
        if m.entry.0 < n {
            state[m.entry.0] = 1;
            stack.push((m.entry.0, 0usize));
        }
        while let Some(&mut (node, ref mut next)) = stack.last_mut() {
            let Some(edge) = m.blocks[node].terminator.edge_at(*next) else {
                state[node] = 2;
                stack.pop();
                continue;
            };
            *next += 1;
            let to = edge.to.0;
            match state[to] {
                0 => {
                    state[to] = 1;
                    stack.push((to, 0));
                }
                1 => {
                    if !dom.dominates(to, node) {
                        return Err(Invalid::Region(BlockId(to)));
                    }
                    latches[to].push(node);
                }
                _ => {}
            }
        }
        let mut loops = Vec::new();
        let mut inside: Vec<u32> = Vec::new();
        let mut stamp = 0u32;
        let mut work = Vec::new();
        for (header, latch) in latches.into_iter().enumerate() {
            if latch.is_empty() {
                continue;
            }
            if inside.is_empty() {
                inside.resize(n, 0);
            }
            stamp += 1;
            let mut body = vec![header];
            inside[header] = stamp;
            work.clear();
            work.extend_from_slice(&latch);
            while let Some(b) = work.pop() {
                if inside[b] == stamp {
                    continue;
                }
                inside[b] = stamp;
                body.push(b);
                work.extend(preds[b].iter().copied().filter(|&p| dom.reachable(p)));
            }
            body.sort_unstable();
            loops.push(Loop {
                header: BlockId(header),
                latches: latch.into_iter().map(BlockId).collect(),
                body: body.into_iter().map(BlockId).collect(),
            });
        }
        Ok(Self { loops })
    }
}
