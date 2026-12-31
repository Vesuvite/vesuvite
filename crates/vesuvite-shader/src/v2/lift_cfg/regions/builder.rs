use super::super::super::cfg::{BlockId, StructuredNode};
use super::super::super::ir::FxSet;
use super::restructure::{E, Restructure};
use super::{GuestBlock, GuestTerm, Kind, LBlock, Layout, Refused, Shape, Term};

/// An edge from a branch or its arms to a node outside both arms.
pub(super) struct Cont {
    pub(super) edge: E,
    /// The arm it leaves.
    pub(super) side: usize,
    /// The region node it leaves from: the source, or the header of the child loop holding it.
    pub(super) src: usize,
}

pub(super) struct Branching {
    /// Each arm's target when it dominates a subregion.
    pub(super) armed: [Option<usize>; 2],
    pub(super) cont: Vec<Cont>,
    /// The distinct continuations.
    pub(super) ts: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
struct Rb {
    kind: Kind,
    term: Term,
    origin: usize,
    owner: Option<usize>,
}

struct LoopRec {
    head: usize,
    cont: usize,
    merge: Option<usize>,
    breaks: Vec<usize>,
}

struct Builder {
    rbs: Vec<Rb>,
    loops: Vec<LoopRec>,
    visited: Vec<bool>,
    /// Restructuring's merge for a branch whose arms also leave the region.
    hint: Vec<Option<usize>>,
}

pub(in super::super) fn structure(guest: &[GuestBlock]) -> Result<Layout, Refused> {
    let mut g = Restructure::new(guest);
    let top = (0..g.nodes.len()).filter(|&v| g.live[v]).collect();
    g.find_loops(None, top);
    g.regions()?;
    let n = g.nodes.len();
    let mut rbs = Vec::with_capacity(n + 2 * g.loops.len());
    rbs.extend(g.nodes.iter().map(|nd| Rb {
        kind: nd.kind,
        term: Term::Return,
        origin: nd.origin,
        owner: None,
    }));
    let mut visited = Vec::with_capacity(n + 2 * g.loops.len());
    visited.resize(n, false);
    let mut b = Builder {
        rbs,
        loops: Vec::with_capacity(g.loops.len()),
        visited,
        hint: Vec::new(),
    };
    let mut header_of = vec![None; n];
    for (l, lp) in g.loops.iter().enumerate() {
        let origin = g.nodes[lp.header].origin;
        let head = b.push(Kind::LoopHead, Term::Jump(lp.header), origin, Some(l));
        let cont = b.push(Kind::Continue, Term::Continue(head), origin, Some(l));
        header_of[lp.header] = Some(l);
        b.loops.push(LoopRec {
            head,
            cont,
            merge: None,
            breaks: Vec::new(),
        });
    }
    let mut resolved: Vec<[usize; 2]> = g
        .nodes
        .iter()
        .map(|nd| match nd.term {
            GuestTerm::Jump(t) => [t, 0],
            GuestTerm::If { yes, no } => [yes, no],
            GuestTerm::Stop => [0, 0],
        })
        .collect();
    let mut exits: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); g.loops.len()];
    for u in (0..n).filter(|&u| g.live[u]) {
        for (slot, v) in g.nodes[u].term.targets().enumerate() {
            let target = match header_of[v] {
                Some(l) if g.in_loop(u, Some(l)) => b.loops[l].cont,
                Some(l) => b.loops[l].head,
                None => v,
            };
            match g.exited_loop(u, v)? {
                None => resolved[u][slot] = target,
                Some(l) => exits[l].push((u, slot, target)),
            }
        }
    }
    for (l, edges) in exits.into_iter().enumerate() {
        let merge = match Restructure::distinct(&edges)[..] {
            [] => {
                let origin = g.nodes[g.loops[l].header].origin;
                let f = g.flags;
                g.flags += 1;
                let m = b.never_exit(l, f, origin);
                b.loops[l].merge = Some(m);
                continue;
            }
            [m] => m,
            _ => return Err(g.unstructured(g.loops[l].header)),
        };
        b.loops[l].merge = Some(merge);
        for (u, slot, _) in edges {
            let br = b.push(Kind::Break, Term::Break(merge), g.nodes[u].origin, Some(l));
            b.loops[l].breaks.push(br);
            resolved[u][slot] = br;
        }
    }
    for (u, nd) in g.nodes.iter().enumerate() {
        b.rbs[u].term = match nd.term {
            GuestTerm::Jump(_) => Term::Jump(resolved[u][0]),
            GuestTerm::If { .. } => Term::If {
                yes: resolved[u][0],
                no: resolved[u][1],
            },
            GuestTerm::Stop => Term::Return,
        };
    }
    b.hint = g
        .merge
        .iter()
        .map(|m| m.map(|v| header_of[v].map_or(v, |l| b.loops[l].head)))
        .collect();
    let entry = match header_of[g.root] {
        Some(l) => {
            let head = b.loops[l].head;
            b.push(Kind::Merge, Term::Jump(head), 0, None)
        }
        None => g.root,
    };
    let mut nodes = Vec::new();
    b.seq(entry, None, &mut nodes)?;
    let reachable = b.reachable(entry);
    if let Some(missed) = (0..b.rbs.len()).find(|&i| reachable[i] && !b.visited[i]) {
        return Err(b.unstructured(missed));
    }
    Ok(b.finish(nodes, g.sets))
}

impl Builder {
    /// A loop left only by returning gets a break behind a flag nothing assigns, so its merge is reachable but never taken.
    fn never_exit(&mut self, l: usize, flag: u32, origin: usize) -> usize {
        let head = self.loops[l].head;
        let merge = self.push(Kind::Return, Term::Return, origin, None);
        let br = self.push(Kind::Break, Term::Break(merge), origin, Some(l));
        self.loops[l].breaks.push(br);
        let Term::Jump(first) = self.rbs[head].term else {
            return merge;
        };
        let test = Term::If { yes: br, no: first };
        let d = self.push(Kind::Dispatch(flag), test, origin, Some(l));
        self.rbs[head].term = Term::Jump(d);
        merge
    }

    fn push(&mut self, kind: Kind, term: Term, origin: usize, owner: Option<usize>) -> usize {
        self.rbs.push(Rb {
            kind,
            term,
            origin,
            owner,
        });
        self.visited.push(false);
        self.rbs.len() - 1
    }

    fn unstructured(&self, rb: usize) -> Refused {
        Refused {
            shape: Shape::Unstructured,
            guest: self.rbs[rb].origin,
        }
    }

    /// Whether `from` reaches `s` through code-free merge blocks only.
    fn chain(&self, mut from: usize, s: usize) -> bool {
        for _ in 0..self.rbs.len() {
            if from == s {
                return true;
            }
            match self.rbs[from] {
                Rb {
                    kind: Kind::Merge,
                    term: Term::Jump(t),
                    ..
                } => from = t,
                _ => return false,
            }
        }
        false
    }

    fn reachable(&self, entry: usize) -> Vec<bool> {
        let mut seen = vec![false; self.rbs.len()];
        let mut work = vec![entry];
        while let Some(b) = work.pop() {
            if !std::mem::replace(&mut seen[b], true) {
                work.extend(self.rbs[b].term.targets());
            }
        }
        seen
    }

    /// The blocks of `x`'s construct with an edge to `s`, and the loops whose merge is `s` it contains.
    fn into_stop(&self, x: usize, s: usize) -> (Vec<usize>, Vec<usize>) {
        let mut seen: FxSet<usize> = [x].into_iter().collect();
        let mut heads = vec![false; self.loops.len()];
        let (mut srcs, mut merged) = (Vec::new(), Vec::new());
        let mut work = vec![x];
        while let Some(u) = work.pop() {
            let rb = self.rbs[u];
            let inner = match rb.kind {
                Kind::LoopHead => {
                    let l = rb.owner.unwrap_or(usize::MAX);
                    if let Some(h) = heads.get_mut(l) {
                        *h = true;
                        if self.loops[l].merge == Some(s) {
                            merged.push(l);
                        }
                    }
                    true
                }
                Kind::Break => rb.owner.is_some_and(|l| heads[l]),
                Kind::Continue | Kind::Return => false,
                _ => true,
            };
            if !inner {
                continue;
            }
            if rb.term.targets().any(|t| t == s) {
                srcs.push(u);
            }
            for t in rb.term.targets() {
                if t != s && seen.insert(t) {
                    work.push(t);
                }
            }
        }
        (srcs, merged)
    }

    /// Give `x`'s construct its own merge in front of `s`: every edge from inside it to `s` goes to a new block.
    fn split(&mut self, x: usize, s: usize) -> usize {
        let (srcs, merged) = self.into_stop(x, s);
        let j = self.push(Kind::Merge, Term::Jump(s), self.rbs[x].origin, None);
        for u in srcs {
            self.rbs[u].term = self.rbs[u].term.map(|t| if t == s { j } else { t });
        }
        for l in merged {
            self.loops[l].merge = Some(j);
        }
        j
    }

    /// Restructuring's continuation, or the enclosing stop when the continuation lies at or past it
    /// or when the branch has no continuation in its region but its construct reaches the stop
    /// (a loop's exit dispatch whose arm holds the parent loop's latch).
    fn merge_for(&mut self, x: usize, stop: Option<usize>) -> usize {
        let hint = self.hint.get(x).copied();
        if let Some(Some(p)) = hint {
            return match stop {
                Some(s) if self.chain(s, p) => self.split(x, s),
                _ => p,
            };
        }
        if let Some(s) = stop
            && (self.rbs[x].term.targets().any(|t| self.chain(t, s))
                || hint.is_some() && {
                    let (srcs, merged) = self.into_stop(x, s);
                    !srcs.is_empty() || !merged.is_empty()
                })
        {
            return self.split(x, s);
        }
        let Term::If { yes, no } = self.rbs[x].term else {
            return x;
        };
        let leaf = |b: usize| {
            matches!(
                self.rbs[b].kind,
                Kind::Break | Kind::Return | Kind::Continue
            ) || self.rbs[b].term == Term::Return
        };
        if leaf(no) && !leaf(yes) { yes } else { no }
    }

    fn seq(
        &mut self,
        mut cur: usize,
        stop: Option<usize>,
        out: &mut Vec<StructuredNode>,
    ) -> Result<(), Refused> {
        use StructuredNode as N;
        loop {
            if Some(cur) == stop {
                return Ok(());
            }
            if std::mem::replace(&mut self.visited[cur], true) {
                return Err(self.unstructured(cur));
            }
            let rb = self.rbs[cur];
            match (rb.kind, rb.term) {
                (Kind::Continue, _) | (_, Term::Continue(_)) => return Err(self.unstructured(cur)),
                (Kind::LoopHead, _) => {
                    let l = rb.owner.ok_or_else(|| self.unstructured(cur))?;
                    cur = self.loop_node(l, stop, out)?;
                }
                (_, Term::Return) => {
                    out.push(N::Return(BlockId(cur)));
                    return Ok(());
                }
                (_, Term::Break(_)) => {
                    out.push(N::Break(BlockId(cur)));
                    return Ok(());
                }
                (_, Term::Jump(t)) => {
                    out.push(N::Block(BlockId(cur)));
                    cur = t;
                }
                (_, Term::If { .. }) => {
                    let merge = self.merge_for(cur, stop);
                    if merge == cur {
                        return Err(self.unstructured(cur));
                    }
                    let Term::If { yes, no } = self.rbs[cur].term else {
                        return Err(self.unstructured(cur));
                    };
                    let mut y = Vec::new();
                    self.seq(yes, Some(merge), &mut y)?;
                    let mut n = Vec::new();
                    self.seq(no, Some(merge), &mut n)?;
                    out.push(N::If {
                        header: BlockId(cur),
                        yes: y,
                        no: n,
                        merge: BlockId(merge),
                    });
                    cur = merge;
                }
            }
        }
    }

    fn loop_node(
        &mut self,
        l: usize,
        stop: Option<usize>,
        out: &mut Vec<StructuredNode>,
    ) -> Result<usize, Refused> {
        let (head, cont) = (self.loops[l].head, self.loops[l].cont);
        let Some(mut merge) = self.loops[l].merge else {
            return Err(self.unstructured(head));
        };
        if Some(merge) == stop {
            let j = self.push(Kind::Merge, Term::Jump(merge), self.rbs[head].origin, None);
            for i in 0..self.loops[l].breaks.len() {
                let br = self.loops[l].breaks[i];
                if self.rbs[br].term == Term::Break(merge) {
                    self.rbs[br].term = Term::Break(j);
                }
            }
            self.loops[l].merge = Some(j);
            merge = j;
        }
        let Term::Jump(first) = self.rbs[head].term else {
            return Err(self.unstructured(head));
        };
        let mut body = Vec::new();
        self.seq(first, Some(cont), &mut body)?;
        if std::mem::replace(&mut self.visited[cont], true) {
            return Err(self.unstructured(cont));
        }
        body.push(StructuredNode::Continue(BlockId(cont)));
        out.push(StructuredNode::Loop {
            header: BlockId(head),
            body,
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(merge),
        });
        Ok(merge)
    }

    fn finish(self, nodes: Vec<StructuredNode>, sets: Vec<Vec<(u32, bool)>>) -> Layout {
        fn order(nodes: &[StructuredNode], out: &mut Vec<usize>) {
            use StructuredNode as N;
            for node in nodes {
                match node {
                    N::Block(b) | N::Break(b) | N::Continue(b) | N::Return(b) => out.push(b.0),
                    N::If {
                        header, yes, no, ..
                    } => {
                        out.push(header.0);
                        order(yes, out);
                        order(no, out);
                    }
                    N::Loop {
                        header, body, exit, ..
                    } => {
                        out.push(header.0);
                        order(body, out);
                        order(exit, out);
                    }
                    N::Switch { header, arms, .. } => {
                        out.push(header.0);
                        for arm in arms {
                            order(arm, out);
                        }
                    }
                }
            }
        }
        fn remap(nodes: Vec<StructuredNode>, id: &[usize]) -> Vec<StructuredNode> {
            use StructuredNode as N;
            let b = |x: BlockId| BlockId(id[x.0]);
            nodes
                .into_iter()
                .map(|node| match node {
                    N::Block(x) => N::Block(b(x)),
                    N::Break(x) => N::Break(b(x)),
                    N::Continue(x) => N::Continue(b(x)),
                    N::Return(x) => N::Return(b(x)),
                    N::If {
                        header,
                        yes,
                        no,
                        merge,
                    } => N::If {
                        header: b(header),
                        yes: remap(yes, id),
                        no: remap(no, id),
                        merge: b(merge),
                    },
                    N::Loop {
                        header,
                        body,
                        exit,
                        continuing,
                        merge,
                    } => N::Loop {
                        header: b(header),
                        body: remap(body, id),
                        exit: remap(exit, id),
                        continuing: b(continuing),
                        merge: b(merge),
                    },
                    N::Switch {
                        header,
                        arms,
                        merge,
                    } => N::Switch {
                        header: b(header),
                        arms: arms.into_iter().map(|a| remap(a, id)).collect(),
                        merge: b(merge),
                    },
                })
                .collect()
        }
        let mut seq = Vec::new();
        order(&nodes, &mut seq);
        let mut id = vec![usize::MAX; self.rbs.len()];
        for (new, &old) in seq.iter().enumerate() {
            id[old] = new;
        }
        let blocks = seq
            .iter()
            .map(|&old| {
                let rb = self.rbs[old];
                LBlock {
                    kind: rb.kind,
                    term: rb.term.map(|t| id[t]),
                    origin: rb.origin,
                }
            })
            .collect();
        Layout {
            blocks,
            regions: remap(nodes, &id),
            sets,
        }
    }
}
