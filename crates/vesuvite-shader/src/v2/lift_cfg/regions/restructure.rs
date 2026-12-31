use super::super::super::cfg::cyclic_sccs;
use super::builder::{Branching, Cont};
use super::{GuestBlock, GuestTerm, Kind, Refused, Shape};

#[derive(Clone, Copy, Debug)]
pub(super) struct Node {
    pub(super) kind: Kind,
    pub(super) term: GuestTerm,
    pub(super) origin: usize,
    /// Innermost loop.
    lp: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Lp {
    pub(super) header: usize,
    parent: Option<usize>,
}

/// One edge: source node, successor ordinal, target.
pub(super) type E = (usize, usize, usize);

/// Restructuring to single-entry loops with one exit target each and branches with one continuation.
pub(super) struct Restructure<'g> {
    guest: &'g [GuestBlock],
    pub(super) nodes: Vec<Node>,
    pub(super) live: Vec<bool>,
    /// Incoming edges of every node from live sources, as (source, successor ordinal).
    preds: Vec<Vec<(usize, usize)>>,
    pub(super) loops: Vec<Lp>,
    loop_members: Vec<Vec<usize>>,
    local: Vec<usize>,
    side: Vec<u8>,
    edge_buf: Vec<E>,
    pub(super) sets: Vec<Vec<(u32, bool)>>,
    pub(super) flags: u32,
    pub(super) root: usize,
    /// The continuation each branch was given, so the layout uses it as its merge.
    pub(super) merge: Vec<Option<usize>>,
}

impl<'g> Restructure<'g> {
    const NO_SIDE: u8 = u8::MAX;

    pub(super) fn new(guest: &'g [GuestBlock]) -> Self {
        let nodes: Vec<Node> = guest
            .iter()
            .enumerate()
            .map(|(g, b)| Node {
                kind: Kind::Guest(g),
                term: b.term,
                origin: g,
                lp: None,
            })
            .collect();
        let n = nodes.len();
        let mut live = vec![false; n];
        let mut work = vec![0];
        while let Some(b) = work.pop() {
            if b < n && !std::mem::replace(&mut live[b], true) {
                work.extend(nodes[b].term.targets());
            }
        }
        let mut g = Restructure {
            guest,
            nodes,
            live,
            preds: vec![Vec::new(); n],
            loops: Vec::new(),
            loop_members: Vec::new(),
            local: vec![usize::MAX; n],
            side: vec![Self::NO_SIDE; n],
            edge_buf: Vec::new(),
            sets: Vec::new(),
            flags: 0,
            root: 0,
            merge: vec![None; n],
        };
        for u in 0..n {
            if g.live[u] {
                for (slot, v) in g.nodes[u].term.targets().enumerate() {
                    g.preds[v].push((u, slot));
                }
            }
        }
        if !g.preds[0].is_empty() {
            g.root = g.push(Kind::Merge, GuestTerm::Jump(0), 0, None);
        }
        g
    }

    fn push(&mut self, kind: Kind, term: GuestTerm, origin: usize, lp: Option<usize>) -> usize {
        self.nodes.push(Node {
            kind,
            term,
            origin,
            lp,
        });
        self.live.push(true);
        self.merge.push(None);
        self.preds.push(Vec::new());
        self.local.push(usize::MAX);
        self.side.push(Self::NO_SIDE);
        let id = self.nodes.len() - 1;
        let mut cur = lp;
        while let Some(x) = cur {
            self.loop_members[x].push(id);
            cur = self.loops[x].parent;
        }
        for (slot, t) in term.targets().enumerate() {
            self.preds[t].push((id, slot));
        }
        id
    }

    /// Drop a node left without predecessors.
    fn kill(&mut self, v: usize) {
        self.live[v] = false;
        for t in self.nodes[v].term.targets() {
            self.preds[t].retain(|&(u, _)| u != v);
        }
    }

    fn set_node(
        &mut self,
        sets: Vec<(u32, bool)>,
        to: usize,
        origin: usize,
        lp: Option<usize>,
    ) -> usize {
        self.sets.push(sets);
        let k = Kind::Set(self.sets.len() - 1);
        self.push(k, GuestTerm::Jump(to), origin, lp)
    }

    /// Route edge `(u, slot)` to `to` through an assignment of `sets`: folded into `u` when it is a
    /// `Set` block in `lp` (so assignments never chain), else through the setter `shared` names.
    #[allow(clippy::too_many_arguments)]
    fn assign_edge(
        &mut self,
        (u, slot): (usize, usize),
        sets: &[(u32, bool)],
        to: usize,
        origin: usize,
        lp: Option<usize>,
        shared: &mut Option<usize>,
    ) {
        if let Kind::Set(s) = self.nodes[u].kind
            && self.nodes[u].lp == lp
        {
            self.sets[s].extend_from_slice(sets);
            self.retarget(u, slot, to);
            return;
        }
        let s = match *shared {
            Some(s) => s,
            None => *shared.insert(self.set_node(sets.to_vec(), to, origin, lp)),
        };
        self.retarget(u, slot, s);
    }

    /// Flags a `k`-way dispatch needs: one per bit of the target index.
    pub(super) fn index_bits(k: usize) -> u32 {
        usize::BITS - (k - 1).leading_zeros()
    }

    /// Flag `base + i` holds bit `i` of the target index `j`.
    pub(super) fn assign(base: u32, k: usize, j: usize) -> Vec<(u32, bool)> {
        (0..Self::index_bits(k))
            .map(|i| (base + i, j >> i & 1 == 1))
            .collect()
    }

    /// A balanced tree of flag branches reaching `targets[j]` when the assignment for `j` holds,
    /// so flags and their phis grow with log2 of the target count, not linearly.
    pub(super) fn dispatch(
        &mut self,
        targets: &[usize],
        origin: usize,
        lp: Option<usize>,
    ) -> (usize, u32) {
        let base = self.flags;
        let bits = Self::index_bits(targets.len());
        self.flags += bits;
        (self.index_tree(targets, base, 0, bits, origin, lp), base)
    }

    /// The subtree for indices `lo..lo + 2^bits` that branches on flag `base + bits - 1` first.
    fn index_tree(
        &mut self,
        targets: &[usize],
        base: u32,
        lo: usize,
        bits: u32,
        origin: usize,
        lp: Option<usize>,
    ) -> usize {
        let Some(bit) = bits.checked_sub(1) else {
            return targets[lo];
        };
        let no = self.index_tree(targets, base, lo, bit, origin, lp);
        let hi = lo + (1 << bit);
        if hi >= targets.len() {
            return no;
        }
        let yes = self.index_tree(targets, base, hi, bit, origin, lp);
        self.push(
            Kind::Dispatch(base + bit),
            GuestTerm::If { yes, no },
            origin,
            lp,
        )
    }

    fn retarget(&mut self, u: usize, slot: usize, to: usize) {
        let t = &mut self.nodes[u].term;
        let old = match (t, slot) {
            (GuestTerm::Jump(x), 0)
            | (GuestTerm::If { yes: x, .. }, 0)
            | (GuestTerm::If { no: x, .. }, 1) => std::mem::replace(x, to),
            _ => return,
        };
        self.preds[old].retain(|&e| e != (u, slot));
        self.preds[to].push((u, slot));
    }

    pub(super) fn in_loop(&self, v: usize, l: Option<usize>) -> bool {
        let Some(l) = l else { return true };
        let mut c = self.nodes[v].lp;
        while let Some(x) = c {
            if x == l {
                return true;
            }
            c = self.loops[x].parent;
        }
        false
    }

    pub(super) fn exited_loop(&self, u: usize, v: usize) -> Result<Option<usize>, Refused> {
        let mut exited = None;
        let mut cur = self.nodes[u].lp;
        while let Some(l) = cur {
            if self.live[v] && self.in_loop(v, Some(l)) {
                break;
            }
            if exited.is_some() {
                return Err(self.unstructured(u));
            }
            exited = Some(l);
            cur = self.loops[l].parent;
        }
        Ok(exited)
    }

    fn terminal(&self, v: usize) -> bool {
        matches!(self.nodes[v].kind, Kind::Guest(g) if self.guest[g].terminal)
    }

    /// Cyclic components among `members` (edges to the enclosing header removed), outermost first.
    pub(super) fn find_loops(&mut self, parent: Option<usize>, members: Vec<usize>) {
        let header = parent.map(|p| self.loops[p].header);
        for (i, &m) in members.iter().enumerate() {
            self.local[m] = i;
        }
        let succs: Vec<Vec<usize>> = members
            .iter()
            .map(|&u| {
                self.nodes[u]
                    .term
                    .targets()
                    .filter(|&v| Some(v) != header && self.local[v] != usize::MAX)
                    .map(|v| self.local[v])
                    .collect()
            })
            .collect();
        for &m in &members {
            self.local[m] = usize::MAX;
        }
        for scc in cyclic_sccs(&succs) {
            let c: Vec<usize> = scc.iter().map(|&i| members[i]).collect();
            let l = self.restructure_loop(parent, &c);
            let inner: Vec<usize> = self.loop_members[l]
                .iter()
                .copied()
                .filter(|&v| self.live[v])
                .collect();
            self.find_loops(Some(l), inner);
        }
    }

    fn exits(&self, l: usize) -> Vec<E> {
        let mut out = Vec::new();
        for &u in &self.loop_members[l] {
            if !self.live[u] {
                continue;
            }
            for (s, v) in self.nodes[u].term.targets().enumerate() {
                if !self.in_loop(v, Some(l)) {
                    out.push((u, s, v));
                }
            }
        }
        out
    }

    pub(super) fn distinct(edges: &[E]) -> Vec<usize> {
        let mut out = Vec::new();
        for &(_, _, v) in edges {
            if !out.contains(&v) {
                out.push(v);
            }
        }
        out
    }

    /// One header (an entry dispatch when several nodes are entered) and one exit target (a latch
    /// that continues or leaves through an exit dispatch) whose node lies in the parent loop.
    fn restructure_loop(&mut self, parent: Option<usize>, c: &[usize]) -> usize {
        let l = self.loops.len();
        self.loops.push(Lp {
            header: c[0],
            parent,
        });
        let mut members_l = c.to_vec();
        members_l.sort_unstable();
        self.loop_members.push(members_l);
        for &v in c {
            self.nodes[v].lp = Some(l);
        }
        let origin = self.nodes[c[0]].origin;
        let mut entry_keys: Vec<(usize, usize, usize)> = Vec::new();
        for &v in c {
            if let Some((u, slot)) = self.preds[v]
                .iter()
                .copied()
                .filter(|&(u, _)| !self.in_loop(u, Some(l)))
                .min()
            {
                entry_keys.push((u, slot, v));
            }
        }
        entry_keys.sort_unstable();
        let entries: Vec<usize> = entry_keys.into_iter().map(|(_, _, v)| v).collect();
        let ex = self.exits(l);
        let xs = Self::distinct(&ex);
        if xs.len() >= 2 {
            let mut keep: Vec<usize> = xs.iter().copied().filter(|&t| !self.terminal(t)).collect();
            if keep.is_empty() {
                keep.push(xs[0]);
            }
            for &(u, slot, v) in &ex {
                if !keep.contains(&v) {
                    let r = self.push(Kind::Return, GuestTerm::Stop, self.nodes[u].origin, Some(l));
                    self.retarget(u, slot, r);
                }
            }
        }
        if let Some(p) = parent {
            let ex = self.exits(l);
            for t in Self::distinct(&ex) {
                if self.in_loop(t, Some(p)) {
                    continue;
                }
                let h = self.push(Kind::Merge, GuestTerm::Jump(t), origin, Some(p));
                for &(u, slot, v) in &ex {
                    if v == t {
                        self.retarget(u, slot, h);
                    }
                }
            }
        }
        let header = match entries[..] {
            [] => c[0],
            [e] => e,
            _ => {
                let first = self.nodes.len();
                let (head, base) = self.dispatch(&entries, origin, Some(l));
                let chain = first..self.nodes.len();
                let k = entries.len();
                let mut setter: Vec<[Option<usize>; 2]> = vec![[None; 2]; k];
                let mut incoming: Vec<(usize, usize, usize)> = Vec::new();
                for (i, &e) in entries.iter().enumerate() {
                    for &(u, slot) in &self.preds[e] {
                        if !chain.contains(&u) {
                            incoming.push((u, slot, i));
                        }
                    }
                }
                incoming.sort_unstable();
                for (u, slot, i) in incoming {
                    let inside = self.in_loop(u, Some(l));
                    let lp = if inside { Some(l) } else { parent };
                    let shared = &mut setter[i][usize::from(inside)];
                    self.assign_edge(
                        (u, slot),
                        &Self::assign(base, k, i),
                        head,
                        origin,
                        lp,
                        shared,
                    );
                }
                head
            }
        };
        self.loops[l].header = header;
        let ex = self.exits(l);
        let xs = Self::distinct(&ex);
        if xs.len() >= 2 {
            let r = self.flags;
            self.flags += 1;
            let (dx, base) = self.dispatch(&xs, origin, parent);
            let latch = GuestTerm::If {
                yes: header,
                no: dx,
            };
            let rr = self.push(Kind::Dispatch(r), latch, origin, Some(l));
            let mut back: Vec<(usize, usize)> = self.preds[header]
                .iter()
                .copied()
                .filter(|&(u, _)| u != rr && self.in_loop(u, Some(l)))
                .collect();
            back.sort_unstable();
            let k = xs.len();
            // Repeating paths also assign the exit flags, so they are not live around the loop.
            let mut repeat = vec![(r, true)];
            repeat.extend(Self::assign(base, k, 0));
            let mut rep = None;
            for (u, slot) in back {
                self.assign_edge((u, slot), &repeat, rr, origin, Some(l), &mut rep);
            }
            let mut sx = vec![None; k];
            for (u, slot, v) in ex {
                let j = xs.iter().position(|&t| t == v).unwrap_or(0);
                let mut sets = vec![(r, false)];
                sets.extend(Self::assign(base, k, j));
                self.assign_edge((u, slot), &sets, rr, origin, Some(l), &mut sx[j]);
            }
        } else {
            let mut back: Vec<(usize, usize)> = self.preds[header]
                .iter()
                .copied()
                .filter(|&(u, _)| self.in_loop(u, Some(l)))
                .collect();
            back.sort_unstable();
            if back.len() > 1 {
                let latch = self.push(Kind::Merge, GuestTerm::Jump(header), origin, Some(l));
                for (u, slot) in back {
                    self.retarget(u, slot, latch);
                }
            }
        }
        l
    }

    /// Children of `l` (or top-level loops) containing `v`, if `v` is not directly in `l`.
    fn child_of(&self, v: usize, l: Option<usize>) -> Option<usize> {
        let mut c = self.nodes[v].lp;
        while let Some(x) = c {
            if self.loops[x].parent == l {
                return Some(x);
            }
            c = self.loops[x].parent;
        }
        None
    }

    /// The region node standing for `v` within `l`: itself or its child loop's header; `None` for a
    /// break or continue edge target.
    fn repr(&self, v: usize, l: Option<usize>) -> Option<usize> {
        if !self.in_loop(v, l) || l.is_some_and(|l| self.loops[l].header == v) {
            return None;
        }
        if self.nodes[v].lp == l {
            return Some(v);
        }
        self.child_of(v, l).map(|c| self.loops[c].header)
    }

    /// Region edges out of `x`: a child loop's exits, or `x`'s own edges; targets are region nodes.
    fn out_edges_into(&self, l: Option<usize>, x: usize, out: &mut Vec<E>) {
        out.clear();
        let child = self.nodes[x]
            .lp
            .filter(|&c| Some(c) != l && self.loops[c].header == x);
        match child {
            Some(c) => {
                for &u in &self.loop_members[c] {
                    if !self.live[u] {
                        continue;
                    }
                    for (s, v) in self.nodes[u].term.targets().enumerate() {
                        if self.in_loop(v, Some(c)) {
                            continue;
                        }
                        if let Some(t) = self.repr(v, l) {
                            out.push((u, s, t));
                        }
                    }
                }
            }
            None => {
                for (s, v) in self.nodes[x].term.targets().enumerate() {
                    if let Some(t) = self.repr(v, l) {
                        out.push((x, s, t));
                    }
                }
            }
        }
    }

    pub(super) fn regions(&mut self) -> Result<(), Refused> {
        for l in (0..self.loops.len()).rev() {
            self.region(Some(l))?;
        }
        self.region(None)
    }

    fn region(&mut self, l: Option<usize>) -> Result<(), Refused> {
        let entry = l.map_or(self.root, |l| self.loops[l].header);
        self.acyclic(l, entry, None)
    }

    pub(super) fn unstructured(&self, v: usize) -> Refused {
        Refused {
            shape: Shape::Unstructured,
            guest: self.nodes[v].origin,
        }
    }

    /// Walk a region from `entry`, which dominates what is left of it, up to `stop`.
    fn acyclic(
        &mut self,
        l: Option<usize>,
        entry: usize,
        stop: Option<usize>,
    ) -> Result<(), Refused> {
        let mut cur = entry;
        loop {
            if Some(cur) == stop {
                return Ok(());
            }
            let branch =
                self.nodes[cur].lp == l && matches!(self.nodes[cur].term, GuestTerm::If { .. });
            let next = if branch {
                self.branch(l, cur, stop)?
            } else {
                let mut edge_buf = std::mem::take(&mut self.edge_buf);
                self.out_edges_into(l, cur, &mut edge_buf);
                let mut target = None;
                let mut multi = false;
                for &(_, _, v) in &edge_buf {
                    match target {
                        None => target = Some(v),
                        Some(t) if t == v => {}
                        Some(_) => {
                            multi = true;
                            break;
                        }
                    }
                }
                self.edge_buf = edge_buf;
                if multi {
                    return Err(self.unstructured(cur));
                }
                target
            };
            match next {
                Some(t) => cur = t,
                None => return Ok(()),
            }
        }
    }

    /// The region node a source `u` stands for within `l`: itself or its child loop's header.
    fn src_repr(&self, u: usize, l: Option<usize>) -> usize {
        if self.nodes[u].lp == l {
            return u;
        }
        self.child_of(u, l).map_or(u, |c| self.loops[c].header)
    }

    /// Each arm's dominated subregion (in an acyclic region a node is dominated by an arm exactly
    /// when all its other-node predecessors are), and the edges from `x` or an arm leaving both.
    fn analyze(
        &mut self,
        l: Option<usize>,
        x: usize,
        stop: Option<usize>,
    ) -> Result<Branching, Refused> {
        let GuestTerm::If { yes, no } = self.nodes[x].term else {
            return Err(self.unstructured(x));
        };
        let arms = [self.repr(yes, l), self.repr(no, l)];
        let mut side = std::mem::take(&mut self.side);
        let mut edge_buf = std::mem::take(&mut self.edge_buf);
        let mut order: Vec<usize> = Vec::new();
        let dominated = |side: &[u8], t: usize, s: u8| {
            self.preds[t].iter().all(|&(u, _)| {
                let r = self.src_repr(u, l);
                r == t || side[r] == s
            })
        };
        for (s, arm) in arms.iter().enumerate() {
            let s = s as u8;
            let Some(a) = *arm else { continue };
            if Some(a) == stop || arms[0] == arms[1] || side[a] != Self::NO_SIDE {
                continue;
            }
            let only_x = self.preds[a].iter().all(|&(u, _)| {
                let r = self.src_repr(u, l);
                r == a || r == x
            });
            if !only_x {
                continue;
            }
            side[a] = s;
            order.push(a);
            let mut k = order.len() - 1;
            while k < order.len() {
                let v = order[k];
                k += 1;
                self.out_edges_into(l, v, &mut edge_buf);
                for &(_, _, t) in &edge_buf {
                    if Some(t) == stop
                        || t == x
                        || side[t] != Self::NO_SIDE
                        || !dominated(&side, t, s)
                    {
                        continue;
                    }
                    side[t] = s;
                    order.push(t);
                }
            }
        }
        let mut cont: Vec<Cont> = Vec::new();
        for (from, node) in std::iter::once((None, x))
            .chain(order.iter().map(|&v| (Some(usize::from(side[v])), v)))
        {
            self.out_edges_into(l, node, &mut edge_buf);
            for &e in &edge_buf {
                if side[e.2] == Self::NO_SIDE {
                    cont.push(Cont {
                        edge: e,
                        side: from.unwrap_or(e.1),
                        src: node,
                    });
                }
            }
        }
        let mut ts: Vec<usize> = Vec::new();
        for c in &cont {
            if !ts.contains(&c.edge.2) {
                ts.push(c.edge.2);
            }
        }
        let armed = arms.map(|a| a.filter(|&a| side[a] != Self::NO_SIDE));
        for &v in &order {
            side[v] = Self::NO_SIDE;
        }
        self.side = side;
        self.edge_buf = edge_buf;
        Ok(Branching { armed, cont, ts })
    }

    /// A synthetic block without guest code that may be copied per incoming edge.
    fn splittable(&self, t: usize, l: Option<usize>, stop: Option<usize>) -> bool {
        Some(t) != stop
            && self.nodes[t].lp == l
            && matches!(self.nodes[t].kind, Kind::Set(_) | Kind::Merge)
            && matches!(self.nodes[t].term, GuestTerm::Jump(s) if self.repr(s, l).is_some())
            && t != self.root
    }

    /// Give branch `x` a single continuation: code-free tails are copied into the arms reaching
    /// them; when several remain, each arm assigns which and jumps to a dispatch that becomes the merge.
    fn branch(
        &mut self,
        l: Option<usize>,
        x: usize,
        stop: Option<usize>,
    ) -> Result<Option<usize>, Refused> {
        let mut b = self.analyze(l, x, stop)?;
        while b.ts.len() >= 2 && b.cont.iter().any(|c| self.splittable(c.edge.2, l, stop)) {
            let mut copies: Vec<((usize, usize), usize)> = Vec::new();
            for c in &b.cont {
                let (u, slot, t) = c.edge;
                if !self.splittable(t, l, stop) {
                    continue;
                }
                let copy = match copies.iter().find(|k| k.0 == (c.src, t)) {
                    Some(k) => k.1,
                    None => {
                        let kind = match self.nodes[t].kind {
                            Kind::Set(s) => {
                                self.sets.push(self.sets[s].clone());
                                Kind::Set(self.sets.len() - 1)
                            }
                            k => k,
                        };
                        let copy = self.push(kind, self.nodes[t].term, self.nodes[t].origin, l);
                        copies.push(((c.src, t), copy));
                        copy
                    }
                };
                self.retarget(u, slot, copy);
            }
            let split: Vec<usize> =
                b.ts.iter()
                    .copied()
                    .filter(|&t| self.splittable(t, l, stop))
                    .collect();
            for t in split {
                if self.preds[t].is_empty() {
                    self.kill(t);
                }
            }
            b = self.analyze(l, x, stop)?;
        }
        let Branching {
            armed,
            mut cont,
            mut ts,
        } = b;
        if ts.len() >= 2 {
            let mut keep: Vec<usize> = ts
                .iter()
                .copied()
                .filter(|&t| Some(t) == stop || !self.terminal(t))
                .collect();
            if keep.is_empty() {
                keep.push(ts[0]);
            }
            for c in &cont {
                let (u, slot, t) = c.edge;
                if !keep.contains(&t) {
                    let r = self.push(
                        Kind::Return,
                        GuestTerm::Stop,
                        self.nodes[u].origin,
                        self.nodes[u].lp,
                    );
                    self.retarget(u, slot, r);
                }
            }
            cont.retain(|c| keep.contains(&c.edge.2));
            ts = keep;
        }
        let merge = if ts.len() >= 2 {
            let k = ts.len();
            let origin = self.nodes[x].origin;
            let (d, base) = self.dispatch(&ts, origin, l);
            let mut setter = vec![[None; 2]; k];
            for Cont {
                edge: (u, slot, t),
                side: s,
                ..
            } in cont
            {
                let j = ts.iter().position(|&x| x == t).unwrap_or(0);
                let sets = Self::assign(base, k, j);
                self.assign_edge((u, slot), &sets, d, origin, l, &mut setter[j][s]);
            }
            Some(d)
        } else {
            ts.first().copied()
        };
        self.merge[x] = merge;
        for a in armed.into_iter().flatten() {
            self.acyclic(l, a, merge)?;
        }
        Ok(merge)
    }
}
