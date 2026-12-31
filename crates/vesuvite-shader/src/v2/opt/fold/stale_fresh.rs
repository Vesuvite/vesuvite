use super::*;

/// A lane set Rule 12 tracks: the lanes of a mask, the lanes outside it, or `Diff(a, p)` the lanes of `a` outside `p`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(super) enum Lit {
    In(ValueId),
    Out(ValueId),
    Diff(ValueId, ValueId),
}

impl Lit {
    /// The same literal over `f`'s mask (`Diff`'s subtracted one; its `a` is placed above every phi it lists at).
    pub(super) fn map(self, f: impl FnOnce(ValueId) -> ValueId) -> Lit {
        match self {
            Lit::In(x) => Lit::In(f(x)),
            Lit::Out(x) => Lit::Out(f(x)),
            Lit::Diff(a, p) => Lit::Diff(a, f(p)),
        }
    }
}

/// The lanes on which a web node holds an off-web value: every lane, or the union of a sorted literal list.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) enum Fresh {
    All,
    Within(Vec<Lit>),
}

impl Fresh {
    /// Every lane once the list holds `In(x)` and `Out(y)` with `y ⊆ x`.
    pub(super) fn closed(self, w: &Within) -> Fresh {
        let Fresh::Within(lits) = &self else {
            return self;
        };
        let whole = lits.iter().any(|&o| match o {
            Lit::Out(y) => lits.iter().any(|&i| matches!(i, Lit::In(x) if implies_in(w.m, &w.place.loops, y, x, IMPLY_DEPTH))),
            _ => false,
        });
        if whole { Fresh::All } else { self }
    }

    /// `In(a)` joins the list once it holds `Diff(a, p)` and `In` masks covering `p`.
    pub(super) fn saturated(self, w: &Within) -> Fresh {
        let Fresh::Within(mut lits) = self else {
            return self;
        };
        let masks = ins(&lits);
        let whole: Vec<Lit> = lits
            .iter()
            .filter_map(|&l| match l {
                Lit::Diff(a, p) if !masks.contains(&a) && covers(w, p, &masks) => Some(Lit::In(a)),
                _ => None,
            })
            .collect();
        if whole.is_empty() {
            return Fresh::Within(lits);
        }
        lits.extend(whole);
        Fresh::Within(sorted(lits))
    }
}

/// The `In` masks of `lits`, in order.
pub(super) fn ins(lits: &[Lit]) -> Vec<ValueId> {
    lits.iter().filter_map(|&l| if let Lit::In(x) = l { Some(x) } else { None }).collect()
}

/// `x ⊆ ⋃ masks`.
pub(super) fn covers(w: &Within, x: ValueId, masks: &[ValueId]) -> bool {
    let loops = &w.place.loops;
    !masks.is_empty() && implies_union_id(w.m, loops, x, loops.cover_id(masks), COVER_DEPTH)
}

/// `covers` over the `Lit::In` masks of `lits` without heap-allocating for <= 16 masks.
pub(super) fn covers_lits(w: &Within, x: ValueId, lits: &[Lit]) -> bool {
    let mut buf = [ValueId(0); 16];
    let mut len = 0usize;
    let mut spill: Vec<ValueId> = Vec::new();
    for &l in lits {
        if let Lit::In(m) = l {
            if spill.is_empty() && len < 16 {
                buf[len] = m;
                len += 1;
            } else {
                if spill.is_empty() {
                    spill.extend_from_slice(&buf);
                }
                spill.push(m);
            }
        }
    }
    let slice = if spill.is_empty() { &buf[..len] } else { &spill };
    covers(w, x, slice)
}

/// `lit ⊆ f`: `In(x)` within the union of `f`'s `In` masks, `Out(x)` within one `Out(n)` with `n ⊆ x`, and
/// `Diff(a, q)` empty (`a ⊆ q`), within those `In` masks, or within one `Diff(b, r)` with `a ⊆ b` and `r ⊆ q`.
pub(super) fn holds(w: &Within, lit: Lit, f: &Fresh) -> bool {
    let Fresh::Within(lits) = f else {
        return true;
    };
    let within = |a: ValueId, b: ValueId| implies_in(w.m, &w.place.loops, a, b, IMPLY_DEPTH);
    match lit {
        Lit::In(x) => covers_lits(w, x, lits),
        Lit::Out(x) => lits.iter().any(|&l| matches!(l, Lit::Out(n) if within(n, x))),
        Lit::Diff(a, q) => {
            within(a, q)
                || covers_lits(w, a, lits)
                || lits.iter().any(|&l| matches!(l, Lit::Diff(b, r) if within(a, b) && within(r, q)))
        }
    }
}

pub(super) fn sorted<T: Ord>(mut lits: Vec<T>) -> Vec<T> {
    lits.sort_unstable();
    lits.dedup();
    lits
}

/// Rule 12's fresh lanes of every web node, the greatest solution over the web. Each web phi keeps the candidate
/// literals (the lanes in or outside a mask phi of its block over its edges, or a mask placed strictly above it, one
/// instance on every edge, or a literal of a web arm's fresh lanes over such a mask) whose literal on each web arm's
/// edge lies within that arm's fresh lanes. Every listed mask dominates its node and updates with it, so induction
/// over execution order proves the solution. Each phi tries each literal once, so the search ends.
pub(super) struct FreshLanes {
    pub(super) lanes: FxMap<WebNode, Fresh>,
}

impl FreshLanes {
    pub(super) fn of(w: &Within, web: &FxSet<WebNode>, order: &[WebNode]) -> Self {
        let m = w.m;
        let mut hyp: FxMap<WebNode, Vec<Lit>> = FxMap::default();
        for &(v, comp) in order {
            if let Op::Phi(arms) = &m.values[v.index()].op {
                hyp.insert((v, comp), phi_candidates(w, v, arms));
            }
        }
        // First every phi takes the literals its arms' open lists reach, then drops the unproved ones. Each round revises
        // the phis in web order against lanes solved earlier in it, so a literal crosses a phi chain in one round; a round
        // revising nothing solved every node under its final hypotheses.
        let mut grow = true;
        loop {
            let mut solve = Solve { w, web, root: order[0].0, hyp, close: !grow, lanes: FxMap::default() };
            let mut changed = false;
            for &n in order {
                if let Some(cands) = solve.hyp.get(&n).cloned() {
                    let before = cands.len();
                    let revised = solve.revise(n, cands, grow);
                    changed |= revised.len() != before;
                    solve.hyp.insert(n, revised);
                }
                solve.lanes(n);
            }
            let Solve { hyp: next, lanes, .. } = solve;
            match (grow, changed) {
                (true, false) => grow = false,
                (false, false) => return FreshLanes { lanes },
                _ => {}
            }
            hyp = next;
        }
    }
}

/// Most masks `placed_lits` visits for one literal.
pub(super) const PLACED_BUDGET: usize = 16;

/// Literals within `lit` over masks placed strictly above phi `v`: `lit` itself, or for `Out(n)` the nearest
/// `Out(p)` with `n ⊆ p` an `And` or `AndN2` source of `n`.
pub(super) fn placed_lits(w: &Within, lit: Lit, v: ValueId) -> Vec<Lit> {
    let (m, placed) = (w.m, |x: ValueId| w.place.invariant_at(x, v));
    let n = match lit {
        Lit::In(x) | Lit::Out(x) if placed(x) => return vec![lit],
        Lit::Diff(a, p) => return if placed(a) && placed(p) { vec![lit] } else { Vec::new() },
        Lit::Out(n) => n,
        Lit::In(_) => return Vec::new(),
    };
    let (mut out, mut work, mut seen) = (Vec::new(), vec![n], 0);
    while let Some(x) = work.pop() {
        seen += 1;
        if seen > PLACED_BUDGET {
            break;
        }
        let x = same_type_source(m, x);
        if placed(x) {
            out.push(Lit::Out(x));
            continue;
        }
        match &m.values[x.index()].op {
            Op::Mask(MaskOp::And, args) => work.extend(args.as_slice().iter().take(2).copied()),
            Op::Mask(MaskOp::AndN2, args) => work.extend(args.as_slice().first().copied()),
            _ => {}
        }
    }
    out
}

/// The web node standing for `(y, c)`, or `None` when `y` holds an off-web value there.
pub(super) fn key(web: &FxSet<WebNode>, y: ValueId, c: Option<u8>) -> Option<WebNode> {
    [(y, c), (y, None)].into_iter().find(|n| web.contains(n))
}

/// Candidate `p`'s lanes arriving over `edge`: its arm there when it is a mask phi of the edge's block, else `p` itself.
pub(super) fn edge_mask(m: &Module, p: ValueId, edge: EdgeId) -> ValueId {
    match &m.values[p.index()].op {
        Op::Phi(masks) => masks.iter().find(|&&(e, _)| e == edge).map_or(p, |&(_, x)| x),
        _ => p,
    }
}

/// Phi `v`'s fresh-lane candidates: `In`/`Out` of each mask `phi_masks` lists, and `Diff(a, p)` for each mask phi
/// `p` of its block and arm `a` of `p` placed above it (lanes once in `a` that `p` has since dropped).
pub(super) fn phi_candidates(w: &Within, v: ValueId, arms: &[(EdgeId, ValueId)]) -> Vec<Lit> {
    let m = w.m;
    let masks = phi_masks(w, v, arms);
    let diffs = masks.iter().filter(|&&p| w.place.block.get(p.index()) == w.place.block.get(v.index())).flat_map(|&p| match &m.values[p.index()].op {
        Op::Phi(entries) => entries.iter().filter(|&&(_, a)| w.place.invariant_at(a, v)).map(|&(_, a)| Lit::Diff(a, p)).collect(),
        _ => Vec::new(),
    });
    let lits: Vec<Lit> = diffs.chain(masks.iter().flat_map(|&p| [Lit::In(p), Lit::Out(p)])).collect();
    sorted(lits)
}

/// The mask phis of phi `v`'s block over exactly its edges, and every mask placed in a block strictly dominating it
/// among its block's, its edges' and those phis' masks.
pub(super) fn phi_masks(w: &Within, v: ValueId, arms: &[(EdgeId, ValueId)]) -> Vec<ValueId> {
    let m = w.m;
    let Some(&b) = w.place.block.get(v.index()).filter(|&&b| b != usize::MAX) else {
        return Vec::new();
    };
    let phis: Vec<ValueId> = m.blocks[b]
        .instructions
        .iter()
        .copied()
        .filter(|&p| {
            let value = &m.values[p.index()];
            value.ty == Ty::Mask
                && matches!(&value.op, Op::Phi(masks) if masks.len() == arms.len() && arms.iter().all(|(e, _)| masks.iter().any(|(f, _)| f == e)))
        })
        .collect();
    let execs = std::iter::once(m.blocks[b].exec.0).chain(arms.iter().map(|(e, _)| m.blocks[e.from.0].exec.0));
    let phi_arms = phis.iter().flat_map(|&p| match &m.values[p.index()].op {
        Op::Phi(masks) => masks.iter().map(|&(_, x)| x).collect(),
        _ => Vec::new(),
    });
    let fixed: Vec<ValueId> = execs.chain(phi_arms).filter(|&x| w.place.invariant_at(x, v)).collect();
    sorted(phis.into_iter().chain(fixed).collect())
}

/// One round of `FreshLanes` under the current phi hypotheses.
pub(super) struct Solve<'a, 'w> {
    pub(super) w: &'a Within<'w>,
    pub(super) web: &'a FxSet<WebNode>,
    /// The stale root, which holds its own value on every lane.
    pub(super) root: ValueId,
    pub(super) hyp: FxMap<WebNode, Vec<Lit>>,
    /// Lists closed to `Fresh::All` (see `Fresh::closed`).
    pub(super) close: bool,
    pub(super) lanes: FxMap<WebNode, Fresh>,
}

impl<'a, 'w> Solve<'a, 'w> {
    /// Phi `n`'s candidates grown by the literals its web arms' lanes reach, or cut to those holding on every web arm.
    pub(super) fn revise(&mut self, n: WebNode, mut cands: Vec<Lit>, grow: bool) -> Vec<Lit> {
        let (w, m) = (self.w, self.w.m);
        let (v, comp) = n;
        let Op::Phi(arms) = &m.values[v.index()].op else { unreachable!("web phi hypotheses key phis") };
        let arms: Vec<(EdgeId, Fresh)> =
            arms.iter().filter_map(|&(edge, a)| Some((edge, self.lanes(key(self.web, a, comp)?)))).collect();
        if !grow {
            cands.retain(|&lit| arms.iter().all(|(edge, f)| holds(w, lit.map(|p| edge_mask(m, p, *edge)), f)));
            return cands;
        }
        for (_, f) in &arms {
            if let Fresh::Within(lits) = f {
                cands.extend(lits.iter().flat_map(|&l| placed_lits(w, l, v)));
            }
        }
        sorted(cands)
    }

    pub(super) fn side(&mut self, y: ValueId, c: Option<u8>) -> Fresh {
        key(self.web, y, c).map_or(Fresh::All, |n| self.lanes(n))
    }

    pub(super) fn lanes(&mut self, n: WebNode) -> Fresh {
        if let Some(known) = self.lanes.get(&n) {
            return known.clone();
        }
        let w = self.w;
        let m = w.m;
        let (v, comp) = n;
        let fresh = match &m.values[v.index()].op {
            _ if v == self.root => Fresh::Within(Vec::new()),
            Op::Select { condition, yes, no } => {
                let (fy, fno) = (self.side(*yes, comp), self.side(*no, comp));
                select_lanes(w, *condition, fy, fno)
            }
            Op::Phi(arms) => {
                let mut lits = self.hyp.get(&n).cloned().unwrap_or_default();
                lits.extend(phi_skip(w, self.web, arms, comp).map(Lit::In));
                Fresh::Within(sorted(lits))
            }
            Op::Compose(parts) => match comp.and_then(|c| parts.get(usize::from(c))) {
                Some(&p) => self.side(p, None),
                None => Fresh::Within(Vec::new()),
            },
            Op::Extract { value, index } if comp.is_none() => self.side(*value, Some(*index)),
            Op::Bitcast(value) => self.side(*value, comp),
            // The high dword of `x << s` takes bits of both of `x`'s dwords and depends on `s`.
            Op::Int(IntOp::Shl, a) if comp == Some(1) && let &[x, s] = a.as_slice() => {
                let (hi, lo, amount) = (self.side(x, Some(1)), self.side(x, Some(0)), self.side(s, None));
                let words = fresh_in_both(w, hi, lo);
                fresh_in_both(w, words, amount)
            }
            _ => Fresh::Within(Vec::new()),
        };
        let fresh = fresh.saturated(w);
        let fresh = if self.close { fresh.closed(w) } else { fresh };
        self.lanes.insert(n, fresh.clone());
        fresh
    }
}

/// Lanes fresh in both `f` and `g`: each one's literals that hold within the other.
pub(super) fn fresh_in_both(w: &Within, f: Fresh, g: Fresh) -> Fresh {
    match (&f, &g) {
        (Fresh::All, _) => g,
        (_, Fresh::All) => f,
        (Fresh::Within(a), Fresh::Within(b)) => {
            let mut out: Vec<Lit> = a.iter().copied().filter(|&l| holds(w, l, &g)).collect();
            out.extend(b.iter().copied().filter(|&l| holds(w, l, &f)));
            Fresh::Within(out)
        }
    }
}

/// `Select{condition, yes, no}`'s fresh lanes from its arms': lanes fresh in both; with `yes` fresh everywhere, the
/// masks whose lanes take `yes`; and for a `LaneBit(x)` condition, `x` and `no`'s lanes when `yes` is fresh on `x`,
/// and the lanes outside `x` and `yes`'s lanes when `no` is fresh outside `x`.
pub(super) fn select_lanes(w: &Within, condition: ValueId, fy: Fresh, fno: Fresh) -> Fresh {
    let m = w.m;
    let Fresh::Within(mut out) = fresh_in_both(w, fy.clone(), fno.clone()) else {
        return Fresh::All;
    };
    let lits = |f: &Fresh| match f {
        Fresh::All => Vec::new(),
        Fresh::Within(lits) => lits.clone(),
    };
    let (a, b) = (lits(&fy), lits(&fno));
    if fy == Fresh::All {
        w.masks.for_each_mask(m, condition, |z| out.push(Lit::In(z)));
    }
    if let Some(x) = lane_mask(m, condition) {
        if holds(w, Lit::In(x), &fy) {
            out.push(Lit::In(x));
            out.extend(b.iter().copied());
        }
        if holds(w, Lit::Out(x), &fno) {
            out.push(Lit::Out(x));
            out.extend(a.iter().copied());
        }
    }
    Fresh::Within(sorted(out))
}

/// The one skip mask every web arm of a phi enters on, defined off every cycle.
pub(super) fn phi_skip(w: &Within, web: &FxSet<WebNode>, arms: &[(EdgeId, ValueId)], comp: Option<u8>) -> Option<ValueId> {
    let mut skip = None;
    for &(edge, a) in arms {
        if key(web, a, comp).is_none() {
            continue;
        }
        let y = w.graph.skips.mask(w.m, edge)?;
        if skip.is_some_and(|s| s != y) {
            return None;
        }
        skip = Some(y);
    }
    skip.filter(|&y| w.once(y))
}

/// Rule 12's rewrite: each proved root's select, phi and compose operands take a zero; a bitcast site keeps the root.
pub(super) fn unread_stale_roots(m: &mut Module, sites: Vec<(ValueId, ValueId)>) -> bool {
    let sites: Vec<_> = sites.into_iter().filter(|&(site, _)| !matches!(m.values[site.index()].op, Op::Bitcast(_))).collect();
    if sites.is_empty() {
        return false;
    }
    let mut consts = super::super::Consts::of(m);
    for (site, root) in sites {
        let zero = consts.get(m, m.values[root.index()].ty, 0);
        let swap = |a: &mut ValueId| {
            if *a == root {
                *a = zero;
            }
        };
        match &mut m.values[site.index()].op {
            Op::Select { yes, no, .. } => [yes, no].into_iter().for_each(swap),
            Op::Phi(arms) => arms.iter_mut().for_each(|(_, a)| swap(a)),
            Op::Compose(parts) => parts.iter_mut().for_each(swap),
            _ => {}
        }
    }
    consts.place(m);
    true
}
