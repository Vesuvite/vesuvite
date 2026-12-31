use super::*;

/// Most `(value, component)` nodes one stale root's merge web may hold.
pub(super) const WEB_BUDGET: usize = 4096;

/// A merge-web node: a value, or one component of a vector value.
pub(super) type WebNode = (ValueId, Option<u8>);

/// How a user carries web node `(v, comp)` lane-wise into its own result.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Carry {
    /// As a select or phi arm, a compose part, the matching extract or a bitcast: the user's result (component) is a web node.
    Into(Option<u8>),
    /// An extract of another component reads none of it.
    Ignores,
    /// Any other read observes it.
    Reads,
}

/// A type whose web components are its dwords: a vector of 32-bit elements, or a 64-bit scalar.
pub(super) fn dword_components(ty: Ty) -> bool {
    match ty {
        Ty::V(s, n) => n >= 2 && s.bits() == 32,
        Ty::S(s) => s.bits() == 64,
        _ => false,
    }
}

pub(super) fn carry(m: &Module, u: ValueId, v: ValueId, comp: Option<u8>) -> Carry {
    match &m.values[u.index()].op {
        // A bitcast keeps every bit in place, so a whole web value stays whole and a dword stays that dword.
        Op::Bitcast(x) if *x == v => match comp {
            None => Carry::Into(None),
            Some(_) if dword_components(m.values[v.index()].ty) && dword_components(m.values[u.index()].ty) => Carry::Into(comp),
            Some(_) => Carry::Reads,
        },
        Op::Select { condition, yes, no } if *condition != v && (*yes == v || *no == v) => Carry::Into(comp),
        Op::Phi(arms) if arms.iter().any(|&(_, a)| a == v) => Carry::Into(comp),
        Op::Compose(parts) if comp.is_none() => match parts.iter().position(|&p| p == v) {
            Some(i) if parts.iter().filter(|&&p| p == v).count() == 1 => Carry::Into(Some(i as u8)),
            _ => Carry::Reads,
        },
        Op::Extract { value, index } if *value == v => match comp {
            None => Carry::Into(None),
            Some(c) if c == *index => Carry::Into(None),
            Some(_) => Carry::Ignores,
        },
        // A 64-bit left shift moves no high bit down into the low dword, so the high dword lands only in the high dword.
        Op::Int(IntOp::Shl, a) if comp == Some(1) && left_shifted(m, u, v, a.as_slice()) => Carry::Into(Some(1)),
        _ => Carry::Reads,
    }
}

/// `u = Shl(v, s)` between 64-bit scalars, with `v` not also the shift amount.
pub(super) fn left_shifted(m: &Module, u: ValueId, v: ValueId, a: &[ValueId]) -> bool {
    matches!(*a, [x, s] if x == v && s != v)
        && matches!(m.values[v.index()].ty, Ty::S(_))
        && dword_components(m.values[v.index()].ty)
        && m.values[u.index()].ty == m.values[v.index()].ty
}

/// A buffer address word emit has no host word for: one of a heap view or a table view at a non-constant entry.
pub(super) fn hostless_address_word(m: &Module, op: &Op) -> bool {
    let Op::DescWord { desc, word: DescWord::BufferAddress(0 | 1) } = op else {
        return false;
    };
    match &m.values[desc.index()].op {
        Op::Descriptor(ResourceProvenance::Heap { .. }) => true,
        Op::Descriptor(ResourceProvenance::Table { index, .. }) => !matches!(m.values[index.index()].op, Op::Bits(_)),
        _ => false,
    }
}

/// A value Rule 12 taint starts at: `Sys(Pc)`, `Op::Refused` or a hostless buffer address word.
#[inline]
pub(in crate::v2::opt) fn stale_seed(m: &Module, op: &Op) -> bool {
    match op {
        Op::Sys(SysValue::Pc(_)) | Op::Refused(_) => true,
        Op::DescWord { .. } => hostless_address_word(m, op),
        _ => false,
    }
}

/// Rule 12 roots: data derived from `Sys(Pc)`, `Op::Refused` or a hostless buffer address word by integer ops, bitcasts
/// and extracts that some carrier holds as an arm.
pub(in crate::v2::opt) fn stale_roots(m: &Module, users: &Users) -> Vec<ValueId> {
    let mut tainted = vec![false; m.values.len()];
    let mut work: Vec<ValueId> = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        if stale_seed(m, &v.op) {
            tainted[i] = true;
            work.push(ValueId(i as u32));
        }
    }
    let mut roots = Vec::new();
    while let Some(v) = work.pop() {
        let mut carried = false;
        for &u in users.of_value(v) {
            match &m.values[u.index()].op {
                Op::Int(..) | Op::Bitcast(_) | Op::Extract { .. } => {
                    if !std::mem::replace(&mut tainted[u.index()], true) {
                        work.push(u);
                    }
                }
                _ => carried |= matches!(carry(m, u, v, None), Carry::Into(_)),
            }
        }
        if carried && m.values[v.index()].ty.is_data() {
            roots.push(v);
        }
    }
    roots.sort_unstable();
    roots
}

/// Rule 12: a root whose carrier web is read only on lanes taking an off-web `yes` arm takes a zero at its carrier sites.
pub(super) fn stale_webs(w: &mut Within, roots: &[ValueId]) -> Vec<(ValueId, ValueId)> {
    let (m, users) = (w.m, w.users);
    let mut sites = Vec::new();
    for &root in roots {
        if stale_web_unread(w, root) {
            sites.extend(
                users.of_value(root)
                    .iter()
                    .filter(|&&u| matches!(carry(m, u, root, None), Carry::Into(_)))
                    .map(|&u| (u, root)),
            );
        }
    }
    sites
}

pub(super) fn stale_web_unread(w: &mut Within, root: ValueId) -> bool {
    let Some((web, order)) = stale_web(w, root) else {
        return false;
    };
    let fresh = FreshLanes::of(w, &web, &order);
    // The root itself keeps its value, so only the carriers' readers matter.
    order[1..].iter().all(|n| stale_observer(w, n.0, n.1, &fresh.lanes[n]).is_none())
}

/// `root`'s carrier web in discovery order, or `None` past `WEB_BUDGET`.
pub(super) fn stale_web(w: &Within, root: ValueId) -> Option<(FxSet<WebNode>, Vec<WebNode>)> {
    let (m, users) = (w.m, w.users);
    let mut web: FxSet<WebNode> = FxSet::from_iter([(root, None)]);
    let mut order: Vec<WebNode> = vec![(root, None)];
    let mut i = 0;
    while let Some(&(v, comp)) = order.get(i) {
        i += 1;
        for &u in users.of_value(v) {
            if let Carry::Into(c) = carry(m, u, v, comp)
                && web.insert((u, c))
            {
                if web.len() > WEB_BUDGET {
                    return None;
                }
                order.push((u, c));
            }
        }
    }
    Some((web, order))
}

/// What observes web node `(v, comp)` outside its fresh lanes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum StaleSeen {
    /// A branch reads it.
    Branch,
    /// This off-web reader is not proved within the fresh lanes.
    Reader(ValueId),
}

/// The first off-web reader of web node `(v, comp)` not proved to run within its fresh lanes.
pub(super) fn stale_observer(w: &mut Within, v: ValueId, comp: Option<u8>, fresh: &Fresh) -> Option<StaleSeen> {
    let (m, users) = (w.m, w.users);
    if users.control[v.index()] {
        return Some(StaleSeen::Branch);
    }
    let masks = match fresh {
        Fresh::All => return None,
        Fresh::Within(lits) => ins(lits),
    };
    users
        .of_value(v)
        .iter()
        .copied()
        .filter(|&u| carry(m, u, v, comp) == Carry::Reads)
        .find(|&u| !match reader_edge(m, u, v) {
            ReaderEdge::Follow => masks.iter().any(|&x| readers_within(w, u, x)),
            ReaderEdge::Lanes(lanes) => covers(w, lanes, &masks),
            _ => quad_swizzle_within(w, u, v, &masks),
        })
        .map(StaleSeen::Reader)
}

/// `u` swizzles `v` inside each aligned quad and is read only within a quad-uniform fresh mask `x`: every lane it reads
/// shares a quad with a lane of `x`, so lies in `x` too.
pub(super) fn quad_swizzle_within(w: &mut Within, u: ValueId, v: ValueId, masks: &[ValueId]) -> bool {
    let m = w.m;
    let Op::Lane(LaneOp::Swizzle(offset), args) = &m.values[u.index()].op else {
        return false;
    };
    args.as_slice() == [v] && is_intra_quad_swizzle(*offset) && masks.iter().any(|&x| is_quad_uniform_mask(m, x, &w.writes) && readers_within(w, u, x))
}

/// `ds_swizzle_b32` `offset` reads only lanes of the reader's own aligned quad.
pub(super) fn is_intra_quad_swizzle(offset: u16) -> bool {
    LaneOp::swizzle_quad_perm(offset).is_some()
}

/// Mask `mask` holds the same bit in the four lanes of every aligned guest quad.
pub(super) fn is_quad_uniform_mask(m: &Module, mask: ValueId, writes: &BufferWrites) -> bool {
    QuadProof { m, writes, open: Vec::new(), budget: QUAD_CONE }.mask(mask)
}

/// Values one quad-uniformity proof visits before it gives up (fail-closed).
pub(super) const QUAD_CONE: usize = 512;

/// Quad uniformity: a value the same in the four lanes of every aligned guest quad. Control flow is wave-level, so a phi
/// of such arms is one too; a phi already on the proof's stack is assumed (coinduction), and nothing else is memoized.
pub(super) struct QuadProof<'a> {
    pub(super) m: &'a Module,
    pub(super) writes: &'a BufferWrites,
    pub(super) open: Vec<ValueId>,
    pub(super) budget: usize,
}

impl QuadProof<'_> {
    pub(super) fn tick(&mut self) -> bool {
        self.budget = self.budget.saturating_sub(1);
        self.budget > 0
    }

    /// Every operand of `v` and `v` itself pass `f`, with `v` assumed while they are proved.
    pub(super) fn phi(&mut self, v: ValueId, arms: Vec<ValueId>, f: fn(&mut Self, ValueId) -> bool) -> bool {
        if self.open.contains(&v) {
            return true;
        }
        self.open.push(v);
        let ok = !arms.is_empty() && arms.into_iter().all(|a| a == v || f(self, a));
        self.open.pop();
        ok
    }

    pub(super) fn mask(&mut self, x: ValueId) -> bool {
        let m = self.m;
        if !self.tick() {
            return false;
        }
        match &m.values[x.index()].op {
            Op::Bits(k) => (0..m.guest.lanes() / 4).all(|q| matches!((k >> (4 * q)) & 0xF, 0 | 0xF)),
            Op::Mask(MaskOp::Wqm, _) => true,
            Op::Mask(MaskOp::And | MaskOp::Or | MaskOp::Xor | MaskOp::AndN2, a) => a.as_slice().iter().all(|&y| self.mask(y)),
            // A ballot leaves unlaunched lanes and PS helpers clear, so it is quad-uniform only over whole launched quads.
            Op::Mask(MaskOp::Ballot, a) => {
                let threads = m.workgroup_size.and_then(|d| d.into_iter().try_fold(1u32, u32::checked_mul));
                let whole_quads = m.stage != HwStage::Ps && compute(m.stage) && threads.is_some_and(|n| n > 0 && n % 4 == 0);
                whole_quads && a.as_slice().iter().all(|&p| self.value(p))
            }
            Op::Phi(arms) => self.phi(x, arms.iter().map(|&(_, a)| a).collect(), Self::mask),
            _ => false,
        }
    }

    pub(super) fn value(&mut self, v: ValueId) -> bool {
        let m = self.m;
        let value = &m.values[v.index()];
        if !self.tick() || value.guard.is_some() {
            return false;
        }
        match &value.op {
            Op::Bits(_)
            | Op::Input(Input::UserSgpr(_))
            | Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::WaveInGroup)
            | Op::Lane(LaneOp::ReadFirst, _) => true,
            Op::Lane(LaneOp::Read, _) => WaveUniform::on_path_with(m, v, self.writes, |_| None),
            Op::Loaded(e) => {
                matches!(&m.values[e.0.index()].op, Op::Mem(a) if a.space == MemSpace::Scalar)
                    && WaveUniform::on_path_with(m, v, self.writes, |_| None)
            }
            Op::Mask(MaskOp::LaneBit, a) => a.as_slice().iter().all(|&x| self.mask(x)),
            Op::Int(IntOp::Lshr, a) if let &[x, s] = a.as_slice() => {
                self.value(s) && ((shift_at_least(m, s, 2) && self.aligned(x)) || self.value(x))
            }
            Op::Phi(arms) => self.phi(v, arms.iter().map(|&(_, a)| a).collect(), Self::value),
            Op::Int(..) | Op::Fp(..) | Op::Cvt(..) | Op::Select { .. } | Op::Bitcast(_) | Op::Extract { .. } | Op::Compose(_) => {
                let mut all = true;
                value.op.for_each_operand(|o| all = all && self.value(o));
                all
            }
            _ => false,
        }
    }

    /// `a` is `4·B + r` on each aligned quad's lanes, `B` quad-uniform and `r < 4`: so `a >> s` is quad-uniform for `s >= 2`.
    pub(super) fn aligned(&mut self, a: ValueId) -> bool {
        let m = self.m;
        if !self.tick() || m.values[a.index()].guard.is_some() {
            return false;
        }
        match &m.values[a.index()].op {
            _ if guest_lane_index(m, a) => true,
            Op::Sys(SysValue::LocalId(0)) => compute(m.stage) && m.workgroup_size.is_some_and(|[x, ..]| x % 4 == 0),
            Op::Int(IntOp::Add, args) if let &[p, q] = args.as_slice() => (self.aligned(p) && self.quads(q)) || (self.aligned(q) && self.quads(p)),
            _ => self.quads(a),
        }
    }

    /// `u` is quad-uniform and a multiple of 4.
    pub(super) fn quads(&mut self, u: ValueId) -> bool {
        let m = self.m;
        let multiple = |x: ValueId| matches!(m.values[x.index()].op, Op::Bits(k) if k % 4 == 0);
        let masked = |x: ValueId| matches!(m.values[x.index()].op, Op::Bits(k) if k & 3 == 0);
        let shape = match &m.values[u.index()].op {
            Op::Bits(k) => k % 4 == 0,
            Op::Int(IntOp::Shl, a) => matches!(*a.as_slice(), [_, s] if shift_at_least(m, s, 2)),
            Op::Int(IntOp::Mul, a) => a.as_slice().iter().any(|&x| multiple(x)),
            Op::Int(IntOp::And, a) => a.as_slice().iter().any(|&x| masked(x)),
            _ => false,
        };
        shape && self.value(u)
    }
}

/// Every value shift amount `s` can take (constants, their `And` with a constant, phis of those) is in `k..32`.
pub(super) fn shift_at_least(m: &Module, s: ValueId, k: u64) -> bool {
    fn values(m: &Module, s: ValueId, depth: u32, out: &mut Vec<u64>) -> bool {
        match &m.values[s.index()].op {
            _ if depth == 0 || out.len() > 16 => false,
            Op::Bits(c) => {
                out.push(*c);
                true
            }
            Op::Int(IntOp::And, a) if let &[x, y] = a.as_slice() => {
                let (x, c) = match (&m.values[x.index()].op, &m.values[y.index()].op) {
                    (_, Op::Bits(c)) => (x, *c),
                    (Op::Bits(c), _) => (y, *c),
                    _ => return false,
                };
                let from = out.len();
                let ok = values(m, x, depth - 1, out);
                out[from..].iter_mut().for_each(|v| *v &= c);
                ok
            }
            Op::Phi(arms) => !arms.is_empty() && arms.iter().all(|&(_, a)| a != s && values(m, a, depth - 1, out)),
            _ => false,
        }
    }
    let mut out = Vec::new();
    values(m, s, 4, &mut out) && out.iter().all(|&c| (k..32).contains(&c))
}

/// The guest's own lane index as the lifter builds it, `mbcnt` of every lane, after opt trims each mask to its own half.
pub(super) fn guest_lane_index(m: &Module, id: ValueId) -> bool {
    const LOW: u64 = 0xFFFF_FFFF;
    let op = |x: ValueId| &m.values[x.index()].op;
    let bits = |x: ValueId| match op(x) {
        Op::Bits(k) => Some(*k),
        _ => None,
    };
    let lo = |x: ValueId| {
        matches!(op(x), Op::Mask(MaskOp::Mbcnt { high: false }, a)
            if matches!(*a.as_slice(), [k, z] if bits(k).is_some_and(|k| k & LOW == LOW) && bits(z) == Some(0)))
    };
    match m.guest {
        Width::W32 => lo(id),
        Width::W64 => matches!(op(id), Op::Mask(MaskOp::Mbcnt { high: true }, a)
            if matches!(*a.as_slice(), [k, l] if bits(k).is_some_and(|k| k >> 32 == LOW) && lo(l))),
    }
}

/// One line per Rule 12 root `m` keeps: over budget, or each web node with an observer outside its fresh lanes.
pub(in crate::v2) fn stale_web_obstacles(m: &Module) -> Vec<String> {
    let users = Users::of(m);
    let place = Placement::of(m);
    let masks = SelectMasks::of(m);
    let mut w = Within::new(m, &users, &place, &masks);
    let mut out = Vec::new();
    for root in stale_roots(m, &users) {
        let Some((web, order)) = stale_web(&w, root) else {
            out.push(format!("v{} @{:#x}: web over {WEB_BUDGET} nodes", root.0, m.values[root.index()].offset));
            continue;
        };
        let fresh = FreshLanes::of(&w, &web, &order);
        for n in &order[1..] {
            if let Some(seen) = stale_observer(&mut w, n.0, n.1, &fresh.lanes[n]) {
                let block = place.block.get(n.0.index()).copied().unwrap_or(usize::MAX);
                out.push(format!("v{} web={}: node v{}.{:?} b{block} fresh {:?} observed {seen:?}", root.0, order.len(), n.0 .0, n.1, fresh.lanes[n]));
            }
        }
        for &u in users.of_value(root) {
            let Op::Phi(arms) = &m.values[u.index()].op else { continue };
            for &(edge, _) in arms.iter().filter(|&&(_, a)| a == root) {
                let routed = super::super::super::wave::guards::route(m, &place, u, edge);
                out.push(format!("v{} arm of v{} b{}.{}: route {routed:?}", root.0, u.0, edge.from.0, edge.successor));
            }
        }
    }
    out
}
