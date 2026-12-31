use super::*;
use crate::ResourceType;
use crate::v2::host::mem_writes_buffer;

/// Whether a placed op may write memory a buffer, scalar or pointer load reads; scanned on first need, kept until dropped.
#[derive(Debug, Default)]
pub(in crate::v2) struct BufferWrites(OnceCell<bool>);

impl BufferWrites {
    fn any(&self, m: &Module) -> bool {
        *self.0.get_or_init(|| {
            m.blocks
                .iter()
                .flat_map(|blk| &blk.instructions)
                .any(|&id| matches!(&m.values[id.index()].op, Op::Mem(a) if mem_writes_buffer(m, a)))
        })
    }
}

/// Descriptor phi, select and cast links one read-only proof follows before it gives up (fail-closed).
const DESC_WALK: usize = 256;

/// Every descriptor `d` can hold is a CBV or an SRV; a pending or dead arm holds none.
fn read_only_desc(m: &Module, d: ValueId) -> bool {
    let read_only = |p: &ResourceProvenance| match p {
        ResourceProvenance::Root { kind, .. } | ResourceProvenance::Table { kind, .. } | ResourceProvenance::Heap { kind, .. } => {
            matches!(kind, ResourceType::Cbv | ResourceType::Srv)
        }
        ResourceProvenance::ImmediateSampler(_) => false,
    };
    if let Op::Descriptor(p) = &m.values[d.index()].op {
        return read_only(p);
    }
    let (mut seen, mut work, mut bound) = (FxSet::default(), vec![d], false);
    while let Some(d) = work.pop() {
        if !seen.insert(d) {
            continue;
        }
        if seen.len() > DESC_WALK {
            return false;
        }
        match &m.values[d.index()].op {
            Op::Descriptor(p) if read_only(p) => bound = true,
            Op::DescriptorPhi(arms) => work.extend(arms.iter().filter_map(|(_, arm)| match arm {
                DescriptorArm::Bound(a) => Some(*a),
                DescriptorArm::Pending(_) | DescriptorArm::Dead(_) => None,
            })),
            Op::Phi(arms) => work.extend(arms.iter().map(|&(_, a)| a)),
            Op::Select { yes, no, .. } => work.extend([*yes, *no]),
            Op::Bitcast(a) => work.push(*a),
            _ => return false,
        }
    }
    bound
}

/// Each host invocation loads for itself, so one address gives every lane the same bits only when nothing changes them
/// in between: no glc or dlc, and either a read-only view or a module that never writes buffer memory.
///
/// Known hole: F533 lets a buffer write alias an SRV or CBV of the same dispatch, and a wave racing such a write may
/// still read different bits per lane. Applying F533 here refuses 7 corpus shaders (99777b38299c9de6, 8d887d3e03853eb0);
/// loading once per subgroup and broadcasting in wave lowering closes it without refusals.
///
/// Every place that takes a loaded value as equal in the lanes of one wave asks this, for buffer, scalar and pointer loads. The wave
/// module's `barriers::stable_loads` is stricter: it asks whether two waves of a group at two times read the same, so by F533 a write
/// through any view that may name the same memory counts, SRV and CBV loads included, as do LDS writes between barriers. It decides
/// which barriers and broadcasts a load needs, where a "no" costs speed only. As the rule for lanes a "no" costs the wave route itself:
/// over the 19,066 programs it moved 1,271 modules and refused 575 of them, so it stays with the barriers.
pub(in crate::v2) fn stable_load(m: &Module, a: &MemAccess, writes: &BufferWrites) -> bool {
    a.space == MemSpace::CodeConst
        || (!a.flags.glc
            && !a.flags.dlc
            && (!writes.any(m) || a.descriptor.is_some_and(|d| read_only_desc(m, d))))
}

/// Demand-driven memoized wave-uniformity cache, exact wrt `WaveUniform::of`, persisted in `SettleState`.
#[derive(Default)]
pub(super) struct UniformCache {
    pub(super) memo_stamp: Vec<u32>,
    pub(super) memo_val: Vec<u8>,
    pub(super) memo_mark: u32,
    pub(super) has_memo: bool,
    pub(super) seen_stamp: Vec<u32>,
    pub(super) seen_mark: u32,
    pub(super) parent: Vec<u32>,
    pub(super) work: Vec<u32>,
    pub(super) visited: Vec<u32>,
    pub(super) deps: Vec<Dep>,
    pub(super) full: Option<WaveUniform>,
    pub(super) writes: BufferWrites,
}

impl UniformCache {
    pub(super) fn clear(&mut self) {
        if self.has_memo {
            self.memo_mark = self.memo_mark.wrapping_add(1);
            if self.memo_mark == 0 {
                self.memo_stamp.fill(0);
                self.memo_mark = 1;
            }
            self.has_memo = false;
        }
        self.full = None;
        self.writes = BufferWrites::default();
    }

    pub(super) fn is_empty(&self) -> bool {
        !self.has_memo && self.full.is_none()
    }

    pub(super) fn holds(&mut self, m: &Module, fwd: &Forward, v: ValueId) -> bool {
        let fv = fwd.get(v);
        self.uniform(m, v) || (fv != v && self.uniform(m, fv))
    }

    #[inline(always)]
    fn mark_fail_chain(&mut self, start: u32, mmark: u32) {
        self.has_memo = true;
        let mut p = start;
        while p != u32::MAX {
            let pi = p as usize;
            self.memo_stamp[pi] = mmark;
            self.memo_val[pi] = 0;
            p = self.parent[pi];
        }
    }

    pub(super) fn uniform(&mut self, m: &Module, v: ValueId) -> bool {
        if let Some(full) = &self.full {
            return full.uniform(v);
        }
        let n = m.values.len();
        if v.index() >= n {
            return false;
        }
        let n_slots = n * 2;
        if self.memo_mark == 0 {
            self.memo_mark = 1;
        }
        if self.memo_stamp.len() < n_slots {
            self.memo_stamp.resize(n_slots, 0);
            self.memo_val.resize(n_slots, 0);
        }
        let mmark = self.memo_mark;
        let root_idx = v.index() << 1;
        if self.memo_stamp[root_idx] == mmark {
            return self.memo_val[root_idx] != 0;
        }
        if self.seen_stamp.len() < n_slots {
            self.seen_stamp.resize(n_slots, 0);
            self.parent.resize(n_slots, u32::MAX);
        }
        let (enq_mark, pop_mark) = match self.seen_mark.checked_add(2) {
            Some(hi) => {
                self.seen_mark = hi;
                (hi - 1, hi)
            }
            None => {
                self.seen_stamp.fill(0);
                self.seen_mark = 2;
                (1, 2)
            }
        };
        self.seen_stamp[root_idx] = enq_mark;
        self.parent[root_idx] = u32::MAX;
        self.work.clear();
        self.work.push(root_idx as u32);
        self.visited.clear();
        while let Some(cur_u32) = self.work.pop() {
            let cur_idx = cur_u32 as usize;
            if self.memo_stamp[cur_idx] == mmark {
                if self.memo_val[cur_idx] == 0 {
                    self.mark_fail_chain(cur_u32, mmark);
                    return false;
                }
                continue;
            }
            if self.seen_stamp[cur_idx] == pop_mark {
                continue;
            }
            self.seen_stamp[cur_idx] = pop_mark;
            self.visited.push(cur_u32);
            if self.visited.len() > UNIFORM_CONE {
                let full = self.full.get_or_insert_with(|| WaveUniform::of_with(m, &self.writes));
                return full.uniform(v);
            }
            let x = ValueId((cur_idx >> 1) as u32);
            let flat = (cur_idx & 1) != 0;
            self.deps.clear();
            if !basis_of(m, x, flat, None, &self.writes, &mut self.deps) {
                self.mark_fail_chain(cur_u32, mmark);
                return false;
            }
            for i in 0..self.deps.len() {
                let (dx, dflat) = self.deps[i];
                if dx.index() >= n {
                    self.mark_fail_chain(cur_u32, mmark);
                    return false;
                }
                let di = (dx.index() << 1) | usize::from(dflat);
                let st = self.seen_stamp[di];
                if st != pop_mark {
                    if st != enq_mark {
                        self.seen_stamp[di] = enq_mark;
                        self.parent[di] = cur_u32;
                    }
                    self.work.push(di as u32);
                }
            }
        }
        self.has_memo = true;
        for &node in &self.visited {
            let ni = node as usize;
            self.memo_stamp[ni] = mmark;
            self.memo_val[ni] = 1;
        }
        true
    }
}

/// Wave uniformity, a greatest fixed point over the whole module: block branches are wave-level, so phis of uniform arms
/// are uniform. `value[v]`: `v` holds the same bits in every guest lane; `flat[v]`: mask `v` has the same bit in every guest lane.
#[derive(Default)]
pub(in crate::v2) struct WaveUniform {
    pub(super) value: Vec<bool>,
    pub(super) flat: Vec<bool>,
}

/// Values one path-uniformity walk visits before it gives up (fail-closed).
pub(super) const UNIFORM_CONE: usize = 4096;

/// A basis dependency: `(x, false)` needs `x` uniform, `(x, true)` needs mask `x` flat.
pub(super) type Dep = (ValueId, bool);

/// Appends `id`'s value (`flat` false) or flat basis to `out`; false when it is varying. A phi known to hold its arm
/// `taken` rests on that arm alone.
pub(super) fn basis_of(
    m: &Module,
    id: ValueId,
    flat: bool,
    taken: Option<ValueId>,
    writes: &BufferWrites,
    out: &mut Vec<Dep>,
) -> bool {
    match taken {
        Some(a) if matches!(m.values[id.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)) => {
            out.push((a, flat));
            true
        }
        _ if flat => flat_basis(m, id, out),
        _ => value_basis(m, id, writes, out),
    }
}

impl WaveUniform {
    #[cfg(test)]
    pub(in crate::v2) fn of(m: &Module) -> Self {
        Self::of_with(m, &BufferWrites::default())
    }

    pub(in crate::v2) fn of_with(m: &Module, writes: &BufferWrites) -> Self {
        let n = m.values.len();
        // Basis `2v` (value) and `2v + 1` (flat) span `deps[range[i].0..range[i].1]`.
        let mut deps: Vec<Dep> = Vec::with_capacity(2 * n);
        let mut range: Vec<(u32, u32)> = vec![(0, 0); 2 * n];
        let mut varying = vec![true; 2 * n];
        for i in 0..n {
            let lo = deps.len() as u32;
            varying[2 * i] = !value_basis(m, ValueId(i as u32), writes, &mut deps);
            range[2 * i] = (lo, deps.len() as u32);
        }
        // A flat bit is read only through a `(x, true)` dependency, so only those cones need a flat basis; every other stays varying, unread.
        let mut wanted = vec![false; n];
        let mut work: Vec<usize> = Vec::new();
        let want = |from: usize, deps: &[Dep], wanted: &mut [bool], work: &mut Vec<usize>| {
            for &(x, flat) in &deps[from..] {
                if flat && x.index() < n && !std::mem::replace(&mut wanted[x.index()], true) {
                    work.push(x.index());
                }
            }
        };
        want(0, &deps, &mut wanted, &mut work);
        while let Some(i) = work.pop() {
            let lo = deps.len();
            varying[2 * i + 1] = !flat_basis(m, ValueId(i as u32), &mut deps);
            range[2 * i + 1] = (lo as u32, deps.len() as u32);
            want(lo, &deps, &mut wanted, &mut work);
        }
        let (all, spans) = (&deps[..], &range[..]);
        let own = move |i: usize| {
            let ((a, b), (c, d)) = (spans[2 * i], spans[2 * i + 1]);
            all[a as usize..b as usize].iter().chain(&all[c as usize..d as usize])
        };
        let mut user_start = vec![0u32; n + 1];
        let mut last = vec![u32::MAX; n];
        for i in 0..n {
            if varying[2 * i] && varying[2 * i + 1] {
                continue;
            }
            let tag = i as u32;
            for &(x, _) in own(i) {
                let xi = x.index();
                if let Some(seen) = last.get_mut(xi)
                    && *seen != tag
                {
                    *seen = tag;
                    user_start[xi + 1] += 1;
                }
            }
        }
        for i in 0..n {
            user_start[i + 1] += user_start[i];
        }
        last.copy_from_slice(&user_start[..n]);
        let mut users = vec![ValueId(0); user_start[n] as usize];
        for i in 0..n {
            if varying[2 * i] && varying[2 * i + 1] {
                continue;
            }
            let u = ValueId(i as u32);
            for &(x, _) in own(i) {
                let xi = x.index();
                if xi < n {
                    let at = last[xi] as usize;
                    if at == user_start[xi] as usize || users[at - 1] != u {
                        users[at] = u;
                        last[xi] += 1;
                    }
                }
            }
        }
        let bases = Bases { deps: &deps, range: &range, varying: &varying };
        let mut s = Self { value: vec![true; n], flat: vec![true; n] };
        let mut work = Vec::new();
        for i in 0..n {
            if s.drop(&bases, ValueId(i as u32)) {
                work.push(ValueId(i as u32));
            }
        }
        while let Some(v) = work.pop() {
            for &u in &users[user_start[v.index()] as usize..user_start[v.index() + 1] as usize] {
                if s.drop(&bases, u) {
                    work.push(u);
                }
            }
        }
        s
    }

    /// Clears what `v` no longer earns; true when anything changed.
    pub(super) fn drop(&mut self, bases: &Bases, v: ValueId) -> bool {
        let mut changed = false;
        if self.value[v.index()] && !self.earns(bases, 2 * v.index()) {
            self.value[v.index()] = false;
            changed = true;
        }
        if self.flat[v.index()] && !self.earns(bases, 2 * v.index() + 1) {
            self.flat[v.index()] = false;
            changed = true;
        }
        changed
    }

    pub(super) fn earns(&self, bases: &Bases, i: usize) -> bool {
        !bases.varying[i]
            && bases.deps[bases.range[i].0 as usize..bases.range[i].1 as usize].iter().all(|&(x, flat)| {
                let set = if flat { &self.flat } else { &self.value };
                set.get(x.index()).copied().unwrap_or(false)
            })
    }

    /// `v` is wave-uniform in every instance.
    pub(in crate::v2) fn uniform(&self, v: ValueId) -> bool {
        self.value.get(v.index()).copied().unwrap_or(false)
    }

    /// `v` holds one value in every guest lane on a path where each phi `taken` maps holds that arm: `of`'s greatest
    /// fixed point over `v`'s basis cone alone, which a `Varying` basis anywhere in it refutes.
    pub(in crate::v2) fn on_path_with(
        m: &Module,
        v: ValueId,
        writes: &BufferWrites,
        taken: impl Fn(ValueId) -> Option<ValueId>,
    ) -> bool {
        let mut seen = FxSet::default();
        let mut work = vec![(v, false)];
        let mut deps = Vec::new();
        while let Some((x, flat)) = work.pop() {
            if x.index() >= m.values.len() || seen.len() > UNIFORM_CONE {
                return false;
            }
            if !seen.insert((x, flat)) {
                continue;
            }
            deps.clear();
            if !basis_of(m, x, flat, taken(x), writes, &mut deps) {
                return false;
            }
            work.extend_from_slice(&deps);
        }
        true
    }
}

/// `WaveUniform::of`'s bases: basis `i` depends on `deps[range[i].0..range[i].1]`.
pub(super) struct Bases<'a> {
    pub(super) deps: &'a [Dep],
    pub(super) range: &'a [(u32, u32)],
    pub(super) varying: &'a [bool],
}

/// Appends `xs` as uniform (`flat` false) or flat dependencies; always true (a non-varying basis).
pub(super) fn needs(out: &mut Vec<Dep>, xs: impl IntoIterator<Item = ValueId>, flat: bool) -> bool {
    out.extend(xs.into_iter().map(|x| (x, flat)));
    true
}

pub(super) fn value_basis(m: &Module, id: ValueId, writes: &BufferWrites, out: &mut Vec<Dep>) -> bool {
    let v = &m.values[id.index()];
    if v.guard.is_some() {
        return false;
    }
    match &v.op {
        Op::Bits(_)
        | Op::EntryExec
        | Op::Input(Input::UserSgpr(_))
        | Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::Pc(_))
        | Op::Lane(LaneOp::ReadFirst, _)
        | Op::Descriptor(ResourceProvenance::Root { .. } | ResourceProvenance::ImmediateSampler(_)) => true,
        Op::Mask(MaskOp::LaneBit, a) => needs(out, a.as_slice().iter().copied(), true),
        // The console's one lane index is a copy in every lane here, and those differ where it rests on an unstable load.
        Op::Lane(LaneOp::Read, a) => needs(out, a.as_slice().get(1).copied(), false),
        Op::Mask(MaskOp::Mbcnt { .. }, _) => false,
        // A ballot's bits come from every lane's condition, but form one wave-wide mask each lane holds whole.
        Op::Mask(MaskOp::Ballot, _) => true,
        Op::Descriptor(ResourceProvenance::Table { index, .. } | ResourceProvenance::Heap { index, .. }) => needs(out, [*index], false),
        Op::Phi(arms) => needs(out, arms.iter().map(|&(_, a)| a).filter(|&a| a != id), false),
        // A pending or dead arm has no value here, but holds guest SGPRs, the same in every lane.
        Op::DescriptorPhi(arms) => needs(
            out,
            arms.iter().filter_map(|(_, arm)| match arm {
                DescriptorArm::Bound(a) => Some(*a),
                _ => None,
            }),
            false,
        ),
        Op::Loaded(e) => match &m.values[e.0.index()].op {
            Op::Mem(a) if m.values[e.0.index()].guard.is_none() => uniform_load_basis(m, a, writes, out),
            _ => false,
        },
        Op::Mask(..) | Op::Select { .. } | Op::Int(..) | Op::Fp(..) | Op::Cvt(..) | Op::Bitcast(_) | Op::Extract { .. } | Op::Compose(_) | Op::DescWord { .. } => {
            v.op.for_each_operand(|x| out.push((x, false)));
            true
        }
        _ => false,
    }
}

/// One stable load from a uniform address under a uniform guard returns the same bits to every lane, if every lane runs it; a scalar load ignores EXEC.
pub(super) fn uniform_load_basis(m: &Module, a: &MemAccess, writes: &BufferWrites, out: &mut Vec<Dep>) -> bool {
    let every_lane = match a.space {
        MemSpace::Scalar => true,
        MemSpace::Buffer | MemSpace::Global | MemSpace::CodeConst => {
            matches!(a.address, Address::Offset { .. } | Address::Pointer { .. })
                && !a.flags.swizzled
                && !a.flags.tfe
                && !a.flags.lwe
                && all_lanes(m, a.lanes.0)
        }
        _ => false,
    };
    if a.op != MemOp::Load || !every_lane || !stable_load(m, a, writes) {
        return false;
    }
    needs(out, address_operands(a).into_iter().chain(a.guard), false)
}

/// Every guest lane's bit of `x` is set, absent lanes of a partial compute wave included.
pub(super) fn all_lanes(m: &Module, mut x: ValueId) -> bool {
    while let Op::Bitcast(inner) = m.values[x.index()].op {
        x = inner;
    }
    own_lane_set(m, x) || matches!(m.values[x.index()].op, Op::Bits(k) if k & guest_full(m) == guest_full(m))
}

pub(super) fn guest_full(m: &Module) -> u64 {
    low(m.guest.lanes())
}

pub(super) fn flat_basis(m: &Module, id: ValueId, out: &mut Vec<Dep>) -> bool {
    let v = &m.values[id.index()];
    if v.guard.is_some() {
        return false;
    }
    match &v.op {
        Op::Bits(0) => true,
        Op::Bits(k) => *k & guest_full(m) == guest_full(m),
        Op::EntryExec | Op::Mask(MaskOp::Launch | MaskOp::Wqm, _) => own_lane_set(m, id),
        // A ballot leaves absent lanes and PS helpers clear, so only whole non-pixel waves give every lane the bit `c`.
        Op::Mask(MaskOp::Ballot, a) if m.stage != HwStage::Ps && (!compute(m.stage) || whole_waves(m)) => {
            needs(out, a.as_slice().iter().copied(), false)
        }
        Op::Mask(
            MaskOp::And | MaskOp::Or | MaskOp::Xor | MaskOp::AndN2 | MaskOp::OrN2 | MaskOp::Not | MaskOp::Nand | MaskOp::Nor | MaskOp::Xnor,
            a,
        ) => needs(out, a.as_slice().iter().copied(), true),
        Op::Select { condition, yes, no } => {
            out.extend([(*condition, false), (*yes, true), (*no, true)]);
            true
        }
        Op::Phi(arms) => needs(out, arms.iter().map(|&(_, a)| a).filter(|&a| a != id), true),
        Op::Bitcast(x) => all_lanes(m, *x) || needs(out, [*x], true),
        _ => false,
    }
}
