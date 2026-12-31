use super::*;

/// Bits per lane selector in a packed quad permutation (`quad_perm`, `ds_swizzle` quad mode).
const QUAD_SEL_BITS: u32 = 2;

/// A `QuadPerm` packed as the hardware encodes it: slot `q`'s source in bits `2q..2q+2`.
pub(in crate::v2) fn quad_packed(p: QuadPerm) -> u32 {
    p.0.iter().enumerate().fold(0, |acc, (q, &s)| acc | (u32::from(s & 3) << (QUAD_SEL_BITS * q as u32)))
}

/// The quad-relative source of slot `q` (0..4) under packed selectors `packed`.
pub(in crate::v2) fn quad_select(packed: u32, q: u32) -> u32 {
    (packed >> (QUAD_SEL_BITS * (q & 3))) & 3
}

/// DPP controls whose every source lane lies in the reader's own quad.
pub(in crate::v2) fn quad_local(ctrl: DppCtrl) -> bool {
    ctrl.quad_perm().is_some()
}

fn group_sources_run(m: &Module, model: WaveModel, group: u32, ps_quad: bool) -> bool {
    let whole_groups = || matches!(model, WaveModel::Native(_)) && group_threads(m).is_some_and(|n| n % group == 0);
    (compute(m.stage) && (hosted_whole(m, model) || whole_groups())) || (m.stage == HwStage::Ps && ps_quad)
}

/// Every source lane of a fetch-inactive exchange (`None`: permlane or bpermute) runs on the host: a compute lane of a whole host subgroup or, natively, of a whole aligned source group; a pixel quad-mate.
pub(in crate::v2) fn fetch_sources_run(m: &Module, model: WaveModel, ctrl: Option<DppCtrl>) -> bool {
    group_sources_run(m, model, ctrl.map_or(32, dpp_group), ctrl.is_some_and(quad_local))
}

/// Every source lane of a fetch-inactive `LaneOp` runs on the host.
pub(in crate::v2) fn fetch_op_sources_run(m: &Module, model: WaveModel, op: LaneOp) -> bool {
    match op {
        LaneOp::Dpp { ctrl, .. } => fetch_sources_run(m, model, Some(ctrl)),
        LaneOp::Swizzle(pattern) => group_sources_run(m, model, swizzle_group(pattern), LaneOp::swizzle_quad_perm(pattern).is_some()),
        _ => fetch_sources_run(m, model, None),
    }
}

/// Aligned lane group every source lane of `ds_swizzle_b32` `pattern` stays in.
pub(super) fn swizzle_group(pattern: u16) -> u32 {
    if LaneOp::swizzle_quad_perm(pattern).is_some() {
        return 4;
    }
    let (and, or, xor) = (pattern & 31, (pattern >> 5) & 31, (pattern >> 10) & 31);
    for (above, size) in [(0b11000u16, 8), (0b10000, 16)] {
        if and & above == above && or & above == 0 && xor & above == 0 {
            return size;
        }
    }
    32
}

/// The lane `ds_swizzle_b32` `pattern` reads for `lane` (mirrors `emit_spirv::math::lanes`).
pub(super) fn swizzle_source(pattern: u16, lane: u32) -> u32 {
    if pattern & 0x8000 != 0 {
        (lane & !3) + quad_select(u32::from(pattern & 0xff), lane)
    } else {
        let p = u32::from(pattern);
        let (and, or, xor) = (p & 31, (p >> 5) & 31, (p >> 10) & 31);
        (lane & !31) + ((((lane & 31) & and) | or) ^ xor)
    }
}

/// The aligned lane group every source lane of `ctrl` stays in; permlane and bpermute stay in 32 (`fetch_sources_run`).
pub(super) fn dpp_group(ctrl: DppCtrl) -> u32 {
    match ctrl {
        _ if quad_local(ctrl) => 4,
        DppCtrl::Lanes8(_) => 8,
        _ => 16,
    }
}

/// What one lane of a positional exchange reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LaneSrc {
    Lane(u32),
    /// A row shift's source left the row: `bound_ctrl` reads 0.
    Zero,
}

/// The lane a DPP16 control reads for `lane`, or `Zero` where a row shift leaves the row; `None` for controls this model lacks.
pub(super) fn dpp_source(ctrl: DppCtrl, lane: u32) -> Option<LaneSrc> {
    let (row, rl) = (lane & !15, lane & 15);
    let shifted = |s: Option<u32>| s.filter(|&s| s <= 15).map_or(LaneSrc::Zero, |s| LaneSrc::Lane(row + s));
    Some(match ctrl {
        DppCtrl::Quad(p) => LaneSrc::Lane((lane & !3) + quad_select(quad_packed(p), lane)),
        DppCtrl::RowMirror => LaneSrc::Lane(row + 15 - rl),
        DppCtrl::RowHalfMirror => LaneSrc::Lane((lane & !7) + 7 - (lane & 7)),
        DppCtrl::RowRor(n) => LaneSrc::Lane(row + ((rl + 16 - u32::from(n)) & 15)),
        DppCtrl::Lanes8(sel) => LaneSrc::Lane((lane & !7) + u32::from(sel[(lane & 7) as usize] & 7)),
        DppCtrl::RowShr(n) => shifted(rl.checked_sub(u32::from(n))),
        DppCtrl::RowShl(n) => shifted(Some(rl + u32::from(n))),
        _ => return None,
    })
}

/// Every lane of `ctrl` reads a source lane.
pub(super) fn dpp_valid(ctrl: DppCtrl) -> bool {
    (0..16).all(|l| matches!(dpp_source(ctrl, l), Some(LaneSrc::Lane(_))))
}

/// The source lane of an always-valid control ([`dpp_valid`]).
pub(super) fn dpp_lane(ctrl: DppCtrl, lane: u32) -> Option<u32> {
    match dpp_source(ctrl, lane) {
        Some(LaneSrc::Lane(l)) => Some(l),
        _ => None,
    }
}

/// The lane `v_permlane16`/`v_permlanex16` reads for `lane` under selects `lo`/`hi`.
pub(super) fn permlane_source(cross: bool, lo: u64, hi: u64, lane: u32) -> u32 {
    let rl = lane & 15;
    let sel = if rl >= 8 { hi } else { lo };
    let nibble = ((sel >> (4 * (rl & 7))) & 15) as u32;
    ((lane & !15) ^ if cross { 16 } else { 0 }) + nibble
}

/// Guest lanes of the widest wave, the size of per-lane proof arrays.
pub(super) const WAVE: usize = 64;
/// Values one reduction proof may evaluate.
const REDUCTION_NODES: usize = 256;
/// Distinct clusters one pixel reduction value may read, each one subgroup `Reduce`.
const MAX_CLUSTERS: usize = 4;
/// Operand depth of one launched-lanes proof.
pub(super) const LAUNCHED_DEPTH: usize = 48;

/// Each lane's value is `op` of `base` over the guest lanes of the cluster it reads: guest branches are wave-uniform, so a host subgroup `Reduce` sees every launched lane, and every other lane holds the identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::v2) struct PixelReduction {
    pub op: IntOp,
    pub base: ValueId,
    /// Distinct reduced clusters; their readers partition the guest lanes.
    pub clusters: Box<[PixelCluster]>,
}

/// An aligned power-of-two `cluster` of guest lanes whose reduction the lanes in `readers` hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) struct PixelCluster {
    pub cluster: u64,
    pub readers: u64,
}

impl PixelReduction {
    /// Every lane holds the same value.
    pub fn uniform(&self) -> bool {
        self.clusters.len() == 1
    }
}

/// `s` is a non-empty aligned power-of-two run of lanes.
pub(in crate::v2) fn aligned_cluster(s: u64) -> bool {
    let (n, start) = (s.count_ones(), s.trailing_zeros());
    n.is_power_of_two() && start % n == 0 && s >> start == u64::MAX >> (64 - n)
}

/// The value `op` leaves unchanged; `None` for ops a subgroup `Reduce` does not lower.
pub(in crate::v2) fn reduce_identity(op: IntOp) -> Option<u64> {
    Some(match op {
        IntOp::Min { signed: false } | IntOp::And => u64::from(u32::MAX),
        IntOp::Min { signed: true } => u64::from(i32::MAX as u32),
        IntOp::Max { signed: true } => u64::from(i32::MIN as u32),
        IntOp::Max { signed: false } | IntOp::Or | IntOp::Xor | IntOp::Add => 0,
        _ => return None,
    })
}

/// Values the emitter lowers as subgroup `Reduce`s: [`pixel_reductions`] of a graphics wave, [`lane_read_reduction`]s of a compute one.
pub(in crate::v2) fn reductions(m: &Module) -> FxMap<ValueId, PixelReduction> {
    if !compute(m.stage) {
        return pixel_reductions(m);
    }
    let mut out = FxMap::default();
    let mut block_of_val: Option<Vec<u32>> = None;
    let mut proofs: FxMap<(IntOp, ValueId), ReductionProof<'_>> = FxMap::default();
    for (i, v) in m.values.iter().enumerate() {
        if v.guard.is_some() || v.ty != Ty::U32 || !matches!(v.op, Op::Lane(LaneOp::Read, _)) {
            continue;
        }
        let vb = block_of_val.get_or_insert_with(|| value_blocks(m));
        let x = ValueId(i as u32);
        if let Some(r) = lane_read_reduction_with(m, x, vb, &mut proofs) {
            out.insert(x, r);
        }
    }
    out
}

/// Pixel or vertex values that hold, in each lane, `op` over an aligned cluster of guest lanes of a base whose inactive and unlaunched lanes hold `op`'s identity.
pub(in crate::v2) fn pixel_reductions(m: &Module) -> FxMap<ValueId, PixelReduction> {
    let mut out = FxMap::default();
    // Graphics guest branches are wave-uniform and a launched-lane mask holds no other lane, in a vertex wave as in a pixel one.
    if !matches!(m.stage, HwStage::Ps | HwStage::Vs) {
        return out;
    }
    let mut proofs: FxMap<(IntOp, ValueId), ReductionProof<'_>> = FxMap::default();
    for x in (0..m.values.len()).map(|i| ValueId(i as u32)) {
        if let Some(r) = pixel_reduction(m, x, &mut proofs) {
            out.insert(x, r);
        }
    }
    out
}

/// `Read(x, k)` of a constant lane, in a block every launched lane runs, whose `x` holds there `op` over one aligned cluster of a launch-gated base: one subgroup `Reduce` (25328ea424d08c00).
#[cfg(test)]
pub(in crate::v2) fn lane_read_reduction(m: &Module, read: ValueId) -> Option<PixelReduction> {
    let vb = value_blocks(m);
    let mut proofs = FxMap::default();
    lane_read_reduction_with(m, read, &vb, &mut proofs)
}

pub(super) fn lane_read_reduction_with<'a>(
    m: &'a Module,
    read: ValueId,
    block_of_val: &[u32],
    proofs: &mut FxMap<(IntOp, ValueId), ReductionProof<'a>>,
) -> Option<PixelReduction> {
    let v = m.values.get(read.index()).filter(|v| v.guard.is_none() && v.ty == Ty::U32)?;
    let Op::Lane(LaneOp::Read, a) = &v.op else { return None };
    let &[x, k] = a.as_slice() else { return None };
    let lane = (bits_of(m, k)? & u64::from(m.guest.lanes() - 1)) as usize;
    let blk = block_of_val.get(read.index()).copied().filter(|&b| b != u32::MAX)? as usize;
    if !runs_every_launched_lane(m, blk) {
        return None;
    }
    let op = chain_op(m, x)?;
    let base = base_of(m, op, reduce_identity(op)?, x)
        .filter(|&b| strip_same_width_bitcast(m, b) != strip_same_width_bitcast(m, x) && m.values[b.index()].ty.bits() == Some(32))?;
    let base_inner = strip_same_width_bitcast(m, base);
    let proof = proofs
        .entry((op, base_inner))
        .or_insert_with(|| ReductionProof { m, op, base: base_inner, covers: FxMap::default(), bits: FxMap::default() });
    let c = proof.cover(x, PIN_DEPTH * 4)?;
    let cluster = c.once[lane];
    ((!counts_lanes(op) || c.twice[lane] == 0) && aligned_cluster(cluster)).then(|| PixelReduction {
        op,
        base,
        clusters: [PixelCluster { cluster, readers: crate::v2::lift_alu::all_lanes(m.guest) }].into(),
    })
}

/// `op` combines a lane twice into another result (`Add`, `Xor`), unlike an idempotent one.
fn counts_lanes(op: IntOp) -> bool {
    !matches!(op, IntOp::Min { .. } | IntOp::Max { .. } | IntOp::And | IntOp::Or)
}

/// `x` as a cluster reduction, sharing one proof per (op, base) across the values of a chain.
fn pixel_reduction<'a>(
    m: &'a Module,
    x: ValueId,
    proofs: &mut FxMap<(IntOp, ValueId), ReductionProof<'a>>,
) -> Option<PixelReduction> {
    let v = m.values.get(x.index()).filter(|v| v.guard.is_none() && v.ty == Ty::U32)?;
    let inner_x = strip_same_width_bitcast(m, x);
    if !matches!(m.values.get(inner_x.index())?.op, Op::Int(..) | Op::Lane(..) | Op::Select { .. }) {
        return None;
    }
    let op = chain_op(m, x)?;
    let base = base_of(m, op, reduce_identity(op)?, x)
        .filter(|&b| strip_same_width_bitcast(m, b) != inner_x && m.values[b.index()].ty.bits() == v.ty.bits())?;
    let base_inner = strip_same_width_bitcast(m, base);
    let proof = proofs
        .entry((op, base_inner))
        .or_insert_with(|| ReductionProof { m, op, base: base_inner, covers: FxMap::default(), bits: FxMap::default() });
    let c = proof.cover(x, PIN_DEPTH * 4)?;
    let exact = counts_lanes(op);
    let mut clusters: Vec<PixelCluster> = Vec::new();
    for lane in 0..m.guest.lanes() as usize {
        let cluster = c.once[lane];
        if (exact && c.twice[lane] != 0) || !aligned_cluster(cluster) {
            return None;
        }
        if let Some(k) = clusters.iter_mut().find(|k| k.cluster == cluster) {
            k.readers |= 1 << lane;
        } else if clusters.len() < MAX_CLUSTERS {
            clusters.push(PixelCluster { cluster, readers: 1 << lane });
        } else {
            return None;
        }
    }
    Some(PixelReduction { op, base, clusters: clusters.into() })
}

fn strip_same_width_bitcast(m: &Module, mut x: ValueId) -> ValueId {
    for _ in 0..8 {
        let Some(v) = m.values.get(x.index()).filter(|v| v.guard.is_none()) else {
            break;
        };
        let Some(bits) = v.ty.bits() else {
            break;
        };
        if let Op::Bitcast(y) = v.op
            && m.values.get(y.index()).and_then(|yv| yv.ty.bits()) == Some(bits)
        {
            x = y;
        } else {
            break;
        }
    }
    x
}

/// The reducing op of the chain `x` ends, through first operands of selects and lane moves.
fn chain_op(m: &Module, mut x: ValueId) -> Option<IntOp> {
    for _ in 0..PIN_DEPTH * 4 {
        let inner = strip_same_width_bitcast(m, x);
        x = match &m.values.get(inner.index())?.op {
            Op::Int(o, _) if reduce_identity(*o).is_some() => return Some(*o),
            Op::Select { yes, .. } => *yes,
            Op::Lane(lop, a) => moved_source(*lop, a.as_slice())?,
            _ => return None,
        };
    }
    None
}

/// The data operand a lane op moves between lanes.
fn moved_source(op: LaneOp, a: &[ValueId]) -> Option<ValueId> {
    match op {
        LaneOp::Bpermute => a.get(1).copied(),
        _ => a.first().copied(),
    }
}

/// The base a reduction chain starts from, through first operands: `Select(LaneBit(mask), x, identity)` whose `mask` names only launched lanes.
fn base_of(m: &Module, op: IntOp, identity: u64, mut x: ValueId) -> Option<ValueId> {
    for _ in 0..PIN_DEPTH * 4 {
        let inner = strip_same_width_bitcast(m, x);
        let v = m.values.get(inner.index()).filter(|v| v.guard.is_none())?;
        x = match &v.op {
            Op::Select { condition, no, .. } if bits_of(m, strip_same_width_bitcast(m, *no)) == Some(identity) => {
                if let Some(mask) = m.values.get(condition.index()).and_then(|c| lane_bit_mask_of(&c.op))
                    && launched_mask(m, mask)
                {
                    return Some(x);
                }
                return None;
            }
            Op::Select { yes, .. } => *yes,
            Op::Int(o, a) if *o == op => *a.as_slice().first()?,
            Op::Lane(lop, a) => moved_source(*lop, a.as_slice())?,
            _ => return None,
        };
    }
    None
}

/// `x` is 0 or `Select(LaneBit(mask), _, 0)` with `mask` naming only launched lanes: 0 in every lane the host never launched (a guest FI=0 cross-lane source).
pub(in crate::v2) fn zero_where_unlaunched(m: &Module, x: ValueId) -> bool {
    let x = strip_same_width_bitcast(m, x);
    if bits_of(m, x) == Some(0) {
        return true;
    }
    let Some(Op::Select { condition, no, .. }) = m.values.get(x.index()).filter(|v| v.guard.is_none()).map(|v| &v.op) else {
        return false;
    };
    bits_of(m, strip_same_width_bitcast(m, *no)) == Some(0)
        && m.values
            .get(condition.index())
            .and_then(|c| lane_bit_mask_of(&c.op))
            .is_some_and(|mask| launched_mask(m, mask))
}

/// No bit of mask or lane word `x` names a lane the host never launched ([`launched_within`]).
pub(in crate::v2) fn launched_mask(m: &Module, x: ValueId) -> bool {
    launched_within(m, x, 0, &mut LaunchProof::default())
}

#[derive(Default)]
pub(super) struct LaunchProof {
    pub(super) open: Vec<(ValueId, u32)>,
    closed: FxSet<(ValueId, u32, usize)>,
    dependency: usize,
    #[cfg(test)]
    pub(super) steps: usize,
}

/// No bit `i` of mask or lane word `x` names a lane `i + base` the host never launched: built from the entry EXEC or launch mask by narrowing, unions, phis, selects and 32-bit halves.
pub(super) fn launched_within(m: &Module, x: ValueId, base: u32, proof: &mut LaunchProof) -> bool {
    // A phi cycle adds no lane its entering arms lack at the same lane offset.
    if let Some(i) = proof.open.iter().position(|&pair| pair == (x, base)) {
        proof.dependency = proof.dependency.min(i);
        return true;
    }
    let depth = proof.open.len();
    if depth >= LAUNCHED_DEPTH {
        return false;
    }
    if proof.closed.contains(&(x, base, depth)) {
        return true;
    }
    #[cfg(test)]
    {
        proof.steps += 1;
    }
    let outer = std::mem::replace(&mut proof.dependency, depth);
    proof.open.push((x, base));
    let at = |y: ValueId, b: u32, o: &mut LaunchProof| launched_within(m, y, b, o);
    let all = |xs: &[ValueId], o: &mut LaunchProof| xs.iter().all(|&y| at(y, base, o));
    let ok = match m.values.get(x.index()).map(|v| &v.op) {
        Some(Op::Bits(0)) => true,
        // A ballot names only lanes that run it, as the native lowering's `OpGroupNonUniformBallot` does.
        Some(Op::EntryExec | Op::Mask(MaskOp::Launch | MaskOp::Ballot, _)) => base == 0,
        Some(Op::Mask(MaskOp::Wqm, a)) => base == 0 && all(a.as_slice(), proof),
        Some(Op::Mask(MaskOp::And, a) | Op::Int(IntOp::And, a)) => a.as_slice().iter().any(|&y| at(y, base, proof)),
        Some(Op::Mask(MaskOp::AndN2, a) | Op::Int(IntOp::AndN2, a)) => a.as_slice().first().is_some_and(|&y| at(y, base, proof)),
        // A set bit of `p ^ q` is set in `p` or in `q`.
        Some(Op::Mask(MaskOp::Or | MaskOp::Xor, a) | Op::Int(IntOp::Or | IntOp::Xor, a)) => all(a.as_slice(), proof),
        Some(Op::Mask(MaskOp::FromBits | MaskOp::ToBits, a)) => all(a.as_slice(), proof),
        Some(Op::Mask(MaskOp::Half { high }, a)) => a.as_slice().first().is_some_and(|&y| base == if *high { 32 } else { 0 } && at(y, 0, proof)),
        Some(Op::Bitcast(y)) => at(*y, base, proof),
        Some(Op::Select { yes, no, .. }) => all(&[*yes, *no], proof),
        Some(Op::Compose(words)) if base == 0 && m.values.get(x.index()).and_then(|v| v.ty.bits()) == Some(64) => match words.as_slice() {
            &[lo, hi] => at(lo, 0, proof) && at(hi, 32, proof),
            _ => false,
        },
        Some(Op::Phi(arms)) => arms.iter().all(|&(_, y)| at(y, base, proof)),
        _ => false,
    };
    proof.open.pop();
    // Only proofs independent of outer cycle hypotheses survive a change of stack.
    if ok && proof.dependency == depth {
        proof.closed.insert((x, base, depth));
    }
    proof.dependency = outer.min(proof.dependency);
    ok
}

/// Per guest lane, the base lanes a reduction chain value combines at least once and at least twice.
#[derive(Clone, Copy)]
struct Cover {
    once: [u64; WAVE],
    twice: [u64; WAVE],
}

/// Covers of one (op, base) chain under guest semantics where every lane runs; arrays hold only the guest's lanes.
pub(super) struct ReductionProof<'a> {
    m: &'a Module,
    op: IntOp,
    base: ValueId,
    covers: FxMap<ValueId, Option<Box<Cover>>>,
    bits: FxMap<ValueId, Option<[u64; WAVE]>>,
}

impl ReductionProof<'_> {
    fn lanes(&self) -> usize {
        self.m.guest.lanes() as usize
    }

    fn cover(&mut self, x: ValueId, depth: u32) -> Option<Cover> {
        if let Some(c) = self.covers.get(&x) {
            return c.as_deref().copied();
        }
        if self.covers.len() + self.bits.len() >= REDUCTION_NODES {
            return None;
        }
        let c = self.eval_cover(x, depth.checked_sub(1)?);
        self.covers.insert(x, c.map(Box::new));
        c
    }

    fn eval_cover(&mut self, x: ValueId, d: u32) -> Option<Cover> {
        let n = self.lanes();
        let per_lane = |f: &dyn Fn(usize) -> u64| std::array::from_fn(|i| if i < n { f(i) } else { 0 });
        if x == self.base || strip_same_width_bitcast(self.m, x) == self.base {
            return Some(Cover { once: per_lane(&|i| 1 << i), twice: [0; WAVE] });
        }
        let v = self.m.values.get(x.index()).filter(|v| v.guard.is_none())?;
        match &v.op {
            Op::Bitcast(y)
                if v.ty.bits().is_some()
                    && self.m.values.get(y.index()).and_then(|yv| yv.ty.bits()) == v.ty.bits() =>
            {
                self.cover(*y, d)
            }
            Op::Int(o, a) if *o == self.op => {
                let &[p, q] = a.as_slice() else { return None };
                let (p, q) = (self.cover(p, d)?, self.cover(q, d)?);
                Some(Cover {
                    once: per_lane(&|i| p.once[i] | q.once[i]),
                    twice: per_lane(&|i| p.twice[i] | q.twice[i] | (p.once[i] & q.once[i])),
                })
            }
            Op::Select { condition, yes, no } => {
                let c = self.lane_bits(*condition, d)?;
                let (any_yes, any_no) = (c[..n].iter().any(|&b| b != 0), c[..n].iter().any(|&b| b == 0));
                let y = if any_yes { Some(self.cover(*yes, d)?) } else { None };
                let z = if any_no { Some(self.cover(*no, d)?) } else { None };
                let pick = |i: usize| if c[i] != 0 { y.unwrap() } else { z.unwrap() };
                Some(Cover { once: per_lane(&|i| pick(i).once[i]), twice: per_lane(&|i| pick(i).twice[i]) })
            }
            Op::Lane(..) => {
                let (src, from) = self.lane_map(x, d)?;
                // A bound_ctrl zero reduces no lane only for an op whose identity is 0.
                if reduce_identity(self.op) != Some(0) && from[..n].contains(&LaneSrc::Zero) {
                    return None;
                }
                let s = self.cover(src, d)?;
                let at = |k: &[u64; WAVE], i: usize| match from[i] {
                    LaneSrc::Lane(f) => k[f as usize],
                    LaneSrc::Zero => 0,
                };
                Some(Cover { once: per_lane(&|i| at(&s.once, i)), twice: per_lane(&|i| at(&s.twice, i)) })
            }
            _ => None,
        }
    }

    /// The source and what each lane reads, for positional reads that ignore EXEC.
    fn lane_map(&mut self, x: ValueId, d: u32) -> Option<(ValueId, [LaneSrc; WAVE])> {
        let m = self.m;
        let v = m.values.get(x.index()).filter(|v| v.guard.is_none())?;
        let Op::Lane(op, a) = &v.op else { return None };
        if writes_every_lane(op) {
            lane_sources(m, op, a.as_slice(), |y| self.lane_bits(y, d))
        } else {
            None
        }
    }

    /// Per-lane constant bits of `x` under guest semantics.
    fn lane_bits(&mut self, x: ValueId, depth: u32) -> Option<[u64; WAVE]> {
        if let Some(&k) = self.bits.get(&x) {
            return k;
        }
        if self.covers.len() + self.bits.len() >= REDUCTION_NODES {
            return None;
        }
        let k = self.eval_bits(x, depth.checked_sub(1)?);
        self.bits.insert(x, k);
        k
    }

    fn eval_bits(&mut self, x: ValueId, d: u32) -> Option<[u64; WAVE]> {
        let m = self.m;
        let n = self.lanes();
        let v = m.values.get(x.index()).filter(|v| v.guard.is_none())?;
        if let Op::Bits(c) = v.op {
            return Some([c; WAVE]);
        }
        if own_lane(m, x) {
            return Some(std::array::from_fn(|i| i as u64));
        }
        if let Some(mask) = lane_bit_mask_of(&v.op) {
            let k = const_lanes(m, mask, CONST_MASK_DEPTH)?;
            return Some(std::array::from_fn(|i| if i < n { (k >> i) & 1 } else { 0 }));
        }
        match &v.op {
            Op::Int(op, a) => {
                let ks = a.as_slice().iter().map(|&y| self.lane_bits(y, d)).collect::<Option<Vec<_>>>()?;
                let width = v.ty.bits().filter(|&b| b <= 64)?;
                let mut out = [0; WAVE];
                for (i, o) in out.iter_mut().enumerate().take(n) {
                    let k: Vec<u64> = ks.iter().map(|k| k[i]).collect();
                    *o = int_value(m, *op, a.as_slice(), &k, width)?;
                }
                Some(out)
            }
            Op::Select { condition, yes, no } => {
                let (c, y, z) = (self.lane_bits(*condition, d)?, self.lane_bits(*yes, d)?, self.lane_bits(*no, d)?);
                Some(std::array::from_fn(|i| if c[i] != 0 { y[i] } else { z[i] }))
            }
            Op::Bitcast(y) if v.ty.bits().is_some() && m.values.get(y.index()).and_then(|y| y.ty.bits()) == v.ty.bits() => self.lane_bits(*y, d),
            Op::Host(HostOp::BoolLogic { op, lhs, rhs }) => {
                use crate::v2::ir::BoolOp;
                let a = self.lane_bits(*lhs, d)?;
                match op {
                    BoolOp::Not => Some(std::array::from_fn(|i| u64::from(a[i] == 0))),
                    BoolOp::And => {
                        let b = self.lane_bits((*rhs)?, d)?;
                        Some(std::array::from_fn(|i| u64::from(a[i] != 0 && b[i] != 0)))
                    }
                    BoolOp::Or => {
                        let b = self.lane_bits((*rhs)?, d)?;
                        Some(std::array::from_fn(|i| u64::from(a[i] != 0 || b[i] != 0)))
                    }
                }
            }
            Op::Lane(..) => {
                let (src, from) = self.lane_map(x, d)?;
                let s = self.lane_bits(src, d)?;
                Some(std::array::from_fn(|i| match from[i] {
                    LaneSrc::Lane(f) => s[f as usize],
                    LaneSrc::Zero => 0,
                }))
            }
            _ => None,
        }
    }
}

/// Nested word `Compose`s one constant lane-mask evaluation may split through.
const CONST_MASK_DEPTH: u32 = 8;

/// The guest lanes of a constant mask or lane word: bits, two composed 32-bit words, and bitcasts, `ToBits`/`FromBits` views or 32-bit halves of one.
fn const_lanes(m: &Module, x: ValueId, depth: u32) -> Option<u64> {
    let full = crate::v2::lift_alu::all_lanes(m.guest);
    let v = m.values.get(x.index()).filter(|v| v.guard.is_none())?;
    // One-operand views follow acyclic SSA defs (no phi), so only the two-word split spends depth.
    match &v.op {
        Op::Bits(c) => Some(c & full),
        Op::Compose(w) if v.ty.bits() == Some(64) => {
            let d = depth.checked_sub(1)?;
            let word = |y: ValueId| const_lanes(m, y, d).filter(|&k| k >> 32 == 0 && m.values.get(y.index()).and_then(|y| y.ty.bits()) == Some(32));
            match *w.as_slice() {
                [lo, hi] => Some((word(lo)? | word(hi)? << 32) & full),
                _ => None,
            }
        }
        Op::Bitcast(y) if m.values.get(y.index()).and_then(|y| y.ty.bits()) == v.ty.bits() => const_lanes(m, *y, depth),
        Op::Mask(MaskOp::FromBits | MaskOp::ToBits, a) => const_lanes(m, *a.as_slice().first()?, depth),
        Op::Mask(MaskOp::Half { high }, a) => Some((const_lanes(m, *a.as_slice().first()?, depth)? >> if *high { 32 } else { 0 }) & u64::from(u32::MAX)),
        _ => None,
    }
}

/// A positional exchange that writes every lane: no DPP row or bank mask keeps an old value.
pub(super) fn writes_every_lane(op: &LaneOp) -> bool {
    !matches!(op, LaneOp::Dpp { row_mask, bank_mask, .. } if *row_mask != 15 || *bank_mask != 15)
}

/// The source and what each lane reads of a positional exchange that ignores EXEC (`Read`, `Bpermute`, fetch-inactive DPP or permlane), given per-lane constants of its selector operands.
pub(super) fn lane_sources(
    m: &Module,
    op: &LaneOp,
    a: &[ValueId],
    mut consts: impl FnMut(ValueId) -> Option<[u64; WAVE]>,
) -> Option<(ValueId, [LaneSrc; WAVE])> {
    let n = m.guest.lanes() as usize;
    let lane = |l: u64| Some(LaneSrc::Lane(u32::try_from(l).unwrap_or(u32::MAX)));
    let (src, from): (ValueId, [Option<LaneSrc>; WAVE]) = match (op, a) {
        (LaneOp::Read, &[src, k]) => (src, [lane(bits_of(m, k)? & (n as u64 - 1)); WAVE]),
        // Wave64 `ds_bpermute` reads its own 32-lane half.
        (LaneOp::Bpermute, &[addr, src]) => {
            let addr = consts(addr)?;
            (src, std::array::from_fn(|i| lane((i as u64 & 32) | ((addr[i] >> 2) & 31))))
        }
        (LaneOp::Swizzle(pattern), &[src]) => {
            (src, std::array::from_fn(|i| lane(u64::from(swizzle_source(*pattern, i as u32)))))
        }
        // Without `bound_ctrl` a lane whose source left the row keeps `old`.
        (LaneOp::Dpp { ctrl, fetch_inactive: true, bound_ctrl, .. }, &[src, _]) => {
            (src, std::array::from_fn(|i| dpp_source(*ctrl, i as u32).filter(|&s| *bound_ctrl || s != LaneSrc::Zero)))
        }
        (LaneOp::Permlane16 { cross, fetch_inactive: true, .. }, &[src, lo, hi]) => {
            let (lo, hi) = (consts(lo)?, consts(hi)?);
            (src, std::array::from_fn(|i| lane(u64::from(permlane_source(*cross, lo[i], hi[i], i as u32)))))
        }
        _ => return None,
    };
    let within = |f: &Option<LaneSrc>| matches!(*f, Some(LaneSrc::Zero)) || matches!(*f, Some(LaneSrc::Lane(l)) if (l as usize) < n);
    from[..n].iter().all(within).then(|| (src, std::array::from_fn(|i| if i < n { from[i].unwrap_or(LaneSrc::Zero) } else { LaneSrc::Lane(0) })))
}

/// Per-lane constants under guest semantics; `None` where a lane may hold another value.
pub(super) type LaneConsts = [Option<u64>; WAVE];

