use super::super::super::contracts::{Phase, V2Error};
use super::super::super::ir::{
    DescKind, DescWord, FxMap, ImageDim, IntOp, LaneOp, Module, Op, ResourceProvenance, TableBounds, Ty, ValueId,
};
use super::super::super::lift_cfg::{SiteCx, Skeleton};
use super::super::Facts;
use super::address::{OFFSET_RANGE, const_u32, written_lane};
use super::code_addr::same_type_source;
use super::waterfall::{Waterfalls, has_waterfall_candidate, waterfall_compares};
use super::*;
use crate::ResourceType;

pub(super) const MIXED_JOIN: &str = "immediate and bound descriptors meet at one join";
pub(super) const DISTINCT_SAMPLERS: &str = "distinct immediate samplers meet at one join";

/// Why arm `arm` of join `j` stays unbound: an unresolved leaf or all-pending join, or an all-zero immediate beside
/// bound arms; `None` for a live arm.
pub(super) fn stale_arm(j: &Join, arm: &Origin) -> Option<&'static str> {
    if let Some(reason) = pending_arm(arm) {
        return Some(reason);
    }
    matches!(arm, Origin::Immediate([0, 0, 0, 0])).then_some(match j.live {
        Some(Constant::One(_)) => DISTINCT_SAMPLERS,
        _ => MIXED_JOIN,
    })
}

/// A join whose live arms agree (bound, or one immediate sampler): its all-zero and unresolved arms stay stale.
pub(super) fn zero_arms_only(origin: &Origin) -> bool {
    matches!(origin, Origin::Join(j) if matches!(j.live, Some(Constant::None | Constant::One(_))))
}

/// How an origin's leaves agree on constant descriptor words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Constant {
    /// No constant leaf.
    None,
    /// Every leaf is these words: one descriptor, no join.
    One([u32; 4]),
    /// Constant leaves with different words.
    Distinct,
    /// Constant leaves beside bound, root or unresolved ones.
    Mixed,
}

pub(super) fn join_constants(a: Constant, b: Constant) -> Constant {
    match (a, b) {
        (Constant::None, Constant::None) => Constant::None,
        (Constant::One(x), Constant::One(y)) if x == y => Constant::One(x),
        (Constant::One(_), Constant::One(_)) => Constant::Distinct,
        (Constant::Mixed, _) | (_, Constant::Mixed) => Constant::Mixed,
        (Constant::None, _) | (_, Constant::None) => Constant::Mixed,
        _ => Constant::Distinct,
    }
}

pub(super) fn immediate(origin: &Origin) -> Constant {
    match origin {
        Origin::Immediate(words) => Constant::One(*words),
        Origin::Join(j) => j.constant,
        Origin::Fetch { .. } | Origin::Root { .. } | Origin::RayMemory { .. } | Origin::Pending(_) => {
            Constant::None
        }
    }
}

/// The table/heap entry index of a fetch, computed at the fetch site.
pub(crate) fn entry_index(
    cx: &mut SiteCx<'_>,
    fetch: &Fetch,
    soffset: Option<ValueId>,
) -> Result<ValueId, V2Error> {
    use super::super::super::ir::Args;
    let shift = fetch.heap.entry_shift();
    let mut dynamic: Vec<(ValueId, u32)> = fetch.terms.clone();
    dynamic.extend(soffset.map(|s| (s, 1)));
    if dynamic.is_empty() {
        let k = (fetch.constant >> shift) as u64;
        if k > u64::from(u32::MAX) {
            return Err(cx.refuse(Phase::Lift, OFFSET_RANGE));
        }
        return Ok(cx.konst(Ty::U32, k));
    }
    let mut sum = cx.konst(Ty::U32, (fetch.constant as u64) & 0xffff_ffff);
    for (d, times) in dynamic {
        let term = match times {
            1 => d,
            _ => {
                let k = cx.konst(Ty::U32, u64::from(times));
                cx.push(Ty::U32, Op::Int(IntOp::Mul, Args::new(&[d, k])))
            }
        };
        sum = cx.push(Ty::U32, Op::Int(IntOp::Add, Args::new(&[sum, term])));
    }
    let amount = cx.konst(Ty::U32, u64::from(shift));
    Ok(cx.push(
        Ty::U32,
        Op::Int(IntOp::Lshr, super::super::super::ir::Args::new(&[sum, amount])),
    ))
}

/// The provenance a fetch site materializes for one need.
pub(crate) fn fetch_provenance(
    fetch: &Fetch,
    index: ValueId,
    kind: ResourceType,
) -> ResourceProvenance {
    match fetch.heap {
        Heap::Table | Heap::SamplerTable => ResourceProvenance::Table {
            slot: fetch.slot,
            index,
            kind,
            bounds: TableBounds::Header,
        },
        Heap::Views | Heap::Samplers => ResourceProvenance::Heap { index, kind },
    }
}

fn transparent(op: &Op) -> bool {
    matches!(
        op,
        Op::Compose(_) | Op::Extract { .. } | Op::Bitcast(_) | Op::Phi(_) | Op::Select { .. }
    )
}

/// Bits of a `kind` descriptor word a `DescWord` reproduces exactly: RDNA2 T# extents, levels, base array,
/// the view-invariant bits and the bits the ISA defines zero (which `DescWord` reads as zero); V# base
/// address (48 bits) and `NUM_RECORDS`. Every other bit is refused.
pub(crate) fn admitted_bits(kind: DescKind, word: DescWord) -> u32 {
    match word {
        DescWord::Image(1) => 0b11 << 30,
        DescWord::Image(2) => 0x3FFF_FFFF,
        DescWord::Image(3) => 0x000F_F000 | 0xF000_0000,
        DescWord::Image(4) => {
            // Table 45: bit 141 is Pitch[13] of 1D/2D/2D-MSAA views only; bits 142-143 are reserved.
            let pitch_free = match kind {
                DescKind::Image(s) => s.arrayed || matches!(s.dim, ImageDim::D3 | ImageDim::Cube),
                _ => false,
            };
            0x1FFF | 0x1FFF << 16 | 0xC000 | if pitch_free { 0x2000 } else { 0 }
        }
        DescWord::BufferAddress(0) | DescWord::BufferRecords => u32::MAX,
        DescWord::BufferAddress(1) => 0xFFFF,
        _ => 0,
    }
}

/// The descriptor kind a `DescWord` of `desc` queries.
fn word_kind(m: &Module, desc: ValueId) -> DescKind {
    match m.values[desc.index()].ty {
        Ty::Desc(k) => k,
        _ => DescKind::Buffer,
    }
}

/// The `DescWord` that entry dword `dword` of a `kind` descriptor reads, when it has admitted bits.
pub(crate) fn desc_word(kind: DescKind, dword: u32) -> Option<DescWord> {
    match (kind, dword) {
        (DescKind::Image(_), 1..=4) => Some(DescWord::Image(dword as u8)),
        (DescKind::Buffer | DescKind::TypedBuffer, 0 | 1) => Some(DescWord::BufferAddress(dword as u8)),
        (DescKind::Buffer | DescKind::TypedBuffer, 2) => Some(DescWord::BufferRecords),
        _ => None,
    }
}

/// The descriptor a fetch's words read as data query: its own image or buffer-shaped use, else an S# (whose
/// words no `DescWord` reads) for a sampler entry, else a sibling fetch's of the same entry, else a buffer.
pub(super) fn data_kind(
    own: &[(DescKind, ResourceType)],
    siblings: &[(DescKind, ResourceType)],
    fetch: &Fetch,
) -> (DescKind, ResourceType) {
    let sampler = (DescKind::Sampler, ResourceType::Sampler);
    let is_sampler = fetch.heap == Heap::Samplers
        || fetch.kind == Some(ResourceType::Sampler)
        || own.contains(&sampler);
    let shaped = |needs: &[(DescKind, ResourceType)]| {
        let image = needs.iter().find(|(k, _)| matches!(k, DescKind::Image(_)));
        let buffer = needs.iter().find_map(|&(k, r)| match k {
            DescKind::Buffer | DescKind::TypedBuffer => Some((k, r)),
            DescKind::Bvh => Some((DescKind::Buffer, r)),
            _ => None,
        });
        image.copied().or(buffer)
    };
    shaped(own)
        .or_else(|| is_sampler.then_some(sampler))
        .or_else(|| shaped(siblings))
        .unwrap_or_else(|| (DescKind::Buffer, ray_resource(fetch)))
}

/// A data-only V#'s resource type: its declared range, else a read-only view.
pub(super) fn ray_resource(fetch: &Fetch) -> ResourceType {
    let use_ = AccessUse {
        kind: DescKind::Buffer,
        writes: false,
        scalar: false,
    };
    use_.resource(fetch.kind)
}

/// The entry and width a fetch reads, with wave-uniform copies of one index (`readfirstlane`) identified.
pub(super) fn entry_key(m: &Module, f: &Fetch) -> (u8, Heap, i64, u8, Vec<(ValueId, u32)>) {
    let mut terms: Vec<(ValueId, u32)> = (f.terms.iter())
        .map(|&(t, times)| {
            let t = same_type_source(m, t);
            let t = match &m.values[t.index()].op {
                Op::Lane(LaneOp::ReadFirst, a) => same_type_source(m, a.as_slice()[0]),
                _ => t,
            };
            (t, times)
        })
        .collect();
    terms.sort();
    (f.slot, f.heap, f.constant, f.dwords, terms)
}

/// Fetches whose words reach a use other than a copy or a resource operand.
pub(super) fn data_fetches(m: &Module, fetches: &FxMap<ValueId, Fetch>, facts: &[Facts]) -> Vec<ValueId> {
    if fetches.is_empty() {
        return Vec::new();
    }
    let mut reaches = vec![false; m.values.len()];
    let mut stack: Vec<ValueId> = Vec::new();
    let mut data = |v: ValueId| {
        if reaches.get_mut(v.index()).is_some_and(|r| !std::mem::replace(r, true)) {
            stack.push(v);
        }
    };
    for v in &m.values {
        if let Some(g) = v.guard {
            data(g.0);
        }
        match &v.op {
            Op::Select { condition, .. } => data(*condition),
            op if transparent(op) => {}
            op => op.for_each_operand(&mut data),
        }
    }
    for b in &m.blocks {
        data(b.exec.0);
        b.terminator.edges().for_each(|e| data(e.exec.0));
        match &b.terminator {
            super::super::super::cfg::Terminator::If { condition, .. } => data(*condition),
            super::super::super::cfg::Terminator::Switch { selector, .. } => data(*selector),
            _ => {}
        }
    }
    for f in facts {
        let resource = resource_uses(f);
        (f.uses.iter())
            .filter(|u| !resource.as_slice().iter().any(|r| r.0 == u.operand))
            .for_each(|u| data(u.value));
    }
    while let Some(v) = stack.pop() {
        let mut copy = |o: ValueId| {
            if !std::mem::replace(&mut reaches[o.index()], true) {
                stack.push(o);
            }
        };
        match &m.values[v.index()].op {
            Op::Select { yes, no, .. } => {
                copy(*yes);
                copy(*no);
            }
            op if transparent(op) => op.for_each_operand(copy),
            _ => {}
        }
    }
    let mut out: Vec<ValueId> = (fetches.keys().copied())
        .filter(|def| reaches.get(def.index()).copied().unwrap_or(false))
        .collect();
    out.sort();
    out
}

/// Per-dword masks of bits that may carry descriptor bits no `DescWord` reproduces.
pub(super) type Bad = Vec<u32>;

pub(super) fn dwords_of(ty: Ty) -> usize {
    (ty.bits().unwrap_or(32) as usize).div_ceil(32)
}

fn to_u64(b: &[u32]) -> u64 {
    u64::from(b.first().copied().unwrap_or(0)) | u64::from(b.get(1).copied().unwrap_or(0)) << 32
}

fn from_u64(x: u64, n: usize) -> Bad {
    [x as u32, (x >> 32) as u32][..n.min(2)].to_vec()
}

/// `v` as a constant of up to 64 bits.
fn const_bits(m: &Module, v: ValueId) -> Option<u64> {
    let value = &m.values[v.index()];
    match (&value.op, value.ty) {
        (_, Ty::U32) => const_u32(m, v, 8).map(u64::from),
        (Op::Bits(b), _) => Some(*b),
        (Op::Bitcast(x), _) => const_bits(m, *x),
        (Op::Compose(parts), _) if parts.len() == 2 => {
            Some(const_u32(m, parts[0], 8)? as u64 | u64::from(const_u32(m, parts[1], 8)?) << 32)
        }
        _ => None,
    }
}

/// Every bit at or above the lowest set bit: what an add's carries can reach.
fn smear_up(x: u64) -> u64 {
    if x == 0 { 0 } else { !0u64 << x.trailing_zeros() }
}

/// Every bit at or below the highest set bit.
fn smear_down(x: u64) -> u64 {
    if x == 0 { 0 } else { !0u64 >> x.leading_zeros() }
}

pub(super) struct Lattice<'a> {
    pub(super) m: &'a Module,
    pub(super) fetches: &'a FxMap<ValueId, Fetch>,
    /// Whether a phi or select carries any arm's bad bits; off, only the bits every arm shares.
    pub(super) through_phis: bool,
    /// Waterfall compares, whose outcome no reader observes.
    pub(super) waterfalls: &'a Waterfalls,
    /// Indexed by `ValueId`; `None` is a value no transfer has reached.
    pub(super) bad: Vec<Option<Bad>>,
}

impl Lattice<'_> {
    pub(super) fn of(&self, v: ValueId) -> Option<&Bad> {
        self.bad.get(v.index()).and_then(Option::as_ref)
    }

    pub(super) fn word(&self, v: ValueId) -> u64 {
        self.of(v).map_or(0, |b| to_u64(b))
    }

    pub(super) fn clean(&self, v: ValueId) -> bool {
        self.of(v).is_none_or(|b| b.iter().all(|&x| x == 0))
    }

    /// The seed of a fetch result: `DescWord` parts expose their admitted bits, every other dword is opaque.
    pub(super) fn seed(&self, def: ValueId) -> Bad {
        let m = self.m;
        let value = &m.values[def.index()];
        let n = dwords_of(value.ty);
        let part = |k: usize| match &value.op {
            Op::Compose(parts) => parts.get(k).copied(),
            Op::DescWord { .. } if k == 0 => Some(def),
            _ => None,
        };
        (0..n)
            .map(|k| match part(k).map(|p| &m.values[p.index()].op) {
                Some(&Op::DescWord { desc, word }) => !admitted_bits(word_kind(m, desc), word),
                _ => u32::MAX,
            })
            .collect()
    }

    /// The bad bits of `v`'s result; `Err` when `v` observes bad bits of an operand as a whole.
    pub(super) fn transfer(&self, v: ValueId) -> Result<Option<Bad>, ValueId> {
        let m = self.m;
        let value = &m.values[v.index()];
        if self.fetches.contains_key(&v) {
            return Ok(Some(self.seed(v)));
        }
        if let Op::DescWord { desc, word } = value.op {
            return Ok(Some(vec![!admitted_bits(word_kind(m, desc), word)]));
        }
        if self.waterfalls.contains_key(&v) {
            return Ok(None);
        }
        let n = dwords_of(value.ty);
        let mut all_clean = value.guard.is_none_or(|g| self.clean(g.0));
        if all_clean {
            value.op.for_each_operand(|o| all_clean &= self.clean(o));
        }
        if all_clean {
            return Ok(None);
        }
        if value.guard.is_some_and(|g| !self.clean(g.0)) {
            return Err(v);
        }
        let k = |x: ValueId| const_bits(m, x);
        let w = value.ty.bits().unwrap_or(32).min(64);
        let all = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
        let scalar = |x: u64| Ok(Some(from_u64(x & all, n)));
        match &value.op {
            Op::Bitcast(x) => {
                let mut b = self.of(*x).cloned().unwrap_or_default();
                b.resize(n, 0);
                Ok(Some(b))
            }
            Op::Compose(parts) => {
                let mut out = Vec::with_capacity(n);
                for &p in parts {
                    let pn = dwords_of(m.values[p.index()].ty);
                    if m.values[p.index()].ty.bits().is_some_and(|b| b % 32 != 0) && !self.clean(p) {
                        return Err(v);
                    }
                    let b = self.of(p).map_or(&[][..], Vec::as_slice);
                    let take = b.len().min(pn);
                    out.extend_from_slice(&b[..take]);
                    out.resize(out.len() + pn - take, 0);
                }
                out.resize(n, 0);
                Ok(Some(out))
            }
            Op::Extract { value: x, index } => {
                let per = n;
                let b = self.of(*x).map_or(&[][..], Vec::as_slice);
                let at = usize::from(*index) * per;
                Ok(Some((at..at + per).map(|i| b.get(i).copied().unwrap_or(0)).collect()))
            }
            Op::Select { condition, .. } if !self.clean(*condition) => Err(v),
            Op::Phi(arms) => {
                let bits = |a: ValueId, k: usize| self.of(a).and_then(|b| b.get(k)).copied().unwrap_or(0);
                let merge = |k: usize| {
                    if self.through_phis {
                        arms.iter().fold(0, |o, &(_, a)| o | bits(a, k))
                    } else {
                        arms.iter().fold(u32::MAX, |o, &(_, a)| o & bits(a, k))
                    }
                };
                Ok(Some((0..n).map(merge).collect()))
            }
            Op::Select { yes, no, .. } => {
                let bits = |a: ValueId, k: usize| self.of(a).and_then(|b| b.get(k)).copied().unwrap_or(0);
                let merge = |k: usize| {
                    if self.through_phis {
                        bits(*yes, k) | bits(*no, k)
                    } else {
                        bits(*yes, k) & bits(*no, k)
                    }
                };
                Ok(Some((0..n).map(merge).collect()))
            }
            Op::Lane(LaneOp::ReadFirst, a) | Op::Lane(LaneOp::Read, a) => {
                let a = a.as_slice();
                if a.iter().skip(1).any(|&x| !self.clean(x)) {
                    return Err(v);
                }
                Ok(Some(self.of(lane_source(m, a)).cloned().unwrap_or_else(|| vec![0; n])))
            }
            Op::Lane(LaneOp::Write, a) => {
                let [value, lane, old] = a.as_slice()[..] else {
                    return Err(v);
                };
                if !self.clean(lane) {
                    return Err(v);
                }
                Ok(Some(vec![(self.word(value) | self.word(old)) as u32]))
            }
            Op::Int(op, args) if w == 32 || w == 64 => {
                let a = args.as_slice();
                let b = |i: usize| self.word(a[i]);
                let either = |i: usize, j: usize| b(i) | b(j);
                let masked = |keep: fn(u64) -> u64| -> u64 {
                    match (k(a[0]), k(a[1])) {
                        (_, Some(c)) => b(0) & keep(c),
                        (Some(c), _) => b(1) & keep(c),
                        _ => either(0, 1),
                    }
                };
                match (op, a.len()) {
                    (IntOp::And, 2) => scalar(masked(|c| c)),
                    (IntOp::Or, 2) => scalar(masked(|c| !c)),
                    (IntOp::AndN2, 2) => match k(a[1]) {
                        Some(c) => scalar(b(0) & !c),
                        None => scalar(either(0, 1)),
                    },
                    (IntOp::Xor | IntOp::OrN2 | IntOp::Nand | IntOp::Nor | IntOp::Xnor, 2) => {
                        scalar(either(0, 1))
                    }
                    (IntOp::Not, 1) => scalar(b(0)),
                    (IntOp::Shl | IntOp::Lshr | IntOp::Ashr, 2) => {
                        if !self.clean(a[1]) {
                            return Err(v);
                        }
                        let x = b(0);
                        let top = if x >> (w - 1) & 1 == 1 { all } else { 0 };
                        scalar(match (op, k(a[1]).map(|s| s as u32)) {
                            (IntOp::Shl, Some(s)) => x.checked_shl(s).unwrap_or(0),
                            (IntOp::Lshr, Some(s)) => x.checked_shr(s).unwrap_or(0),
                            (_, Some(s)) => x.checked_shr(s).unwrap_or(0) | (top & !(all >> s.min(63))),
                            (IntOp::Shl, None) => smear_up(x),
                            _ => smear_down(x) | top,
                        })
                    }
                    (IntOp::Bfe { signed }, 3) => {
                        if !self.clean(a[1]) || !self.clean(a[2]) {
                            return Err(v);
                        }
                        let x = b(0);
                        match (k(a[1]), k(a[2])) {
                            (Some(off), Some(width)) => {
                                let (off, width) = (off as u32, width as u32);
                                let (off, width) = (off & 31, width & 31);
                                let field = (x >> off) & ((1u64 << width) - 1);
                                let sign = *signed && width > 0 && field >> (width - 1) & 1 == 1;
                                scalar(field | if sign { all & !((1u64 << width) - 1) } else { 0 })
                            }
                            _ => scalar(if x == 0 { 0 } else { all }),
                        }
                    }
                    (IntOp::AlignBit, 3) => {
                        if !self.clean(a[2]) {
                            return Err(v);
                        }
                        let wide = b(0) << 32 | b(1);
                        match k(a[2]) {
                            Some(s) => scalar(wide >> (s & 31)),
                            None => scalar(smear_down(wide) & all),
                        }
                    }
                    (IntOp::Add | IntOp::Sub, 2) | (IntOp::AddCarry | IntOp::SubBorrow, 3) => {
                        scalar(smear_up(a.iter().fold(0, |acc, &x| acc | self.word(x))))
                    }
                    _ => Err(v),
                }
            }
            Op::Int(
                IntOp::CarryOut | IntOp::BorrowOut | IntOp::CarryOutWith | IntOp::BorrowOutWith,
                _,
            ) => Ok(Some(vec![1])),
            _ => Err(v),
        }
    }
}

/// The value a lane read copies: the scalar a `v_writelane` spill chain wrote to its constant lane.
fn lane_source(m: &Module, a: &[ValueId]) -> ValueId {
    match a {
        [src, lane] => const_u32(m, *lane, 8)
            .and_then(|k| written_lane(m, *src, k))
            .map_or(*src, |w| w.value),
        _ => a[0],
    }
}

/// Every value whose bad bits `Lattice::transfer` of `v` reads.
fn transfer_inputs(m: &Module, v: ValueId) -> Vec<ValueId> {
    let mut out = Vec::new();
    for_each_transfer_input(m, v, |x| out.push(x));
    out
}

/// `transfer_inputs` of `v` in the same order, without allocating.
fn for_each_transfer_input(m: &Module, v: ValueId, mut f: impl FnMut(ValueId)) {
    let value = &m.values[v.index()];
    value.op.for_each_operand(&mut f);
    if let Some(g) = value.guard {
        f(g.0);
    }
    if let Op::Lane(LaneOp::ReadFirst | LaneOp::Read, a) = &value.op {
        f(lane_source(m, a.as_slice()));
    }
}

/// Values an effect, a branch or an exec mask observes, closed over operands and guards; an unread
/// result (e.g. the SCC of an `s_and_b32` whose SCC is overwritten) observes nothing.
fn observed(m: &Module) -> Vec<bool> {
    use super::super::super::certify::{Effects, Roots, live_values, operands_and_guard};
    let roots = Roots { reachable: false, execs: true, effects: Effects::Placed };
    live_values(m.values.len(), roots.of(m), |v, out| operands_and_guard(m, v, out))
}

pub(crate) const WORDS_AS_DATA: &str = "descriptor words used as data";

/// Fetch words read as data must read only `DescWord`-admitted bits; a stale arm of a mixed phi or select on the
/// refusing path becomes `Op::Refused` for opt to discharge, and a waterfall compare of such words becomes `true`.
pub(crate) fn admit_descriptor_data(
    s: &mut Skeleton,
    fetches: &FxMap<ValueId, Fetch>,
) -> Result<(), V2Error> {
    if !has_seeds(s.module(), fetches) {
        return Ok(());
    }
    let waterfalls = if has_waterfall_candidate(s.module()) {
        s.with_placed(waterfall_compares)
    } else {
        FxMap::default()
    };
    let m = s.module();
    let users = transfer_users(m);
    let l = solve(m, fetches, &waterfalls, &users, true);
    let settled = settled_waterfalls_from(m, &l, &waterfalls);
    if let Err((error, stale)) = check_descriptor_data(m, fetches, &waterfalls, &users, &l) {
        if stale.is_empty() {
            return Err(error);
        }
        for (copy, arm) in stale {
            s.refuse_arm(copy, arm, WORDS_AS_DATA);
        }
        descriptor_data(s.module(), fetches, &waterfalls).map_err(|(error, _)| error)?;
    }
    for c in settled {
        s.settle(c, 1);
    }
    Ok(())
}

/// Whether any value seeds bad bits: without a fetch or a `DescWord` every value is clean.
pub(super) fn has_seeds(m: &Module, fetches: &FxMap<ValueId, Fetch>) -> bool {
    !fetches.is_empty() || m.values.iter().any(|v| matches!(v.op, Op::DescWord { .. }))
}

/// The arms of a phi or select: the operands whose bits it copies unchanged.
fn merge_arms(op: &Op) -> Option<Vec<ValueId>> {
    match op {
        Op::Phi(arms) => Some(arms.iter().map(|&(_, a)| a).collect()),
        Op::Select { yes, no, .. } => Some(vec![*yes, *no]),
        _ => None,
    }
}

/// Stale arms `(copy, arm)` of mixed data phis and selects behind each refusing reader: an arm `direct` sees descriptor
/// bits in, beside one it does not. A select condition or guard with bad bits is walked as a real reader.
fn stale_arms(l: &Lattice<'_>, direct: &Lattice<'_>, roots: &[ValueId]) -> StaleArms {
    let m = l.m;
    let mut seen = vec![false; m.values.len()];
    let mut work: Vec<ValueId> = roots.to_vec();
    let mut out = Vec::new();
    while let Some(v) = work.pop() {
        if std::mem::replace(&mut seen[v.index()], true) || l.fetches.contains_key(&v) {
            continue;
        }
        let value = &m.values[v.index()];
        let arms = merge_arms(&value.op).unwrap_or_default();
        work.extend(transfer_inputs(m, v).into_iter().filter(|&x| !arms.contains(&x) && !l.clean(x)));
        let stale = |a: ValueId| !direct.clean(a);
        let mixed = value.ty.is_data() && !arms.iter().all(|&a| stale(a));
        for a in arms {
            if mixed && stale(a) {
                out.push((v, a));
            } else if !l.clean(a) {
                work.push(a);
            }
        }
    }
    out.sort_unstable_by_key(|&(v, a)| (v.0, a.0));
    out.dedup();
    out
}

type StaleArms = Vec<(ValueId, ValueId)>;

/// Bad bits of every value at the fixpoint; without `through_phis` a phi or select is bad only where every arm is.
/// Visits values in the order of an index sweep then a FIFO of re-queued users, skipping only visits whose inputs
/// are all clean: a transfer that turns `Err` keeps its earlier bits, so the visit order is observable.
pub(super) fn solve<'a>(
    m: &'a Module,
    fetches: &'a FxMap<ValueId, Fetch>,
    waterfalls: &'a Waterfalls,
    users: &TransferUsers,
    through_phis: bool,
) -> Lattice<'a> {
    use std::cmp::Reverse;
    let n = m.values.len();
    let mut l = Lattice {
        m,
        fetches,
        through_phis,
        waterfalls,
        bad: vec![None; n],
    };
    let mut queued = vec![false; n];
    let mut sweep: std::collections::BinaryHeap<Reverse<u32>> = std::collections::BinaryHeap::new();
    let mut enqueue = |u: ValueId, queued: &mut [bool]| {
        if !std::mem::replace(&mut queued[u.index()], true) {
            sweep.push(Reverse(u.0));
        }
    };
    for &def in fetches.keys() {
        l.bad[def.index()] = Some(l.seed(def));
        for &u in users.of(def) {
            enqueue(u, &mut queued);
        }
    }
    for (i, v) in m.values.iter().enumerate() {
        if matches!(v.op, Op::DescWord { .. }) {
            enqueue(ValueId(i as u32), &mut queued);
        }
    }
    let mut work: std::collections::VecDeque<ValueId> = std::collections::VecDeque::new();
    loop {
        let (id, swept) = match sweep.pop() {
            Some(Reverse(i)) => (ValueId(i), true),
            None => match work.pop_front() {
                Some(id) => (id, false),
                None => break,
            },
        };
        let i = id.index();
        queued[i] = false;
        let Ok(Some(new)) = l.transfer(id) else {
            continue;
        };
        let old = l.bad[i].get_or_insert_with(Vec::new);
        if old.len() < new.len() {
            old.resize(new.len(), 0);
        }
        let mut changed = false;
        for (o, x) in old.iter_mut().zip(&new) {
            changed |= *o | x != *o;
            *o |= x;
        }
        if changed {
            for &u in users.of(id) {
                // The sweep has yet to reach a later user, which it visits in index order.
                if swept && u.index() > i {
                    if !std::mem::replace(&mut queued[u.index()], true) {
                        sweep.push(Reverse(u.0));
                    }
                } else if !std::mem::replace(&mut queued[u.index()], true) {
                    work.push_back(u);
                }
            }
        }
    }
    l
}

/// The refusal and the stale phi arms on its path, if any observed value reads non-admitted bits.
pub(super) fn descriptor_data(
    m: &Module,
    fetches: &FxMap<ValueId, Fetch>,
    waterfalls: &Waterfalls,
) -> Result<(), (V2Error, StaleArms)> {
    let users = transfer_users(m);
    let l = solve(m, fetches, waterfalls, &users, true);
    check_descriptor_data(m, fetches, waterfalls, &users, &l)
}

/// `descriptor_data` over `l`, the `through_phis` fixpoint of `m` by `users`.
pub(super) fn check_descriptor_data(
    m: &Module,
    fetches: &FxMap<ValueId, Fetch>,
    waterfalls: &Waterfalls,
    users: &TransferUsers,
    l: &Lattice<'_>,
) -> Result<(), (V2Error, StaleArms)> {
    let refusal = |offset: Option<usize>| {
        V2Error::Refused(super::super::super::contracts::Refusal {
            phase: Phase::Lift,
            offset,
            obligation: WORDS_AS_DATA,
            pass: None,
        })
    };
    let mut cands = Vec::new();
    for (i, b) in l.bad.iter().enumerate() {
        if b.as_ref().is_some_and(|w| w.iter().any(|&x| x != 0)) {
            cands.extend_from_slice(users.of(ValueId(i as u32)));
        }
    }
    cands.sort_unstable();
    cands.dedup();
    let mut errs = Vec::new();
    for u in cands {
        if let Err(v) = l.transfer(u) {
            errs.push((u, v));
        }
    }
    let mut first = None;
    let mut roots = Vec::new();
    if !errs.is_empty() {
        let observed_values = observed(m);
        for (u, v) in errs {
            if observed_values[u.index()] {
                first.get_or_insert(Some(m.values[v.index()].offset));
                roots.push(u);
            }
        }
    }
    for b in &m.blocks {
        let control = b.terminator.edges().map(|e| e.exec.0).chain([b.exec.0]).chain(match &b.terminator {
            super::super::super::cfg::Terminator::If { condition, .. } => Some(*condition),
            super::super::super::cfg::Terminator::Switch { selector, .. } => Some(*selector),
            _ => None,
        });
        for c in control.filter(|&c| !l.clean(c)) {
            first.get_or_insert(None);
            roots.push(c);
        }
    }
    match first {
        None => Ok(()),
        Some(offset) => {
            let direct = solve(m, fetches, waterfalls, users, false);
            Err((refusal(offset), stale_arms(l, &direct, &roots)))
        }
    }
}

/// Flat CSR of each value's readers by `transfer_inputs`.
pub(super) struct TransferUsers {
    off: Vec<u32>,
    val: Vec<ValueId>,
}

impl TransferUsers {
    pub(super) fn of(&self, v: ValueId) -> &[ValueId] {
        let i = v.index();
        &self.val[self.off[i] as usize..self.off[i + 1] as usize]
    }
}

/// The readers of each value, by `transfer_inputs`.
pub(super) fn transfer_users(m: &Module) -> TransferUsers {
    let n = m.values.len();
    let mut off = vec![0u32; n + 1];
    for i in 0..n {
        for_each_transfer_input(m, ValueId(i as u32), |x| off[x.index() + 1] += 1);
    }
    for i in 0..n {
        off[i + 1] += off[i];
    }
    let mut val = vec![ValueId(0); off[n] as usize];
    for i in 0..n {
        let v = ValueId(i as u32);
        for_each_transfer_input(m, v, |x| {
            let p = &mut off[x.index()];
            val[*p as usize] = v;
            *p += 1;
        });
    }
    off.copy_within(0..n, 1);
    off[0] = 0;
    TransferUsers { off, val }
}

/// Waterfall compares of fetched words the host does not reproduce, in a body whose quad derivatives read only
/// loop-invariant operands.
#[cfg(test)]
pub(super) fn settled_waterfalls(m: &Module, fetches: &FxMap<ValueId, Fetch>, waterfalls: &Waterfalls) -> Vec<ValueId> {
    settled_waterfalls_from(m, &solve(m, fetches, waterfalls, &transfer_users(m), true), waterfalls)
}

/// `settled_waterfalls` over `l`, the `through_phis` fixpoint of `m`.
pub(super) fn settled_waterfalls_from(m: &Module, l: &Lattice<'_>, waterfalls: &Waterfalls) -> Vec<ValueId> {
    let mut out: Vec<ValueId> = (waterfalls.iter())
        .filter(|(c, w)| {
            if w.quad {
                return false;
            }
            let mut dirty = false;
            m.values[c.index()].op.for_each_operand(|x| dirty |= !l.clean(x));
            dirty
        })
        .map(|(&c, _)| c)
        .collect();
    out.sort_unstable();
    out
}
