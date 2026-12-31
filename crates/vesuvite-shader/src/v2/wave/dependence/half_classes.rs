use super::*;

/// Lanes of a graphics Wave64 half: its own host subgroup, whose lanes 32..63 never launch.
pub(super) const HALF: usize = 32;
/// Values one half-uniformity proof may label.
pub(super) const HALF_NODES: usize = 4096;
/// Operand depth one half-uniformity proof may descend.
const HALF_DEPTH: u32 = 192;

/// Where lane `i` of a graphics-half shuffle reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    /// A lane the host runs whenever lane `i` does.
    Lane(usize),
    /// Lanes 32..63, which never launch.
    Unlaunched,
    /// A lane the host need not run: a host subgroup may lack any other pixel quad or vertex, so its value is undefined there.
    Unknown,
}

/// Lane `i` itself, or in a pixel shader its quad-mate (Vulkan launches whole quads, helpers included); never another quad or vertex.
fn source_lane(m: &Module, i: usize, from: u32) -> Source {
    let f = from as usize;
    if f >= HALF {
        Source::Unlaunched
    } else if f == i || (m.stage == HwStage::Ps && f / 4 == i / 4) {
        Source::Lane(f)
    } else {
        Source::Unknown
    }
}

/// One label per lane of a half: lanes with equal labels provably hold equal values. A value's labels are its own, but
/// for a constant's and those a select or shuffle passes on.
#[derive(Clone, Copy, Debug, Default)]
enum Classes {
    #[default]
    Unlabeled,
    One(u32),
    /// `HALF` distinct labels in a row.
    Apart(u32),
    /// An entry of `HalfClasses::mixed`, never all one label.
    Mixed(u32),
}

/// A memoized `lane_bits` answer: an entry of `HalfClasses::lanes`.
#[derive(Clone, Copy, Debug, Default)]
enum Lanes {
    #[default]
    Unknown,
    Opaque,
    Known(u32),
}

fn slot<'v, T: Copy + Default>(memo: &'v mut Vec<T>, m: &Module, x: ValueId) -> &'v mut T {
    if memo.len() <= x.index() {
        memo.resize(m.values.len().max(x.index() + 1), T::default());
    }
    &mut memo[x.index()]
}

/// Operands a lane-wise op's labels keep inline.
pub(super) const OP_INLINE: usize = 4;

/// One lane's operand labels of a lane-wise op: inline up to [`OP_INLINE`], so equal exactly when the label lists are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum OpArgs {
    Inline([u32; OP_INLINE], u8),
    Spill(Box<[u32]>),
}

impl OpArgs {
    pub(super) fn new(ls: impl ExactSizeIterator<Item = u32>, sort: bool) -> Self {
        let n = ls.len();
        if n > OP_INLINE {
            let mut v: Box<[u32]> = ls.collect();
            if sort {
                v.sort_unstable();
            }
            return Self::Spill(v);
        }
        let mut a = [0; OP_INLINE];
        for (slot, l) in a.iter_mut().zip(ls) {
            *slot = l;
        }
        if sort {
            a[..n].sort_unstable();
        }
        Self::Inline(a, n as u8)
    }

    pub(super) fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline(a, n) => &a[..usize::from(*n)],
            Self::Spill(v) => v,
        }
    }
}

impl std::hash::Hash for OpArgs {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        let ls = self.as_slice();
        h.write_usize(ls.len());
        for &l in ls {
            h.write_u32(l);
        }
    }
}

/// Per-lane equality classes of graphics-half values, built from reach-uniform leaves, lane-wise ops and shuffles with known source lanes.
pub(in crate::v2) struct HalfClasses<'a> {
    m: &'a Module,
    reach: &'a [Reach],
    pub(super) writes: &'a BufferWrites,
    labels: Vec<Classes>,
    /// Values `labels` holds.
    labeled: usize,
    mixed: Vec<[u32; HALF]>,
    next: u32,
    consts: FxMap<u64, u32>,
    ops: FxMap<OpArgs, u32>,
    bits: Vec<Lanes>,
    lanes: Vec<[u64; HALF]>,
    pub(super) pins: FxMap<(LaneSet, ValueId, u32), Reach>,
    pinner: Pins<'a>,
}

impl<'a> HalfClasses<'a> {
    pub(in crate::v2) fn new(m: &'a Module, reach: &'a [Reach], writes: &'a BufferWrites) -> Self {
        Self {
            m,
            reach,
            writes,
            labels: Vec::new(),
            labeled: 0,
            mixed: Vec::new(),
            next: 0,
            consts: FxMap::default(),
            ops: FxMap::default(),
            bits: Vec::new(),
            lanes: Vec::new(),
            pins: FxMap::default(),
            pinner: Pins::new(m),
        }
    }

    /// `x`'s own copy equals every lane's: reach-uniform, a uniform load, or a graphics-half value whose 32 lanes share one class.
    pub(in crate::v2) fn settled(&mut self, x: ValueId) -> bool {
        let (m, reach) = (self.m, self.reach);
        if reach.get(x.index()) == Some(&Reach::Uniform) || uniform_load(m, reach, self.writes, x) {
            return true;
        }
        let local = reach.get(x.index()).is_some_and(|&r| r <= Reach::Half);
        if m.guest != Width::W64 || compute(m.stage) || !local {
            return false;
        }
        matches!(self.classes(x, HALF_DEPTH), Classes::One(_))
    }

    /// Distinct value classes over the half's 32 lanes: 1 means every lane holds the same value.
    pub(in crate::v2) fn distinct(&mut self, x: ValueId) -> usize {
        let c = self.classes(x, HALF_DEPTH);
        let mut c: [u32; HALF] = std::array::from_fn(|i| self.at(c, i));
        c.sort_unstable();
        1 + c.windows(2).filter(|w| w[0] != w[1]).count()
    }

    fn at(&self, c: Classes, lane: usize) -> u32 {
        match c {
            Classes::One(l) => l,
            Classes::Apart(base) => base + lane as u32,
            Classes::Mixed(k) => self.mixed[k as usize][lane],
            Classes::Unlabeled => unreachable!("a computed value has labels"),
        }
    }

    fn fresh(&mut self, n: u32) -> u32 {
        self.next += n;
        self.next - n
    }

    fn constant(&mut self, k: u64) -> u32 {
        if let Some(&l) = self.consts.get(&k) {
            return l;
        }
        let l = self.fresh(1);
        self.consts.insert(k, l);
        l
    }

    fn mix(&mut self, labels: [u32; HALF]) -> Classes {
        if labels.iter().all(|&l| l == labels[0]) {
            return Classes::One(labels[0]);
        }
        self.mixed.push(labels);
        Classes::Mixed(self.mixed.len() as u32 - 1)
    }

    fn classes(&mut self, x: ValueId, depth: u32) -> Classes {
        if let Some(&c) = self.labels.get(x.index())
            && !matches!(c, Classes::Unlabeled)
        {
            return c;
        }
        let c = self.compute(x, depth);
        *slot(&mut self.labels, self.m, x) = c;
        self.labeled += 1;
        c
    }

    /// Structural first, reach only at leaves: lower reach then only merges classes, so the reach fixpoint stays monotone.
    fn compute(&mut self, x: ValueId, depth: u32) -> Classes {
        let (m, reach) = (self.m, self.reach);
        let leaf = |s: &mut Self| {
            if reach.get(x.index()) == Some(&Reach::Uniform) || uniform_load(m, reach, s.writes, x) {
                Classes::One(s.fresh(1))
            } else {
                Classes::Apart(s.fresh(HALF as u32))
            }
        };
        let Some(v) = m.values.get(x.index()).filter(|v| v.guard.is_none()) else {
            return leaf(self);
        };
        if depth == 0 || self.labeled >= HALF_NODES {
            return leaf(self);
        }
        let d = depth - 1;
        match &v.op {
            Op::Bits(c) => Classes::One(self.constant(*c)),
            Op::Int(op, a) => {
                let sort = matches!(
                    op,
                    IntOp::Add | IntOp::Mul | IntOp::Min { .. } | IntOp::Max { .. } | IntOp::And | IntOp::Or | IntOp::Xor
                ) && a.as_slice().len() == 2;
                self.lane_wise(a.as_slice(), sort, d)
            }
            Op::Select { condition, yes, no } => match self.lane_bits(*condition, d) {
                Some(c) => {
                    let (y, n) = (self.classes(*yes, d), self.classes(*no, d));
                    let labels = std::array::from_fn(|i| self.at(if self.lanes[c][i] != 0 { y } else { n }, i));
                    self.mix(labels)
                }
                None => self.lane_wise(&[*condition, *yes, *no], false, d),
            },
            Op::Fp(_, a, _) | Op::Cvt(_, a, _) => self.lane_wise(a.as_slice(), false, d),
            Op::Compose(parts) => self.lane_wise(parts, false, d),
            Op::Extract { value: y, .. } | Op::Bitcast(y) => self.lane_wise(&[*y], false, d),
            Op::Lane(..) => match self.shuffle_from(x, d) {
                Some((src, from)) => {
                    let s = self.classes(src, d);
                    let outside = from.iter().any(|&f| f as usize >= HALF).then(|| unlaunched(m, src)).flatten();
                    let own = self.fresh(HALF as u32);
                    let mut out = [0; HALF];
                    for (i, o) in out.iter_mut().enumerate() {
                        *o = match (source_lane(m, i, from[i]), outside) {
                            (Source::Lane(f), _) => self.at(s, f),
                            (Source::Unlaunched, Some(k)) => self.constant(k),
                            _ => own + i as u32,
                        };
                    }
                    self.mix(out)
                }
                None => leaf(self),
            },
            _ => leaf(self),
        }
    }

    /// The source and, per lane, the source lane a lane-reading op reads without regard to EXEC; lanes 32..63 never launched.
    fn shuffle_from(&mut self, x: ValueId, depth: u32) -> Option<(ValueId, [u32; HALF])> {
        let m = self.m;
        let v = m.values.get(x.index()).filter(|v| v.guard.is_none())?;
        let Op::Lane(op, a) = &v.op else { return None };
        let lanes = |f: &dyn Fn(u32) -> u32| std::array::from_fn(|i| f(i as u32));
        Some(match (op, a.as_slice()) {
            (LaneOp::Read, &[src, k]) => {
                let k = (bits_of(m, k)? & 63) as u32;
                (src, [k; HALF])
            }
            (LaneOp::Bpermute, &[addr, src]) => {
                let addr = self.lane_bits(addr, depth)?;
                (src, lanes(&|i| ((self.lanes[addr][i as usize] >> 2) & 63) as u32))
            }
            (LaneOp::Dpp { ctrl, row_mask: 15, bank_mask: 15, fetch_inactive: true, .. }, &[src, _]) => {
                dpp_valid(*ctrl).then_some(())?;
                (src, lanes(&|i| dpp_lane(*ctrl, i).unwrap_or(u32::MAX)))
            }
            (LaneOp::Permlane16 { cross, fetch_inactive: true, .. }, &[src, lo, hi]) => {
                let (lo, hi) = (self.lane_bits(lo, depth)?, self.lane_bits(hi, depth)?);
                (src, lanes(&|i| permlane_source(*cross, self.lanes[lo][i as usize], self.lanes[hi][i as usize], i)))
            }
            _ => return None,
        })
    }

    /// A lane-wise op's labels: lanes agree exactly when every operand's do, a commutative op's in any order.
    fn lane_wise(&mut self, operands: &[ValueId], sort: bool, depth: u32) -> Classes {
        let n = operands.len();
        let mut inline = [Classes::Unlabeled; OP_INLINE];
        let mut spill = vec![Classes::Unlabeled; if n > OP_INLINE { n } else { 0 }];
        let ks = inline.get_mut(..n).unwrap_or(&mut spill[..]);
        for (k, &o) in ks.iter_mut().zip(operands) {
            *k = self.classes(o, depth);
        }
        let ks = &*ks;
        let varying = ks.iter().filter(|k| !matches!(k, Classes::One(_))).count();
        if varying == 0 {
            return Classes::One(self.fresh(1));
        }
        // Only two varying operands of a commutative op may swap their labels between lanes.
        if (!sort || varying == 1) && ks.iter().any(|k| matches!(k, Classes::Apart(_))) {
            return Classes::Apart(self.fresh(HALF as u32));
        }
        let mut ops = std::mem::take(&mut self.ops);
        ops.clear();
        let mut out = [0; HALF];
        for (i, o) in out.iter_mut().enumerate() {
            let args = OpArgs::new(ks.iter().map(|&k| self.at(k, i)), sort);
            *o = *ops.entry(args).or_insert_with(|| self.fresh(1));
        }
        self.ops = ops;
        self.mix(out)
    }

    /// The entry of `lanes` with `x`'s bits in each lane of the half, from constants, the lane index and integer ops of those.
    fn lane_bits(&mut self, x: ValueId, depth: u32) -> Option<usize> {
        match self.bits.get(x.index()) {
            Some(&Lanes::Known(k)) => return Some(k as usize),
            Some(Lanes::Opaque) => return None,
            _ => {}
        }
        let known = self.eval_bits(x, depth).map(|k| {
            self.lanes.push(k);
            self.lanes.len() - 1
        });
        *slot(&mut self.bits, self.m, x) = known.map_or(Lanes::Opaque, |k| Lanes::Known(k as u32));
        known
    }

    fn eval_bits(&mut self, x: ValueId, depth: u32) -> Option<[u64; HALF]> {
        let m = self.m;
        let v = m.values.get(x.index()).filter(|v| v.guard.is_none())?;
        if let Op::Bits(c) = v.op {
            return Some([c; HALF]);
        }
        if own_lane(m, x) {
            return Some(std::array::from_fn(|i| i as u64));
        }
        let d = depth.checked_sub(1)?;
        match &v.op {
            Op::Int(op, a) => {
                let a = a.as_slice();
                let mut ks = [0; OP_INLINE];
                let ks = &mut ks[..a.len()];
                for (k, &y) in ks.iter_mut().zip(a) {
                    *k = self.lane_bits(y, d)?;
                }
                let width = v.ty.bits().filter(|&b| b <= 64)?;
                let mut lane = [0; OP_INLINE];
                let lane = &mut lane[..a.len()];
                let mut out = [0; HALF];
                for (i, o) in out.iter_mut().enumerate() {
                    for (l, &k) in lane.iter_mut().zip(ks.iter()) {
                        *l = self.lanes[k][i];
                    }
                    *o = int_value(m, *op, a, lane, width)?;
                }
                Some(out)
            }
            Op::Select { condition, yes, no } => {
                let (c, y, n) = (self.lane_bits(*condition, d)?, self.lane_bits(*yes, d)?, self.lane_bits(*no, d)?);
                Some(std::array::from_fn(|i| self.lanes[if self.lanes[c][i] != 0 { y } else { n }][i]))
            }
            Op::Bitcast(y) if m.values.get(y.index()).and_then(|y| y.ty.bits()) == v.ty.bits() => {
                self.lane_bits(*y, d).map(|k| self.lanes[k])
            }
            Op::Lane(..) => {
                let (src, from) = self.shuffle_from(x, d)?;
                let s = self.lane_bits(src, d)?;
                let outside = from.iter().any(|&f| f as usize >= HALF).then(|| unlaunched(m, src)).flatten();
                let mut out = [0; HALF];
                for (i, o) in out.iter_mut().enumerate() {
                    *o = match source_lane(m, i, from[i]) {
                        Source::Lane(f) => self.lanes[s][f],
                        Source::Unlaunched => outside?,
                        Source::Unknown => return None,
                    };
                }
                Some(out)
            }
            _ => None,
        }
    }
}

/// An integer op's `width`-bit value from its operand bits; comparisons compare at the operands' width.
pub(super) fn int_value(m: &Module, op: IntOp, args: &[ValueId], k: &[u64], width: u32) -> Option<u64> {
    match op {
        IntOp::Cmp { op, signed } => {
            let w = m.values.get(args.first()?.index())?.ty.bits()?;
            let (&p, &q) = (k.first()?, k.get(1)?);
            match op {
                CmpOp::Lg => compare(CmpOp::Eq, signed, w, p, q).map(|e| u64::from(!e)),
                _ => compare(op, signed, w, p, q).map(u64::from),
            }
        }
        _ => eval_int(op, k, width),
    }
}

/// Reach of `x` as evaluated in a lane of `lanes`, memoized per remaining depth so shared operands are visited once.
pub(in crate::v2) fn pinned_reach(h: &mut HalfClasses, lanes: LaneSet, x: ValueId, depth: u32) -> Reach {
    if let Some(&r) = h.pins.get(&(lanes, x, depth)) {
        return r;
    }
    let (m, reach) = (h.m, h.reach);
    let own = reach.get(x.index()).copied().unwrap_or(Reach::Wave);
    let r = if h.settled(x) {
        Reach::Uniform
    } else if depth == 0 {
        own
    } else {
        match h.pinner.pin(lanes, x) {
            Pin::Arm(y) => pinned_reach(h, lanes, y, depth - 1),
            Pin::Peel => m.values[x.index()]
                .op
                .operands()
                .map(|o| pinned_reach(h, lanes, o, depth - 1))
                .max()
                .unwrap_or(Reach::Uniform),
            Pin::Leaf => own,
        }
    };
    h.pins.insert((lanes, x, depth), r);
    r
}

/// Reach of a pinned read's result; its empty-set fallback is a constant.
pub(in crate::v2) fn pinned(h: &mut HalfClasses, p: PinnedRead) -> Reach {
    pinned_reach(h, p.lanes, p.source, PIN_DEPTH)
}

