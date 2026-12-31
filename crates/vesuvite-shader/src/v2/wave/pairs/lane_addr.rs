use crate::v2::ir::{Address, FxMap, IntOp, MemAccess, MemOp, MemSpace, Module, Op, SysValue, Ty, ValueId};
use crate::v2::opt::fold::eval_int;
use crate::v2::wave::dependence::{VisitFacts, own_lane};

/// Right shift of a serial store's byte address to the key under which two lanes write the same bytes or disjoint ones (one
/// dword or a sub-dword field); `None` when lanes may overlap partially (several dwords, or `ds_write2`'s two elements).
pub(in crate::v2) fn store_key_shift(a: &MemAccess, ty: Ty) -> Option<u32> {
    if a.flags.byte {
        return Some(0);
    }
    match (ty, ty.bits()?) {
        (Ty::V(_, 2), _) => None,
        (_, 16) => Some(1),
        (_, b) if b <= 32 => Some(2),
        _ => None,
    }
}

pub(super) fn trailing_zero_bits(m: &Module, id: ValueId, depth: u8) -> u32 {
    if depth == 0 {
        return 0;
    }
    let Some(v) = m.values.get(id.index()) else {
        return 0;
    };
    let konst = |x: ValueId| match m.values.get(x.index()).map(|v| &v.op) {
        Some(Op::Bits(c)) => Some(*c as u32),
        _ => None,
    };
    match &v.op {
        Op::Bits(c) => (*c as u32).trailing_zeros(),
        Op::Bitcast(x) => trailing_zero_bits(m, *x, depth - 1),
        Op::Int(IntOp::Shl, args) => match *args.as_slice() {
            [x, k] => match konst(k).filter(|&s| s < 32) {
                Some(s) => (trailing_zero_bits(m, x, depth - 1) + s).min(32),
                None => 0,
            },
            _ => 0,
        },
        Op::Int(IntOp::Mul, args) => match *args.as_slice() {
            [x, y] => (trailing_zero_bits(m, x, depth - 1) + trailing_zero_bits(m, y, depth - 1)).min(32),
            _ => 0,
        },
        Op::Int(IntOp::And, args) => match *args.as_slice() {
            [x, y] => trailing_zero_bits(m, x, depth - 1).max(trailing_zero_bits(m, y, depth - 1)),
            _ => 0,
        },
        Op::Int(IntOp::Add | IntOp::Sub | IntOp::Or | IntOp::Xor, args) => match *args.as_slice() {
            [x, y] => trailing_zero_bits(m, x, depth - 1).min(trailing_zero_bits(m, y, depth - 1)),
            _ => 0,
        },
        Op::Select { yes, no, .. } => {
            trailing_zero_bits(m, *yes, depth - 1).min(trailing_zero_bits(m, *no, depth - 1))
        }
        _ => 0,
    }
}

/// Decomposes a u32 byte address into `(uniform_part, varying_part, const_byte_offset)` modulo 2^32.
pub(in crate::v2) fn decompose_lds_addr(
    m: &Module,
    mut id: ValueId,
    uniform: &[bool],
) -> (Option<ValueId>, Option<ValueId>, u32) {
    let mut const_off = 0u32;
    let is_uni = |x: ValueId| uniform.get(x.index()).copied().unwrap_or(false);
    let konst = |x: ValueId| match m.values.get(x.index()).map(|v| &v.op) {
        Some(Op::Bits(c)) => Some(*c as u32),
        _ => None,
    };
    for _ in 0..12 {
        let Some(v) = m.values.get(id.index()) else {
            break;
        };
        match &v.op {
            Op::Bitcast(x) => id = *x,
            Op::Int(IntOp::Add, args) => match *args.as_slice() {
                [x, y] if konst(y).is_some() => {
                    const_off = const_off.wrapping_add(konst(y).unwrap());
                    id = x;
                }
                [x, y] if konst(x).is_some() => {
                    const_off = const_off.wrapping_add(konst(x).unwrap());
                    id = y;
                }
                _ => break,
            },
            Op::Int(IntOp::Sub, args) => match *args.as_slice() {
                [x, y] if konst(y).is_some() => {
                    const_off = const_off.wrapping_sub(konst(y).unwrap());
                    id = x;
                }
                _ => break,
            },
            Op::Int(IntOp::Or, args) => match *args.as_slice() {
                [x, y] if konst(y).is_some_and(|k| {
                    let tz = trailing_zero_bits(m, x, 8);
                    tz < 32 && k < (1u32 << tz)
                }) =>
                {
                    const_off = const_off.wrapping_add(konst(y).unwrap());
                    id = x;
                }
                [x, y] if konst(x).is_some_and(|k| {
                    let tz = trailing_zero_bits(m, y, 8);
                    tz < 32 && k < (1u32 << tz)
                }) =>
                {
                    const_off = const_off.wrapping_add(konst(x).unwrap());
                    id = y;
                }
                _ => break,
            },
            _ => break,
        }
    }
    if let Some(c) = konst(id) {
        return (None, None, const_off.wrapping_add(c));
    }
    if is_uni(id) {
        return (Some(id), None, const_off);
    }
    if let Some(Op::Int(IntOp::Add, args)) = m.values.get(id.index()).map(|v| &v.op)
        && let &[x, y] = args.as_slice()
    {
        if is_uni(x) && !is_uni(y) {
            return (Some(x), Some(y), const_off);
        }
        if is_uni(y) && !is_uni(x) {
            return (Some(y), Some(x), const_off);
        }
    }
    (None, Some(id), const_off)
}

pub(super) fn lds_store_elements(m: &Module, a: &MemAccess) -> Option<(ValueId, Vec<(u32, u32)>)> {
    let Address::Lds { address, offsets } = a.address else {
        return None;
    };
    let &[data] = a.data.as_slice() else {
        return None;
    };
    let ty = m.values.get(data.index())?.ty;
    let total_bytes = if a.flags.byte { 1 } else { ty.bits()?.div_ceil(8) };
    if total_bytes == 0 {
        return None;
    }
    if matches!(ty, Ty::V(_, 2)) {
        if total_bytes % 2 != 0 {
            return None;
        }
        let elem = total_bytes / 2;
        Some((address, vec![(u32::from(offsets[0]), elem), (u32::from(offsets[1]), elem)]))
    } else {
        Some((address, vec![(u32::from(offsets[0]), total_bytes)]))
    }
}

/// Two LDS stores with one common uniform and one common varying address part whose bytes share no residue modulo the varying part's alignment.
pub(super) fn stores_residues_disjoint(m: &Module, a: &MemAccess, b: &MemAccess, uniform: &[bool]) -> bool {
    if let (Some((addr_a, elems_a)), Some((addr_b, elems_b))) =
        (lds_store_elements(m, a), lds_store_elements(m, b))
    {
        let (ua, va, ca) = decompose_lds_addr(m, addr_a, uniform);
        let (ub, vb, cb) = decompose_lds_addr(m, addr_b, uniform);
        if ua == ub && va == vb {
            let tz = match va {
                Some(v) => trailing_zero_bits(m, v, 10).min(16),
                None => 16,
            };
            if tz > 0 {
                let align = 1u32 << tz;
                let mut disjoint = true;
                'outer: for &(oa, sza) in &elems_a {
                    if sza >= align {
                        disjoint = false;
                        break;
                    }
                    let ra = ca.wrapping_add(oa) % align;
                    for &(ob, szb) in &elems_b {
                        if szb >= align {
                            disjoint = false;
                            break 'outer;
                        }
                        let rb = cb.wrapping_add(ob) % align;
                        for da in 0..sza {
                            let ba = (ra + da) % align;
                            for db in 0..szb {
                                if ba == (rb + db) % align {
                                    disjoint = false;
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
                if disjoint {
                    return true;
                }
            }
        }
    }
    false
}

/// A 32-bit value at every guest lane of a workgroup: `U + lanes[w * wave + l]` mod 2^32, `U` the wave-uniform sum of `terms` (value, coefficient) with `zeros` low zero bits.
#[derive(Clone, Debug)]
struct WaveValue {
    terms: Vec<(ValueId, u32)>,
    zeros: u32,
    lanes: Vec<u32>,
    /// `LOCAL_ID` and `LANE_ID`: the invocation numberings `lanes` is computed from.
    ids: u8,
}

/// `LocalInvocationId`.
pub(super) const LOCAL_ID: u8 = 1;
/// The subgroup lane id, which Vulkan ties to no `LocalInvocationId`.
pub(super) const LANE_ID: u8 = 2;

impl WaveValue {
    fn exact(lanes: Vec<u32>) -> Self {
        Self { terms: Vec::new(), zeros: 32, lanes, ids: 0 }
    }

    fn exact_const(&self) -> Option<u32> {
        let &first = self.lanes.first()?;
        (self.terms.is_empty() && self.lanes.iter().all(|&x| x == first)).then_some(first)
    }

    /// `U + lanes` with `U` scaled so its low `zeros` bits stay zero; a fully zero `U` drops its terms.
    fn with_uniform(terms: Vec<(ValueId, u32)>, zeros: u32, lanes: Vec<u32>) -> Self {
        if zeros >= 32 || terms.is_empty() { Self::exact(lanes) } else { Self { terms, zeros, lanes, ids: 0 } }
    }
}

/// Per-lane addresses and the (offset, bytes) elements each lane touches there.
type Footprint<'a> = (&'a WaveValue, &'a [(u32, u32)]);

/// Exact per-lane evaluation of LDS addresses over one workgroup's guest waves; wave-uniform leaves stay symbolic.
pub(in crate::v2::wave) struct LaneAddresses<'a> {
    m: &'a Module,
    uniform: &'a [bool],
    dims: [u32; 3],
    lanes: usize,
    /// Lanes of one guest wave.
    wave: usize,
    memo: FxMap<ValueId, Option<WaveValue>>,
}

impl<'a> LaneAddresses<'a> {
    /// `None` past 1,024 guest lanes, the D3D12 compute group limit.
    pub(in crate::v2::wave) fn new(m: &'a Module, dims: [u32; 3], uniform: &'a [bool]) -> Option<Self> {
        let lanes = dims.into_iter().try_fold(1u32, u32::checked_mul).filter(|&n| n > 0 && n <= 1024)? as usize;
        Some(Self { m, uniform, dims, lanes, wave: m.guest.lanes() as usize, memo: FxMap::default() })
    }

    fn slots(&self) -> usize {
        self.lanes.div_ceil(self.wave) * self.wave
    }

    fn eval(&mut self, id: ValueId, depth: u8) -> Option<WaveValue> {
        if let Some(hit) = self.memo.get(&id) {
            return hit.clone();
        }
        let out = self.compute(id, depth);
        self.memo.insert(id, out.clone());
        out
    }

    fn compute(&mut self, id: ValueId, depth: u8) -> Option<WaveValue> {
        let m = self.m;
        let v = m.values.get(id.index())?;
        if v.guard.is_some() || !matches!(v.ty, Ty::S(_)) || v.ty.bits() != Some(32) {
            return None;
        }
        let structural = if depth == 0 { None } else { self.structural(id, &v.op, depth - 1) };
        structural.or_else(|| {
            let zeros = trailing_zero_bits(m, id, 8);
            let uniform = self.uniform.get(id.index()).copied().unwrap_or(false);
            uniform.then(|| WaveValue::with_uniform(vec![(id, 1)], zeros, vec![0; self.slots()]))
        })
    }

    fn structural(&mut self, id: ValueId, op: &Op, depth: u8) -> Option<WaveValue> {
        let slots = self.slots();
        if own_lane(self.m, id) {
            return Some(WaveValue { ids: LANE_ID, ..WaveValue::exact((0..slots).map(|i| (i % self.wave) as u32).collect()) });
        }
        match op {
            Op::Bits(c) => Some(WaveValue::exact(vec![*c as u32; slots])),
            Op::Sys(SysValue::LocalId(d)) if *d < 3 => {
                let at = |i: u32| local_id(self.dims, *d, i);
                Some(WaveValue { ids: LOCAL_ID, ..WaveValue::exact((0..slots as u32).map(at).collect()) })
            }
            Op::Bitcast(x) => self.eval(*x, depth),
            Op::Int(int, args) => {
                let parts = args.as_slice().iter().map(|&x| self.eval(x, depth)).collect::<Option<Vec<_>>>()?;
                let ids = parts.iter().fold(0, |ids, p| ids | p.ids);
                Some(WaveValue { ids, ..combine(*int, &parts)? })
            }
            _ => None,
        }
    }

    /// No two distinct lanes of one guest wave touch a common `unit`-byte cell, one through `a` and one through `b`, mod 2^32; both sit on one common `U`.
    fn lanes_disjoint(&self, a: Footprint<'_>, b: Footprint<'_>, unit: u64) -> bool {
        const RING: u64 = 1 << 32;
        let mut pieces: Vec<(u64, u64, usize, usize)> = Vec::with_capacity(self.wave * (a.1.len() + b.1.len()));
        for wave in 0..self.lanes.div_ceil(self.wave) {
            pieces.clear();
            for lane in 0..self.wave.min(self.lanes - wave * self.wave) {
                for (side, (address, elems)) in [a, b].into_iter().enumerate() {
                    for &(offset, bytes) in elems {
                        let at = u64::from(address.lanes[wave * self.wave + lane].wrapping_add(offset));
                        let (start, end) = (at / unit * unit, (at + u64::from(bytes)).next_multiple_of(unit));
                        if end > RING {
                            pieces.push((start, RING, lane, side));
                            pieces.push((0, end - RING, lane, side));
                        } else {
                            pieces.push((start, end, lane, side));
                        }
                    }
                }
            }
            if rings_overlap(&mut pieces) {
                return false;
            }
        }
        true
    }
}

/// `LocalInvocationId[d]` of guest lane `i` of the workgroup.
pub(super) fn local_id([x, y, _]: [u32; 3], d: u8, i: u32) -> u32 {
    [i % x, (i / x) % y, i / (x * y)][usize::from(d)]
}

/// Two of the `(start, end, lane, side)` pieces overlap across both lane and side.
pub(super) fn rings_overlap(pieces: &mut [(u64, u64, usize, usize)]) -> bool {
    pieces.sort_unstable();
    pieces.iter().enumerate().any(|(i, &(_, end, lane, side))| {
        pieces[i + 1..].iter().take_while(|p| p.0 < end).any(|p| p.2 != lane && p.3 != side)
    })
}

/// Exact 32-bit per-lane evaluation extending `eval_int` with multiply-high, 24-bit multiply/MAD, and bitfield ops.
pub(super) fn eval_lane_int(op: IntOp, k: &[u64]) -> Option<u32> {
    let sext24 = |x: u32| ((x << 8) as i32) >> 8;
    let mul24 = |a: u32, b: u32, signed: bool| {
        if signed {
            sext24(a).wrapping_mul(sext24(b)) as u32
        } else {
            (a & 0x00ff_ffff).wrapping_mul(b & 0x00ff_ffff)
        }
    };
    match (op, k) {
        (IntOp::MulHi { signed: false }, &[a, b]) => Some(((u64::from(a as u32) * u64::from(b as u32)) >> 32) as u32),
        (IntOp::MulHi { signed: true }, &[a, b]) => Some(((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32),
        (IntOp::Mul24 { signed }, &[a, b]) => Some(mul24(a as u32, b as u32, signed)),
        (IntOp::MulHi24 { signed: false }, &[a, b]) => {
            Some(((u64::from(a as u32 & 0x00ff_ffff) * u64::from(b as u32 & 0x00ff_ffff)) >> 32) as u32)
        }
        (IntOp::MulHi24 { signed: true }, &[a, b]) => {
            Some(((i64::from(sext24(a as u32)) * i64::from(sext24(b as u32))) >> 32) as u32)
        }
        (IntOp::Mad24 { signed }, &[a, b, c]) => Some(mul24(a as u32, b as u32, signed).wrapping_add(c as u32)),
        (IntOp::Bfe { signed }, &[x, off, width]) => {
            let (x, o, w) = (x as u32, off as u32 & 31, width as u32 & 31);
            if w == 0 {
                Some(0)
            } else if o + w >= 32 {
                Some(if signed { ((x as i32) >> o) as u32 } else { x >> o })
            } else if signed {
                Some((((x << (32 - o - w)) as i32) >> (32 - w)) as u32)
            } else {
                Some((x >> o) & ((1u32 << w) - 1))
            }
        }
        (IntOp::Bfi, &[a, b, c]) => Some((a as u32 & b as u32) | (!(a as u32) & c as u32)),
        _ => eval_int(op, k, 32).map(|x| x as u32),
    }
}

/// `op` over per-lane values: exact lanes fold through `eval_lane_int`, and a symbolic `U` passes only through translation-safe steps.
fn combine(op: IntOp, parts: &[WaveValue]) -> Option<WaveValue> {
    if parts.iter().all(|p| p.terms.is_empty()) {
        if parts.is_empty() || parts.len() > 3 {
            return None;
        }
        let mut k = [0u64; 3];
        let lanes = (0..parts[0].lanes.len())
            .map(|i| {
                for (slot, p) in k.iter_mut().zip(parts) {
                    *slot = u64::from(p.lanes[i]);
                }
                eval_lane_int(op, &k[..parts.len()])
            })
            .collect::<Option<Vec<_>>>()?;
        return Some(WaveValue::exact(lanes));
    }
    let [a, b] = parts else { return None };
    let zip = |f: fn(u32, u32) -> u32| a.lanes.iter().zip(&b.lanes).map(|(&x, &y)| f(x, y)).collect::<Vec<_>>();
    // Coefficients that cancel stay listed: a term only ever leaves with a fully zero `U`.
    let terms = |sign: u32| {
        let mut t: Vec<(ValueId, u32)> = a.terms.clone();
        for &(x, c) in &b.terms {
            let c = c.wrapping_mul(sign);
            match t.iter_mut().find(|(y, _)| *y == x) {
                Some((_, k)) => *k = k.wrapping_add(c),
                None => t.push((x, c)),
            }
        }
        t.sort_unstable();
        t
    };
    let scaled = |x: &WaveValue, by: u32| {
        let lanes = x.lanes.iter().map(|&l| l.wrapping_mul(by)).collect();
        let zeros = if by == 0 { 32 } else { x.zeros.saturating_add(by.trailing_zeros()) };
        WaveValue::with_uniform(x.terms.iter().map(|&(t, c)| (t, c.wrapping_mul(by))).collect(), zeros, lanes)
    };
    // The symbolic side's `U` has `zeros` low zero bits, so an exact operand below `2^zeros` meets only its lanes' bits.
    let below = |x: &WaveValue, y: &WaveValue| x.zeros < 32 && y.terms.is_empty() && y.lanes.iter().all(|&v| v >> x.zeros == 0);
    match op {
        IntOp::Add => Some(WaveValue::with_uniform(terms(1), a.zeros.min(b.zeros), zip(u32::wrapping_add))),
        IntOp::Sub => Some(WaveValue::with_uniform(terms(u32::MAX), a.zeros.min(b.zeros), zip(u32::wrapping_sub))),
        IntOp::Mul => match (a.exact_const(), b.exact_const()) {
            (_, Some(c)) => Some(scaled(a, c)),
            (Some(c), _) => Some(scaled(b, c)),
            _ => None,
        },
        IntOp::Shl => b.exact_const().filter(|&s| s < 32).map(|s| scaled(a, 1 << s)),
        IntOp::Or => {
            let (x, y) = if a.terms.is_empty() { (b, a) } else { (a, b) };
            let disjoint = below(x, y) && x.lanes.iter().zip(&y.lanes).all(|(&p, &q)| p & q == 0);
            disjoint.then(|| {
                let lanes = x.lanes.iter().zip(&y.lanes).map(|(&p, &q)| p | q).collect();
                WaveValue::with_uniform(x.terms.clone(), x.zeros, lanes)
            })
        }
        IntOp::And => {
            let (x, y) = if a.terms.is_empty() { (b, a) } else { (a, b) };
            below(x, y).then(|| WaveValue::exact(x.lanes.iter().zip(&y.lanes).map(|(&p, &q)| p & q).collect()))
        }
        _ => None,
    }
}

/// A plain LDS store whose guest-wave lanes never share a byte on any visit: `U + f(lane)` checked lane by lane mod 2^32, loop-varying `U` barrier-separated (F537).
pub(in crate::v2::wave) fn lds_lanes_private(m: &Module, x: ValueId, addresses: &mut LaneAddresses, facts: &mut VisitFacts) -> bool {
    let Op::Mem(a) = &m.values[x.index()].op else {
        return false;
    };
    if a.space != MemSpace::Lds || a.op != MemOp::Store {
        return false;
    }
    let Some((address, elems)) = lds_store_elements(m, a) else {
        return false;
    };
    // The emitter stores whole dwords at `byte >> 2` and sub-dword fields in place, so byte-disjoint elements stay disjoint.
    if !elems.iter().all(|&(_, bytes)| matches!(bytes, 1 | 2) || (bytes > 0 && bytes % 4 == 0)) {
        return false;
    }
    let Some(value) = addresses.eval(address, 16) else {
        return false;
    };
    if !addresses.lanes_disjoint((&value, &elems), (&value, &elems), 1) {
        return false;
    }
    let Some(block) = facts.block_of(x) else {
        return false;
    };
    !facts.cyclic(block) || value.terms.iter().all(|&(t, _)| facts.loop_invariant(block, t)) || facts.separated(x, x)
}

/// The LDS address and (offset, bytes) elements of any plain load, store or atomic.
pub(super) fn lds_elements(m: &Module, a: &MemAccess) -> Option<(ValueId, Vec<(u32, u32)>)> {
    let Address::Lds { address, offsets } = a.address else {
        return None;
    };
    let ty = match a.op {
        MemOp::Store => return lds_store_elements(m, a),
        MemOp::Load => a.result?,
        MemOp::Atomic { .. } => m.values.get(a.data.as_slice().first()?.index())?.ty,
        _ => return None,
    };
    let bytes = if a.flags.byte { 1 } else { ty.bits()?.div_ceil(8) };
    let [first, second] = offsets.map(u32::from);
    Some(match ty {
        Ty::V(_, 2) => (address, vec![(first, bytes / 2), (second, bytes / 2)]),
        _ => (address, vec![(first, bytes)]),
    })
}

/// Distinct lanes of a guest wave never meet in one LDS dword through `a` and `b` on any visit of either; one lane's own overlap may remain, which program order covers.
pub(in crate::v2::wave) fn lds_lanes_apart(
    m: &Module,
    a: ValueId,
    b: ValueId,
    addresses: &mut LaneAddresses,
    facts: &VisitFacts,
) -> bool {
    let (Op::Mem(x), Op::Mem(y)) = (&m.values[a.index()].op, &m.values[b.index()].op) else {
        return false;
    };
    let (Some(ba), Some(bb)) = (facts.block_of(a), facts.block_of(b)) else {
        return false;
    };
    if x.space != MemSpace::Lds || y.space != MemSpace::Lds {
        return false;
    }
    let fixed = |t: ValueId| facts.loop_invariant(ba, t) && facts.loop_invariant(bb, t);
    if stores_residues_apart(m, x, y, addresses.uniform, fixed) {
        return true;
    }
    let (Some((at_a, elems_a)), Some((at_b, elems_b))) = (lds_elements(m, x), lds_elements(m, y)) else {
        return false;
    };
    let (Some(va), Some(vb)) = (addresses.eval(at_a, 16), addresses.eval(at_b, 16)) else {
        return false;
    };
    // A `Native` host takes the two numberings from unrelated builtins, so lane `i` of one is not lane `i` of the other.
    (va.ids | vb.ids) != (LOCAL_ID | LANE_ID)
        && va.terms == vb.terms
        // The emitter's `byte >> 2` cells follow only from a dword-aligned `U`.
        && va.zeros.min(vb.zeros) >= 2
        && va.terms.iter().all(|&(t, _)| fixed(t))
        && addresses.lanes_disjoint((&va, &elems_a), (&vb, &elems_b), 4)
}

/// `stores_residues_disjoint` across visits: its shared uniform part must not change, and whole-dword elements keep apart under the emitter's `byte >> 2`.
fn stores_residues_apart(m: &Module, a: &MemAccess, b: &MemAccess, uniform: &[bool], fixed: impl Fn(ValueId) -> bool) -> bool {
    a.op == MemOp::Store
        && b.op == MemOp::Store
        && [a, b].into_iter().all(|x| {
            lds_store_elements(m, x).is_some_and(|(address, elems)| {
                elems.iter().all(|&(_, bytes)| bytes % 4 == 0)
                    && decompose_lds_addr(m, address, uniform).0.is_none_or(&fixed)
            })
        })
        && stores_residues_disjoint(m, a, b, uniform)
}
