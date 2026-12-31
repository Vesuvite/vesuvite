use super::super::super::ir::{
    CmpOp, DescKind, FxMap, FxSet, Input, IntOp, LaneOp, MaskOp, Module, Op, Ty, ValueId,
};
use super::code_addr::same_type_source;
use super::lattice::dwords_of;
use super::tracer::Dwords;
use super::*;
use crate::{NativeProgram, ResourceType, RootType};
use std::rc::Rc;

/// Dword `d` of `v` when it is a `U32` constant.
fn const_dword(m: &Module, v: ValueId, d: u8) -> Option<u32> {
    const_src(m, register_source(m, v, d))
}

/// A traced dword source as a `U32` constant.
pub(super) fn const_src(m: &Module, (s, k): (ValueId, u8)) -> Option<u32> {
    (k == 0).then(|| const_u32(m, s, 8)).flatten()
}

/// A traced dword with its `s_or_b32`/`s_bitset1_b32` constants peeled off: the remaining source and the OR-ed bits.
fn or_bits(m: &Module, mut at: (ValueId, u8)) -> ((ValueId, u8), u32) {
    let mut bits = 0;
    for _ in 0..PHI_COPY_HOPS {
        let Op::Int(IntOp::Or, args) = &m.values[at.0.index()].op else {
            break;
        };
        let (x, k) = match *args.as_slice() {
            [x, y] if at.1 == 0 => match (const_u32(m, x, 8), const_u32(m, y, 8)) {
                (None, Some(k)) => (x, k),
                (Some(k), None) => (y, k),
                _ => break,
            },
            _ => break,
        };
        bits |= k;
        at = register_source(m, x, 0);
    }
    (at, bits)
}

/// `v` as a `U32` constant, folding the scalar ALU ops that build immediate descriptors (`s_brev_b32 s, 40`).
pub(super) fn const_u32(m: &Module, v: ValueId, depth: u8) -> Option<u32> {
    let value = &m.values[v.index()];
    if value.ty != Ty::U32 {
        return None;
    }
    let arg = |x: ValueId| depth.checked_sub(1).and_then(|d| const_u32(m, x, d));
    match &value.op {
        Op::Bits(b) => Some(*b as u32),
        Op::Bitcast(x) => arg(*x),
        Op::Int(op, args) => match (op, args.as_slice()) {
            (IntOp::Not, &[a]) => Some(!arg(a)?),
            (IntOp::BitReverse, &[a]) => Some(arg(a)?.reverse_bits()),
            (IntOp::And, &[a, b]) => Some(arg(a)? & arg(b)?),
            (IntOp::Or, &[a, b]) => Some(arg(a)? | arg(b)?),
            (IntOp::Xor, &[a, b]) => Some(arg(a)? ^ arg(b)?),
            (IntOp::AndN2, &[a, b]) => Some(arg(a)? & !arg(b)?),
            (IntOp::OrN2, &[a, b]) => Some(arg(a)? | !arg(b)?),
            (IntOp::Add, &[a, b]) => Some(arg(a)?.wrapping_add(arg(b)?)),
            (IntOp::Sub, &[a, b]) => Some(arg(a)?.wrapping_sub(arg(b)?)),
            (IntOp::Shl, &[a, b]) => {
                let (x, y) = (arg(a)?, arg(b)?);
                (y < 32).then(|| x << y)
            }
            (IntOp::Lshr, &[a, b]) => {
                let (x, y) = (arg(a)?, arg(b)?);
                (y < 32).then(|| x >> y)
            }
            _ => None,
        },
        _ => None,
    }
}

/// v1's refusal of an address computed other than as a root parameter plus constants.
pub(crate) const NOT_FROM_ROOT: &str = "an address not from a root parameter";

/// How a V#'s address low word derives from a user SGPR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Low {
    Bare,
    /// `root + k`; the operands whose carry-out the high word must add.
    Add(u32, [ValueId; 2]),
    /// A subtraction from the root: the base moves before the bound view.
    Sub,
}

fn user_sgpr(m: &Module, v: ValueId) -> Option<u8> {
    match register_source(m, v, 0) {
        (s, 0) => match m.values[s.index()].op {
            Op::Input(Input::UserSgpr(n)) => Some(n),
            _ => None,
        },
        _ => None,
    }
}

/// The user SGPR a V#'s dword 0 is, or adds or subtracts a constant to.
fn root_low(m: &Module, (s, d): (ValueId, u8)) -> Option<(u8, Low)> {
    if d != 0 {
        return None;
    }
    match &m.values[s.index()].op {
        Op::Input(Input::UserSgpr(n)) => Some((*n, Low::Bare)),
        Op::Int(op @ (IntOp::Add | IntOp::Sub), args) => {
            let [x, y] = *args.as_slice() else { return None };
            let (n, k) = user_sgpr(m, x)
                .and_then(|n| Some((n, const_u32(m, y, 8)?)))
                .or_else(|| {
                    (*op == IntOp::Add)
                        .then(|| user_sgpr(m, y).and_then(|n| Some((n, const_u32(m, x, 8)?))))
                        .flatten()
                })?;
            Some((n, if *op == IntOp::Add { Low::Add(k, [x, y]) } else { Low::Sub }))
        }
        _ => None,
    }
}

/// `v` through retypes.
fn unretyped(m: &Module, mut v: ValueId) -> ValueId {
    while let Op::Bitcast(x) = m.values[v.index()].op {
        v = x;
    }
    v
}

/// v1's refusal of an address whose high word is not its root's (plus the low word's carry).
pub(crate) const UNTRACKED_HIGH: &str = "an address with an untracked high half";

/// The high dword dword 1 adds to user SGPR `high` with exactly the carry of dword 0's `root + k`: `0`, or `u32::MAX`
/// for a sign-extended `k`; `None` when dword 1 is anything else.
fn root_high(m: &Module, (hi, d): (ValueId, u8), high: u8, low: Low) -> Option<u32> {
    if d != 0 {
        return None;
    }
    let bare = matches!(m.values[hi.index()].op, Op::Input(Input::UserSgpr(h)) if h == high);
    match low {
        Low::Bare | Low::Add(0, _) if bare => Some(0),
        Low::Add(_, [x, y]) => {
            let Op::Int(IntOp::AddCarry, args) = &m.values[hi.index()].op else { return None };
            let [a, b, c] = *args.as_slice() else { return None };
            let carry = matches!(&m.values[unretyped(m, c).index()].op,
                Op::Int(IntOp::CarryOut, a) if a.as_slice() == [x, y]);
            let added = |r: ValueId, k: ValueId| (user_sgpr(m, r) == Some(high)).then(|| const_u32(m, k, 8)).flatten();
            let k = added(a, b).or_else(|| added(b, a)).filter(|&k| k == 0 || k == u32::MAX)?;
            carry.then_some(k)
        }
        Low::Bare | Low::Sub => None,
    }
}

/// The root descriptor whose address dwords 0-1 of `srcs` are (`Pending` when malformed); `None` when dword 0 is no root
/// descriptor's. A V# (`view`) bounds its view from its base, so only a pointer may sign-extend its displacement.
pub(super) fn root_origin(m: &Module, native: &NativeProgram, srcs: &[(ValueId, u8)], view: bool) -> Option<Origin> {
    let (n, low) = root_low(m, srcs[0])?;
    let p = root_param(native, n).filter(|p| p.root == RootType::Descriptor)?;
    let k = match low {
        Low::Bare => 0,
        Low::Add(k, _) => k,
        Low::Sub => return Some(Origin::Pending(NOT_FROM_ROOT)),
    };
    let kind = native
        .resources()
        .find(|u| u.root == RootType::Descriptor && u.slot == p.slot)
        .map(|u| u.kind);
    let Some((hi, bits)) = srcs.get(1).map(|&s| or_bits(m, s)) else {
        return Some(Origin::Pending("root descriptor without its high address word"));
    };
    let offset = match root_high(m, hi, n.wrapping_add(1), low) {
        Some(0) => i64::from(k),
        Some(_) if !view => i64::from(k) - (1 << 32),
        _ => return Some(Origin::Pending(UNTRACKED_HIGH)),
    };
    let dword3 = srcs.get(3).and_then(|&s| const_src(m, s));
    Some(Origin::Root { slot: p.slot, kind, bits, dword3, offset })
}

/// A GLOBAL `saddr` or `s_load` base built from a root descriptor's 64-bit address: the host binds it as that root's buffer
/// and never fills its address into user data. `None` for any other address (a raw pointer).
pub(crate) fn root_pointer(m: &Module, native: &NativeProgram, saddr: ValueId) -> Option<Origin> {
    let srcs = [dword_source(m, saddr, 0), dword_source(m, saddr, 1)];
    Some(match root_origin(m, native, &srcs, false)? {
        Origin::Root { bits, .. } if bits != 0 => Origin::Pending("root address high word carries descriptor bits"),
        o => o,
    })
}

/// A BVH descriptor whose dword 3 is a constant of the structure type reads title memory by address.
pub(super) fn ray_memory(m: &Module, v: ValueId, access: AccessUse, dwords: u8) -> Option<Origin> {
    let dword3 = const_dword(m, v, 3)?;
    (access.kind == DescKind::Bvh && dwords == 4 && dword3 >> 28 == crate::bvh::DESCRIPTOR_TYPE)
        .then_some(Origin::RayMemory { dword3 })
}

/// `dword_source` through phis of one copy (a register a loop carries unchanged), for root and address recognition.
pub(super) fn register_source(m: &Module, v: ValueId, d: u8) -> (ValueId, u8) {
    let mut at = dword_source(m, v, d);
    for _ in 0..PHI_COPY_HOPS {
        match phi_copy(m, at) {
            Some(next) => at = next,
            None => break,
        }
    }
    at
}

/// Phis `register_source` sees through in a row; SSA bounds a chain, this bounds a cycle in an unreachable block.
const PHI_COPY_HOPS: u8 = 16;

/// The one `(value, dword)` every arm of the phi `src` copies besides itself; it reaches every predecessor, so it dominates.
fn phi_copy(m: &Module, src: (ValueId, u8)) -> Option<(ValueId, u8)> {
    let Op::Phi(arms) = &m.values[src.0.index()].op else {
        return None;
    };
    let mut one = None;
    for &(_, a) in arms {
        let x = dword_source(m, a, src.1);
        if x == src || one == Some(x) {
            continue;
        }
        if one.replace(x).is_some() {
            return None;
        }
    }
    one
}

/// The value and dword that dword `d` of `v` is a copy of, through Compose/Extract/Bitcast and spill lanes.
pub(crate) fn dword_source(m: &Module, mut v: ValueId, mut d: u8) -> (ValueId, u8) {
    loop {
        let Some(value) = m.values.get(v.index()) else {
            return (v, d);
        };
        match &value.op {
            Op::Bitcast(x) if m.values[x.index()].ty.bits() == value.ty.bits() => {
                v = *x;
            }
            Op::Compose(parts) => {
                let mut at = 0u32;
                let mut next = None;
                for &p in parts {
                    let bits = m.values[p.index()].ty.bits().unwrap_or(0);
                    if !bits.is_multiple_of(32) {
                        return (v, d);
                    }
                    let n = bits / 32;
                    if u32::from(d) < at + n {
                        next = Some((p, d - at as u8));
                        break;
                    }
                    at += n;
                }
                match next {
                    Some((p, nd)) => {
                        v = p;
                        d = nd;
                    }
                    None => return (v, d),
                }
            }
            Op::Extract { value: x, index } => {
                let element = value.ty.bits().unwrap_or(0);
                if element % 32 != 0 || element == 0 {
                    return (v, d);
                }
                let per = (element / 32) as u8;
                v = *x;
                d = index * per + d;
            }
            Op::Lane(LaneOp::Read, args) if d == 0 && value.ty == Ty::U32 => {
                let [src, lane] = args.as_slice()[..] else {
                    return (v, d);
                };
                return match const_u32(m, lane, 8).and_then(|k| written_lane(m, src, k)) {
                    Some(w) => w.source,
                    None => (v, d),
                };
            }
            _ => return (v, d),
        }
    }
}

/// The scalar every `v_writelane` chain reaching `v` (a VGPR spill slot) last wrote to lane `k`, through phis and selects.
pub(super) fn written_lane(m: &Module, v: ValueId, k: u32) -> Option<Written> {
    let mut walk = LaneWalk {
        m,
        k,
        open: FxMap::default(),
        done: FxMap::default(),
        budget: WRITTEN_LANE_NODES,
    };
    walk.resolve(v).ok()?.0
}

/// One lane write: the scalar of the first write met, and the copy source every write agrees on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Written {
    pub(super) value: ValueId,
    source: (ValueId, u8),
}

/// Values one `written_lane` walk may visit before it gives up (fail-closed).
const WRITTEN_LANE_NODES: u32 = 1024;

struct LaneWalk<'a> {
    m: &'a Module,
    k: u32,
    /// Joins on the walk's stack, with their depth.
    open: FxMap<ValueId, usize>,
    /// Joins whose result depends on no open join.
    done: FxMap<ValueId, Option<Written>>,
    budget: u32,
}

/// A lane's write (`None`: unwritten on paths not re-entering an open join) and the shallowest open join re-entered.
type LaneSource = (Option<Written>, Option<usize>);

impl LaneWalk<'_> {
    fn resolve(&mut self, mut v: ValueId) -> Result<LaneSource, ()> {
        loop {
            self.budget = self.budget.checked_sub(1).ok_or(())?;
            v = same_type_source(self.m, v);
            if !self.done.is_empty()
                && let Some(&r) = self.done.get(&v)
            {
                return Ok((r, None));
            }
            match &self.m.values[v.index()].op {
                Op::Lane(LaneOp::Write, args) => {
                    let [value, lane, old] = args.as_slice()[..] else {
                        return Err(());
                    };
                    if const_u32(self.m, lane, 8).ok_or(())? == self.k {
                        let source = register_source(self.m, value, 0);
                        return Ok((Some(Written { value, source }), None));
                    }
                    v = old;
                }
                Op::Phi(_) | Op::Select { .. } => return self.join(v),
                _ => return Err(()),
            }
        }
    }

    fn join(&mut self, v: ValueId) -> Result<LaneSource, ()> {
        if let Some(&depth) = self.open.get(&v) {
            return Ok((None, Some(depth)));
        }
        let depth = self.open.len();
        self.open.insert(v, depth);
        let arms: Vec<ValueId> = match &self.m.values[v.index()].op {
            Op::Phi(arms) => arms.iter().map(|a| a.1).collect(),
            Op::Select { yes, no, .. } => vec![*yes, *no],
            _ => return Err(()),
        };
        let (mut one, mut cut) = (None, None::<usize>);
        for a in arms {
            let (r, c) = self.resolve(a)?;
            cut = match (cut, c) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            match (one, r) {
                (_, None) => {}
                (None, x) => one = x,
                (Some(y), Some(x)) if x.source == y.source => {}
                _ => return Err(()),
            }
        }
        self.open.remove(&v);
        let cut = cut.filter(|&c| c < depth);
        if cut.is_none() {
            self.done.insert(v, one);
        }
        Ok((one, cut))
    }
}

/// A waterfall's per-lane descriptor: each dword is a lane read `r = Read(x, _)` and EXEC `lanes` is a conjunction
/// with `Ballot(r == x)` for every dword, so each accessing lane reads its own `x`; `None` otherwise.
pub(super) fn waterfall_source(m: &Module, srcs: &Dwords, lanes: ValueId) -> Option<Dwords> {
    let reads: Dwords = srcs
        .iter()
        .map(|&(s, d)| match &m.values[s.index()].op {
            Op::Lane(LaneOp::Read | LaneOp::ReadFirst, a) if d == 0 => Some(dword_source(m, a.as_slice()[0], 0)),
            _ => None,
        })
        .collect::<Option<_>>()?;
    let mut equal: FxSet<((ValueId, u8), (ValueId, u8))> = FxSet::default();
    let mut work = vec![lanes];
    let mut seen = FxSet::default();
    while let Some(x) = work.pop() {
        let x = same_type_source(m, x);
        if !seen.insert(x) || seen.len() > WATERFALL_CONJUNCTS {
            continue;
        }
        match &m.values[x.index()].op {
            Op::Mask(MaskOp::And, a) => work.extend(a.as_slice()),
            Op::Mask(MaskOp::Ballot, c) if c.as_slice().len() == 1 => {
                let Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, ab) = &m.values[c.as_slice()[0].index()].op else {
                    continue;
                };
                let [a, b] = ab.as_slice()[..] else { continue };
                let n = dwords_of(m.values[a.index()].ty) as u8;
                for k in 0..n {
                    let (p, q) = (dword_source(m, a, k), dword_source(m, b, k));
                    equal.insert((p, q));
                    equal.insert((q, p));
                }
            }
            _ => {}
        }
    }
    srcs.iter()
        .zip(&reads)
        .all(|(&r, &x)| equal.contains(&(r, x)))
        .then_some(reads)
}

/// Mask nodes one waterfall guard walk visits (fail-closed past it).
pub(super) const WATERFALL_CONJUNCTS: usize = 64;

/// A U32 sum as `Σ coefficient · term + constant`: opaque terms and user-SGPR roots with their multiplicity (mod 2^32).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Linear {
    pub(super) terms: Vec<(ValueId, u32)>,
    roots: Vec<(u8, u32)>,
    constant: i64,
}

pub(super) const OFFSET_RANGE: &str = "descriptor fetch offset out of range";

impl Linear {
    fn add(&mut self, other: &Linear) -> Result<(), &'static str> {
        fn merge<K: Copy + Ord>(into: &mut Vec<(K, u32)>, from: &[(K, u32)]) {
            for &(k, c) in from {
                match into.binary_search_by_key(&k, |e| e.0) {
                    Ok(i) => into[i].1 = into[i].1.wrapping_add(c),
                    Err(i) => into.insert(i, (k, c)),
                }
            }
            into.retain(|e| e.1 != 0);
        }
        merge(&mut self.terms, &other.terms);
        merge(&mut self.roots, &other.roots);
        self.constant = self.constant.checked_add(other.constant).ok_or(OFFSET_RANGE)?;
        Ok(())
    }
}

/// The additive form of `v`, each shared node summed once: a DAG of adds (`x1 = x0 + x0`, ...) stays linear in its size.
pub(super) fn linear(m: &Module, v: ValueId, memo: &mut FxMap<ValueId, Rc<Linear>>) -> Result<Rc<Linear>, &'static str> {
    if let Some(known) = memo.get(&v) {
        return Ok(known.clone());
    }
    let (src, d) = register_source(m, v, 0);
    let value = &m.values[src.index()];
    let sum = match &value.op {
        Op::Int(IntOp::Add, args) if d == 0 && value.ty == Ty::U32 => {
            let mut sum = Linear::default();
            for &a in args.as_slice() {
                let part: Rc<Linear> = linear(m, a, memo)?;
                sum.add(&part)?;
            }
            sum
        }
        Op::Bits(b) if d == 0 => Linear { constant: i64::from(*b as u32), ..Linear::default() },
        Op::Input(Input::UserSgpr(n)) if d == 0 => Linear { roots: vec![(*n, 1)], ..Linear::default() },
        _ => Linear { terms: vec![(v, 1)], ..Linear::default() },
    };
    let sum = Rc::new(sum);
    memo.insert(v, sum.clone());
    Ok(sum)
}

/// Shared `linear` memo across `s_load` sites of one shader.
#[derive(Default)]
pub(crate) struct FetchMemo(FxMap<ValueId, Rc<Linear>>);

/// Classify an `s_load` base: a fetch when it is a table/heap root plus offsets.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn classify_fetch(
    m: &Module,
    native: &NativeProgram,
    base: ValueId,
    imm: i32,
    dwords: u8,
) -> Result<Option<Fetch>, &'static str> {
    classify_fetch_with(m, native, base, imm, dwords, &mut FetchMemo::default())
}

/// [`classify_fetch`] reusing `memo` across multiple scalar loads in one module.
pub(crate) fn classify_fetch_with(
    m: &Module,
    native: &NativeProgram,
    base: ValueId,
    imm: i32,
    dwords: u8,
    memo: &mut FetchMemo,
) -> Result<Option<Fetch>, &'static str> {
    let sum = linear(m, base, &mut memo.0)?;
    let constant = sum.constant.checked_add(i64::from(imm)).ok_or(OFFSET_RANGE)?;
    let dynamic = sum.terms.clone();
    let mut params = sum.roots.iter().filter_map(|&(n, _)| root_param(native, n));
    let Some(param) = params.next() else {
        return Ok(None);
    };
    let heap = match param.root {
        RootType::Table => table_heap(native, &param)?,
        RootType::ResourceHeap => Heap::Views,
        RootType::SamplerHeap => Heap::Samplers,
        _ => return Ok(None),
    };
    if !matches!(sum.roots[..], [(_, 1)]) {
        return Err("descriptor root added to another root");
    }
    if constant < 0 {
        return Err("descriptor fetch below its table root");
    }
    let shift = heap.entry_shift();
    if dynamic.is_empty() && constant % (1 << shift) != 0 {
        return Err("descriptor fetch at a misaligned table offset");
    }
    if u32::from(dwords) * 4 > 1 << shift.max(5) {
        return Err("descriptor fetch spanning table entries");
    }
    let element = |u: &crate::UsedResource| match u.kind {
        ResourceType::Cbv => CBV_ROW_BYTES,
        _ => u.stride,
    };
    let (stride, kind) = match heap {
        Heap::Samplers => (None, Some(ResourceType::Sampler)),
        Heap::Views => (None, None),
        Heap::Table | Heap::SamplerTable if dynamic.is_empty() => {
            let one = native
                .resources()
                .filter(|u| {
                    u.root == param.root
                        && u.slot == param.slot
                        && i64::from(u.table_offset_dwords) * 4 <= constant
                })
                .max_by_key(|u| u.table_offset_dwords);
            let stride = one.map(element);
            let kind = if heap == Heap::SamplerTable {
                Some(ResourceType::Sampler)
            } else {
                one.map(|u| u.kind)
            };
            (stride, kind)
        }
        Heap::Table | Heap::SamplerTable => {
            let mut ranges = native
                .resources()
                .filter(|u| u.root == param.root && u.slot == param.slot);
            let (mut stride, mut kind) = match ranges.next() {
                Some(first) => (Some(element(first)), Some(first.kind)),
                None => (None, None),
            };
            for u in ranges {
                if stride.is_some_and(|s| element(u) != s) {
                    stride = None;
                }
                if kind.is_some_and(|k| u.kind != k) {
                    kind = None;
                }
            }
            let kind = if heap == Heap::SamplerTable {
                Some(ResourceType::Sampler)
            } else {
                kind
            };
            (stride, kind)
        }
    };
    Ok(Some(Fetch {
        slot: param.slot,
        heap,
        kind,
        stride,
        dwords,
        terms: dynamic,
        constant,
    }))
}

