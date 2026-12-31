//! C: MUBUF/MTBUF/global accesses and BDA guards.
use super::super::contracts::{Phase, V2Error};
use super::super::ir::{
    Address, Args, AtomicOp, CmpOp, DescKind, IntOp, MemAccess, MemOp, MemSpace,
    Op, Scalar, Ty, ValueId,
};
use super::super::lift_cfg::SiteCx;
use super::provenance::{AccessUse, Fetched, Origin, Plan};
use super::scalar::{CodeLoads, code_global};
use super::{Facts, access, cache_flags, fill_result, role, soffset_source, source, vec_ty};
use crate::gfx10::{Encoding, Fields};

mod formats;
#[cfg(test)]
mod tests;

#[cfg_attr(not(test), allow(unused_imports))]
pub(crate) use formats::Num;
pub(crate) use formats::{UnifiedFormat, unified_format};
pub(super) use formats::{FORMAT_PIECES, Missing};
#[allow(unused_imports)]
pub(super) use formats::unpack;
use formats::{elide_rest, finish_raw, int_k, raw_format, raw_ty};

pub(super) fn konst_bool(cx: &mut SiteCx<'_>, b: bool) -> ValueId {
    cx.konst(Ty::BOOL, u64::from(b))
}

pub(super) fn and(cx: &mut SiteCx<'_>, a: ValueId, b: ValueId) -> ValueId {
    let no = konst_bool(cx, false);
    cx.push(
        Ty::BOOL,
        Op::Select {
            condition: a,
            yes: b,
            no,
        },
    )
}

pub(super) fn int(cx: &mut SiteCx<'_>, ty: Ty, op: IntOp, args: &[ValueId]) -> ValueId {
    cx.push(ty, Op::Int(op, Args::new(args)))
}

pub(super) fn cmp(cx: &mut SiteCx<'_>, op: CmpOp, signed: bool, a: ValueId, b: ValueId) -> ValueId {
    int(cx, Ty::BOOL, IntOp::Cmp { op, signed }, &[a, b])
}

pub(super) fn zext64(cx: &mut SiteCx<'_>, v: ValueId) -> ValueId {
    let zero = cx.konst(Ty::U32, 0);
    cx.push(Ty::U64, Op::Compose(vec![v, zero]))
}

/// F234/F254: one predicate for a 64-bit address access: non-null base, `base + offset` without wraparound in either direction, and no carry past the end of the address space.
pub(super) fn pointer_guard(
    cx: &mut SiteCx<'_>,
    base: ValueId,
    offset: Option<ValueId>,
    constant: i64,
    bytes: u32,
) -> ValueId {
    let zero = cx.konst(Ty::U64, 0);
    let nonnull = cmp(cx, CmpOp::Lg, false, base, zero);
    let c = cx.konst(Ty::U64, constant as u64);
    let eff = match offset {
        Some(o) => {
            let wide = zext64(cx, o);
            int(cx, Ty::U64, IntOp::Add, &[wide, c])
        }
        None => c,
    };
    let addr = int(cx, Ty::U64, IntOp::Add, &[base, eff]);
    let forward = cmp(cx, CmpOp::Ge, false, addr, base);
    let nowrap = match (offset, constant < 0) {
        (_, false) => forward,
        (None, true) => cmp(cx, CmpOp::Lt, false, addr, base),
        (Some(_), true) => {
            let negative = cmp(cx, CmpOp::Lt, true, eff, zero);
            let backward = cmp(cx, CmpOp::Lt, false, addr, base);
            cx.push(
                Ty::BOOL,
                Op::Select {
                    condition: negative,
                    yes: backward,
                    no: forward,
                },
            )
        }
    };
    let size = cx.konst(Ty::U64, u64::from(bytes));
    let end = int(cx, Ty::U64, IntOp::Add, &[addr, size]);
    let no_carry = cmp(cx, CmpOp::Ge, false, end, addr);
    let inside = and(cx, nowrap, no_carry);
    and(cx, nonnull, inside)
}

/// An `idxen` raw access's byte offset `index * stride + offset`, and whether it fits in 32 bits.
fn element_offset(
    cx: &mut SiteCx<'_>,
    index: ValueId,
    stride: u32,
    offset: Option<ValueId>,
) -> (ValueId, ValueId) {
    if stride == 0 {
        let sum = offset.unwrap_or_else(|| cx.konst(Ty::U32, 0));
        return (sum, konst_bool(cx, true));
    }
    let (scaled, mul_fits) = if stride == 1 {
        (index, None)
    } else {
        let scaled = if stride.is_power_of_two() {
            let shift = cx.konst(Ty::U32, u64::from(stride.trailing_zeros()));
            int(cx, Ty::U32, IntOp::Shl, &[index, shift])
        } else {
            let k = cx.konst(Ty::U32, u64::from(stride));
            int(cx, Ty::U32, IntOp::Mul, &[index, k])
        };
        let limit = cx.konst(Ty::U32, u64::from(u32::MAX / stride));
        (scaled, Some(cmp(cx, CmpOp::Le, false, index, limit)))
    };
    match offset {
        Some(o) => {
            let sum = int(cx, Ty::U32, IntOp::Add, &[scaled, o]);
            let add_fits = cmp(cx, CmpOp::Ge, false, sum, scaled);
            let fits = match mul_fits {
                Some(m) => and(cx, m, add_fits),
                None => add_fits,
            };
            (sum, fits)
        }
        None => (scaled, mul_fits.unwrap_or_else(|| konst_bool(cx, true))),
    }
}

/// `byte + k` from the root of a V# whose base is the root plus `k`, and whether `byte + soffset + k` stays in `[0, 2^32)`;
/// outside that the address lies beyond any host root view, which the BDA bound already keeps null.
pub(super) fn displace(cx: &mut SiteCx<'_>, byte: ValueId, soffset: Option<ValueId>, k: i64) -> (ValueId, ValueId) {
    let kk = cx.konst(Ty::U32, u64::from(k as u32));
    let shifted = int(cx, Ty::U32, IntOp::Add, &[byte, kk]);
    let wide_k = cx.konst(Ty::U64, k as u64);
    let wide_byte = zext64(cx, byte);
    let mut wide = int(cx, Ty::U64, IntOp::Add, &[wide_byte, wide_k]);
    if let Some(s) = soffset {
        let ws = zext64(cx, s);
        wide = int(cx, Ty::U64, IntOp::Add, &[wide, ws]);
    }
    let max = cx.konst(Ty::U64, u64::from(u32::MAX));
    (shifted, cmp(cx, CmpOp::Le, false, wide, max))
}

/// A buffer descriptor built in SGPRs around a root descriptor's address; the address words are the host's binding, never data.
pub(super) struct VSharp {
    pub records: ValueId,
    /// `STRIDE`, dword 1 bits 29:16, from the constant bits OR-ed over the address.
    pub stride: u32,
    /// `OOB_SELECT`, dword 3 bits 29:28; 3 (raw) for a legacy stride-0 view.
    pub oob: u32,
}

impl VSharp {
    /// The `Origin::Root` fields and dword 2; dword 3 must be a constant without swizzle or TID add.
    pub fn read(cx: &mut SiteCx<'_>, bits: u32, dword3: Option<u32>) -> Result<Self, V2Error> {
        let d3 = dword3.ok_or_else(|| cx.refuse(Phase::Lift, "root buffer flags not constant"))?;
        if d3 & (1 << 23) != 0 {
            return Err(cx.refuse(Phase::Lift, "root buffer with thread-id addressing"));
        }
        if bits & (1 << 31) != 0 {
            return Err(cx.refuse(Phase::Lift, "root buffer with swizzle"));
        }
        if bits & 0xffff != 0 {
            return Err(cx.refuse(Phase::Lift, "root buffer address offset by constant bits"));
        }
        let rsrc = cx.read(role::BASE, Ty::V(Scalar::U32, 4))?;
        let records = cx.push(Ty::U32, Op::Extract { value: rsrc, index: 2 });
        let stride = bits >> 16 & 0x3fff;
        // RESOURCE_LEVEL = 0 is the legacy check, raw for a stride-0 view whatever OOB_SELECT says (as v1's BufferBounds::Raw).
        let legacy_raw = d3 & (1 << 24) == 0 && stride == 0;
        Ok(Self {
            records,
            stride,
            oob: if legacy_raw { 3 } else { d3 >> 28 & 3 },
        })
    }

    /// Table 35 range check, one predicate shared by the access; a null root is the host's null buffer, as in v1.
    /// `offset` is `voffset + inst_offset` in 64 bits: a sum that carries past 32 bits is out of range, never wrapped back in.
    pub fn guard(
        &self,
        cx: &mut SiteCx<'_>,
        index: Option<ValueId>,
        offset: ValueId,
        soffset: Option<ValueId>,
        bytes: u32,
    ) -> ValueId {
        let records = self.records;
        let zero = cx.konst(Ty::U32, 0);
        let index = index.unwrap_or(zero);
        match self.oob {
            0 => {
                let stride = cx.konst(Ty::U64, u64::from(self.stride));
                let in_records = cmp(cx, CmpOp::Lt, false, index, records);
                let in_stride = cmp(cx, CmpOp::Lt, false, offset, stride);
                and(cx, in_records, in_stride)
            }
            1 => cmp(cx, CmpOp::Lt, false, index, records),
            2 => cmp(cx, CmpOp::Lg, false, records, zero),
            _ => {
                let soff = match soffset {
                    Some(s) => zext64(cx, s),
                    None => cx.konst(Ty::U64, 0),
                };
                let size = cx.konst(Ty::U64, u64::from(bytes));
                let a = int(cx, Ty::U64, IntOp::Add, &[offset, soff]);
                let end = int(cx, Ty::U64, IntOp::Add, &[a, size]);
                let limit = zext64(cx, records);
                cmp(cx, CmpOp::Le, false, end, limit)
            }
        }
    }

    /// SMEM `s_buffer_load` dword `k`: the byte `(offset + soffset + 4k) & !3` it reads, and whether that dword lies below
    /// `NUM_RECORDS` in 64 bits; SMEM ignores `OOB_SELECT` and drops the low address bits (GFX10 ISA 4.4).
    pub fn scalar_dword(&self, cx: &mut SiteCx<'_>, offset: i32, soffset: Option<ValueId>, k: u8) -> (ValueId, ValueId) {
        let at = i64::from(offset) + 4 * i64::from(k);
        let not3 = cx.konst(Ty::U32, u64::from(!3u32));
        let mut byte = cx.konst(Ty::U32, u64::from(at as u32));
        let mut wide = cx.konst(Ty::U64, at as u64);
        if let Some(s) = soffset {
            byte = int(cx, Ty::U32, IntOp::Add, &[byte, s]);
            let ws = zext64(cx, s);
            wide = int(cx, Ty::U64, IntOp::Add, &[wide, ws]);
        }
        let byte = int(cx, Ty::U32, IntOp::And, &[byte, not3]);
        let wide_not3 = cx.konst(Ty::U64, !3u64);
        let wide = int(cx, Ty::U64, IntOp::And, &[wide, wide_not3]);
        let limit = zext64(cx, self.records);
        (byte, cmp(cx, CmpOp::Lt, false, wide, limit))
    }
}

/// What a buffer mnemonic does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub op: MemOp,
    /// Dwords (or 16-bit channels for d16 formats) of data.
    pub count: u8,
    /// Element width in bits: 8, 16 or 32 (64 for `_x2` atomics).
    pub bits: u8,
    pub format: bool,
    pub d16: bool,
    pub hi: bool,
    pub signed: bool,
}

pub(super) fn atomic_op(name: &str) -> Option<AtomicOp> {
    let tail = name.split("_atomic_").nth(1)?;
    let base = tail.strip_suffix("_x2").unwrap_or(tail);
    Some(match base {
        "swap" => AtomicOp::Swap,
        "cmpswap" => AtomicOp::CmpSwap,
        "add" => AtomicOp::Add,
        "sub" => AtomicOp::Sub,
        "smin" => AtomicOp::SMin,
        "umin" => AtomicOp::UMin,
        "smax" => AtomicOp::SMax,
        "umax" => AtomicOp::UMax,
        "and" => AtomicOp::And,
        "or" => AtomicOp::Or,
        "xor" => AtomicOp::Xor,
        "inc" => AtomicOp::Inc,
        "dec" => AtomicOp::Dec,
        "fcmpswap" => AtomicOp::FCmpSwap,
        "fmin" => AtomicOp::FMin,
        "fmax" => AtomicOp::FMax,
        _ => return None,
    })
}

pub(super) fn shape(name: &str, glc: bool) -> Option<Shape> {
    let tokens: Vec<&str> = name.split('_').collect();
    let mut s = Shape {
        op: MemOp::Load,
        count: 1,
        bits: 32,
        format: name.contains("_format_"),
        d16: name.contains("_d16"),
        hi: name.contains("_d16_hi"),
        signed: false,
    };
    if let Some(op) = atomic_op(name) {
        s.op = MemOp::Atomic { op, returns: glc };
        s.bits = if name.ends_with("_x2") { 64 } else { 32 };
        return Some(s);
    }
    s.op = if tokens.contains(&"load") {
        MemOp::Load
    } else if tokens.contains(&"store") {
        MemOp::Store
    } else {
        return None;
    };
    for t in &tokens {
        match *t {
            "dword" | "x" | "b32" => s.count = 1,
            "dwordx2" | "xy" => s.count = 2,
            "dwordx3" | "xyz" => s.count = 3,
            "dwordx4" | "xyzw" => s.count = 4,
            "ushort" | "short" => s.bits = 16,
            "sshort" => {
                s.bits = 16;
                s.signed = true;
            }
            "ubyte" | "byte" => s.bits = 8,
            "sbyte" => {
                s.bits = 8;
                s.signed = true;
            }
            _ => {}
        }
    }
    if s.format && s.d16 {
        s.bits = 16;
    }
    Some(s)
}

fn extract(cx: &mut SiteCx<'_>, ty: Ty, value: ValueId, index: u8) -> ValueId {
    cx.push(ty, Op::Extract { value, index })
}

/// Store data in the access's element type.
fn store_data(cx: &mut SiteCx<'_>, f: &Facts, s: Shape) -> Result<Vec<ValueId>, V2Error> {
    let data = match &f.fields {
        Fields::Buffer { data: Some(d), .. } | Fields::Flat { data: Some(d), .. } => *d,
        _ => return Err(cx.refuse(Phase::Lift, "store without data")),
    };
    let dwords = super::dwords(data);
    match (s.op, s.bits) {
        (MemOp::Atomic { op, .. }, bits) => {
            let scalar = match (op, bits) {
                (AtomicOp::FCmpSwap | AtomicOp::FMin | AtomicOp::FMax, 32) => Scalar::F32,
                (_, 64) => Scalar::U64,
                _ => Scalar::U32,
            };
            if matches!(op, AtomicOp::CmpSwap | AtomicOp::FCmpSwap) {
                let pair = source(cx, role::DATA, data, Ty::V(scalar, 2))?
                    .ok_or_else(|| cx.refuse(Phase::Lift, "atomic without data"))?;
                let src = extract(cx, Ty::S(scalar), pair, 0);
                let cmp = extract(cx, Ty::S(scalar), pair, 1);
                Ok(vec![src, cmp])
            } else {
                Ok(vec![
                    source(cx, role::DATA, data, Ty::S(scalar))?
                        .ok_or_else(|| cx.refuse(Phase::Lift, "atomic without data"))?,
                ])
            }
        }
        (_, 16) if !s.format => {
            let word = source(cx, role::DATA, data, Ty::U32)?
                .ok_or_else(|| cx.refuse(Phase::Lift, "store without data"))?;
            Ok(vec![extract(cx, Ty::U16, word, u8::from(s.hi))])
        }
        (MemOp::Store, 8) if s.hi => {
            let word = source(cx, role::DATA, data, Ty::U32)?
                .ok_or_else(|| cx.refuse(Phase::Lift, "store without data"))?;
            Ok(vec![int_k(cx, IntOp::Lshr, word, 16)])
        }
        (_, 16) => {
            let raw = source(cx, role::DATA, data, vec_ty(Scalar::U32, dwords))?
                .ok_or_else(|| cx.refuse(Phase::Lift, "store without data"))?;
            let halves = cx.push(Ty::V(Scalar::U16, 2 * dwords), Op::Bitcast(raw));
            let n = s.count;
            if n == 2 * dwords {
                return Ok(vec![halves]);
            }
            let first = usize::from(s.hi);
            let parts: Vec<ValueId> = (first..first + usize::from(n))
                .map(|k| extract(cx, Ty::U16, halves, k as u8))
                .collect();
            Ok(vec![if parts.len() == 1 {
                parts[0]
            } else {
                cx.push(Ty::V(Scalar::U16, n), Op::Compose(parts))
            }])
        }
        _ => Ok(vec![
            source(cx, role::DATA, data, vec_ty(Scalar::U32, dwords))?
                .ok_or_else(|| cx.refuse(Phase::Lift, "store without data"))?,
        ]),
    }
}

/// What the access returns: loads and returning atomics yield `loaded_ty`.
fn returned_ty(s: Shape) -> Option<Ty> {
    matches!(s.op, MemOp::Load | MemOp::Atomic { returns: true, .. }).then(|| loaded_ty(s))
}

/// The access flags of shape `s` under cache policy `cache`.
fn access_flags(cache: crate::gfx10::Cache, s: Shape) -> super::super::ir::MemFlags {
    super::super::ir::MemFlags {
        d16: s.d16,
        byte: s.bits == 8,
        ..cache_flags(cache)
    }
}

/// The loaded type of one access.
fn loaded_ty(s: Shape) -> Ty {
    match (s.op, s.bits) {
        (
            MemOp::Atomic {
                op: AtomicOp::FCmpSwap | AtomicOp::FMin | AtomicOp::FMax,
                ..
            },
            32,
        ) => Ty::F32,
        (MemOp::Atomic { .. }, 64) => Ty::U64,
        (_, 16) if s.format => vec_ty(Scalar::U16, s.count),
        (_, 16) => Ty::U16,
        (_, 8) => Ty::U32,
        _ => vec_ty(Scalar::U32, s.count),
    }
}

/// Fill the result registers from the loaded value `loaded` of `loaded_ty(s)`, merging 16-bit loads per their half rule.
fn finish(cx: &mut SiteCx<'_>, f: &Facts, s: Shape, loaded: Op) -> Result<(), V2Error> {
    let ty = loaded_ty(s);
    if f.defs.is_empty() {
        return Ok(());
    }
    if s.bits == 8 {
        if !s.signed && !s.d16 {
            return fill_result(cx, f, ty, loaded);
        }
        let byte = cx.push(ty, loaded);
        let word = if s.signed { int(cx, Ty::U32, IntOp::SignExtend { from: 8 }, &[byte]) } else { byte };
        if !s.d16 {
            return fill_result(cx, f, Ty::U32, Op::Bitcast(word));
        }
        let half = int_k(cx, IntOp::And, word, 0xffff);
        return into_half(cx, f, s.hi, half);
    }
    if s.bits != 16 || s.format && !s.hi {
        return fill_result(cx, f, ty, loaded);
    }
    let half = cx.push(ty, loaded);
    let half = if s.format {
        extract(cx, Ty::U16, half, 0)
    } else {
        half
    };
    let zero = cx.konst(Ty::U16, 0);
    let pair = cx.push(Ty::U16X2, Op::Compose(vec![half, zero]));
    let mut word = cx.push(Ty::U32, Op::Bitcast(pair));
    if s.signed {
        word = int(cx, Ty::U32, IntOp::SignExtend { from: 16 }, &[word]);
    }
    if !s.d16 {
        return fill_result(cx, f, Ty::U32, Op::Bitcast(word));
    }
    into_half(cx, f, s.hi, word)
}

/// Merge `half` (a zero-high `U32`) into the destination's low or `hi` half, keeping the old other half.
fn into_half(cx: &mut SiteCx<'_>, f: &Facts, hi: bool, half: ValueId) -> Result<(), V2Error> {
    let old = cx.read(role::OLD, Ty::U32)?;
    let (keep, shift) = if hi { (0xffff, 16) } else { (0xffff_0000, 0) };
    let kept = int_k(cx, IntOp::And, old, keep);
    let placed = int_k(cx, IntOp::Shl, half, shift);
    fill_result(cx, f, Ty::U32, Op::Int(IntOp::Or, Args::new(&[kept, placed])))
}

/// MUBUF, MTBUF and GLOBAL.
pub(super) fn lift(
    cx: &mut SiteCx<'_>,
    f: &Facts,
    plan: &Plan,
    fetched: &Fetched,
    code: &CodeLoads,
) -> Result<(), V2Error> {
    let name = f.name();
    let glc = match &f.fields {
        Fields::Buffer { cache, .. } | Fields::Flat { cache, .. } => cache.glc,
        _ => false,
    };
    let s = shape(name, glc).ok_or_else(|| cx.refuse(Phase::Lift, "unsupported buffer access"))?;
    if f.inst.encoding == Encoding::Global {
        return global(cx, f, s, plan, code);
    }
    let &Fields::Buffer {
        addr,
        soffset,
        offset,
        offen,
        idxen,
        format,
        lds,
        tfe,
        cache,
        ..
    } = &f.fields
    else {
        return Err(cx.refuse(Phase::Lift, "buffer fields expected"));
    };
    if lds {
        return Err(cx.refuse(Phase::Lift, "buffer load to LDS"));
    }
    if tfe {
        return Err(cx.refuse(Phase::Lift, "buffer residency status"));
    }
    let (index, voffset) = match (idxen, offen) {
        (true, true) => {
            let pair = cx.read(role::addr(0), Ty::V(Scalar::U32, 2))?;
            (
                Some(extract(cx, Ty::U32, pair, 0)),
                Some(extract(cx, Ty::U32, pair, 1)),
            )
        }
        (true, false) => (Some(cx.read(role::addr(0), Ty::U32)?), None),
        (false, true) => (None, Some(cx.read(role::addr(0), Ty::U32)?)),
        (false, false) => (None, None),
    };
    let _ = addr;
    let soffset = soffset_source(cx, soffset)?;
    let data = if s.op == MemOp::Load {
        Vec::new()
    } else {
        store_data(cx, f, s)?
    };
    let after = f
        .after
        .ok_or_else(|| cx.refuse(Phase::Lift, "buffer access without an effect slot"))?;
    let &(ref origin, use_) = plan
        .origin(f.site, role::BASE)
        .ok_or_else(|| cx.refuse(Phase::Lift, "buffer resource not traced"))?;
    let flags = access_flags(cache, s);
    if let &Origin::Root { bits, dword3, .. } = origin {
        let fmt = if s.format {
            let from_rsrc = dword3.map(|d| (d >> 12 & 0x7f) as u8);
            Some(raw_format(cx, name, s, format.or(from_rsrc))?)
        } else {
            None
        };
        let raw = AccessUse {
            kind: DescKind::Buffer,
            ..use_
        };
        let (desc, displaced) = super::provenance::materialize_root(cx, origin, raw)?;
        let vs = VSharp::read(cx, bits, dword3)?;
        let imm = cx.konst(Ty::U32, u64::from(offset));
        let wide_imm = cx.konst(Ty::U64, u64::from(offset));
        let (base_off, wide_base) = match voffset {
            Some(v) => {
                let wide_v = zext64(cx, v);
                (int(cx, Ty::U32, IntOp::Add, &[v, imm]), int(cx, Ty::U64, IntOp::Add, &[wide_v, wide_imm]))
            }
            None => (imm, wide_imm),
        };
        let per_dword = fmt.is_some_and(|x| x.bytes() >= 4)
            || matches!(s.op, MemOp::Load | MemOp::Store) && s.bits == 32 && fmt.is_none();
        let (pieces, bytes) = match fmt {
            Some(x) if per_dword => (x.pieces(), 4),
            Some(_) => (1, 2),
            None if per_dword => (s.count, 4),
            None => (1, u32::from(s.bits) / 8),
        };
        let element = fmt.map(|x| vs.guard(cx, index, wide_base, soffset, x.bytes()));
        let mut chain = after;
        let mut loaded = Vec::new();
        let mut in_range: Option<ValueId> = None;
        for k in 0..pieces {
            let (off, wide_off) = if k == 0 {
                (base_off, wide_base)
            } else {
                let step = cx.konst(Ty::U32, 4 * u64::from(k));
                let wide_step = cx.konst(Ty::U64, 4 * u64::from(k));
                (int(cx, Ty::U32, IntOp::Add, &[base_off, step]), int(cx, Ty::U64, IntOp::Add, &[wide_base, wide_step]))
            };
            let mut guard = match element {
                Some(g) => g,
                None => vs.guard(cx, index, wide_off, soffset, bytes),
            };
            let mut byte = off;
            if let Some(i) = index {
                let (sum, fits) = element_offset(cx, i, vs.stride, Some(off));
                byte = sum;
                guard = and(cx, guard, fits);
            }
            if displaced != 0 {
                let fits;
                (byte, fits) = displace(cx, byte, soffset, displaced);
                guard = and(cx, guard, fits);
            }
            let mut a = access(chain, s.op, MemSpace::Buffer, cx.exec());
            a.descriptor = Some(desc);
            a.address = Address::Offset {
                index: None,
                offset: Some(byte),
                soffset,
                constant: 0,
            };
            a.flags = flags;
            a.guard = Some(guard);
            if fmt.is_some() {
                in_range = Some(match in_range {
                    Some(r) => and(cx, r, guard),
                    None => guard,
                });
            }
            if let (Some(x), false) = (fmt, per_dword) {
                a.result = Some(raw_ty(x));
            } else if !per_dword {
                a.data = Args::new(&data);
                a.result = returned_ty(s);
            } else if s.op == MemOp::Store {
                let word = if s.count == 1 {
                    data[0]
                } else {
                    extract(cx, Ty::U32, data[0], k)
                };
                a.data = Args::new(&[word]);
            } else {
                a.result = Some(Ty::U32);
            }
            let has = a.result.is_some();
            chain = cx.fill_effect(Op::Mem(Box::new(a)))?;
            if has {
                loaded.push(chain);
            }
        }
        elide_rest(cx, f, usize::from(pieces))?;
        if let Some(x) = fmt {
            let ty = raw_ty(x);
            let piece = if per_dword { Ty::U32 } else { ty };
            let words: Vec<ValueId> = loaded.iter().map(|&e| cx.push(piece, Op::Loaded(e))).collect();
            let missing = match in_range {
                Some(ok) if format.is_none() => Missing::One(ok),
                _ => Missing::Zero,
            };
            return finish_raw(cx, f, x, s, &words, missing);
        }
        return match (per_dword, loaded.as_slice()) {
            (_, []) => Ok(()),
            (false, [eff]) => finish(cx, f, s, Op::Loaded(*eff)),
            (true, [eff]) => fill_result(cx, f, Ty::U32, Op::Loaded(*eff)),
            (true, effs) => {
                let parts: Vec<ValueId> = effs
                    .iter()
                    .map(|&e| cx.push(Ty::U32, Op::Loaded(e)))
                    .collect();
                fill_result(cx, f, Ty::V(Scalar::U32, s.count), Op::Compose(parts))
            }
            (false, _) => Err(cx.refuse(Phase::Lift, "one access yields one result")),
        };
    }
    let desc = super::provenance::materialize(cx, origin, use_, plan.fetches(), fetched, false)?;
    let mut a: MemAccess = access(after, s.op, MemSpace::Buffer, cx.exec());
    let (mut index, mut voffset) = (index, voffset);
    let fmt = if super::formatted_raw(&f.fields) {
        Some(raw_format(cx, name, s, format)?)
    } else {
        None
    };
    let typed = (s.format || format.is_some()) && fmt.is_none();
    let stride = plan
        .declared_stride(origin)
        .filter(|&st| st >= 4 && st.is_multiple_of(4));
    if let (Some(i), Some(stride), false) = (index, stride, typed) {
        let (sum, fits) = element_offset(cx, i, stride, voffset);
        (index, voffset) = (None, Some(sum));
        a.guard = Some(fits);
    }
    a.descriptor = Some(desc);
    a.address = Address::Offset {
        index,
        offset: voffset,
        soffset,
        constant: i32::from(offset),
    };
    a.data = Args::new(&data);
    a.flags = flags;
    if let Some(x) = fmt {
        a.flags.d16 = false;
        a.result = Some(raw_ty(x));
        let eff = cx.fill_effect(Op::Mem(Box::new(a)))?;
        elide_rest(cx, f, 1)?;
        let raw = cx.push(raw_ty(x), Op::Loaded(eff));
        return finish_raw(cx, f, x, s, &[raw], Missing::Zero);
    }
    a.format = format;
    a.result = returned_ty(s);
    let read = match (s.op, format.and_then(unified_format)) {
        (MemOp::Load, Some(x)) if x.widths.len() < usize::from(s.count) => Some(x.widths.len() as u8),
        _ => None,
    };
    let elem = if s.d16 { Scalar::U16 } else { Scalar::U32 };
    if let Some(ch) = read {
        a.result = Some(vec_ty(elem, ch));
    }
    let has = a.result.is_some();
    let eff = cx.fill_effect(Op::Mem(Box::new(a)))?;
    elide_rest(cx, f, 1)?;
    match read {
        Some(ch) => {
            let loaded = cx.push(vec_ty(elem, ch), Op::Loaded(eff));
            let mut parts: Vec<ValueId> = match ch {
                1 => vec![loaded],
                _ => (0..ch).map(|k| extract(cx, Ty::S(elem), loaded, k)).collect(),
            };
            let zero = cx.konst(Ty::S(elem), 0);
            parts.resize(usize::from(s.count), zero);
            finish(cx, f, s, Op::Compose(parts))
        }
        None if has => finish(cx, f, s, Op::Loaded(eff)),
        None => Ok(()),
    }
}

/// GLOBAL: a 64-bit address (`saddr` + 32-bit offset, or a 64-bit VGPR pair) behind one guard.
fn global(cx: &mut SiteCx<'_>, f: &Facts, s: Shape, plan: &Plan, code: &CodeLoads) -> Result<(), V2Error> {
    let &Fields::Flat {
        addr,
        saddr,
        offset,
        lds,
        cache,
        ..
    } = &f.fields
    else {
        return Err(cx.refuse(Phase::Lift, "global fields expected"));
    };
    if lds {
        return Err(cx.refuse(Phase::Lift, "global load to LDS"));
    }
    if let Some(&(ref origin, use_)) = plan.origin(f.site, role::BASE) {
        return root_global(cx, f, s, origin, use_, offset, cache);
    }
    let saddr = match saddr {
        Some(op) => source(cx, role::BASE, op, Ty::U64)?,
        None => None,
    };
    let addr = addr.ok_or_else(|| cx.refuse(Phase::Lift, "global access without an address"))?;
    let (base, voffset) = match saddr {
        Some(base) => (base, Some(cx.read(role::addr(0), Ty::U32)?)),
        None => (cx.read(role::addr(0), Ty::U64)?, None),
    };
    let _ = addr;
    let data = if s.op == MemOp::Load {
        Vec::new()
    } else {
        store_data(cx, f, s)?
    };
    let bytes = match s.op {
        MemOp::Atomic { .. } => u32::from(s.bits) / 8,
        _ if s.bits < 32 => u32::from(s.bits) / 8,
        _ => 4 * u32::from(s.count),
    };
    if let Some(words) = code_global(cx, f, code, voffset, i32::from(offset), bytes)? {
        let loaded = match (s.bits, &words[..]) {
            (8, [w]) => {
                let low = cx.konst(Ty::U32, 0xff);
                Op::Int(IntOp::And, Args::new(&[*w, low]))
            }
            (16, [w]) => {
                let pair = cx.push(Ty::U16X2, Op::Bitcast(*w));
                Op::Extract { value: pair, index: 0 }
            }
            (_, [w]) => Op::Bitcast(*w),
            _ => Op::Compose(words),
        };
        return finish(cx, f, s, loaded);
    }
    let guard = pointer_guard(cx, base, voffset, i64::from(offset), bytes);
    let after = f
        .after
        .ok_or_else(|| cx.refuse(Phase::Lift, "global access without an effect slot"))?;
    let mut a = access(after, s.op, MemSpace::Global, cx.exec());
    a.address = Address::Pointer {
        address: base,
        offset: voffset,
        constant: i32::from(offset),
    };
    a.data = Args::new(&data);
    a.flags = access_flags(cache, s);
    a.guard = Some(guard);
    issue_one(cx, f, s, a)
}

/// GLOBAL whose `saddr` is a root descriptor's address: a raw access to that root buffer at `voffset + offset`, bounded
/// and null-checked by its host range like every root view (v1 and `VSharp` alike); its address words are never read.
fn root_global(
    cx: &mut SiteCx<'_>,
    f: &Facts,
    s: Shape,
    origin: &Origin,
    use_: AccessUse,
    offset: i16,
    cache: crate::gfx10::Cache,
) -> Result<(), V2Error> {
    if let Origin::Pending(reason) = origin {
        return Err(cx.refuse(Phase::Lift, reason));
    }
    let voffset = cx.read(role::addr(0), Ty::U32)?;
    let data = if s.op == MemOp::Load { Vec::new() } else { store_data(cx, f, s)? };
    let after = f
        .after
        .ok_or_else(|| cx.refuse(Phase::Lift, "global access without an effect slot"))?;
    let (desc, displaced) = super::provenance::materialize_root(cx, origin, use_)?;
    let k = displaced + i64::from(offset);
    let (byte, guard) = match k {
        0 => (voffset, None),
        _ => {
            let (byte, fits) = displace(cx, voffset, None, k);
            (byte, Some(fits))
        }
    };
    let mut a = access(after, s.op, MemSpace::Buffer, cx.exec());
    a.descriptor = Some(desc);
    a.address = Address::Offset {
        index: None,
        offset: Some(byte),
        soffset: None,
        constant: 0,
    };
    a.data = Args::new(&data);
    a.flags = access_flags(cache, s);
    a.guard = guard;
    issue_one(cx, f, s, a)
}

/// Fill the site's one effect with `a` and its result registers from what `a` returns.
fn issue_one(cx: &mut SiteCx<'_>, f: &Facts, s: Shape, mut a: MemAccess) -> Result<(), V2Error> {
    a.result = returned_ty(s);
    let has = a.result.is_some();
    let eff = cx.fill_effect(Op::Mem(Box::new(a)))?;
    elide_rest(cx, f, 1)?;
    if has { finish(cx, f, s, Op::Loaded(eff)) } else { Ok(()) }
}
