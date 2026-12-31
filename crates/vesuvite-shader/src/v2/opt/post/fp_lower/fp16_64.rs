use super::flush;
use super::{LowerCtx, fp32, half_bits};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::host::HostModule;
use crate::v2::ir::{
    Args, CmpOp, CvtOp, FpHelperKind, FpMode, FpOp, FxSet, HalfHelperOp, HostFpSite, HostOp, Input, IntOp, Interp,
    LaneOp, MemOp, MixDst, Op, Precision, Rounding, Scale, Ty, Value, ValueId,
};

pub(super) fn lower_half(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    fop: FpOp,
    args: &[ValueId],
    mode: FpMode,
    out: Ty,
) -> Result<ValueId, V2Error> {
    if mode.legacy {
        return Err(refuse(Phase::Wave, "legacy multiply at 16-bit precision"));
    }
    if fop == FpOp::Class {
        return half_bits::lower_class16(cx, args, &mode);
    }
    if !cx.cfg.native_half {
        return lower_half_emulated(cx, id, fop, args, mode, out);
    }
    lower_half_native(cx, id, fop, args, mode, out)
}

fn lower_half_emulated(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    fop: FpOp,
    args: &[ValueId],
    mode: FpMode,
    out: Ty,
) -> Result<ValueId, V2Error> {
    let mut x = Vec::with_capacity(args.len());
    for (i, &a) in args.iter().enumerate() {
        x.push(if cx.ty(a) == Ty::F16 {
            modifiers16_f16(cx, a, mode.absolute[i], mode.negate[i])
        } else {
            a
        });
    }
    if let FpOp::Cmp(c) = fop {
        let mut w = [ValueId(0); 2];
        for (slot, &arg) in w.iter_mut().zip(&x) {
            let v = if mode.flush_input && cx.ty(arg) == Ty::F16 { ftz16_f16(cx, arg) } else { arg };
            *slot = if cx.ty(v) == Ty::F16 { widen_f16_to_f32(cx, v) } else { v };
        }
        let m32 = cx.canonical_mode(Precision::Single, mode);
        return Ok(cx.fp_clean(Ty::BOOL, FpOp::Cmp(c), &w, m32));
    }
    if let Some(op) = half_helper_op(fop) {
        let site = flush::host_fp_site_of(&mode, flush::contract_site(cx.cfg.entry_mode, cx.cfg.relaxed(), &mode));
        return Ok(cx.emit(out, Op::Host(HostOp::FpHelper { kind: FpHelperKind::Half { op, site }, args: Args::new(&x) })));
    }
    if matches!(
        fop,
        FpOp::Min3 | FpOp::Max3 | FpOp::Med3 | FpOp::FrexpExp | FpOp::FrexpMant | FpOp::Ldexp
    ) {
        let wide: Vec<ValueId> = x
            .iter()
            .map(|&v| {
                if cx.ty(v) == Ty::F16 {
                    let v = if mode.flush_input { ftz16_f16(cx, v) } else { v };
                    widen_f16_to_f32(cx, v)
                } else {
                    v
                }
            })
            .collect();
        let m32 = cx.canonical_mode(Precision::Single, mode);
        let fp32_out = if out == Ty::F16 { Ty::F32 } else { out };
        let r = fp32::lower_fp32(cx, id, fop, &wide, m32, fp32_out)?;
        if out != Ty::F16 {
            return Ok(r);
        }
        let h_u32 = half_bits::emit_f2h_rne(cx, r);
        let h_u32 = if cx.cfg.native_alu() {
            h_u32
        } else {
            let h_f16 = cx.from_bits32(h_u32, Ty::F16)?;
            let hb = cx.bitcast(Ty::U16, h_f16);
            let ins: Vec<ValueId> = x
                .iter()
                .map(|&v| if cx.ty(v) == Ty::F16 { cx.bitcast(Ty::U16, v) } else { v })
                .collect();
            let hb = repair16_u16(cx, fop, &ins, hb, mode.ieee);
            let h_repaired = cx.bitcast(Ty::F16, hb);
            cx.bits32(h_repaired)?
        };
        let h_u32 = half_bits::post16_u32(cx, h_u32, &mode);
        return cx.from_bits32(h_u32, Ty::F16);
    }
    Err(refuse(Phase::Wave, "16-bit float op not lowered"))
}

fn half_helper_op(fop: FpOp) -> Option<HalfHelperOp> {
    Some(match fop {
        FpOp::Add => HalfHelperOp::Add,
        FpOp::Sub => HalfHelperOp::Sub,
        FpOp::Mul => HalfHelperOp::Mul,
        FpOp::Fma => HalfHelperOp::Fma,
        FpOp::Mad => HalfHelperOp::Mad,
        FpOp::Min => HalfHelperOp::Min,
        FpOp::Max => HalfHelperOp::Max,
        FpOp::Rcp | FpOp::RcpIflag => HalfHelperOp::Rcp,
        FpOp::Rsq => HalfHelperOp::Rsq,
        FpOp::Sqrt => HalfHelperOp::Sqrt,
        FpOp::Exp2 => HalfHelperOp::Exp2,
        FpOp::Log2 => HalfHelperOp::Log2,
        FpOp::Sin => HalfHelperOp::Sin,
        FpOp::Cos => HalfHelperOp::Cos,
        FpOp::Floor => HalfHelperOp::Floor,
        FpOp::Ceil => HalfHelperOp::Ceil,
        FpOp::Trunc => HalfHelperOp::Trunc,
        FpOp::RoundEven => HalfHelperOp::RoundEven,
        FpOp::Fract => HalfHelperOp::Fract,
        _ => return None,
    })
}

fn lower_half_native(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    fop: FpOp,
    args: &[ValueId],
    mode: FpMode,
    out: Ty,
) -> Result<ValueId, V2Error> {
    let flush_in = mode.flush_input && !cx.cfg.native_alu();
    let mut x = Vec::with_capacity(args.len());
    for (i, &a) in args.iter().enumerate() {
        x.push(if cx.ty(a) == Ty::F16 {
            let v = if flush_in { ftz16_f16(cx, a) } else { a };
            modifiers16_f16(cx, v, mode.absolute[i], mode.negate[i])
        } else {
            a
        });
    }
    let m16 = cx.canonical_mode(Precision::Half, mode);
    let r = match fop {
        FpOp::Add
        | FpOp::Sub
        | FpOp::Mul
        | FpOp::Floor
        | FpOp::Ceil
        | FpOp::Trunc
        | FpOp::RoundEven => cx.fp_clean(Ty::F16, fop, &x, m16),
        FpOp::Fma if cx.cfg.native_alu() || cx.cfg.radv_exact() => cx.fp_clean(Ty::F16, FpOp::Fma, &x, m16),
        FpOp::Fma => {
            let site = HostFpSite {
                flush_in: false,
                flush_out: mode.flush_output,
                scale: mode.scale,
                clamp: mode.clamp,
                dx10: mode.dx10_clamp,
                ieee: mode.ieee,
            };
            return Ok(cx.emit(
                out,
                Op::Host(HostOp::FpHelper {
                    kind: FpHelperKind::Half { op: HalfHelperOp::Fma, site },
                    args: Args::new(&x),
                }),
            ));
        }
        FpOp::Mad => {
            let p = cx.fp_clean(Ty::F16, FpOp::Mul, &[x[0], x[1]], m16);
            cx.fp_clean(Ty::F16, FpOp::Add, &[p, x[2]], m16)
        }
        FpOp::Min | FpOp::Max => min_max_f16(cx, fop == FpOp::Max, x[0], x[1], m16),
        FpOp::Cmp(c) => return Ok(cx.fp_clean(Ty::BOOL, FpOp::Cmp(c), &[x[0], x[1]], m16)),
        FpOp::Rcp | FpOp::RcpIflag | FpOp::Rsq | FpOp::Sqrt | FpOp::Log2 | FpOp::Exp2 if cx.cfg.radv_exact() => {
            cx.fp_clean(Ty::F16, fop, &[x[0]], m16)
        }
        // A literal goes through f32, where `x * 2pi` of any finite half stays finite.
        FpOp::Sin | FpOp::Cos if cx.cfg.radv_exact() && !cx.is_literal(x[0]) => {
            let kind = FpHelperKind::TrigTurns { cos: fop == FpOp::Cos };
            cx.emit(Ty::F16, Op::Host(HostOp::FpHelper { kind, args: Args::new(&[x[0]]) }))
        }
        _ => {
            let wide: Vec<ValueId> = x
                .iter()
                .map(|&v| if cx.ty(v) == Ty::F16 { widen_f16_to_f32(cx, v) } else { v })
                .collect();
            let m32 = cx.canonical_mode(Precision::Single, mode);
            let fp32_out = if out == Ty::F16 { Ty::F32 } else { out };
            let r = fp32::lower_fp32(cx, id, fop, &wide, m32, fp32_out)?;
            if out != Ty::F16 {
                return Ok(r);
            }
            if !cx.cfg.native_alu() && !cx.cfg.radv_exact() {
                let h_u32 = half_bits::emit_f2h_rne(cx, r);
                cx.from_bits32(h_u32, Ty::F16)?
            } else {
                cx.cvt_clean(Ty::F16, CvtOp::Float, &[r], m16)
            }
        }
    };
    let radv_bare_op = cx.cfg.radv_exact()
        && matches!(
            fop,
            FpOp::Add
                | FpOp::Sub
                | FpOp::Mul
                | FpOp::Fma
                | FpOp::Mad
                | FpOp::Min
                | FpOp::Max
                | FpOp::Floor
                | FpOp::Ceil
                | FpOp::Trunc
                | FpOp::RoundEven
                | FpOp::Rcp
                | FpOp::RcpIflag
                | FpOp::Rsq
                | FpOp::Sqrt
                | FpOp::Log2
                | FpOp::Exp2
                | FpOp::Sin
                | FpOp::Cos
        );
    if cx.cfg.native_alu() || (radv_bare_op && !mode.flush_output && mode.scale == Scale::One) {
        return Ok(post_native16(cx, r, Ty::F16, mode.scale, mode.clamp, mode.dx10_clamp));
    }
    let rb = cx.bitcast(Ty::U16, r);
    let rb = if radv_bare_op {
        rb
    } else {
        let ins: Vec<ValueId> = x
            .iter()
            .map(|&v| if cx.ty(v) == Ty::F16 { cx.bitcast(Ty::U16, v) } else { v })
            .collect();
        repair16_u16(cx, fop, &ins, rb, mode.ieee)
    };
    let r = cx.bitcast(Ty::F16, rb);
    Ok(post16_f16(cx, r, &mode))
}

fn repair16_u16(cx: &mut LowerCtx<'_>, fop: FpOp, ins: &[ValueId], h: ValueId, ieee: bool) -> ValueId {
    let pass = |c: &mut LowerCtx<'_>, x: ValueId| {
        if ieee {
            let q = c.bits(Ty::U16, 0x0200);
            c.int(Ty::U16, IntOp::Or, &[x, q])
        } else {
            x
        }
    };
    let n = match fop {
        FpOp::Min | FpOp::Max => {
            let a = is_nan_bits16(cx, ins[0]);
            let b = is_nan_bits16(cx, ins[1]);
            let both = cx.bool_and(a, b);
            let first = pass(cx, ins[0]);
            return cx.select(Ty::U16, both, first, h);
        }
        FpOp::FrexpMant => {
            let e = cx.bits(Ty::U16, 0x7c00);
            let exp = cx.int(Ty::U16, IntOp::And, &[ins[0], e]);
            let special = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[exp, e]);
            return cx.select(Ty::U16, special, ins[0], h);
        }
        FpOp::Add | FpOp::Sub | FpOp::Mul => 2,
        FpOp::Fma | FpOp::Mad => 3,
        FpOp::Rcp
        | FpOp::RcpIflag
        | FpOp::Sqrt
        | FpOp::Rsq
        | FpOp::Exp2
        | FpOp::Log2
        | FpOp::Sin
        | FpOp::Cos
        | FpOp::Floor
        | FpOp::Ceil
        | FpOp::Trunc
        | FpOp::RoundEven
        | FpOp::Fract
        | FpOp::Ldexp => 1,
        _ => return h,
    };
    let generated = is_nan_bits16(cx, h);
    let indef = cx.bits(Ty::U16, 0xfe00);
    let mut h = cx.select(Ty::U16, generated, indef, h);
    let mul_inv = if n == 3 {
        let m = cx.bits(Ty::U16, 0x7fff);
        let z = cx.bits(Ty::U16, 0);
        let inf = cx.bits(Ty::U16, 0x7c00);
        let mag0 = cx.int(Ty::U16, IntOp::And, &[ins[0], m]);
        let mag1 = cx.int(Ty::U16, IntOp::And, &[ins[1], m]);
        let az = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[mag0, z]);
        let bz = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[mag1, z]);
        let ai = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[mag0, inf]);
        let bi = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[mag1, inf]);
        let x = cx.bool_and(az, bi);
        let y = cx.bool_and(ai, bz);
        Some(cx.bool_or(x, y))
    } else {
        None
    };
    for i in (0..n).rev() {
        let nan = is_nan_bits16(cx, ins[i]);
        let nan = match mul_inv {
            Some(inv) if i == 2 => {
                let keep = cx.bool_not(inv);
                cx.bool_and(nan, keep)
            }
            _ => nan,
        };
        let v = pass(cx, ins[i]);
        // Subtrahend NaN propagates with its sign bit flipped (a - b == a + (-b) on silicon).
        let v = if fop == FpOp::Sub && i == 1 {
            let s = cx.bits(Ty::U16, 0x8000);
            cx.int(Ty::U16, IntOp::Xor, &[v, s])
        } else {
            v
        };
        h = cx.select(Ty::U16, nan, v, h);
    }
    h
}

fn min_max_f16(cx: &mut LowerCtx<'_>, max: bool, a: ValueId, b: ValueId, mode: FpMode) -> ValueId {
    let fop = if max { FpOp::Max } else { FpOp::Min };
    let r = cx.fp_clean(Ty::F16, fop, &[a, b], mode);
    if cx.cfg.native_alu() || cx.cfg.radv_exact() {
        return r;
    }
    let eq = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Eq), &[a, b], mode);
    let ba = cx.bitcast(Ty::U16, a);
    let bb = cx.bitcast(Ty::U16, b);
    let merged = cx.int(Ty::U16, if max { IntOp::And } else { IntOp::Or }, &[ba, bb]);
    let signed = cx.bitcast(Ty::F16, merged);
    cx.select(Ty::F16, eq, signed, r)
}

pub(super) fn lower_packed_half(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    fop: FpOp,
    args: &[ValueId],
    mode: FpMode,
    out: Ty,
) -> Result<ValueId, V2Error> {
    if mode.legacy {
        return Err(refuse(Phase::Wave, "legacy multiply at 16-bit precision"));
    }
    if cx.cfg.native_alu()
        && cx.cfg.native_half
        && out == Ty::F16X2
        && args.iter().all(|&a| cx.ty(a) == Ty::F16X2)
        && matches!(
            fop,
            FpOp::Add | FpOp::Sub | FpOp::Mul | FpOp::Fma | FpOp::Mad | FpOp::Min | FpOp::Max
        )
    {
        let mut x = Vec::with_capacity(args.len());
        for (i, &a) in args.iter().enumerate() {
            x.push(modifiers16x2(cx, a, mode.absolute[i], mode.negate[i], mode.negate_hi[i]));
        }
        let m_pk = cx.canonical_mode(Precision::PackedHalf, mode);
        let r = if fop == FpOp::Mad {
            let p = cx.fp_clean(Ty::F16X2, FpOp::Mul, &[x[0], x[1]], m_pk);
            cx.fp_clean(Ty::F16X2, FpOp::Add, &[p, x[2]], m_pk)
        } else {
            cx.fp_clean(Ty::F16X2, fop, &x, m_pk)
        };
        return Ok(post_native16(cx, r, Ty::F16X2, mode.scale, mode.clamp, mode.dx10_clamp));
    }
    let lane_out = match out {
        Ty::V(s, 2) => Ty::S(s),
        t => t,
    };
    let mut lanes = Vec::with_capacity(2);
    for l in 0..2u8 {
        let mut m = mode;
        m.precision = Precision::Half;
        if l == 1 {
            m.negate = mode.negate_hi;
        }
        m.negate_hi = [false; 3];
        let parts: Vec<ValueId> = args
            .iter()
            .map(|&a| if cx.ty(a) == Ty::F16X2 { cx.emit(Ty::F16, Op::Extract { value: a, index: l }) } else { a })
            .collect();
        lanes.push(lower_half(cx, id, fop, &parts, m, lane_out)?);
    }
    Ok(cx.emit(out, Op::Compose(lanes)))
}

pub(super) fn modifiers16x2(cx: &mut LowerCtx<'_>, x: ValueId, abs: bool, neg_lo: bool, neg_hi: bool) -> ValueId {
    if !(abs || neg_lo || neg_hi) {
        return x;
    }
    let mut b = cx.bitcast(Ty::U32, x);
    if abs {
        let mask = cx.bits(Ty::U32, 0x7fff_7fff);
        b = cx.int(Ty::U32, IntOp::And, &[b, mask]);
    }
    let neg_mask = (u32::from(neg_lo) << 15) | (u32::from(neg_hi) << 31);
    if neg_mask != 0 {
        let mask = cx.bits(Ty::U32, u64::from(neg_mask));
        b = cx.int(Ty::U32, IntOp::Xor, &[b, mask]);
    }
    cx.bitcast(Ty::F16X2, b)
}

pub(super) fn lower_double(
    cx: &mut LowerCtx<'_>,
    _id: ValueId,
    fop: FpOp,
    args: &[ValueId],
    mode: FpMode,
    _out: Ty,
) -> Result<ValueId, V2Error> {
    if mode.legacy {
        return Err(refuse(Phase::Wave, "legacy multiply at 64-bit precision"));
    }
    if mode.flush_input || mode.flush_output {
        return Err(refuse(Phase::Wave, "64-bit float denorm flush"));
    }
    let mut x = Vec::with_capacity(args.len());
    for (i, &a) in args.iter().enumerate() {
        x.push(if cx.ty(a) == Ty::F64 {
            emit_f64_abs_neg(cx, a, mode.absolute[i], mode.negate[i])
        } else {
            a
        });
    }
    let m64 = cx.canonical_mode(Precision::Double, mode);
    let r = match fop {
        FpOp::Add | FpOp::Sub | FpOp::Mul | FpOp::Fma => cx.fp_clean(Ty::F64, fop, &x, m64),
        FpOp::Mad => cx.fp_clean(Ty::F64, FpOp::Fma, &[x[0], x[1], x[2]], m64),
        FpOp::Min | FpOp::Max => min_max_f64(cx, fop == FpOp::Max, x[0], x[1], m64),
        FpOp::Floor | FpOp::Ceil | FpOp::Trunc | FpOp::RoundEven | FpOp::Sqrt | FpOp::Rcp | FpOp::Rsq => {
            cx.fp_clean(Ty::F64, fop, &[x[0]], m64)
        }
        FpOp::Fract => {
            let fl = cx.fp_clean(Ty::F64, FpOp::Floor, &[x[0]], m64);
            let d = cx.fp_clean(Ty::F64, FpOp::Sub, &[x[0], fl], m64);
            let below = cx.bits(Ty::F64, 0x3fef_ffff_ffff_ffff);
            let over = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Gt), &[d, below], m64);
            let r = cx.select(Ty::F64, over, below, d);
            if cx.cfg.relaxed() {
                r
            } else {
                let nan = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Neq), &[x[0], x[0]], m64);
                cx.select(Ty::F64, nan, x[0], r)
            }
        }
        FpOp::Ldexp => cx.fp_clean(Ty::F64, FpOp::Ldexp, &[x[0], x[1]], m64),
        FpOp::Cmp(c) => return Ok(cx.fp_clean(Ty::BOOL, FpOp::Cmp(c), &[x[0], x[1]], m64)),
        _ => return Err(refuse(Phase::Wave, "64-bit float op not lowered")),
    };
    Ok(post_f64(cx, r, &mode))
}

fn min_max_f64(cx: &mut LowerCtx<'_>, max: bool, a: ValueId, b: ValueId, mode: FpMode) -> ValueId {
    let fop = if max { FpOp::Max } else { FpOp::Min };
    let r = cx.fp_clean(Ty::F64, fop, &[a, b], mode);
    if cx.cfg.native_alu() {
        return r;
    }
    let eq = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Eq), &[a, b], mode);
    let merge = if max { IntOp::And } else { IntOp::Or };
    let a_lo = cx.emit(Ty::U32, Op::Extract { value: a, index: 0 });
    let a_hi = cx.emit(Ty::U32, Op::Extract { value: a, index: 1 });
    let b_lo = cx.emit(Ty::U32, Op::Extract { value: b, index: 0 });
    let b_hi = cx.emit(Ty::U32, Op::Extract { value: b, index: 1 });
    let m_lo = cx.int(Ty::U32, merge, &[a_lo, b_lo]);
    let m_hi = cx.int(Ty::U32, merge, &[a_hi, b_hi]);
    let signed = cx.emit(Ty::F64, Op::Compose(vec![m_lo, m_hi]));
    cx.select(Ty::F64, eq, signed, r)
}

pub(super) fn post_f64(cx: &mut LowerCtx<'_>, val: ValueId, mode: &FpMode) -> ValueId {
    let r = match mode.scale {
        Scale::One => val,
        s => {
            let bits = match s {
                Scale::Two => 2.0f64.to_bits(),
                Scale::Four => 4.0f64.to_bits(),
                _ => 0.5f64.to_bits(),
            };
            let k = cx.bits(Ty::F64, bits);
            let m64 = cx.canonical_mode(Precision::Double, *mode);
            cx.fp_clean(Ty::F64, FpOp::Mul, &[val, k], m64)
        }
    };
    if mode.clamp {
        cx.emit(Ty::F64, Op::Host(HostOp::Clamp01 { value: r, dx10: mode.dx10_clamp, flush_subnorm: false }))
    } else {
        r
    }
}

pub(super) fn emit_f64_abs_neg(cx: &mut LowerCtx<'_>, x: ValueId, abs: bool, neg: bool) -> ValueId {
    if !(abs || neg) {
        return x;
    }
    let lo = cx.emit(Ty::U32, Op::Extract { value: x, index: 0 });
    let mut hi = cx.emit(Ty::U32, Op::Extract { value: x, index: 1 });
    if abs {
        let mask = cx.bits(Ty::U32, 0x7fff_ffff);
        hi = cx.int(Ty::U32, IntOp::And, &[hi, mask]);
    }
    if neg {
        let sign = cx.bits(Ty::U32, 0x8000_0000);
        hi = cx.int(Ty::U32, IntOp::Xor, &[hi, sign]);
    }
    cx.emit(Ty::F64, Op::Compose(vec![lo, hi]))
}

pub(super) fn ftz16_u32(cx: &mut LowerCtx<'_>, bits_u32: ValueId) -> ValueId {
    let e = cx.bits(Ty::U32, 0x7c00);
    let s = cx.bits(Ty::U32, 0x8000);
    let zero = cx.bits(Ty::U32, 0);
    let exp = cx.int(Ty::U32, IntOp::And, &[bits_u32, e]);
    let den = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[exp, zero]);
    let sign = cx.int(Ty::U32, IntOp::And, &[bits_u32, s]);
    cx.select(Ty::U32, den, sign, bits_u32)
}

pub(super) fn ftz16_f16(cx: &mut LowerCtx<'_>, x: ValueId) -> ValueId {
    let b = cx.bitcast(Ty::U16, x);
    let e = cx.bits(Ty::U16, 0x7c00);
    let s = cx.bits(Ty::U16, 0x8000);
    let zero = cx.bits(Ty::U16, 0);
    let exp = cx.int(Ty::U16, IntOp::And, &[b, e]);
    let den = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[exp, zero]);
    let sign = cx.int(Ty::U16, IntOp::And, &[b, s]);
    let fl = cx.select(Ty::U16, den, sign, b);
    cx.bitcast(Ty::F16, fl)
}

pub(super) fn modifiers16_f16(cx: &mut LowerCtx<'_>, x: ValueId, abs: bool, neg: bool) -> ValueId {
    if !(abs || neg) {
        return x;
    }
    let mut b = cx.bitcast(Ty::U16, x);
    if abs {
        let mask = cx.bits(Ty::U16, 0x7fff);
        b = cx.int(Ty::U16, IntOp::And, &[b, mask]);
    }
    if neg {
        let sign = cx.bits(Ty::U16, 0x8000);
        b = cx.int(Ty::U16, IntOp::Xor, &[b, sign]);
    }
    cx.bitcast(Ty::F16, b)
}

fn half_sign_xor_src(host: &HostModule, v: &Value) -> Option<ValueId> {
    let Op::Int(IntOp::Xor, args) = &v.op else {
        return None;
    };
    let &[a, b] = args.as_slice() else {
        return None;
    };
    let is_mask = |id: ValueId| {
        host.module.values.get(id.index()).is_some_and(|k| {
            k.guard.is_none()
                && matches!(
                    (k.ty, &k.op),
                    (Ty::U16, Op::Bits(0x8000)) | (Ty::U32, Op::Bits(0x8000 | 0x8000_0000 | 0x8000_8000))
                )
        })
    };
    if is_mask(b) {
        Some(a)
    } else if is_mask(a) {
        Some(b)
    } else {
        None
    }
}

/// Whether the half `v` may be a float rounded to a half: a driver that sees a plain widening of it takes the float instead.
pub(in crate::v2::opt::post) fn comes_from_f32_narrow(host: &HostModule, v: ValueId) -> bool {
    const MAX_VALUES: usize = 32;
    let m = &host.module;
    let mut stack = vec![v];
    let mut seen = FxSet::default();
    seen.insert(v);
    while let Some(cur) = stack.pop() {
        let Some(val) = m.values.get(cur.index()) else {
            return true;
        };
        let mut over_budget = false;
        let mut push = |x: ValueId| {
            if seen.len() == MAX_VALUES {
                over_budget |= !seen.contains(&x);
            } else if seen.insert(x) {
                stack.push(x);
            }
        };
        match &val.op {
            Op::Cvt(CvtOp::Float, args, _) if val.ty == Ty::F16 => {
                if let Some(&src) = args.as_slice().first() {
                    match m.values[src.index()].ty {
                        Ty::F32 | Ty::F64 => return true,
                        Ty::F16 => push(src),
                        _ => {}
                    }
                }
            }
            Op::Cvt(CvtOp::PackRtz | CvtOp::FromInt { .. }, _, _) if matches!(val.ty, Ty::F16 | Ty::F16X2) => {
                return true;
            }
            Op::Fp(FpOp::FmaMix(sel), _, _) if sel.dst != MixDst::F32 => {
                return true;
            }
            // The emitter subtracts two vertices' halves as floats and rounds.
            Op::Input(Input::Attribute { interp: Interp::Param(0..=1), .. }) if val.ty == Ty::F16 => return true,
            Op::Host(HostOp::FpHelper { kind: FpHelperKind::F2H { .. }, .. }) => {
                return true;
            }
            // The emitter rounds a texel to its halves.
            Op::Loaded(from) if matches!(&m.values[from.0.index()].op, Op::Mem(a) if a.flags.d16 && matches!(a.op, MemOp::Image(_))) => {
                return true;
            }
            Op::Fp(FpOp::Min | FpOp::Max, args, _) if val.ty == Ty::F16 || val.ty == Ty::F16X2 => {
                for &src in args.as_slice() {
                    push(src);
                }
            }
            Op::Bitcast(src) => push(*src),
            Op::Int(IntOp::And | IntOp::Or | IntOp::Bfi, args) => {
                for &src in args.as_slice() {
                    push(src);
                }
            }
            Op::Int(IntOp::Shl | IntOp::Lshr, args) => push(args.as_slice()[0]),
            Op::Extract { value, index } => match m.values.get(value.index()) {
                Some(src) => match &src.op {
                    Op::Compose(parts) => {
                        if let Some(&p) = parts.get(usize::from(*index)) {
                            push(p);
                        }
                    }
                    _ => push(*value),
                },
                None => {}
            },
            Op::Compose(parts) => {
                for &p in parts {
                    push(p);
                }
            }
            Op::Select { yes, no, .. } => {
                push(*yes);
                push(*no);
            }
            Op::Phi(arms) => {
                for &(_, a) in arms {
                    push(a);
                }
            }
            Op::Host(hop) => match hop {
                HostOp::Clamp01 { value, .. }
                | HostOp::SubgroupBroadcast { value, .. }
                | HostOp::SubgroupBroadcastFirst { value }
                | HostOp::Shuffle { value, .. } => push(*value),
                HostOp::PairRead { lo, hi, .. } => {
                    push(*lo);
                    push(*hi);
                }
                _ => {}
            },
            Op::Lane(lop, args) => match (lop, args.as_slice()) {
                (LaneOp::ReadFirst | LaneOp::Read | LaneOp::Swizzle(..), [src, ..]) => push(*src),
                (LaneOp::Bpermute, [_, src, ..]) => push(*src),
                (LaneOp::Dpp { .. }, [src, old, ..]) => {
                    push(*src);
                    push(*old);
                }
                _ => {}
            },
            _ => {
                if let Some(src) = half_sign_xor_src(host, val) {
                    push(src);
                }
            }
        }
        if over_budget {
            return true;
        }
    }
    false
}

pub(super) fn widen_f16_to_f32(cx: &mut LowerCtx<'_>, x: ValueId) -> ValueId {
    let r = if !cx.cfg.native_half {
        let h_u32 = cx.bits32(x).expect("f16 is 32-bit scalar");
        half_bits::emit_h2f_bits(cx, h_u32)
    } else if cx.cfg.relaxed() && comes_from_f32_narrow(cx.host, x) {
        // Anti-fold bitwise widening prevents NVVM from collapsing fpext(fptrunc(x)) -> x.
        cx.emit(Ty::F32, Op::Host(HostOp::FpHelper { kind: FpHelperKind::HalfBitsToF32, args: Args::new(&[x]) }))
    } else {
        let m32 = cx.canonical_mode_default(Precision::Single);
        cx.cvt_clean(Ty::F32, CvtOp::Float, &[x], m32)
    };
    cx.mark_flushed(r);
    r
}

pub(super) fn narrow_f32_to_f16(cx: &mut LowerCtx<'_>, v: ValueId, mode: &FpMode) -> Result<ValueId, V2Error> {
    let rtz = match mode.rounding {
        Rounding::NearestEven => false,
        Rounding::Zero => true,
        _ => return Err(refuse(Phase::Wave, "directed float-to-half rounding")),
    };
    let native_half = cx.cfg.native_half;
    let native_alu = cx.cfg.native_alu();
    let radv_exact = cx.cfg.radv_exact();
    let m16 = cx.canonical_mode(Precision::Half, *mode);
    if native_half && !rtz && (native_alu || (radv_exact && !mode.flush_output && mode.scale == Scale::One)) {
        let r = cx.cvt_clean(Ty::F16, CvtOp::Float, &[v], m16);
        return Ok(post_native16(cx, r, Ty::F16, mode.scale, mode.clamp, mode.dx10_clamp));
    }
    if native_half && !rtz && !mode.flush_output && mode.scale == Scale::One && !mode.clamp && !native_alu {
        let m32 = cx.canonical_mode(Precision::Single, *mode);
        let is_nan = fp32::is_nan_f32(cx, v, m32);
        let nan_val = half_bits::emit_f2h_nan_only(cx, v)?;
        let cvt_val = cx.cvt_clean(Ty::F16, CvtOp::Float, &[v], m16);
        return Ok(cx.select(Ty::F16, is_nan, nan_val, cvt_val));
    }
    if rtz && native_half && native_alu && mode.scale == Scale::One && !mode.clamp {
        return Ok(half_bits::emit_f2h_rtz_native_f16(cx, v));
    }
    let h_u32 = if rtz { half_bits::emit_f2h_rtz(cx, v)? } else { half_bits::emit_f2h_rne(cx, v) };
    let h_u32 = half_bits::post16_u32(cx, h_u32, mode);
    cx.from_bits32(h_u32, Ty::F16)
}

pub(super) fn post16_f16(cx: &mut LowerCtx<'_>, h: ValueId, mode: &FpMode) -> ValueId {
    let flush = mode.flush_output && !cx.cfg.relaxed();
    if !flush && mode.scale == Scale::One && !mode.clamp {
        return h;
    }
    let u = cx.bits32(h).expect("f16 is 32-bit scalar");
    let out = half_bits::post16_u32(cx, u, mode);
    cx.from_bits32(out, Ty::F16).expect("f16 is 32-bit scalar")
}

fn is_nan_bits16(cx: &mut LowerCtx<'_>, b: ValueId) -> ValueId {
    let abs_m = cx.bits(Ty::U16, 0x7fff);
    let inf = cx.bits(Ty::U16, 0x7c00);
    let a = cx.int(Ty::U16, IntOp::And, &[b, abs_m]);
    cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Gt, signed: false }, &[a, inf])
}

pub(super) fn post_native16(
    cx: &mut LowerCtx<'_>,
    val: ValueId,
    ty: Ty,
    scale: Scale,
    clamp: bool,
    dx10: bool,
) -> ValueId {
    let r = match scale {
        Scale::One => val,
        s => {
            let bits = match s {
                Scale::Two => 0x4000u64,
                Scale::Four => 0x4400u64,
                _ => 0x3800u64,
            };
            let (prec, k) = if ty == Ty::F16 {
                (Precision::Half, cx.bits(Ty::F16, bits))
            } else {
                (Precision::PackedHalf, cx.bits(Ty::F16X2, bits | (bits << 16)))
            };
            let m = cx.canonical_mode_default(prec);
            cx.fp_clean(ty, FpOp::Mul, &[val, k], m)
        }
    };
    if clamp {
        cx.emit(ty, Op::Host(HostOp::Clamp01 { value: r, dx10, flush_subnorm: false }))
    } else {
        r
    }
}
