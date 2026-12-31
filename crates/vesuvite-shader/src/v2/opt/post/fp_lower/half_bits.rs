use super::{LowerCtx, fp16_64};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::ir::{Args, CmpOp, CvtOp, FpHelperKind, FpMode, FpOp, HostOp, IntOp, Op, Precision, Scale, Ty, ValueId};

const F16_MIN_NORMAL_F32_EXP: u32 = 127 - 14;

fn umin_u32(cx: &mut LowerCtx<'_>, a: ValueId, b: ValueId) -> ValueId {
    let lt = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Lt, signed: false }, &[a, b]);
    cx.select(Ty::U32, lt, a, b)
}

fn umax_u32(cx: &mut LowerCtx<'_>, a: ValueId, b: ValueId) -> ValueId {
    let gt = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Gt, signed: false }, &[a, b]);
    cx.select(Ty::U32, gt, a, b)
}

pub(super) fn h2f_bits_const(h: u32) -> u32 {
    let sign = (h & 0x8000) << 16;
    let e = (h >> 10) & 0x1f;
    let m = h & 0x03ff;
    if e == 0 {
        if m == 0 {
            sign
        } else {
            sign | ((m as f32) * f32::from_bits((127 - 24) << 23)).to_bits()
        }
    } else if e == 0x1f {
        sign | 0x7f80_0000 | (m << 13)
    } else {
        sign | ((e + 112) << 23) | (m << 13)
    }
}

pub(super) fn emit_h2f_bits(cx: &mut LowerCtx<'_>, h_u32: ValueId) -> ValueId {
    if let Some(h) = cx.const_u32(h_u32) {
        let f = cx.bits(Ty::F32, u64::from(h2f_bits_const(h)));
        cx.mark_flushed(f);
        return f;
    }
    let k8000 = cx.bits(Ty::U32, 0x8000);
    let k16 = cx.bits(Ty::U32, 16);
    let k10 = cx.bits(Ty::U32, 10);
    let k1f = cx.bits(Ty::U32, 0x1f);
    let k3ff = cx.bits(Ty::U32, 0x3ff);
    let k112 = cx.bits(Ty::U32, 112);
    let k23 = cx.bits(Ty::U32, 23);
    let k13 = cx.bits(Ty::U32, 13);
    let zero = cx.bits(Ty::U32, 0);
    let inf = cx.bits(Ty::U32, 0xff);
    let sign = cx.int(Ty::U32, IntOp::And, &[h_u32, k8000]);
    let sign = cx.int(Ty::U32, IntOp::Shl, &[sign, k16]);
    let e = cx.int(Ty::U32, IntOp::Lshr, &[h_u32, k10]);
    let e = cx.int(Ty::U32, IntOp::And, &[e, k1f]);
    let m = cx.int(Ty::U32, IntOp::And, &[h_u32, k3ff]);
    let special = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[e, k1f]);
    let eb = cx.int(Ty::U32, IntOp::Add, &[e, k112]);
    let eb = cx.select(Ty::U32, special, inf, eb);
    let eb = cx.int(Ty::U32, IntOp::Shl, &[eb, k23]);
    let mb = cx.int(Ty::U32, IntOp::Shl, &[m, k13]);
    let n = cx.int(Ty::U32, IntOp::Or, &[sign, eb]);
    let n = cx.int(Ty::U32, IntOp::Or, &[n, mb]);
    let m32 = cx.canonical_mode_default(Precision::Single);
    let mf = cx.cvt_clean(Ty::F32, CvtOp::FromInt { signed: false }, &[m], m32);
    // f16 subnormal mantissas scaled by 2^-24 are always normal in f32 (FTZ-safe).
    let scale = cx.bits(Ty::F32, u64::from((127u32 - 24) << 23));
    let den = cx.fp_clean(Ty::F32, FpOp::Mul, &[mf, scale], m32);
    let db = cx.bitcast(Ty::U32, den);
    let db = cx.int(Ty::U32, IntOp::Or, &[db, sign]);
    let small = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[e, zero]);
    let r = cx.select(Ty::U32, small, db, n);
    let f = cx.bitcast(Ty::F32, r);
    cx.mark_flushed(f);
    f
}

/// [`emit_h2f_bits`] of a half made from a float; as one operation where [`half_unpack`](super::super::half_unpack) may find a shorter form.
pub(super) fn widen_rounded(cx: &mut LowerCtx<'_>, h_u32: ValueId) -> ValueId {
    if !cx.cfg.half_rounding || cx.const_u32(h_u32).is_some() {
        return emit_h2f_bits(cx, h_u32);
    }
    let f = cx.emit(Ty::F32, Op::Host(HostOp::FpHelper { kind: FpHelperKind::HalfBitsToF32, args: Args::new(&[h_u32]) }));
    cx.mark_flushed(f);
    f
}

pub(super) fn f2h_rne_const(b: u32) -> u32 {
    let sign = (b >> 16) & 0x8000;
    let e = (b >> 23) & 0xff;
    let m = b & 0x007f_ffff;
    let mant = m >> 13;
    if e == 255 {
        return sign | if m != 0 { mant | 0x7e00 } else { 0x7c00 };
    }
    if e >= 143 {
        return sign | 0x7c00;
    }
    if e < F16_MIN_NORMAL_F32_EXP {
        if e < 102 {
            return sign;
        }
        let sig = m | 0x0080_0000;
        let sh = 126 - e;
        let dm = sig >> sh;
        let half_bit = 1u32 << (sh - 1);
        let low_mask = (1u32 << sh) - 1;
        let drem = sig & low_mask;
        let d_up = u32::from(drem > half_bit || (drem == half_bit && (dm & 1) != 0));
        return sign | (dm + d_up);
    }
    let rem = m & 0x1fff;
    let up = u32::from(rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0));
    (sign | ((e - 112) << 10) | mant) + up
}

pub(super) fn emit_f2h_rne(cx: &mut LowerCtx<'_>, x_f32: ValueId) -> ValueId {
    if let Some(b) = cx.const_u32(x_f32) {
        return cx.bits(Ty::U32, u64::from(f2h_rne_const(b)));
    }
    let b = cx.bitcast(Ty::U32, x_f32);
    let k16 = cx.bits(Ty::U32, 16);
    let k8000 = cx.bits(Ty::U32, 0x8000);
    let k23 = cx.bits(Ty::U32, 23);
    let ff = cx.bits(Ty::U32, 0xff);
    let m23 = cx.bits(Ty::U32, 0x007f_ffff);
    let k13 = cx.bits(Ty::U32, 13);
    let zero = cx.bits(Ty::U32, 0);
    let one = cx.bits(Ty::U32, 1);
    let ucmp = |c: &mut LowerCtx<'_>, op: CmpOp, lhs: ValueId, rhs: ValueId| {
        c.int(Ty::BOOL, IntOp::Cmp { op, signed: false }, &[lhs, rhs])
    };
    let sign = cx.int(Ty::U32, IntOp::Lshr, &[b, k16]);
    let sign = cx.int(Ty::U32, IntOp::And, &[sign, k8000]);
    let e = cx.int(Ty::U32, IntOp::Lshr, &[b, k23]);
    let e = cx.int(Ty::U32, IntOp::And, &[e, ff]);
    let m = cx.int(Ty::U32, IntOp::And, &[b, m23]);
    let k112 = cx.bits(Ty::U32, 112);
    let k10 = cx.bits(Ty::U32, 10);
    let rem_m = cx.bits(Ty::U32, 0x1fff);
    let half = cx.bits(Ty::U32, 0x1000);
    let mant = cx.int(Ty::U32, IntOp::Lshr, &[m, k13]);
    let rem = cx.int(Ty::U32, IntOp::And, &[m, rem_m]);
    let eb = cx.int(Ty::U32, IntOp::Sub, &[e, k112]);
    let eb = cx.int(Ty::U32, IntOp::Shl, &[eb, k10]);
    let base = cx.int(Ty::U32, IntOp::Or, &[sign, eb]);
    let base = cx.int(Ty::U32, IntOp::Or, &[base, mant]);
    let gt = ucmp(cx, CmpOp::Gt, rem, half);
    let tie = ucmp(cx, CmpOp::Eq, rem, half);
    let lsb = cx.int(Ty::U32, IntOp::And, &[mant, one]);
    let oddl = ucmp(cx, CmpOp::Lg, lsb, zero);
    let tie_up = cx.bool_and(tie, oddl);
    let round_up = cx.bool_or(gt, tie_up);
    let upv = cx.select(Ty::U32, round_up, one, zero);
    let normal = cx.int(Ty::U32, IntOp::Add, &[base, upv]);
    let k143 = cx.bits(Ty::U32, 143);
    let big = ucmp(cx, CmpOp::Ge, e, k143);
    let k7c00 = cx.bits(Ty::U32, 0x7c00);
    let inf = cx.int(Ty::U32, IntOp::Or, &[sign, k7c00]);
    let finite = cx.select(Ty::U32, big, inf, normal);
    // Pure-integer denormal RNE avoids host FTZ and host rounding mode dependence.
    let implicit = cx.bits(Ty::U32, 0x0080_0000);
    let sig = cx.int(Ty::U32, IntOp::Or, &[m, implicit]);
    let k126 = cx.bits(Ty::U32, 126);
    let k24 = cx.bits(Ty::U32, 24);
    let sh_raw = cx.int(Ty::U32, IntOp::Sub, &[k126, e]);
    let sh_hi = umin_u32(cx, sh_raw, k24);
    let sh = umax_u32(cx, sh_hi, one);
    let dm = cx.int(Ty::U32, IntOp::Lshr, &[sig, sh]);
    let sh_m1 = cx.int(Ty::U32, IntOp::Sub, &[sh, one]);
    let half_bit = cx.int(Ty::U32, IntOp::Shl, &[one, sh_m1]);
    let one_sh = cx.int(Ty::U32, IntOp::Shl, &[one, sh]);
    let low_mask = cx.int(Ty::U32, IntOp::Sub, &[one_sh, one]);
    let drem = cx.int(Ty::U32, IntOp::And, &[sig, low_mask]);
    let d_gt = ucmp(cx, CmpOp::Gt, drem, half_bit);
    let d_tie = ucmp(cx, CmpOp::Eq, drem, half_bit);
    let d_lsb = cx.int(Ty::U32, IntOp::And, &[dm, one]);
    let d_odd = ucmp(cx, CmpOp::Lg, d_lsb, zero);
    let d_tie_up = cx.bool_and(d_tie, d_odd);
    let d_round = cx.bool_or(d_gt, d_tie_up);
    let d_up = cx.select(Ty::U32, d_round, one, zero);
    let dm_sum = cx.int(Ty::U32, IntOp::Add, &[dm, d_up]);
    let k102 = cx.bits(Ty::U32, 102);
    let underflow = ucmp(cx, CmpOp::Lt, e, k102);
    let dm_r = cx.select(Ty::U32, underflow, zero, dm_sum);
    let denorm = cx.int(Ty::U32, IntOp::Or, &[sign, dm_r]);
    let k113 = cx.bits(Ty::U32, u64::from(F16_MIN_NORMAL_F32_EXP));
    let small = ucmp(cx, CmpOp::Lt, e, k113);
    let finite = cx.select(Ty::U32, small, denorm, finite);
    let k255 = cx.bits(Ty::U32, 255);
    let q = cx.bits(Ty::U32, 0x7e00);
    let nan = ucmp(cx, CmpOp::Lg, m, zero);
    let payload = cx.int(Ty::U32, IntOp::Or, &[mant, q]);
    let special = cx.select(Ty::U32, nan, payload, k7c00);
    let special = cx.int(Ty::U32, IntOp::Or, &[sign, special]);
    let is_special = ucmp(cx, CmpOp::Eq, e, k255);
    cx.select(Ty::U32, is_special, special, finite)
}

pub(super) fn emit_f2h_nan_only(cx: &mut LowerCtx<'_>, x_f32: ValueId) -> Result<ValueId, V2Error> {
    if let Some(b) = cx.const_u32(x_f32) {
        let h = ((b >> 16) & 0x8000) | ((b >> 13) & 0x03ff) | 0x7e00;
        return Ok(cx.bits(Ty::F16, u64::from(h)));
    }
    let b = cx.bitcast(Ty::U32, x_f32);
    let k16 = cx.bits(Ty::U32, 16);
    let k8000 = cx.bits(Ty::U32, 0x8000);
    let k13 = cx.bits(Ty::U32, 13);
    let k3ff = cx.bits(Ty::U32, 0x03ff);
    let k7e00 = cx.bits(Ty::U32, 0x7e00);
    let sign = cx.int(Ty::U32, IntOp::Lshr, &[b, k16]);
    let sign = cx.int(Ty::U32, IntOp::And, &[sign, k8000]);
    let mant = cx.int(Ty::U32, IntOp::Lshr, &[b, k13]);
    let mant = cx.int(Ty::U32, IntOp::And, &[mant, k3ff]);
    let sm = cx.int(Ty::U32, IntOp::Or, &[sign, mant]);
    let h = cx.int(Ty::U32, IntOp::Or, &[sm, k7e00]);
    cx.from_bits32(h, Ty::F16)
}

pub(super) fn f2h_rtz_const(b: u32) -> u32 {
    let a = b & 0x7fff_ffff;
    let sign = (b >> 16) & 0x8000;
    if a > 0x7f80_0000 {
        return sign | 0x7e00 | ((b >> 13) & 0x03ff);
    }
    if a == 0x7f80_0000 {
        return sign | 0x7c00;
    }
    if a < (F16_MIN_NORMAL_F32_EXP << 23) {
        let sig = (a & 0x007f_ffff) | 0x0080_0000;
        let e = a >> 23;
        let sh = 126u32.wrapping_sub(e).min(31);
        return sign | (sig >> sh);
    }
    let nrm = ((a - ((F16_MIN_NORMAL_F32_EXP - 1) << 23)) >> 13).min(0x7bff);
    sign | nrm
}

pub(super) fn emit_f2h_rtz_native_f16(cx: &mut LowerCtx<'_>, x_f32: ValueId) -> ValueId {
    if let Some(b) = cx.const_u32(x_f32) {
        return cx.bits(Ty::F16, u64::from(f2h_rtz_const(b)));
    }
    let b = cx.bitcast(Ty::U32, x_f32);
    let k23 = cx.bits(Ty::U32, 23);
    let ff = cx.bits(Ty::U32, 0xff);
    let e = cx.int(Ty::U32, IntOp::Lshr, &[b, k23]);
    let e = cx.int(Ty::U32, IntOp::And, &[e, ff]);
    let k126 = cx.bits(Ty::U32, 126);
    let k31 = cx.bits(Ty::U32, 31);
    let k13 = cx.bits(Ty::U32, 13);
    let sh = cx.int(Ty::U32, IntOp::Sub, &[k126, e]);
    let sh = cx.int(Ty::U32, IntOp::Min { signed: true }, &[sh, k31]);
    let sh = cx.int(Ty::U32, IntOp::Max { signed: true }, &[sh, k13]);
    let all1 = cx.bits(Ty::U32, u64::from(u32::MAX));
    let mask = cx.int(Ty::U32, IntOp::Shl, &[all1, sh]);
    let tb = cx.int(Ty::U32, IntOp::And, &[b, mask]);
    let tf = cx.bitcast(Ty::F32, tb);
    let m32 = cx.canonical_mode_default(Precision::Single);
    let lo = cx.bits(Ty::F32, u64::from((-65504.0f32).to_bits()));
    let hi = cx.bits(Ty::F32, u64::from(65504.0f32.to_bits()));
    let cf = cx.fp_clean(Ty::F32, FpOp::Max, &[tf, lo], m32);
    let cf = cx.fp_clean(Ty::F32, FpOp::Min, &[cf, hi], m32);
    let k255 = cx.bits(Ty::U32, 255);
    let sp = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[e, k255]);
    let vf = cx.select(Ty::F32, sp, x_f32, cf);
    let m16 = cx.canonical_mode_default(Precision::Half);
    cx.cvt_clean(Ty::F16, CvtOp::Float, &[vf], m16)
}

pub(super) fn emit_f2h_rtz(cx: &mut LowerCtx<'_>, x_f32: ValueId) -> Result<ValueId, V2Error> {
    if let Some(b) = cx.const_u32(x_f32) {
        return Ok(cx.bits(Ty::U32, u64::from(f2h_rtz_const(b))));
    }
    if cx.cfg.relaxed() && cx.cfg.native_half {
        let half = emit_f2h_rtz_native_f16(cx, x_f32);
        return cx.bits32(half);
    }
    let b = cx.bitcast(Ty::U32, x_f32);
    let abs_m = cx.bits(Ty::U32, 0x7fff_ffff);
    let k16 = cx.bits(Ty::U32, 16);
    let k8000 = cx.bits(Ty::U32, 0x8000);
    let k13 = cx.bits(Ty::U32, 13);
    let k23 = cx.bits(Ty::U32, 23);
    let a = cx.int(Ty::U32, IntOp::And, &[b, abs_m]);
    let sign = cx.int(Ty::U32, IntOp::Lshr, &[b, k16]);
    let sign = cx.int(Ty::U32, IntOp::And, &[sign, k8000]);
    let rebias = cx.bits(Ty::U32, u64::from((F16_MIN_NORMAL_F32_EXP - 1) << 23));
    let max_finite = cx.bits(Ty::U32, 0x7bff);
    let nrm = cx.int(Ty::U32, IntOp::Sub, &[a, rebias]);
    let nrm = cx.int(Ty::U32, IntOp::Lshr, &[nrm, k13]);
    let nrm = umin_u32(cx, nrm, max_finite);
    let m23 = cx.bits(Ty::U32, 0x007f_ffff);
    let implicit = cx.bits(Ty::U32, 0x0080_0000);
    let k126 = cx.bits(Ty::U32, 126);
    let k31 = cx.bits(Ty::U32, 31);
    let sig = cx.int(Ty::U32, IntOp::And, &[a, m23]);
    let sig = cx.int(Ty::U32, IntOp::Or, &[sig, implicit]);
    let e = cx.int(Ty::U32, IntOp::Lshr, &[a, k23]);
    let sh = cx.int(Ty::U32, IntOp::Sub, &[k126, e]);
    let sh = umin_u32(cx, sh, k31);
    let sub = cx.int(Ty::U32, IntOp::Lshr, &[sig, sh]);
    let min_normal = cx.bits(Ty::U32, u64::from(F16_MIN_NORMAL_F32_EXP << 23));
    let small = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Lt, signed: false }, &[a, min_normal]);
    let fin = cx.select(Ty::U32, small, sub, nrm);
    let inf_bits = cx.bits(Ty::U32, 0x7f80_0000);
    let k7c00 = cx.bits(Ty::U32, 0x7c00);
    let q = cx.bits(Ty::U32, 0x7e00);
    let k3ff = cx.bits(Ty::U32, 0x03ff);
    let is_inf = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[a, inf_bits]);
    let is_nan = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Gt, signed: false }, &[a, inf_bits]);
    let mant = cx.int(Ty::U32, IntOp::Lshr, &[b, k13]);
    let mant = cx.int(Ty::U32, IntOp::And, &[mant, k3ff]);
    let payload = cx.int(Ty::U32, IntOp::Or, &[mant, q]);
    let r = cx.select(Ty::U32, is_inf, k7c00, fin);
    let r = cx.select(Ty::U32, is_nan, payload, r);
    Ok(cx.int(Ty::U32, IntOp::Or, &[r, sign]))
}

pub(super) fn lower_class16(cx: &mut LowerCtx<'_>, args: &[ValueId], mode: &FpMode) -> Result<ValueId, V2Error> {
    if args.len() != 2 {
        return Err(refuse(Phase::Wave, "class16 arity"));
    }
    let raw = cx.bits32(args[0])?;
    let b16 = if let Some(w) = cx.const_u32(raw) {
        cx.bits(Ty::U32, u64::from(w & 0xffff))
    } else {
        let mask16 = cx.bits(Ty::U32, 0xffff);
        cx.int(Ty::U32, IntOp::And, &[raw, mask16])
    };
    let b16 = cx.emit_sign_bit_mods_u32(b16, 15, mode.absolute[0], mode.negate[0]);
    if let Some(mask) = cx.const_u32(args[1])
        && let Some(r) = class16_const(cx, b16, mask)
    {
        return Ok(r);
    }
    let class = emit_class16_bits(cx, b16);
    let mask = cx.bits32(args[1])?;
    let masked = cx.int(Ty::U32, IntOp::And, &[class, mask]);
    let zero = cx.bits(Ty::U32, 0);
    Ok(cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Lg, signed: false }, &[masked, zero]))
}

fn class16_const(cx: &mut LowerCtx<'_>, b16: ValueId, mask: u32) -> Option<ValueId> {
    let mag = |c: &mut LowerCtx<'_>| {
        let m = c.bits(Ty::U32, 0x7fff);
        c.int(Ty::U32, IntOp::And, &[b16, m])
    };
    let ucmp = |c: &mut LowerCtx<'_>, op: CmpOp, lhs: ValueId, rhs: ValueId| {
        c.int(Ty::BOOL, IntOp::Cmp { op, signed: false }, &[lhs, rhs])
    };
    let range = |c: &mut LowerCtx<'_>, x: ValueId, lo: u32, len: u32| {
        let klo = c.bits(Ty::U32, u64::from(lo));
        let klen = c.bits(Ty::U32, u64::from(len));
        let d = c.int(Ty::U32, IntOp::Sub, &[x, klo]);
        ucmp(c, CmpOp::Lt, d, klen)
    };
    Some(match mask & 0x3ff {
        0x000 => cx.bits(Ty::BOOL, 0),
        0x3ff => cx.bits(Ty::BOOL, 1),
        0x001 => {
            let a = mag(cx);
            range(cx, a, 0x7c01, 0x01ff)
        }
        0x002 => {
            let a = mag(cx);
            let qnan = cx.bits(Ty::U32, 0x7e00);
            ucmp(cx, CmpOp::Ge, a, qnan)
        }
        0x003 => {
            let a = mag(cx);
            let inf = cx.bits(Ty::U32, 0x7c00);
            ucmp(cx, CmpOp::Gt, a, inf)
        }
        0x3fc => {
            let a = mag(cx);
            let inf = cx.bits(Ty::U32, 0x7c00);
            ucmp(cx, CmpOp::Le, a, inf)
        }
        0x004 => {
            let ninf = cx.bits(Ty::U32, 0xfc00);
            ucmp(cx, CmpOp::Eq, b16, ninf)
        }
        0x200 => {
            let pinf = cx.bits(Ty::U32, 0x7c00);
            ucmp(cx, CmpOp::Eq, b16, pinf)
        }
        0x204 => {
            let a = mag(cx);
            let inf = cx.bits(Ty::U32, 0x7c00);
            ucmp(cx, CmpOp::Eq, a, inf)
        }
        0x1fb => {
            let a = mag(cx);
            let inf = cx.bits(Ty::U32, 0x7c00);
            ucmp(cx, CmpOp::Lg, a, inf)
        }
        0x207 => {
            let a = mag(cx);
            let inf = cx.bits(Ty::U32, 0x7c00);
            ucmp(cx, CmpOp::Ge, a, inf)
        }
        0x1f8 => {
            let a = mag(cx);
            let inf = cx.bits(Ty::U32, 0x7c00);
            ucmp(cx, CmpOp::Lt, a, inf)
        }
        0x020 => {
            let nz = cx.bits(Ty::U32, 0x8000);
            ucmp(cx, CmpOp::Eq, b16, nz)
        }
        0x040 => {
            let pz = cx.bits(Ty::U32, 0);
            ucmp(cx, CmpOp::Eq, b16, pz)
        }
        0x060 => {
            let a = mag(cx);
            let zero = cx.bits(Ty::U32, 0);
            ucmp(cx, CmpOp::Eq, a, zero)
        }
        0x39f => {
            let a = mag(cx);
            let zero = cx.bits(Ty::U32, 0);
            ucmp(cx, CmpOp::Lg, a, zero)
        }
        0x0f0 => {
            let a = mag(cx);
            let min_norm = cx.bits(Ty::U32, 0x0400);
            ucmp(cx, CmpOp::Lt, a, min_norm)
        }
        0x090 => {
            let a = mag(cx);
            range(cx, a, 1, 0x03ff)
        }
        0x108 => {
            let a = mag(cx);
            range(cx, a, 0x0400, 0x7800)
        }
        _ => return None,
    })
}

fn emit_class16_bits(cx: &mut LowerCtx<'_>, b: ValueId) -> ValueId {
    let k15 = cx.bits(Ty::U32, 15);
    let k10 = cx.bits(Ty::U32, 10);
    let k1f = cx.bits(Ty::U32, 0x1f);
    let k3ff = cx.bits(Ty::U32, 0x3ff);
    let k200 = cx.bits(Ty::U32, 0x200);
    let zero = cx.bits(Ty::U32, 0);
    let one = cx.bits(Ty::U32, 1);
    let ucmp = |c: &mut LowerCtx<'_>, op: CmpOp, lhs: ValueId, rhs: ValueId| {
        c.int(Ty::BOOL, IntOp::Cmp { op, signed: false }, &[lhs, rhs])
    };
    let sign = cx.int(Ty::U32, IntOp::Lshr, &[b, k15]);
    let sign = cx.int(Ty::U32, IntOp::And, &[sign, one]);
    let e = cx.int(Ty::U32, IntOp::Lshr, &[b, k10]);
    let e = cx.int(Ty::U32, IntOp::And, &[e, k1f]);
    let m = cx.int(Ty::U32, IntOp::And, &[b, k3ff]);
    let top = ucmp(cx, CmpOp::Eq, e, k1f);
    let low = ucmp(cx, CmpOp::Eq, e, zero);
    let mz = ucmp(cx, CmpOp::Eq, m, zero);
    let n2 = cx.bits(Ty::U32, 2);
    let n3 = cx.bits(Ty::U32, 3);
    let n4 = cx.bits(Ty::U32, 4);
    let n5 = cx.bits(Ty::U32, 5);
    let n = cx.select(Ty::U32, mz, n5, n4);
    let n = cx.select(Ty::U32, low, n, n3);
    let n = cx.select(Ty::U32, top, n2, n);
    let k11 = cx.bits(Ty::U32, 11);
    let pos = cx.int(Ty::U32, IntOp::Sub, &[k11, n]);
    let neg = ucmp(cx, CmpOp::Lg, sign, zero);
    let idx = cx.select(Ty::U32, neg, n, pos);
    let qb = cx.int(Ty::U32, IntOp::And, &[m, k200]);
    let qn = ucmp(cx, CmpOp::Lg, qb, zero);
    let nan_idx = cx.select(Ty::U32, qn, one, zero);
    let nmz = cx.bool_not(mz);
    let nan = cx.bool_and(top, nmz);
    let idx = cx.select(Ty::U32, nan, nan_idx, idx);
    cx.int(Ty::U32, IntOp::Shl, &[one, idx])
}

pub(super) fn post16_u32(cx: &mut LowerCtx<'_>, h_u32: ValueId, mode: &FpMode) -> ValueId {
    let relaxed = cx.cfg.relaxed();
    let flush = mode.flush_output && !relaxed;
    if !flush && mode.scale == Scale::One && !mode.clamp {
        return h_u32;
    }
    let mut h = if flush { fp16_64::ftz16_u32(cx, h_u32) } else { h_u32 };
    if mode.scale != Scale::One {
        let k_bits = match mode.scale {
            Scale::Two => 2.0f32.to_bits(),
            Scale::Four => 4.0f32.to_bits(),
            _ => 0.5f32.to_bits(),
        };
        let k = cx.bits(Ty::F32, u64::from(k_bits));
        let x = emit_h2f_bits(cx, h);
        let m32 = cx.canonical_mode(Precision::Single, *mode);
        let y = cx.fp_clean(Ty::F32, FpOp::Mul, &[x, k], m32);
        let s = if cx.cfg.native_half && relaxed {
            let m16 = cx.canonical_mode(Precision::Half, *mode);
            let hf = cx.cvt_clean(Ty::F16, CvtOp::Float, &[y], m16);
            cx.bits32(hf).expect("f16 is 32-bit scalar")
        } else {
            emit_f2h_rne(cx, y)
        };
        h = if relaxed {
            s
        } else {
            let nan = is_nan_bits16_u32(cx, h);
            let s = cx.select(Ty::U32, nan, h, s);
            omod_unsign_zero16_u32(cx, h, s)
        };
    }
    if flush {
        h = fp16_64::ftz16_u32(cx, h);
    }
    if mode.clamp {
        if cx.cfg.native_half && relaxed {
            let hf = cx.from_bits32(h, Ty::F16).expect("f16 is 32-bit scalar");
            let c = cx.emit(Ty::F16, Op::Host(HostOp::Clamp01 { value: hf, dx10: mode.dx10_clamp, flush_subnorm: false }));
            h = cx.bits32(c).expect("f16 is 32-bit scalar");
        } else {
            let x = emit_h2f_bits(cx, h);
            let c = cx.emit(
                Ty::F32,
                Op::Host(HostOp::Clamp01 { value: x, dx10: mode.dx10_clamp, flush_subnorm: false }),
            );
            h = emit_f2h_rne(cx, c);
        }
    }
    h
}

fn is_nan_bits16_u32(cx: &mut LowerCtx<'_>, b: ValueId) -> ValueId {
    let abs_m = cx.bits(Ty::U32, 0x7fff);
    let inf = cx.bits(Ty::U32, 0x7c00);
    let a = cx.int(Ty::U32, IntOp::And, &[b, abs_m]);
    cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Gt, signed: false }, &[a, inf])
}

fn omod_unsign_zero16_u32(cx: &mut LowerCtx<'_>, src: ValueId, scaled: ValueId) -> ValueId {
    let nz = cx.bits(Ty::U32, 0x8000);
    let zero = cx.bits(Ty::U32, 0);
    let was = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[src, nz]);
    cx.select(Ty::U32, was, zero, scaled)
}
