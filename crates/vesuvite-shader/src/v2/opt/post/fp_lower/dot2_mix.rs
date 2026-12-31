use super::flush::{self, ContractSite};
use super::{LowerCtx, fp16_64, fp32, half_bits};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::ir::{CmpOp, CvtOp, FpMode, FpOp, IntOp, MixDst, MixSel, MixSrc, Op, Precision, Ty, ValueId};

const ABS_MASK: u32 = 0x7fff_ffff;
const EXP_MASK: u32 = 0x7f80_0000;
const QUIET_BIT: u32 = 0x0040_0000;
const SIGN_BIT: u32 = 0x8000_0000;
const GFX10_INDEF_NAN: u32 = 0xffc0_0000;

fn two_sum_err(cx: &mut LowerCtx<'_>, s: ValueId, a: ValueId, b: ValueId, m32: FpMode) -> ValueId {
    let bb = cx.fp_clean(Ty::F32, FpOp::Sub, &[s, a], m32);
    let ab = cx.fp_clean(Ty::F32, FpOp::Sub, &[s, bb], m32);
    let ea = cx.fp_clean(Ty::F32, FpOp::Sub, &[a, ab], m32);
    let eb = cx.fp_clean(Ty::F32, FpOp::Sub, &[b, bb], m32);
    cx.fp_clean(Ty::F32, FpOp::Add, &[ea, eb], m32)
}

fn round_to_odd(cx: &mut LowerCtx<'_>, s: ValueId, e: ValueId, m32: FpMode) -> ValueId {
    let bits = cx.bitcast(Ty::U32, s);
    let one = cx.bits(Ty::U32, 1);
    let zero_u = cx.bits(Ty::U32, 0);
    let lsb = cx.int(Ty::U32, IntOp::And, &[bits, one]);
    let even = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[lsb, zero_u]);
    let z = cx.bits(Ty::F32, 0);
    let inexact = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Lg), &[e, z], m32);
    let need = cx.bool_and(even, inexact);
    let epos = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Gt), &[e, z], m32);
    let spos = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Gt), &[s, z], m32);
    let not_spos = cx.bool_not(spos);
    let away = cx.select(Ty::BOOL, epos, spos, not_spos);
    let up = cx.int(Ty::U32, IntOp::Add, &[bits, one]);
    let dn = cx.int(Ty::U32, IntOp::Sub, &[bits, one]);
    let adj = cx.select(Ty::U32, away, up, dn);
    let r = cx.select(Ty::U32, need, adj, bits);
    cx.bitcast(Ty::F32, r)
}

fn fma_odd32(cx: &mut LowerCtx<'_>, a: ValueId, b: ValueId, c: ValueId, m32: FpMode) -> ValueId {
    let z = cx.bits(Ty::F32, 0);
    let u1 = cx.fp_clean(Ty::F32, FpOp::Mul, &[a, b], m32);
    let r1 = cx.fp_clean(Ty::F32, FpOp::Fma, &[a, b, c], m32);
    let nu1 = cx.emit_f32_abs_neg(u1, false, true);
    let u2 = cx.fp_clean(Ty::F32, FpOp::Fma, &[a, b, nu1], m32);
    let alpha1 = cx.fp_clean(Ty::F32, FpOp::Add, &[c, u2], m32);
    let z1 = two_sum_err(cx, alpha1, c, u2, m32);
    let beta1 = cx.fp_clean(Ty::F32, FpOp::Add, &[u1, alpha1], m32);
    let beta2 = two_sum_err(cx, beta1, u1, alpha1, m32);
    let d = cx.fp_clean(Ty::F32, FpOp::Sub, &[beta1, r1], m32);
    let gamma = cx.fp_clean(Ty::F32, FpOp::Add, &[d, beta2], m32);
    let rem = cx.fp_clean(Ty::F32, FpOp::Add, &[gamma, z1], m32);
    let mag = cx.emit_f32_abs_neg(u1, true, false);
    let tiny = cx.bits(Ty::F32, u64::from((127u32 - 60) << 23));
    let small = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Lt), &[mag, tiny], m32);
    let az = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Eq), &[a, z], m32);
    let bz = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Eq), &[b, z], m32);
    let ab_zero = cx.bool_or(az, bz);
    let ub = cx.bitcast(Ty::U32, u1);
    let sm = cx.bits(Ty::U32, u64::from(SIGN_BIT));
    let sign = cx.int(Ty::U32, IntOp::And, &[ub, sm]);
    let tb = cx.bits(Ty::U32, u64::from((127u32 - 60) << 23));
    let proxy = cx.int(Ty::U32, IntOp::Or, &[sign, tb]);
    let proxy = cx.bitcast(Ty::F32, proxy);
    let proxy = cx.select(Ty::F32, ab_zero, u1, proxy);
    let ps = cx.fp_clean(Ty::F32, FpOp::Add, &[proxy, c], m32);
    let pe = two_sum_err(cx, ps, proxy, c, m32);
    let cmag = cx.emit_f32_abs_neg(c, true, false);
    let floor = cx.bits(Ty::F32, u64::from((127u32 - 58) << 23));
    let big_c = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Ge), &[cmag, floor], m32);
    let proxied = cx.bool_and(small, big_c);
    let s = cx.select(Ty::F32, proxied, ps, r1);
    let e = cx.select(Ty::F32, small, z, rem);
    let e = cx.select(Ty::F32, proxied, pe, e);
    round_to_odd(cx, s, e, m32)
}

fn f16x2_abs_neg_u32(cx: &mut LowerCtx<'_>, x: ValueId, abs: bool, neg_lo: bool, neg_hi: bool) -> ValueId {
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
    b
}

fn widen_dot2_pair(
    cx: &mut LowerCtx<'_>,
    orig: ValueId,
    abs: bool,
    neg_lo: bool,
    neg_hi: bool,
    flush_half: bool,
) -> [ValueId; 2] {
    if cx.cfg.native_half && cx.cfg.relaxed() && !fp16_64::comes_from_f32_narrow(cx.host, orig) {
        let pair = fp16_64::modifiers16x2(cx, orig, abs, neg_lo, neg_hi);
        let m32 = cx.canonical_mode_default(Precision::Single);
        return [0u8, 1u8].map(|idx| {
            let lane = cx.emit(Ty::F16, Op::Extract { value: pair, index: idx });
            let lane = if flush_half { fp16_64::ftz16_f16(cx, lane) } else { lane };
            let f = cx.cvt_clean(Ty::F32, CvtOp::Float, &[lane], m32);
            cx.mark_flushed(f);
            f
        });
    }
    let u32_modded = f16x2_abs_neg_u32(cx, orig, abs, neg_lo, neg_hi);
    let mask16 = cx.bits(Ty::U32, 0xffff);
    let k16 = cx.bits(Ty::U32, 16);
    let lo = cx.int(Ty::U32, IntOp::And, &[u32_modded, mask16]);
    let hi = cx.int(Ty::U32, IntOp::Lshr, &[u32_modded, k16]);
    [lo, hi].map(|lane| {
        let lane = if flush_half { fp16_64::ftz16_u32(cx, lane) } else { lane };
        half_bits::widen_rounded(cx, lane)
    })
}

pub(super) fn lower_dot2(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    args: &[ValueId],
    mode: FpMode,
    flush_half: bool,
    out: Ty,
) -> Result<ValueId, V2Error> {
    if mode.legacy || args.len() != 3 || out != Ty::F32 {
        return Err(refuse(Phase::Wave, "dot2 shape"));
    }
    if cx.ty(args[0]) != Ty::F16X2 || cx.ty(args[1]) != Ty::F16X2 {
        return Err(refuse(Phase::Wave, "dot2 source is not a half pair"));
    }
    if cx.ty(args[2]) != Ty::F32 {
        return Err(refuse(Phase::Wave, "dot2 accumulator is not f32"));
    }
    let [a0, a1] = widen_dot2_pair(cx, args[0], mode.absolute[0], mode.negate[0], mode.negate_hi[0], flush_half);
    let [b0, b1] = widen_dot2_pair(cx, args[1], mode.absolute[1], mode.negate[1], mode.negate_hi[1], flush_half);
    let h = [a0, a1, b0, b1];
    let acc = cx.emit_f32_abs_neg(args[2], mode.absolute[2], mode.negate[2]);
    let site = flush::host_fp_site_exact(cx.cfg.entry_mode, cx.cfg.relaxed(), &mode, true, cx.subnormal_observed(id));
    let acc = if site.flush_in && !cx.is_known_flushed(args[2]) {
        if cx.cfg.relaxed() && (mode.absolute[2] || cx.nv.is_zero_sign_unobserved(id)) {
            cx.emit_ftz32_pos0(acc)
        } else {
            cx.emit_ftz32(acc)
        }
    } else {
        acc
    };
    let m32 = cx.canonical_mode(Precision::Single, mode);
    let r = if cx.cfg.relaxed() {
        let t0 = cx.fp_clean(Ty::F32, FpOp::Fma, &[h[1], h[3], acc], m32);
        cx.fp_clean(Ty::F32, FpOp::Fma, &[h[0], h[2], t0], m32)
    } else {
        let p0 = cx.fp_clean(Ty::F32, FpOp::Mul, &[h[0], h[2]], m32);
        let p1 = cx.fp_clean(Ty::F32, FpOp::Mul, &[h[1], h[3]], m32);
        let s = cx.fp_clean(Ty::F32, FpOp::Add, &[p0, p1], m32);
        let e1 = two_sum_err(cx, s, p0, p1, m32);
        let t = cx.fp_clean(Ty::F32, FpOp::Add, &[s, acc], m32);
        let e2 = two_sum_err(cx, t, s, acc, m32);
        let v = cx.fp_clean(Ty::F32, FpOp::Add, &[e1, e2], m32);
        let ev = two_sum_err(cx, v, e1, e2, m32);
        let vo = round_to_odd(cx, v, ev, m32);
        let r0 = cx.fp_clean(Ty::F32, FpOp::Add, &[t, vo], m32);
        let z = cx.bits(Ty::F32, 0);
        let exact = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Eq), &[vo, z], m32);
        let t_bits = cx.bitcast(Ty::U32, t);
        let abs_m = cx.bits(Ty::U32, u64::from(ABS_MASK));
        let inf = cx.bits(Ty::U32, u64::from(EXP_MASK));
        let t_mag = cx.int(Ty::U32, IntOp::And, &[t_bits, abs_m]);
        let special = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Ge, signed: false }, &[t_mag, inf]);
        let keep = cx.bool_or(exact, special);
        cx.select(Ty::F32, keep, t, r0)
    };
    Ok(fp32::post32(
        cx,
        id,
        r,
        &mode,
        ContractSite { explicit_in: false, explicit_out: site.flush_out },
        cx.cfg.native_alu() && mode.flush_output,
    ))
}

pub(super) fn lower_fma_mix(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    args: &[ValueId],
    mode: FpMode,
    sel: MixSel,
    out: Ty,
) -> Result<ValueId, V2Error> {
    if args.len() != 3 {
        return Err(refuse(Phase::Wave, "fma_mix arity"));
    }
    let mut mod_args = [ValueId(0); 3];
    for (i, &arg) in args.iter().enumerate() {
        let b = cx.bits32(arg)?;
        let sign = if sel.src[i] == MixSrc::Lo16 { 15 } else { 31 };
        mod_args[i] = cx.emit_sign_bit_mods_u32(b, sign, mode.absolute[i], mode.negate[i]);
    }
    let site = flush::host_fp_site_exact(
        cx.cfg.entry_mode,
        cx.cfg.relaxed(),
        &mode,
        sel.dst == MixDst::F32,
        cx.subnormal_observed(id),
    );
    let mut wide = [ValueId(0); 3];
    for i in 0..3 {
        wide[i] = match sel.src[i] {
            MixSrc::F32 => {
                let f = cx.bitcast(Ty::F32, mod_args[i]);
                if site.flush_in && !cx.is_known_flushed(args[i]) {
                    if cx.cfg.relaxed() && (mode.absolute[i] || cx.nv.is_zero_sign_unobserved(id)) {
                        cx.emit_ftz32_pos0(f)
                    } else {
                        cx.emit_ftz32(f)
                    }
                } else {
                    f
                }
            }
            MixSrc::Lo16 | MixSrc::Hi16 => {
                if cx.cfg.native_half
                    && cx.cfg.relaxed()
                    && !fp16_64::comes_from_f32_narrow(cx.host, args[i])
                {
                    let pair = cx.bitcast(Ty::F16X2, mod_args[i]);
                    let idx = u8::from(sel.src[i] == MixSrc::Hi16);
                    let lane = cx.emit(Ty::F16, Op::Extract { value: pair, index: idx });
                    let lane = if sel.flush_half { fp16_64::ftz16_f16(cx, lane) } else { lane };
                    let m32 = cx.canonical_mode_default(Precision::Single);
                    let f = cx.cvt_clean(Ty::F32, CvtOp::Float, &[lane], m32);
                    cx.mark_flushed(f);
                    f
                } else {
                    let mut h = mod_args[i];
                    if sel.src[i] == MixSrc::Hi16 {
                        let k16 = cx.bits(Ty::U32, 16);
                        h = cx.int(Ty::U32, IntOp::Lshr, &[h, k16]);
                    }
                    let mask = cx.bits(Ty::U32, 0xffff);
                    h = cx.int(Ty::U32, IntOp::And, &[h, mask]);
                    if sel.flush_half {
                        h = fp16_64::ftz16_u32(cx, h);
                    }
                    // Bitwise half widening prevents NVVM from folding fpext(fptrunc(x)) -> x.
                    half_bits::widen_rounded(cx, h)
                }
            }
        };
    }
    let m32 = cx.canonical_mode(Precision::Single, mode);
    let relaxed = cx.cfg.relaxed();
    let r = if sel.dst == MixDst::F32 || relaxed {
        cx.fp_clean(Ty::F32, FpOp::Fma, &wide, m32)
    } else {
        fma_odd32(cx, wide[0], wide[1], wide[2], m32)
    };
    if relaxed && sel.dst != MixDst::F32 {
        if cx.cfg.native_half {
            let m16 = cx.canonical_mode(Precision::Half, mode);
            let h = cx.cvt_clean(Ty::F16, CvtOp::Float, &[r], m16);
            let h = fp16_64::post_native16(cx, h, Ty::F16, site.scale, site.clamp, site.dx10);
            return if out == Ty::F16 {
                Ok(h)
            } else {
                let b = cx.bits32(h)?;
                cx.from_bits32(b, out)
            };
        }
        let h_u32 = half_bits::emit_f2h_rne(cx, r);
        let h_u32 = half_bits::post16_u32(cx, h_u32, &mode);
        return cx.from_bits32(h_u32, out);
    }
    if relaxed {
        let r = fp32::post32(
            cx,
            id,
            r,
            &mode,
            ContractSite { explicit_in: false, explicit_out: site.flush_out },
            cx.cfg.native_alu() && mode.flush_output,
        );
        return if out == Ty::F32 {
            Ok(r)
        } else {
            let b = cx.bitcast(Ty::U32, r);
            cx.from_bits32(b, out)
        };
    }
    let rb = cx.bitcast(Ty::U32, r);
    let generated = fp32::is_nan_bits32(cx, rb);
    let indef = cx.bits(Ty::U32, u64::from(GFX10_INDEF_NAN));
    let mut rb = cx.select(Ty::U32, generated, indef, rb);
    let quiet = cx.bits(Ty::U32, u64::from(QUIET_BIT));
    for &v in wide.iter().rev() {
        let vb = cx.bitcast(Ty::U32, v);
        let nan = fp32::is_nan_bits32(cx, vb);
        let q = cx.int(Ty::U32, IntOp::Or, &[vb, quiet]);
        rb = cx.select(Ty::U32, nan, q, rb);
    }
    let r = cx.bitcast(Ty::F32, rb);
    if sel.dst == MixDst::F32 {
        let r = fp32::post32(
            cx,
            id,
            r,
            &mode,
            ContractSite { explicit_in: false, explicit_out: site.flush_out },
            false,
        );
        return if out == Ty::F32 {
            Ok(r)
        } else {
            let b = cx.bitcast(Ty::U32, r);
            cx.from_bits32(b, out)
        };
    }
    let h_u32 = half_bits::emit_f2h_rne(cx, r);
    let h_u32 = half_bits::post16_u32(cx, h_u32, &mode);
    cx.from_bits32(h_u32, out)
}
