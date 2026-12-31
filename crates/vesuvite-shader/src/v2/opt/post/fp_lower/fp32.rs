use super::LowerCtx;
use super::flush::{self, ContractSite, FlushIn};
use crate::v2::contracts::{Phase, RELEASED, V2Error, refuse};
use crate::v2::ir::{Args, CmpOp, FpHelperKind, FpMode, FpOp, HostOp, IntOp, Op, Precision, Scale, Ty, ValueId};

const EXP_MASK: u32 = 0x7f80_0000;
const QUIET_BIT: u32 = 0x0040_0000;
const ABS_MASK: u32 = 0x7fff_ffff;
const SIGN_BIT: u32 = 0x8000_0000;
const GFX10_INDEF_NAN: u32 = 0xffc0_0000;

pub(super) fn lower_fp32(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    fop: FpOp,
    args: &[ValueId],
    mode: FpMode,
    out: Ty,
) -> Result<ValueId, V2Error> {
    if matches!(fop, FpOp::CubeId | FpOp::CubeSc | FpOp::CubeTc | FpOp::CubeMa) {
        return lower_cube(cx, id, fop, args, mode, out);
    }
    if fop == FpOp::Class {
        return lower_class32(cx, args, &mode);
    }
    let site = flush::contract_site_fop(
        cx.cfg.entry_mode,
        cx.cfg.relaxed(),
        cx.nv,
        id,
        fop,
        args,
        &mode,
        cx.cfg.radv_aco_ftz32(),
    );
    let flush_in = flush::fop_flush_in(
        &cx.host.module,
        cx.nv,
        cx.known_flushed(),
        cx.cfg.relaxed(),
        id,
        fop,
        args,
        &mode,
        site,
        cx.legacy_flush_mask(id),
    );
    if mode.legacy {
        return lower_legacy(cx, id, fop, args, mode, site, flush_in, out);
    }
    let x = mod32_per_arg(cx, args, &mode, flush_in);
    let m = cx.canonical_mode(Precision::Single, mode);
    let relaxed = cx.cfg.relaxed();
    let radv_ftz = cx.cfg.radv_aco_ftz32();
    let r = match fop {
        FpOp::Add | FpOp::Sub => {
            let r = cx.fp_clean(Ty::F32, fop, &x, m);
            let add_flushed = cx.nv.is_known_ge_m30(args[0])
                || cx.nv.is_known_ge_m30(args[1])
                || (cx.is_known_flushed(x[0]) && flush::is_zero_f32_lit(&cx.host.module, args[1]))
                || (cx.is_known_flushed(x[1]) && flush::is_zero_f32_lit(&cx.host.module, args[0]))
                || (cx.is_known_flushed(x[0])
                    && cx.is_known_flushed(x[1])
                    && same_eff_sign(
                        cx,
                        args[0],
                        mode.absolute[0],
                        mode.negate[0],
                        args[1],
                        mode.absolute[1],
                        mode.negate[1] ^ (fop == FpOp::Sub),
                    ));
            if add_flushed {
                cx.mark_flushed(r);
            }
            r
        }
        FpOp::Mul => {
            let r = cx.fp_clean(Ty::F32, FpOp::Mul, &x, m);
            if prod_is_flushed(cx, &x, args) {
                cx.mark_flushed(r);
            }
            r
        }
        FpOp::Fma => {
            let r = cx.fp_clean(Ty::F32, FpOp::Fma, &x, m);
            if mad_is_flushed(cx, prod_is_flushed(cx, &x, args), x[2], args, &mode) {
                cx.mark_flushed(r);
            }
            r
        }
        FpOp::Mad => {
            let p = cx.fp_clean(Ty::F32, FpOp::Mul, &[x[0], x[1]], m);
            if prod_is_flushed(cx, &x, args) {
                cx.mark_flushed(p);
            }
            let p = if site.explicit_out {
                if relaxed && (cx.nv.is_zero_sign_unobserved(id) || cx.nv.is_known_nonzero(args[2])) {
                    cx.emit_ftz32_pos0(p)
                } else {
                    cx.emit_ftz32(p)
                }
            } else {
                p
            };
            let r = cx.fp_clean(Ty::F32, FpOp::Add, &[p, x[2]], m);
            if cx.nv.is_known_ge_m30(args[2]) || mad_is_flushed(cx, cx.is_known_flushed(p), x[2], args, &mode) {
                cx.mark_flushed(r);
            }
            r
        }
        FpOp::Cmp(c) => return Ok(flush::lower_cmp32(cx, c, args, &mode, site, &x, m)),
        FpOp::FrexpExp => return Ok(cx.fp_clean(out, FpOp::FrexpExp, &[x[0]], m)),
        FpOp::FrexpMant => cx.fp_clean(Ty::F32, FpOp::FrexpMant, &[x[0]], m),
        FpOp::Min | FpOp::Max | FpOp::Min3 | FpOp::Max3 | FpOp::Med3 => {
            let r = min_max_op(cx, id, fop, &x, m)?;
            if x.iter().all(|&a| cx.is_known_flushed(a)) {
                cx.mark_flushed(r);
            }
            r
        }
        FpOp::Rcp if relaxed || radv_ftz => {
            let r = cx.fp_clean(Ty::F32, FpOp::Rcp, &[x[0]], m);
            if args.first().is_some_and(|&a| cx.nv.is_known_b60(a)) {
                cx.mark_flushed(r);
            }
            r
        }
        FpOp::RcpIflag if radv_ftz => {
            let r = cx.fp_clean(Ty::F32, FpOp::RcpIflag, &[x[0]], m);
            if args.first().is_some_and(|&a| cx.nv.is_known_b60(a)) {
                cx.mark_flushed(r);
            }
            r
        }
        FpOp::Rsq if relaxed || radv_ftz => {
            let r = cx.fp_clean(Ty::F32, FpOp::Rsq, &[x[0]], m);
            cx.mark_flushed(r);
            r
        }
        FpOp::Sqrt if relaxed || radv_ftz => {
            let r = cx.fp_clean(Ty::F32, FpOp::Sqrt, &[x[0]], m);
            cx.mark_flushed(r);
            r
        }
        FpOp::Log2 if relaxed || radv_ftz => {
            let r = cx.fp_clean(Ty::F32, FpOp::Log2, &[x[0]], m);
            cx.mark_flushed(r);
            r
        }
        FpOp::Exp2 if relaxed || radv_ftz => cx.fp_clean(Ty::F32, FpOp::Exp2, &[x[0]], m),
        FpOp::Rcp | FpOp::RcpIflag => {
            let r = cx.emit(Ty::F32, Op::Host(HostOp::FpHelper { kind: FpHelperKind::Rcp32, args: Args::new(&[x[0]]) }));
            let r = if !relaxed { exact_unary_nan(cx, fop, x[0], r, mode.ieee) } else { r };
            if args.first().is_some_and(|&a| cx.nv.is_known_b60(a)) {
                cx.mark_flushed(r);
            }
            r
        }
        FpOp::Rsq => {
            let r = cx.emit(Ty::F32, Op::Host(HostOp::FpHelper { kind: FpHelperKind::Rsq32, args: Args::new(&[x[0]]) }));
            let r = if !relaxed { exact_unary_nan(cx, fop, x[0], r, mode.ieee) } else { r };
            cx.mark_flushed(r);
            r
        }
        FpOp::Sqrt => {
            let r = cx.emit(Ty::F32, Op::Host(HostOp::FpHelper { kind: FpHelperKind::Sqrt32, args: Args::new(&[x[0]]) }));
            let r = if !relaxed { exact_unary_nan(cx, fop, x[0], r, mode.ieee) } else { r };
            cx.mark_flushed(r);
            r
        }
        FpOp::Log2 => {
            let r = cx.emit(
                Ty::F32,
                Op::Host(HostOp::FpHelper { kind: FpHelperKind::Log2_32, args: Args::new(&[x[0]]) }),
            );
            cx.mark_flushed(r);
            r
        }
        FpOp::Exp2 => {
            let r = cx.fp_clean(Ty::F32, FpOp::Exp2, &[x[0]], m);
            let nan = is_nan_f32(cx, x[0], m);
            cx.select(Ty::F32, nan, x[0], r)
        }
        FpOp::Sin | FpOp::Cos if relaxed => {
            let r = lower_trig32_nv(cx, id, x[0], fop == FpOp::Cos, m);
            if fop == FpOp::Cos || mode.flush_input {
                cx.mark_flushed(r);
            }
            r
        }
        FpOp::Sin | FpOp::Cos => {
            let cos = fop == FpOp::Cos;
            // Mesa folds `literal * 2pi` first, so a huge literal would become Inf and then NaN.
            let bare = cx.cfg.radv_bare_trig() && !cx.is_literal(x[0]);
            let kind = if bare { FpHelperKind::TrigTurns { cos } } else { FpHelperKind::Trig32 { cos } };
            let r = cx.emit(Ty::F32, Op::Host(HostOp::FpHelper { kind, args: Args::new(&[x[0]]) }));
            if fop == FpOp::Cos || mode.flush_input {
                cx.mark_flushed(r);
            }
            r
        }
        FpOp::Floor | FpOp::Ceil | FpOp::Trunc | FpOp::RoundEven => {
            let r = cx.fp_clean(Ty::F32, fop, &[x[0]], m);
            let r = if !relaxed { exact_unary_nan(cx, fop, x[0], r, mode.ieee) } else { r };
            cx.mark_flushed(r);
            r
        }
        FpOp::Fract => {
            let fl = cx.fp_clean(Ty::F32, FpOp::Floor, &[x[0]], m);
            let d = cx.fp_clean(Ty::F32, FpOp::Sub, &[x[0], fl], m);
            let below = cx.bits(Ty::F32, 0x3f7f_ffff);
            let over = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Gt), &[d, below], m);
            let r = cx.select(Ty::F32, over, below, d);
            let r = if !relaxed { exact_unary_nan(cx, fop, x[0], r, mode.ieee) } else { r };
            if cx.is_known_flushed(x[0]) {
                cx.mark_flushed(r);
            }
            r
        }
        FpOp::Ldexp => cx.fp_clean(Ty::F32, FpOp::Ldexp, &[x[0], x[1]], m),
        _ => return Err(refuse(Phase::Wave, "float op not lowered")),
    };
    if relaxed && cx.nv.is_known_nonzero(id) {
        cx.mark_flushed(r);
    }
    let r = post32(cx, id, r, &mode, site, cx.cfg.native_alu() && mode.flush_output);
    if out == Ty::F32 {
        Ok(r)
    } else {
        let b = cx.bitcast(Ty::U32, r);
        cx.from_bits32(b, out)
    }
}

fn lower_trig32_nv(cx: &mut LowerCtx<'_>, id: ValueId, x: ValueId, cos: bool, m: FpMode) -> ValueId {
    let whole = cx.fp_clean(Ty::F32, FpOp::RoundEven, &[x], m);
    let part = cx.fp_clean(Ty::F32, FpOp::Sub, &[x, whole], m);
    let qtr = cx.bits(Ty::F32, u64::from(0.25f32.to_bits()));
    let q = if !cos {
        let half = cx.bits(Ty::F32, u64::from(0.5f32.to_bits()));
        let nqtr = cx.bits(Ty::F32, u64::from((-0.25f32).to_bits()));
        let nhalf = cx.bits(Ty::F32, u64::from((-0.5f32).to_bits()));
        let gt = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Gt), &[part, qtr], m);
        let lt = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Lt), &[part, nqtr], m);
        let qh = cx.fp_clean(Ty::F32, FpOp::Sub, &[half, part], m);
        let ql = cx.fp_clean(Ty::F32, FpOp::Sub, &[nhalf, part], m);
        let q = cx.select(Ty::F32, lt, ql, part);
        cx.select(Ty::F32, gt, qh, q)
    } else {
        // cos(2*pi*part) = sin(2*pi*(0.25 - |part|)), exact near |part|=0.25 by Sterbenz.
        let abs_part = cx.emit_f32_abs_neg(part, true, false);
        cx.fp_clean(Ty::F32, FpOp::Sub, &[qtr, abs_part], m)
    };
    // Inline split-2pi minimax polynomial on q in [-0.25, 0.25] (avoids ~21-bit MUFU.SIN).
    const COEFFS: [u32; 5] = [0xc225_5de7, 0x42a3_35e3, 0xc299_690a, 0x4228_1b82, 0xc168_2500];
    let s = cx.fp_clean(Ty::F32, FpOp::Mul, &[q, q], m);
    let mut poly = cx.bits(Ty::F32, u64::from(COEFFS[4]));
    for &c in COEFFS[..4].iter().rev() {
        let k = cx.bits(Ty::F32, u64::from(c));
        poly = cx.fp_clean(Ty::F32, FpOp::Fma, &[poly, s, k], m);
    }
    let th = cx.bits(Ty::F32, 0x40c9_0fdb);
    let tl = cx.bits(Ty::F32, 0xb43b_bd2e);
    let qs = cx.fp_clean(Ty::F32, FpOp::Mul, &[q, s], m);
    let ql = cx.fp_clean(Ty::F32, FpOp::Mul, &[q, tl], m);
    let lo = cx.fp_clean(Ty::F32, FpOp::Fma, &[qs, poly, ql], m);
    let r = cx.fp_clean(Ty::F32, FpOp::Fma, &[q, th, lo], m);
    if cos || cx.nv.is_zero_sign_unobserved(id) {
        return r;
    }
    // The range-reduction subtraction turns negative zero into positive zero.
    let xb = cx.bitcast(Ty::U32, x);
    let neg_zero = cx.bits(Ty::U32, u64::from(SIGN_BIT));
    let is_neg_zero = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[xb, neg_zero]);
    cx.select(Ty::F32, is_neg_zero, x, r)
}

fn lower_cube(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    fop: FpOp,
    args: &[ValueId],
    mode: FpMode,
    out: Ty,
) -> Result<ValueId, V2Error> {
    if args.len() != 3 {
        return Err(refuse(Phase::Wave, "cube op arity"));
    }
    let mut p = [ValueId(0); 3];
    let mut fl = [ValueId(0); 3];
    for (i, &arg) in args.iter().enumerate() {
        let b = cx.bits32(arg)?;
        p[i] = cx.emit_sign_bit_mods_u32(b, 31, mode.absolute[i], mode.negate[i]);
        fl[i] = if mode.flush_input && !cx.is_known_flushed(p[i]) {
            let f = if !(mode.absolute[i] || mode.negate[i]) && cx.ty(arg) == Ty::F32 {
                arg
            } else {
                cx.bitcast(Ty::F32, p[i])
            };
            let ftz = if cx.cfg.relaxed() { cx.emit_ftz32_pos0(f) } else { cx.emit_ftz32(f) };
            cx.bitcast(Ty::U32, ftz)
        } else {
            p[i]
        };
    }
    let abs_m = cx.bits(Ty::U32, u64::from(ABS_MASK));
    let sign = cx.bits(Ty::U32, u64::from(SIGN_BIT));
    let exp = cx.bits(Ty::U32, u64::from(EXP_MASK));
    let zero = cx.bits(Ty::U32, 0);
    let ucmp = |c: &mut LowerCtx<'_>, op: CmpOp, lhs: ValueId, rhs: ValueId| {
        c.int(Ty::BOOL, IntOp::Cmp { op, signed: false }, &[lhs, rhs])
    };
    let mag = fl.map(|b| cx.int(Ty::U32, IntOp::And, &[b, abs_m]));
    let nan = mag.map(|m| ucmp(cx, CmpOp::Gt, m, exp));
    let ge = |c: &mut LowerCtx<'_>, i: usize, j: usize| {
        let g = ucmp(c, CmpOp::Ge, mag[i], mag[j]);
        let any = c.bool_or(nan[i], nan[j]);
        let ordered = c.bool_not(any);
        c.bool_and(g, ordered)
    };
    let (zx, zy, ymaj) = (ge(cx, 2, 0), ge(cx, 2, 1), ge(cx, 1, 0));
    let zmaj = cx.bool_and(zx, zy);
    let neg_of = |c: &mut LowerCtx<'_>, i: usize| {
        let s = c.int(Ty::U32, IntOp::And, &[fl[i], sign]);
        let s = ucmp(c, CmpOp::Lg, s, zero);
        let nz = ucmp(c, CmpOp::Lg, mag[i], zero);
        let ordered = c.bool_not(nan[i]);
        let t = c.bool_and(s, nz);
        c.bool_and(t, ordered)
    };
    // CubeSc/CubeTc flip raw unflushed sources, not flushed face-selection values.
    let flip_of = |c: &mut LowerCtx<'_>, i: usize| c.int(Ty::U32, IntOp::Xor, &[p[i], sign]);
    let pick = |c: &mut LowerCtx<'_>, zv: ValueId, yv: ValueId, xv: ValueId| {
        let r = c.select(Ty::U32, ymaj, yv, xv);
        c.select(Ty::U32, zmaj, zv, r)
    };
    let r = match fop {
        FpOp::CubeId => {
            let [k0, k1, k2, k3, k4, k5] =
                [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0].map(|v| cx.bits(Ty::U32, u64::from(v.to_bits())));
            let n2 = neg_of(cx, 2);
            let n1 = neg_of(cx, 1);
            let n0 = neg_of(cx, 0);
            let zid = cx.select(Ty::U32, n2, k5, k4);
            let yid = cx.select(Ty::U32, n1, k3, k2);
            let xid = cx.select(Ty::U32, n0, k1, k0);
            pick(cx, zid, yid, xid)
        }
        FpOp::CubeMa => {
            let m = pick(cx, fl[2], fl[1], fl[0]);
            let e = cx.int(Ty::U32, IntOp::And, &[m, exp]);
            let mm = cx.int(Ty::U32, IntOp::And, &[m, abs_m]);
            let s = cx.int(Ty::U32, IntOp::And, &[m, sign]);
            let one_e = cx.bits(Ty::U32, 1u64 << 23);
            let top = cx.bits(Ty::U32, 254u64 << 23);
            let one = cx.bits(Ty::U32, 1);
            let den = ucmp(cx, CmpOp::Eq, e, zero);
            let sh = cx.int(Ty::U32, IntOp::Shl, &[mm, one]);
            let den_r = cx.int(Ty::U32, IntOp::Or, &[s, sh]);
            let norm_r = cx.int(Ty::U32, IntOp::Add, &[m, one_e]);
            let inf = cx.int(Ty::U32, IntOp::Or, &[s, exp]);
            let ovf = ucmp(cx, CmpOp::Eq, e, top);
            let special = ucmp(cx, CmpOp::Eq, e, exp);
            let r = cx.select(Ty::U32, den, den_r, norm_r);
            let r = cx.select(Ty::U32, ovf, inf, r);
            let r = cx.select(Ty::U32, special, m, r);
            let is_zero = ucmp(cx, CmpOp::Eq, mm, zero);
            cx.select(Ty::U32, is_zero, zero, r)
        }
        FpOp::CubeSc => {
            let (n2, n0) = (neg_of(cx, 2), neg_of(cx, 0));
            let (f0, f2) = (flip_of(cx, 0), flip_of(cx, 2));
            let zs = cx.select(Ty::U32, n2, f0, p[0]);
            let xs = cx.select(Ty::U32, n0, p[2], f2);
            pick(cx, zs, p[0], xs)
        }
        FpOp::CubeTc => {
            let n1 = neg_of(cx, 1);
            let (f1, f2) = (flip_of(cx, 1), flip_of(cx, 2));
            let ys = cx.select(Ty::U32, n1, f2, p[2]);
            pick(cx, f1, ys, f1)
        }
        _ => unreachable!(),
    };
    let r = cx.bitcast(Ty::F32, r);
    // Cube results never take the output flush because subnormal sc/tc sources pass through on silicon.
    let r = post32(cx, id, r, &mode, ContractSite { explicit_in: false, explicit_out: false }, false);
    if out == Ty::F32 {
        Ok(r)
    } else {
        let b = cx.bitcast(Ty::U32, r);
        cx.from_bits32(b, out)
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_legacy(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    fop: FpOp,
    args: &[ValueId],
    mode: FpMode,
    site: ContractSite,
    flush_in: [FlushIn; 3],
    out: Ty,
) -> Result<ValueId, V2Error> {
    if !matches!(fop, FpOp::Mul | FpOp::Mad | FpOp::Fma) {
        return Err(refuse(Phase::Wave, "legacy flag on a non-multiply"));
    }
    let r = if cx.cfg.native_alu() {
        let (need, sign_only) = flush::legacy_zero_test_plan(&cx.host.module, cx.nv, id, fop, args);
        let fused = if sign_only {
            [false, false]
        } else {
            [
                need[0] && flush_in[0] != FlushIn::None && !cx.has_free_ftz(args[0], flush_in[0]),
                need[1] && flush_in[1] != FlushIn::None && !cx.has_free_ftz(args[1], flush_in[1]),
            ]
        };
        let (r, f_args) = if fused[0] || fused[1] {
            legacy_native_fused(cx, fop, args, mode, flush_in, need, fused)?
        } else {
            let modded = mod32_per_arg(cx, args, &mode, flush_in);
            let f_args = f32_views(cx, &modded)?;
            let r = legacy_native(cx, id, fop, &f_args, mode, need, sign_only);
            (r, f_args)
        };
        let prod_flushed = legacy_prod_is_flushed(cx, &f_args, args, fused);
        let flushed = (fop == FpOp::Mul && prod_flushed)
            || (matches!(fop, FpOp::Mad | FpOp::Fma)
                && mad_is_flushed(cx, prod_flushed, f_args[2], args, &mode))
            || cx.nv.is_known_nonzero(id);
        if flushed {
            cx.mark_flushed(r);
        }
        post32(cx, id, r, &mode, site, cx.cfg.native_alu() && mode.flush_output)
    } else {
        // B2a Gap G4: RADV ACO fmulz specialization for Exact legacy Mul/Mad is deferred to Wave B2a.
        let modded = mod32_per_arg(cx, args, &mode, flush_in);
        let f_args = f32_views(cx, &modded)?;
        let key = flush::host_fp_site_of(&mode, site);
        let kind = match fop {
            FpOp::Mul => FpHelperKind::LegacyMul(key),
            FpOp::Mad => FpHelperKind::LegacyMad { site: key, fused: false },
            FpOp::Fma => FpHelperKind::LegacyMad { site: key, fused: true },
            _ => unreachable!(),
        };
        let r = cx.emit(Ty::F32, Op::Host(HostOp::FpHelper { kind, args: Args::new(&f_args) }));
        if key.flush_out {
            cx.mark_flushed(r);
        }
        r
    };
    if out == Ty::F32 {
        Ok(r)
    } else {
        let b = cx.bitcast(Ty::U32, r);
        cx.from_bits32(b, out)
    }
}

fn legacy_prod_is_flushed(cx: &LowerCtx<'_>, x: &[ValueId], args: &[ValueId], fused: [bool; 2]) -> bool {
    x.len() >= 2
        && args.len() >= 2
        && (((cx.is_known_flushed(x[0]) || fused[0]) && cx.nv.is_known_ge_one(args[1]))
            || ((cx.is_known_flushed(x[1]) || fused[1]) && cx.nv.is_known_ge_one(args[0])))
}

fn legacy_native_fused(
    cx: &mut LowerCtx<'_>,
    fop: FpOp,
    args: &[ValueId],
    mode: FpMode,
    flush_in: [FlushIn; 3],
    need: [bool; 2],
    fused: [bool; 2],
) -> Result<(ValueId, Vec<ValueId>), V2Error> {
    let m = cx.canonical_mode(Precision::Single, mode);
    let mut p = Vec::with_capacity(args.len());
    let mut ok: [Option<ValueId>; 2] = [None, None];
    let mut shared_mag: Option<ValueId> = None;
    for i in 0..2 {
        let raw = args[i];
        if fused[i] {
            let mag = if i == 1 && raw == args[0] && fused[0] {
                shared_mag.expect("set on i == 0")
            } else {
                let nonneg = cx.is_nonneg_ftz(raw, cx.bitcast_root(raw));
                let mag = if nonneg { raw } else { cx.emit_f32_abs_neg(raw, true, false) };
                let min_pos = cx.bits(Ty::F32, u64::from(f32::MIN_POSITIVE.to_bits()));
                ok[i] = Some(cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Nlt), &[mag, min_pos], m));
                if i == 0 {
                    shared_mag = Some(mag);
                }
                mag
            };
            let base = if mode.absolute[i] { mag } else { raw };
            p.push(cx.emit_f32_abs_neg(base, false, mode.negate[i]));
        } else {
            let v = if cx.ty(raw) == Ty::F32 {
                let f = cx.emit_ftz32_kind(raw, flush_in[i]);
                cx.emit_f32_abs_neg(f, mode.absolute[i], mode.negate[i])
            } else {
                let b = cx.bits32(raw)?;
                cx.bitcast(Ty::F32, b)
            };
            if need[i] {
                let z = cx.bits(Ty::F32, 0);
                ok[i] = Some(cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Neq), &[v, z], m));
            }
            p.push(v);
        }
    }
    if let Some(&arg2) = args.get(2) {
        let v = if cx.ty(arg2) == Ty::F32 {
            let f = cx.emit_ftz32_kind(arg2, flush_in[2]);
            cx.emit_f32_abs_neg(f, mode.absolute[2], mode.negate[2])
        } else {
            let b = cx.bits32(arg2)?;
            cx.bitcast(Ty::F32, b)
        };
        p.push(v);
    }
    let both_ok = match ok {
        [Some(a), Some(b)] => cx.bool_and(a, b),
        [Some(a), None] | [None, Some(a)] => a,
        [None, None] => unreachable!("fused legacy lowering requires at least one tested factor"),
    };
    let z = cx.bits(Ty::F32, 0);
    let r = match fop {
        FpOp::Fma => {
            let fma = cx.fp_clean(Ty::F32, FpOp::Fma, &[p[0], p[1], p[2]], m);
            let sum = cx.fp_clean(Ty::F32, FpOp::Add, &[z, p[2]], m);
            cx.select(Ty::F32, both_ok, fma, sum)
        }
        FpOp::Mul => {
            let prod = cx.fp_clean(Ty::F32, FpOp::Mul, &[p[0], p[1]], m);
            cx.select(Ty::F32, both_ok, prod, z)
        }
        FpOp::Mad => {
            let prod = cx.fp_clean(Ty::F32, FpOp::Mul, &[p[0], p[1]], m);
            let prod = cx.select(Ty::F32, both_ok, prod, z);
            cx.fp_clean(Ty::F32, FpOp::Add, &[prod, p[2]], m)
        }
        _ => unreachable!(),
    };
    Ok((r, p))
}

fn legacy_native(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    fop: FpOp,
    p: &[ValueId],
    mode: FpMode,
    need: [bool; 2],
    sign_only: bool,
) -> ValueId {
    let m = cx.canonical_mode(Precision::Single, mode);
    if fop == FpOp::Fma {
        let mut zero = None;
        for i in (0..2).filter(|&i| need[i]) {
            let z = cx.bits(Ty::F32, 0);
            let c = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Eq), &[p[i], z], m);
            zero = Some(zero.map_or(c, |prev| cx.bool_or(prev, c)));
        }
        let r = cx.fp_clean(Ty::F32, FpOp::Fma, &[p[0], p[1], p[2]], m);
        return zero.map_or(r, |c| {
            let z = cx.bits(Ty::F32, 0);
            let sum = cx.fp_clean(Ty::F32, FpOp::Add, &[z, p[2]], m);
            cx.select(Ty::F32, c, sum, r)
        });
    }
    let prod = cx.fp_clean(Ty::F32, FpOp::Mul, &[p[0], p[1]], m);
    let prod = if !need[0] && !need[1] {
        prod
    } else {
        let z = cx.bits(Ty::F32, 0);
        if sign_only {
            cx.fp_clean(Ty::F32, FpOp::Add, &[prod, z], m)
        } else if cx.nv.legacy_lever_4b(id) {
            let nz = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Lg), &[prod, z], m);
            cx.select(Ty::F32, nz, prod, z)
        } else {
            let mut zero = None;
            for i in (0..2).filter(|&i| need[i]) {
                let c = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Eq), &[p[i], z], m);
                zero = Some(zero.map_or(c, |prev| cx.bool_or(prev, c)));
            }
            cx.select(Ty::F32, zero.unwrap(), z, prod)
        }
    };
    if fop == FpOp::Mad { cx.fp_clean(Ty::F32, FpOp::Add, &[prod, p[2]], m) } else { prod }
}

fn lower_class32(cx: &mut LowerCtx<'_>, args: &[ValueId], mode: &FpMode) -> Result<ValueId, V2Error> {
    let b = cx.bits32(args[0])?;
    let b = cx.emit_sign_bit_mods_u32(b, 31, mode.absolute[0], mode.negate[0]);
    if let Some(mask) = cx.const_u32(args[1])
        && let Some(r) = class32_const(cx, b, mask)
    {
        return Ok(r);
    }
    let class = cx.emit(Ty::U32, Op::Host(HostOp::FpHelper { kind: FpHelperKind::Class32, args: Args::new(&[b]) }));
    let mask = cx.bits32(args[1])?;
    let m = cx.int(Ty::U32, IntOp::And, &[class, mask]);
    let zero = cx.bits(Ty::U32, 0);
    Ok(cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Lg, signed: false }, &[m, zero]))
}

fn class32_const(cx: &mut LowerCtx<'_>, b: ValueId, mask: u32) -> Option<ValueId> {
    let mag = |c: &mut LowerCtx<'_>| {
        let m = c.bits(Ty::U32, u64::from(ABS_MASK));
        c.int(Ty::U32, IntOp::And, &[b, m])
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
            range(cx, a, 0x7f80_0001, 0x003f_ffff)
        }
        0x002 => {
            let a = mag(cx);
            let qnan = cx.bits(Ty::U32, 0x7fc0_0000);
            ucmp(cx, CmpOp::Ge, a, qnan)
        }
        0x003 => {
            let a = mag(cx);
            let inf = cx.bits(Ty::U32, u64::from(EXP_MASK));
            ucmp(cx, CmpOp::Gt, a, inf)
        }
        0x3fc => {
            let a = mag(cx);
            let inf = cx.bits(Ty::U32, u64::from(EXP_MASK));
            ucmp(cx, CmpOp::Le, a, inf)
        }
        0x004 => {
            let ninf = cx.bits(Ty::U32, 0xff80_0000);
            ucmp(cx, CmpOp::Eq, b, ninf)
        }
        0x200 => {
            let pinf = cx.bits(Ty::U32, u64::from(EXP_MASK));
            ucmp(cx, CmpOp::Eq, b, pinf)
        }
        0x204 => {
            let a = mag(cx);
            let inf = cx.bits(Ty::U32, u64::from(EXP_MASK));
            ucmp(cx, CmpOp::Eq, a, inf)
        }
        0x1fb => {
            let a = mag(cx);
            let inf = cx.bits(Ty::U32, u64::from(EXP_MASK));
            ucmp(cx, CmpOp::Lg, a, inf)
        }
        0x207 => {
            let a = mag(cx);
            let inf = cx.bits(Ty::U32, u64::from(EXP_MASK));
            ucmp(cx, CmpOp::Ge, a, inf)
        }
        0x1f8 => {
            let a = mag(cx);
            let inf = cx.bits(Ty::U32, u64::from(EXP_MASK));
            ucmp(cx, CmpOp::Lt, a, inf)
        }
        0x020 => {
            let nz = cx.bits(Ty::U32, u64::from(SIGN_BIT));
            ucmp(cx, CmpOp::Eq, b, nz)
        }
        0x040 => {
            let pz = cx.bits(Ty::U32, 0);
            ucmp(cx, CmpOp::Eq, b, pz)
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
            let min_norm = cx.bits(Ty::U32, 0x0080_0000);
            ucmp(cx, CmpOp::Lt, a, min_norm)
        }
        0x090 => {
            let a = mag(cx);
            range(cx, a, 1, 0x007f_ffff)
        }
        0x108 => {
            let a = mag(cx);
            range(cx, a, 0x0080_0000, 0x7f00_0000)
        }
        _ => return None,
    })
}

/// The card's own operation returns the operand that is no NaN; which of two zeros or denormals it returns is left open, as Direct3D does.
/// Without `any_zero` a compare settles which zero.
pub(super) fn min_max_f32(cx: &mut LowerCtx<'_>, max: bool, a: ValueId, b: ValueId, mode: FpMode, any_zero: bool) -> ValueId {
    let fop = if max { FpOp::Max } else { FpOp::Min };
    let r = cx.fp_clean(Ty::F32, fop, &[a, b], mode);
    if (cx.cfg.native_alu() && any_zero) || cx.is_normal_f32_const(a) || cx.is_normal_f32_const(b) {
        return r;
    }
    let eq = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Eq), &[a, b], mode);
    let ba = cx.bitcast(Ty::U32, a);
    let bb = cx.bitcast(Ty::U32, b);
    let merged = cx.int(Ty::U32, if max { IntOp::And } else { IntOp::Or }, &[ba, bb]);
    let signed = cx.bitcast(Ty::F32, merged);
    cx.select(Ty::F32, eq, signed, r)
}

fn med3_median_takes_nan(cx: &LowerCtx<'_>, x: &[ValueId]) -> bool {
    let Some(hi) = cx.const_u32(x[2]).map(f32::from_bits) else { return false };
    let ordered = |lo: f32| !lo.is_nan() && !hi.is_nan() && (lo < hi || lo.to_bits() == hi.to_bits());
    [x[0], x[1]].into_iter().any(|v| cx.const_u32(v).map(f32::from_bits).is_some_and(ordered))
}

fn min_max_op(cx: &mut LowerCtx<'_>, id: ValueId, fop: FpOp, x: &[ValueId], mode: FpMode) -> Result<ValueId, V2Error> {
    let any_zero = RELEASED.exact_minmax || cx.nv.is_zero_sign_unobserved(id);
    Ok(match fop {
        FpOp::Min | FpOp::Max => min_max_f32(cx, fop == FpOp::Max, x[0], x[1], mode, any_zero),
        FpOp::Min3 | FpOp::Max3 => {
            let max = fop == FpOp::Max3;
            let m = min_max_f32(cx, max, x[0], x[1], mode, any_zero);
            min_max_f32(cx, max, m, x[2], mode, any_zero)
        }
        FpOp::Med3 => {
            let lo = min_max_f32(cx, false, x[0], x[1], mode, any_zero);
            let hi = min_max_f32(cx, true, x[0], x[1], mode, any_zero);
            let t = min_max_f32(cx, false, hi, x[2], mode, any_zero);
            let median = min_max_f32(cx, true, lo, t, mode, any_zero);
            if cx.cfg.native_alu() && med3_median_takes_nan(cx, x) {
                return Ok(median);
            }
            let least = min_max_f32(cx, false, lo, x[2], mode, any_zero);
            let n0 = is_nan_f32(cx, x[0], mode);
            let n1 = is_nan_f32(cx, x[1], mode);
            let n2 = is_nan_f32(cx, x[2], mode);
            let ab = cx.bool_or(n0, n1);
            let any = cx.bool_or(ab, n2);
            cx.select(Ty::F32, any, least, median)
        }
        _ => return Err(refuse(Phase::Wave, "not a min/max op")),
    })
}

pub(super) fn is_nan_f32(cx: &mut LowerCtx<'_>, x: ValueId, mode: FpMode) -> ValueId {
    cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Neq), &[x, x], mode)
}

pub(super) fn is_nan_bits32(cx: &mut LowerCtx<'_>, b: ValueId) -> ValueId {
    let abs_m = cx.bits(Ty::U32, u64::from(ABS_MASK));
    let inf = cx.bits(Ty::U32, u64::from(EXP_MASK));
    let a = cx.int(Ty::U32, IntOp::And, &[b, abs_m]);
    cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Gt, signed: false }, &[a, inf])
}

fn generates_nan(fop: FpOp) -> bool {
    matches!(fop, FpOp::Sqrt | FpOp::Rsq | FpOp::Fract)
}

fn exact_unary_nan(cx: &mut LowerCtx<'_>, fop: FpOp, x: ValueId, r: ValueId, ieee: bool) -> ValueId {
    let xb = cx.bitcast(Ty::U32, x);
    let mut rb = cx.bitcast(Ty::U32, r);
    if generates_nan(fop) {
        let generated_nan = is_nan_bits32(cx, rb);
        let indef = cx.bits(Ty::U32, u64::from(GFX10_INDEF_NAN));
        rb = cx.select(Ty::U32, generated_nan, indef, rb);
    }
    let rb = nan_input_passes(cx, xb, rb, ieee);
    cx.bitcast(Ty::F32, rb)
}

fn nan_input_passes(cx: &mut LowerCtx<'_>, xb: ValueId, rb: ValueId, ieee: bool) -> ValueId {
    let nan = is_nan_bits32(cx, xb);
    let v = if ieee {
        let q = cx.bits(Ty::U32, u64::from(QUIET_BIT));
        cx.int(Ty::U32, IntOp::Or, &[xb, q])
    } else {
        xb
    };
    cx.select(Ty::U32, nan, v, rb)
}

pub(super) fn mod32_per_arg(
    cx: &mut LowerCtx<'_>,
    args: &[ValueId],
    mode: &FpMode,
    flush_in: [FlushIn; 3],
) -> Vec<ValueId> {
    let mut out = Vec::with_capacity(args.len());
    for (i, &arg) in args.iter().enumerate() {
        if cx.ty(arg) != Ty::F32 {
            out.push(arg);
            continue;
        }
        let x = cx.emit_ftz32_kind(arg, flush_in.get(i).copied().unwrap_or(FlushIn::None));
        out.push(cx.emit_f32_abs_neg(x, mode.absolute[i], mode.negate[i]));
    }
    out
}

fn same_eff_sign(
    cx: &LowerCtx<'_>,
    a: ValueId,
    a_abs: bool,
    a_neg: bool,
    b: ValueId,
    b_abs: bool,
    b_neg: bool,
) -> bool {
    let (a_nn, a_np) = flush::eff_sign(cx.nv, a, a_abs, a_neg);
    let (b_nn, b_np) = flush::eff_sign(cx.nv, b, b_abs, b_neg);
    (a_nn && b_nn) || (a_np && b_np)
}

fn prod_is_flushed(cx: &LowerCtx<'_>, x: &[ValueId], args: &[ValueId]) -> bool {
    x.len() >= 2
        && args.len() >= 2
        && ((cx.is_known_flushed(x[0]) && cx.nv.is_known_ge_one(args[1]))
            || (cx.is_known_flushed(x[1]) && cx.nv.is_known_ge_one(args[0])))
}

fn mad_is_flushed(
    cx: &LowerCtx<'_>,
    prod_flushed: bool,
    x2: ValueId,
    args: &[ValueId],
    mode: &FpMode,
) -> bool {
    if !prod_flushed || args.len() < 3 {
        return false;
    }
    if flush::is_zero_f32_lit(&cx.host.module, args[2]) {
        return true;
    }
    if !cx.is_known_flushed(x2) {
        return false;
    }
    let (p_nn, p_np) = if args[0] == args[1] && mode.absolute[0] == mode.absolute[1] {
        let same = mode.negate[0] == mode.negate[1];
        (same, !same)
    } else {
        let (a_nn, a_np) = flush::eff_sign(cx.nv, args[0], mode.absolute[0], mode.negate[0]);
        let (b_nn, b_np) = flush::eff_sign(cx.nv, args[1], mode.absolute[1], mode.negate[1]);
        ((a_nn && b_nn) || (a_np && b_np), (a_nn && b_np) || (a_np && b_nn))
    };
    let (c_nn, c_np) = flush::eff_sign(cx.nv, args[2], mode.absolute[2], mode.negate[2]);
    (p_nn && c_nn) || (p_np && c_np)
}

fn emit_out_ftz(cx: &mut LowerCtx<'_>, id: ValueId, r: ValueId, mode: &FpMode) -> ValueId {
    let pos_zero = cx.cfg.relaxed() && cx.nv.is_zero_sign_unobserved(id);
    let nonneg_hint = !mode.clamp && cx.nv.is_known_nonneg(id);
    cx.emit_ftz32_out(r, pos_zero, nonneg_hint)
}

fn f32_views(cx: &mut LowerCtx<'_>, args: &[ValueId]) -> Result<Vec<ValueId>, V2Error> {
    args.iter()
        .map(|&x| {
            if cx.ty(x) == Ty::F32 {
                return Ok(x);
            }
            let b = cx.bits32(x)?;
            Ok(cx.bitcast(Ty::F32, b))
        })
        .collect()
}

pub(super) fn post32(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    r: ValueId,
    mode: &FpMode,
    site: ContractSite,
    guest_flush_out: bool,
) -> ValueId {
    let explicit_out = site.explicit_out;
    if mode.scale == Scale::One && !mode.clamp {
        return if explicit_out { emit_out_ftz(cx, id, r, mode) } else { r };
    }
    let unconstrained_nv = flush::unconstrained_nv(cx.cfg.entry_mode, cx.cfg.relaxed());
    let r = if explicit_out { emit_out_ftz(cx, id, r, mode) } else { r };
    let r = match mode.scale {
        Scale::One => r,
        s => {
            let was_flushed = cx.is_known_flushed(r);
            let k_bits = match s {
                Scale::Two => 2.0f32.to_bits(),
                Scale::Four => 4.0f32.to_bits(),
                _ => 0.5f32.to_bits(),
            };
            let k = cx.bits(Ty::F32, u64::from(k_bits));
            let m = cx.canonical_mode(Precision::Single, *mode);
            let scaled = cx.fp_clean(Ty::F32, FpOp::Mul, &[r, k], m);
            let flush_subnorm = guest_flush_out
                && !explicit_out
                && !was_flushed
                && !unconstrained_nv
                && cx.cfg.entry_mode != crate::v2::contracts::EntryFp32Mode::FlushToZero;
            let out_f32 = if cx.cfg.relaxed() {
                if flush_subnorm {
                    let nonneg = cx.is_nonneg_ftz(r, cx.bitcast_root(r));
                    let mag = if nonneg { r } else { cx.emit_f32_abs_neg(r, true, false) };
                    let min_pos = cx.bits(Ty::F32, u64::from(f32::MIN_POSITIVE.to_bits()));
                    let ok = cx.fp_clean(Ty::BOOL, FpOp::Cmp(CmpOp::Nlt), &[mag, min_pos], m);
                    let zero = cx.bits(Ty::F32, 0);
                    cx.select(Ty::F32, ok, scaled, zero)
                } else if cx.nv.is_zero_sign_unobserved(id) {
                    scaled
                } else {
                    let rb = cx.bitcast(Ty::U32, r);
                    let mb = cx.bitcast(Ty::U32, scaled);
                    let out_u32 = flush::omod_unsign_zero(cx, rb, mb, SIGN_BIT);
                    cx.bitcast(Ty::F32, out_u32)
                }
            } else {
                let rb = cx.bitcast(Ty::U32, r);
                let mut mb = cx.bitcast(Ty::U32, scaled);
                let nan = is_nan_bits32(cx, rb);
                mb = cx.select(Ty::U32, nan, rb, mb);
                let out_u32 = if flush_subnorm {
                    flush::omod_unsign_zero_or_subnorm(cx, rb, mb)
                } else {
                    flush::omod_unsign_zero(cx, rb, mb, SIGN_BIT)
                };
                cx.bitcast(Ty::F32, out_u32)
            };
            if s != Scale::Half && (was_flushed || flush_subnorm) {
                cx.mark_flushed(out_f32);
            }
            out_f32
        }
    };
    let r = if explicit_out { emit_out_ftz(cx, id, r, mode) } else { r };
    if !mode.clamp {
        return r;
    }
    let was_flushed = cx.is_known_flushed(r);
    let flush_subnorm = guest_flush_out
        && !explicit_out
        && !was_flushed
        && (!unconstrained_nv || cx.clamp_flushes(id));
    let c = cx.emit(Ty::F32, Op::Host(HostOp::Clamp01 { value: r, dx10: mode.dx10_clamp, flush_subnorm }));
    if was_flushed || flush_subnorm {
        cx.mark_flushed(c);
    }
    c
}
