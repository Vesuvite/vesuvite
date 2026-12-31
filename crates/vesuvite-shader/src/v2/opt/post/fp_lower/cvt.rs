use super::flush::{self, ContractSite, FlushIn};
use super::{LowerCtx, fp16_64, fp32};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::ir::{Args, CvtOp, FpHelperKind, FpMode, HostOp, Op, Precision, Scale, Ty, ValueId};

pub(super) fn lower_cvt(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    cop: CvtOp,
    args: &[ValueId],
    mode: FpMode,
    out: Ty,
) -> Result<ValueId, V2Error> {
    if args.is_empty() {
        return Err(refuse(Phase::Wave, "empty conversion operands"));
    }
    if cop == CvtOp::FromHalfBits {
        if args.len() != 1 || cx.ty(args[0]) != Ty::U32 || out != Ty::F32 {
            return Err(refuse(Phase::Wave, "half-bits conversion shape"));
        }
        let r = cx.emit(
            Ty::F32,
            Op::Host(HostOp::FpHelper { kind: FpHelperKind::HalfBitsToF32, args: Args::new(&[args[0]]) }),
        );
        cx.mark_flushed(r);
        return Ok(r);
    }
    if let CvtOp::FromNorm { den, signed } = cop {
        if args.len() != 1 || cx.ty(args[0]) != Ty::U32 || out != Ty::F32 {
            return Err(refuse(Phase::Wave, "normalized conversion shape"));
        }
        let r = cx.emit(
            Ty::F32,
            Op::Host(HostOp::FpHelper { kind: FpHelperKind::NormToF32 { den, signed }, args: Args::new(&[args[0]]) }),
        );
        cx.mark_flushed(r);
        return Ok(r);
    }
    let src_ty = cx.ty(args[0]);
    let site = flush::contract_site_cvt(
        cx.cfg.entry_mode,
        cx.cfg.relaxed(),
        cop,
        Some(src_ty),
        out,
        &mode,
    );
    let flush_in = flush::cvt_flush_in(
        &cx.host.module,
        cx.nv,
        cx.known_flushed(),
        cx.cfg.relaxed(),
        id,
        cop,
        args,
        &mode,
        site,
    );
    match cop {
        CvtOp::Float => lower_float_cvt(cx, id, args[0], src_ty, out, mode, site, flush_in[0]),
        CvtOp::ToInt { signed, round } => {
            let v = match src_ty {
                Ty::F64 => fp16_64::emit_f64_abs_neg(cx, args[0], mode.absolute[0], mode.negate[0]),
                Ty::F32 => fp32::mod32_per_arg(cx, &[args[0]], &mode, [flush_in[0], FlushIn::None, FlushIn::None])[0],
                Ty::F16 => {
                    let h = prep_f16_arg(cx, args[0], &mode, 0);
                    fp16_64::widen_f16_to_f32(cx, h)
                }
                _ => return Err(refuse(Phase::Wave, "conversion source")),
            };
            let m = cx.canonical_mode(mode.precision, mode);
            Ok(cx.cvt_clean(out, CvtOp::ToInt { signed, round }, &[v], m))
        }
        CvtOp::FromInt { signed } => match out {
            Ty::F64 => {
                let m = cx.canonical_mode(Precision::Double, mode);
                Ok(cx.cvt_clean(Ty::F64, CvtOp::FromInt { signed }, &[args[0]], m))
            }
            Ty::F32 => {
                let m = cx.canonical_mode(Precision::Single, mode);
                let r = cx.cvt_clean(Ty::F32, CvtOp::FromInt { signed }, &[args[0]], m);
                cx.mark_flushed(r);
                Ok(fp32::post32(cx, id, r, &mode, site, cx.cfg.native_alu() && mode.flush_output))
            }
            Ty::F16 => {
                let m = cx.canonical_mode(Precision::Single, mode);
                let r = cx.cvt_clean(Ty::F32, CvtOp::FromInt { signed }, &[args[0]], m);
                cx.mark_flushed(r);
                fp16_64::narrow_f32_to_f16(cx, r, &mode)
            }
            _ => Err(refuse(Phase::Wave, "int-to-float result")),
        },
        CvtOp::FromByte(_) | CvtOp::FromNibbleOffset => {
            let m = cx.canonical_mode(Precision::Single, mode);
            let r = cx.cvt_clean(Ty::F32, cop, &[args[0]], m);
            cx.mark_flushed(r);
            let r = fp32::post32(cx, id, r, &mode, site, cx.cfg.native_alu() && mode.flush_output);
            if out == Ty::F32 {
                Ok(r)
            } else {
                let b = cx.bitcast(Ty::U32, r);
                cx.from_bits32(b, out)
            }
        }
        CvtOp::PackRtz | CvtOp::PackNorm { .. } | CvtOp::PackInt { .. } | CvtOp::PackU8 => {
            let mut processed = Vec::with_capacity(args.len());
            for (i, &arg) in args.iter().enumerate() {
                let v = match cx.ty(arg) {
                    Ty::F32 => {
                        let x = cx.emit_ftz32_kind(arg, flush_in.get(i).copied().unwrap_or(FlushIn::None));
                        cx.emit_f32_abs_neg(x, mode.absolute[i], mode.negate[i])
                    }
                    Ty::F16 => {
                        let x = prep_f16_arg(cx, arg, &mode, i);
                        if matches!(cop, CvtOp::PackNorm { .. }) {
                            fp16_64::widen_f16_to_f32(cx, x)
                        } else {
                            x
                        }
                    }
                    _ => arg,
                };
                processed.push(v);
            }
            let m = cx.canonical_mode(mode.precision, mode);
            Ok(cx.cvt_clean(out, cop, &processed, m))
        }
        CvtOp::FromHalfBits | CvtOp::FromNorm { .. } => unreachable!("handled above"),
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_float_cvt(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    src: ValueId,
    src_ty: Ty,
    out: Ty,
    mode: FpMode,
    site: ContractSite,
    flush0: FlushIn,
) -> Result<ValueId, V2Error> {
    let flush_in = [flush0, FlushIn::None, FlushIn::None];
    match (src_ty, out) {
        (Ty::F16, Ty::F32) => {
            let h = prep_f16_arg(cx, src, &mode, 0);
            let r = fp16_64::widen_f16_to_f32(cx, h);
            cx.mark_flushed(r);
            Ok(fp32::post32(cx, id, r, &mode, site, cx.cfg.native_alu() && mode.flush_output))
        }
        (Ty::F32, Ty::F16) => {
            let v = fp32::mod32_per_arg(cx, &[src], &mode, flush_in)[0];
            fp16_64::narrow_f32_to_f16(cx, v, &mode)
        }
        (Ty::F64, Ty::F16) => {
            let x = fp16_64::emit_f64_abs_neg(cx, src, mode.absolute[0], mode.negate[0]);
            let v = if cx.cfg.native_alu() {
                let m32 = cx.canonical_mode(Precision::Single, mode);
                cx.cvt_clean(Ty::F32, CvtOp::Float, &[x], m32)
            } else {
                cx.emit(
                    Ty::F32,
                    Op::Host(HostOp::FpHelper { kind: FpHelperKind::F64ToF32 { odd: true }, args: Args::new(&[x]) }),
                )
            };
            fp16_64::narrow_f32_to_f16(cx, v, &mode)
        }
        (Ty::F64, Ty::F32) => {
            let x = fp16_64::emit_f64_abs_neg(cx, src, mode.absolute[0], mode.negate[0]);
            if cx.cfg.native_alu() {
                let m32 = cx.canonical_mode(Precision::Single, mode);
                let r = cx.cvt_clean(Ty::F32, CvtOp::Float, &[x], m32);
                // NV F2F.F32.F64 does not apply FTZ even under DenormFlushToZero.
                let r = if mode.flush_output {
                    if cx.cfg.relaxed() && cx.nv.is_zero_sign_unobserved(id) {
                        cx.emit_ftz32_pos0(r)
                    } else {
                        cx.emit_ftz32(r)
                    }
                } else {
                    r
                };
                Ok(fp32::post32(cx, id, r, &mode, site, mode.flush_output))
            } else {
                let r = cx.emit(
                    Ty::F32,
                    Op::Host(HostOp::FpHelper { kind: FpHelperKind::F64ToF32 { odd: false }, args: Args::new(&[x]) }),
                );
                let exact_site = ContractSite { explicit_in: mode.flush_input, explicit_out: mode.flush_output };
                Ok(fp32::post32(cx, id, r, &mode, exact_site, false))
            }
        }
        (Ty::F32, Ty::F64) => {
            let v = fp32::mod32_per_arg(cx, &[src], &mode, flush_in)[0];
            let m64 = cx.canonical_mode(Precision::Double, mode);
            Ok(cx.cvt_clean(Ty::F64, CvtOp::Float, &[v], m64))
        }
        (Ty::F16, Ty::F64) => {
            let h = prep_f16_arg(cx, src, &mode, 0);
            let v = fp16_64::widen_f16_to_f32(cx, h);
            let m64 = cx.canonical_mode(Precision::Double, mode);
            Ok(cx.cvt_clean(Ty::F64, CvtOp::Float, &[v], m64))
        }
        (Ty::F32, Ty::F32) => {
            let v = fp32::mod32_per_arg(cx, &[src], &mode, flush_in)[0];
            Ok(fp32::post32(cx, id, v, &mode, site, cx.cfg.native_alu() && mode.flush_output))
        }
        (Ty::F16, Ty::F16) => {
            let h = prep_f16_arg(cx, src, &mode, 0);
            if cx.cfg.native_half && (cx.cfg.native_alu() || (!mode.flush_output && mode.scale == Scale::One)) {
                Ok(fp16_64::post_native16(cx, h, Ty::F16, mode.scale, mode.clamp, mode.dx10_clamp))
            } else if mode.flush_output || mode.scale != Scale::One || mode.clamp {
                Ok(fp16_64::post16_f16(cx, h, &mode))
            } else {
                Ok(h)
            }
        }
        (Ty::F64, Ty::F64) => {
            let x = fp16_64::emit_f64_abs_neg(cx, src, mode.absolute[0], mode.negate[0]);
            Ok(fp16_64::post_f64(cx, x, &mode))
        }
        _ => Err(refuse(Phase::Wave, "float conversion shape")),
    }
}

fn prep_f16_arg(cx: &mut LowerCtx<'_>, v: ValueId, mode: &FpMode, idx: usize) -> ValueId {
    let flush = mode.flush_input && (!cx.cfg.native_half || !cx.cfg.native_alu());
    let v = if flush { fp16_64::ftz16_f16(cx, v) } else { v };
    fp16_64::modifiers16_f16(cx, v, mode.absolute[idx], mode.negate[idx])
}
