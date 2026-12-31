//! B: VALU arithmetic.
mod int_lanes;
#[cfg(test)]
mod tests;

use super::super::ir::{
    Args, CmpOp, CvtOp, FpOp, IntRound, MaskOp, Op, Precision, Ty, ValueId,
};
use super::super::lift_cfg::{Implicit, Operand};
use super::{Alu, Enc, R, scalar};
use crate::gfx10::Encoding;

const DST: Operand = Operand::Dst(0);
const SWAP_SRC: Operand = Operand::Src(0);
const CMP_ROLES: [Operand; 3] = [
    DST,
    Operand::Implicit(Implicit::Vcc),
    Operand::Implicit(Implicit::CmpResult),
];
const CARRY_ROLES: [Operand; 2] = [Operand::Carry, Operand::Implicit(Implicit::Vcc)];

/// RDNA2 encodes VOP2 0x006/VOP3 0x140 as V_FMAC_LEGACY_F32/V_FMA_LEGACY_F32: fused.
const LEGACY_MAD: FpOp = FpOp::Fma;

pub(super) fn lift(a: &mut Alu<'_>) -> R<()> {
    let name = a.name;
    if matches!(name, "v_nop" | "v_pipeflush" | "v_clrexcp") {
        return if a.role(&[DST, Operand::Carry]).is_some() {
            Err(a.refuse("a definition on an instruction without a result"))
        } else {
            Ok(())
        };
    }
    if name.starts_with("v_interp") {
        return Err(a.refuse("interpolation is D's"));
    }
    if a.v.dpp.is_some() && !matches!(a.enc, Encoding::Vop1 | Encoding::Vop2) {
        return Err(a.refuse("DPP outside VOP1/VOP2"));
    }
    if name.starts_with("v_cmp") {
        return compare(a);
    }
    if name.starts_with("v_cvt_") {
        return convert(a);
    }
    if int_lanes::lanes(a)? || float(a)? {
        return Ok(());
    }
    int_lanes::integer(a)
}

fn prec(sfx: &str) -> Option<Precision> {
    Some(match sfx {
        "f16" => Precision::Half,
        "f32" => Precision::Single,
        "f64" => Precision::Double,
        _ => return None,
    })
}

pub(super) fn fty(p: Precision) -> Ty {
    match p {
        Precision::Half => Ty::F16,
        Precision::PackedHalf => Ty::F16X2,
        Precision::Single => Ty::F32,
        Precision::Double => Ty::F64,
    }
}

fn fsrc(a: &mut Alu<'_>, k: usize, p: Precision) -> R<ValueId> {
    match p {
        Precision::Single => a.src32(k, Ty::F32),
        Precision::Half => a.src16(k, Ty::F16),
        Precision::Double => a.src64(k, Ty::F64, false),
        Precision::PackedHalf => Err(a.refuse("a packed operand outside VOP3P")),
    }
}

fn fout(a: &mut Alu<'_>, p: Precision, op: Op) -> R<()> {
    match p {
        Precision::Single => a.out32(Ty::F32, op),
        Precision::Half => a.out16(Ty::F16, op),
        Precision::Double => a.out64(Ty::F64, op),
        Precision::PackedHalf => a.out32(Ty::F16X2, op),
    }
}

/// The accumulator of `*mac*`/`*fmac*`: the destination's old value (its selected half for f16).
fn accumulator(a: &mut Alu<'_>, p: Precision) -> R<ValueId> {
    match p {
        Precision::Half => {
            let old = a.old(Ty::U32)?;
            let high = a.v.opsel >> 3 & 1;
            Ok(a.push(
                Ty::F16,
                Op::Extract {
                    value: old,
                    index: high,
                },
            ))
        }
        _ => a.old(fty(p)),
    }
}

/// `op` over sources `srcs` (argument order), plus the destination as accumulator when `acc`.
fn fp(a: &mut Alu<'_>, op: FpOp, p: Precision, srcs: &[usize], acc: bool, legacy: bool) -> R<()> {
    let mut args = [ValueId(0); 3];
    let mut idx = [0usize; 3];
    let mut n = 0;
    for &k in srcs {
        args[n] = fsrc(a, k, p)?;
        idx[n] = k;
        n += 1;
    }
    if acc {
        args[n] = accumulator(a, p)?;
        idx[n] = 2;
        n += 1;
    }
    let mut m = a.fp_mode(p, p, &idx[..n])?;
    m.legacy = legacy;
    // `v_mad_f32`/`v_mac_f32` flush denormals whatever MODE says; MODE alone still decides whether OMOD applies.
    if op == FpOp::Mad && p == Precision::Single {
        (m.flush_input, m.flush_output) = (true, true);
    }
    fout(a, p, Op::Fp(op, Args::new(&args[..n]), m))
}

fn float(a: &mut Alu<'_>) -> R<bool> {
    let name = a.name;
    let Some((stem, sfx)) = name.strip_prefix("v_").and_then(|n| n.rsplit_once('_')) else {
        return Ok(false);
    };
    match name {
        "v_frexp_exp_i32_f32" | "v_frexp_exp_i32_f64" | "v_frexp_exp_i16_f16" => {
            let p = prec(sfx).ok_or_else(|| a.refuse("a frexp precision"))?;
            let x = fsrc(a, 0, p)?;
            let m = a.fp_mode(p, p, &[0])?;
            let op = Op::Fp(FpOp::FrexpExp, Args::new(&[x]), m);
            return if p == Precision::Half {
                a.out16(Ty::U16, op)
            } else {
                a.out32(Ty::U32, op)
            }
            .map(|()| true);
        }
        "v_dot2c_f32_f16" => {
            let x = packed_plain(a, 0)?;
            let y = packed_plain(a, 1)?;
            let acc = a.old(Ty::F32)?;
            let (op, m) = super::packed::dot2_site(a)?;
            a.out32(Ty::F32, Op::Fp(op, Args::new(&[x, y, acc]), m))?;
            return Ok(true);
        }
        "v_pk_fmac_f16" => {
            let x = packed_plain(a, 0)?;
            let y = packed_plain(a, 1)?;
            let acc = a.old(Ty::F16X2)?;
            let m = a.fp_mode(Precision::PackedHalf, Precision::PackedHalf, &[0, 1, 2])?;
            a.out32(Ty::F16X2, Op::Fp(FpOp::Fma, Args::new(&[x, y, acc]), m))?;
            return Ok(true);
        }
        _ => {}
    }
    let Some(p) = prec(sfx) else {
        return Ok(false);
    };
    use FpOp as F;
    let (op, srcs, acc, legacy): (FpOp, &[usize], bool, bool) = match stem {
        "add" => (F::Add, &[0, 1], false, false),
        "sub" => (F::Sub, &[0, 1], false, false),
        "subrev" => (F::Sub, &[1, 0], false, false),
        "mul" => (F::Mul, &[0, 1], false, false),
        "mul_legacy" => (F::Mul, &[0, 1], false, true),
        "min" => (F::Min, &[0, 1], false, false),
        "max" => (F::Max, &[0, 1], false, false),
        "min3" => (F::Min3, &[0, 1, 2], false, false),
        "max3" => (F::Max3, &[0, 1, 2], false, false),
        "med3" => (F::Med3, &[0, 1, 2], false, false),
        "fma" | "fmamk" | "fmaak" => (F::Fma, &[0, 1, 2], false, false),
        "mad" | "madmk" | "madak" => (F::Mad, &[0, 1, 2], false, false),
        "mad_legacy" => (LEGACY_MAD, &[0, 1, 2], false, true),
        "fmac" => (F::Fma, &[0, 1], true, false),
        "mac" => (F::Mad, &[0, 1], true, false),
        "mac_legacy" | "fmac_legacy" => (LEGACY_MAD, &[0, 1], true, true),
        "fma_legacy" => (LEGACY_MAD, &[0, 1, 2], false, true),
        "rcp_iflag" => (F::RcpIflag, &[0], false, false),
        "rcp" => (F::Rcp, &[0], false, false),
        "rsq" => (F::Rsq, &[0], false, false),
        "sqrt" => (F::Sqrt, &[0], false, false),
        "exp" => (F::Exp2, &[0], false, false),
        "log" => (F::Log2, &[0], false, false),
        "sin" => (F::Sin, &[0], false, false),
        "cos" => (F::Cos, &[0], false, false),
        "floor" => (F::Floor, &[0], false, false),
        "ceil" => (F::Ceil, &[0], false, false),
        "trunc" => (F::Trunc, &[0], false, false),
        "rndne" => (F::RoundEven, &[0], false, false),
        "fract" => (F::Fract, &[0], false, false),
        "frexp_mant" => (F::FrexpMant, &[0], false, false),
        "cubeid" => (F::CubeId, &[0, 1, 2], false, false),
        "cubesc" => (F::CubeSc, &[0, 1, 2], false, false),
        "cubetc" => (F::CubeTc, &[0, 1, 2], false, false),
        "cubema" => (F::CubeMa, &[0, 1, 2], false, false),
        "div_fixup" => (F::DivFixup, &[0, 1, 2], false, false),
        "ldexp" | "trig_preop" => {
            let x = fsrc(a, 0, p)?;
            let e = if p == Precision::Half {
                a.src16(1, Ty::U16)?
            } else {
                a.src32(1, Ty::U32)?
            };
            if a.v.abs & 2 != 0 || a.v.neg & 2 != 0 {
                return Err(a.refuse("float modifiers on an integer exponent"));
            }
            let m = a.fp_mode(p, p, &[0])?;
            let op = if stem == "ldexp" { F::Ldexp } else { F::TrigPreop };
            fout(a, p, Op::Fp(op, Args::new(&[x, e]), m))?;
            return Ok(true);
        }
        "div_fmas" => {
            div_fmas(a, p)?;
            return Ok(true);
        }
        "div_scale" => {
            div_scale(a, p)?;
            return Ok(true);
        }
        _ => return Ok(false),
    };
    fp(a, op, p, srcs, acc, legacy)?;
    Ok(true)
}

/// `D = VCC[lane] ? 2^32 (2^64 for f64) * fma : fma`; `DivFmas` is the always-scaled fused form; inputs never flush.
fn div_fmas(a: &mut Alu<'_>, p: Precision) -> R<()> {
    let args = [fsrc(a, 0, p)?, fsrc(a, 1, p)?, fsrc(a, 2, p)?];
    let mut m = a.fp_mode(p, p, &[0, 1, 2])?;
    m.flush_input = false;
    let vcc = a.read(Operand::Implicit(Implicit::Vcc), Ty::Mask)?;
    let on = a.mask(MaskOp::LaneBit, Ty::BOOL, &[vcc]);
    let ty = fty(p);
    let scaled = a.push(ty, Op::Fp(FpOp::DivFmas, Args::new(&args), m));
    let plain = a.push(ty, Op::Fp(FpOp::Fma, Args::new(&args), m));
    fout(
        a,
        p,
        Op::Select {
            condition: on,
            yes: scaled,
            no: plain,
        },
    )
}

/// `v_div_scale`: S0 names the scaled operand by register identity with S2 (numerator) or S1.
fn div_scale(a: &mut Alu<'_>, p: Precision) -> R<()> {
    let (s0, s1, s2) = (a.field(0)?, a.field(1)?, a.field(2)?);
    let numerator = match (s0 == s2, s0 == s1) {
        (true, false) => true,
        (false, true) => false,
        _ => return Err(a.refuse("v_div_scale without a statically named operand")),
    };
    let args = [fsrc(a, 0, p)?, fsrc(a, 1, p)?, fsrc(a, 2, p)?];
    let m = a.fp_mode(p, p, &[0, 1, 2])?;
    let flag_op = FpOp::DivScale {
        numerator,
        flag: true,
    };
    if a.role(&CARRY_ROLES).is_some() {
        let flag = a.push(Ty::BOOL, Op::Fp(flag_op, Args::new(&args), m));
        a.put_mask(&CARRY_ROLES, flag)?;
    }
    let op = FpOp::DivScale {
        numerator,
        flag: false,
    };
    fout(a, p, Op::Fp(op, Args::new(&args), m))
}

/// A packed 16-bit pair from a plain (VOP2) source: the whole 32-bit container, FP16 constants low.
fn packed_plain(a: &mut Alu<'_>, k: usize) -> R<ValueId> {
    Ok(match a.container(k, Enc::H16)? {
        Ok(x) => a.push(Ty::F16X2, Op::Bitcast(x)),
        Err(image) => a.konst(Ty::F16X2, u64::from(image)),
    })
}

fn float_pred(p: &str) -> Option<CmpOp> {
    Some(match p {
        "f" => CmpOp::False,
        "lt" => CmpOp::Lt,
        "eq" => CmpOp::Eq,
        "le" => CmpOp::Le,
        "gt" => CmpOp::Gt,
        "lg" => CmpOp::Lg,
        "ge" => CmpOp::Ge,
        "o" => CmpOp::Ordered,
        "u" => CmpOp::Unordered,
        "nge" => CmpOp::Nge,
        "nlg" => CmpOp::Nlg,
        "ngt" => CmpOp::Ngt,
        "nle" => CmpOp::Nle,
        "neq" => CmpOp::Neq,
        "nlt" => CmpOp::Nlt,
        "tru" => CmpOp::True,
        _ => return None,
    })
}

/// VOPC and VOP3 compares. `v_cmpx` fills only the compare result; A derives EXEC from it.
fn compare(a: &mut Alu<'_>) -> R<()> {
    if a.v.dpp.is_some() {
        return Err(a.refuse("DPP on a compare"));
    }
    let name = a.name;
    let rest = name
        .strip_prefix("v_cmpx_")
        .or_else(|| name.strip_prefix("v_cmp_"))
        .ok_or_else(|| a.refuse("a compare mnemonic"))?;
    let (pred, ty) = rest
        .rsplit_once('_')
        .ok_or_else(|| a.refuse("a compare mnemonic"))?;
    let b = if let Some(p) = prec(ty) {
        let x = fsrc(a, 0, p)?;
        if pred == "class" {
            let mask = a.src32(1, Ty::U32)?;
            let m = a.fp_mode(p, p, &[0])?;
            a.push(Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[x, mask]), m))
        } else {
            let op = float_pred(pred).ok_or_else(|| a.refuse("a float compare predicate"))?;
            let y = fsrc(a, 1, p)?;
            let m = a.fp_mode(p, p, &[0, 1])?;
            a.push(Ty::BOOL, Op::Fp(FpOp::Cmp(op), Args::new(&[x, y]), m))
        }
    } else {
        a.no_fp_mods()?;
        let op = scalar::int_pred(pred).ok_or_else(|| a.refuse("an integer compare predicate"))?;
        let signed = ty.starts_with('i');
        let (x, y) = match &ty[1..] {
            "16" => (a.src16(0, Ty::U16)?, a.src16(1, Ty::U16)?),
            "32" => (a.src32(0, Ty::U32)?, a.src32(1, Ty::U32)?),
            "64" => (a.src64(0, Ty::U64, signed)?, a.src64(1, Ty::U64, signed)?),
            _ => return Err(a.refuse("an integer compare width")),
        };
        a.cmp(op, signed, x, y)
    };
    if a.role(&CMP_ROLES).is_none() {
        return Err(a.refuse("a compare without a result definition"));
    }
    a.put_mask(&CMP_ROLES, b)
}

fn convert(a: &mut Alu<'_>) -> R<()> {
    use Precision::{Double as D, Half as H, Single as S};
    let name = a.name;
    // v_cvt_pkrtz always truncates, whatever FP_ROUND holds.
    let cvt = |a: &mut Alu<'_>, op: CvtOp, args: &[ValueId], out: Precision, input: Precision| -> R<Op> {
        let rounds = op != CvtOp::PackRtz;
        let m = a.fp_mode_rounding(out, input, &[0, 1, 2], rounds)?;
        Ok(Op::Cvt(op, Args::new(args), m))
    };
    let int_in = |a: &mut Alu<'_>| a.no_int_input_mods();
    match name {
        "v_cvt_f32_f16" | "v_cvt_f16_f32" | "v_cvt_f32_f64" | "v_cvt_f64_f32" => {
            let (out, input) = match name {
                "v_cvt_f32_f16" => (S, H),
                "v_cvt_f16_f32" => (H, S),
                "v_cvt_f32_f64" => (S, D),
                _ => (D, S),
            };
            let x = fsrc(a, 0, input)?;
            let op = cvt(a, CvtOp::Float, &[x], out, input)?;
            fout(a, out, op)
        }
        "v_cvt_i32_f32" | "v_cvt_u32_f32" | "v_cvt_rpi_i32_f32" | "v_cvt_flr_i32_f32"
        | "v_cvt_i32_f64" | "v_cvt_u32_f64" => {
            let input = if name.ends_with("f64") { D } else { S };
            let round = if name.contains("rpi") {
                IntRound::Nearest
            } else if name.contains("flr") {
                IntRound::Floor
            } else {
                IntRound::Trunc
            };
            let signed = !name.contains("_u32_");
            let x = fsrc(a, 0, input)?;
            let op = cvt(a, CvtOp::ToInt { signed, round }, &[x], input, input)?;
            a.out32(Ty::U32, op)
        }
        "v_cvt_i16_f16" | "v_cvt_u16_f16" => {
            let x = fsrc(a, 0, H)?;
            let signed = name == "v_cvt_i16_f16";
            let op = cvt(
                a,
                CvtOp::ToInt {
                    signed,
                    round: IntRound::Trunc,
                },
                &[x],
                H,
                H,
            )?;
            a.out16(Ty::U16, op)
        }
        "v_cvt_f32_i32" | "v_cvt_f32_u32" | "v_cvt_f64_i32" | "v_cvt_f64_u32" => {
            int_in(a)?;
            let signed = name.ends_with("i32");
            let out = if name.contains("f64") { D } else { S };
            if out == D && (a.v.omod != 0 || a.v.clamp) {
                return Err(a.refuse("OMOD or clamp on an f64 integer conversion"));
            }
            let x = a.src32(0, Ty::U32)?;
            let op = cvt(a, CvtOp::FromInt { signed }, &[x], out, out)?;
            fout(a, out, op)
        }
        "v_cvt_f16_i16" | "v_cvt_f16_u16" => {
            int_in(a)?;
            let x = a.src16(0, Ty::U16)?;
            let op = cvt(
                a,
                CvtOp::FromInt {
                    signed: name.ends_with("i16"),
                },
                &[x],
                H,
                H,
            )?;
            a.out16(Ty::F16, op)
        }
        "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
            int_in(a)?;
            let byte = name.as_bytes()[name.len() - 1] - b'0';
            let x = a.src32(0, Ty::U32)?;
            let op = cvt(a, CvtOp::FromByte(byte), &[x], S, S)?;
            a.out32(Ty::F32, op)
        }
        "v_cvt_off_f32_i4" => {
            int_in(a)?;
            let x = a.src32(0, Ty::U32)?;
            let op = cvt(a, CvtOp::FromNibbleOffset, &[x], S, S)?;
            a.out32(Ty::F32, op)
        }
        "v_cvt_pkrtz_f16_f32" | "v_cvt_pknorm_i16_f32" | "v_cvt_pknorm_u16_f32" => {
            let x = fsrc(a, 0, S)?;
            let y = fsrc(a, 1, S)?;
            let (op, ty) = match name {
                "v_cvt_pkrtz_f16_f32" => (CvtOp::PackRtz, Ty::F16X2),
                n => (
                    CvtOp::PackNorm {
                        signed: n.contains("i16"),
                    },
                    Ty::U32,
                ),
            };
            let op = cvt(a, op, &[x, y], H, S)?;
            a.out32(ty, op)
        }
        "v_cvt_pknorm_i16_f16" | "v_cvt_pknorm_u16_f16" => {
            let x = fsrc(a, 0, H)?;
            let y = fsrc(a, 1, H)?;
            let signed = name.contains("i16_f16");
            let op = cvt(a, CvtOp::PackNorm { signed }, &[x, y], H, H)?;
            a.out32(Ty::U32, op)
        }
        "v_cvt_pk_u16_u32" | "v_cvt_pk_i16_i32" => {
            a.no_fp_mods()?;
            let x = a.src32(0, Ty::U32)?;
            let y = a.src32(1, Ty::U32)?;
            let signed = name.contains("i16");
            let op = cvt(a, CvtOp::PackInt { signed }, &[x, y], S, S)?;
            a.out32(Ty::U32, op)
        }
        "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16" => {
            let x = fsrc(a, 0, H)?;
            let zero = a.konst(Ty::F16, 0);
            let signed = name == "v_cvt_norm_i16_f16";
            let op = cvt(a, CvtOp::PackNorm { signed }, &[x, zero], H, H)?;
            let pair = a.push(Ty::U32, op);
            a.out16(Ty::U16, Op::Extract { value: pair, index: 0 })
        }
        "v_cvt_pk_u8_f32" => {
            if a.v.abs & 6 != 0 || a.v.neg & 6 != 0 {
                return Err(a.refuse("float modifiers on an integer operand"));
            }
            let x = fsrc(a, 0, S)?;
            let sel = a.src32(1, Ty::U32)?;
            let acc = a.src32(2, Ty::U32)?;
            let op = cvt(a, CvtOp::PackU8, &[x, sel, acc], S, S)?;
            a.out32(Ty::U32, op)
        }
        _ => Err(a.refuse("a conversion without arithmetic lowering")),
    }
}
