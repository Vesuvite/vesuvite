//! B: VOP3P packed arithmetic.
use super::super::ir::{
    Args, FpMode, FpOp, IntOp, MixDst, MixSel, MixSrc, Op, Precision, Ty, ValueId,
};
use super::super::lift_cfg::Operand;
use super::{Alu, Enc, R};
use crate::gfx10::Encoding;

/// A source dword: a register value, or the 32-bit image of a constant.
#[derive(Clone, Copy)]
enum Word {
    Reg(ValueId),
    Image(u32),
}

pub(super) fn lift(a: &mut Alu<'_>) -> R<()> {
    if a.enc != Encoding::Vop3p {
        if a.name != "v_pk_fmac_f16" {
            return Err(a.refuse("a packed lowering of a non-VOP3P opcode"));
        }
        if a.v.sdwa.is_some() {
            return Err(a.refuse("SDWA on a packed operation"));
        }
        return half2(a, FpOp::Fma);
    }
    match a.name {
        "v_pk_fma_f16" => half2(a, FpOp::Fma),
        "v_pk_add_f16" => half2(a, FpOp::Add),
        "v_pk_mul_f16" => half2(a, FpOp::Mul),
        "v_pk_min_f16" => half2(a, FpOp::Min),
        "v_pk_max_f16" => half2(a, FpOp::Max),
        "v_fma_mix_f32" => mix(a, MixDst::F32),
        "v_fma_mixlo_f16" => mix(a, MixDst::Lo16),
        "v_fma_mixhi_f16" => mix(a, MixDst::Hi16),
        "v_dot2_f32_f16" => dot2_f32(a),
        "v_dot2_i32_i16" | "v_dot2_u32_u16" | "v_dot4_i32_i8" | "v_dot4_u32_u8"
        | "v_dot8_u32_u4" => dot_int(a),
        _ => int16(a),
    }
}

/// Which half feeds the (low, high) result lane of source `k`; VOP2 `v_pk_fmac_f16` reads halves in place.
fn halves(a: &Alu<'_>, k: usize) -> (bool, bool) {
    if a.enc == Encoding::Vop3p {
        (a.v.opsel >> k & 1 != 0, a.v.opsel_hi >> k & 1 != 0)
    } else {
        (false, true)
    }
}

fn word(a: &mut Alu<'_>, k: usize, enc: Enc) -> R<Word> {
    Ok(match a.container(k, enc)? {
        Ok(x) => Word::Reg(x),
        Err(image) => Word::Image(image),
    })
}

fn half_bits(image: u32, high: bool) -> u64 {
    u64::from(image >> (16 * u32::from(high)) & 0xFFFF)
}

fn half_of(a: &mut Alu<'_>, w: Word, high: bool, ty: Ty) -> ValueId {
    match w {
        Word::Reg(x) => a.push(
            ty,
            Op::Extract {
                value: x,
                index: u8::from(high),
            },
        ),
        Word::Image(image) => a.konst(ty, half_bits(image, high)),
    }
}

/// Source `k` as one dword (`F16X2` for `F16` halves, else `U32`) with halves routed by `opsel`/`opsel_hi`.
fn pair(a: &mut Alu<'_>, k: usize, half: Ty) -> R<ValueId> {
    let (enc, ty) = if half == Ty::F16 {
        (Enc::H16, Ty::F16X2)
    } else {
        (Enc::I16, Ty::U32)
    };
    let (lo, hi) = halves(a, k);
    Ok(match word(a, k, enc)? {
        Word::Reg(x) if !lo && hi => a.reinterpret(x, Ty::U32, ty),
        Word::Image(image) => a.konst(ty, half_bits(image, lo) | half_bits(image, hi) << 16),
        w => {
            let l = half_of(a, w, lo, half);
            let h = half_of(a, w, hi, half);
            a.push(ty, Op::Compose(vec![l, h]))
        }
    })
}

/// The (low, high) result-lane inputs of 16-bit integer source `k`.
fn lanes(a: &mut Alu<'_>, k: usize) -> R<[ValueId; 2]> {
    let (lo, hi) = halves(a, k);
    let w = word(a, k, Enc::I16)?;
    Ok([half_of(a, w, lo, Ty::U16), half_of(a, w, hi, Ty::U16)])
}

fn no_int_mods(a: &Alu<'_>) -> R<()> {
    if a.v.neg != 0 || a.v.neg_hi != 0 {
        Err(a.refuse("float modifiers on an integer operation"))
    } else {
        Ok(())
    }
}

/// A 32-bit operand reads its whole dword; a half select on it has no defined meaning.
fn whole_dword(a: &Alu<'_>, k: usize) -> R<()> {
    if a.enc == Encoding::Vop3p && a.v.opsel >> k & 1 != 0 {
        Err(a.refuse("a half select on a 32-bit operand"))
    } else {
        Ok(())
    }
}

/// Packed FP16: `neg` negates the low lane and `neg_hi` the high lane; VOP2 `v_pk_fmac_f16` accumulates into D.
fn half2(a: &mut Alu<'_>, op: FpOp) -> R<()> {
    const SRCS: [usize; 3] = [0, 1, 2];
    let mut args = [ValueId(0); 3];
    let mut n = 0;
    for k in 0..a.nsrc() {
        args[n] = pair(a, k, Ty::F16)?;
        n += 1;
    }
    if a.enc != Encoding::Vop3p {
        args[n] = a.old(Ty::F16X2)?;
        n += 1;
    }
    let mut m = a.fp_mode(Precision::PackedHalf, Precision::PackedHalf, &SRCS[..n])?;
    for (k, neg) in m.negate_hi.iter_mut().enumerate().take(n) {
        *neg = a.v.neg_hi >> k & 1 != 0;
    }
    a.out32(Ty::F16X2, Op::Fp(op, Args::new(&args[..n]), m))
}

/// `v_fma_mix*`: `opsel_hi` picks an F16 source (`opsel` its half), `neg_hi` is abs and `neg` negate.
fn mix(a: &mut Alu<'_>, dst: MixDst) -> R<()> {
    let mut src = [MixSrc::F32; 3];
    let mut args = [ValueId(0); 3];
    for k in 0..3 {
        if a.v.opsel_hi >> k & 1 != 0 {
            src[k] = if a.v.opsel >> k & 1 != 0 {
                MixSrc::Hi16
            } else {
                MixSrc::Lo16
            };
            args[k] = match word(a, k, Enc::H16)? {
                Word::Reg(x) => x,
                Word::Image(image) => a.konst(Ty::U32, u64::from(image)),
            };
        } else {
            args[k] = a.src32(k, Ty::F32)?;
        }
    }
    let single = src.contains(&MixSrc::F32);
    let (flush32, flush_half) = a.mixed_input_flush(single, src.iter().any(|&s| s != MixSrc::F32))?;
    let (out, ty) = match dst {
        MixDst::F32 => (Precision::Single, Ty::F32),
        MixDst::Lo16 | MixDst::Hi16 => (Precision::Half, Ty::F16),
    };
    let mut m = a.fp_mode(out, out, &[0, 1, 2])?;
    m.flush_input = flush32;
    for (k, abs) in m.absolute.iter_mut().enumerate() {
        *abs = a.v.neg_hi >> k & 1 != 0;
    }
    let op = Op::Fp(FpOp::FmaMix(MixSel { src, dst, flush_half }), Args::new(&args), m);
    let high = match dst {
        MixDst::F32 => return a.out32(ty, op),
        MixDst::Lo16 => false,
        MixDst::Hi16 => true,
    };
    if !a.wants(Operand::Dst(0)) {
        return Ok(());
    }
    let r = a.push(ty, op);
    let bits = a.reinterpret(r, Ty::F16, Ty::U16);
    let old = a.old(Ty::U32)?;
    let keep = a.push(
        Ty::U16,
        Op::Extract {
            value: old,
            index: u8::from(!high),
        },
    );
    let parts = if high { vec![keep, bits] } else { vec![bits, keep] };
    a.out32(Ty::U32, Op::Compose(parts))
}

/// `D.f32 = S0.lo*S1.lo + S0.hi*S1.hi + S2.f32` with per-lane negates on the halves.
fn dot2_f32(a: &mut Alu<'_>) -> R<()> {
    whole_dword(a, 2)?;
    if a.v.neg_hi >> 2 & 1 != 0 {
        return Err(a.refuse("a high-half negate on a 32-bit operand"));
    }
    let x = pair(a, 0, Ty::F16)?;
    let y = pair(a, 1, Ty::F16)?;
    let acc = a.src32(2, Ty::F32)?;
    let (op, mut m) = dot2_site(a)?;
    for (k, n) in m.negate_hi.iter_mut().enumerate().take(2) {
        *n = a.v.neg_hi >> k & 1 != 0;
    }
    a.out32(Ty::F32, Op::Fp(op, Args::new(&[x, y, acc]), m))
}

/// `v_dot2(c)_f32_f16`: the f32 accumulator flushes by MODE FP32 input flush, the f16 halves by FP16.
pub(super) fn dot2_site(a: &Alu<'_>) -> R<(FpOp, FpMode)> {
    let (flush32, flush_half) = a.mixed_input_flush(true, true)?;
    let mut m = a.fp_mode(Precision::Single, Precision::Single, &[0, 1, 2])?;
    m.flush_input = flush32;
    Ok((FpOp::Dot2 { flush_half }, m))
}

/// Integer dot products into a 32-bit accumulator; `clamp` saturates the sum.
fn dot_int(a: &mut Alu<'_>) -> R<()> {
    no_int_mods(a)?;
    let (elem_bits, signed) = match a.name {
        "v_dot2_i32_i16" => (16, true),
        "v_dot2_u32_u16" => (16, false),
        "v_dot4_i32_i8" => (8, true),
        "v_dot4_u32_u8" => (8, false),
        _ => (4, false),
    };
    let (x, y) = if elem_bits == 16 {
        (pair(a, 0, Ty::U16)?, pair(a, 1, Ty::U16)?)
    } else {
        whole_dword(a, 0)?;
        whole_dword(a, 1)?;
        (a.src32(0, Ty::U32)?, a.src32(1, Ty::U32)?)
    };
    whole_dword(a, 2)?;
    let acc = a.src32(2, Ty::U32)?;
    let op = IntOp::Dot {
        elem_bits,
        signed,
        clamp: a.v.clamp,
    };
    a.out32(Ty::U32, Op::Int(op, Args::new(&[x, y, acc])))
}

/// `v_pk_*_{i16,u16,b16}`: each result lane computed on its routed halves; `clamp` saturates add/sub.
fn int16(a: &mut Alu<'_>) -> R<()> {
    use IntOp as I;
    no_int_mods(a)?;
    let name = a.name;
    let signed = name.ends_with("_i16");
    let clamp = a.v.clamp;
    let wrap = |a: &Alu<'_>, op: IntOp| {
        if clamp {
            Err(a.refuse("a clamped packed integer operation that wraps"))
        } else {
            Ok(op)
        }
    };
    enum Shape {
        Bin(IntOp),
        Shift(IntOp),
        Mad,
    }
    let shape = match name {
        "v_pk_add_i16" | "v_pk_add_u16" if clamp => Shape::Bin(I::AddSat { signed }),
        "v_pk_add_i16" | "v_pk_add_u16" => Shape::Bin(I::Add),
        "v_pk_sub_i16" | "v_pk_sub_u16" if clamp => Shape::Bin(I::SubSat { signed }),
        "v_pk_sub_i16" | "v_pk_sub_u16" => Shape::Bin(I::Sub),
        "v_pk_mul_lo_u16" => Shape::Bin(wrap(a, I::Mul)?),
        "v_pk_min_i16" | "v_pk_min_u16" => Shape::Bin(I::Min { signed }),
        "v_pk_max_i16" | "v_pk_max_u16" => Shape::Bin(I::Max { signed }),
        "v_pk_lshlrev_b16" => Shape::Shift(wrap(a, I::Shl)?),
        "v_pk_lshrrev_b16" => Shape::Shift(wrap(a, I::Lshr)?),
        "v_pk_ashrrev_i16" => Shape::Shift(wrap(a, I::Ashr)?),
        "v_pk_mad_i16" | "v_pk_mad_u16" => {
            wrap(a, I::Add)?;
            Shape::Mad
        }
        _ => return Err(a.refuse("a VOP3P opcode without arithmetic lowering")),
    };
    let need = if matches!(shape, Shape::Mad) { 3 } else { 2 };
    if a.nsrc() != need {
        return Err(a.refuse("a packed integer operation with the wrong source count"));
    }
    let mut srcs = [[ValueId(0); 2]; 3];
    for k in 0..need {
        srcs[k] = lanes(a, k)?;
    }
    let mut out = Vec::with_capacity(2);
    for l in 0..2 {
        let (x, y) = (srcs[0][l], srcs[1][l]);
        let r = match shape {
            Shape::Bin(op) => a.int(op, Ty::U16, &[x, y]),
            Shape::Shift(op) => {
                let m = a.konst(Ty::U16, 15);
                let n = a.int(I::And, Ty::U16, &[x, m]);
                a.int(op, Ty::U16, &[y, n])
            }
            Shape::Mad => {
                let z = srcs[2][l];
                let p = a.int(I::Mul, Ty::U16, &[x, y]);
                a.int(I::Add, Ty::U16, &[p, z])
            }
        };
        out.push(r);
    }
    a.out32(Ty::U32, Op::Compose(out))
}

#[cfg(test)]
mod tests {
    use super::super::harness::{Asm, DST, Lifted};
    use super::*;
    use crate::v2::lift_cfg::ModeState;

    fn vop3p(name: &'static str, f: impl FnOnce(&mut Asm)) -> Lifted {
        Asm::new(Encoding::Vop3p, name)
            .with(f)
            .site()
            .lift()
            .unwrap_or_else(|e| panic!("{name}: {e:?}"))
    }

    fn fp(l: &Lifted, v: ValueId) -> (FpOp, Vec<ValueId>, FpMode) {
        match l.op(v) {
            Op::Fp(op, args, m) => (*op, args.as_slice().to_vec(), *m),
            other => panic!("not an FP op: {other:?}"),
        }
    }

    /// `(index of the low lane's half, index of the high lane's half)` of a routed register pair.
    fn routed(l: &Lifted, x: ValueId) -> Option<(u8, u8)> {
        let Op::Compose(parts) = l.op(x) else {
            return matches!(l.op(x), Op::Bitcast(_)).then_some((0, 1));
        };
        let idx = |p: ValueId| match l.op(p) {
            Op::Extract { index, .. } => *index,
            other => panic!("not a half: {other:?}"),
        };
        Some((idx(parts[0]), idx(parts[1])))
    }

    #[test]
    fn pk_fma_f16_routes_halves_and_splits_negates() {
        let l = vop3p("v_pk_fma_f16", |a| {
            a.opsel = 0b001;
            a.opsel_hi = 0b110;
            a.neg = 0b010;
            a.neg_hi = 0b100;
            a.clamp = true;
        });
        let (op, args, m) = fp(&l, l.def(DST));
        assert_eq!(op, FpOp::Fma);
        assert_eq!(l.ty(l.def(DST)), Ty::F16X2);
        assert_eq!(m.precision, Precision::PackedHalf);
        assert_eq!(m.negate, [false, true, false]);
        assert_eq!(m.negate_hi, [false, false, true]);
        assert_eq!(m.absolute, [false; 3]);
        assert!(m.clamp);
        assert_eq!(routed(&l, args[0]), Some((1, 0)));
        assert_eq!(routed(&l, args[1]), Some((0, 1)));
        assert_eq!(routed(&l, args[2]), Some((0, 1)));
        assert!(args.iter().all(|&x| l.ty(x) == Ty::F16X2));
    }

    #[test]
    fn pk_mul_f16_opsel_hi_clear_broadcasts_the_low_half() {
        let l = vop3p("v_pk_mul_f16", |a| {
            a.opsel = 0b10;
            a.opsel_hi = 0b000;
        });
        let (op, args, m) = fp(&l, l.def(DST));
        assert_eq!(op, FpOp::Mul);
        assert_eq!(routed(&l, args[0]), Some((0, 0)));
        assert_eq!(routed(&l, args[1]), Some((1, 0)));
        assert!(!m.clamp && m.negate_hi == [false; 3]);
    }

    #[test]
    fn pk_add_f16_inline_constant_halves_follow_opsel_hi() {
        let one = |opsel_hi: u8| {
            let l = vop3p("v_pk_add_f16", |a| {
                a.src[1] = 242;
                a.opsel_hi = opsel_hi;
                a.neg_hi = 0b01;
            });
            let (op, args, m) = fp(&l, l.def(DST));
            assert_eq!(op, FpOp::Add);
            assert_eq!(m.negate_hi, [true, false, false]);
            l.bits(args[1]).expect("constant pair")
        };
        assert_eq!(one(0b11), 0x0000_3C00);
        assert_eq!(one(0b01), 0x3C00_3C00);
    }

    #[test]
    fn fma_mix_f32_selects_sources_and_maps_neg_hi_to_abs() {
        let l = vop3p("v_fma_mix_f32", |a| {
            a.opsel_hi = 0b101;
            a.opsel = 0b100;
            a.neg = 0b001;
            a.neg_hi = 0b010;
            a.clamp = true;
        });
        let dst = l.def(DST);
        let (op, args, m) = fp(&l, dst);
        assert_eq!(
            op,
            FpOp::FmaMix(MixSel {
                src: [MixSrc::Lo16, MixSrc::F32, MixSrc::Hi16],
                dst: MixDst::F32,
                flush_half: false,
            })
        );
        assert_eq!(l.ty(dst), Ty::F32);
        assert_eq!(m.precision, Precision::Single);
        assert_eq!(m.negate, [true, false, false]);
        assert_eq!(m.absolute, [false, true, false]);
        assert!(m.clamp);
        assert_eq!(l.ty(args[0]), Ty::U32);
        assert_eq!(l.ty(args[1]), Ty::F32);
    }

    /// `(f32 input flush, f16 input flush)` of the mixed-precision op defining `DST`.
    fn mixed_flush(name: &'static str, enc: Encoding, mode: ModeState, f: impl FnOnce(&mut Asm)) -> (bool, bool) {
        let mut site = Asm::new(enc, name).with(f).site();
        site.mode = mode;
        let l = site.lift().unwrap_or_else(|e| panic!("{name}: {e:?}"));
        match fp(&l, l.def(DST)) {
            (FpOp::FmaMix(sel), _, m) => (m.flush_input, sel.flush_half),
            (FpOp::Dot2 { flush_half }, _, m) => (m.flush_input, flush_half),
            other => panic!("{name}: {other:?}"),
        }
    }

    #[test]
    fn console_entry_flushes_f32_mixed_sources_and_keeps_f16_ones() {
        let entry = ModeState::CONSOLE_ENTRY;
        let mix = |a: &mut Asm| a.opsel_hi = 0b101;
        let ops = [
            ("v_fma_mix_f32", Encoding::Vop3p),
            ("v_dot2_f32_f16", Encoding::Vop3p),
            ("v_dot2c_f32_f16", Encoding::Vop2),
        ];
        for (name, enc) in ops {
            let f = |a: &mut Asm| if name == "v_fma_mix_f32" { mix(a) };
            assert_eq!(mixed_flush(name, enc, entry, f), (true, false), "{name} under 0xC0");
            let flush16 = entry.setreg(6 << 6 | 1 << 11 | 1, 0).unwrap();
            assert_eq!(mixed_flush(name, enc, flush16, f), (true, true), "{name} with FP16 flush");
            let keep32 = entry.setreg(4 << 6 | 1 << 11 | 1, 3).unwrap();
            assert_eq!(mixed_flush(name, enc, keep32, f), (false, false), "{name} with FP32 preserve");
        }
        let all_f32 = mixed_flush("v_fma_mix_f32", Encoding::Vop3p, entry, |a| a.opsel_hi = 0);
        assert_eq!(all_f32, (true, false), "no f16 source reads no FP16 flush");
        let all_f16 = mixed_flush("v_fma_mix_f32", Encoding::Vop3p, entry, |a| a.opsel_hi = 0b111);
        assert_eq!(all_f16, (false, false), "no f32 source reads no FP32 flush");
    }

    #[test]
    fn fma_mixlo_and_mixhi_keep_the_other_half_of_d() {
        for (name, dst, high) in [
            ("v_fma_mixlo_f16", MixDst::Lo16, false),
            ("v_fma_mixhi_f16", MixDst::Hi16, true),
        ] {
            let l = vop3p(name, |a| {
                a.opsel_hi = 0b111;
                a.opsel = 0b011;
            });
            let Op::Compose(parts) = l.dst() else {
                panic!("{name}: not a merged dword");
            };
            let (keep, new) = if high {
                (parts[0], parts[1])
            } else {
                (parts[1], parts[0])
            };
            match l.op(keep) {
                Op::Extract { value, index } => {
                    assert_eq!(*index, u8::from(!high), "{name}");
                    assert!(l.input(*value).is_some(), "{name}: old D");
                }
                other => panic!("{name}: kept half {other:?}"),
            }
            let (op, _, m) = fp(&l, l.source(new));
            assert_eq!(
                op,
                FpOp::FmaMix(MixSel {
                    src: [MixSrc::Hi16, MixSrc::Hi16, MixSrc::Lo16],
                    dst,
                    flush_half: false,
                }),
                "{name}"
            );
            assert_eq!(m.precision, Precision::Half, "{name}");
        }
    }

    #[test]
    fn pk_add_u16_clamp_saturates_each_routed_lane() {
        let l = vop3p("v_pk_add_u16", |a| {
            a.opsel = 0b01;
            a.opsel_hi = 0b10;
            a.clamp = true;
        });
        let Op::Compose(parts) = l.dst() else {
            panic!("not a packed result");
        };
        for (lane, &p) in parts.iter().enumerate() {
            let Op::Int(op, args) = l.op(p) else {
                panic!("lane {lane}: not integer");
            };
            assert_eq!(*op, IntOp::AddSat { signed: false });
            let half = |x: ValueId| match l.op(x) {
                Op::Extract { index, .. } => *index,
                other => panic!("{other:?}"),
            };
            assert_eq!(half(args.as_slice()[0]), if lane == 0 { 1 } else { 0 });
            assert_eq!(half(args.as_slice()[1]), if lane == 0 { 0 } else { 1 });
        }
        assert!(Asm::new(Encoding::Vop3p, "v_pk_mul_lo_u16")
            .with(|a| a.clamp = true)
            .site()
            .lift()
            .is_err());
    }
}
