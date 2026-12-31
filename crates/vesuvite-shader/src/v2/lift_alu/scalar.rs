//! B: SALU arithmetic.
mod sopc_bits;
#[cfg(test)]
mod tests;

pub(super) use sopc_bits::{flbit, int_pred};

use super::super::ir::{Args, CmpOp, IntOp, Op, Ty, ValueId};
use super::super::lift_cfg::{DefClass, Operand};
use super::{Alu, R};
use crate::gfx10::Encoding;
use sopc_bits::{find_lsb64, flbit64, halves, mask_class, quads, sopc, sopk};

const DST: Operand = Operand::Dst(0);

pub(super) fn lift(a: &mut Alu<'_>) -> R<()> {
    let name = a.name;
    if matches!(name, "s_setreg_b32" | "s_setreg_imm32_b32")
        || name.contains("saveexec")
        || name.contains("wrexec")
        || matches!(
            name,
            "s_getpc_b64" | "s_setpc_b64" | "s_swappc_b64" | "s_rfe_b64" | "s_call_b64"
        )
    {
        return Err(a.refuse("control, EXEC and MODE writes are A's"));
    }
    if a.owned(DST).is_some_and(|d| d.class == DefClass::Mask) {
        return mask_class(a);
    }
    match a.enc {
        Encoding::Sopc => sopc(a),
        Encoding::Sopk => sopk(a),
        Encoding::Sop1 => sop1(a),
        _ => sop2(a),
    }
}

fn wide(name: &str) -> bool {
    name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64")
}

fn ity(w: bool) -> Ty {
    if w { Ty::U64 } else { Ty::U32 }
}

fn src(a: &mut Alu<'_>, k: usize, w: bool, signed: bool) -> R<ValueId> {
    if w {
        a.src64(k, Ty::U64, signed)
    } else {
        a.src32(k, Ty::U32)
    }
}

/// D = `op`, SCC = D != 0.
fn with_scc(a: &mut Alu<'_>, ty: Ty, op: Op) -> R<()> {
    if !a.wants_scc() {
        return a.put(DST, ty, op);
    }
    let d = a.produce(DST, ty, op)?;
    let scc = a.nonzero(ty, d);
    a.put_scc(scc)
}

fn bin(a: &mut Alu<'_>, op: IntOp, w: bool, signed: bool) -> R<(ValueId, ValueId, Op)> {
    let x = src(a, 0, w, signed)?;
    let y = src(a, 1, w, signed)?;
    Ok((x, y, Op::Int(op, Args::new(&[x, y]))))
}

fn shift_amount(a: &mut Alu<'_>, k: usize, w: bool) -> R<ValueId> {
    let s = a.src32(k, Ty::U32)?;
    let m = a.konst(Ty::U32, if w { 63 } else { 31 });
    Ok(a.int(IntOp::And, Ty::U32, &[s, m]))
}

fn sop2(a: &mut Alu<'_>) -> R<()> {
    let name = a.name;
    let w = wide(name);
    let ty = ity(w);
    match name {
        "s_add_u32" | "s_sub_u32" => {
            let add = name == "s_add_u32";
            let (x, y, op) = bin(a, if add { IntOp::Add } else { IntOp::Sub }, false, false)?;
            a.put(DST, Ty::U32, op)?;
            let flag = if add { IntOp::CarryOut } else { IntOp::BorrowOut };
            a.put_scc(Op::Int(flag, Args::new(&[x, y])))
        }
        "s_addc_u32" | "s_subb_u32" => {
            let add = name == "s_addc_u32";
            let x = a.src32(0, Ty::U32)?;
            let y = a.src32(1, Ty::U32)?;
            let c = a.scc()?;
            let (op, flag) = if add {
                (IntOp::AddCarry, IntOp::CarryOutWith)
            } else {
                (IntOp::SubBorrow, IntOp::BorrowOutWith)
            };
            a.put(DST, Ty::U32, Op::Int(op, Args::new(&[x, y, c])))?;
            a.put_scc(Op::Int(flag, Args::new(&[x, y, c])))
        }
        "s_add_i32" | "s_sub_i32" => {
            let add = name == "s_add_i32";
            let (x, y, op) = bin(a, if add { IntOp::Add } else { IntOp::Sub }, false, true)?;
            let d = a.produce(DST, Ty::U32, op)?;
            if a.wants_scc() {
                let ovf = signed_overflow(a, add, x, y, d);
                a.put_scc(ovf)?;
            }
            Ok(())
        }
        "s_min_i32" | "s_min_u32" | "s_max_i32" | "s_max_u32" => {
            let signed = name.ends_with("i32");
            let min = name.starts_with("s_min");
            let op = if min {
                IntOp::Min { signed }
            } else {
                IntOp::Max { signed }
            };
            let (x, y, op) = bin(a, op, false, signed)?;
            a.put(DST, Ty::U32, op)?;
            let cmp = if min { CmpOp::Lt } else { CmpOp::Gt };
            a.put_scc(Op::Int(IntOp::Cmp { op: cmp, signed }, Args::new(&[x, y])))
        }
        "s_cselect_b32" | "s_cselect_b64" => {
            let x = src(a, 0, w, false)?;
            let y = src(a, 1, w, false)?;
            let c = a.scc()?;
            a.put(
                DST,
                ty,
                Op::Select {
                    condition: c,
                    yes: x,
                    no: y,
                },
            )
        }
        "s_lshl_b32" | "s_lshl_b64" | "s_lshr_b32" | "s_lshr_b64" | "s_ashr_i32"
        | "s_ashr_i64" => {
            let x = src(a, 0, w, false)?;
            let s = shift_amount(a, 1, w)?;
            let op = match &name[..6] {
                "s_lshl" => IntOp::Shl,
                "s_lshr" => IntOp::Lshr,
                _ => IntOp::Ashr,
            };
            with_scc(a, ty, Op::Int(op, Args::new(&[x, s])))
        }
        "s_bfm_b32" => {
            let (_, _, op) = bin(a, IntOp::Bfm, false, false)?;
            a.put(DST, Ty::U32, op)
        }
        "s_bfm_b64" => {
            let n = shift_amount(a, 0, true)?;
            let s = shift_amount(a, 1, true)?;
            let one = a.konst(Ty::U64, 1);
            let t = a.int(IntOp::Shl, Ty::U64, &[one, n]);
            let m = a.int(IntOp::Sub, Ty::U64, &[t, one]);
            a.put(DST, Ty::U64, Op::Int(IntOp::Shl, Args::new(&[m, s])))
        }
        "s_mul_i32" => {
            let (_, _, op) = bin(a, IntOp::Mul, false, true)?;
            a.put(DST, Ty::U32, op)
        }
        "s_mul_hi_u32" | "s_mul_hi_i32" => {
            let signed = name.ends_with("i32");
            let (_, _, op) = bin(a, IntOp::MulHi { signed }, false, signed)?;
            a.put(DST, Ty::U32, op)
        }
        "s_bfe_u32" | "s_bfe_i32" | "s_bfe_u64" | "s_bfe_i64" => {
            let signed = name.contains("_i");
            let x = src(a, 0, w, signed)?;
            let op = bfe(a, x, w, signed)?;
            with_scc(a, ty, op)
        }
        "s_absdiff_i32" => {
            let (_, _, op) = bin(a, IntOp::Sub, false, true)?;
            let d = a.push(Ty::U32, op);
            let op = abs(a, d);
            with_scc(a, Ty::U32, op)
        }
        "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
            let n = u64::from(name.as_bytes()[6] - b'0');
            let x = a.src32(0, Ty::U32)?;
            let y = a.src32(1, Ty::U32)?;
            let k = a.konst(Ty::U32, n);
            let t = a.int(IntOp::Shl, Ty::U32, &[x, k]);
            a.put(DST, Ty::U32, Op::Int(IntOp::Add, Args::new(&[t, y])))?;
            if a.wants_scc() {
                let back = a.konst(Ty::U32, 32 - n);
                let lost = a.int(IntOp::Lshr, Ty::U32, &[x, back]);
                let carry = a.int(IntOp::CarryOut, Ty::BOOL, &[t, y]);
                let carry = a.b2u(carry);
                let any = a.int(IntOp::Or, Ty::U32, &[lost, carry]);
                let scc = a.nonzero(Ty::U32, any);
                a.put_scc(scc)?;
            }
            Ok(())
        }
        "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hh_b32_b16" => {
            let hi = name.as_bytes();
            let (h0, h1) = (hi[7] == b'h', hi[8] == b'h');
            let x = a.src32(0, Ty::U32)?;
            let y = a.src32(1, Ty::U32)?;
            let lo = a.push(
                Ty::U16,
                Op::Extract {
                    value: x,
                    index: u8::from(h0),
                },
            );
            let up = a.push(
                Ty::U16,
                Op::Extract {
                    value: y,
                    index: u8::from(h1),
                },
            );
            a.put(DST, Ty::U32, Op::Compose(vec![lo, up]))
        }
        _ => {
            let op = match name.trim_end_matches("_b32").trim_end_matches("_b64") {
                "s_and" => IntOp::And,
                "s_or" => IntOp::Or,
                "s_xor" => IntOp::Xor,
                "s_andn2" => IntOp::AndN2,
                "s_orn2" => IntOp::OrN2,
                "s_nand" => IntOp::Nand,
                "s_nor" => IntOp::Nor,
                "s_xnor" => IntOp::Xnor,
                _ => return Err(a.refuse("an SOP2 opcode without arithmetic lowering")),
            };
            let (_, _, op) = bin(a, op, w, false)?;
            with_scc(a, ty, op)
        }
    }
}

/// SCC of `s_add_i32`/`s_sub_i32`/`s_addk_i32`: the sign of the two's-complement overflow term.
fn signed_overflow(a: &mut Alu<'_>, add: bool, x: ValueId, y: ValueId, d: ValueId) -> Op {
    let (p, q) = if add {
        (
            a.int(IntOp::Xor, Ty::U32, &[x, d]),
            a.int(IntOp::Xor, Ty::U32, &[y, d]),
        )
    } else {
        (
            a.int(IntOp::Xor, Ty::U32, &[x, y]),
            a.int(IntOp::Xor, Ty::U32, &[x, d]),
        )
    };
    let t = a.int(IntOp::And, Ty::U32, &[p, q]);
    let zero = a.konst(Ty::U32, 0);
    Op::Int(
        IntOp::Cmp {
            op: CmpOp::Lt,
            signed: true,
        },
        Args::new(&[t, zero]),
    )
}

fn abs(a: &mut Alu<'_>, x: ValueId) -> Op {
    let zero = a.konst(Ty::U32, 0);
    let neg = a.int(IntOp::Sub, Ty::U32, &[zero, x]);
    let lt = a.cmp(CmpOp::Lt, true, x, zero);
    Op::Select {
        condition: lt,
        yes: neg,
        no: x,
    }
}

/// `s_bfe_*`: S1 = {width[22:16], offset[4:0] (5:0 for 64-bit)}; widths reaching the top are shifts.
fn bfe(a: &mut Alu<'_>, x: ValueId, w: bool, signed: bool) -> R<Op> {
    let bits: u64 = if w { 64 } else { 32 };
    let ty = ity(w);
    let f = a.field(1)?;
    if let Some(s1) = super::constant(f, super::Enc::B32).map_err(|e| a.refuse(e))? {
        let off = s1 & (bits - 1);
        let width = s1 >> 16 & 127;
        let fill = if signed { IntOp::Ashr } else { IntOp::Lshr };
        return Ok(if width == 0 {
            Op::Bits(0)
        } else if off + width >= bits {
            let k = a.konst(Ty::U32, off);
            Op::Int(fill, Args::new(&[x, k]))
        } else if !w {
            let (o, n) = (a.konst(Ty::U32, off), a.konst(Ty::U32, width));
            Op::Int(IntOp::Bfe { signed }, Args::new(&[x, o, n]))
        } else {
            let up = a.konst(Ty::U32, bits - off - width);
            let down = a.konst(Ty::U32, bits - width);
            let t = a.int(IntOp::Shl, ty, &[x, up]);
            Op::Int(fill, Args::new(&[t, down]))
        });
    }
    let s1 = a.src32(1, Ty::U32)?;
    let (m_off, c16, c127, top) = (
        a.konst(Ty::U32, bits - 1),
        a.konst(Ty::U32, 16),
        a.konst(Ty::U32, 127),
        a.konst(Ty::U32, bits),
    );
    let off = a.int(IntOp::And, Ty::U32, &[s1, m_off]);
    let width = a.int(IntOp::Lshr, Ty::U32, &[s1, c16]);
    let width = a.int(IntOp::And, Ty::U32, &[width, c127]);
    let width = a.int(IntOp::Min { signed: false }, Ty::U32, &[width, top]);
    let fill = if signed { IntOp::Ashr } else { IntOp::Lshr };
    // A field reaching the top keeps the fill bits of this shift (gap 0).
    let shifted = a.int(fill, ty, &[x, off]);
    let gap = a.int(IntOp::Sub, Ty::U32, &[top, width]);
    let gap = a.int(IntOp::And, Ty::U32, &[gap, m_off]);
    let t = a.int(IntOp::Shl, ty, &[shifted, gap]);
    let field = a.int(fill, ty, &[t, gap]);
    let zero = a.konst(Ty::U32, 0);
    let empty = a.cmp(CmpOp::Eq, false, width, zero);
    let zero_d = a.konst(ty, 0);
    Ok(Op::Select {
        condition: empty,
        yes: zero_d,
        no: field,
    })
}

fn sop1(a: &mut Alu<'_>) -> R<()> {
    let name = a.name;
    let w = wide(name);
    let ty = ity(w);
    match name {
        "s_mov_b32" | "s_mov_b64" | "s_mov_fed_b32" | "s_movrels_b32" | "s_movrels_b64"
        | "s_movreld_b32" | "s_movreld_b64" => {
            let f = a.field(0)?;
            let enc = if w { super::Enc::U64 } else { super::Enc::B32 };
            match super::constant(f, enc).map_err(|e| a.refuse(e))? {
                Some(bits) => a.put(DST, ty, Op::Bits(bits)),
                None => {
                    let x = src(a, 0, w, false)?;
                    a.put(DST, ty, Op::Bitcast(x))
                }
            }
        }
        "s_cmov_b32" | "s_cmov_b64" => {
            let x = src(a, 0, w, false)?;
            let c = a.scc()?;
            let old = a.old(ty)?;
            a.put(
                DST,
                ty,
                Op::Select {
                    condition: c,
                    yes: x,
                    no: old,
                },
            )
        }
        "s_not_b32" | "s_not_b64" => {
            let x = src(a, 0, w, false)?;
            with_scc(a, ty, Op::Int(IntOp::Not, Args::new(&[x])))
        }
        "s_wqm_b32" | "s_wqm_b64" => {
            let x = src(a, 0, w, false)?;
            let op = quads(a, x, w, true);
            with_scc(a, ty, op)
        }
        "s_quadmask_b32" | "s_quadmask_b64" => {
            let x = src(a, 0, w, false)?;
            let op = quads(a, x, w, false);
            with_scc(a, ty, op)
        }
        "s_brev_b32" => {
            let x = src(a, 0, w, false)?;
            a.put(DST, ty, Op::Int(IntOp::BitReverse, Args::new(&[x])))
        }
        "s_brev_b64" => {
            let (lo, hi) = halves(a, false)?;
            let lo = a.int(IntOp::BitReverse, Ty::U32, &[lo]);
            let hi = a.int(IntOp::BitReverse, Ty::U32, &[hi]);
            a.put(DST, Ty::U64, Op::Compose(vec![hi, lo]))
        }
        "s_bcnt0_i32_b32" | "s_bcnt1_i32_b32" => {
            let x = src(a, 0, w, false)?;
            let x = if name.starts_with("s_bcnt0") {
                a.int(IntOp::Not, ty, &[x])
            } else {
                x
            };
            with_scc(a, Ty::U32, Op::Int(IntOp::PopCount, Args::new(&[x])))
        }
        "s_bcnt0_i32_b64" | "s_bcnt1_i32_b64" => {
            let (lo, hi) = halves(a, name.starts_with("s_bcnt0"))?;
            let lo = a.int(IntOp::PopCount, Ty::U32, &[lo]);
            let hi = a.int(IntOp::PopCount, Ty::U32, &[hi]);
            with_scc(a, Ty::U32, Op::Int(IntOp::Add, Args::new(&[lo, hi])))
        }
        "s_ff0_i32_b32" | "s_ff1_i32_b32" => {
            let x = src(a, 0, w, false)?;
            let x = if name.starts_with("s_ff0") {
                a.int(IntOp::Not, ty, &[x])
            } else {
                x
            };
            a.put(DST, Ty::U32, Op::Int(IntOp::FindLsb, Args::new(&[x])))
        }
        "s_ff0_i32_b64" | "s_ff1_i32_b64" => {
            let (lo, hi) = halves(a, name.starts_with("s_ff0"))?;
            let op = find_lsb64(a, lo, hi);
            a.put(DST, Ty::U32, op)
        }
        "s_flbit_i32_b32" | "s_flbit_i32" => {
            let signed = name == "s_flbit_i32";
            let x = src(a, 0, w, signed)?;
            let op = flbit(a, x, 32, signed);
            a.put(DST, Ty::U32, op)
        }
        "s_flbit_i32_b64" | "s_flbit_i32_i64" => {
            let (lo, hi) = halves(a, false)?;
            let op = flbit64(a, lo, hi, name == "s_flbit_i32_i64");
            a.put(DST, Ty::U32, op)
        }
        "s_sext_i32_i8" | "s_sext_i32_i16" => {
            let x = a.src32(0, Ty::U32)?;
            let from = if name.ends_with("i8") { 8 } else { 16 };
            a.put(
                DST,
                Ty::U32,
                Op::Int(IntOp::SignExtend { from }, Args::new(&[x])),
            )
        }
        "s_bitset0_b32" | "s_bitset0_b64" | "s_bitset1_b32" | "s_bitset1_b64" => {
            let s = shift_amount(a, 0, w)?;
            let one = a.konst(ty, 1);
            let bit = a.int(IntOp::Shl, ty, &[one, s]);
            let old = a.old(ty)?;
            let op = if name.starts_with("s_bitset0") {
                IntOp::AndN2
            } else {
                IntOp::Or
            };
            a.put(DST, ty, Op::Int(op, Args::new(&[old, bit])))
        }
        "s_abs_i32" => {
            let x = a.src32(0, Ty::U32)?;
            let op = abs(a, x);
            with_scc(a, Ty::U32, op)
        }
        "s_bitreplicate_b64_b32" => {
            let x = a.src32(0, Ty::U32)?;
            let zero = a.konst(Ty::U32, 0);
            let mut t = a.push(Ty::U64, Op::Compose(vec![x, zero]));
            for (shift, keep) in [
                (16, 0x0000_FFFF_0000_FFFF_u64),
                (8, 0x00FF_00FF_00FF_00FF),
                (4, 0x0F0F_0F0F_0F0F_0F0F),
                (2, 0x3333_3333_3333_3333),
                (1, 0x5555_5555_5555_5555),
            ] {
                let s = a.konst(Ty::U32, shift);
                let up = a.int(IntOp::Shl, Ty::U64, &[t, s]);
                let or = a.int(IntOp::Or, Ty::U64, &[t, up]);
                let k = a.konst(Ty::U64, keep);
                t = a.int(IntOp::And, Ty::U64, &[or, k]);
            }
            let one = a.konst(Ty::U32, 1);
            let up = a.int(IntOp::Shl, Ty::U64, &[t, one]);
            a.put(DST, Ty::U64, Op::Int(IntOp::Or, Args::new(&[t, up])))
        }
        _ => Err(a.refuse("an SOP1 opcode without arithmetic lowering")),
    }
}
