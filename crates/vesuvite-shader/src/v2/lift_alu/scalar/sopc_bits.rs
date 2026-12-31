//! B: SALU bit searches, quad masks, SOPC/SOPK, and mask-class ops.
use super::super::super::ir::{Args, CmpOp, IntOp, MaskOp, Op, Ty, ValueId};
use super::super::{Alu, R};
use super::{DST, ity, shift_amount, signed_overflow, src};

/// `31 - findMSB` (63 for 64-bit), or -1 when no bit differs from the sign (signed) or none is set.
pub(in crate::v2::lift_alu) fn flbit(a: &mut Alu<'_>, x: ValueId, bits: u64, signed: bool) -> Op {
    let p = a.int(IntOp::FindMsb { signed }, Ty::U32, &[x]);
    from_top(a, p, bits)
}

/// The 32-bit halves of 64-bit source 0, each complemented when `invert`; IR bit ops are 32-bit only.
pub(super) fn halves(a: &mut Alu<'_>, invert: bool) -> R<(ValueId, ValueId)> {
    let x = src(a, 0, true, false)?;
    let half = |a: &mut Alu<'_>, index: u8| {
        let h = a.push(Ty::U32, Op::Extract { value: x, index });
        if invert { a.int(IntOp::Not, Ty::U32, &[h]) } else { h }
    };
    Ok((half(a, 0), half(a, 1)))
}

/// `s_ff1_i32_b64`: the lowest set bit of `{hi, lo}`, or -1 when none is set.
pub(super) fn find_lsb64(a: &mut Alu<'_>, lo: ValueId, hi: ValueId) -> Op {
    let l = a.int(IntOp::FindLsb, Ty::U32, &[lo]);
    let h = a.int(IntOp::FindLsb, Ty::U32, &[hi]);
    let k32 = a.konst(Ty::U32, 32);
    let h = a.int(IntOp::Add, Ty::U32, &[h, k32]);
    let (zero, none) = (a.konst(Ty::U32, 0), a.konst(Ty::U32, u64::from(u32::MAX)));
    let hi_zero = a.cmp(CmpOp::Eq, false, hi, zero);
    let upper = a.select(Ty::U32, hi_zero, none, h);
    let lo_zero = a.cmp(CmpOp::Eq, false, lo, zero);
    Op::Select {
        condition: lo_zero,
        yes: upper,
        no: l,
    }
}

/// `s_flbit_i32_b64`/`_i64`: signed inputs XOR the sign into both halves, so the first differing bit is an unsigned MSB.
pub(super) fn flbit64(a: &mut Alu<'_>, lo: ValueId, hi: ValueId, signed: bool) -> Op {
    let (lo, hi) = if signed {
        let k31 = a.konst(Ty::U32, 31);
        let sign = a.int(IntOp::Ashr, Ty::U32, &[hi, k31]);
        (
            a.int(IntOp::Xor, Ty::U32, &[lo, sign]),
            a.int(IntOp::Xor, Ty::U32, &[hi, sign]),
        )
    } else {
        (lo, hi)
    };
    let msb = IntOp::FindMsb { signed: false };
    let l = a.int(msb, Ty::U32, &[lo]);
    let h = a.int(msb, Ty::U32, &[hi]);
    let k32 = a.konst(Ty::U32, 32);
    let h = a.int(IntOp::Add, Ty::U32, &[h, k32]);
    let zero = a.konst(Ty::U32, 0);
    let hi_zero = a.cmp(CmpOp::Eq, false, hi, zero);
    let p = a.select(Ty::U32, hi_zero, l, h);
    from_top(a, p, 64)
}

/// `bits - 1 - p`, or -1 when the MSB search `p` found nothing.
fn from_top(a: &mut Alu<'_>, p: ValueId, bits: u64) -> Op {
    let none = a.konst(Ty::U32, u64::from(u32::MAX));
    let top = a.konst(Ty::U32, bits - 1);
    let from_top = a.int(IntOp::Sub, Ty::U32, &[top, p]);
    let missing = a.cmp(CmpOp::Eq, false, p, none);
    Op::Select {
        condition: missing,
        yes: none,
        no: from_top,
    }
}

/// Per 4-bit group `any`: replicated back over the group (`s_wqm`) or packed one bit per group (`s_quadmask`).
pub(super) fn quads(a: &mut Alu<'_>, x: ValueId, w: bool, replicate: bool) -> Op {
    let ty = ity(w);
    let rep = |b: u64| if w { b } else { b & 0xFFFF_FFFF };
    let shr = |a: &mut Alu<'_>, v: ValueId, n: u64| {
        let k = a.konst(Ty::U32, n);
        a.int(IntOp::Lshr, ty, &[v, k])
    };
    let s1 = shr(a, x, 1);
    let t = a.int(IntOp::Or, ty, &[x, s1]);
    let s2 = shr(a, t, 2);
    let t = a.int(IntOp::Or, ty, &[t, s2]);
    let ones = a.konst(ty, rep(0x1111_1111_1111_1111));
    let t = a.int(IntOp::And, ty, &[t, ones]);
    if replicate {
        let f = a.konst(ty, 0xF);
        return Op::Int(IntOp::Mul, Args::new(&[t, f]));
    }
    let mut t = t;
    let steps: &[(u64, u64)] = &[
        (3, 0x0303_0303_0303_0303),
        (6, 0x000F_000F_000F_000F),
        (12, 0x0000_00FF_0000_00FF),
        (24, 0x0000_0000_0000_FFFF),
    ];
    let last = if w { steps.len() } else { steps.len() - 1 };
    for (i, &(n, keep)) in steps[..last].iter().enumerate() {
        let s = shr(a, t, n);
        let or = a.int(IntOp::Or, ty, &[t, s]);
        let keep = if !w && i == last - 1 { 0xFF } else { rep(keep) };
        let k = a.konst(ty, keep);
        if i + 1 == last {
            return Op::Int(IntOp::And, Args::new(&[or, k]));
        }
        t = a.int(IntOp::And, ty, &[or, k]);
    }
    Op::Bitcast(t)
}

pub(super) fn sopc(a: &mut Alu<'_>) -> R<()> {
    let name = a.name;
    if let Some(rest) = name.strip_prefix("s_bitcmp") {
        let w = rest.ends_with("b64");
        let x = src(a, 0, w, false)?;
        let s = shift_amount(a, 1, w)?;
        let ty = ity(w);
        let t = a.int(IntOp::Lshr, ty, &[x, s]);
        let one = a.konst(ty, 1);
        let bit = a.int(IntOp::And, ty, &[t, one]);
        let want = a.konst(ty, u64::from(rest.starts_with('1')));
        return a.put_scc(Op::Int(
            IntOp::Cmp {
                op: CmpOp::Eq,
                signed: false,
            },
            Args::new(&[bit, want]),
        ));
    }
    let mut parts = name.split('_');
    let (Some("s"), Some("cmp"), Some(pred), Some(ty)) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(a.refuse("an SOPC opcode without arithmetic lowering"));
    };
    let (op, signed) = (int_pred(pred).ok_or_else(|| a.refuse("an SOPC predicate"))?, ty.starts_with('i'));
    let w = ty.ends_with("64");
    let x = src(a, 0, w, signed)?;
    let y = src(a, 1, w, signed)?;
    a.put_scc(Op::Int(IntOp::Cmp { op, signed }, Args::new(&[x, y])))
}

/// Integer predicates of `s_cmp*`/`v_cmp*`.
pub(in crate::v2::lift_alu) fn int_pred(p: &str) -> Option<CmpOp> {
    Some(match p {
        "f" => CmpOp::False,
        "lt" => CmpOp::Lt,
        "eq" => CmpOp::Eq,
        "le" => CmpOp::Le,
        "gt" => CmpOp::Gt,
        "lg" | "ne" => CmpOp::Lg,
        "ge" => CmpOp::Ge,
        "t" => CmpOp::True,
        _ => return None,
    })
}

pub(super) fn sopk(a: &mut Alu<'_>) -> R<()> {
    let name = a.name;
    let Some(imm) = a.sop_imm() else {
        return Err(a.refuse("an SOPK without an immediate"));
    };
    let sext = u64::from(imm as i16 as i32 as u32);
    match name {
        "s_movk_i32" => a.put(DST, Ty::U32, Op::Bits(sext)),
        "s_cmovk_i32" => {
            let k = a.konst(Ty::U32, sext);
            let c = a.scc()?;
            let old = a.old(Ty::U32)?;
            a.put(
                DST,
                Ty::U32,
                Op::Select {
                    condition: c,
                    yes: k,
                    no: old,
                },
            )
        }
        "s_addk_i32" => {
            let x = a.old(Ty::U32)?;
            let k = a.konst(Ty::U32, sext);
            let d = a.produce(DST, Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, k])))?;
            if a.wants_scc() {
                let ovf = signed_overflow(a, true, x, k, d);
                a.put_scc(ovf)?;
            }
            Ok(())
        }
        "s_mulk_i32" => {
            let x = a.old(Ty::U32)?;
            let k = a.konst(Ty::U32, sext);
            a.put(DST, Ty::U32, Op::Int(IntOp::Mul, Args::new(&[x, k])))
        }
        _ => {
            let Some(rest) = name.strip_prefix("s_cmpk_") else {
                return Err(a.refuse("an SOPK opcode without arithmetic lowering"));
            };
            let (pred, ty) = rest.split_once('_').unwrap_or((rest, ""));
            let op = int_pred(pred).ok_or_else(|| a.refuse("an SOPK predicate"))?;
            let signed = ty == "i32";
            let x = a.src32(0, Ty::U32)?;
            let k = a.konst(Ty::U32, if signed { sext } else { u64::from(imm) });
            a.put_scc(Op::Int(IntOp::Cmp { op, signed }, Args::new(&[x, k])))
        }
    }
}

/// SALU definitions A's lattice classified as lane masks.
pub(super) fn mask_class(a: &mut Alu<'_>) -> R<()> {
    let name = a.name;
    let base = name.trim_end_matches("_b32").trim_end_matches("_b64");
    let unary = match base {
        "s_mov" => None,
        "s_not" => Some(MaskOp::Not),
        "s_wqm" => Some(MaskOp::Wqm),
        _ => {
            let op = match base {
                "s_and" => MaskOp::And,
                "s_or" => MaskOp::Or,
                "s_xor" => MaskOp::Xor,
                "s_andn2" => MaskOp::AndN2,
                "s_orn2" => MaskOp::OrN2,
                "s_nand" => MaskOp::Nand,
                "s_nor" => MaskOp::Nor,
                "s_xnor" => MaskOp::Xnor,
                "s_cselect" => {
                    let x = a.mask_src(0)?;
                    let y = a.mask_src(1)?;
                    let c = a.scc()?;
                    return a.put(
                        DST,
                        Ty::Mask,
                        Op::Select {
                            condition: c,
                            yes: x,
                            no: y,
                        },
                    );
                }
                _ => return Err(a.refuse("a mask-class definition without mask lowering")),
            };
            let x = a.mask_src(0)?;
            let y = a.mask_src(1)?;
            return mask_scc(a, Op::Mask(op, Args::new(&[x, y])));
        }
    };
    let x = a.mask_src(0)?;
    match unary {
        None => a.put(DST, Ty::Mask, Op::Bitcast(x)),
        Some(op) => mask_scc(a, Op::Mask(op, Args::new(&[x]))),
    }
}

fn mask_scc(a: &mut Alu<'_>, op: Op) -> R<()> {
    let d = a.produce(DST, Ty::Mask, op)?;
    if a.wants_scc() {
        a.put_scc(Op::Mask(MaskOp::Any, Args::new(&[d])))?;
    }
    Ok(())
}
