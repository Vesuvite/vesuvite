//! B: VALU lane and integer arithmetic.
use super::super::super::ir::{
    Args, CmpOp, IntOp, LaneOp, MaskOp, Op, Precision, Ty, ValueId, Width,
};
use super::super::{Alu, Enc, R, all_lanes, constant, mode_denorm_bits, scalar};
use super::{CARRY_ROLES, DST, SWAP_SRC};
use crate::gfx10::Operand as Field;

/// Cross-lane reads and writes; all positional, EXEC applied explicitly.
pub(super) fn lanes(a: &mut Alu<'_>) -> R<bool> {
    match a.name {
        "v_readfirstlane_b32" | "v_readlane_b32" => {
            let x = a.src32(0, Ty::U32)?;
            if !matches!(a.field(0)?, Field::Vector { .. }) {
                a.put(DST, Ty::U32, Op::Bitcast(x))?;
                return Ok(true);
            }
            let lane = if a.name == "v_readfirstlane_b32" {
                // RDNA2 V_READFIRSTLANE_B32: lane 0 when EXEC is zero.
                let exec = a.exec();
                let any = a.mask(MaskOp::Any, Ty::BOOL, &[exec]);
                let first = a.mask(MaskOp::FindLsb, Ty::U32, &[exec]);
                let zero = a.konst(Ty::U32, 0);
                a.select(Ty::U32, any, first, zero)
            } else {
                lane_index(a, 1)?
            };
            a.put(DST, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[x, lane])))?;
        }
        "v_writelane_b32" => {
            let x = a.src32(0, Ty::U32)?;
            let lane = lane_index(a, 1)?;
            let old = a.old(Ty::U32)?;
            a.put(
                DST,
                Ty::U32,
                Op::Lane(LaneOp::Write, Args::new(&[x, lane, old])),
            )?;
        }
        "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
            a.no_fp_mods()?;
            let high = a.name == "v_mbcnt_hi_u32_b32";
            let acc = a.src32(1, Ty::U32)?;
            let op = match (a.guest, high) {
                (Width::W32, true) => Op::Bitcast(acc),
                _ => {
                    let m = lane_mask_of(a, 0, high)?;
                    Op::Mask(MaskOp::Mbcnt { high }, Args::new(&[m, acc]))
                }
            };
            a.out32(Ty::U32, op)?;
        }
        "v_permlane16_b32" | "v_permlanex16_b32" => {
            a.permlane(a.name == "v_permlanex16_b32")?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// The lane selector of `v_readlane`/`v_writelane`: S[5:0] in wave64, S[4:0] in wave32.
fn lane_index(a: &mut Alu<'_>, k: usize) -> R<ValueId> {
    let s = a.src32(k, Ty::U32)?;
    let m = a.konst(Ty::U32, u64::from(a.guest.lanes() - 1));
    Ok(a.int(IntOp::And, Ty::U32, &[s, m]))
}

/// A 32-bit mask half (`v_mbcnt` src0) as a guest-width mask with the other half clear.
fn lane_mask_of(a: &mut Alu<'_>, k: usize, high: bool) -> R<ValueId> {
    if let Some(bits) = constant(a.field(k)?, Enc::B32).map_err(|e| a.refuse(e))? {
        let bits = if high { bits << 32 } else { bits };
        return Ok(a.konst(Ty::Mask, bits & all_lanes(a.guest)));
    }
    let x = a.src32(k, Ty::U32)?;
    let wide = match a.guest {
        Width::W32 => x,
        Width::W64 => {
            let zero = a.konst(Ty::U32, 0);
            let parts = if high { vec![zero, x] } else { vec![x, zero] };
            a.push(Ty::U64, Op::Compose(parts))
        }
    };
    Ok(a.mask(MaskOp::FromBits, Ty::Mask, &[wide]))
}

pub(super) fn integer(a: &mut Alu<'_>) -> R<()> {
    let name = a.name;
    use IntOp as I;
    let bit_move = matches!(
        name,
        "v_mov_b32"
            | "v_movrels_b32"
            | "v_movreld_b32"
            | "v_movrelsd_b32"
            | "v_movrelsd_2_b32"
            | "v_swap_b32"
            | "v_swaprel_b32"
            | "v_cndmask_b32"
    );
    if bit_move && (a.v.omod != 0 || a.v.clamp) {
        return Err(a.refuse("output modifiers on a bit move"));
    }
    match name {
        "v_mov_b32" | "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32"
        | "v_movrelsd_2_b32" => {
            let x = a.src32(0, Ty::U32)?;
            let x = a.bit_mods(0, x);
            return a.out32(Ty::U32, Op::Bitcast(x));
        }
        "v_swap_b32" | "v_swaprel_b32" => {
            let x = a.src32(0, Ty::U32)?;
            let old = a.old(Ty::U32)?;
            a.put(SWAP_SRC, Ty::U32, Op::Bitcast(old))?;
            return a.out32(Ty::U32, Op::Bitcast(x));
        }
        "v_cndmask_b32" => {
            let x0 = a.src32(0, Ty::U32)?;
            let x0 = a.bit_mods(0, x0);
            let x1 = a.src32(1, Ty::U32)?;
            let x1 = a.bit_mods(1, x1);
            let c = a.lane_bit(2)?;
            return a.out32(
                Ty::U32,
                Op::Select {
                    condition: c,
                    yes: x1,
                    no: x0,
                },
            );
        }
        "v_pack_b32_f16" => return pack_b32_f16(a),
        _ => {}
    }
    a.no_fp_mods()?;
    let clamp = a.v.clamp;
    let s = |a: &mut Alu<'_>, k: usize| a.src32(k, Ty::U32);
    let h = |a: &mut Alu<'_>, k: usize| a.src16(k, Ty::U16);
    let un = |a: &mut Alu<'_>, op: IntOp| -> R<()> {
        let x = s(a, 0)?;
        a.out32(Ty::U32, Op::Int(op, Args::new(&[x])))
    };
    let bin = |a: &mut Alu<'_>, op: IntOp, swap: bool| -> R<()> {
        let (x, y) = (s(a, 0)?, s(a, 1)?);
        let args = if swap { [y, x] } else { [x, y] };
        a.out32(Ty::U32, Op::Int(op, Args::new(&args)))
    };
    let tri = |a: &mut Alu<'_>, op: IntOp| -> R<()> {
        let (x, y, z) = (s(a, 0)?, s(a, 1)?, s(a, 2)?);
        a.out32(Ty::U32, Op::Int(op, Args::new(&[x, y, z])))
    };
    let bin16 = |a: &mut Alu<'_>, op: IntOp, swap: bool| -> R<()> {
        let (x, y) = (h(a, 0)?, h(a, 1)?);
        let args = if swap { [y, x] } else { [x, y] };
        a.out16(Ty::U16, Op::Int(op, Args::new(&args)))
    };
    let tri16 = |a: &mut Alu<'_>, op: IntOp| -> R<()> {
        let (x, y, z) = (h(a, 0)?, h(a, 1)?, h(a, 2)?);
        a.out16(Ty::U16, Op::Int(op, Args::new(&[x, y, z])))
    };
    // Shift of S1 by S0 masked to the operand width.
    let shift = |a: &mut Alu<'_>, op: IntOp, bits: u8| -> R<()> {
        let n = a.src32(0, Ty::U32)?;
        let m = a.konst(Ty::U32, u64::from(bits - 1));
        let n = a.int(I::And, Ty::U32, &[n, m]);
        match bits {
            16 => {
                let x = h(a, 1)?;
                let n = a.push(Ty::U16, Op::Extract { value: n, index: 0 });
                a.out16(Ty::U16, Op::Int(op, Args::new(&[x, n])))
            }
            32 => {
                let x = s(a, 1)?;
                a.out32(Ty::U32, Op::Int(op, Args::new(&[x, n])))
            }
            _ => {
                let x = a.src64(1, Ty::U64, false)?;
                a.out64(Ty::U64, Op::Int(op, Args::new(&[x, n])))
            }
        }
    };
    let sat = |op: IntOp, signed: bool| match (clamp, op) {
        (true, I::Add) => I::AddSat { signed },
        (true, I::Sub) => I::SubSat { signed },
        (_, op) => op,
    };
    match name {
        "v_not_b32" => un(a, I::Not),
        "v_bfrev_b32" => un(a, I::BitReverse),
        "v_ffbl_b32" => un(a, I::FindLsb),
        "v_ffbh_u32" | "v_ffbh_i32" => {
            let x = s(a, 0)?;
            let op = scalar::flbit(a, x, 32, name == "v_ffbh_i32");
            a.out32(Ty::U32, op)
        }
        "v_and_b32" => bin(a, I::And, false),
        "v_or_b32" => bin(a, I::Or, false),
        "v_xor_b32" => bin(a, I::Xor, false),
        "v_xnor_b32" => bin(a, I::Xnor, false),
        "v_lshlrev_b32" => shift(a, I::Shl, 32),
        "v_lshrrev_b32" => shift(a, I::Lshr, 32),
        "v_ashrrev_i32" => shift(a, I::Ashr, 32),
        "v_lshlrev_b16" => shift(a, I::Shl, 16),
        "v_lshrrev_b16" => shift(a, I::Lshr, 16),
        "v_ashrrev_i16" => shift(a, I::Ashr, 16),
        "v_lshlrev_b64" => shift(a, I::Shl, 64),
        "v_lshrrev_b64" => shift(a, I::Lshr, 64),
        "v_ashrrev_i64" => shift(a, I::Ashr, 64),
        "v_add_nc_u32" => bin(a, sat(I::Add, false), false),
        "v_sub_nc_u32" => bin(a, sat(I::Sub, false), false),
        "v_subrev_nc_u32" => bin(a, sat(I::Sub, false), true),
        "v_add_nc_i32" => bin(a, sat(I::Add, true), false),
        "v_sub_nc_i32" => bin(a, sat(I::Sub, true), false),
        "v_add_nc_u16" => bin16(a, sat(I::Add, false), false),
        "v_sub_nc_u16" => bin16(a, sat(I::Sub, false), false),
        "v_add_nc_i16" => bin16(a, sat(I::Add, true), false),
        "v_sub_nc_i16" => bin16(a, sat(I::Sub, true), false),
        "v_mul_lo_u16" => bin16(a, I::Mul, false),
        "v_min_u16" => bin16(a, I::Min { signed: false }, false),
        "v_max_u16" => bin16(a, I::Max { signed: false }, false),
        "v_min_i16" => bin16(a, I::Min { signed: true }, false),
        "v_max_i16" => bin16(a, I::Max { signed: true }, false),
        "v_min3_u16" => tri16(a, I::Min3 { signed: false }),
        "v_max3_u16" => tri16(a, I::Max3 { signed: false }),
        "v_med3_u16" => tri16(a, I::Med3 { signed: false }),
        "v_min3_i16" => tri16(a, I::Min3 { signed: true }),
        "v_max3_i16" => tri16(a, I::Max3 { signed: true }),
        "v_med3_i16" => tri16(a, I::Med3 { signed: true }),
        "v_mul_u32_u24" => bin(a, I::Mul24 { signed: false }, false),
        "v_mul_i32_i24" => bin(a, I::Mul24 { signed: true }, false),
        "v_mul_hi_u32_u24" => bin(a, I::MulHi24 { signed: false }, false),
        "v_mul_hi_i32_i24" => bin(a, I::MulHi24 { signed: true }, false),
        "v_mul_lo_u32" | "v_mul_lo_i32" => bin(a, I::Mul, false),
        "v_mul_hi_u32" => bin(a, I::MulHi { signed: false }, false),
        "v_mul_hi_i32" => bin(a, I::MulHi { signed: true }, false),
        "v_min_u32" => bin(a, I::Min { signed: false }, false),
        "v_max_u32" => bin(a, I::Max { signed: false }, false),
        "v_min_i32" => bin(a, I::Min { signed: true }, false),
        "v_max_i32" => bin(a, I::Max { signed: true }, false),
        "v_min3_u32" => tri(a, I::Min3 { signed: false }),
        "v_max3_u32" => tri(a, I::Max3 { signed: false }),
        "v_med3_u32" => tri(a, I::Med3 { signed: false }),
        "v_min3_i32" => tri(a, I::Min3 { signed: true }),
        "v_max3_i32" => tri(a, I::Max3 { signed: true }),
        "v_med3_i32" => tri(a, I::Med3 { signed: true }),
        "v_mad_u32_u24" => tri(a, I::Mad24 { signed: false }),
        "v_mad_i32_i24" => tri(a, I::Mad24 { signed: true }),
        "v_bfe_u32" => tri(a, I::Bfe { signed: false }),
        "v_bfe_i32" => tri(a, I::Bfe { signed: true }),
        "v_bfi_b32" => tri(a, I::Bfi),
        "v_bfm_b32" => bin(a, I::Bfm, false),
        "v_alignbit_b32" => tri(a, I::AlignBit),
        "v_alignbyte_b32" => tri(a, I::AlignByte),
        "v_perm_b32" => tri(a, I::Perm),
        "v_lerp_u8" => tri(a, I::Lerp),
        "v_sad_u8" => tri(a, I::Sad { bits: 8 }),
        "v_sad_u16" => tri(a, I::Sad { bits: 16 }),
        "v_sad_u32" => tri(a, I::Sad { bits: 32 }),
        "v_sad_hi_u8" => {
            let (x, y, z) = (s(a, 0)?, s(a, 1)?, s(a, 2)?);
            let zero = a.konst(Ty::U32, 0);
            let sad = a.int(I::Sad { bits: 8 }, Ty::U32, &[x, y, zero]);
            let k16 = a.konst(Ty::U32, 16);
            let up = a.int(I::Shl, Ty::U32, &[sad, k16]);
            a.out32(Ty::U32, Op::Int(I::Add, Args::new(&[up, z])))
        }
        "v_bcnt_u32_b32" => {
            let (x, y) = (s(a, 0)?, s(a, 1)?);
            let n = a.int(I::PopCount, Ty::U32, &[x]);
            a.out32(Ty::U32, Op::Int(I::Add, Args::new(&[n, y])))
        }
        "v_xad_u32" | "v_lshl_add_u32" | "v_add_lshl_u32" | "v_lshl_or_b32" | "v_and_or_b32"
        | "v_or3_b32" | "v_xor3_b32" | "v_add3_u32" => {
            let (x, y, z) = (s(a, 0)?, s(a, 1)?, s(a, 2)?);
            let masked = |a: &mut Alu<'_>, n: ValueId| {
                let m = a.konst(Ty::U32, 31);
                a.int(I::And, Ty::U32, &[n, m])
            };
            let (first, second) = match name {
                "v_xad_u32" => (I::Xor, I::Add),
                "v_lshl_add_u32" => (I::Shl, I::Add),
                "v_add_lshl_u32" => (I::Add, I::Shl),
                "v_lshl_or_b32" => (I::Shl, I::Or),
                "v_and_or_b32" => (I::And, I::Or),
                "v_or3_b32" => (I::Or, I::Or),
                "v_xor3_b32" => (I::Xor, I::Xor),
                _ => (I::Add, I::Add),
            };
            let y = if first == I::Shl { masked(a, y) } else { y };
            let t = a.int(first, Ty::U32, &[x, y]);
            let z = if second == I::Shl { masked(a, z) } else { z };
            a.out32(Ty::U32, Op::Int(second, Args::new(&[t, z])))
        }
        "v_mad_u16" | "v_mad_i16" => {
            if clamp {
                return Err(a.refuse("a clamped 16-bit multiply-add"));
            }
            let (x, y, z) = (h(a, 0)?, h(a, 1)?, h(a, 2)?);
            let p = a.int(I::Mul, Ty::U16, &[x, y]);
            a.out16(Ty::U16, Op::Int(I::Add, Args::new(&[p, z])))
        }
        "v_mad_u32_u16" | "v_mad_i32_i16" => {
            let signed = name == "v_mad_i32_i16";
            let widen = |a: &mut Alu<'_>, k: usize| -> R<ValueId> {
                let x = h(a, k)?;
                let zero = a.konst(Ty::U16, 0);
                let w = a.push(Ty::U32, Op::Compose(vec![x, zero]));
                Ok(if signed {
                    a.int(I::SignExtend { from: 16 }, Ty::U32, &[w])
                } else {
                    w
                })
            };
            let (x, y) = (widen(a, 0)?, widen(a, 1)?);
            let z = s(a, 2)?;
            let p = a.int(I::Mul, Ty::U32, &[x, y]);
            let op = if clamp {
                I::AddSat { signed }
            } else {
                I::Add
            };
            a.out32(Ty::U32, Op::Int(op, Args::new(&[p, z])))
        }
        "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32"
        | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => carry_op(a),
        "v_mad_u64_u32" | "v_mad_i64_i32" => mad64(a, name == "v_mad_i64_i32"),
        "v_sat_pk_u8_i16" => {
            let x = s(a, 0)?;
            let k16 = a.konst(Ty::U32, 16);
            let lo = a.int(I::SignExtend { from: 16 }, Ty::U32, &[x]);
            let hi = a.int(I::Ashr, Ty::U32, &[x, k16]);
            let (zero, top) = (a.konst(Ty::U32, 0), a.konst(Ty::U32, 255));
            let lo = a.int(I::Med3 { signed: true }, Ty::U32, &[lo, zero, top]);
            let hi = a.int(I::Med3 { signed: true }, Ty::U32, &[hi, zero, top]);
            let k8 = a.konst(Ty::U32, 8);
            let hi = a.int(I::Shl, Ty::U32, &[hi, k8]);
            let both = a.int(I::Or, Ty::U32, &[lo, hi]);
            a.out16(Ty::U16, Op::Extract { value: both, index: 0 })
        }
        "v_dot4c_i32_i8" => {
            let (x, y) = (s(a, 0)?, s(a, 1)?);
            let acc = a.old(Ty::U32)?;
            a.out32(
                Ty::U32,
                Op::Int(
                    I::Dot {
                        elem_bits: 8,
                        signed: true,
                        clamp,
                    },
                    Args::new(&[x, y, acc]),
                ),
            )
        }
        _ => Err(a.refuse("a VALU opcode without arithmetic lowering")),
    }
}

/// `{carry, D} = S0 * S1 + S2`: the exact 64-bit product plus S2, carry-out (unsigned) or signed overflow.
fn mad64(a: &mut Alu<'_>, signed: bool) -> R<()> {
    let (x, y) = (a.src32(0, Ty::U32)?, a.src32(1, Ty::U32)?);
    let z = a.src64(2, Ty::U64, signed)?;
    if a.role(&CARRY_ROLES).is_none() {
        return a.out64(Ty::U64, Op::Int(IntOp::Mad64 { signed }, Args::new(&[x, y, z])));
    }
    let zero = a.konst(Ty::U64, 0);
    let p = a.int(IntOp::Mad64 { signed }, Ty::U64, &[x, y, zero]);
    let d = a.produce(DST, Ty::U64, Op::Int(IntOp::Add, Args::new(&[p, z])))?;
    let flag = if signed {
        let pd = a.int(IntOp::Xor, Ty::U64, &[p, d]);
        let zd = a.int(IntOp::Xor, Ty::U64, &[z, d]);
        let t = a.int(IntOp::And, Ty::U64, &[pd, zd]);
        a.cmp(CmpOp::Lt, true, t, zero)
    } else {
        a.int(IntOp::CarryOut, Ty::BOOL, &[p, z])
    };
    a.put_mask(&CARRY_ROLES, flag)
}

/// Carry and borrow chains: the per-lane flag becomes the EXEC-masked lane mask B owns.
fn carry_op(a: &mut Alu<'_>) -> R<()> {
    let name = a.name;
    let add = name.starts_with("v_add");
    let rev = name.starts_with("v_subrev");
    let (x, y) = (a.src32(0, Ty::U32)?, a.src32(1, Ty::U32)?);
    let (x, y) = if rev { (y, x) } else { (x, y) };
    let carry_in = if name.ends_with("_ci_u32") {
        Some(a.lane_bit(2)?)
    } else {
        None
    };
    let (op, flag) = match (add, carry_in) {
        (true, None) => (IntOp::Add, IntOp::CarryOut),
        (false, None) => (IntOp::Sub, IntOp::BorrowOut),
        (true, Some(_)) => (IntOp::AddCarry, IntOp::CarryOutWith),
        (false, Some(_)) => (IntOp::SubBorrow, IntOp::BorrowOutWith),
    };
    let mut args = vec![x, y];
    args.extend(carry_in);
    let need_flag = a.role(&CARRY_ROLES).is_some() || a.v.clamp;
    let f = need_flag.then(|| a.int(flag, Ty::BOOL, &args));
    if let Some(f) = f {
        a.put_mask(&CARRY_ROLES, f)?;
    }
    let sum = Op::Int(op, Args::new(&args));
    match f {
        Some(f) if a.v.clamp => {
            let r = a.push(Ty::U32, sum);
            let limit = a.konst(Ty::U32, if add { u64::from(u32::MAX) } else { 0 });
            a.out32(
                Ty::U32,
                Op::Select {
                    condition: f,
                    yes: limit,
                    no: r,
                },
            )
        }
        _ => a.out32(Ty::U32, sum),
    }
}

/// `v_pack_b32_f16`: a bit move unless MODE flushes FP16, where the pack would canonicalize.
fn pack_b32_f16(a: &mut Alu<'_>) -> R<()> {
    let d = a.mode_of(mode_denorm_bits(Precision::Half))?.denorm16_64;
    if d.flush_input || d.flush_output {
        return Err(a.refuse("v_pack_b32_f16 under FP16 denormal flush"));
    }
    let mut halves = Vec::with_capacity(2);
    for k in 0..2 {
        // f16 operands: a float inline constant is its f16 image (1.0 = 0x3C00).
        let x = a.src16(k, Ty::F16)?;
        let mut x = a.reinterpret(x, Ty::F16, Ty::U16);
        if a.v.abs >> k & 1 != 0 {
            let m = a.konst(Ty::U16, 0x7FFF);
            x = a.int(IntOp::And, Ty::U16, &[x, m]);
        }
        if a.v.neg >> k & 1 != 0 {
            let m = a.konst(Ty::U16, 0x8000);
            x = a.int(IntOp::Xor, Ty::U16, &[x, m]);
        }
        halves.push(x);
    }
    a.out32(Ty::U32, Op::Compose(halves))
}
