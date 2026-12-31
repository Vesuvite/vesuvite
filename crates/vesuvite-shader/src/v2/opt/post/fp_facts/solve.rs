use super::lattice::{
    ALL_FACTS, B16, B32, B60, FINITE, GE_M30, GE_NEG_SMALL, GE_ONE, LE_POS_SMALL, LOWER_MASK,
    NONNEG, NONPOS, NONZERO, NOT_NAN, NOT_NAN_MASK, NO_NEG_INF, NO_POS_INF, SMALL, UNIT, add_inner,
    apply_scale, apply_sign_mods, const_facts, const_half_facts, half_mem_facts, max_fact,
    mem_facts, min_fact, mul_inner, normalize, sign_mask_op, word_bits,
};
use crate::v2::ir::{
    CvtOp, FpMode, FpOp, HostOp, IntOp, LaneOp, MixSrc, Module, Op, Precision, Scalar, Scale, Ty,
    Value, ValueId,
};

fn tracked_ty(ty: Ty) -> bool {
    matches!(ty, Ty::F32 | Ty::U32 | Ty::V(Scalar::F32 | Scalar::U32, _))
}

fn is_derived(m: &Module, v: &Value) -> bool {
    if v.guard.is_some() || !tracked_ty(v.ty) {
        return false;
    }
    let scalar = matches!(v.ty, Ty::F32 | Ty::U32);
    match &v.op {
        Op::Phi(_)
        | Op::Select { .. }
        | Op::Bitcast(_)
        | Op::Compose(_)
        | Op::Host(
            HostOp::SubgroupBroadcast { .. }
            | HostOp::SubgroupBroadcastFirst { .. }
            | HostOp::Shuffle { .. }
            | HostOp::PairRead { .. }
            | HostOp::Ftz32 { .. }
            | HostOp::FpSignMod { .. }
            | HostOp::Clamp01 { .. },
        ) => true,
        Op::Extract { .. }
        | Op::Lane(
            LaneOp::ReadFirst
            | LaneOp::Read
            | LaneOp::Swizzle(..)
            | LaneOp::Bpermute
            | LaneOp::Dpp { .. },
            _,
        ) if scalar => true,
        Op::Cvt(CvtOp::Float | CvtOp::FromHalfBits, _, _) if v.ty == Ty::F32 => true,
        Op::Fp(FpOp::FmaMix(_) | FpOp::Dot2 { .. }, _, _) if v.ty == Ty::F32 => true,
        Op::Fp(fop, _, mode) if scalar => {
            mode.precision == Precision::Single && super::post32_fop(*fop)
        }
        _ if scalar => sign_mask_op(m, v).is_some(),
        _ => false,
    }
}

fn eval_value(m: &Module, i: usize, v: &Value, facts: &[u16]) -> u16 {
    let at = |x: ValueId| facts.get(x.index()).copied().unwrap_or(0);
    match &v.op {
        Op::Phi(arms) => {
            let mut acc = ALL_FACTS;
            let mut any = false;
            for &(_, a) in arms {
                if a.index() == i {
                    continue;
                }
                any = true;
                acc &= at(a);
            }
            if any { acc } else { 0 }
        }
        Op::Select { yes, no, .. } => at(*yes) & at(*no),
        Op::Bitcast(src) => at(*src),
        Op::Compose(parts) => {
            if parts.is_empty()
                || !parts
                    .iter()
                    .all(|p| m.values.get(p.index()).is_some_and(|pv| matches!(pv.ty, Ty::F32 | Ty::U32)))
            {
                return 0;
            }
            parts.iter().fold(ALL_FACTS, |acc, &p| acc & at(p))
        }
        Op::Extract { value, index } => match m.values.get(value.index()) {
            Some(src) if src.guard.is_none() => match &src.op {
                Op::Compose(parts)
                    if parts.iter().all(|p| {
                        m.values.get(p.index()).is_some_and(|pv| matches!(pv.ty, Ty::F32 | Ty::U32))
                    }) =>
                {
                    parts.get(usize::from(*index)).map_or(0, |&p| at(p))
                }
                _ if matches!(src.ty, Ty::V(Scalar::F32 | Scalar::U32, _)) => at(*value),
                _ => 0,
            },
            _ => 0,
        },
        Op::Lane(lop, args) => match (lop, args.as_slice()) {
            (LaneOp::ReadFirst, [src, ..]) => at(*src),
            (LaneOp::Read | LaneOp::Swizzle(..), [src, ..]) => at(*src) & !LOWER_MASK,
            (LaneOp::Bpermute, [_, src, ..]) => at(*src) & !LOWER_MASK,
            (LaneOp::Dpp { .. }, [src, old, ..]) => (at(*src) & at(*old)) & !LOWER_MASK,
            _ => 0,
        },
        Op::Host(hop) => match hop {
            HostOp::SubgroupBroadcast { value, .. }
            | HostOp::SubgroupBroadcastFirst { value }
            | HostOp::Shuffle { value, .. }
            | HostOp::Ftz32 { value, .. } => at(*value),
            HostOp::FpSignMod { value, abs, neg } => apply_sign_mods(at(*value), *abs, *neg),
            HostOp::PairRead { lo, hi, .. } => at(*lo) & at(*hi),
            HostOp::Clamp01 { value, dx10, .. } => apply_clamp_flags(at(*value), true, *dx10),
            _ => 0,
        },
        Op::Cvt(CvtOp::Float, args, mode) if v.ty == Ty::F32 => {
            let raw = match args
                .as_slice()
                .first()
                .and_then(|&id| m.values.get(id.index()).map(|sv| (id, sv)))
            {
                Some((src, sv)) if sv.ty == Ty::F32 => {
                    apply_scale(apply_sign_mods(at(src), mode.absolute[0], mode.negate[0]), mode.scale)
                }
                Some((src, sv)) if sv.ty == Ty::F16 => apply_scale(
                    apply_sign_mods(
                        half_lane_facts(m, facts, src, false, mode.flush_input, 8),
                        mode.absolute[0],
                        mode.negate[0],
                    ),
                    mode.scale,
                ),
                _ => 0,
            };
            apply_clamp(raw, mode)
        }
        Op::Cvt(CvtOp::FromHalfBits, args, _) if v.ty == Ty::F32 => args
            .as_slice()
            .first()
            .map_or(0, |&src| half_lane_facts(m, facts, src, false, false, 8)),
        Op::Fp(FpOp::Dot2 { flush_half }, args, mode) if v.ty == Ty::F32 && args.as_slice().len() >= 3 => {
            let a = args.as_slice();
            let a0 = apply_sign_mods(
                half_lane_facts(m, facts, a[0], false, *flush_half, 8),
                mode.absolute[0],
                mode.negate[0],
            );
            let a1 = apply_sign_mods(
                half_lane_facts(m, facts, a[0], true, *flush_half, 8),
                mode.absolute[0],
                mode.negate_hi[0],
            );
            let b0 = apply_sign_mods(
                half_lane_facts(m, facts, a[1], false, *flush_half, 8),
                mode.absolute[1],
                mode.negate[1],
            );
            let b1 = apply_sign_mods(
                half_lane_facts(m, facts, a[1], true, *flush_half, 8),
                mode.absolute[1],
                mode.negate_hi[1],
            );
            let fc = apply_sign_mods(at(a[2]), mode.absolute[2], mode.negate[2]);
            let sq0 = a[0] == a[1]
                && mode.absolute[0] == mode.absolute[1]
                && mode.negate[0] == mode.negate[1];
            let sq1 = a[0] == a[1]
                && mode.absolute[0] == mode.absolute[1]
                && mode.negate_hi[0] == mode.negate_hi[1];
            let p0 = mul_inner(a0, b0, sq0, false);
            let p1 = mul_inner(a1, b1, sq1, false);
            let sum = add_inner(p0, p1, Scale::One);
            let r = add_inner(sum, fc, mode.scale);
            apply_clamp(r, mode)
        }
        Op::Fp(FpOp::FmaMix(sel), args, mode) if v.ty == Ty::F32 && args.as_slice().len() >= 3 => {
            let a = args.as_slice();
            let mix_arg = |k: usize| match sel.src[k] {
                MixSrc::F32 => apply_sign_mods(at(a[k]), mode.absolute[k], mode.negate[k]),
                MixSrc::Lo16 | MixSrc::Hi16 => apply_sign_mods(
                    half_lane_facts(m, facts, a[k], sel.src[k] == MixSrc::Hi16, sel.flush_half, 8),
                    mode.absolute[k],
                    mode.negate[k],
                ),
            };
            let (f0, f1, f2) = (mix_arg(0), mix_arg(1), mix_arg(2));
            let square = a[0] == a[1]
                && sel.src[0] == sel.src[1]
                && mode.absolute[0] == mode.absolute[1]
                && mode.negate[0] == mode.negate[1];
            let p = mul_inner(f0, f1, square, false);
            let mut r = add_inner(p, f2, mode.scale);
            if f0 & B60 != 0 && f1 & B60 != 0 && f2 & B60 != 0 {
                r = normalize(r | FINITE);
            } else if f0 & FINITE != 0 && f1 & FINITE != 0 && f2 & FINITE != 0 {
                r = normalize(r | NOT_NAN);
            }
            apply_clamp(r, mode)
        }
        Op::Fp(fop, args, mode) if mode.precision == Precision::Single => {
            fp_facts(m, *fop, args.as_slice(), mode, &at)
        }
        _ => match sign_mask_op(m, v) {
            Some((src, abs, neg)) => apply_sign_mods(at(src), abs, neg),
            None => 0,
        },
    }
}

/// Greatest fixed point of finite/non-zero/range facts over `Phi`s.
pub(super) fn value_facts(m: &Module) -> Vec<u16> {
    let n = m.values.len();
    let mut facts = vec![0u16; n];
    // Each derived value, and whether it reads the facts of its operands alone.
    let mut derived = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        if v.guard.is_some() || !tracked_ty(v.ty) {
            continue;
        }
        if is_derived(m, v) {
            facts[i] = ALL_FACTS;
            let direct = matches!(
                v.op,
                Op::Phi(_) | Op::Select { .. } | Op::Bitcast(_) | Op::Compose(_) | Op::Lane(..) | Op::Host(_)
            ) || matches!(v.op, Op::Fp(fop, ..) if !matches!(fop, FpOp::FmaMix(_) | FpOp::Dot2 { .. }));
            derived.push((i, direct));
            continue;
        }
        facts[i] = match &v.op {
            Op::Bits(0) if matches!(v.ty, Ty::V(..)) => const_facts(0),
            Op::Bits(_) => word_bits(v).map_or(0, const_facts),
            Op::Cvt(CvtOp::FromInt { signed }, _, mode) if v.ty == Ty::F32 => {
                if mode.clamp {
                    normalize(UNIT | NONNEG)
                } else {
                    let tier = if matches!(mode.scale, Scale::One | Scale::Half) {
                        B32
                    } else {
                        SMALL
                    };
                    normalize(tier | if !signed { NONNEG } else { 0 })
                }
            }
            Op::Cvt(CvtOp::FromNorm { signed, .. }, _, _) if v.ty == Ty::F32 => normalize(UNIT | if *signed { 0 } else { NONNEG }),
            Op::Cvt(CvtOp::FromByte(_), _, mode) if matches!(v.ty, Ty::F32 | Ty::U32) => {
                normalize(if mode.clamp { UNIT | NONNEG } else { B32 | NONNEG })
            }
            Op::Cvt(CvtOp::FromNibbleOffset, _, mode) if matches!(v.ty, Ty::F32 | Ty::U32) => {
                if mode.clamp {
                    normalize(UNIT | NONNEG)
                } else if mode.scale == Scale::Four {
                    normalize(B16)
                } else {
                    normalize(UNIT)
                }
            }
            Op::Fp(FpOp::CubeId, _, mode) if v.ty == Ty::F32 => {
                apply_clamp(apply_scale(normalize(B16 | NONNEG), mode.scale), mode)
            }
            Op::Fp(FpOp::CubeSc | FpOp::CubeTc | FpOp::CubeMa, _, mode)
                if v.ty == Ty::F32 && mode.clamp && mode.dx10_clamp =>
            {
                normalize(UNIT | NONNEG)
            }
            Op::Loaded(e) => m
                .values
                .get(e.0.index())
                .filter(|ev| ev.guard.is_none())
                .and_then(|ev| match &ev.op {
                    Op::Mem(a) => Some(mem_facts(m, a)),
                    _ => None,
                })
                .unwrap_or(0),
            _ => 0,
        };
    }
    // Clock of each value's last evaluation and last change: unchanged operands cannot change a direct reader.
    let (mut evaluated, mut moved) = (vec![0u32; n], vec![0u32; n]);
    let mut clock = 1;
    for iter in 0.. {
        let mut changed = false;
        for &(i, direct) in &derived {
            if direct && iter > 0 {
                let mut stale = false;
                m.values[i].op.for_each_operand(|x| stale |= moved.get(x.index()).is_some_and(|&t| t > evaluated[i]));
                if !stale {
                    continue;
                }
            }
            evaluated[i] = clock;
            let next = facts[i] & eval_value(m, i, &m.values[i], &facts);
            if next != facts[i] {
                facts[i] = if iter >= 16 { 0 } else { next };
                clock += 1;
                moved[i] = clock;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    facts
}

fn fp_facts(m: &Module, fop: FpOp, a: &[ValueId], mode: &FpMode, at: &impl Fn(ValueId) -> u16) -> u16 {
    if !super::post32_fop(fop) {
        return 0;
    }
    let arg = |k: usize| {
        a.get(k)
            .map_or(0, |&x| apply_sign_mods(at(x), mode.absolute[k], mode.negate[k]))
    };
    let square = a.len() >= 2
        && a[0] == a[1]
        && mode.negate[0] == mode.negate[1]
        && mode.absolute[0] == mode.absolute[1];
    let r = match fop {
        FpOp::Min if a.len() >= 2 => apply_scale(min_fact(arg(0), arg(1)), mode.scale),
        FpOp::Max if a.len() >= 2 => apply_scale(max_fact(arg(0), arg(1)), mode.scale),
        FpOp::Min3 if a.len() >= 3 => {
            apply_scale(min_fact(min_fact(arg(0), arg(1)), arg(2)), mode.scale)
        }
        FpOp::Max3 if a.len() >= 3 => {
            apply_scale(max_fact(max_fact(arg(0), arg(1)), arg(2)), mode.scale)
        }
        FpOp::Med3 if a.len() >= 3 => {
            let (f0, f1, f2) = (arg(0), arg(1), arg(2));
            let two = (f0 & f1) | (f1 & f2) | (f0 & f2);
            let mut inner = two
                & (FINITE
                    | UNIT
                    | B16
                    | B32
                    | SMALL
                    | B60
                    | NO_NEG_INF
                    | NO_POS_INF
                    | NONNEG
                    | NONPOS
                    | GE_NEG_SMALL
                    | LE_POS_SMALL
                    | NOT_NAN);
            for bit in [NONZERO, GE_M30, GE_ONE] {
                let pos_b = NONNEG | bit;
                let neg_b = NONPOS | bit;
                let two_pos = [f0, f1, f2].into_iter().filter(|&f| f & pos_b == pos_b).count() >= 2;
                let two_neg = [f0, f1, f2].into_iter().filter(|&f| f & neg_b == neg_b).count() >= 2;
                if ((f0 & f1 & f2) & bit != 0) || two_pos || two_neg {
                    inner |= bit;
                }
            }
            apply_scale(inner, mode.scale)
        }
        FpOp::Floor | FpOp::Ceil | FpOp::Trunc | FpOp::RoundEven if !a.is_empty() => {
            let fa = arg(0);
            let mut inner = fa & !LOWER_MASK;
            if fa & GE_ONE != 0 {
                inner |= GE_ONE;
            }
            if fop == FpOp::Ceil && fa & (NONNEG | NONZERO) == (NONNEG | NONZERO) {
                inner |= GE_ONE | NONNEG;
            }
            if fop == FpOp::Floor && fa & (NONPOS | NONZERO) == (NONPOS | NONZERO) {
                inner |= GE_ONE | NONPOS;
            }
            apply_scale(normalize(inner), mode.scale)
        }
        FpOp::Fract if !a.is_empty() => {
            let inner = if arg(0) & FINITE != 0 { normalize(UNIT | NONNEG) } else { 0 };
            apply_scale(inner, mode.scale)
        }
        FpOp::Sin | FpOp::Cos | FpOp::FrexpMant if !a.is_empty() => {
            let inner = if arg(0) & FINITE != 0 { normalize(UNIT) } else { 0 };
            apply_scale(inner, mode.scale)
        }
        FpOp::Sqrt if !a.is_empty() => {
            let fa = arg(0);
            let inner = if fa & NONNEG != 0 {
                let mut s = NONNEG | (fa & (FINITE | UNIT | B16 | B32 | SMALL | B60 | LOWER_MASK));
                if fa & B60 != 0 {
                    s |= B32;
                }
                normalize(s)
            } else {
                0
            };
            apply_scale(inner, mode.scale)
        }
        FpOp::Exp2 if !a.is_empty() => {
            let fa = arg(0);
            let mut inner = if fa & NOT_NAN_MASK != 0 { NONNEG } else { 0 };
            if fa & NONNEG != 0 {
                inner |= GE_ONE | NONNEG;
            }
            if fa & NONPOS != 0 {
                inner |= UNIT;
            }
            if fa & UNIT != 0 {
                inner |= B16 | GE_M30;
            }
            if fa & B16 != 0 {
                inner |= B32 | GE_M30 | NONNEG;
            }
            apply_scale(inner, mode.scale)
        }
        FpOp::Log2 if !a.is_empty() => {
            let fa = arg(0);
            let mut inner = if fa & NONNEG != 0 { NOT_NAN } else { 0 };
            if fa & (FINITE | NONNEG | NONZERO) == (FINITE | NONNEG | NONZERO) {
                inner |= B32;
            } else if fa & (FINITE | NONNEG) == (FINITE | NONNEG) {
                inner |= LE_POS_SMALL;
            }
            if fa & (UNIT | NONNEG) == (UNIT | NONNEG) {
                inner |= NONPOS;
            }
            if fa & (GE_ONE | NONNEG) == (GE_ONE | NONNEG) {
                inner |= NONNEG;
            }
            apply_scale(inner, mode.scale)
        }
        FpOp::Rcp | FpOp::RcpIflag if !a.is_empty() => {
            let fa = arg(0);
            let mut inner = if fa & NONZERO != 0 {
                FINITE | (fa & (NONNEG | NONPOS))
            } else if fa & NOT_NAN != 0 {
                NOT_NAN
            } else {
                0
            };
            if fa & GE_M30 != 0 {
                inner |= B32;
            }
            if fa & GE_ONE != 0 {
                inner |= UNIT;
            }
            if fa & B60 != 0 {
                inner |= NONZERO;
            }
            if fa & B16 != 0 {
                inner |= GE_M30;
            }
            if fa & UNIT != 0 {
                inner |= GE_ONE;
            }
            let r = apply_scale(inner, mode.scale);
            if fa & B60 != 0 { normalize(r | NONZERO) } else { r }
        }
        FpOp::Rsq if !a.is_empty() => {
            let fa = arg(0);
            let need = NONNEG | NONZERO;
            if fa & need == need {
                let mut inner = FINITE | NONNEG;
                if fa & GE_M30 != 0 {
                    inner |= B32;
                }
                if fa & GE_ONE != 0 {
                    inner |= UNIT;
                }
                if fa & FINITE != 0 {
                    inner |= NONZERO;
                }
                if fa & B60 != 0 {
                    inner |= GE_M30;
                }
                if fa & UNIT != 0 {
                    inner |= GE_ONE;
                }
                // `rsq(FLT_MIN) * 4 = 2^65` stays finite and `rsq(FLT_MAX) * 0.5 > 2^-65` stays normal under any OMOD scale.
                let keep = FINITE | NONNEG | if fa & FINITE != 0 { NONZERO } else { 0 };
                normalize(apply_scale(inner, mode.scale) | keep)
            } else if fa & NONNEG != 0 {
                // `rsq(-0.0) = -Inf`, so NONNEG without NONZERO cannot propagate NONNEG or FINITE.
                let mut inner = NOT_NAN;
                if fa & FINITE != 0 {
                    inner |= NONZERO;
                }
                if fa & B60 != 0 {
                    inner |= GE_M30;
                }
                if fa & UNIT != 0 {
                    inner |= GE_ONE;
                }
                let r = apply_scale(inner, mode.scale);
                if fa & FINITE != 0 { normalize(r | NONZERO) } else { r }
            } else {
                0
            }
        }
        FpOp::Add if a.len() >= 2 => add_inner(arg(0), arg(1), mode.scale),
        FpOp::Sub if a.len() >= 2 => {
            add_inner(arg(0), apply_sign_mods(arg(1), false, true), mode.scale)
        }
        FpOp::Mul if a.len() >= 2 => {
            let (fa, fb) = (arg(0), arg(1));
            let mut r = apply_scale(mul_inner(fa, fb, square, mode.legacy), mode.scale);
            if (fa & fb) & B60 != 0 {
                r = normalize(r | FINITE);
            }
            r
        }
        FpOp::Mad | FpOp::Fma if a.len() >= 3 => {
            let (fa, fb, fc) = (arg(0), arg(1), arg(2));
            let p = mul_inner(fa, fb, square, mode.legacy);
            let mut r = add_inner(p, fc, mode.scale);
            if fa & B60 != 0 && fb & B60 != 0 && fc & B60 != 0 {
                r = normalize(r | FINITE);
            } else if fa & FINITE != 0 && fb & FINITE != 0 && fc & FINITE != 0 {
                r = normalize(r | NOT_NAN);
            }
            r
        }
        FpOp::Ldexp if a.len() >= 2 => {
            let fa = arg(0);
            let exp_bits = m
                .values
                .get(a[1].index())
                .filter(|ev| ev.guard.is_none())
                .and_then(word_bits);
            if let Some(eb) = exp_bits {
                let e = eb as i32;
                let mut inner = 0;
                if (-16..=16).contains(&e) {
                    if e == 0 {
                        inner = fa;
                    } else if e > 0 {
                        inner = fa & (LOWER_MASK | NONNEG | NONPOS | NOT_NAN);
                        if fa & B60 != 0 {
                            inner |= FINITE;
                        }
                    } else {
                        inner = fa & (UNIT | B16 | B32 | SMALL | B60 | FINITE | NONNEG | NONPOS | NOT_NAN);
                    }
                }
                apply_scale(normalize(inner), mode.scale)
            } else {
                0
            }
        }
        _ => 0,
    };
    apply_clamp(r, mode)
}

fn apply_clamp(r: u16, mode: &FpMode) -> u16 {
    apply_clamp_flags(r, mode.clamp, mode.dx10_clamp)
}

fn apply_clamp_flags(r: u16, clamp: bool, dx10_clamp: bool) -> u16 {
    if clamp && (dx10_clamp || r & NOT_NAN_MASK != 0) {
        let mut keep = 0;
        for bit in [NONZERO, GE_M30, GE_ONE] {
            if r & (NONNEG | bit) == (NONNEG | bit) {
                keep |= bit;
            }
        }
        normalize(UNIT | NONNEG | keep)
    } else {
        r
    }
}

fn f32_to_f16_facts(f: u16, scale: Scale) -> u16 {
    let mut r = f & (GE_ONE | NONNEG | NONPOS | NOT_NAN);
    if f & UNIT != 0 {
        r |= UNIT;
    } else if f & B16 != 0 {
        r |= B16;
    }
    match scale {
        Scale::One => normalize(r),
        Scale::Half => {
            let mut s = r & !LOWER_MASK;
            if r & GE_ONE != 0 {
                s |= GE_M30;
            }
            normalize(s)
        }
        Scale::Two | Scale::Four => {
            let mut s = r & (GE_ONE | NONNEG | NONPOS | NOT_NAN);
            if r & UNIT != 0 {
                s |= B16;
            } else if r & B16 != 0 {
                s |= B32;
            }
            normalize(s)
        }
    }
}

pub(super) fn half_lane_facts(
    m: &Module,
    facts: &[u16],
    id: ValueId,
    hi: bool,
    flush_half: bool,
    depth: u8,
) -> u16 {
    if depth == 0 {
        return 0;
    }
    let Some(v) = m.values.get(id.index()) else {
        return 0;
    };
    if v.guard.is_some() {
        return 0;
    }
    match &v.op {
        Op::Bits(w) => match v.ty {
            Ty::F16 if !hi => const_half_facts(*w as u16, flush_half),
            Ty::F16X2 | Ty::U32 => {
                let h = if hi { (*w >> 16) as u16 } else { *w as u16 };
                const_half_facts(h, flush_half)
            }
            _ => 0,
        },
        Op::Bitcast(src) => match m.values.get(src.index()) {
            Some(sv)
                if (matches!(v.ty, Ty::F16X2 | Ty::U32) && matches!(sv.ty, Ty::F16X2 | Ty::U32))
                    || (v.ty == Ty::F16 && sv.ty == Ty::U16) =>
            {
                half_lane_facts(m, facts, *src, hi, flush_half, depth - 1)
            }
            _ => 0,
        },
        Op::Compose(parts) if v.ty == Ty::F16X2 && parts.len() == 2 => {
            half_lane_facts(m, facts, parts[usize::from(hi)], false, flush_half, depth - 1)
        }
        Op::Extract { value, index } if v.ty == Ty::F16 && !hi => {
            match m.values.get(value.index()).filter(|sv| sv.guard.is_none()) {
                Some(sv) if sv.ty == Ty::F16X2 => {
                    half_lane_facts(m, facts, *value, *index == 1, flush_half, depth - 1)
                }
                Some(sv) if matches!(sv.ty, Ty::V(Scalar::F16, _)) => match &sv.op {
                    Op::Compose(parts) => parts
                        .get(usize::from(*index))
                        .map_or(0, |&p| half_lane_facts(m, facts, p, false, flush_half, depth - 1)),
                    Op::Loaded(e) => m
                        .values
                        .get(e.0.index())
                        .filter(|ev| ev.guard.is_none())
                        .and_then(|ev| match &ev.op {
                            Op::Mem(a) => Some(half_mem_facts(a)),
                            _ => None,
                        })
                        .unwrap_or(0),
                    _ => 0,
                },
                _ => 0,
            }
        }
        Op::Loaded(e) if matches!(v.ty, Ty::F16 | Ty::F16X2 | Ty::V(Scalar::F16, _)) => m
            .values
            .get(e.0.index())
            .filter(|ev| ev.guard.is_none())
            .and_then(|ev| match &ev.op {
                Op::Mem(a) => Some(half_mem_facts(a)),
                _ => None,
            })
            .unwrap_or(0),
        Op::Select { yes, no, .. } if matches!(v.ty, Ty::F16 | Ty::F16X2) => {
            half_lane_facts(m, facts, *yes, hi, flush_half, depth - 1)
                & half_lane_facts(m, facts, *no, hi, flush_half, depth - 1)
        }
        Op::Cvt(CvtOp::Float, args, mode) if v.ty == Ty::F16 && !hi => {
            let raw = match args
                .as_slice()
                .first()
                .and_then(|&s| m.values.get(s.index()).map(|sv| (s, sv)))
            {
                Some((src, sv)) if sv.ty == Ty::F32 => {
                    let f = apply_sign_mods(
                        facts.get(src.index()).copied().unwrap_or(0),
                        mode.absolute[0],
                        mode.negate[0],
                    );
                    f32_to_f16_facts(f, mode.scale)
                }
                Some((src, sv)) if sv.ty == Ty::F16 => {
                    let sub_flush = flush_half || mode.flush_input || mode.flush_output;
                    let f = apply_sign_mods(
                        half_lane_facts(m, facts, src, false, sub_flush, depth - 1),
                        mode.absolute[0],
                        mode.negate[0],
                    );
                    f32_to_f16_facts(f, mode.scale)
                }
                _ => 0,
            };
            apply_clamp(raw, mode)
        }
        Op::Cvt(CvtOp::PackRtz, args, mode) if v.ty == Ty::F16X2 => {
            let lane = usize::from(hi);
            args.as_slice()
                .get(lane)
                .and_then(|&src| m.values.get(src.index()).filter(|sv| sv.ty == Ty::F32).map(|_| src))
                .map_or(0, |src| {
                    let f = apply_sign_mods(
                        facts.get(src.index()).copied().unwrap_or(0),
                        mode.absolute[lane],
                        mode.negate[lane],
                    );
                    f32_to_f16_facts(f, Scale::One)
                })
        }
        Op::Host(HostOp::Clamp01 { dx10: true, .. }) if v.ty == Ty::F16 && !hi => {
            normalize(UNIT | NONNEG)
        }
        Op::Fp(_, _, mode) if matches!(v.ty, Ty::F16 | Ty::F16X2) && mode.clamp && mode.dx10_clamp => {
            normalize(UNIT | NONNEG)
        }
        Op::Int(IntOp::And, args) if v.ty == Ty::U32 && !hi => match args.as_slice() {
            &[a, b] if m.values.get(b.index()).and_then(word_bits) == Some(0xffff) => {
                half_lane_facts(m, facts, a, false, flush_half, depth - 1)
            }
            &[a, b] if m.values.get(a.index()).and_then(word_bits) == Some(0xffff) => {
                half_lane_facts(m, facts, b, false, flush_half, depth - 1)
            }
            _ => 0,
        },
        Op::Int(IntOp::Lshr, args) if v.ty == Ty::U32 && !hi => match args.as_slice() {
            &[src, sh] if m.values.get(sh.index()).and_then(word_bits) == Some(16) => {
                half_lane_facts(m, facts, src, true, flush_half, depth - 1)
            }
            _ => 0,
        },
        _ => 0,
    }
}
