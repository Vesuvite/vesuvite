use crate::v2::ir::{
    CompType, ImageOp, IntOp, MemAccess, MemOp, MemSpace, Module, Op, SampleKind, Scale, Ty, Value,
    ValueId,
};

// Magnitude lower bounds (NONZERO >= 2^-126, GE_M30 >= 2^-30, GE_ONE >= 1.0) imply NOT_NAN and allow +-Inf unless FINITE is set; upper tiers are UNIT <= 1, B16 <= 16, B32 <= 2^32, SMALL <= 2^50, B60 <= 2^60.
pub(super) const FINITE: u16 = 1 << 0;
pub(super) const NONZERO: u16 = 1 << 1;
pub(super) const UNIT: u16 = 1 << 2;
pub(super) const B16: u16 = 1 << 3;
pub(super) const B32: u16 = 1 << 4;
pub(super) const SMALL: u16 = 1 << 5;
pub(super) const B60: u16 = 1 << 6;
pub(super) const NO_NEG_INF: u16 = 1 << 7;
pub(super) const NO_POS_INF: u16 = 1 << 8;
pub(super) const NONNEG: u16 = 1 << 9;
pub(super) const NONPOS: u16 = 1 << 10;
pub(super) const GE_NEG_SMALL: u16 = 1 << 11;
pub(super) const LE_POS_SMALL: u16 = 1 << 12;
pub(super) const GE_M30: u16 = 1 << 13;
pub(super) const GE_ONE: u16 = 1 << 14;
pub(super) const NOT_NAN: u16 = 1 << 15;
pub(super) const ALL_FACTS: u16 = FINITE
    | NONZERO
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
    | GE_M30
    | GE_ONE
    | NOT_NAN;
pub(super) const LOWER_MASK: u16 = NONZERO | GE_M30 | GE_ONE;
pub(super) const NOT_NAN_MASK: u16 = FINITE
    | LOWER_MASK
    | NO_NEG_INF
    | NO_POS_INF
    | NONNEG
    | NONPOS
    | GE_NEG_SMALL
    | LE_POS_SMALL
    | NOT_NAN;
const MAG_MASK: u16 = FINITE | LOWER_MASK | UNIT | B16 | B32 | SMALL | B60 | NOT_NAN;

pub(super) fn normalize(mut f: u16) -> u16 {
    if f & GE_ONE != 0 {
        f |= GE_M30;
    }
    if f & GE_M30 != 0 {
        f |= NONZERO;
    }
    if f & UNIT != 0 {
        f |= B16;
    }
    if f & B16 != 0 {
        f |= B32;
    }
    if f & B32 != 0 {
        f |= SMALL;
    }
    if f & NONNEG != 0 {
        f |= GE_NEG_SMALL;
    }
    if f & NONPOS != 0 {
        f |= LE_POS_SMALL;
    }
    if f & GE_NEG_SMALL != 0 && f & LE_POS_SMALL != 0 {
        f |= SMALL;
    }
    if f & SMALL != 0 {
        f |= B60 | GE_NEG_SMALL | LE_POS_SMALL;
    }
    if f & B60 != 0 {
        f |= FINITE;
    }
    if f & GE_NEG_SMALL != 0 {
        f |= NO_NEG_INF;
    }
    if f & LE_POS_SMALL != 0 {
        f |= NO_POS_INF;
    }
    if f & NO_NEG_INF != 0 && f & NO_POS_INF != 0 {
        f |= FINITE;
    }
    if f & FINITE != 0 {
        f |= NO_NEG_INF | NO_POS_INF;
    }
    if f & NOT_NAN_MASK != 0 {
        f |= NOT_NAN;
    }
    f
}

pub(super) fn apply_sign_mods(mut f: u16, abs: bool, neg: bool) -> u16 {
    if abs {
        let not_nan = f & NOT_NAN_MASK != 0;
        f &= MAG_MASK;
        if f & FINITE != 0 {
            f |= NO_NEG_INF | NO_POS_INF | NONNEG;
        } else if not_nan {
            f |= NO_NEG_INF | NONNEG;
        }
    }
    if neg {
        let (ge, le) = (f & NO_NEG_INF != 0, f & NO_POS_INF != 0);
        let (nn, np) = (f & NONNEG != 0, f & NONPOS != 0);
        let (gs, ls) = (f & GE_NEG_SMALL != 0, f & LE_POS_SMALL != 0);
        f &= !(NO_NEG_INF | NO_POS_INF | NONNEG | NONPOS | GE_NEG_SMALL | LE_POS_SMALL);
        if ge {
            f |= NO_POS_INF;
        }
        if le {
            f |= NO_NEG_INF;
        }
        if nn {
            f |= NONPOS;
        }
        if np {
            f |= NONNEG;
        }
        if gs {
            f |= LE_POS_SMALL;
        }
        if ls {
            f |= GE_NEG_SMALL;
        }
    }
    normalize(f)
}

pub(super) fn sign_mask_op(m: &Module, v: &Value) -> Option<(ValueId, bool, bool)> {
    let Op::Int(kind @ (IntOp::And | IntOp::Xor), args) = &v.op else {
        return None;
    };
    let &[a, b] = args.as_slice() else {
        return None;
    };
    let sign = if *kind == IntOp::And { 0x7fff_ffff } else { 0x8000_0000 };
    let is_mask = |id: ValueId| {
        m.values.get(id.index()).is_some_and(|k| {
            k.ty == Ty::U32 && k.guard.is_none() && matches!(k.op, Op::Bits(w) if w == sign)
        })
    };
    let (abs, neg) = (*kind == IntOp::And, *kind == IntOp::Xor);
    if is_mask(b) {
        Some((a, abs, neg))
    } else if is_mask(a) {
        Some((b, abs, neg))
    } else {
        None
    }
}

/// The value whose bits `x` carries through bitcasts and sign-bit `And`/`Xor` masks.
pub(super) fn bits_source(m: &Module, mut x: ValueId) -> ValueId {
    loop {
        let Some(value) = m.values.get(x.index()) else {
            return x;
        };
        x = match &value.op {
            Op::Bitcast(src) => *src,
            _ => match sign_mask_op(m, value) {
                Some((src, _, _)) => src,
                None => return x,
            },
        };
    }
}

pub(super) fn word_bits(v: &Value) -> Option<u32> {
    match v.op {
        Op::Bits(w) if v.guard.is_none() && matches!(v.ty, Ty::F32 | Ty::U32) => {
            u32::try_from(w).ok()
        }
        _ => None,
    }
}

pub(super) fn h2f_const_bits(h: u16) -> u32 {
    let h = u32::from(h);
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

pub(super) fn const_half_facts(h: u16, flush: bool) -> u16 {
    let h = if flush && (h & 0x7c00) == 0 { h & 0x8000 } else { h };
    const_facts(h2f_const_bits(h))
}

pub(super) fn const_facts(w: u32) -> u16 {
    let exp = (w >> 23) & 0xff;
    if exp == 0xff {
        return if (w & 0x007f_ffff) == 0 { NOT_NAN } else { 0 };
    }
    let mut f = FINITE;
    if exp != 0 {
        f |= NONZERO;
    }
    let mag = w & 0x7fff_ffff;
    if mag >= (97 << 23) {
        f |= GE_M30;
    }
    if mag >= 0x3f80_0000 {
        f |= GE_ONE;
    }
    if mag <= 0x3f80_0000 {
        f |= UNIT;
    }
    if mag <= (131 << 23) {
        f |= B16;
    }
    if mag <= (159 << 23) {
        f |= B32;
    }
    if mag <= (177 << 23) {
        f |= SMALL;
    }
    if mag <= (187 << 23) {
        f |= B60;
    }
    if w >> 31 == 0 || mag == 0 {
        f |= NONNEG;
    }
    if w >> 31 != 0 || mag == 0 {
        f |= NONPOS;
    }
    normalize(f)
}

fn norm_view_facts(a: &MemAccess) -> u16 {
    match a.op {
        MemOp::Image(
            ImageOp::Sample { kind: SampleKind::Compare, .. }
            | ImageOp::Gather4 { kind: SampleKind::Compare, .. },
        ) => {
            return normalize(UNIT | NONNEG);
        }
        MemOp::Load
        | MemOp::Image(ImageOp::Load { .. } | ImageOp::Sample { .. } | ImageOp::Gather4 { .. }) => {
        }
        _ => return 0,
    }
    match a.view.map(|vk| vk.comp) {
        Some(CompType::Unorm) => normalize(UNIT | NONNEG),
        Some(CompType::Snorm) => normalize(UNIT),
        _ => 0,
    }
}

pub(super) fn mem_facts(m: &Module, a: &MemAccess) -> u16 {
    if a.flags.d16 || a.flags.tfe || a.flags.lwe {
        return 0;
    }
    if a.op == MemOp::Load && a.space == MemSpace::CodeConst {
        return m
            .code_consts
            .as_ref()
            .filter(|cc| !cc.words.is_empty())
            .map_or(0, |cc| {
                cc.words.iter().fold(const_facts(0), |acc, &w| acc & const_facts(w))
            });
    }
    norm_view_facts(a)
}

pub(super) fn half_mem_facts(a: &MemAccess) -> u16 {
    if !a.flags.d16 || a.flags.tfe || a.flags.lwe {
        return 0;
    }
    norm_view_facts(a)
}

pub(super) fn apply_scale(f: u16, scale: Scale) -> u16 {
    match scale {
        Scale::One => normalize(f),
        Scale::Half => {
            let mut r = f & !LOWER_MASK;
            if f & GE_ONE != 0 {
                r |= GE_M30;
            } else if f & GE_M30 != 0 {
                r |= NONZERO;
            }
            normalize(r)
        }
        Scale::Two | Scale::Four => {
            let mut r = f & (LOWER_MASK | NONNEG | NONPOS | NOT_NAN);
            if f & UNIT != 0 {
                r |= B16;
            } else if f & B16 != 0 {
                r |= B32;
            } else if f & B32 != 0 {
                r |= SMALL;
            } else if f & SMALL != 0 {
                r |= B60;
            } else if f & B60 != 0 {
                r |= FINITE;
            }
            normalize(r)
        }
    }
}

pub(super) fn min_fact(fa: u16, fb: u16) -> u16 {
    let mut r = 0;
    if (fa | fb) & NOT_NAN != 0 {
        r |= NOT_NAN;
    }
    if (fa | fb) & NO_POS_INF != 0 {
        r |= NO_POS_INF;
    }
    if (fa & fb) & NO_NEG_INF != 0 {
        r |= NO_NEG_INF;
    }
    if (fa | fb) & LE_POS_SMALL != 0 {
        r |= LE_POS_SMALL;
    }
    if (fa & fb) & GE_NEG_SMALL != 0 {
        r |= GE_NEG_SMALL;
    }
    if (fa & fb) & NONNEG != 0 {
        r |= NONNEG;
    }
    if (fa | fb) & NONPOS != 0 {
        r |= NONPOS;
    }
    for bit in [NONZERO, GE_M30, GE_ONE] {
        let neg_b = NONPOS | bit;
        if (fa & fb) & bit != 0 || fa & neg_b == neg_b || fb & neg_b == neg_b {
            r |= bit;
        }
    }
    for tier in [UNIT, B16, B32, SMALL, B60] {
        let t_nn = tier | NONNEG;
        if (fa & fb) & tier != 0
            || (fa & t_nn == t_nn && fb & NONNEG != 0)
            || (fb & t_nn == t_nn && fa & NONNEG != 0)
        {
            r |= tier;
        }
    }
    normalize(r)
}

pub(super) fn max_fact(fa: u16, fb: u16) -> u16 {
    let mut r = 0;
    if (fa | fb) & NOT_NAN != 0 {
        r |= NOT_NAN;
    }
    if (fa | fb) & NO_NEG_INF != 0 {
        r |= NO_NEG_INF;
    }
    if (fa & fb) & NO_POS_INF != 0 {
        r |= NO_POS_INF;
    }
    if (fa | fb) & GE_NEG_SMALL != 0 {
        r |= GE_NEG_SMALL;
    }
    if (fa & fb) & LE_POS_SMALL != 0 {
        r |= LE_POS_SMALL;
    }
    if (fa | fb) & NONNEG != 0 {
        r |= NONNEG;
    }
    if (fa & fb) & NONPOS != 0 {
        r |= NONPOS;
    }
    for bit in [NONZERO, GE_M30, GE_ONE] {
        let pos_b = NONNEG | bit;
        if (fa & fb) & bit != 0 || fa & pos_b == pos_b || fb & pos_b == pos_b {
            r |= bit;
        }
    }
    for tier in [UNIT, B16, B32, SMALL, B60] {
        let t_np = tier | NONPOS;
        if (fa & fb) & tier != 0
            || (fa & t_np == t_np && fb & NONPOS != 0)
            || (fb & t_np == t_np && fa & NONPOS != 0)
        {
            r |= tier;
        }
    }
    normalize(r)
}

pub(super) fn mul_inner(fa: u16, fb: u16, square: bool, legacy: bool) -> u16 {
    let mut r = 0;
    let tier = |f: u16| -> u8 {
        if f & UNIT != 0 {
            0
        } else if f & B16 != 0 {
            4
        } else if f & B32 != 0 {
            32
        } else if f & SMALL != 0 {
            50
        } else if f & B60 != 0 {
            60
        } else if f & FINITE != 0 {
            127
        } else {
            255
        }
    };
    let (ea, eb) = (tier(fa), tier(fb));
    if ea < 255 && eb < 255 {
        let sum = u16::from(ea) + u16::from(eb);
        if sum == 0 {
            r |= UNIT;
        } else if sum <= 4 {
            r |= B16;
        } else if sum <= 32 {
            r |= B32;
        } else if sum <= 50 {
            r |= SMALL;
        } else if sum <= 60 {
            r |= B60;
        } else if sum <= 127 {
            r |= FINITE;
        }
    }
    if fa & GE_ONE != 0 && fb & GE_ONE != 0 {
        r |= GE_ONE;
    } else if (fa & GE_ONE != 0 && fb & GE_M30 != 0) || (fa & GE_M30 != 0 && fb & GE_ONE != 0) {
        r |= GE_M30;
    } else if fa & GE_M30 != 0 && fb & GE_M30 != 0 {
        r |= NONZERO;
    }
    if (fa & fb) & FINITE != 0
        || (legacy && (fa & fb) & NOT_NAN != 0)
        || (fa & fb) & (NOT_NAN | NONZERO) == (NOT_NAN | NONZERO)
    {
        r |= NOT_NAN;
    }
    let defined = r & NOT_NAN != 0;
    if square {
        if fa & NOT_NAN_MASK != 0 {
            r |= NONNEG;
        }
    } else if defined {
        if (fa & fb) & NONNEG != 0 || (fa & fb) & NONPOS != 0 {
            r |= NONNEG;
        }
        if (fa & NONNEG != 0 && fb & NONPOS != 0) || (fa & NONPOS != 0 && fb & NONNEG != 0) {
            r |= NONPOS;
        }
    }
    normalize(r)
}

pub(super) fn add_inner(fa: u16, fb: u16, scale: Scale) -> u16 {
    let mut r = if (fa & fb) & FINITE != 0 { NOT_NAN } else { 0 };
    let half = scale == Scale::Half;
    let opp = (fa & NONNEG != 0 && fb & NONPOS != 0) || (fa & NONPOS != 0 && fb & NONNEG != 0);
    if opp && matches!(scale, Scale::One | Scale::Half) {
        for tier in [UNIT, B16, B32, SMALL, B60, FINITE] {
            if (fa & fb) & tier != 0 {
                r |= tier;
                break;
            }
        }
    } else if (fa & fb) & UNIT != 0 {
        r |= if half { UNIT } else { B16 };
    } else if (fa & fb) & B16 != 0 {
        r |= if half { B16 } else { B32 };
    } else if (fa & fb) & B32 != 0 {
        r |= if half { B32 } else { SMALL };
    } else if (fa & fb) & SMALL != 0 {
        r |= if half { SMALL } else { B60 };
    } else if (fa & fb) & B60 != 0 {
        r |= if half { B60 } else { FINITE };
    }
    if (fa & NO_NEG_INF != 0 && fb & NONNEG != 0) || (fb & NO_NEG_INF != 0 && fa & NONNEG != 0) {
        r |= NO_NEG_INF;
    }
    if (fa & NO_POS_INF != 0 && fb & NONPOS != 0) || (fb & NO_POS_INF != 0 && fa & NONPOS != 0) {
        r |= NO_POS_INF;
    }
    if matches!(scale, Scale::One | Scale::Half) {
        if (fa & GE_NEG_SMALL != 0 && fb & NONNEG != 0)
            || (fb & GE_NEG_SMALL != 0 && fa & NONNEG != 0)
        {
            r |= GE_NEG_SMALL;
        }
        if (fa & LE_POS_SMALL != 0 && fb & NONPOS != 0)
            || (fb & LE_POS_SMALL != 0 && fa & NONPOS != 0)
        {
            r |= LE_POS_SMALL;
        }
    }
    if (fa & fb) & NONNEG != 0 {
        r |= NONNEG;
        for bit in [NONZERO, GE_M30, GE_ONE] {
            let pos_b = NONNEG | bit;
            if fa & pos_b == pos_b || fb & pos_b == pos_b {
                if !half {
                    r |= bit;
                } else if bit == GE_ONE {
                    r |= GE_M30;
                }
            }
        }
    }
    if (fa & fb) & NONPOS != 0 {
        r |= NONPOS;
        for bit in [NONZERO, GE_M30, GE_ONE] {
            let neg_b = NONPOS | bit;
            if fa & neg_b == neg_b || fb & neg_b == neg_b {
                if !half {
                    r |= bit;
                } else if bit == GE_ONE {
                    r |= GE_M30;
                }
            }
        }
    }
    normalize(r)
}
