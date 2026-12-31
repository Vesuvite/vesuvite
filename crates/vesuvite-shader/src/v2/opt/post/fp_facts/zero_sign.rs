use crate::v2::opt::post::rows::Rows;
use super::lattice::{
    FINITE, GE_M30, GE_ONE, NONNEG, NONPOS, NONZERO, apply_sign_mods, bits_source, sign_mask_op,
    word_bits,
};
use crate::v2::ir::{
    Address, CompType, CvtOp, FpMode, FpOp, HostOp, ImageOp, IntOp, LaneOp, MemAccess, MemOp,
    MixDst, MixSrc, Module, Op, Precision, Rounding, SampleKind, Scalar, Scale, Ty, ValueId,
};

fn is_abs_mask(m: &Module, user: usize, src: ValueId) -> bool {
    let v = &m.values[user];
    if !matches!(v.ty, Ty::F32 | Ty::U32) {
        return false;
    }
    if let Op::Int(IntOp::And, args) = &v.op
        && let &[a, b] = args.as_slice()
    {
        let is_mask = |id: ValueId| {
            m.values.get(id.index()).is_some_and(|k| {
                k.ty == Ty::U32 && k.guard.is_none() && matches!(k.op, Op::Bits(0x7fff_ffff))
            })
        };
        return (a == src && is_mask(b)) || (b == src && is_mask(a));
    }
    false
}

pub(super) fn is_sign_passthrough(m: &Module, user: usize, src: ValueId) -> bool {
    let v = &m.values[user];
    if !matches!(v.ty, Ty::F32 | Ty::U32) {
        return false;
    }
    match &v.op {
        Op::Bitcast(s) => *s == src,
        Op::Int(kind @ (IntOp::And | IntOp::Xor), args) if let &[a, b] = args.as_slice() => {
            let sign = if *kind == IntOp::And { 0x7fff_ffff } else { 0x8000_0000 };
            let is_mask = |id: ValueId| {
                m.values.get(id.index()).is_some_and(|k| {
                    k.ty == Ty::U32 && k.guard.is_none() && matches!(k.op, Op::Bits(w) if w == sign)
                })
            };
            (a == src && is_mask(b)) || (b == src && is_mask(a))
        }
        _ => false,
    }
}

pub(super) fn is_pos_zero_lit(m: &Module, mut x: ValueId, abs: bool, neg: bool) -> bool {
    while let Some(v) = m.values.get(x.index()) {
        if v.guard.is_some() {
            return false;
        }
        if let Op::Bitcast(src) = v.op {
            x = src;
        } else {
            return word_bits(v).is_some_and(|w| {
                w & 0x7fff_ffff == 0
                    && ((if abs { 0 } else { w }) ^ if neg { 0x8000_0000 } else { 0 }) == 0
            });
        }
    }
    false
}

fn is_unorm_or_compare_mem(a: &MemAccess) -> bool {
    if a.flags.d16 || a.flags.tfe || a.flags.lwe {
        return false;
    }
    match a.op {
        MemOp::Image(
            ImageOp::Sample { kind: SampleKind::Compare, .. }
            | ImageOp::Gather4 { kind: SampleKind::Compare, .. },
        ) => true,
        MemOp::Load
        | MemOp::Image(ImageOp::Load { .. } | ImageOp::Sample { .. } | ImageOp::Gather4 { .. }) => {
            a.view.map(|vk| vk.comp) == Some(CompType::Unorm)
        }
        _ => false,
    }
}

fn prod_nonneg_no_neg_zero(
    m: &Module,
    facts: &[u16],
    a: &[ValueId],
    mode: &FpMode,
    depth: u8,
) -> bool {
    if a.len() < 2 {
        return false;
    }
    if a[0] == a[1] && mode.absolute[0] == mode.absolute[1] && mode.negate[0] == mode.negate[1] {
        return true;
    }
    let ea = apply_sign_mods(
        facts.get(a[0].index()).copied().unwrap_or(0),
        mode.absolute[0],
        mode.negate[0],
    );
    let eb = apply_sign_mods(
        facts.get(a[1].index()).copied().unwrap_or(0),
        mode.absolute[1],
        mode.negate[1],
    );
    if (ea & eb) & NONNEG != 0 {
        return mode.legacy
            || (no_neg_zero_depth(m, facts, a[0], mode.absolute[0], mode.negate[0], depth)
                && no_neg_zero_depth(m, facts, a[1], mode.absolute[1], mode.negate[1], depth));
    }
    if (ea & eb) & NONPOS != 0 {
        return mode.legacy
            || (no_neg_zero_depth(m, facts, a[0], mode.absolute[0], !mode.negate[0], depth)
                && no_neg_zero_depth(m, facts, a[1], mode.absolute[1], !mode.negate[1], depth));
    }
    false
}

pub(super) fn no_neg_zero(m: &Module, facts: &[u16], x: ValueId, abs: bool, neg: bool) -> bool {
    no_neg_zero_depth(m, facts, x, abs, neg, 8)
}

fn no_neg_zero_depth(m: &Module, facts: &[u16], x: ValueId, abs: bool, neg: bool, depth: u8) -> bool {
    if abs && !neg {
        return true;
    }
    let at = |id: ValueId| facts.get(bits_source(m, id).index()).copied().unwrap_or(0);
    if at(x) & NONZERO != 0 {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let Some(v) = m.values.get(x.index()) else {
        return false;
    };
    if v.guard.is_some() {
        return false;
    }
    if let Some(w) = word_bits(v) {
        let mut b = w;
        if abs {
            b &= 0x7fff_ffff;
        }
        if neg {
            b ^= 0x8000_0000;
        }
        return b >> 31 == 0 || (b & 0x7f80_0000) != 0;
    }
    match &v.op {
        Op::Bitcast(src) => return no_neg_zero_depth(m, facts, *src, abs, neg, depth - 1),
        Op::Select { yes, no, .. } => {
            return no_neg_zero_depth(m, facts, *yes, abs, neg, depth - 1)
                && no_neg_zero_depth(m, facts, *no, abs, neg, depth - 1);
        }
        Op::Phi(arms) => {
            let mut any = false;
            let ok = arms.iter().all(|&(_, a)| {
                if a == x {
                    return true;
                }
                any = true;
                no_neg_zero_depth(m, facts, a, abs, neg, depth - 1)
            });
            return any && ok;
        }
        Op::Host(HostOp::FpSignMod { value, abs: ma, neg: mn }) if !abs => {
            return no_neg_zero_depth(m, facts, *value, *ma, neg ^ *mn, depth - 1);
        }
        _ => {
            if !abs
                && let Some((src, ma, mn)) = sign_mask_op(m, v)
            {
                return no_neg_zero_depth(m, facts, src, ma, neg ^ mn, depth - 1);
            }
        }
    }
    if neg {
        return false;
    }
    match &v.op {
        Op::Fp(fop, args, mode) if v.ty == Ty::F32 => {
            if mode.clamp
                && (super::post32_fop(*fop)
                    || matches!(
                        fop,
                        FpOp::Dot2 { .. }
                            | FpOp::FmaMix(_)
                            | FpOp::CubeId
                            | FpOp::CubeSc
                            | FpOp::CubeTc
                            | FpOp::CubeMa
                    ))
            {
                return true;
            }
            if mode.precision != Precision::Single {
                return false;
            }
            let a = args.as_slice();
            match fop {
                FpOp::Exp2 | FpOp::CubeId => true,
                FpOp::CubeMa => mode.flush_input,
                FpOp::Sqrt if !a.is_empty() => {
                    no_neg_zero_depth(m, facts, a[0], mode.absolute[0], mode.negate[0], depth - 1)
                }
                FpOp::Min | FpOp::Max | FpOp::Min3 | FpOp::Max3 | FpOp::Med3
                    if !a.is_empty() && mode.scale != Scale::Half =>
                {
                    a.iter().enumerate().all(|(k, &arg)| {
                        no_neg_zero_depth(m, facts, arg, mode.absolute[k], mode.negate[k], depth - 1)
                    })
                }
                FpOp::Mul if a.len() >= 2 => {
                    prod_nonneg_no_neg_zero(m, facts, a, mode, depth - 1)
                }
                FpOp::Add | FpOp::Sub if a.len() >= 2 && mode.rounding != Rounding::Negative => {
                    let b_neg = mode.negate[1] ^ (*fop == FpOp::Sub);
                    if a[0] == a[1]
                        && mode.absolute[0] == mode.absolute[1]
                        && mode.negate[0] != b_neg
                    {
                        return true;
                    }
                    if at(a[0]) & GE_M30 != 0 || at(a[1]) & GE_M30 != 0 {
                        return true;
                    }
                    let ea = apply_sign_mods(
                        facts.get(a[0].index()).copied().unwrap_or(0),
                        mode.absolute[0],
                        mode.negate[0],
                    );
                    let eb = apply_sign_mods(
                        facts.get(a[1].index()).copied().unwrap_or(0),
                        mode.absolute[1],
                        b_neg,
                    );
                    let same_sign = (ea & eb) & NONNEG != 0
                        || ((ea & eb) & NONPOS != 0 && mode.scale != Scale::Half);
                    same_sign
                        && no_neg_zero_depth(m, facts, a[0], mode.absolute[0], mode.negate[0], depth - 1)
                        && no_neg_zero_depth(m, facts, a[1], mode.absolute[1], b_neg, depth - 1)
                }
                FpOp::Mad | FpOp::Fma if a.len() >= 3 && mode.rounding != Rounding::Negative => {
                    let ec = apply_sign_mods(
                        facts.get(a[2].index()).copied().unwrap_or(0),
                        mode.absolute[2],
                        mode.negate[2],
                    );
                    ec & NONNEG != 0
                        && prod_nonneg_no_neg_zero(m, facts, a, mode, depth - 1)
                        && no_neg_zero_depth(m, facts, a[2], mode.absolute[2], mode.negate[2], depth - 1)
                }
                _ => false,
            }
        }
        Op::Cvt(CvtOp::Float, _, mode) if v.ty == Ty::F32 && mode.clamp => true,
        Op::Cvt(CvtOp::FromInt { .. } | CvtOp::FromByte(_) | CvtOp::FromNorm { .. }, _, _) if v.ty == Ty::F32 => true,
        Op::Host(HostOp::Clamp01 { .. }) if v.ty == Ty::F32 => true,
        Op::Host(HostOp::Ftz32 { pos_zero: true, .. }) => true,
        Op::Loaded(e) => m
            .values
            .get(e.0.index())
            .filter(|ev| ev.guard.is_none())
            .and_then(|ev| match &ev.op {
                Op::Mem(a) => Some(is_unorm_or_compare_mem(a)),
                _ => None,
            })
            .unwrap_or(false),
        Op::Extract { value, index } => m
            .values
            .get(value.index())
            .filter(|s| s.guard.is_none())
            .is_some_and(|src| match &src.op {
                Op::Compose(parts) => parts
                    .get(usize::from(*index))
                    .is_some_and(|&p| no_neg_zero_depth(m, facts, p, false, false, depth - 1)),
                Op::Loaded(e) if matches!(src.ty, Ty::V(Scalar::F32 | Scalar::U32, _)) => m
                    .values
                    .get(e.0.index())
                    .filter(|ev| ev.guard.is_none())
                    .and_then(|ev| match &ev.op {
                        Op::Mem(a) => Some(is_unorm_or_compare_mem(a)),
                        _ => None,
                    })
                    .unwrap_or(false),
                _ => false,
            }),
        _ => false,
    }
}

pub(super) fn is_pack_u8_float_only(args: &[ValueId], id: ValueId) -> bool {
    args.first() == Some(&id) && args.get(1) != Some(&id) && args.get(2) != Some(&id)
}

fn is_image_float_coord_only(a: &MemAccess, id: ValueId) -> bool {
    matches!(a.op, MemOp::Image(ImageOp::Sample { .. } | ImageOp::Gather4 { .. }))
        && !a.flags.a16
        && a.after.0 != id
        && a.descriptor != Some(id)
        && a.sampler != Some(id)
        && a.lanes.0 != id
        && a.guard != Some(id)
        && !a.data.as_slice().contains(&id)
        && matches!(&a.address, Address::Image { offset, .. } if *offset != Some(id))
}

pub(super) fn is_lane_data_only(lop: &LaneOp, args: &[ValueId], id: ValueId) -> bool {
    match lop {
        LaneOp::ReadFirst | LaneOp::Swizzle(..) => args.first() == Some(&id),
        LaneOp::Read => args.first() == Some(&id) && args.get(1) != Some(&id),
        LaneOp::Bpermute => args.get(1) == Some(&id) && args.first() != Some(&id),
        LaneOp::Dpp { .. } => args.contains(&id),
        _ => false,
    }
}

pub(super) fn is_host_data_only(hop: &HostOp, id: ValueId) -> bool {
    match hop {
        HostOp::SubgroupBroadcast { value, lane } | HostOp::Shuffle { value, lane, .. } => {
            *value == id && *lane != id
        }
        HostOp::SubgroupBroadcastFirst { value } => *value == id,
        HostOp::PairRead { lo, hi, lane, exec } => {
            (*lo == id || *hi == id) && *lane != Some(id) && *exec != Some(id)
        }
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ZeroSignUse {
    Ignored,
    Propagates,
    Observed,
}

fn classify_zero_sign_use(m: &Module, facts: &[u16], cur: usize, u: usize) -> ZeroSignUse {
    let at = |x: ValueId| facts.get(bits_source(m, x).index()).copied().unwrap_or(0);
    let cur_id = ValueId(cur as u32);
    let uv = &m.values[u];
    if uv.guard.is_some_and(|g| g.0 == cur_id) {
        return ZeroSignUse::Observed;
    }
    match &uv.op {
        Op::Fp(FpOp::FmaMix(sel), args, mode) => {
            let a = args.as_slice();
            if a.iter()
                .enumerate()
                .any(|(k, &x)| x == cur_id && sel.src.get(k) != Some(&MixSrc::F32))
            {
                ZeroSignUse::Observed
            } else if a.iter().enumerate().all(|(k, &x)| {
                x != cur_id || mode.absolute.get(k).copied().unwrap_or(false)
            }) {
                ZeroSignUse::Ignored
            } else if sel.dst == MixDst::F32 {
                if mode.clamp { ZeroSignUse::Ignored } else { ZeroSignUse::Propagates }
            } else {
                ZeroSignUse::Observed
            }
        }
        Op::Fp(FpOp::Dot2 { .. }, args, mode) => {
            let a = args.as_slice();
            if a.len() >= 3 && a[2] == cur_id && a[0] != cur_id && a[1] != cur_id {
                if mode.absolute[2] || mode.clamp {
                    ZeroSignUse::Ignored
                } else {
                    ZeroSignUse::Propagates
                }
            } else {
                ZeroSignUse::Observed
            }
        }
        Op::Fp(FpOp::Ldexp, args, mode) if mode.precision == Precision::Single => {
            let a = args.as_slice();
            if a.first() == Some(&cur_id) && a.get(1) != Some(&cur_id) {
                if mode.absolute[0] || mode.clamp {
                    ZeroSignUse::Ignored
                } else {
                    ZeroSignUse::Propagates
                }
            } else {
                ZeroSignUse::Observed
            }
        }
        Op::Fp(FpOp::Class, _, _) => ZeroSignUse::Observed,
        Op::Fp(fop, args, mode) if mode.precision == Precision::Single => {
            let a = args.as_slice();
            if a.iter().enumerate().all(|(k, &x)| x != cur_id || mode.absolute[k]) {
                return ZeroSignUse::Ignored;
            }
            let uarg = |k: usize| {
                apply_sign_mods(
                    facts.get(a[k].index()).copied().unwrap_or(0),
                    mode.absolute[k],
                    mode.negate[k],
                )
            };
            let res = match fop {
                FpOp::Exp2
                | FpOp::Cos
                | FpOp::Log2
                | FpOp::Fract
                | FpOp::Cmp(_)
                | FpOp::CubeId
                | FpOp::CubeMa => ZeroSignUse::Ignored,
                FpOp::Max if a.len() >= 2 && a[0] != a[1] => {
                    let k = usize::from(a[0] == cur_id);
                    if uarg(k) & (NONNEG | NONZERO) == (NONNEG | NONZERO) {
                        ZeroSignUse::Ignored
                    } else {
                        ZeroSignUse::Propagates
                    }
                }
                FpOp::Min if a.len() >= 2 && a[0] != a[1] => {
                    let k = usize::from(a[0] == cur_id);
                    if uarg(k) & (NONPOS | NONZERO) == (NONPOS | NONZERO) {
                        ZeroSignUse::Ignored
                    } else {
                        ZeroSignUse::Propagates
                    }
                }
                FpOp::Max3 if a.len() >= 3 => {
                    if (0..3).any(|k| {
                        a[k] != cur_id && uarg(k) & (NONNEG | NONZERO) == (NONNEG | NONZERO)
                    }) {
                        ZeroSignUse::Ignored
                    } else {
                        ZeroSignUse::Propagates
                    }
                }
                FpOp::Min3 if a.len() >= 3 => {
                    if (0..3).any(|k| {
                        a[k] != cur_id && uarg(k) & (NONPOS | NONZERO) == (NONPOS | NONZERO)
                    }) {
                        ZeroSignUse::Ignored
                    } else {
                        ZeroSignUse::Propagates
                    }
                }
                FpOp::Med3 if a.len() >= 3 && a.iter().filter(|&&x| x == cur_id).count() == 1 => {
                    let all_pos = (0..3).all(|k| {
                        a[k] == cur_id || uarg(k) & (NONNEG | NONZERO) == (NONNEG | NONZERO)
                    });
                    let all_neg = (0..3).all(|k| {
                        a[k] == cur_id || uarg(k) & (NONPOS | NONZERO) == (NONPOS | NONZERO)
                    });
                    if all_pos || all_neg {
                        ZeroSignUse::Ignored
                    } else {
                        ZeroSignUse::Propagates
                    }
                }
                FpOp::Add if a.len() >= 2 => {
                    let other = if a[0] == cur_id && a[1] != cur_id {
                        Some((a[1], 1))
                    } else if a[1] == cur_id && a[0] != cur_id {
                        Some((a[0], 0))
                    } else {
                        None
                    };
                    if other.is_some_and(|(o, ok)| {
                        at(o) & NONZERO != 0
                            || (mode.rounding != Rounding::Negative
                                && no_neg_zero(m, facts, o, mode.absolute[ok], mode.negate[ok]))
                    }) {
                        ZeroSignUse::Ignored
                    } else {
                        ZeroSignUse::Propagates
                    }
                }
                FpOp::Sub if a.len() >= 2 => {
                    let absorbed = if a[0] == cur_id && a[1] != cur_id {
                        at(a[1]) & NONZERO != 0
                            || (mode.rounding != Rounding::Negative
                                && no_neg_zero(m, facts, a[1], mode.absolute[1], !mode.negate[1]))
                    } else if a[1] == cur_id && a[0] != cur_id {
                        at(a[0]) & NONZERO != 0
                            || (mode.rounding != Rounding::Negative
                                && no_neg_zero(m, facts, a[0], mode.absolute[0], mode.negate[0]))
                    } else {
                        false
                    };
                    if absorbed { ZeroSignUse::Ignored } else { ZeroSignUse::Propagates }
                }
                FpOp::Mul
                    if mode.legacy
                        || (a.len() >= 2
                            && a[0] == cur_id
                            && a[1] == cur_id
                            && mode.absolute[0] == mode.absolute[1]) =>
                {
                    ZeroSignUse::Ignored
                }
                FpOp::Mad | FpOp::Fma if a.len() >= 3 => {
                    let legacy_factor = mode.legacy && a[2] != cur_id;
                    let sq_factors = a[0] == cur_id
                        && a[1] == cur_id
                        && a[2] != cur_id
                        && (mode.absolute[0] == mode.absolute[1] || mode.legacy);
                    let factor_into_nz = a[2] != cur_id
                        && ((at(a[2]) & NONZERO != 0
                            && (0..2).all(|k| a[k] == cur_id || at(a[k]) & FINITE != 0))
                            || (mode.rounding != Rounding::Negative
                                && no_neg_zero(
                                    m,
                                    facts,
                                    a[2],
                                    mode.absolute[2],
                                    mode.negate[2],
                                )));
                    let addend_into_nz = a[2] == cur_id
                        && a[0] != cur_id
                        && a[1] != cur_id
                        && ((at(a[0]) & GE_M30 != 0 && at(a[1]) & GE_M30 != 0)
                            || (mode.rounding != Rounding::Negative
                                && (prod_nonneg_no_neg_zero(m, facts, a, mode, 8)
                                    || (mode.legacy
                                        && mode.flush_input
                                        && (at(a[0]) & GE_ONE != 0
                                            || at(a[1]) & GE_ONE != 0)))));
                    if legacy_factor || sq_factors || factor_into_nz || addend_into_nz {
                        ZeroSignUse::Ignored
                    } else {
                        ZeroSignUse::Propagates
                    }
                }
                FpOp::Mul
                | FpOp::Mad
                | FpOp::Fma
                | FpOp::Min
                | FpOp::Max
                | FpOp::Min3
                | FpOp::Max3
                | FpOp::Med3
                | FpOp::Floor
                | FpOp::Ceil
                | FpOp::Trunc
                | FpOp::RoundEven
                | FpOp::Sin
                | FpOp::Sqrt
                | FpOp::FrexpMant
                | FpOp::CubeSc
                | FpOp::CubeTc => ZeroSignUse::Propagates,
                _ => ZeroSignUse::Observed,
            };
            if mode.clamp && res == ZeroSignUse::Propagates {
                ZeroSignUse::Ignored
            } else {
                res
            }
        }
        Op::Cvt(CvtOp::ToInt { .. } | CvtOp::PackNorm { .. }, _, _) => ZeroSignUse::Ignored,
        Op::Cvt(CvtOp::PackU8, args, _) if is_pack_u8_float_only(args.as_slice(), cur_id) => {
            ZeroSignUse::Ignored
        }
        Op::Cvt(CvtOp::Float, args, mode) => {
            if args.as_slice().iter().enumerate().all(|(k, &x)| {
                x != cur_id || mode.absolute.get(k).copied().unwrap_or(false)
            }) {
                ZeroSignUse::Ignored
            } else if uv.ty == Ty::F32 {
                if mode.clamp { ZeroSignUse::Ignored } else { ZeroSignUse::Propagates }
            } else {
                ZeroSignUse::Observed
            }
        }
        Op::Select { condition, .. } if *condition != cur_id => ZeroSignUse::Propagates,
        Op::Phi(_) | Op::Compose(_) => ZeroSignUse::Propagates,
        Op::Extract { value, .. } if *value == cur_id => ZeroSignUse::Propagates,
        Op::Host(hop) if is_host_data_only(hop, cur_id) => ZeroSignUse::Propagates,
        Op::Lane(lop, args) if is_lane_data_only(lop, args.as_slice(), cur_id) => {
            ZeroSignUse::Propagates
        }
        Op::Mem(a) if is_image_float_coord_only(a, cur_id) => ZeroSignUse::Ignored,
        _ if is_abs_mask(m, u, cur_id) => ZeroSignUse::Ignored,
        _ if is_sign_passthrough(m, u, cur_id) => ZeroSignUse::Propagates,
        _ => ZeroSignUse::Observed,
    }
}

/// Computes in `O(V + E)` which values have no consumer that can distinguish `-0.0` from `+0.0`.
pub(super) fn compute_zero_sign_unobserved(
    m: &Module,
    facts: &[u16],
    users: &Rows,
    other_use: &[bool],
) -> Vec<bool> {
    let n = m.values.len();
    let mut bad = vec![false; n];
    let mut reaches_leaf = vec![false; n];
    let mut rev_prop: Vec<Vec<usize>> = vec![Vec::new(); n];
    for cur in 0..n {
        if other_use[cur] || users[cur].is_empty() {
            bad[cur] = true;
            continue;
        }
        for &u in &users[cur] {
            match classify_zero_sign_use(m, facts, cur, u) {
                ZeroSignUse::Ignored => reaches_leaf[cur] = true,
                ZeroSignUse::Propagates => rev_prop[u].push(cur),
                ZeroSignUse::Observed => bad[cur] = true,
            }
        }
    }
    let mut work: Vec<usize> = (0..n).filter(|&i| bad[i]).collect();
    while let Some(v) = work.pop() {
        for &p in &rev_prop[v] {
            if !bad[p] {
                bad[p] = true;
                work.push(p);
            }
        }
    }
    work.extend((0..n).filter(|&i| reaches_leaf[i] && !bad[i]));
    while let Some(v) = work.pop() {
        for &p in &rev_prop[v] {
            if !bad[p] && !reaches_leaf[p] {
                reaches_leaf[p] = true;
                work.push(p);
            }
        }
    }
    (0..n).map(|i| !bad[i] && reaches_leaf[i]).collect()
}
