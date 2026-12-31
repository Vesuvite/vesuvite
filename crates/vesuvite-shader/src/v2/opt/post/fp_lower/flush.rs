use super::super::fp_facts::NvFloat;
use crate::v2::contracts::EntryFp32Mode;
use crate::v2::ir::{
    CmpOp, CvtOp, FpMode, FpOp, HostFpSite, IntOp, IntRound, Module, Op, Precision, Scalar, Ty,
    Value, ValueId,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FlushIn {
    None,
    Signed,
    PosZero,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct ContractSite {
    pub explicit_in: bool,
    pub explicit_out: bool,
}

pub(super) fn unconstrained_nv(entry_mode: EntryFp32Mode, relaxed: bool) -> bool {
    relaxed && entry_mode == EntryFp32Mode::Unconstrained
}

pub(super) fn non_subnormal(w: u32) -> bool {
    w & 0x7f80_0000 != 0 || w & 0x7fff_ffff == 0
}

pub(super) fn integral_fop(fop: FpOp) -> bool {
    matches!(fop, FpOp::Floor | FpOp::Ceil | FpOp::Trunc | FpOp::RoundEven)
}

pub(super) fn word32(ty: Ty) -> bool {
    matches!(ty, Ty::S(Scalar::F32 | Scalar::U32))
}

pub(super) fn vec32(ty: Ty) -> bool {
    matches!(ty, Ty::V(Scalar::F32 | Scalar::U32, _))
}

pub(super) fn tracked_ty(ty: Ty) -> bool {
    word32(ty) || vec32(ty)
}

pub(super) fn sign_bit_mask_src(m: &Module, v: &Value) -> Option<ValueId> {
    let Op::Int(kind @ (IntOp::And | IntOp::Xor), args) = &v.op else {
        return None;
    };
    let mask = if *kind == IntOp::And { 0x7fff_ffff } else { 0x8000_0000 };
    u32_mask_src(m, args.as_slice(), mask)
}

pub(super) fn is_sign_bit_extract(m: &Module, v: &Value) -> bool {
    matches!(&v.op, Op::Int(IntOp::And, args) if u32_mask_src(m, args.as_slice(), 0x8000_0000).is_some())
}

fn u32_mask_src(m: &Module, args: &[ValueId], mask: u64) -> Option<ValueId> {
    let &[a, b] = args else {
        return None;
    };
    let is_mask = |id: ValueId| {
        m.values.get(id.index()).is_some_and(|k| {
            k.ty == Ty::U32 && k.guard.is_none() && matches!(k.op, Op::Bits(w) if w == mask)
        })
    };
    if is_mask(b) {
        Some(a)
    } else if is_mask(a) {
        Some(b)
    } else {
        None
    }
}

// Strict sensitive-input set (kept for subnormal_observed / FmaMix / Dot2).
pub(super) fn fop_subnormal_sensitive_in(fop: FpOp) -> bool {
    matches!(
        fop,
        FpOp::Cmp(_)
            | FpOp::Rcp
            | FpOp::RcpIflag
            | FpOp::Rsq
            | FpOp::Log2
            | FpOp::Sqrt
            | FpOp::Floor
            | FpOp::Ceil
            | FpOp::Trunc
            | FpOp::RoundEven
            | FpOp::Fract
            | FpOp::FrexpExp
            | FpOp::FrexpMant
            | FpOp::Ldexp
            | FpOp::Sin
            | FpOp::Cos
            | FpOp::CubeId
            | FpOp::CubeSc
            | FpOp::CubeTc
            | FpOp::CubeMa
    )
}

/// f32 ops that read subnormals unflushed under NvObservation + Unconstrained; a compare with literal zero keeps its free `FLT_MIN` threshold form.
fn drops_input_ftz_in_nv(m: &Module, fop: FpOp, args: &[ValueId]) -> bool {
    match fop {
        FpOp::Cmp(_) => !args.iter().any(|&a| is_zero_f32_lit(m, a)),
        FpOp::Rcp | FpOp::RcpIflag | FpOp::Fract | FpOp::Sin | FpOp::Cos => true,
        _ => false,
    }
}

/// A root turns a negative subnormal into NaN where the console reads `-0`, so only a non-negative or NaN argument may skip the flush.
fn root_in_domain(nv: &NvFloat, args: &[ValueId], mode: &FpMode) -> bool {
    args.first().is_some_and(|&x| nv.root_arg_nonneg_or_nan(x, mode.absolute[0], mode.negate[0]))
}

/// Clears `flush_input` on the classes that drop it unconditionally; runs before the fact analysis so no fact can assume the flush.
pub(super) fn drop_input_ftz_in_nv(m: &mut Module) {
    clear_flush_input(m, |m, fop, args, _| drops_input_ftz_in_nv(m, fop, args));
}

/// Clears `flush_input` on in-domain `Rsq`/`Log2`; no fact in `nv` reads the flag it clears.
pub(super) fn drop_root_input_ftz_in_nv(m: &mut Module, nv: &NvFloat) {
    clear_flush_input(m, |_, fop, args, mode| matches!(fop, FpOp::Rsq | FpOp::Log2) && root_in_domain(nv, args, mode));
}

fn clear_flush_input(m: &mut Module, drops: impl Fn(&Module, FpOp, &[ValueId], &FpMode) -> bool) {
    for i in 0..m.values.len() {
        let Op::Fp(fop, args, mode) = &m.values[i].op else { continue };
        if mode.precision != Precision::Single || !mode.flush_input || !drops(m, *fop, args.as_slice(), mode) {
            continue;
        }
        if let Op::Fp(_, _, mode) = &mut m.values[i].op {
            mode.flush_input = false;
        }
    }
}

/// Whether `fop` keeps its input FTZ32 under NvObservation + Unconstrained; in-domain `Sqrt` skips it without its argument counting as subnormal-observed.
fn keeps_input_ftz_in_nv(nv: &NvFloat, id: ValueId, fop: FpOp, args: &[ValueId], mode: &FpMode) -> bool {
    match fop {
        FpOp::Sqrt => !root_in_domain(nv, args, mode),
        FpOp::Cmp(_)
        | FpOp::Rsq
        | FpOp::Log2
        | FpOp::FrexpExp
        | FpOp::FrexpMant
        | FpOp::Ldexp
        | FpOp::CubeId
        | FpOp::CubeSc
        | FpOp::CubeTc
        | FpOp::CubeMa => true,
        _ => fop_selects_input(fop) && !nv.is_zero_sign_unobserved(id),
    }
}

pub(super) fn fop_selects_input(fop: FpOp) -> bool {
    matches!(fop, FpOp::Min | FpOp::Max | FpOp::Min3 | FpOp::Max3 | FpOp::Med3)
}

fn fop_needs_explicit_input_ftz(fop: FpOp, radv_aco_ftz32: bool) -> bool {
    if fop_selects_input(fop) {
        return true;
    }
    match fop {
        // Vulkan §A.2 excludes compares, min/max, rounding, frexp/ldexp from DenormFlushToZero input flushing.
        FpOp::Cmp(_)
        | FpOp::Floor
        | FpOp::Ceil
        | FpOp::Trunc
        | FpOp::RoundEven
        | FpOp::Fract
        | FpOp::FrexpExp
        | FpOp::FrexpMant
        | FpOp::Ldexp => true,
        // Bit-level helpers inspect raw bits via bitcast, bypassing hardware FTZ.
        FpOp::Sin | FpOp::Cos => !radv_aco_ftz32,
        FpOp::Log2 => !radv_aco_ftz32,
        _ => false,
    }
}

pub(super) fn cvt_needs_explicit_input_ftz(cop: CvtOp, src: Option<Ty>, out: Ty) -> bool {
    match cop {
        CvtOp::Float => src == Some(Ty::F32) && out == Ty::F64,
        // `trunc(±subnormal) == 0` and `floor(±subnormal + 0.5) == 0`; only `Floor` differs (`floor(-subnormal) == -1`).
        CvtOp::ToInt { round, .. } => src == Some(Ty::F32) && round == IntRound::Floor,
        CvtOp::PackRtz | CvtOp::PackNorm { .. } | CvtOp::PackInt { .. } | CvtOp::PackU8 => true,
        _ => false,
    }
}

pub(super) fn flip_cmp(c: CmpOp) -> CmpOp {
    match c {
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Le => CmpOp::Ge,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Ge => CmpOp::Le,
        CmpOp::Nlt => CmpOp::Ngt,
        CmpOp::Nle => CmpOp::Nge,
        CmpOp::Ngt => CmpOp::Nlt,
        CmpOp::Nge => CmpOp::Nle,
        other => other,
    }
}

/// Bit-exact rewrite of `Ftz32(x) <c> 0.0` into `(|x| or x) <op> threshold` (eliminating `Ftz32`).
/// Returns `(needs_abs, rewritten_op, threshold_f32_bits)`.
pub(super) fn cmp_ftz_vs_zero(c: CmpOp) -> Option<(bool, CmpOp, u32)> {
    const POS_MIN: u32 = 0x0080_0000;
    const NEG_MIN: u32 = 0x8080_0000;
    Some(match c {
        CmpOp::Gt => (false, CmpOp::Ge, POS_MIN),
        CmpOp::Ge => (false, CmpOp::Gt, NEG_MIN),
        CmpOp::Lt => (false, CmpOp::Le, NEG_MIN),
        CmpOp::Le => (false, CmpOp::Lt, POS_MIN),
        CmpOp::Ngt => (false, CmpOp::Nge, POS_MIN),
        CmpOp::Nge => (false, CmpOp::Ngt, NEG_MIN),
        CmpOp::Nlt => (false, CmpOp::Nle, NEG_MIN),
        CmpOp::Nle => (false, CmpOp::Nlt, POS_MIN),
        CmpOp::Eq => (true, CmpOp::Lt, POS_MIN),
        CmpOp::Nlg => (true, CmpOp::Nge, POS_MIN),
        CmpOp::Lg => (true, CmpOp::Ge, POS_MIN),
        CmpOp::Neq => (true, CmpOp::Nlt, POS_MIN),
        CmpOp::Ordered | CmpOp::Unordered | CmpOp::True | CmpOp::False => return None,
    })
}

pub(super) fn cmp_elides_input_ftz(m: &Module, relaxed: bool, c: CmpOp, args: &[ValueId], i: usize) -> bool {
    if matches!(c, CmpOp::Ordered | CmpOp::Unordered | CmpOp::True | CmpOp::False) {
        return true;
    }
    let Some(&other) = args.get(1 - i) else { return false };
    if is_nonzero_nonsubnormal_f32_lit(m, other) {
        return true;
    }
    is_zero_f32_lit(m, other)
        && (relaxed || !matches!(c, CmpOp::Eq | CmpOp::Nlg | CmpOp::Lg | CmpOp::Neq))
}

pub(super) fn lower_cmp32(
    cx: &mut super::LowerCtx<'_>,
    c: CmpOp,
    args: &[ValueId],
    mode: &FpMode,
    site: ContractSite,
    x: &[ValueId],
    m: FpMode,
) -> ValueId {
    if site.explicit_in
        && args.len() >= 2
        && let Some(xi) = (0..2).find(|&i| {
            is_zero_f32_lit(&cx.host.module, args[1 - i])
                && cx.ty(args[i]) == Ty::F32
                && !cx.is_known_flushed(args[i])
                && cmp_elides_input_ftz(&cx.host.module, cx.cfg.relaxed(), c, args, i)
        })
    {
        let op = if xi == 0 { c } else { flip_cmp(c) };
        if let Some((needs_abs, new_op, thresh_bits)) = cmp_ftz_vs_zero(op) {
            if needs_abs && cx.has_free_ftz(args[xi], FlushIn::PosZero) {
                let ftz = cx.emit_ftz32_kind(args[xi], FlushIn::PosZero);
                let lhs = cx.emit_f32_abs_neg(ftz, mode.absolute[xi], mode.negate[xi]);
                return cx.fp_clean(Ty::BOOL, FpOp::Cmp(op), &[lhs, x[1 - xi]], m);
            }
            let lhs = if needs_abs {
                let raw = args[xi];
                let nonneg = cx.is_nonneg_ftz(raw, cx.bitcast_root(raw));
                if nonneg && !mode.negate[xi] { raw } else { cx.emit_f32_abs_neg(raw, true, false) }
            } else {
                x[xi]
            };
            let thresh = cx.bits(Ty::F32, u64::from(thresh_bits));
            return cx.fp_clean(Ty::BOOL, FpOp::Cmp(new_op), &[lhs, thresh], m);
        }
    }
    cx.fp_clean(Ty::BOOL, FpOp::Cmp(c), &[x[0], x[1]], m)
}

pub(super) fn contract_site(entry_mode: EntryFp32Mode, relaxed: bool, mode: &FpMode) -> ContractSite {
    if relaxed && entry_mode == EntryFp32Mode::FlushToZero {
        return ContractSite { explicit_in: false, explicit_out: false };
    }
    let host_flushes = mode.precision == Precision::Single && entry_mode == EntryFp32Mode::FlushToZero;
    ContractSite {
        explicit_in: mode.flush_input && !host_flushes,
        explicit_out: mode.flush_output && !host_flushes,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn contract_site_fop(
    entry_mode: EntryFp32Mode,
    relaxed: bool,
    nv: &NvFloat,
    id: ValueId,
    fop: FpOp,
    args: &[ValueId],
    mode: &FpMode,
    radv_aco_ftz32: bool,
) -> ContractSite {
    if unconstrained_nv(entry_mode, relaxed) && mode.precision == Precision::Single {
        return ContractSite {
            explicit_in: mode.flush_input && keeps_input_ftz_in_nv(nv, id, fop, args, mode),
            explicit_out: false,
        };
    }
    let mut s = contract_site(entry_mode, relaxed, mode);
    if mode.precision == Precision::Single && mode.flush_input && fop_needs_explicit_input_ftz(fop, radv_aco_ftz32) {
        s.explicit_in = true;
    }
    s
}

pub(super) fn contract_site_cvt(
    entry_mode: EntryFp32Mode,
    relaxed: bool,
    cop: CvtOp,
    src: Option<Ty>,
    out: Ty,
    mode: &FpMode,
) -> ContractSite {
    if unconstrained_nv(entry_mode, relaxed) {
        let explicit_out = cop == CvtOp::Float && src == Some(Ty::F64) && out == Ty::F32 && mode.flush_output;
        return ContractSite {
            explicit_in: mode.flush_input && cvt_needs_explicit_input_ftz(cop, src, out),
            explicit_out,
        };
    }
    let mut s = contract_site(entry_mode, relaxed, mode);
    if mode.flush_input && cvt_needs_explicit_input_ftz(cop, src, out) {
        s.explicit_in = true;
    }
    s
}

pub(super) fn host_fp_site_of(mode: &FpMode, site: ContractSite) -> HostFpSite {
    HostFpSite {
        flush_in: mode.flush_input,
        flush_out: site.explicit_out,
        scale: mode.scale,
        clamp: mode.clamp,
        dx10: mode.dx10_clamp,
        ieee: mode.ieee,
    }
}

pub(super) fn host_fp_site_exact(
    entry_mode: EntryFp32Mode,
    relaxed: bool,
    mode: &FpMode,
    f32_out: bool,
    subnormal_observed: bool,
) -> HostFpSite {
    let mut s = HostFpSite {
        flush_in: mode.flush_input,
        flush_out: mode.flush_output,
        scale: mode.scale,
        clamp: mode.clamp,
        dx10: mode.dx10_clamp,
        ieee: mode.ieee,
    };
    if relaxed && f32_out {
        if entry_mode == EntryFp32Mode::FlushToZero {
            s.flush_in = false;
            s.flush_out = false;
        } else if entry_mode == EntryFp32Mode::Unconstrained {
            // Preserve `s.flush_in = mode.flush_input`: `FmaMix` F32 factors (`2^-127 * 2^126 = 0.5`)
            // and `Dot2` F32 accumulators must honor guest input FTZ32 unless proven non-subnormal.
            s.flush_out = mode.flush_output && subnormal_observed;
        }
    }
    s
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fop_flush_in(
    m: &Module,
    nv: &NvFloat,
    known: &[bool],
    relaxed: bool,
    id: ValueId,
    fop: FpOp,
    args: &[ValueId],
    mode: &FpMode,
    site: ContractSite,
    legacy_mask: u8,
) -> [FlushIn; 3] {
    let mut out = [FlushIn::None; 3];
    if matches!(
        fop,
        FpOp::CubeId
            | FpOp::CubeSc
            | FpOp::CubeTc
            | FpOp::CubeMa
            | FpOp::Class
            | FpOp::FmaMix(_)
            | FpOp::Dot2 { .. }
    ) {
        return out;
    }
    let mul_family = matches!(fop, FpOp::Mul | FpOp::Mad | FpOp::Fma);
    let zsu = nv.is_zero_sign_unobserved(id);
    let pos0_op = matches!(
        fop,
        FpOp::Cmp(_)
            | FpOp::Exp2
            | FpOp::Cos
            | FpOp::Log2
            | FpOp::Fract
            | FpOp::CubeId
            | FpOp::CubeSc
            | FpOp::CubeTc
            | FpOp::CubeMa
    );
    let rcp_like = matches!(fop, FpOp::Rcp | FpOp::RcpIflag | FpOp::Rsq);
    let leg_tests = if mode.legacy { nv.legacy_zero_tests(id) } else { [false, false] };
    let leg_sign_only = mode.legacy && nv.legacy_sign_only(id);
    for (i, &arg) in args.iter().take(3).enumerate() {
        if !m.values.get(arg.index()).is_some_and(|v| v.ty == Ty::F32) {
            continue;
        }
        let need = if site.explicit_in {
            true
        } else if mode.legacy && mul_family && i < 2 {
            (legacy_mask & (1 << i)) != 0
        } else {
            false
        };
        if !need || known.get(arg.index()).copied().unwrap_or(false) {
            continue;
        }
        if let FpOp::Cmp(c) = fop
            && i < 2
            && cmp_elides_input_ftz(m, relaxed, c, args, i)
        {
            continue;
        }
        let pos_zero = relaxed
            && ((mode.legacy && i < 2 && (leg_tests[i] || leg_sign_only))
                || mode.absolute[i]
                || pos0_op
                || (zsu && !rcp_like)
                || (rcp_like && nv.is_nonneg_no_neg_zero(m, arg)));
        out[i] = if pos_zero { FlushIn::PosZero } else { FlushIn::Signed };
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cvt_flush_in(
    m: &Module,
    nv: &NvFloat,
    known: &[bool],
    relaxed: bool,
    id: ValueId,
    cop: CvtOp,
    args: &[ValueId],
    mode: &FpMode,
    site: ContractSite,
) -> [FlushIn; 3] {
    let mut out = [FlushIn::None; 3];
    if !site.explicit_in {
        return out;
    }
    let zsu = nv.is_zero_sign_unobserved(id);
    for (i, &arg) in args.iter().take(3).enumerate() {
        if !m.values.get(arg.index()).is_some_and(|v| v.ty == Ty::F32) {
            continue;
        }
        if known.get(arg.index()).copied().unwrap_or(false) {
            continue;
        }
        if i == 0
            && matches!(cop, CvtOp::ToInt { round: IntRound::Floor, .. })
            && eff_sign(nv, arg, mode.absolute[0], mode.negate[0]).0
        {
            continue;
        }
        let pos_zero = relaxed
            && (mode.absolute[i]
                || matches!(cop, CvtOp::ToInt { .. } | CvtOp::PackNorm { .. })
                || (cop == CvtOp::PackU8 && i == 0)
                || zsu);
        out[i] = if pos_zero { FlushIn::PosZero } else { FlushIn::Signed };
    }
    out
}

pub(super) fn eff_sign(nv: &NvFloat, x: ValueId, abs: bool, neg: bool) -> (bool, bool) {
    let (nn, np) = if abs { (true, false) } else { (nv.is_known_nonneg(x), nv.is_known_nonpos(x)) };
    if neg { (np, nn) } else { (nn, np) }
}

pub(super) fn is_zero_f32_lit(m: &Module, mut x: ValueId) -> bool {
    for _ in 0..8 {
        let Some(v) = m.values.get(x.index()) else { return false };
        if v.guard.is_some() {
            return false;
        }
        match v.op {
            Op::Bits(w) if word32(v.ty) => return (w as u32) & 0x7fff_ffff == 0,
            Op::Bitcast(src) if word32(v.ty) => x = src,
            _ => return false,
        }
    }
    false
}

/// True iff `x` is an unguarded F32/U32 constant with non-zero exponent (`|k| >= FLT_MIN`, ±Inf, or NaN).
pub(super) fn is_nonzero_nonsubnormal_f32_lit(m: &Module, mut x: ValueId) -> bool {
    for _ in 0..8 {
        let Some(v) = m.values.get(x.index()) else { return false };
        if v.guard.is_some() {
            return false;
        }
        match v.op {
            Op::Bits(w) if word32(v.ty) => return ((w as u32) & 0x7f80_0000) != 0,
            Op::Bitcast(src) if word32(v.ty) => x = src,
            _ => return false,
        }
    }
    false
}

pub(super) fn is_normal_f32_const_in(m: &Module, mut v: ValueId) -> bool {
    for _ in 0..8 {
        let Some(val) = m.values.get(v.index()) else { return false };
        match val.op {
            Op::Bits(b) if matches!(val.ty, Ty::F32 | Ty::U32 | Ty::U16) => {
                let e = ((b as u32) >> 23) & 0xff;
                return e > 0 && e < 0xff;
            }
            Op::Bitcast(src) if matches!(val.ty, Ty::F32 | Ty::U32) => v = src,
            _ => return false,
        }
    }
    false
}

pub(super) fn legacy_zero_test_plan(
    m: &Module,
    nv: &NvFloat,
    id: ValueId,
    fop: FpOp,
    args: &[ValueId],
) -> ([bool; 2], bool) {
    let tests = nv.legacy_zero_tests(id);
    let normal = [is_normal_f32_const_in(m, args[0]), is_normal_f32_const_in(m, args[1])];
    let need = [tests[0] && !normal[0], tests[1] && !normal[1]];
    let sign_only = fop != FpOp::Fma
        && (nv.legacy_sign_only(id) || (need[0] != need[1] && normal[usize::from(need[0])]));
    (need, sign_only)
}

pub(super) fn omod_unsign_zero(cx: &mut super::LowerCtx<'_>, src: ValueId, scaled: ValueId, neg_zero: u32) -> ValueId {
    let nz = cx.bits(Ty::U32, u64::from(neg_zero));
    let zero = cx.bits(Ty::U32, 0);
    let was = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Eq, signed: false }, &[src, nz]);
    cx.select(Ty::U32, was, zero, scaled)
}

pub(super) fn omod_unsign_zero_or_subnorm(cx: &mut super::LowerCtx<'_>, src: ValueId, scaled: ValueId) -> ValueId {
    let abs_mask = cx.bits(Ty::U32, 0x7fff_ffff);
    let min_norm = cx.bits(Ty::U32, 0x0080_0000);
    let zero = cx.bits(Ty::U32, 0);
    let mag = cx.int(Ty::U32, IntOp::And, &[src, abs_mask]);
    let was = cx.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Lt, signed: false }, &[mag, min_norm]);
    cx.select(Ty::U32, was, zero, scaled)
}
