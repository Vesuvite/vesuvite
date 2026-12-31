use crate::v2::opt::post::rows::Rows;
use super::lattice::{FINITE, GE_ONE, NONNEG, NONPOS, NONZERO, NOT_NAN, apply_sign_mods, bits_source};
use super::solve::half_lane_facts;
use super::zero_sign::{
    is_host_data_only, is_lane_data_only, is_pack_u8_float_only, is_pos_zero_lit,
    is_sign_passthrough, no_neg_zero,
};
use super::{BOTH_FACTORS, LEVER_4B, SIGN_ONLY};
use crate::v2::cfg::Terminator;
use crate::v2::ir::{
    CmpOp, CvtOp, FpMode, FpOp, FxSet, HostOp, MixDst, MixSrc, Module, Op, Precision, Rounding, Ty,
    ValueId,
};

/// Returns the `== 0` test mask for legacy multiply `args[..2]` (bit `i` = factor `i`, `SIGN_ONLY` = finite partner).
#[allow(clippy::too_many_arguments)]
pub(super) fn zero_tests(
    facts: &[u16],
    may_be_inf: &[bool],
    m: &Module,
    v_idx: usize,
    fop: FpOp,
    args: &[ValueId],
    mode: &FpMode,
    users: &Rows,
    other_use: &[bool],
    zsu: &[bool],
) -> u8 {
    let [a, b] = [args[0], args[1]];
    if a == b && mode.absolute[0] == mode.absolute[1] {
        if mode.negate[0] == mode.negate[1] {
            return 0;
        }
        return if zsu[v_idx] { 0 } else { BOTH_FACTORS | SIGN_ONLY };
    }
    let at = |x: ValueId| facts.get(bits_source(m, x).index()).copied().unwrap_or(0);
    let (fa, fb) = (at(a), at(b));
    if (fa & fb) & (FINITE | NONZERO) != 0 {
        return 0;
    }
    let mut tests = u8::from(fa & NONZERO == 0) | u8::from(fb & NONZERO == 0) << 1;
    let partner_finite =
        (tests & 1 == 0 || fb & FINITE != 0) && (tests & 2 == 0 || fa & FINITE != 0);
    if tests != 0 && partner_finite {
        let has_users = !users[v_idx].is_empty() || other_use[v_idx];
        let mad_abs_zero_sign = matches!(fop, FpOp::Mad | FpOp::Fma)
            && args.len() >= 3
            && has_users
            && (at(args[2]) & NONZERO != 0
                || (mode.rounding != Rounding::Negative
                    && no_neg_zero(m, facts, args[2], mode.absolute[2], mode.negate[2])));
        let ea = apply_sign_mods(
            facts.get(a.index()).copied().unwrap_or(0),
            mode.absolute[0],
            mode.negate[0],
        );
        let eb = apply_sign_mods(
            facts.get(b.index()).copied().unwrap_or(0),
            mode.absolute[1],
            mode.negate[1],
        );
        let nnz_a = || no_neg_zero(m, facts, a, mode.absolute[0], mode.negate[0]);
        let nnz_b = || no_neg_zero(m, facts, b, mode.absolute[1], mode.negate[1]);
        let pos_zero_product = ea & NONNEG != 0
            && eb & NONNEG != 0
            && (tests & 1 == 0 || (nnz_a() && (eb & NONZERO != 0 || nnz_b())))
            && (tests & 2 == 0 || (nnz_b() && (ea & NONZERO != 0 || nnz_a())));
        if mad_abs_zero_sign || pos_zero_product || zsu[v_idx] || fop == FpOp::Fma {
            return 0;
        }
        return tests | SIGN_ONLY;
    }
    let inf_a = may_be_inf.get(bits_source(m, a).index()).copied().unwrap_or(true);
    let inf_b = may_be_inf.get(bits_source(m, b).index()).copied().unwrap_or(true);
    if !inf_a && !inf_b {
        return 0;
    }
    tests &= u8::from(inf_b) | (u8::from(inf_a) << 1);
    if tests == 0 {
        return 0;
    }
    if matches!(fop, FpOp::Mul | FpOp::Mad) && fa & NOT_NAN != 0 && fb & NOT_NAN != 0 {
        let ea = apply_sign_mods(
            facts.get(a.index()).copied().unwrap_or(0),
            mode.absolute[0],
            mode.negate[0],
        );
        let eb = apply_sign_mods(
            facts.get(b.index()).copied().unwrap_or(0),
            mode.absolute[1],
            mode.negate[1],
        );
        let same_sign = (ea & eb) & NONNEG != 0 || (ea & eb) & NONPOS != 0;
        let no_underflow = mode.flush_input && (fa & GE_ONE != 0 || fb & GE_ONE != 0);
        let mad_no_neg_zero = fop == FpOp::Mad
            && args.len() >= 3
            && mode.rounding != Rounding::Negative
            && no_neg_zero(m, facts, args[2], mode.absolute[2], mode.negate[2]);
        if (tests == BOTH_FACTORS && (zsu[v_idx] || same_sign || mad_no_neg_zero)) || no_underflow {
            return tests | LEVER_4B;
        }
    }
    tests
}

fn flip_cmp(c: CmpOp) -> CmpOp {
    match c {
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Le => CmpOp::Ge,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Ge => CmpOp::Le,
        CmpOp::Nlt => CmpOp::Ngt,
        CmpOp::Nle => CmpOp::Nge,
        CmpOp::Ngt => CmpOp::Nlt,
        CmpOp::Nge => CmpOp::Nle,
        _ => c,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Absorb {
    None,
    NanOnly,
    Both,
}

impl Absorb {
    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Both, Self::Both) => Self::Both,
            (Self::None, _) | (_, Self::None) => Self::None,
            _ => Self::NanOnly,
        }
    }
}

/// Checks whether every consumer of legacy `FpOp::Mul` `root` maps `NaN` identically to `+0.0`.
pub(super) fn absorb_legacy_mul(
    m: &Module,
    facts: &[u16],
    users: &Rows,
    other_use: &[bool],
    zsu: &[bool],
    root: usize,
    root_mode: &FpMode,
) -> Absorb {
    if root_mode.clamp && root_mode.dx10_clamp {
        return if zsu[root] { Absorb::Both } else { Absorb::NanOnly };
    }
    let mut stack = vec![root];
    let mut seen = FxSet::default();
    seen.insert(root);
    let mut acc = Absorb::Both;
    let mut saw_leaf = false;
    while let Some(cur) = stack.pop() {
        if other_use[cur] || users[cur].is_empty() {
            return Absorb::None;
        }
        let cur_id = ValueId(cur as u32);
        for &u in &users[cur] {
            let uv = &m.values[u];
            if uv.guard.is_some() {
                return Absorb::None;
            }
            match &uv.op {
                Op::Fp(FpOp::FmaMix(sel), args, mode) => {
                    let a = args.as_slice();
                    if sel.dst != MixDst::F32
                        || !mode.clamp
                        || !mode.dx10_clamp
                        || a.len() < 3
                        || a[2] == cur_id
                        || a.iter()
                            .enumerate()
                            .any(|(k, &x)| x == cur_id && sel.src.get(k) != Some(&MixSrc::F32))
                    {
                        return Absorb::None;
                    }
                    let raw_c = match sel.src[2] {
                        MixSrc::F32 => facts.get(a[2].index()).copied().unwrap_or(0),
                        MixSrc::Lo16 | MixSrc::Hi16 => half_lane_facts(
                            m,
                            facts,
                            a[2],
                            sel.src[2] == MixSrc::Hi16,
                            sel.flush_half,
                            8,
                        ),
                    };
                    let fc = apply_sign_mods(raw_c, mode.absolute[2], mode.negate[2]);
                    if fc & (NONPOS | NONZERO) == (NONPOS | NONZERO) {
                        saw_leaf = true;
                    } else if fc & NONPOS != 0 {
                        saw_leaf = true;
                        if !zsu[u] {
                            acc = acc.and(Absorb::NanOnly);
                        }
                    } else {
                        return Absorb::None;
                    }
                }
                Op::Fp(fop, args, mode) if mode.precision == Precision::Single => {
                    let a = args.as_slice();
                    let uarg = |k: usize| {
                        apply_sign_mods(
                            facts.get(a[k].index()).copied().unwrap_or(0),
                            mode.absolute[k],
                            mode.negate[k],
                        )
                    };
                    match fop {
                        FpOp::Max if a.len() >= 2 => {
                            if mode.clamp && mode.dx10_clamp {
                                saw_leaf = true;
                                if !zsu[u] {
                                    acc = acc.and(Absorb::NanOnly);
                                }
                            } else if a[0] != a[1] {
                                let k = usize::from(a[0] == cur_id);
                                let fo = uarg(k);
                                if fo & (NONNEG | NONZERO) == (NONNEG | NONZERO) {
                                    saw_leaf = true;
                                } else if fo & NONNEG != 0 {
                                    if zsu[u] {
                                        saw_leaf = true;
                                    } else if no_neg_zero(
                                        m,
                                        facts,
                                        a[k],
                                        mode.absolute[k],
                                        mode.negate[k],
                                    ) {
                                        saw_leaf = true;
                                        acc = acc.and(Absorb::NanOnly);
                                    } else {
                                        return Absorb::None;
                                    }
                                } else {
                                    return Absorb::None;
                                }
                            } else {
                                return Absorb::None;
                            }
                        }
                        FpOp::Min if a.len() >= 2 && a[0] != a[1] => {
                            let k = usize::from(a[0] == cur_id);
                            let fo = uarg(k);
                            if fo & (NONPOS | NONZERO) == (NONPOS | NONZERO)
                                || (fo & NONPOS != 0 && zsu[u])
                            {
                                saw_leaf = true;
                            } else {
                                return Absorb::None;
                            }
                        }
                        FpOp::Max3 if a.len() >= 3 => {
                            if mode.clamp && mode.dx10_clamp {
                                saw_leaf = true;
                                if !zsu[u] {
                                    acc = acc.and(Absorb::NanOnly);
                                }
                            } else if (0..3).any(|k| {
                                a[k] != cur_id && uarg(k) & (NONNEG | NONZERO) == (NONNEG | NONZERO)
                            }) {
                                saw_leaf = true;
                            } else if (0..3).any(|k| a[k] != cur_id && uarg(k) & NONNEG != 0) {
                                if zsu[u] {
                                    saw_leaf = true;
                                } else if (0..3).any(|k| {
                                    a[k] != cur_id
                                        && uarg(k) & NONNEG != 0
                                        && no_neg_zero(
                                            m,
                                            facts,
                                            a[k],
                                            mode.absolute[k],
                                            mode.negate[k],
                                        )
                                }) {
                                    saw_leaf = true;
                                    acc = acc.and(Absorb::NanOnly);
                                } else {
                                    return Absorb::None;
                                }
                            } else {
                                return Absorb::None;
                            }
                        }
                        FpOp::Min3 if a.len() >= 3 => {
                            if (0..3).any(|k| {
                                a[k] != cur_id && uarg(k) & (NONPOS | NONZERO) == (NONPOS | NONZERO)
                            }) || ((0..3).any(|k| a[k] != cur_id && uarg(k) & NONPOS != 0)
                                && zsu[u])
                            {
                                saw_leaf = true;
                            } else {
                                return Absorb::None;
                            }
                        }
                        FpOp::Med3
                            if a.len() >= 3 && a.iter().filter(|&&x| x == cur_id).count() == 1 =>
                        {
                            let all_pos_nz = (0..3).all(|k| {
                                a[k] == cur_id
                                    || uarg(k) & (NONNEG | NONZERO) == (NONNEG | NONZERO)
                            });
                            let all_nonneg =
                                (0..3).all(|k| a[k] == cur_id || uarg(k) & NONNEG != 0);
                            if all_pos_nz {
                                saw_leaf = true;
                            } else if all_nonneg {
                                if zsu[u] {
                                    saw_leaf = true;
                                } else if (0..3).all(|k| {
                                    a[k] == cur_id
                                        || uarg(k) & (NONNEG | NONZERO) == (NONNEG | NONZERO)
                                        || no_neg_zero(
                                            m,
                                            facts,
                                            a[k],
                                            mode.absolute[k],
                                            mode.negate[k],
                                        )
                                }) {
                                    saw_leaf = true;
                                    acc = acc.and(Absorb::NanOnly);
                                } else {
                                    return Absorb::None;
                                }
                            } else {
                                return Absorb::None;
                            }
                        }
                        FpOp::Mul => {
                            if mode.clamp && mode.dx10_clamp {
                                saw_leaf = true;
                                if !zsu[u] {
                                    acc = acc.and(Absorb::NanOnly);
                                }
                            } else if seen.insert(u) {
                                stack.push(u);
                            }
                        }
                        FpOp::Mad | FpOp::Fma
                            if a.len() >= 3 && mode.clamp && mode.dx10_clamp && a[2] != cur_id =>
                        {
                            let fc = uarg(2);
                            if fc & (NONPOS | NONZERO) == (NONPOS | NONZERO) {
                                saw_leaf = true;
                            } else if fc & NONPOS != 0 {
                                saw_leaf = true;
                                if !zsu[u] {
                                    acc = acc.and(Absorb::NanOnly);
                                }
                            } else {
                                return Absorb::None;
                            }
                        }
                        FpOp::Add if a.len() >= 2 => {
                            if mode.clamp && mode.dx10_clamp {
                                if a[0] == cur_id && a[1] == cur_id {
                                    saw_leaf = true;
                                    if !zsu[u] {
                                        acc = acc.and(Absorb::NanOnly);
                                    }
                                } else if a[0] != a[1] {
                                    let k = usize::from(a[0] == cur_id);
                                    let fo = uarg(k);
                                    if fo & (NONPOS | NONZERO) == (NONPOS | NONZERO) {
                                        saw_leaf = true;
                                    } else if fo & NONPOS != 0 {
                                        saw_leaf = true;
                                        if !zsu[u] {
                                            acc = acc.and(Absorb::NanOnly);
                                        }
                                    } else {
                                        return Absorb::None;
                                    }
                                } else {
                                    return Absorb::None;
                                }
                            } else if a[0] != a[1] && mode.rounding != Rounding::Negative {
                                let k = usize::from(a[0] == cur_id);
                                if is_pos_zero_lit(m, a[k], mode.absolute[k], mode.negate[k]) {
                                    if seen.insert(u) {
                                        stack.push(u);
                                    }
                                } else {
                                    return Absorb::None;
                                }
                            } else {
                                return Absorb::None;
                            }
                        }
                        FpOp::Sub if a.len() >= 2 && a[0] != a[1] => {
                            if mode.clamp && mode.dx10_clamp {
                                let (fo, sign_bit) = if a[0] == cur_id {
                                    (uarg(1), NONNEG)
                                } else {
                                    (uarg(0), NONPOS)
                                };
                                if fo & (sign_bit | NONZERO) == (sign_bit | NONZERO) {
                                    saw_leaf = true;
                                } else if fo & sign_bit != 0 {
                                    saw_leaf = true;
                                    if !zsu[u] {
                                        acc = acc.and(Absorb::NanOnly);
                                    }
                                } else {
                                    return Absorb::None;
                                }
                            } else if mode.rounding != Rounding::Negative {
                                let k = usize::from(a[0] == cur_id);
                                let neg_k = if k == 1 { !mode.negate[1] } else { mode.negate[0] };
                                if is_pos_zero_lit(m, a[k], mode.absolute[k], neg_k) {
                                    if seen.insert(u) {
                                        stack.push(u);
                                    }
                                } else {
                                    return Absorb::None;
                                }
                            } else {
                                return Absorb::None;
                            }
                        }
                        FpOp::Floor | FpOp::Ceil | FpOp::Trunc | FpOp::RoundEven | FpOp::Fract => {
                            if mode.clamp && mode.dx10_clamp {
                                saw_leaf = true;
                                if *fop != FpOp::Fract && !zsu[u] {
                                    acc = acc.and(Absorb::NanOnly);
                                }
                            } else if seen.insert(u) {
                                stack.push(u);
                            }
                        }
                        FpOp::Sqrt | FpOp::Sin => {
                            if mode.clamp && mode.dx10_clamp {
                                saw_leaf = true;
                                if !zsu[u] {
                                    acc = acc.and(Absorb::NanOnly);
                                }
                            } else if seen.insert(u) {
                                if mode.negate[0] && !zsu[u] {
                                    acc = acc.and(Absorb::NanOnly);
                                }
                                stack.push(u);
                            }
                        }
                        FpOp::Cmp(cmp) if a.len() >= 2 && a[0] != a[1] => {
                            let k = usize::from(a[0] == cur_id);
                            let fo = uarg(k);
                            let eff = if k == 0 { flip_cmp(*cmp) } else { *cmp };
                            let ok = matches!(eff, CmpOp::False | CmpOp::True)
                                || (matches!(eff, CmpOp::Gt | CmpOp::Ngt) && fo & NONNEG != 0)
                                || (matches!(eff, CmpOp::Ge | CmpOp::Nge)
                                    && fo & (NONNEG | NONZERO) == (NONNEG | NONZERO))
                                || (matches!(eff, CmpOp::Lt | CmpOp::Nlt) && fo & NONPOS != 0)
                                || (matches!(eff, CmpOp::Le | CmpOp::Nle)
                                    && fo & (NONPOS | NONZERO) == (NONPOS | NONZERO))
                                || (matches!(eff, CmpOp::Eq | CmpOp::Neq) && fo & NONZERO != 0);
                            if ok {
                                saw_leaf = true;
                            } else {
                                return Absorb::None;
                            }
                        }
                        _ => return Absorb::None,
                    }
                }
                Op::Cvt(CvtOp::ToInt { .. }, _, _) => {
                    saw_leaf = true;
                }
                Op::Cvt(CvtOp::PackU8, args, _) if is_pack_u8_float_only(args.as_slice(), cur_id) => {
                    saw_leaf = true;
                }
                Op::Cvt(CvtOp::Float, _, mode)
                    if uv.ty == Ty::F32 && mode.clamp && mode.dx10_clamp =>
                {
                    saw_leaf = true;
                    if !zsu[u] {
                        acc = acc.and(Absorb::NanOnly);
                    }
                }
                Op::Select { condition, .. } if *condition != cur_id => {
                    if seen.insert(u) {
                        stack.push(u);
                    }
                }
                Op::Phi(_) | Op::Compose(_) => {
                    if seen.insert(u) {
                        stack.push(u);
                    }
                }
                Op::Extract { value, .. } if *value == cur_id => {
                    if seen.insert(u) {
                        stack.push(u);
                    }
                }
                Op::Host(HostOp::Clamp01 { value, dx10: true, .. }) if *value == cur_id => {
                    saw_leaf = true;
                }
                Op::Host(HostOp::FpSignMod { value, abs, neg }) if *value == cur_id => {
                    if *neg && !*abs && !zsu[u] {
                        acc = acc.and(Absorb::NanOnly);
                    }
                    if seen.insert(u) {
                        stack.push(u);
                    }
                }
                Op::Host(HostOp::Ftz32 { value, .. }) if *value == cur_id => {
                    if seen.insert(u) {
                        stack.push(u);
                    }
                }
                Op::Host(hop) if is_host_data_only(hop, cur_id) => {
                    if seen.insert(u) {
                        stack.push(u);
                    }
                }
                Op::Lane(lop, args) if is_lane_data_only(lop, args.as_slice(), cur_id) => {
                    if seen.insert(u) {
                        stack.push(u);
                    }
                }
                _ if is_sign_passthrough(m, u, cur_id) => {
                    if seen.insert(u) {
                        stack.push(u);
                    }
                }
                _ => return Absorb::None,
            }
        }
    }
    if saw_leaf { acc } else { Absorb::None }
}

/// Returns per-value operand readers and non-operand use flags (guards, execs, conditions, selectors).
pub(super) fn readers(m: &Module) -> (Rows, Vec<bool>) {
    let n = m.values.len();
    let mut users: Vec<(u32, u32)> = Vec::with_capacity(2 * n);
    let mut other_use = vec![false; n];
    let mut mark = |x: ValueId| {
        if let Some(slot) = other_use.get_mut(x.index()) {
            *slot = true;
        }
    };
    for (i, v) in m.values.iter().enumerate() {
        let first = users.len();
        v.op.for_each_operand(|x| {
            let read = (x.0, i as u32);
            if x.index() < n && !users[first..].contains(&read) {
                users.push(read);
            }
        });
        if let Some(g) = v.guard {
            mark(g.0);
        }
    }
    for b in &m.blocks {
        mark(b.exec.0);
        match &b.terminator {
            Terminator::If { condition, .. } => mark(*condition),
            Terminator::Switch { selector, .. } => mark(*selector),
            _ => {}
        }
        for edge in b.terminator.edges() {
            mark(edge.exec.0);
        }
    }
    (Rows::of(n, &users), other_use)
}
