use crate::v2::opt::post::rows::Rows;
use super::lattice::{FINITE, NONNEG, NOT_NAN, apply_sign_mods, sign_mask_op};
use crate::v2::ir::{
    CvtOp, FpMode, FpOp, FxMap, FxSet, HostOp, LaneOp, Module, Op, Ty, Value, ValueId,
};

fn bits_is_inf(ty: Ty, w: u64) -> bool {
    match ty {
        Ty::F32 | Ty::U32 => ((w as u32) & 0x7fff_ffff) == 0x7f80_0000,
        Ty::F16 => ((w as u16) & 0x7fff) == 0x7c00,
        Ty::F16X2 => {
            let lo = (w as u16) & 0x7fff;
            let hi = ((w >> 16) as u16) & 0x7fff;
            lo == 0x7c00 || hi == 0x7c00
        }
        Ty::F64 => (w & 0x7fff_ffff_ffff_ffff) == 0x7ff0_0000_0000_0000,
        _ => false,
    }
}

fn scalar_float(ty: Ty) -> bool {
    matches!(ty, Ty::F16 | Ty::F32 | Ty::F64)
}

/// Requires the modified view of `x` to be non-negative or NaN, deferring to `x` itself through `needs`; `false` when it cannot be shown.
fn need(facts: &[u16], x: ValueId, abs: bool, neg: bool, needs: &mut Vec<usize>) -> bool {
    let fact = facts.get(x.index()).copied().unwrap_or(0);
    if (abs && !neg) || apply_sign_mods(fact, abs, neg) & NONNEG != 0 {
        return true;
    }
    if !neg {
        needs.push(x.index());
    }
    !neg
}

/// Collects the operands that must be non-negative or NaN for `v` to be; `false` when no rule applies.
fn nonneg_or_nan_needs(m: &Module, facts: &[u16], v: &Value, needs: &mut Vec<usize>) -> bool {
    if v.guard.is_some() {
        return false;
    }
    let ty_of = |x: ValueId| m.values.get(x.index()).map(|s| s.ty);
    match &v.op {
        Op::Fp(fop, args, mode) if scalar_float(v.ty) => {
            let a = args.as_slice();
            let view = |k: usize, needs: &mut Vec<usize>| {
                need(facts, a[k], mode.absolute[k], mode.negate[k], needs)
            };
            let product = |needs: &mut Vec<usize>| {
                let square = a[0] == a[1]
                    && mode.absolute[0] == mode.absolute[1]
                    && mode.negate[0] == mode.negate[1];
                square || (view(0, needs) && view(1, needs))
            };
            match fop {
                FpOp::Sqrt | FpOp::Exp2 => true,
                FpOp::Mul if a.len() >= 2 => product(needs),
                FpOp::Mad | FpOp::Fma if a.len() >= 3 => product(needs) && view(2, needs),
                FpOp::Add | FpOp::Min | FpOp::Max if a.len() >= 2 => {
                    view(0, needs) && view(1, needs)
                }
                _ => false,
            }
        }
        Op::Cvt(CvtOp::Float, args, mode) if !mode.clamp && scalar_float(v.ty) => {
            args.as_slice().first().is_some_and(|&x| {
                ty_of(x).is_some_and(scalar_float)
                    && need(facts, x, mode.absolute[0], mode.negate[0], needs)
            })
        }
        Op::Select { yes, no, .. } => {
            need(facts, *yes, false, false, needs) && need(facts, *no, false, false, needs)
        }
        Op::Phi(arms) => {
            !arms.is_empty() && arms.iter().all(|&(_, x)| need(facts, x, false, false, needs))
        }
        Op::Bitcast(x) => {
            matches!((v.ty, ty_of(*x)), (Ty::F32 | Ty::U32, Some(Ty::F32 | Ty::U32)))
                && need(facts, *x, false, false, needs)
        }
        Op::Host(HostOp::Ftz32 { value, .. }) => need(facts, *value, false, false, needs),
        Op::Host(HostOp::FpSignMod { value, abs, neg }) => need(facts, *value, *abs, *neg, needs),
        _ => {
            v.ty == Ty::U32
                && sign_mask_op(m, v).is_some_and(|(x, abs, neg)| need(facts, x, abs, neg, needs))
        }
    }
}

/// `need` for the argument of a scalar `Sqrt`, `Rsq` or `Log2`; packed lanes carry separate signs and are never shown in domain.
fn root_arg_needs(facts: &[u16], v: &Value, needs: &mut Vec<usize>) -> bool {
    let Op::Fp(FpOp::Sqrt | FpOp::Rsq | FpOp::Log2, args, mode) = &v.op else {
        return false;
    };
    v.guard.is_none()
        && scalar_float(v.ty)
        && args
            .as_slice()
            .first()
            .is_some_and(|&x| need(facts, x, mode.absolute[0], mode.negate[0], needs))
}

/// Least fixpoint, over the values `Sqrt`/`Rsq`/`Log2` arguments depend on, of "non-negative or NaN"; visits each such edge once.
pub(super) fn root_args_nonneg_or_nan(m: &Module, facts: &[u16]) -> FxSet<usize> {
    let mut proven = FxSet::default();
    let mut demand = Vec::new();
    for v in &m.values {
        root_arg_needs(facts, v, &mut demand);
    }
    let mut visited = FxSet::default();
    let mut missing: FxMap<usize, usize> = FxMap::default();
    let mut dependents: FxMap<usize, Vec<usize>> = FxMap::default();
    let mut ready = Vec::new();
    let mut needs = Vec::new();
    while let Some(x) = demand.pop() {
        let Some(v) = m.values.get(x) else {
            continue;
        };
        needs.clear();
        if !visited.insert(x) || !nonneg_or_nan_needs(m, facts, v, &mut needs) {
            continue;
        }
        if needs.is_empty() {
            ready.push(x);
            continue;
        }
        missing.insert(x, needs.len());
        for &d in &needs {
            dependents.entry(d).or_default().push(x);
            demand.push(d);
        }
    }
    while let Some(x) = ready.pop() {
        proven.insert(x);
        for &d in dependents.get(&x).into_iter().flatten() {
            if let Some(left) = missing.get_mut(&d) {
                *left -= 1;
                if *left == 0 {
                    ready.push(d);
                }
            }
        }
    }
    proven
}

/// Whether the modified view of `x` is non-negative or NaN, given `root_args_nonneg_or_nan`.
pub(super) fn view_is_nonneg_or_nan(facts: &[u16], proven: &FxSet<usize>, x: ValueId, abs: bool, neg: bool) -> bool {
    let mut needs = Vec::new();
    need(facts, x, abs, neg, &mut needs) && needs.iter().all(|n| proven.contains(n))
}

fn is_non_finite_root(v: &Value, fact: u16, sqrt_in_domain: impl FnOnce() -> bool) -> bool {
    if fact & FINITE != 0 {
        return false;
    }
    let survives_clamp = |mode: &FpMode| !(clamp_removes_nan(mode) || mode.clamp && fact & NOT_NAN != 0);
    match &v.op {
        Op::Bits(w) => bits_is_inf(v.ty, *w),
        Op::Fp(
            FpOp::Log2
            | FpOp::Rcp
            | FpOp::RcpIflag
            | FpOp::Rsq
            | FpOp::Exp2
            | FpOp::DivScale { flag: false, .. }
            | FpOp::DivFmas
            | FpOp::DivFixup,
            _,
            mode,
        ) => survives_clamp(mode),
        Op::Fp(FpOp::Sqrt, _, mode) => survives_clamp(mode) && !sqrt_in_domain(),
        _ => false,
    }
}

fn lane_data_has(lop: &LaneOp, args: &[ValueId], id: ValueId) -> bool {
    match lop {
        LaneOp::ReadFirst | LaneOp::Read | LaneOp::Swizzle(..) | LaneOp::Permlane16 { .. } => {
            args.first() == Some(&id)
        }
        LaneOp::Bpermute | LaneOp::Permute => args.get(1) == Some(&id),
        LaneOp::Dpp { .. } => args.first() == Some(&id) || args.get(1) == Some(&id),
        LaneOp::Write => args.first() == Some(&id) || args.get(2) == Some(&id),
    }
}

/// A clamp always removes `±Inf`, but only a DX10 clamp turns NaN into 0; the marker covers both.
fn clamp_removes_nan(mode: &FpMode) -> bool {
    mode.clamp && mode.dx10_clamp
}

fn propagates_inf(m: &Module, uv: &Value, cur_id: ValueId) -> bool {
    match &uv.op {
        Op::Bitcast(src) => *src == cur_id,
        Op::Select { yes, no, .. } => *yes == cur_id || *no == cur_id,
        Op::Phi(arms) => arms.iter().any(|&(_, a)| a == cur_id),
        Op::Compose(parts) => parts.contains(&cur_id),
        Op::Extract { value, .. } => {
            *value == cur_id
                && !m.values.get(value.index()).is_some_and(|v| matches!(v.op, Op::Compose(_)))
        }
        Op::Lane(lop, args) => lane_data_has(lop, args.as_slice(), cur_id),
        Op::Host(hop) => match hop {
            HostOp::SubgroupBroadcast { value, .. }
            | HostOp::SubgroupBroadcastFirst { value }
            | HostOp::Shuffle { value, .. }
            | HostOp::Ftz32 { value, .. }
            | HostOp::FpSignMod { value, .. }
            | HostOp::Clamp01 { value, dx10: false, .. } => *value == cur_id,
            HostOp::PairRead { lo, hi, .. } => *lo == cur_id || *hi == cur_id,
            HostOp::LaneFetch { op, args, .. } => lane_data_has(op, args.as_slice(), cur_id),
            _ => false,
        },
        Op::Cvt(CvtOp::Float, args, mode) => !clamp_removes_nan(mode) && args.as_slice().first() == Some(&cur_id),
        Op::Cvt(CvtOp::FromHalfBits, args, _) => args.as_slice().first() == Some(&cur_id),
        Op::Cvt(CvtOp::PackRtz, args, _) => args.as_slice().contains(&cur_id),
        Op::Fp(
            FpOp::Min
            | FpOp::Max
            | FpOp::Min3
            | FpOp::Max3
            | FpOp::Med3
            | FpOp::Floor
            | FpOp::Ceil
            | FpOp::Trunc
            | FpOp::RoundEven
            | FpOp::Sqrt,
            args,
            mode,
        ) => !clamp_removes_nan(mode) && args.as_slice().contains(&cur_id),
        _ => sign_mask_op(m, uv).is_some_and(|(src, _, _)| src == cur_id),
    }
}

/// Computes in `O(V + E)` which values may carry `±Inf` or a domain-error NaN (`sqrt` of a negative) from a producing op or literal.
pub(super) fn compute_may_be_inf(
    m: &Module,
    facts: &[u16],
    users: &Rows,
    nonneg_or_nan: &FxSet<usize>,
) -> Vec<bool> {
    let n = m.values.len();
    let mut may_be_inf = vec![false; n];
    let mut work = Vec::new();
    let mut arg_needs = Vec::new();
    let mut compose_extracts: FxMap<usize, Vec<usize>> = FxMap::default();
    for (i, v) in m.values.iter().enumerate() {
        if let Op::Extract { value, index } = v.op
            && let Some(src) = m.values.get(value.index())
            && let Op::Compose(parts) = &src.op
            && let Some(&part) = parts.get(usize::from(index))
        {
            compose_extracts.entry(part.index()).or_default().push(i);
        }
        let sqrt_in_domain = || {
            arg_needs.clear();
            root_arg_needs(facts, v, &mut arg_needs) && arg_needs.iter().all(|x| nonneg_or_nan.contains(x))
        };
        if is_non_finite_root(v, facts.get(i).copied().unwrap_or(0), sqrt_in_domain) {
            may_be_inf[i] = true;
            work.push(i);
        }
    }
    while let Some(cur) = work.pop() {
        let cur_id = ValueId(cur as u32);
        for &u in &users[cur] {
            if may_be_inf[u] || facts.get(u).copied().unwrap_or(0) & FINITE != 0 {
                continue;
            }
            if propagates_inf(m, &m.values[u], cur_id) {
                may_be_inf[u] = true;
                work.push(u);
            }
        }
        if let Some(extracts) = compose_extracts.get(&cur) {
            for &eu in extracts {
                if !may_be_inf[eu] && facts.get(eu).copied().unwrap_or(0) & FINITE == 0 {
                    may_be_inf[eu] = true;
                    work.push(eu);
                }
            }
        }
    }
    may_be_inf
}
