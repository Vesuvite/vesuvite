use super::super::fp_facts::NvFloat;
use super::flush::{
    FlushIn, contract_site_cvt, contract_site_fop, cvt_flush_in, cvt_needs_explicit_input_ftz, eff_sign,
    fop_flush_in, fop_selects_input, fop_subnormal_sensitive_in, integral_fop,
    is_nonzero_nonsubnormal_f32_lit, is_sign_bit_extract, is_zero_f32_lit, legacy_zero_test_plan,
    non_subnormal, sign_bit_mask_src, tracked_ty, unconstrained_nv, vec32, word32,
};
use crate::v2::contracts::EntryFp32Mode;
use crate::v2::ir::{
    CompType, CvtOp, FpMode, FpOp, FxMap, HostOp, ImageOp, IoOp, LaneOp, MemAccess, MemOp, MemSpace,
    MixDst, Module, Op, Precision, SampleKind, Scale, ScratchStoreKind, Ty, ValueId,
};

pub(super) struct FlushFacts {
    pub known: Vec<bool>,
    pub shared: Vec<bool>,
    pub shared_pos0: Vec<bool>,
    pub clamp_flushes: Vec<bool>,
    pub subnormal_observed: Vec<bool>,
    pub legacy_flush_mask: FxMap<ValueId, u8>,
}

fn compute_subnormal_observed(m: &Module) -> Vec<bool> {
    let n = m.values.len();
    let mut observed = vec![false; n];
    let mut work = Vec::new();
    {
        let mut mark = |x: ValueId| {
            let idx = x.index();
            if idx < n && !observed[idx] {
                observed[idx] = true;
                work.push(idx);
            }
        };
        for uv in &m.values {
            match &uv.op {
                Op::Mem(a)
                    if matches!(a.op, MemOp::Store | MemOp::Atomic { .. } | MemOp::Image(ImageOp::Store { .. })) =>
                {
                    for &data in a.data.as_slice() {
                        mark(data);
                    }
                }
                Op::Io(io) => {
                    if let IoOp::Export { data, .. } = &io.op {
                        for &x in data {
                            mark(x);
                        }
                    }
                }
                Op::Host(
                    HostOp::ScratchStore {
                        kind: ScratchStoreKind::MaskWords { mask: src }
                            | ScratchStoreKind::LaneScalar { src, .. }
                            | ScratchStoreKind::FirstLane { src, .. }
                            | ScratchStoreKind::Lanes { src, .. },
                        ..
                    }
                    | HostOp::LeaderBroadcastStore { value: src, .. },
                ) => mark(*src),
                // Flushing a subnormal to signed zero leaves its sign bit intact.
                Op::Int(_, args) if sign_bit_mask_src(m, uv).is_none() && !is_sign_bit_extract(m, uv) => {
                    for &a in args.as_slice() {
                        mark(a);
                    }
                }
                Op::Fp(FpOp::Class, args, _) => {
                    for &a in args.as_slice() {
                        mark(a);
                    }
                }
                Op::Fp(fop, args, umode)
                    if !umode.flush_input
                        && (fop_subnormal_sensitive_in(*fop)
                            || matches!(fop, FpOp::Mul | FpOp::Mad | FpOp::Fma)
                            || umode.scale != Scale::One) =>
                {
                    let a = args.as_slice();
                    for (i, &arg) in a.iter().enumerate() {
                        if let FpOp::Cmp(c) = *fop
                            && (matches!(
                                c,
                                crate::v2::ir::CmpOp::Ordered
                                    | crate::v2::ir::CmpOp::Unordered
                                    | crate::v2::ir::CmpOp::True
                                    | crate::v2::ir::CmpOp::False
                            ) || (i < 2
                                && a.get(1 - i)
                                    .is_some_and(|&o| is_nonzero_nonsubnormal_f32_lit(m, o))))
                        {
                            continue;
                        }
                        mark(arg);
                    }
                }
                Op::Cvt(cop, args, umode) if !umode.flush_input => {
                    let src = args.as_slice().first().and_then(|a| m.values.get(a.index())).map(|v| v.ty);
                    if cvt_needs_explicit_input_ftz(*cop, src, uv.ty) {
                        for &a in args.as_slice() {
                            mark(a);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    while let Some(cur) = work.pop() {
        let v = &m.values[cur];
        let mut mark = |x: ValueId| {
            let idx = x.index();
            if idx < n && !observed[idx] {
                observed[idx] = true;
                work.push(idx);
            }
        };
        match &v.op {
            Op::Bitcast(src) => mark(*src),
            Op::Fp(fop, args, _) if fop_selects_input(*fop) => {
                for &a in args.as_slice() {
                    mark(a);
                }
            }
            Op::Select { yes, no, .. } => {
                mark(*yes);
                mark(*no);
            }
            Op::Phi(arms) => {
                for &(_, a) in arms {
                    mark(a);
                }
            }
            Op::Compose(parts) => {
                for &p in parts {
                    mark(p);
                }
            }
            Op::Extract { value, index } => match m.values.get(value.index()) {
                Some(src) => match &src.op {
                    Op::Compose(parts) => {
                        if let Some(&p) = parts.get(usize::from(*index)) {
                            mark(p);
                        }
                    }
                    _ => mark(*value),
                },
                None => {}
            },
            Op::Lane(lop, args) => match (lop, args.as_slice()) {
                (LaneOp::ReadFirst | LaneOp::Read | LaneOp::Swizzle(..), [src, ..]) => mark(*src),
                (LaneOp::Bpermute, [_, src, ..]) => mark(*src),
                (LaneOp::Dpp { .. }, [src, old, ..]) => {
                    mark(*src);
                    mark(*old);
                }
                _ => {}
            },
            Op::Host(hop) => match hop {
                HostOp::SubgroupBroadcast { value, .. }
                | HostOp::SubgroupBroadcastFirst { value }
                | HostOp::Shuffle { value, .. }
                | HostOp::FpSignMod { value, .. }
                | HostOp::Clamp01 { value, flush_subnorm: false, .. } => mark(*value),
                HostOp::PairRead { lo, hi, .. } => {
                    mark(*lo);
                    mark(*hi);
                }
                _ => {}
            },
            _ => {
                if let Some(src) = sign_bit_mask_src(m, v) {
                    mark(src);
                }
            }
        }
    }
    observed
}

fn mem_known_flushed(m: &Module, a: &MemAccess) -> bool {
    if a.flags.d16 || a.flags.tfe || a.flags.lwe {
        return false;
    }
    if a.op == MemOp::Load && a.space == MemSpace::CodeConst {
        return m
            .code_consts
            .as_ref()
            .is_some_and(|cc| !cc.words.is_empty() && cc.words.iter().all(|&w| non_subnormal(w)));
    }
    match a.op {
        MemOp::Image(
            ImageOp::Sample { kind: SampleKind::Compare, .. }
            | ImageOp::Gather4 { kind: SampleKind::Compare, .. },
        ) => true,
        MemOp::Load
        | MemOp::Image(ImageOp::Load { .. } | ImageOp::Sample { .. } | ImageOp::Gather4 { .. }) => {
            matches!(a.view.map(|vk| vk.comp), Some(CompType::Unorm | CompType::Snorm))
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn flushed_operands(
    m: &Module,
    nv: &NvFloat,
    known: &[bool],
    legacy_flush_mask: &FxMap<ValueId, u8>,
    entry_mode: EntryFp32Mode,
    relaxed: bool,
    radv_aco_ftz32: bool,
    u: ValueId,
) -> Vec<(ValueId, FlushIn)> {
    let Some(value) = m.values.get(u.index()) else { return Vec::new() };
    let kinds = match &value.op {
        Op::Fp(fop, args, mode) if mode.precision == Precision::Single => {
            let site = contract_site_fop(
                entry_mode,
                relaxed,
                nv,
                u,
                *fop,
                args.as_slice(),
                mode,
                radv_aco_ftz32,
            );
            let mask = legacy_flush_mask.get(&u).copied().unwrap_or(0);
            let mut k = fop_flush_in(
                m,
                nv,
                known,
                relaxed,
                u,
                *fop,
                args.as_slice(),
                mode,
                site,
                mask,
            );
            if relaxed
                && mode.legacy
                && matches!(fop, FpOp::Mul | FpOp::Mad | FpOp::Fma)
                && args.as_slice().len() >= 2
            {
                let (need, sign_only) = legacy_zero_test_plan(m, nv, u, *fop, args.as_slice());
                if !sign_only {
                    for i in 0..2 {
                        if need[i] {
                            k[i] = FlushIn::None;
                        }
                    }
                }
            }
            (args.as_slice(), k)
        }
        Op::Cvt(cop, args, mode) => {
            let src = args.as_slice().first().and_then(|a| m.values.get(a.index())).map(|v| v.ty);
            let site = contract_site_cvt(entry_mode, relaxed, *cop, src, value.ty, mode);
            let k = cvt_flush_in(m, nv, known, relaxed, u, *cop, args.as_slice(), mode, site);
            (args.as_slice(), k)
        }
        _ => return Vec::new(),
    };
    kinds
        .0
        .iter()
        .copied()
        .take(3)
        .enumerate()
        .filter_map(|(i, arg)| (kinds.1[i] != FlushIn::None).then_some((arg, kinds.1[i])))
        .collect()
}

fn is_clamp_flush_candidate(m: &Module, i: usize) -> bool {
    let v = &m.values[i];
    if v.ty != Ty::F32 {
        return false;
    }
    match &v.op {
        Op::Fp(fop, _, mode) => {
            mode.clamp
                && mode.flush_output
                && match fop {
                    FpOp::Dot2 { .. } => true,
                    FpOp::FmaMix(sel) => sel.dst == MixDst::F32,
                    _ => mode.precision == Precision::Single && super::super::fp_facts::post32_fop(*fop),
                }
        }
        Op::Cvt(CvtOp::Float, args, mode) => {
            mode.clamp
                && mode.flush_output
                && args.as_slice().first().and_then(|a| m.values.get(a.index())).map(|s| s.ty) == Some(Ty::F32)
        }
        _ => false,
    }
}

fn post32_flushes_directly(relaxed: bool, unconst: bool, mode: &FpMode) -> bool {
    relaxed && !unconst && mode.flush_output && (matches!(mode.scale, Scale::Two | Scale::Four) || mode.clamp)
}

#[allow(clippy::too_many_arguments)]
fn will_flush_fop_in(
    m: &Module,
    nv: &NvFloat,
    entry_mode: EntryFp32Mode,
    relaxed: bool,
    radv_aco_ftz32: bool,
    id: ValueId,
    fop: FpOp,
    args: &[ValueId],
    mode: &FpMode,
) -> [bool; 3] {
    let site = contract_site_fop(
        entry_mode,
        relaxed,
        nv,
        id,
        fop,
        args,
        mode,
        radv_aco_ftz32,
    );
    let fl = fop_flush_in(m, nv, &[], relaxed, id, fop, args, mode, site, 0);
    [fl[0] != FlushIn::None, fl[1] != FlushIn::None, fl[2] != FlushIn::None]
}

#[allow(clippy::too_many_arguments)]
fn solve_derived(
    m: &Module,
    nv: &NvFloat,
    entry_mode: EntryFp32Mode,
    relaxed: bool,
    radv_aco_ftz32: bool,
    derived: &[usize],
    clamp_flushes: &[bool],
    known: &mut [bool],
) {
    let ty = |x: ValueId| m.values.get(x.index()).map(|v| v.ty);
    // O(V + E) greatest fixed point: loop phis start known and fall monotonically via worklist.
    let n = m.values.len();
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_work = vec![false; n];
    let mut work = Vec::with_capacity(derived.len());
    for &i in derived {
        if !known[i] || clamp_flushes[i] {
            continue;
        }
        in_work[i] = true;
        work.push(i);
        m.values[i].op.for_each_operand(|u| {
            let ui = u.index();
            if ui < n && ui != i {
                dependents[ui].push(i);
            }
        });
        if let Op::Extract { value, index } = m.values[i].op
            && let Some(src) = m.values.get(value.index())
            && let Op::Compose(parts) = &src.op
            && let Some(&part) = parts.get(usize::from(index))
        {
            let pi = part.index();
            if pi < n && pi != i {
                dependents[pi].push(i);
            }
        }
    }
    while let Some(i) = work.pop() {
        in_work[i] = false;
        if !known[i] || clamp_flushes[i] {
            continue;
        }
        let k = |x: &ValueId| known.get(x.index()).copied().unwrap_or(false);
        let id = ValueId(i as u32);
        let now = match &m.values[i].op {
            Op::Select { yes, no, .. } => k(yes) && k(no),
            Op::Phi(arms) => !arms.is_empty() && arms.iter().all(|(_, a)| k(a)),
            Op::Bitcast(src) => k(src),
            Op::Int(..) => sign_bit_mask_src(m, &m.values[i]).is_some_and(|src| k(&src)),
            Op::Fp(fop, args, mode) if fop_selects_input(*fop) => {
                let a = args.as_slice();
                let wf = will_flush_fop_in(m, nv, entry_mode, relaxed, radv_aco_ftz32, id, *fop, a, mode);
                a.iter().enumerate().all(|(j, x)| k(x) || wf.get(j).copied().unwrap_or(false))
            }
            Op::Fp(FpOp::Fract, args, mode) => mode.flush_input || args.as_slice().first().is_some_and(k),
            Op::Fp(FpOp::Sin, args, mode) => mode.flush_input || args.as_slice().first().is_some_and(k),
            Op::Fp(FpOp::Mul, args, mode) => {
                let a = args.as_slice();
                let wf = will_flush_fop_in(
                    m, nv, entry_mode, relaxed, radv_aco_ftz32, id, FpOp::Mul, a, mode,
                );
                a.len() >= 2
                    && (is_zero_f32_lit(m, a[0])
                        || is_zero_f32_lit(m, a[1])
                        || ((k(&a[0]) || wf[0]) && nv.is_known_ge_one(a[1]))
                        || ((k(&a[1]) || wf[1]) && nv.is_known_ge_one(a[0])))
            }
            Op::Fp(fop @ (FpOp::Add | FpOp::Sub), args, mode) => {
                let a = args.as_slice();
                if a.len() < 2 {
                    false
                } else {
                    let wf =
                        will_flush_fop_in(m, nv, entry_mode, relaxed, radv_aco_ftz32, id, *fop, a, mode);
                    let (k0, k1) = (k(&a[0]) || wf[0], k(&a[1]) || wf[1]);
                    let same_op = a[0] == a[1] && mode.absolute[0] == mode.absolute[1];
                    let eff_same_sign = mode.negate[0] == (mode.negate[1] ^ (*fop == FpOp::Sub));
                    if (same_op && (!eff_same_sign || k0))
                        || (k0 && is_zero_f32_lit(m, a[1]))
                        || (k1 && is_zero_f32_lit(m, a[0]))
                    {
                        true
                    } else if k0 && k1 {
                        let (a_nn, a_np) = eff_sign(nv, a[0], mode.absolute[0], mode.negate[0]);
                        let (b_nn, b_np) =
                            eff_sign(nv, a[1], mode.absolute[1], mode.negate[1] ^ (*fop == FpOp::Sub));
                        (a_nn && b_nn) || (a_np && b_np)
                    } else {
                        false
                    }
                }
            }
            Op::Fp(fop @ (FpOp::Mad | FpOp::Fma), args, mode) => {
                let a = args.as_slice();
                if a.len() < 3 {
                    false
                } else {
                    let wf =
                        will_flush_fop_in(m, nv, entry_mode, relaxed, radv_aco_ftz32, id, *fop, a, mode);
                    let (k0, k1, k2) = (k(&a[0]) || wf[0], k(&a[1]) || wf[1], k(&a[2]) || wf[2]);
                    if is_zero_f32_lit(m, a[0]) || is_zero_f32_lit(m, a[1]) {
                        k2
                    } else {
                        let prod_flushed =
                            (k0 && nv.is_known_ge_one(a[1])) || (k1 && nv.is_known_ge_one(a[0]));
                        if !prod_flushed {
                            false
                        } else if is_zero_f32_lit(m, a[2]) {
                            true
                        } else if k2 {
                            let (p_nn, p_np) = if a[0] == a[1] && mode.absolute[0] == mode.absolute[1] {
                                let same = mode.negate[0] == mode.negate[1];
                                (same, !same)
                            } else {
                                let (a_nn, a_np) = eff_sign(nv, a[0], mode.absolute[0], mode.negate[0]);
                                let (b_nn, b_np) = eff_sign(nv, a[1], mode.absolute[1], mode.negate[1]);
                                ((a_nn && b_nn) || (a_np && b_np), (a_nn && b_np) || (a_np && b_nn))
                            };
                            let (c_nn, c_np) = eff_sign(nv, a[2], mode.absolute[2], mode.negate[2]);
                            (p_nn && c_nn) || (p_np && c_np)
                        } else {
                            false
                        }
                    }
                }
            }
            Op::Cvt(CvtOp::Float, args, mode) => {
                let site = contract_site_cvt(
                    entry_mode,
                    relaxed,
                    CvtOp::Float,
                    Some(Ty::F32),
                    Ty::F32,
                    mode,
                );
                site.explicit_in || args.as_slice().first().is_some_and(k)
            }
            Op::Compose(parts) => parts.iter().all(k),
            Op::Extract { value, index } => match m.values.get(value.index()) {
                Some(src) => match &src.op {
                    Op::Compose(parts) if parts.iter().all(|&p| ty(p).is_some_and(word32)) => {
                        parts.get(usize::from(*index)).is_some_and(k)
                    }
                    _ if vec32(src.ty) => k(value),
                    _ => false,
                },
                None => false,
            },
            Op::Host(
                HostOp::SubgroupBroadcast { value, .. }
                | HostOp::SubgroupBroadcastFirst { value }
                | HostOp::Shuffle { value, .. }
                | HostOp::FpSignMod { value, .. }
                | HostOp::Clamp01 { value, flush_subnorm: false, .. },
            ) => k(value),
            Op::Host(HostOp::PairRead { lo, hi, .. }) => k(lo) && k(hi),
            Op::Lane(lop, args) => match (lop, args.as_slice()) {
                (LaneOp::ReadFirst | LaneOp::Read | LaneOp::Swizzle(..), [src, ..]) => k(src),
                (LaneOp::Bpermute, [_, src, ..]) => k(src),
                (LaneOp::Dpp { .. }, [src, old, ..]) => k(src) && k(old),
                _ => false,
            },
            _ => false,
        };
        if !now {
            known[i] = false;
            for &dep in &dependents[i] {
                if known[dep] && !clamp_flushes[dep] && !in_work[dep] {
                    in_work[dep] = true;
                    work.push(dep);
                }
            }
        }
    }
}

impl FlushFacts {
    pub(super) fn of(
        m: &Module,
        nv: &NvFloat,
        entry_mode: EntryFp32Mode,
        relaxed: bool,
        radv_aco_ftz32: bool,
    ) -> Self {
        let n = m.values.len();
        let unconst = unconstrained_nv(entry_mode, relaxed);
        let subnormal_observed = if unconst { compute_subnormal_observed(m) } else { Vec::new() };
        let obs = |i: usize| subnormal_observed.get(i).copied().unwrap_or(false);
        let ty = |x: ValueId| m.values.get(x.index()).map(|v| v.ty);
        let mut known = vec![false; n];
        let mut derived = Vec::new();
        for (i, v) in m.values.iter().enumerate() {
            if !tracked_ty(v.ty) {
                continue;
            }
            if nv.is_known_nonzero(ValueId(i as u32)) {
                known[i] = true;
                continue;
            }
            known[i] = match &v.op {
                Op::Bits(b) => {
                    if vec32(v.ty) {
                        *b == 0
                    } else {
                        non_subnormal(*b as u32)
                    }
                }
                Op::Host(HostOp::Ftz32 { .. } | HostOp::Clamp01 { flush_subnorm: true, .. }) => true,
                Op::Loaded(e) => m
                    .values
                    .get(e.0.index())
                    .filter(|ev| ev.guard.is_none())
                    .and_then(|ev| match &ev.op {
                        Op::Mem(a) => Some(mem_known_flushed(m, a)),
                        _ => None,
                    })
                    .unwrap_or(false),
                Op::Fp(FpOp::Dot2 { .. }, _, mode) if v.ty == Ty::F32 => {
                    (mode.flush_output && (!unconst || obs(i)))
                        || post32_flushes_directly(relaxed, unconst, mode)
                }
                Op::Fp(FpOp::FmaMix(sel), _, mode) if v.ty == Ty::F32 => {
                    sel.dst == MixDst::F32
                        && ((mode.flush_output && (!unconst || obs(i)))
                            || post32_flushes_directly(relaxed, unconst, mode))
                }
                Op::Fp(fop, args, mode) if word32(v.ty) && mode.precision == Precision::Single => {
                    let is_post32 = super::super::fp_facts::post32_fop(*fop);
                    let id = ValueId(i as u32);
                    let site = contract_site_fop(
                        entry_mode,
                        relaxed,
                        nv,
                        id,
                        *fop,
                        args.as_slice(),
                        mode,
                        radv_aco_ftz32,
                    );
                    let hw_ftz_arith = relaxed
                        && entry_mode == EntryFp32Mode::FlushToZero
                        && mode.flush_output
                        && matches!(fop, FpOp::Add | FpOp::Sub | FpOp::Mul | FpOp::Mad | FpOp::Fma);
                    // ULP spacing theorem: for F32 `a ± b`, if either operand has `|op| >= 2^-30`,
                    // any non-zero sum has `|a ± b| >= 2^-55 >> FLT_MIN` even under `Scale::Half`.
                    let ulp_non_subnormal = match fop {
                        FpOp::Add | FpOp::Sub => args
                            .as_slice()
                            .iter()
                            .take(2)
                            .any(|&a| nv.is_known_ge_m30(a)),
                        FpOp::Mad => args.as_slice().get(2).is_some_and(|&c| nv.is_known_ge_m30(c)),
                        _ => false,
                    };
                    let direct = integral_fop(*fop)
                        || hw_ftz_arith
                        || ulp_non_subnormal
                        || matches!(fop, FpOp::Log2 | FpOp::Sqrt | FpOp::Rsq | FpOp::CubeId | FpOp::Cos)
                        || (*fop == FpOp::Sin && mode.flush_input)
                        || (matches!(fop, FpOp::Rcp | FpOp::RcpIflag)
                            && args.as_slice().first().is_some_and(|&a| nv.is_known_b60(a)))
                        || (*fop == FpOp::Fract && mode.scale == Scale::One && mode.flush_input)
                        || (is_post32 && (site.explicit_out || post32_flushes_directly(relaxed, unconst, mode)));
                    if direct {
                        true
                    } else if *fop == FpOp::Sin
                        || (mode.scale == Scale::One && (fop_selects_input(*fop) || *fop == FpOp::Fract))
                        || (mode.scale != Scale::Half
                            && matches!(fop, FpOp::Mul | FpOp::Add | FpOp::Sub | FpOp::Mad | FpOp::Fma))
                    {
                        derived.push(i);
                        true
                    } else {
                        false
                    }
                }
                Op::Cvt(CvtOp::FromByte(_) | CvtOp::FromNibbleOffset, _, _) if word32(v.ty) => true,
                Op::Cvt(cop, args, mode) if v.ty == Ty::F32 => match cop {
                    CvtOp::FromInt { .. }
                    | CvtOp::FromHalfBits
                    | CvtOp::FromNorm { .. } => true,
                    CvtOp::Float => match args.as_slice().first().and_then(|&a| ty(a)) {
                        Some(Ty::F16) => true,
                        Some(Ty::F64) => mode.flush_output,
                        Some(Ty::F32) => {
                            let site = contract_site_cvt(
                                entry_mode,
                                relaxed,
                                CvtOp::Float,
                                Some(Ty::F32),
                                Ty::F32,
                                mode,
                            );
                            if site.explicit_out || post32_flushes_directly(relaxed, unconst, mode) {
                                true
                            } else if mode.scale == Scale::One {
                                derived.push(i);
                                true
                            } else {
                                false
                            }
                        }
                        _ => false,
                    },
                    _ => false,
                },
                Op::Select { .. } | Op::Phi(_) => {
                    derived.push(i);
                    true
                }
                Op::Bitcast(src)
                    if (word32(v.ty) && ty(*src).is_some_and(word32))
                        || (vec32(v.ty) && ty(*src).is_some_and(vec32)) =>
                {
                    derived.push(i);
                    true
                }
                Op::Int(..) if word32(v.ty) && sign_bit_mask_src(m, v).is_some() => {
                    derived.push(i);
                    true
                }
                Op::Compose(parts)
                    if vec32(v.ty) && !parts.is_empty() && parts.iter().all(|&p| ty(p).is_some_and(word32)) =>
                {
                    derived.push(i);
                    true
                }
                Op::Extract { value, .. }
                    if word32(v.ty)
                        && m.values.get(value.index()).is_some_and(|src| match &src.op {
                            Op::Compose(parts) => parts.iter().all(|&p| ty(p).is_some_and(word32)),
                            _ => vec32(src.ty),
                        }) =>
                {
                    derived.push(i);
                    true
                }
                Op::Host(
                    HostOp::SubgroupBroadcast { .. }
                    | HostOp::SubgroupBroadcastFirst { .. }
                    | HostOp::Shuffle { .. }
                    | HostOp::PairRead { .. }
                    | HostOp::FpSignMod { .. }
                    | HostOp::Clamp01 { flush_subnorm: false, .. },
                ) => {
                    derived.push(i);
                    true
                }
                Op::Lane(
                    LaneOp::ReadFirst | LaneOp::Read | LaneOp::Swizzle(..) | LaneOp::Bpermute | LaneOp::Dpp { .. },
                    _,
                ) if word32(v.ty) => {
                    derived.push(i);
                    true
                }
                _ => false,
            };
        }
        let mut clamp_flushes = vec![false; n];
        solve_derived(
            m,
            nv,
            entry_mode,
            relaxed,
            radv_aco_ftz32,
            &derived,
            &clamp_flushes,
            &mut known,
        );
        let mut legacy_flush_mask: FxMap<ValueId, u8> = FxMap::default();
        if relaxed && matches!(entry_mode, EntryFp32Mode::FlushToZero | EntryFp32Mode::Unconstrained) {
            for (i, v) in m.values.iter().enumerate() {
                if let Op::Fp(fop @ (FpOp::Mul | FpOp::Mad | FpOp::Fma), args, mode) = &v.op
                    && mode.precision == Precision::Single
                    && mode.legacy
                    && mode.flush_input
                    && let &[a, b, ..] = args.as_slice()
                {
                    let id = ValueId(i as u32);
                    let tests = nv.legacy_zero_tests(id);
                    let (f0, f1) = if entry_mode == EntryFp32Mode::Unconstrained {
                        // Unconstrained preserves subnormals in HW Mul/Fma, so Inf-capable partners require factor FTZ.
                        if *fop == FpOp::Fma {
                            (
                                !known[a.index()] && (tests[0] || nv.may_be_inf(b)),
                                !known[b.index()] && (tests[1] || nv.may_be_inf(a)),
                            )
                        } else {
                            (
                                !known[a.index()] && nv.may_be_inf(b),
                                !known[b.index()] && nv.may_be_inf(a),
                            )
                        }
                    } else {
                        // Under FlushToZero, HW Mul/Fma flushes inputs so Lever 4a/4b and elided zero tests need no explicit factor flush.
                        if *fop != FpOp::Fma && (nv.legacy_sign_only(id) || nv.legacy_lever_4b(id)) {
                            continue;
                        }
                        if !tests[0] && !tests[1] {
                            continue;
                        }
                        (
                            !known[a.index()] && (tests[0] || nv.may_be_inf(b)),
                            !known[b.index()] && (tests[1] || nv.may_be_inf(a)),
                        )
                    };
                    let mask = u8::from(f0) | (u8::from(f1) << 1);
                    if mask != 0 {
                        legacy_flush_mask.insert(id, mask);
                    }
                }
            }
        }
        if unconst {
            let mut any_clamp = false;
            for block in &m.blocks {
                for &u in &block.instructions {
                    for (x, _) in flushed_operands(
                        m,
                        nv,
                        &known,
                        &legacy_flush_mask,
                        entry_mode,
                        relaxed,
                        radv_aco_ftz32,
                        u,
                    ) {
                        let xi = x.index();
                        if xi < n && !known[xi] && !clamp_flushes[xi] && is_clamp_flush_candidate(m, xi) {
                            clamp_flushes[xi] = true;
                            any_clamp = true;
                        }
                    }
                }
            }
            if any_clamp {
                for &i in &derived {
                    known[i] = true;
                }
                for i in 0..n {
                    if clamp_flushes[i] {
                        known[i] = true;
                    }
                }
                solve_derived(
                    m,
                    nv,
                    entry_mode,
                    relaxed,
                    radv_aco_ftz32,
                    &derived,
                    &clamp_flushes,
                    &mut known,
                );
            }
        }
        let mut first: Vec<Option<usize>> = vec![None; n];
        let mut multi_block = vec![false; n];
        let mut needs_signed = vec![false; n];
        let mut any_pos0 = vec![false; n];
        for (b, block) in m.blocks.iter().enumerate() {
            for &u in &block.instructions {
                if m.values.get(u.index()).is_none() {
                    continue;
                }
                for (x, kind) in flushed_operands(
                    m,
                    nv,
                    &known,
                    &legacy_flush_mask,
                    entry_mode,
                    relaxed,
                    radv_aco_ftz32,
                    u,
                ) {
                    let i = x.index();
                    if i >= n
                        || known[i]
                        || m.values[i].ty != Ty::F32
                        || matches!(m.values[i].op, Op::Bits(_))
                    {
                        continue;
                    }
                    match kind {
                        FlushIn::Signed => needs_signed[i] = true,
                        FlushIn::PosZero => any_pos0[i] = true,
                        FlushIn::None => {}
                    }
                    match first[i] {
                        None => first[i] = Some(b),
                        Some(f) if f != b => multi_block[i] = true,
                        Some(_) => {}
                    }
                }
            }
        }
        let mut shared = vec![false; n];
        let mut shared_pos0 = vec![false; n];
        for i in 0..n {
            if needs_signed[i] && any_pos0[i] {
                shared[i] = true;
                continue;
            }
            if !multi_block[i] {
                continue;
            }
            if needs_signed[i] || !relaxed {
                shared[i] = true;
            } else {
                shared_pos0[i] = true;
            }
        }
        Self { known, shared, shared_pos0, clamp_flushes, subnormal_observed, legacy_flush_mask }
    }
}
