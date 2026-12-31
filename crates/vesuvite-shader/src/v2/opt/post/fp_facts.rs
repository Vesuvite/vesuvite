#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
mod absorb;
#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
mod inf_origin;
#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
mod lattice;
#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
mod solve;
#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
mod zero_sign;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod w216_tests;
#[cfg(test)]
mod w23_tests;

use super::PostCtx;
use crate::v2::contracts::{FloatContract, Phase, V2Error};
use crate::v2::host::{HostFpMode, HostModule, HostRemap};
use crate::v2::ir::{FpOp, FxSet, Module, Op, Precision, Scalar, Ty, ValueId};
use crate::v2::pass::PassSpec;
use absorb::{Absorb, absorb_legacy_mul, readers, zero_tests};
use inf_origin::{compute_may_be_inf, root_args_nonneg_or_nan, view_is_nonneg_or_nan};
use lattice::{B60, FINITE, GE_M30, GE_ONE, NONNEG, NONPOS, NONZERO, NOT_NAN_MASK, UNIT, apply_sign_mods};
use solve::value_facts;
use zero_sign::{compute_zero_sign_unobserved, is_pos_zero_lit, no_neg_zero};

#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
pub(in crate::v2) const SPEC: PassSpec = PassSpec::required("post::fp_facts", Phase::Wave);

#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
#[derive(Clone, Debug, Default)]
pub(in crate::v2) struct NvFloat {
    relaxed: bool,
    zero_tests: Vec<u8>,
    facts: Vec<u16>,
    zero_sign_unobs: Vec<bool>,
    may_be_inf: Vec<bool>,
    root_args_nonneg_or_nan: FxSet<usize>,
}

#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
const BOTH_FACTORS: u8 = 0b11;
#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
const SIGN_ONLY: u8 = 4;
#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
const LEVER_4B: u8 = 8;

#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
impl NvFloat {
    pub(in crate::v2) fn of_module(m: &Module) -> Self {
        let facts = value_facts(m);
        let (users, other_use) = readers(m);
        let root_args_nonneg_or_nan = root_args_nonneg_or_nan(m, &facts);
        let may_be_inf = compute_may_be_inf(m, &facts, &users, &root_args_nonneg_or_nan);
        let zero_sign_unobs = compute_zero_sign_unobserved(m, &facts, &users, &other_use);
        let mut zero_tests: Vec<u8> = m
            .values
            .iter()
            .enumerate()
            .map(|(i, v)| match &v.op {
                Op::Fp(fop @ (FpOp::Mul | FpOp::Mad | FpOp::Fma), args, mode)
                    if mode.legacy && mode.precision == Precision::Single =>
                {
                    zero_tests(
                        &facts,
                        &may_be_inf,
                        m,
                        i,
                        *fop,
                        args.as_slice(),
                        mode,
                        &users,
                        &other_use,
                        &zero_sign_unobs,
                    )
                }
                _ => BOTH_FACTORS,
            })
            .collect();
        let has_4b_mul = zero_tests.iter().enumerate().any(|(i, &t)| {
            t != 0
                && t & SIGN_ONLY == 0
                && matches!(
                    &m.values[i].op,
                    Op::Fp(FpOp::Mul | FpOp::Mad | FpOp::Fma, _, mode)
                        if mode.legacy && mode.precision == Precision::Single
                )
        });
        if has_4b_mul {
            for i in 0..m.values.len() {
                let t = zero_tests[i];
                if t == 0 || t & SIGN_ONLY != 0 {
                    continue;
                }
                let Op::Fp(fop @ (FpOp::Mul | FpOp::Mad | FpOp::Fma), args, mode) = &m.values[i].op else {
                    continue;
                };
                if !mode.legacy || mode.precision != Precision::Single {
                    continue;
                }
                let a = args.as_slice();
                if matches!(fop, FpOp::Mad | FpOp::Fma) {
                    if a.len() < 3 {
                        continue;
                    }
                    if mode.clamp && mode.dx10_clamp {
                        let fc = apply_sign_mods(
                            facts.get(a[2].index()).copied().unwrap_or(0),
                            mode.absolute[2],
                            mode.negate[2],
                        );
                        if fc & (NONPOS | NONZERO) == (NONPOS | NONZERO) {
                            zero_tests[i] = 0;
                            continue;
                        }
                        if fc & NONPOS != 0 {
                            if zero_sign_unobs[i] {
                                zero_tests[i] = 0;
                            } else if *fop != FpOp::Fma {
                                zero_tests[i] = (t & BOTH_FACTORS) | SIGN_ONLY;
                            }
                            continue;
                        }
                    }
                    if !is_pos_zero_lit(m, a[2], mode.absolute[2], mode.negate[2]) {
                        continue;
                    }
                }
                match absorb_legacy_mul(m, &facts, &users, &other_use, &zero_sign_unobs, i, mode) {
                    Absorb::Both => zero_tests[i] = 0,
                    Absorb::NanOnly => {
                        if zero_sign_unobs[i] {
                            zero_tests[i] = 0;
                        } else if *fop != FpOp::Fma {
                            zero_tests[i] = (t & BOTH_FACTORS) | SIGN_ONLY;
                        }
                    }
                    Absorb::None => {}
                }
            }
        }
        Self { relaxed: true, zero_tests, facts, zero_sign_unobs, may_be_inf, root_args_nonneg_or_nan }
    }

    /// Whether the modified view of `x`, an argument of a scalar `Sqrt`/`Rsq`/`Log2`, is non-negative or NaN.
    pub(in crate::v2) fn root_arg_nonneg_or_nan(&self, x: ValueId, abs: bool, neg: bool) -> bool {
        self.relaxed && view_is_nonneg_or_nan(&self.facts, &self.root_args_nonneg_or_nan, x, abs, neg)
    }

    pub(in crate::v2) fn may_be_inf(&self, v: ValueId) -> bool {
        !self.relaxed || self.may_be_inf.get(v.index()).copied().unwrap_or(true)
    }

    pub(in crate::v2) fn legacy_zero_tests(&self, v: ValueId) -> [bool; 2] {
        let t = if self.relaxed {
            self.zero_tests.get(v.index()).copied().unwrap_or(BOTH_FACTORS)
        } else {
            BOTH_FACTORS
        };
        [t & 1 != 0, t & 2 != 0]
    }

    pub(in crate::v2) fn legacy_sign_only(&self, v: ValueId) -> bool {
        self.relaxed && self.zero_tests.get(v.index()).copied().is_some_and(|t| t & SIGN_ONLY != 0)
    }

    pub(in crate::v2) fn legacy_lever_4b(&self, v: ValueId) -> bool {
        self.relaxed && self.zero_tests.get(v.index()).copied().is_some_and(|t| t & LEVER_4B != 0)
    }

    pub(in crate::v2) fn is_known_nonzero(&self, v: ValueId) -> bool {
        self.relaxed && self.facts.get(v.index()).copied().is_some_and(|f| f & NONZERO != 0)
    }

    pub(in crate::v2) fn is_known_finite(&self, v: ValueId) -> bool {
        self.relaxed && self.facts.get(v.index()).copied().is_some_and(|f| f & FINITE != 0)
    }

    pub(in crate::v2) fn is_known_b60(&self, v: ValueId) -> bool {
        self.relaxed && self.facts.get(v.index()).copied().is_some_and(|f| f & B60 != 0)
    }

    pub(in crate::v2) fn is_known_unit(&self, v: ValueId) -> bool {
        self.relaxed && self.facts.get(v.index()).copied().is_some_and(|f| f & UNIT != 0)
    }

    pub(in crate::v2) fn is_known_ge_one(&self, v: ValueId) -> bool {
        self.relaxed && self.facts.get(v.index()).copied().is_some_and(|f| f & GE_ONE != 0)
    }

    pub(in crate::v2) fn is_known_ge_m30(&self, v: ValueId) -> bool {
        self.relaxed && self.facts.get(v.index()).copied().is_some_and(|f| f & GE_M30 != 0)
    }

    pub(in crate::v2) fn is_nonneg_no_neg_zero(&self, m: &Module, v: ValueId) -> bool {
        self.is_known_nonneg(v) && no_neg_zero(m, &self.facts, v, false, false)
    }

    pub(in crate::v2) fn is_known_nonneg(&self, v: ValueId) -> bool {
        self.relaxed && self.facts.get(v.index()).copied().is_some_and(|f| f & NONNEG != 0)
    }

    pub(in crate::v2) fn is_known_nonpos(&self, v: ValueId) -> bool {
        self.relaxed && self.facts.get(v.index()).copied().is_some_and(|f| f & NONPOS != 0)
    }

    pub(in crate::v2) fn is_zero_sign_unobserved(&self, v: ValueId) -> bool {
        self.relaxed && self.zero_sign_unobs.get(v.index()).copied().unwrap_or(false)
    }

    pub(in crate::v2) fn relaxed(&self) -> bool {
        self.relaxed
    }
}

#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
pub(in crate::v2) fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    run_with_contract(host, ctx, host.lowering_meta.fp.contract)
}

#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
pub(in crate::v2) fn run_with_contract(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    contract: FloatContract,
) -> Result<HostRemap, V2Error> {
    host.lowering_meta.fp = HostFpMode {
        entry_mode: ctx.execution.fp32_mode,
        contract,
        canonicalized: false,
        had_f64_before_lower: module_has_f64(&host.module),
    };
    Ok(HostRemap::identity(host.module.values.len(), host.module.blocks.len()))
}

#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
pub(in crate::v2) fn analyze_nv_float(m: &Module, contract: FloatContract) -> NvFloat {
    match contract {
        FloatContract::NvObservation => NvFloat::of_module(m),
        FloatContract::Exact => NvFloat::default(),
    }
}

/// Whether a value is proven to be no NaN, in every lane, from the arithmetic behind it alone.
pub(super) fn never_nan(m: &Module) -> impl Fn(ValueId) -> bool {
    let facts = value_facts(m);
    let half = move |facts: &[u16], v, hi| solve::half_lane_facts(m, facts, v, hi, false, 8);
    move |v| {
        let known = match m.values[v.index()].ty {
            Ty::F16 => half(&facts, v, false),
            Ty::F16X2 => half(&facts, v, false) & half(&facts, v, true),
            _ => facts[v.index()],
        };
        known & NOT_NAN_MASK != 0
    }
}

#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
pub(super) fn module_has_f64(m: &Module) -> bool {
    m.values.iter().any(|v| v.ty.scalar() == Some(Scalar::F64))
}

#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
pub(super) fn post32_fop(fop: FpOp) -> bool {
    !matches!(
        fop,
        FpOp::CubeId
            | FpOp::CubeSc
            | FpOp::CubeTc
            | FpOp::CubeMa
            | FpOp::Class
            | FpOp::Cmp(_)
            | FpOp::FrexpExp
            | FpOp::FmaMix(_)
            | FpOp::Dot2 { .. }
            | FpOp::DivScale { .. }
            | FpOp::DivFmas
            | FpOp::DivFixup
            | FpOp::TrigPreop
    )
}
