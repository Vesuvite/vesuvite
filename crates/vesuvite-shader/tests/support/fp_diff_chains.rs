//! Op chains the FP diff oracle compiles under `Exact` and `NvObservation`.
use super::*;

pub(super) fn chain_catalog() -> Vec<ChainSpec> {
    let (r0, r1, r2, r3, r4, r5) = (Src::Reg(0), Src::Reg(1), Src::Reg(2), Src::Reg(3), Src::Reg(4), Src::Reg(5));
    let (z, one, none) = (Src::Zero, Src::One, Src::NegOne);
    let (zero, single_r0, allowed) = (WaiverPolicy::Zero, WaiverPolicy::SingleSidedLegacyR0, WaiverPolicy::Allowed);
    let root = WaiverPolicy::RootInput;
    let mut c = Vec::new();
    let mut add = |name, steps, space, policy, has_legacy, key_caps_sweep, external_val| {
        c.push(ChainSpec { name, steps, space, policy, has_legacy, key_caps_sweep, external_val });
    };

    // Class 1: Single ops across all 16 FP ops.
    add("single_add", vec![s2(3, OpKind::Add { clamp: false }, r0, r1)], TupleSpace::Binary, allowed, false, true, false);
    add("single_sub", vec![s2(3, OpKind::Sub { clamp: false }, r0, r1)], TupleSpace::Binary, allowed, false, true, false);
    add("single_mul", vec![s2(3, OpKind::Mul { clamp: false }, r0, r1)], TupleSpace::Binary, allowed, false, true, false);
    add("single_mad", vec![s3(3, OpKind::Mad { clamp: false }, r0, r1, r2)], TupleSpace::Ternary, allowed, false, true, false);
    add("single_fma", vec![s3(3, OpKind::Fma { clamp: false }, r0, r1, r2)], TupleSpace::Ternary, allowed, false, true, false);
    add("single_legacy_mul", vec![s2(3, OpKind::LegacyMul { clamp: false }, r0, r1)], TupleSpace::Binary, allowed, true, true, true);
    add("single_legacy_mad", vec![s3(3, OpKind::LegacyMad { clamp: false }, r0, r1, r2)], TupleSpace::Ternary, allowed, true, true, false);
    add("single_fma_mix_f32", vec![s3(3, OpKind::FmaMixF32 { clamp: false }, r0, r1, r2)], TupleSpace::Ternary, zero, false, true, true);
    add("single_fma_mix_mixed", vec![s3(3, OpKind::FmaMixMixed { clamp: false }, r0, r1, r2)], TupleSpace::MixMixed, zero, false, false, false);
    add("single_dot2", vec![s3(3, OpKind::Dot2 { clamp: false }, r0, r1, r2)], TupleSpace::Dot2 { fixed_v3: 0 }, zero, false, true, true);
    add("single_min", vec![s2(3, OpKind::Min { clamp: false }, r0, r1)], TupleSpace::Binary, zero, false, false, false);
    add("single_max", vec![s2(3, OpKind::Max { clamp: false }, r0, r1)], TupleSpace::Binary, zero, false, false, false);
    add("single_med3", vec![s3(3, OpKind::Med3 { clamp: false }, r0, r1, r2)], TupleSpace::Ternary, zero, false, false, false);
    add("single_rcp", vec![s1(3, OpKind::Rcp, r0)], TupleSpace::Unary, root, false, false, false);
    add("single_rsq", vec![s1(3, OpKind::Rsq, r0)], TupleSpace::Unary, zero, false, false, false);
    add("single_sqrt", vec![s1(3, OpKind::Sqrt, r0)], TupleSpace::Unary, zero, false, true, false);
    add("single_clamp01_med3", vec![s3(3, OpKind::Med3 { clamp: false }, r0, z, one)], TupleSpace::Unary, zero, false, false, false);
    add("single_clamp01_vop3_min", vec![s2(3, OpKind::Min { clamp: true }, r0, r1)], TupleSpace::Binary, zero, false, false, false);

    // Class 2: Min / Max / Med3 -> Rcp and Rsq (!zsu zero-sign preservation; catches W22 Bug #3).
    add("min_to_rcp", vec![s2(4, OpKind::Min { clamp: false }, r0, r1), s1(3, OpKind::Rcp, r4)], TupleSpace::Binary, zero, false, true, true);
    add("max_to_rcp", vec![s2(4, OpKind::Max { clamp: false }, r0, r1), s1(3, OpKind::Rcp, r4)], TupleSpace::Binary, zero, false, false, false);
    add("med3_pos1_to_rcp", vec![s3(4, OpKind::Med3 { clamp: false }, r0, r1, one), s1(3, OpKind::Rcp, r4)], TupleSpace::Binary, zero, false, true, false);
    add("med3_neg1_to_rcp", vec![s3(4, OpKind::Med3 { clamp: false }, r0, r1, none), s1(3, OpKind::Rcp, r4)], TupleSpace::Binary, zero, false, false, false);
    add("min_to_rsq", vec![s2(4, OpKind::Min { clamp: false }, r0, r1), s1(3, OpKind::Rsq, r4)], TupleSpace::Binary, zero, false, false, false);
    add("med3_pos1_to_rsq", vec![s3(4, OpKind::Med3 { clamp: false }, r0, r1, one), s1(3, OpKind::Rsq, r4)], TupleSpace::Binary, zero, false, false, false);

    // Class 3: LegacyMul / LegacyMad -> Exp2 / Add / Rcp (single-sided Inf chains keep zero waivers on finite r0; bare chains use W23 finite-domain waiver).
    add("legacy_mul_to_exp2", vec![s2(4, OpKind::LegacyMul { clamp: false }, r0, r1), s1(3, OpKind::Exp2, r4)], TupleSpace::Binary, allowed, true, true, false);
    add("rsq_legacy_mul_to_exp2", vec![s1(4, OpKind::Rsq, r1), s2(4, OpKind::LegacyMul { clamp: false }, r0, r4), s1(3, OpKind::Exp2, r4)], TupleSpace::Binary, single_r0, true, true, true);
    add("log2_legacy_mul_to_exp2", vec![s1(4, OpKind::Log2, r1), s2(4, OpKind::LegacyMul { clamp: false }, r0, r4), s1(3, OpKind::Exp2, r4)], TupleSpace::Binary, single_r0, true, true, true);
    add("max0_legacy_mul_to_exp2", vec![s2(4, OpKind::Max { clamp: false }, r0, z), s2(5, OpKind::Max { clamp: false }, r1, z), s2(4, OpKind::LegacyMul { clamp: false }, r4, r5), s1(3, OpKind::Exp2, r4)], TupleSpace::Binary, allowed, true, false, false);
    add("legacy_mul_to_add", vec![s2(4, OpKind::LegacyMul { clamp: false }, r0, r1), s2(3, OpKind::Add { clamp: false }, r4, r2)], TupleSpace::Ternary, allowed, true, false, false);
    add("legacy_mul_to_rcp", vec![s2(4, OpKind::LegacyMul { clamp: false }, r0, r1), s1(3, OpKind::Rcp, r4)], TupleSpace::Binary, allowed, true, false, false);
    add("legacy_mad_to_exp2", vec![s3(4, OpKind::LegacyMad { clamp: false }, r0, r1, r2), s1(3, OpKind::Exp2, r4)], TupleSpace::Ternary, allowed, true, false, false);
    add("legacy_mad_to_rcp", vec![s3(4, OpKind::LegacyMad { clamp: false }, r0, r1, r2), s1(3, OpKind::Rcp, r4)], TupleSpace::Ternary, allowed, true, false, false);
    add("single_legacy_mul_clamp", vec![s2(3, OpKind::LegacyMul { clamp: true }, r0, r1)], TupleSpace::Binary, allowed, true, true, true);
    add("legacy_mul_clamp_to_exp2", vec![s2(4, OpKind::LegacyMul { clamp: true }, r0, r1), s1(3, OpKind::Exp2, r4)], TupleSpace::Binary, allowed, true, false, false);
    add("rcp_legacy_mul_clamp", vec![s1(4, OpKind::Rcp, r1), s2(3, OpKind::LegacyMul { clamp: true }, r0, r4)], TupleSpace::Binary, root, true, true, true);
    add("rcp_legacy_mul_clamp_to_exp2", vec![s1(4, OpKind::Rcp, r1), s2(4, OpKind::LegacyMul { clamp: true }, r0, r4), s1(3, OpKind::Exp2, r4)], TupleSpace::Binary, root, true, false, false);
    add("legacy_mad_clamp_neg1", vec![s3(3, OpKind::LegacyMad { clamp: true }, r0, r1, none)], TupleSpace::Binary, allowed, true, false, false);

    // Class 4: Mul / Mad / Fma chains.
    add("mul_to_rcp", vec![s2(4, OpKind::Mul { clamp: false }, r0, r1), s1(3, OpKind::Rcp, r4)], TupleSpace::Binary, allowed, false, false, false);
    add("mul_to_min", vec![s2(4, OpKind::Mul { clamp: false }, r0, r1), s2(3, OpKind::Min { clamp: false }, r4, r2)], TupleSpace::Ternary, allowed, false, false, false);
    add("mad_to_rsq", vec![s3(4, OpKind::Mad { clamp: false }, r0, r1, r2), s1(3, OpKind::Rsq, r4)], TupleSpace::Ternary, allowed, false, false, false);
    add("fma_to_sqrt", vec![s3(4, OpKind::Fma { clamp: false }, r0, r1, r2), s1(3, OpKind::Sqrt, r4)], TupleSpace::Ternary, allowed, false, false, false);
    add("fma_to_med3", vec![s3(4, OpKind::Fma { clamp: false }, r0, r1, r2), s3(3, OpKind::Med3 { clamp: false }, r4, z, one)], TupleSpace::Ternary, allowed, false, false, false);
    add("mul_clamp_to_add", vec![s2(4, OpKind::Mul { clamp: true }, r0, r1), s2(3, OpKind::Add { clamp: false }, r4, r2)], TupleSpace::Ternary, allowed, false, false, false);

    // Class 5: FmaMix and Dot2 chains (strictly zero input-subnormal waiver).
    add("fma_mix_to_rcp", vec![s3(4, OpKind::FmaMixF32 { clamp: false }, r0, r1, r2), s1(3, OpKind::Rcp, r4)], TupleSpace::Ternary, zero, false, false, false);
    add("fma_mix_clamp", vec![s3(3, OpKind::FmaMixF32 { clamp: true }, r0, r1, r2)], TupleSpace::Ternary, zero, false, false, false);
    add("fma_mix_to_add_neg1", vec![s3(4, OpKind::FmaMixF32 { clamp: false }, r0, r1, r2), s2(3, OpKind::Add { clamp: false }, r4, none)], TupleSpace::Ternary, zero, false, false, false);
    add("dot2_to_rcp", vec![s3(4, OpKind::Dot2 { clamp: false }, r0, r1, r2), s1(3, OpKind::Rcp, r4)], TupleSpace::Dot2 { fixed_v3: 0 }, zero, false, false, false);
    add("dot2_clamp", vec![s3(3, OpKind::Dot2 { clamp: true }, r0, r1, r2)], TupleSpace::Dot2 { fixed_v3: 0 }, zero, false, false, false);
    // Feeding -FLT_MIN into Add(Dot2(a, b, acc), -FLT_MIN) exposes any missing input-FTZ32 on Dot2's f32 acc.
    add("dot2_to_add_neg_fltmin", vec![s3(4, OpKind::Dot2 { clamp: false }, r0, r1, r2), s2(3, OpKind::Add { clamp: false }, r4, r3)], TupleSpace::Dot2 { fixed_v3: 0x8080_0000 }, zero, false, false, false);

    // Class 6: Clamp01 chains (VOP3 clamp=1 and Med3(x, 0, 1)).
    add("add_clamp_to_rcp", vec![s2(4, OpKind::Add { clamp: true }, r0, r1), s1(3, OpKind::Rcp, r4)], TupleSpace::Binary, allowed, false, true, true);
    add("mul_clamp_to_mul", vec![s2(4, OpKind::Mul { clamp: true }, r0, r1), s2(3, OpKind::Mul { clamp: false }, r4, r2)], TupleSpace::Ternary, allowed, false, false, false);
    add("med3_clamp_to_rcp", vec![s3(4, OpKind::Med3 { clamp: false }, r0, z, one), s1(3, OpKind::Rcp, r4)], TupleSpace::Unary, zero, false, false, false);
    add("med3_clamp_to_add", vec![s3(4, OpKind::Med3 { clamp: false }, r0, z, one), s2(3, OpKind::Add { clamp: false }, r4, r1)], TupleSpace::Binary, allowed, false, false, false);

    // Class 7: Add / Sub 2-op and 3-op chains.
    add("add_to_rcp", vec![s2(4, OpKind::Add { clamp: false }, r0, r1), s1(3, OpKind::Rcp, r4)], TupleSpace::Binary, allowed, false, false, false);
    add("sub_to_rsq", vec![s2(4, OpKind::Sub { clamp: false }, r0, r1), s1(3, OpKind::Rsq, r4)], TupleSpace::Binary, allowed, false, false, false);
    add("add_to_sqrt", vec![s2(4, OpKind::Add { clamp: false }, r0, r1), s1(3, OpKind::Sqrt, r4)], TupleSpace::Binary, allowed, false, false, false);
    add("sub_to_min", vec![s2(4, OpKind::Sub { clamp: false }, r0, r1), s2(3, OpKind::Min { clamp: false }, r4, r2)], TupleSpace::Ternary, allowed, false, false, false);
    add("add_to_mul_3op", vec![s2(4, OpKind::Add { clamp: false }, r0, r1), s2(3, OpKind::Mul { clamp: false }, r4, r2)], TupleSpace::Ternary, allowed, false, false, false);
    add("sub_to_med3_to_rcp_3op", vec![s2(4, OpKind::Sub { clamp: false }, r0, r1), s3(4, OpKind::Med3 { clamp: false }, r4, r2, one), s1(3, OpKind::Rcp, r4)], TupleSpace::Ternary, allowed, false, false, false);

    // Class 8: Rsq / Log2 with a provably non-negative argument (the only shape that drops their input flush).
    add("mul_clamp_to_rsq", vec![s2(4, OpKind::Mul { clamp: true }, r0, one), s1(3, OpKind::Rsq, r4)], TupleSpace::Unary, allowed, false, true, true);
    add("mul_clamp_to_sqrt", vec![s2(4, OpKind::Mul { clamp: true }, r0, one), s1(3, OpKind::Sqrt, r4)], TupleSpace::Unary, allowed, false, true, true);
    add("max0_to_sqrt", vec![s2(4, OpKind::Max { clamp: false }, r0, z), s1(3, OpKind::Sqrt, r4)], TupleSpace::Unary, allowed, false, true, true);
    add("max0_to_log2", vec![s2(4, OpKind::Max { clamp: false }, r0, z), s1(3, OpKind::Log2, r4)], TupleSpace::Unary, allowed, false, true, true);

    c
}
