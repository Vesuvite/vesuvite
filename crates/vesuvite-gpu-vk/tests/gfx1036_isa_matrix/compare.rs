use super::capture::{
    GUARD_WORDS, TOTAL_LANES, default_mask_for_kind, guard_slot_offset, lane_record_offset,
    value_kind_bytes,
};
use super::selector::FloatCompare;
use super::types::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MismatchRecord {
    pub field: String,
    pub lane: u16,
    pub component: u8,
    pub ref_bits: Option<u64>,
    pub actual_bits: Option<u64>,
    pub ulp_delta: Option<u32>,
    pub rule: PrecisionRule,
    pub reason: String,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct CompareResult {
    pub mismatches: Vec<MismatchRecord>,
    pub tolerated_nonzero_ulps: usize,
    pub max_tolerated_ulp: u32,
    /// Observations that differ from the reference but pass `FloatCompare::NvObservation`.
    pub nv_observation_accepts: usize,
}

fn ordered_f32_key(bits: u32) -> u32 {
    if bits >> 31 == 0 {
        bits ^ (1 << 31)
    } else {
        !bits
    }
}

fn ordered_f16_key(bits: u16) -> u16 {
    if bits >> 15 == 0 {
        bits ^ (1 << 15)
    } else {
        !bits
    }
}

fn bits(data: &Readback, obs: &Observation) -> Option<u64> {
    let start = obs.byte_offset as usize;
    let len = value_kind_bytes(obs.kind) as usize;
    let bytes = data
        .regions
        .get(&obs.region)?
        .get(start..start.checked_add(len)?)?;
    let mut raw = [0; 8];
    raw[..len].copy_from_slice(bytes);
    Some(u64::from_le_bytes(raw) & obs.mask)
}

fn normal_delta(kind: ValueKind, a: u64, b: u64) -> Option<u32> {
    match kind {
        ValueKind::Float32 => {
            let (a, b) = (a as u32, b as u32);
            (f32::from_bits(a).is_normal() && f32::from_bits(b).is_normal() && (a ^ b) >> 31 == 0)
                .then(|| ordered_f32_key(a).abs_diff(ordered_f32_key(b)))
        }
        ValueKind::Float16Lo | ValueKind::Float16Hi => {
            let shift = if kind == ValueKind::Float16Hi { 16 } else { 0 };
            let (a, b) = ((a >> shift) as u16, (b >> shift) as u16);
            let normal = |x: u16| !matches!(x & 0x7c00, 0 | 0x7c00);
            (normal(a) && normal(b) && (a ^ b) >> 15 == 0)
                .then(|| u32::from(ordered_f16_key(a).abs_diff(ordered_f16_key(b))))
        }
        _ => None,
    }
}

fn allows_equivalent_nan(key: &CellKey, obs: &Observation) -> bool {
    if obs.mask != default_mask_for_kind(obs.kind) {
        return false;
    }
    if !matches!(
        key.encoding,
        CensusEncoding::Vop1
            | CensusEncoding::Vop2
            | CensusEncoding::Vop3
            | CensusEncoding::Vop3p
            | CensusEncoding::Vintrp
    ) {
        return false;
    }
    match obs.kind {
        ValueKind::Float32 => matches!(
            key.name.as_str(),
            "v_add_f32"
                | "v_sub_f32"
                | "v_subrev_f32"
                | "v_mul_f32"
                | "v_mul_legacy_f32"
                | "v_fma_f32"
                | "v_fmac_f32"
                | "v_mad_f32"
                | "v_madak_f32"
                | "v_madmk_f32"
                | "v_mad_legacy_f32"
                | "v_mac_f32"
                | "v_mac_legacy_f32"
                | "v_fmaak_f32"
                | "v_fmamk_f32"
                | "v_fma_mix_f32"
                | "v_min_f32"
                | "v_max_f32"
                | "v_min3_f32"
                | "v_max3_f32"
                | "v_med3_f32"
                | "v_rcp_f32"
                | "v_rsq_f32"
                | "v_exp_f32"
                | "v_floor_f32"
                | "v_ceil_f32"
                | "v_trunc_f32"
                | "v_rndne_f32"
                | "v_fract_f32"
                | "v_cvt_f32_f16"
                | "v_div_scale_f32"
                | "v_div_fmas_f32"
                | "v_div_fixup_f32"
                | "v_ldexp_f32"
                | "v_frexp_mant_f32"
                | "v_interp_p1_f32"
                | "v_interp_p2_f32"
                | "v_interp_mov_f32"
        ),
        ValueKind::Float64 => matches!(
            key.name.as_str(),
            "v_add_f64"
                | "v_mul_f64"
                | "v_fma_f64"
                | "v_min_f64"
                | "v_max_f64"
                | "v_rcp_f64"
                | "v_rsq_f64"
                | "v_sqrt_f64"
                | "v_cvt_f64_f32"
                | "v_div_scale_f64"
                | "v_div_fmas_f64"
                | "v_div_fixup_f64"
                | "v_ldexp_f64"
                | "v_frexp_mant_f64"
                | "v_trig_preop_f64"
        ),
        _ => false,
    }
}

fn equivalent_nan(key: &CellKey, obs: &Observation, a: u64, b: u64) -> bool {
    if !allows_equivalent_nan(key, obs) {
        return false;
    }
    match obs.kind {
        ValueKind::Float32 => {
            f32::from_bits(a as u32).is_nan() && f32::from_bits(b as u32).is_nan()
        }
        ValueKind::Float64 => f64::from_bits(a).is_nan() && f64::from_bits(b).is_nan(),
        _ => false,
    }
}

fn effective_rule(key: &CellKey, obs: &Observation) -> PrecisionRule {
    use PrecisionRule::*;
    if obs.mask != default_mask_for_kind(obs.kind)
        || !matches!(
            obs.kind,
            ValueKind::Float32 | ValueKind::Float16Lo | ValueKind::Float16Hi
        )
    {
        return ExactBits;
    }
    match obs.precision {
        FilteredLinearMimg3Ulp
            if key.encoding == CensusEncoding::Mimg
                && key.name.starts_with("image_sample")
                && !key.name.contains("_c_") =>
        {
            obs.precision
        }
        rule if rule == PrecisionRule::for_transcendental(&key.name) => rule,
        _ => ExactBits,
    }
}

fn expected_case_tag(case: &Case) -> u32 {
    if case.id.cell == CellId(u16::MAX)
        && let Some(tag) = case.resources.root_args.iter().find_map(|arg| match arg {
            RootArg::Constants {
                slot: RootSlot(0),
                words,
            } => words.first().copied(),
            _ => None,
        })
    {
        return tag;
    }
    u32::from(case.id.cell.0)
}

pub fn verify_capture_frame(case: &Case, readback: &Readback) -> Vec<MismatchRecord> {
    let mut mismatches = Vec::new();
    let active_lanes = case.launch.threads[0];
    if active_lanes == 0 || active_lanes > u32::from(TOTAL_LANES) {
        mismatches.push(MismatchRecord {
            field: "frame.threads".into(),
            lane: 0,
            component: 0,
            ref_bits: None,
            actual_bits: Some(u64::from(active_lanes)),
            ulp_delta: None,
            rule: PrecisionRule::ExactBits,
            reason: format!("invalid active lane count {active_lanes}"),
        });
        return mismatches;
    }
    let Some(bytes) = readback.regions.get(&RegionName::Output) else {
        mismatches.push(MismatchRecord {
            field: "frame.output".into(),
            lane: 0,
            component: 0,
            ref_bits: None,
            actual_bits: None,
            ulp_delta: None,
            rule: PrecisionRule::ExactBits,
            reason: "missing Output readback region".into(),
        });
        return mismatches;
    };
    let expected_tag = expected_case_tag(case);
    let read_word = |byte_off: u32| -> Option<u32> {
        let start = byte_off as usize;
        let slice = bytes.get(start..start.checked_add(4)?)?;
        Some(u32::from_le_bytes(slice.try_into().unwrap()))
    };
    for lane in 0..active_lanes {
        let lane_u16 = lane as u16;
        let checks = [
            ("frame.case_tag", 0u8, CASE_TAG_OFFSET, expected_tag),
            ("frame.local_id", 0u8, LOCAL_ID_OFFSET, lane),
            (
                "frame.completion",
                0u8,
                COMPLETION_OFFSET,
                COMPLETION_SENTINEL,
            ),
            ("frame.poison", 0u8, POISON_OFFSET, POISON_SENTINEL),
            ("frame.guard", 0u8, guard_slot_offset(0), GUARD_WORDS[0]),
            ("frame.guard", 1u8, guard_slot_offset(1), GUARD_WORDS[1]),
            ("frame.guard", 2u8, guard_slot_offset(2), GUARD_WORDS[2]),
            ("frame.guard", 3u8, guard_slot_offset(3), GUARD_WORDS[3]),
        ];
        for (field, component, offset, expected) in checks {
            let byte_off = lane_record_offset(lane_u16, offset);
            match read_word(byte_off) {
                Some(actual) if actual == expected => {}
                Some(actual) => mismatches.push(MismatchRecord {
                    field: field.into(),
                    lane: lane_u16,
                    component,
                    ref_bits: Some(u64::from(expected)),
                    actual_bits: Some(u64::from(actual)),
                    ulp_delta: None,
                    rule: PrecisionRule::ExactBits,
                    reason: format!(
                        "capture frame {field} expected {expected:#010x}, got {actual:#010x}"
                    ),
                }),
                None => mismatches.push(MismatchRecord {
                    field: field.into(),
                    lane: lane_u16,
                    component,
                    ref_bits: Some(u64::from(expected)),
                    actual_bits: None,
                    ulp_delta: None,
                    rule: PrecisionRule::ExactBits,
                    reason: format!("short Output region at byte {byte_off} for {field}"),
                }),
            }
        }
    }
    mismatches
}

/// The raw-silicon run that yields `NvObservation`'s denormal alternative: the same case with FP32 input denormals preserved while keeping the guest's output flush (`RSRC1.FLOAT_MODE` bit 4 = 1, e.g. `0xc0 -> 0xd0`).
pub fn denorm_preserved_case(case: &Case) -> Case {
    let mut alt = case.clone();
    alt.launch.float_mode |= 0x10;
    alt
}

/// Same `0xd0` (FP32 preserve-in, flush-out; FP16/64 preserve) alternative for Vulkan peer runs on raw-unsupported ISA cells (`s_denorm_mode 0b1101` = `0xBFA5_000D`), rebuilding the container from the patched code.
pub fn denorm_preserved_vk_case(case: &Case) -> Result<Case, Failure> {
    let mut alt = denorm_preserved_case(case);
    alt.code.insert(0, 0xBFA5_000D);
    alt.container = super::container_abi::wrap_compute(&alt.code, &alt.launch, &alt.resources)?;
    Ok(alt)
}

/// Non-legacy basic f32 arithmetic ops whose input FTZ `NvObservation` intentionally omits (§3.1 rule 1); ops that preserve input FTZ (`rcp`/`rsq`/`sqrt`/`log`/`sin`/`floor`/`ceil`/`fract`/`ldexp`/`legacy`/`frexp`/`class`/`cmp`/`cvt`) stay exact against the guest run (F453/F455).
pub fn relaxed_input_f32_alu(key: &CellKey) -> bool {
    matches!(
        key.name.as_str(),
        "v_add_f32"
            | "v_sub_f32"
            | "v_subrev_f32"
            | "v_mul_f32"
            | "v_fma_f32"
            | "v_fmac_f32"
            | "v_fmaak_f32"
            | "v_fmamk_f32"
            | "v_mad_f32"
            | "v_mac_f32"
            | "v_madak_f32"
            | "v_madmk_f32"
            | "v_min_f32"
            | "v_max_f32"
            | "v_min3_f32"
            | "v_max3_f32"
            | "v_med3_f32"
            | "v_interp_mov_f32"
            | "v_interp_p1_f32"
            | "v_interp_p2_f32"
            | "v_fma_mix_f32"
            | "v_dot2_f32_f16"
            | "v_dot2c_f32_f16"
    )
}

/// Single-instruction float ALU cells; transport (`_b32` moves, selects, lane ops) keeps every bit under every contract.
fn float_alu(key: &CellKey) -> bool {
    matches!(
        key.encoding,
        CensusEncoding::Vop1
            | CensusEncoding::Vop2
            | CensusEncoding::Vop3
            | CensusEncoding::Vop3p
            | CensusEncoding::Vintrp
    ) && float_result(&key.name)
}

/// Whether the cell's destination is a float: `v_cvt_<dst>_<src>` by its destination, never compares, class or frexp exponents (F441: `v_cvt_i32_f32` writes an integer whose `-1` looks like a NaN).
fn float_result(name: &str) -> bool {
    if name.starts_with("v_cmp") || name.contains("class") || name.starts_with("v_frexp_exp") {
        return false;
    }
    match name.strip_prefix("v_cvt_") {
        Some(rest) => rest.starts_with("f32") || rest.starts_with("f16"),
        None => name.contains("_f32") || name.contains("_f16"),
    }
}

/// NV under `NvObservation` emits its canonical NaN where the guest keeps a payload.
fn nv_canonical_nan(policy: FloatCompare, key: &CellKey, obs: &Observation, expected: u64, got: u64) -> bool {
    if obs.mask != default_mask_for_kind(obs.kind) || !float_alu(key) {
        return false;
    }
    match obs.kind {
        ValueKind::Float32 => policy.accepts_nan32(expected as u32, got as u32),
        ValueKind::Float16Lo => policy.accepts_nan16(expected as u16, got as u16),
        ValueKind::Float16Hi => policy.accepts_nan16((expected >> 16) as u16, (got >> 16) as u16),
        _ => false,
    }
}

/// Native f32 arithmetic without input FTZ, flushed on output/store: `got` must equal the FP32 preserve-in / flush-out (`0xd0`) silicon result bit-for-bit, and only for ops in [`relaxed_input_f32_alu`] (F455).
fn nv_observation_denorm(policy: FloatCompare, key: &CellKey, obs: &Observation, denorm_preserved: Option<u64>, got: u64) -> bool {
    policy == FloatCompare::NvObservation
        && obs.kind == ValueKind::Float32
        && obs.mask == default_mask_for_kind(obs.kind)
        && float_alu(key)
        && relaxed_input_f32_alu(key)
        && denorm_preserved.is_some_and(|alt| alt == got)
}

pub fn compare_readbacks(case: &Case, reference: &Readback, actual: &Readback) -> CompareResult {
    compare_readbacks_with(FloatCompare::Strict, case, reference, None, actual)
}

/// `denorm_preserved` is the raw run of `denorm_preserved_case(case)`; only `FloatCompare::NvObservation` reads it.
pub fn compare_readbacks_with(
    policy: FloatCompare,
    case: &Case,
    reference: &Readback,
    denorm_preserved: Option<&Readback>,
    actual: &Readback,
) -> CompareResult {
    let mut result = compare_observations_with(policy, &case.key, &case.observations, reference, denorm_preserved, actual);
    let frames = [("ref", Some(reference)), ("denorm_preserved", denorm_preserved), ("actual", Some(actual))];
    for (tag, rb) in frames {
        for mut m in rb.map(|rb| verify_capture_frame(case, rb)).unwrap_or_default() {
            m.field = format!("{tag}.{}", m.field);
            result.mismatches.push(m);
        }
    }
    result
}

pub fn compare_observations(
    key: &CellKey,
    observations: &[Observation],
    reference: &Readback,
    actual: &Readback,
) -> CompareResult {
    compare_observations_with(FloatCompare::Strict, key, observations, reference, None, actual)
}

pub fn compare_observations_with(
    policy: FloatCompare,
    key: &CellKey,
    observations: &[Observation],
    reference: &Readback,
    denorm_preserved: Option<&Readback>,
    actual: &Readback,
) -> CompareResult {
    use PrecisionRule::*;
    let mut result = CompareResult::default();
    if observations.is_empty() {
        result.mismatches.push(MismatchRecord {
            field: "observations".into(),
            lane: 0,
            component: 0,
            ref_bits: None,
            actual_bits: None,
            ulp_delta: None,
            rule: ExactBits,
            reason: "no observations".into(),
        });
    }
    for obs in observations {
        let (ref_bits, actual_bits) = (bits(reference, obs), bits(actual, obs));
        let rule = effective_rule(key, obs);
        let limit = match rule {
            ExactBits => 0,
            TranscendentalRcpRsq1Ulp => 1,
            TranscendentalLogExp2Ulp => 2,
            TranscendentalSinCos3Ulp
                if obs.kind == ValueKind::Float32
                    && matches!(key.name.as_str(), "v_sin_f32" | "v_cos_f32") =>
            {
                6
            }
            TranscendentalSinCos3Ulp | FilteredLinearMimg3Ulp => 3,
        };
        let mut ulp_delta = None;
        let reason = match (ref_bits, actual_bits) {
            (None, _) | (_, None) => format!(
                "missing or short {:?} at byte {} (reference present={}, actual present={})",
                obs.region,
                obs.byte_offset,
                ref_bits.is_some(),
                actual_bits.is_some()
            ),
            _ if obs.mask == 0 => "empty observation mask".into(),
            (Some(a), Some(b)) if a == b || equivalent_nan(key, obs, a, b) => continue,
            (Some(a), Some(b))
                if nv_canonical_nan(policy, key, obs, a, b)
                    || nv_observation_denorm(policy, key, obs, denorm_preserved.and_then(|rb| bits(rb, obs)), b) =>
            {
                result.nv_observation_accepts += 1;
                continue;
            }
            _ if limit == 0 => {
                if key.name.starts_with("image_gather4") && obs.precision == FilteredLinearMimg3Ulp
                {
                    "FilteredLinearMimg3Ulp forbidden on image_gather4*".into()
                } else {
                    "exact bits differ".into()
                }
            }
            (Some(a), Some(b)) => {
                ulp_delta = normal_delta(obs.kind, a, b);
                match ulp_delta {
                    Some(n) if n <= limit => {
                        result.tolerated_nonzero_ulps += 1;
                        result.max_tolerated_ulp = result.max_tolerated_ulp.max(n);
                        continue;
                    }
                    Some(n) => format!("{n} ULP exceeds {limit}"),
                    None => "exact bits required outside same-sign normal domain".into(),
                }
            }
        };
        result.mismatches.push(MismatchRecord {
            field: obs.id.clone(),
            lane: obs.lane,
            component: obs.component,
            ref_bits,
            actual_bits,
            ulp_delta,
            rule,
            reason,
        });
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use PrecisionRule::*;

    fn run(name: &str, precision: PrecisionRule, kind: ValueKind, a: u32, b: u32) -> CompareResult {
        let key = CellKey {
            encoding: if name.starts_with("image_") {
                CensusEncoding::Mimg
            } else {
                CensusEncoding::Vop1
            },
            name: name.into(),
            modifiers: vec![],
        };
        let obs = Observation {
            id: "result".into(),
            lane: 41,
            component: 2,
            region: RegionName::Output,
            byte_offset: 4,
            mask: default_mask_for_kind(kind),
            kind,
            precision,
        };
        let data = |x: u32| Readback {
            regions: [(
                RegionName::Output,
                [0, x].into_iter().flat_map(u32::to_le_bytes).collect(),
            )]
            .into(),
            ..Default::default()
        };
        compare_observations(&key, &[obs], &data(a), &data(b))
    }

    fn run64(name: &str, precision: PrecisionRule, a: u64, b: u64) -> CompareResult {
        let key = CellKey {
            encoding: CensusEncoding::Vop3,
            name: name.into(),
            modifiers: vec![],
        };
        let obs = Observation {
            id: "result".into(),
            lane: 41,
            component: 0,
            region: RegionName::Output,
            byte_offset: 8,
            mask: default_mask_for_kind(ValueKind::Float64),
            kind: ValueKind::Float64,
            precision,
        };
        let data = |x: u64| Readback {
            regions: [(
                RegionName::Output,
                [0u64, x].into_iter().flat_map(u64::to_le_bytes).collect(),
            )]
            .into(),
            ..Default::default()
        };
        compare_observations(&key, &[obs], &data(a), &data(b))
    }

    #[test]
    fn special_values_keep_every_bit() {
        for (a, b) in [
            (0, 0x8000_0000),
            (0x7fc0_0000, 0x3f80_0000),
            (0x7fc0_0000, 0x7f80_0000),
            (1, 2),
            (0, 1),
            (0x007f_ffff, 0x0080_0000),
            (0x7f80_0000, 0x7f7f_ffff),
            (0x3f80_0000, 0xbf80_0000),
        ] {
            for (name, rule) in [
                ("v_add_f32", ExactBits),
                ("v_rcp_f32", ExactBits),
                ("v_rcp_f32", TranscendentalRcpRsq1Ulp),
            ] {
                let r = run(name, rule, ValueKind::Float32, a, b);
                assert_eq!(r.mismatches.len(), 1, "{name} {rule:?} {a:#x} vs {b:#x}");
                assert_eq!(r.mismatches[0].ulp_delta, None);
            }
        }
        for (a, b) in [
            (0x7fc0_1234, 0x7fc0_1235),
            (0xffc0_1234, 0x7fc0_1234),
            (0x7f80_0001, 0x7fc0_0001),
        ] {
            for (name, rule) in [
                ("v_add_f32", ExactBits),
                ("v_rcp_f32", ExactBits),
                ("v_rcp_f32", TranscendentalRcpRsq1Ulp),
            ] {
                let r = run(name, rule, ValueKind::Float32, a, b);
                assert!(
                    r.mismatches.is_empty(),
                    "{name} {rule:?} {a:#x} vs {b:#x}: {:?}",
                    r.mismatches
                );
                assert_eq!(r.tolerated_nonzero_ulps, 0);
            }
            for exact_op in [
                "v_cubesc_f32",
                "v_cubetc_f32",
                "v_sin_f32",
                "v_cos_f32",
                "v_log_f32",
                "v_sqrt_f32",
                "v_cvt_f32_f64",
                "v_rcp_iflag_f32",
                "image_sample_l",
            ] {
                let rule = if exact_op.starts_with("image_") {
                    FilteredLinearMimg3Ulp
                } else if matches!(exact_op, "v_sin_f32" | "v_cos_f32") {
                    TranscendentalSinCos3Ulp
                } else if exact_op == "v_log_f32" {
                    TranscendentalLogExp2Ulp
                } else if matches!(exact_op, "v_rcp_iflag_f32" | "v_sqrt_f32") {
                    TranscendentalRcpRsq1Ulp
                } else {
                    ExactBits
                };
                let r = run(exact_op, rule, ValueKind::Float32, a, b);
                assert_eq!(r.mismatches.len(), 1, "{exact_op} {a:#x} vs {b:#x}");
            }
            for trig in ["v_sin_f32", "v_cos_f32"] {
                let r = run(
                    trig,
                    TranscendentalSinCos3Ulp,
                    ValueKind::Float32,
                    0xffc0_0000,
                    0x7fc0_0000,
                );
                assert_eq!(r.mismatches.len(), 1, "{trig} must keep exact -qNaN sign");
            }
        }
        for (a, b) in [
            (0x7ff8_0000_0000_0001u64, 0xfff8_0000_0000_0002u64),
            (0x7ff0_0000_0000_0001u64, 0x7ff8_0000_0000_0000u64),
        ] {
            let r = run64("v_add_f64", ExactBits, a, b);
            assert!(r.mismatches.is_empty(), "v_add_f64 {a:#x} vs {b:#x}");
        }
        for (a, b) in [
            (0u64, 0x8000_0000_0000_0000u64),
            (0x7ff8_0000_0000_0000u64, 0x3ff0_0000_0000_0000u64),
            (0x7ff8_0000_0000_0000u64, 0x7ff0_0000_0000_0000u64),
            (0u64, 1u64),
            (0x7ff0_0000_0000_0000u64, 0x7fef_ffff_ffff_ffffu64),
        ] {
            let r = run64("v_add_f64", ExactBits, a, b);
            assert_eq!(r.mismatches.len(), 1, "v_add_f64 {a:#x} vs {b:#x}");
        }
        for (kind, a, b) in [
            (ValueKind::Float16Lo, 0x0000_7e00, 0x0000_7e01),
            (ValueKind::Float16Lo, 0x0000_7e00, 0x0000_fe00),
            (ValueKind::Float16Hi, 0x7e00_0000, 0x7e01_0000),
            (ValueKind::Float16Hi, 0x7e00_0000, 0xfe00_0000),
        ] {
            for rule in [ExactBits, TranscendentalRcpRsq1Ulp] {
                let r = run("v_rcp_f16", rule, kind, a, b);
                assert_eq!(r.mismatches.len(), 1, "{kind:?} {rule:?} {a:#x} vs {b:#x}");
            }
        }
        let partial_key = CellKey {
            encoding: CensusEncoding::Vop2,
            name: "v_add_f32".into(),
            modifiers: vec![],
        };
        let partial_obs = Observation {
            id: "result".into(),
            lane: 0,
            component: 0,
            region: RegionName::Output,
            byte_offset: 0,
            mask: 0x7fff_ffff,
            kind: ValueKind::Float32,
            precision: ExactBits,
        };
        let rb = |x: u32| Readback {
            regions: [(RegionName::Output, x.to_le_bytes().to_vec())].into(),
            ..Default::default()
        };
        assert_eq!(
            compare_observations(&partial_key, &[partial_obs], &rb(0x7fc0_0001), &rb(0x7fc0_0002))
                .mismatches
                .len(),
            1
        );
        let r = run(
            "v_sqrt_f16",
            TranscendentalRcpRsq1Ulp,
            ValueKind::Float16Lo,
            0x3c00,
            0x3c01,
        );
        assert_eq!(r.mismatches[0].rule, ExactBits);
    }

    #[test]
    fn only_normal_results_within_each_bound_pass() {
        for (name, rule, limit) in [
            ("v_rcp_f32", TranscendentalRcpRsq1Ulp, 1),
            ("v_rcp_iflag_f32", TranscendentalRcpRsq1Ulp, 1),
            ("v_sqrt_f32", TranscendentalRcpRsq1Ulp, 1),
            ("v_log_f32", TranscendentalLogExp2Ulp, 2),
            ("v_sin_f32", TranscendentalSinCos3Ulp, 6),
            ("v_cos_f32", TranscendentalSinCos3Ulp, 6),
            ("image_sample_l", FilteredLinearMimg3Ulp, 3),
        ] {
            for x in [0x3f80_0000, 0xbf80_0000] {
                let r = run(name, rule, ValueKind::Float32, x, x + limit);
                assert!(r.mismatches.is_empty(), "{name} at {limit} ULP");
                assert_eq!((r.tolerated_nonzero_ulps, r.max_tolerated_ulp), (1, limit));
                assert_eq!(
                    run(name, rule, ValueKind::Float32, x, x + limit + 1).mismatches[0].ulp_delta,
                    Some(limit + 1)
                );
            }
        }
        for name in ["v_sin_f16", "v_cos_f16"] {
            for (kind, base, step) in [
                (ValueKind::Float16Lo, 0x0000_3c00u32, 1u32),
                (ValueKind::Float16Hi, 0xbc00_0000u32, 1u32 << 16),
            ] {
                let r = run(name, TranscendentalSinCos3Ulp, kind, base, base + 3 * step);
                assert!(r.mismatches.is_empty(), "{name} {kind:?} at 3 ULP");
                assert_eq!((r.tolerated_nonzero_ulps, r.max_tolerated_ulp), (1, 3));
                assert_eq!(
                    run(name, TranscendentalSinCos3Ulp, kind, base, base + 4 * step).mismatches[0]
                        .ulp_delta,
                    Some(4)
                );
            }
        }
        let r = run(
            "v_rsq_f16",
            TranscendentalRcpRsq1Ulp,
            ValueKind::Float16Hi,
            0xbc00_0000,
            0xbc01_0000,
        );
        assert_eq!(r.tolerated_nonzero_ulps, 1);
        assert_eq!(
            run(
                "v_rsq_f16",
                TranscendentalRcpRsq1Ulp,
                ValueKind::Float16Lo,
                1,
                2
            )
            .mismatches
            .len(),
            1
        );
    }

    #[test]
    fn preserved_half_and_missing_or_short_regions_fail_independently() {
        let key = CellKey {
            encoding: CensusEncoding::Vop1,
            name: "v_rcp_f16".into(),
            modifiers: vec![],
        };
        let mut obs =
            crate::capture::observe_vgpr(0, "half", ValueKind::Float16Lo, TranscendentalRcpRsq1Ulp);
        obs.retain(|o| o.lane == 0);
        let data = |x: u32| {
            let mut bytes = vec![0; VGPR_OFFSET as usize];
            bytes.extend(x.to_le_bytes());
            Readback {
                regions: [(RegionName::Output, bytes)].into(),
                ..Default::default()
            }
        };
        let a = data(0xaaaa_3c00);
        let mut b = data(0xaaab_3c01);
        let r = compare_observations(&key, &obs, &a, &b);
        assert_eq!(r.tolerated_nonzero_ulps, 1);
        assert_eq!(r.mismatches.len(), 1);
        assert_eq!(r.mismatches[0].field, "half.preserved_half");
        b.regions.get_mut(&RegionName::Output).unwrap().pop();
        assert_eq!(compare_observations(&key, &obs, &a, &b).mismatches.len(), 2);
        assert_eq!(
            compare_observations(&key, &obs, &Readback::default(), &a)
                .mismatches
                .len(),
            2
        );
    }

    fn synthetic_case(
        cell: CellId,
        name: &str,
        variant: VariantId,
        threads: u32,
        observations: Vec<Observation>,
    ) -> Case {
        Case {
            id: CaseId {
                cell,
                guest: Wave::W64,
                variant,
            },
            key: CellKey {
                encoding: if name.starts_with("image_") {
                    CensusEncoding::Mimg
                } else {
                    CensusEncoding::Vop1
                },
                name: name.into(),
                modifiers: vec![],
            },
            code: vec![],
            target_pc: 0,
            container: vec![],
            launch: Launch {
                guest_wave: Wave::W64,
                threads: [threads, 1, 1],
                groups: [1, 1, 1],
                vgpr_count: 16,
                sgpr_count: 16,
                lds_bytes: 0,
                user_sgpr_count: 8,
                float_mode: RAW_FLOAT_MODE,
                dx10_clamp: RAW_DX10_CLAMP,
                ieee_mode: RAW_IEEE_MODE,
            },
            resources: ResourcePlan::default(),
            observations,
            representative: Representative::default(),
            coverage_kind: "exact".into(),
        }
    }

    fn completed_frame(cell: CellId, active_lanes: u32, lane0_vgpr0: u32) -> Readback {
        let mut bytes = crate::capture::init_output_buffer(u32::from(TOTAL_LANES));
        for lane in 0..active_lanes {
            let write = |buf: &mut [u8], field_off: u32, val: u32| {
                let at = lane_record_offset(lane as u16, field_off) as usize;
                buf[at..at + 4].copy_from_slice(&val.to_le_bytes());
            };
            write(&mut bytes, CASE_TAG_OFFSET, u32::from(cell.0));
            write(&mut bytes, LOCAL_ID_OFFSET, lane);
            write(&mut bytes, COMPLETION_OFFSET, COMPLETION_SENTINEL);
            write(&mut bytes, VGPR_OFFSET, lane0_vgpr0);
        }
        Readback {
            regions: [(RegionName::Output, bytes)].into(),
            ..Default::default()
        }
    }

    #[test]
    fn image_gather4_rejects_ulp_tolerance_while_linear_image_sample_allows_1_ulp() {
        let cell = CellId(77);
        let obs = vec![Observation {
            id: "image.result".into(),
            region: RegionName::Output,
            byte_offset: VGPR_OFFSET,
            lane: 0,
            component: 0,
            kind: ValueKind::Float32,
            precision: FilteredLinearMimg3Ulp,
            mask: default_mask_for_kind(ValueKind::Float32),
        }];
        let a = completed_frame(cell, 64, 0x3f80_0000);
        let b = completed_frame(cell, 64, 0x3f80_0001);
        for gather in [
            "image_gather4_l",
            "image_gather4_l_o",
            "image_gather4_lz",
            "image_gather4_lz_o",
        ] {
            let case = synthetic_case(cell, gather, VariantId::Directed, 64, obs.clone());
            let r = compare_readbacks(&case, &a, &b);
            assert_eq!(r.mismatches.len(), 1, "{gather}");
            assert_eq!(r.mismatches[0].rule, ExactBits);
            assert_eq!(r.mismatches[0].ulp_delta, None);
            assert!(r.mismatches[0].reason.contains("image_gather4"));
            assert_eq!(r.tolerated_nonzero_ulps, 0);
        }
        for sample in ["image_sample", "image_sample_l"] {
            let case = synthetic_case(cell, sample, VariantId::Directed, 64, obs.clone());
            let r = compare_readbacks(&case, &a, &b);
            assert!(r.mismatches.is_empty(), "{sample}: {:?}", r.mismatches);
            assert_eq!((r.tolerated_nonzero_ulps, r.max_tolerated_ulp), (1, 1));
        }
        let cmp_case = synthetic_case(cell, "image_sample_c_lz", VariantId::Directed, 64, obs);
        let r = compare_readbacks(&cmp_case, &a, &b);
        assert_eq!(r.mismatches.len(), 1);
        assert_eq!(r.mismatches[0].rule, ExactBits);
    }

    const NV: FloatCompare = FloatCompare::NvObservation;
    const STRICT: FloatCompare = FloatCompare::Strict;

    fn word_rb(x: u32) -> Readback {
        Readback {
            regions: [(RegionName::Output, [0, x].into_iter().flat_map(u32::to_le_bytes).collect())].into(),
            ..Default::default()
        }
    }

    /// One observation of `name` on lane 0: `expected` is the guest reference, `alt` the denorm-preserving raw run.
    fn judge(policy: FloatCompare, name: &str, kind: ValueKind, expected: u32, alt: Option<u32>, got: u32) -> CompareResult {
        let key = CellKey { encoding: CensusEncoding::Vop3, name: name.into(), modifiers: vec![] };
        let obs = Observation {
            id: "result".into(),
            lane: 0,
            component: 0,
            region: RegionName::Output,
            byte_offset: 4,
            mask: default_mask_for_kind(kind),
            kind,
            precision: ExactBits,
        };
        let alt = alt.map(word_rb);
        compare_observations_with(policy, &key, &[obs], &word_rb(expected), alt.as_ref(), &word_rb(got))
    }

    fn passes(policy: FloatCompare, name: &str, kind: ValueKind, expected: u32, alt: Option<u32>, got: u32) -> bool {
        let r = judge(policy, name, kind, expected, alt, got);
        assert_eq!(r.nv_observation_accepts, usize::from(r.mismatches.is_empty() && expected != got && !equivalent_nan_any(name, kind, expected, got)));
        r.mismatches.is_empty()
    }

    fn equivalent_nan_any(name: &str, kind: ValueKind, a: u32, b: u32) -> bool {
        let key = CellKey { encoding: CensusEncoding::Vop3, name: name.into(), modifiers: vec![] };
        let obs = Observation { id: String::new(), lane: 0, component: 0, region: RegionName::Output, byte_offset: 4, mask: default_mask_for_kind(kind), kind, precision: ExactBits };
        equivalent_nan(&key, &obs, u64::from(a), u64::from(b))
    }

    #[test]
    fn float_compare_relaxes_only_nv_under_nv_observation() {
        use vesuvite_shader::FloatContract::{Exact, NvObservation};
        let amd = 0x1002;
        assert_eq!(FloatCompare::for_run(crate::selector::VENDOR_NVIDIA, NvObservation), NV);
        assert_eq!(FloatCompare::for_run(crate::selector::VENDOR_NVIDIA, Exact), STRICT);
        assert_eq!(FloatCompare::for_run(amd, NvObservation), STRICT);
        assert_eq!(FloatCompare::for_run(amd, Exact), STRICT);
    }

    #[test]
    fn nv_observation_accepts_the_canonical_nan_only_on_nan_payload_rows() {
        use crate::selector::{NV_CANONICAL_NAN16, NV_CANONICAL_NAN32};
        let f32k = ValueKind::Float32;
        for (name, payload) in [("v_sqrt_f32", 0x7fc0_1234), ("v_sin_f32", 0xffc0_0000), ("v_log_f32", 0xffc0_0001)] {
            assert!(!passes(STRICT, name, f32k, payload, None, NV_CANONICAL_NAN32), "{name}");
            assert!(passes(NV, name, f32k, payload, None, NV_CANONICAL_NAN32), "{name}");
            assert!(!passes(NV, name, f32k, payload, None, 0x7fc0_0000), "{name}: only NV's canonical NaN, not any NaN");
            assert!(!passes(NV, name, f32k, 0x3f80_0000, None, NV_CANONICAL_NAN32), "{name}: a non-NaN row never takes a NaN");
        }
        assert!(!passes(NV, "v_mov_b32", f32k, 0x7fc0_1234, None, NV_CANONICAL_NAN32), "transport keeps the payload");
        for int_dst in ["v_cvt_i32_f32", "v_cvt_u32_f32", "v_cvt_flr_i32_f32", "v_frexp_exp_i32_f32", "v_cmp_class_f32"] {
            assert!(!passes(NV, int_dst, f32k, 0xffff_ffff, None, NV_CANONICAL_NAN32), "{int_dst}: an integer result keeps its bits (F441)");
        }
        assert!(passes(NV, "v_cvt_f32_f16", f32k, 0x7fc0_1234, None, NV_CANONICAL_NAN32), "a float-destination cvt is a NaN-payload row");
        assert!(!passes(NV, "v_mul_legacy_f32", f32k, 0, None, NV_CANONICAL_NAN32), "0*NaN = +0 stays");
        assert!(!passes(STRICT, "v_cvt_f16_f32", ValueKind::Float16Lo, 0x7e01, None, u32::from(NV_CANONICAL_NAN16)));
        assert!(passes(NV, "v_cvt_f16_f32", ValueKind::Float16Lo, 0x7e01, None, u32::from(NV_CANONICAL_NAN16)));
        assert!(passes(NV, "v_fma_mixhi_f16", ValueKind::Float16Hi, 0x7e01_0000, None, u32::from(NV_CANONICAL_NAN16) << 16));
        assert!(!passes(NV, "v_cvt_f16_f32", ValueKind::Float16Lo, 0x3c00, None, u32::from(NV_CANONICAL_NAN16)));
    }

    #[test]
    fn nv_observation_accepts_only_the_flushed_denorm_preserving_result() {
        let f32k = ValueKind::Float32;
        let (flushed_guest, native_sum) = (0, 0x00ff_fffe);
        assert!(!passes(STRICT, "v_add_f32", f32k, flushed_guest, Some(native_sum), native_sum));
        assert!(passes(NV, "v_add_f32", f32k, flushed_guest, Some(native_sum), native_sum));
        assert!(!passes(NV, "v_add_f32", f32k, flushed_guest, None, native_sum), "no alternative run, no relaxation");
        assert!(!passes(NV, "v_add_f32", f32k, flushed_guest, Some(native_sum), 0x3f80_0000), "an arbitrary value is still wrong");
        assert!(!passes(NV, "v_add_f32", f32k, flushed_guest, Some(native_sum), native_sum + 1));
        assert!(passes(NV, "v_mul_f32", f32k, 0, Some(0x8000_0000), 0x8000_0000), "preserve-in / flush-out alt matches signed zero");
        assert!(!passes(NV, "v_mul_f32", f32k, 0x8000_0000, Some(0x8000_0000), 0x8000_0002), "an unflushed stored denormal fails");
        assert!(!passes(NV, "v_mul_f32", f32k, 0x8000_0000, Some(0x8000_0000), 0), "-0 stays -0");
        for op in [
            "v_rcp_f32",
            "v_rsq_f32",
            "v_sqrt_f32",
            "v_log_f32",
            "v_sin_f32",
            "v_floor_f32",
            "v_ceil_f32",
            "v_fract_f32",
            "v_ldexp_f32",
            "v_cvt_flr_i32_f32",
            "v_mul_legacy_f32",
            "v_mad_legacy_f32",
            "v_fma_legacy_f32",
            "v_mac_legacy_f32",
            "v_frexp_mant_f32",
            "v_cmp_class_f32",
        ] {
            assert!(!passes(NV, op, f32k, 0, Some(0x7e80_0000), 0x7e80_0000), "{op}: input-observing ops stay exact against guest (F453/F455)");
        }
        assert!(!passes(NV, "v_cvt_f16_f32", ValueKind::Float16Lo, 0, Some(1), 1), "only f32 observations take the alternative");
    }

    #[test]
    fn wrong_normals_signs_infinities_and_clamps_fail_under_both_policies() {
        let f32k = ValueKind::Float32;
        for policy in [STRICT, NV] {
            for (name, expected, got) in [
                ("v_add_f32", 0x3f80_0000, 0x3f80_0001),
                ("v_mul_f32", 0x8000_0000, 0),
                ("v_mul_f32", 0x7f80_0000, 0x7f7f_ffff),
                ("v_mul_f32", 0xff80_0000, 0x7f80_0000),
                ("v_mul_legacy_f32", 0, 0x7f80_0000),
                ("v_mul_legacy_f32", 0, 0x8000_0000),
                ("v_mad_legacy_f32", 0, 0x7fc0_0000),
                ("v_max_f32", 0x3f80_0000, 0x3f80_0001),
            ] {
                assert!(!passes(policy, name, f32k, expected, Some(expected), got), "{policy:?} {name} {expected:#x} vs {got:#x}");
                assert!(passes(policy, name, f32k, expected, Some(expected), expected));
            }
            let clamped = CellKey { encoding: CensusEncoding::Vop3, name: "v_add_f32".into(), modifiers: vec![] };
            let obs = crate::capture::observe_vgpr(0, "c", f32k, ExactBits).into_iter().find(|o| o.lane == 0).unwrap();
            let rb = |x: u32| {
                let mut bytes = vec![0; VGPR_OFFSET as usize];
                bytes.extend(x.to_le_bytes());
                Readback { regions: [(RegionName::Output, bytes)].into(), ..Default::default() }
            };
            let r = compare_observations_with(policy, &clamped, &[obs], &rb(0x3f80_0000), Some(&rb(0x3f80_0000)), &rb(0x3fc0_0000));
            assert_eq!(r.mismatches.len(), 1, "{policy:?}: the denorm-preserving run clamps too, so an unclamped 1.5 stays wrong");
        }
    }

    #[test]
    fn strict_with_entry_points_match_the_legacy_ones() {
        for (a, b) in [(0u32, 0x00ff_fffe), (0x7fc0_1234, 0x7fff_ffff), (0x3f80_0000, 0x3f80_0000)] {
            let legacy = run("v_sqrt_f32", ExactBits, ValueKind::Float32, a, b);
            let key = CellKey { encoding: CensusEncoding::Vop1, name: "v_sqrt_f32".into(), modifiers: vec![] };
            let obs = Observation { id: "result".into(), lane: 41, component: 2, region: RegionName::Output, byte_offset: 4, mask: u32::MAX as u64, kind: ValueKind::Float32, precision: ExactBits };
            let with = compare_observations_with(STRICT, &key, &[obs], &word_rb(a), Some(&word_rb(b)), &word_rb(b));
            assert_eq!(legacy, with, "Strict ignores the alternative run");
        }
    }

    #[test]
    fn denorm_preserved_case_flips_only_the_fp32_denorm_field_and_its_frame_is_checked() {
        let cell = CellId(9);
        let case = synthetic_case(cell, "v_add_f32", VariantId::Baseline, 64, crate::capture::observe_header());
        let alt = denorm_preserved_case(&case);
        assert_eq!(case.launch.float_mode, RAW_FLOAT_MODE);
        assert_eq!(alt.launch.float_mode, 0xd0);
        assert_eq!((alt.code.clone(), alt.observations.len()), (case.code.clone(), case.observations.len()));
        let good = completed_frame(cell, 64, 0);
        assert!(compare_readbacks_with(NV, &case, &good, Some(&good), &good).mismatches.is_empty());
        let poisoned = Readback {
            regions: [(RegionName::Output, crate::capture::init_output_buffer(u32::from(TOTAL_LANES)))].into(),
            ..Default::default()
        };
        let r = compare_readbacks_with(NV, &case, &good, Some(&poisoned), &good);
        assert!(!r.mismatches.is_empty() && r.mismatches.iter().all(|m| m.field.starts_with("denorm_preserved.frame")), "{:?}", r.mismatches);
    }

    #[test]
    fn identical_poisoned_frames_fail_and_active_lane_count_is_respected() {
        let cell = CellId(42);
        let obs = crate::capture::observe_header();
        let case64 = synthetic_case(cell, "v_mov_b32", VariantId::Baseline, 64, obs.clone());
        let poisoned = Readback {
            regions: [(
                RegionName::Output,
                crate::capture::init_output_buffer(u32::from(TOTAL_LANES)),
            )]
            .into(),
            ..Default::default()
        };
        assert_eq!(verify_capture_frame(&case64, &poisoned).len(), 64 * 3);
        let cmp = compare_readbacks(&case64, &poisoned, &poisoned);
        assert!(!cmp.mismatches.is_empty());

        let mut valid64 = completed_frame(cell, 64, 0x1234_5678);
        assert!(verify_capture_frame(&case64, &valid64).is_empty());
        assert!(
            compare_readbacks(&case64, &valid64, &valid64)
                .mismatches
                .is_empty()
        );

        let guard_at = lane_record_offset(63, guard_slot_offset(3)) as usize;
        valid64.regions.get_mut(&RegionName::Output).unwrap()[guard_at] ^= 0xff;
        assert_eq!(verify_capture_frame(&case64, &valid64).len(), 1);
        let poison_at = lane_record_offset(0, POISON_OFFSET) as usize;
        valid64.regions.get_mut(&RegionName::Output).unwrap()[poison_at] ^= 0xff;
        assert_eq!(verify_capture_frame(&case64, &valid64).len(), 2);

        let case1 = synthetic_case(cell, "buffer_load_dword", VariantId::Baseline, 1, obs);
        let valid1 = completed_frame(cell, 1, 0x1234_5678);
        assert!(verify_capture_frame(&case1, &valid1).is_empty());
        assert_eq!(verify_capture_frame(&case1, &poisoned).len(), 3);
    }
}
