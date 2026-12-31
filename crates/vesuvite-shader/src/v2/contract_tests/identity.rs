use super::super::cfg::{BlockId, Edge, StructuredNode, Terminator};
use super::super::contracts::{
    BarrierTrace, CacheIdentity, CertifiedRoute, CompilerProvenance, DEFAULT_LOOP_LIMIT,
    DbShaderControl, DepthPlan, EntryFp32Mode, DriverFloats, FloatContract, HEADER_SCHEMA, LoopPolicy, POLICY_REVISION, PassValues, RELEASED, Phase, Refusal,
    Reflection, Remap, RouteRequest, SpirvEmitter, SpirvProfile, TargetCaps, TargetEnv, V2Error,
    V2Output, Validation, WaveModel, WavePlan,
};
use super::super::ir::{ExecMask, Input, Op, Ty, ValueId};
use super::fixtures::{
    FixtureEmitter, LOCAL_X, MAXIMAL, MODE_WORD, NAME, block, branch_fixture, branch_plan, edge,
    from, halves, host, ids, options, output, pairs, plan, simple, value,
};
use crate::HwStage;

#[test]
fn emission_must_match_route_launch_pin_and_modes() {
    let p = plan(simple(), pairs()).unwrap();
    for f in [
        FixtureEmitter(|out| out.wave = WaveModel::WidthIndependent),
        FixtureEmitter(|out| out.words[LOCAL_X] = 128),
        FixtureEmitter(|out| out.reflection.required_subgroup_size = None),
        FixtureEmitter(|out| out.words.truncate(MAXIMAL)),
        FixtureEmitter(|out| out.words[MODE_WORD] = 5088),
        FixtureEmitter(|out| out.words[8] ^= 1),
        FixtureEmitter(|out| {
            out.words
                .splice(MAXIMAL..MAXIMAL, [(4 << 16) | 16, 1, 4460, 32]);
        }),
    ] {
        assert!(p.emit(&f).is_err());
    }
}

#[test]
fn emitted_fp32_mode_must_equal_sealed_mode() {
    let mut o = options();
    o.target.profile = SpirvProfile::new(true, false, true, false, true, false);
    let ftz = WavePlan::seal(
        CertifiedRoute::certify(
            simple(),
            o,
            RouteRequest {
                fp32_mode: EntryFp32Mode::FlushToZero,
                ..pairs()
            },
        )
        .unwrap(),
    );
    let with_mode = |cap: bool| {
        let mut out = FixtureEmitter(|_| {}).encode(&ftz).unwrap();
        out.words
            .splice(MAXIMAL..MAXIMAL, [(4 << 16) | 16, 1, 4460, 32]);
        if cap {
            out.words.splice(7..7, [(2 << 16) | 17, 4465]);
        }
        out
    };
    ftz.check_emission(&with_mode(true)).unwrap();
    assert!(ftz.check_emission(&with_mode(false)).is_err());
    let missing = FixtureEmitter(|_| {}).encode(&ftz).unwrap();
    assert!(ftz.check_emission(&missing).is_err());
    let mut twice = with_mode(true);
    twice
        .words
        .splice(MAXIMAL + 2..MAXIMAL + 2, [(4 << 16) | 16, 1, 4459, 32]);
    assert!(ftz.check_emission(&twice).is_err());
}

#[test]
fn emit_refuses_when_validator_unavailable_or_rejects() {
    let p = plan(simple(), pairs()).unwrap();
    let refused = |r: Result<V2Output, V2Error>| match r {
        Err(V2Error::Refused(Refusal {
            phase: Phase::Validate,
            obligation,
            ..
        })) => obligation,
        #[cfg(feature = "diagnostics")]
        Err(V2Error::Validation(_)) => "spirv-val rejected module",
        other => panic!("{other:?}"),
    };
    assert_eq!(
        refused(p.emit_validated(&FixtureEmitter(|_| {}), |_, _| None)),
        "spirv validator unavailable"
    );
    assert_eq!(
        refused(p.emit_validated(&FixtureEmitter(|_| {}), |_, env| {
            assert_eq!(env, TargetEnv::Vulkan13);
            Some(Err("bad".into()))
        })),
        "spirv-val rejected module"
    );
    assert_eq!(refused(p.emit(&unvalidatable())), "spirv-val rejected module");
    p.emit(&FixtureEmitter(|_| {})).unwrap();
}

/// A module spirv-val rejects (a stray `OpCapability`), shared by the `Validation` tests.
fn unvalidatable() -> impl SpirvEmitter {
    FixtureEmitter(|out| {
        let f = out.words.len() - 9;
        out.words.splice(f..f, [(2 << 16) | 19, 5]);
    })
}

#[test]
fn required_validation_refuses_a_rejected_module() {
    let p = plan(simple(), pairs()).unwrap();
    match p.emit_with(&unvalidatable(), Validation::Required) {
        Err(V2Error::Refused(r)) => assert_eq!((r.phase, r.obligation), (Phase::Validate, "spirv-val rejected module")),
        #[cfg(feature = "diagnostics")]
        Err(V2Error::Validation(_)) => {}
        other => panic!("a rejected module must refuse under Required: {other:?}"),
    }
    p.emit_with(&FixtureEmitter(|_| {}), Validation::Required).unwrap();
}

#[test]
fn skip_validation_mints_without_consulting_a_validator() {
    let p = plan(simple(), pairs()).unwrap();
    let skipped = p.emit_with(&unvalidatable(), Validation::Skip).unwrap();
    let plain = p.emit_with(&FixtureEmitter(|_| {}), Validation::Skip).unwrap();
    assert_eq!(skipped.identity(), plain.identity());
    assert_eq!(plain.identity(), p.emit(&FixtureEmitter(|_| {})).unwrap().identity());
    assert_eq!(plain.view().words, p.emit(&FixtureEmitter(|_| {})).unwrap().view().words);
}

#[test]
fn admit_applies_the_emit_policy_to_a_served_module() {
    let p = plan(simple(), pairs()).unwrap();
    let good = p.emit(&FixtureEmitter(|_| {})).unwrap().view().words.clone();
    let bad = p.emit_with(&unvalidatable(), Validation::Skip).unwrap().view().words.clone();
    let env = TargetEnv::Vulkan13;
    assert_eq!(Validation::Required.admit(&good, env), Ok(()));
    assert!(Validation::Required.admit(&bad, env).is_err());
    assert_eq!(Validation::Skip.admit(&bad, env), Ok(()));
}

#[test]
fn skip_validation_still_checks_the_emission() {
    let p = plan(simple(), pairs()).unwrap();
    let broken = FixtureEmitter(|out| out.words.truncate(3));
    assert!(p.emit_with(&broken, Validation::Skip).is_err());
}

#[test]
fn validation_switch_selects_required_only_for_one() {
    use std::ffi::OsStr;
    assert_eq!(Validation::from_switch(Some(OsStr::new("1"))), Validation::Required);
    for off in [None, Some(OsStr::new("")), Some(OsStr::new("0")), Some(OsStr::new("true"))] {
        assert_eq!(Validation::from_switch(off), Validation::Skip);
    }
    assert_eq!(Validation::production(), Validation::Required, "tests always validate");
}

#[test]
fn fixture_translation_passes_emit_validation() {
    let mut o = options();
    o.target.profile = SpirvProfile::default();
    let out = super::super::fixture_translation(HwStage::Cs, o).unwrap();
    assert_eq!(out.identity().compiler, CompilerProvenance::V2);
    assert_eq!(out.identity().entry_point, "main");
    assert_eq!(out.identity().execution.physical, Some([64, 1, 1]));
    assert!(out.loop_caps().is_empty());
    assert!(super::super::fixture_translation(HwStage::Ps, o).is_err());
    let bad = super::super::fixture_output(
        HwStage::Cs,
        o,
        super::super::fixture_cs_words([32, 1, 1]),
        Reflection {
            workgroup_size: Some([64, 1, 1]),
            ..Reflection::default()
        },
    );
    assert!(bad.is_err());
}

#[test]
fn warm_records_reject_a_retired_compiler_byte() {
    let writer = output().cache_identity(host(), [3; 32], [4; 32]);
    let mut record = writer.header();
    record.extend(b"payload");
    let reopened = writer.clone();
    assert_eq!(reopened.reopen(&record), Some(b"payload".as_slice()));
    let compiler_at = 5 + 8 + "main".len();
    assert_eq!(record[compiler_at], CompilerProvenance::V2.tag());
    for tag in [0u8, 1] {
        let mut forged = record.clone();
        forged[compiler_at] = tag;
        assert_eq!(reopened.reopen(&forged), None, "{tag}");
        assert_eq!(CacheIdentity::decode_prefix(&forged), None, "{tag}");
    }
    let mut changed = reopened.clone();
    changed.pipeline_cache_uuid[0] ^= 1;
    assert_eq!(changed.reopen(&record), None);
    changed = reopened.clone();
    changed.translation.execution.model = WaveModel::IndependentHalves;
    assert_eq!(changed.reopen(&record), None);
    changed = reopened;
    changed.translation.options.target.profile = SpirvProfile::default();
    assert_eq!(changed.reopen(&record), None);
}

#[test]
fn header_includes_driver_policy_env() {
    let base = output().cache_identity(host(), [3; 32], [4; 32]);
    assert_eq!(base.policy_revision, POLICY_REVISION);
    assert_eq!(base.header()[4], HEADER_SCHEMA);
    let edits: [fn(&mut CacheIdentity); 6] = [
        |c| c.vendor_id ^= 1,
        |c| c.driver_id ^= 1,
        |c| c.driver_version ^= 1,
        |c| c.policy_revision += 1,
        |c| c.translation.execution.fp32_mode = EntryFp32Mode::Preserve,
        |c| c.translation.execution.depth = DepthPlan::of(HwStage::Ps, DbShaderControl(1 << 12), false),
    ];
    let mut headers = std::collections::HashSet::new();
    headers.insert(base.header());
    for edit in edits {
        let mut changed = base.clone();
        edit(&mut changed);
        assert!(headers.insert(changed.header()));
        assert_eq!(changed.reopen(&base.header()), None);
    }
    let env = base.header();
    let at = 5 + 8 + "main".len() + 2;
    assert_eq!(env[at], TargetEnv::Vulkan13.tag());
}

#[test]
fn each_wave_model_is_its_own_translation_identity() {
    let base = output().cache_identity(host(), [3; 32], [4; 32]);
    for model in [WaveModel::LowHalfLaunched, WaveModel::Threads] {
        let mut changed = base.clone();
        changed.translation.execution.model = model;
        assert_ne!(changed.header(), base.header());
        assert_eq!(changed.reopen(&base.header()), None);
        assert_eq!(CacheIdentity::decode(&changed.header()), Some(changed));
    }
}

fn output_with(float: FloatContract) -> V2Output {
    let mut o = options();
    o.float = float;
    CertifiedRoute::certify(simple(), o, pairs())
        .map(WavePlan::seal)
        .unwrap()
        .emit(&FixtureEmitter(|_| {}))
        .unwrap()
}

#[test]
fn float_contract_is_part_of_the_translation_identity() {
    assert_eq!(FloatContract::default(), FloatContract::Exact);
    let exact = output_with(FloatContract::Exact).cache_identity(host(), [3; 32], [4; 32]);
    let relaxed = output_with(FloatContract::NvObservation).cache_identity(host(), [3; 32], [4; 32]);
    assert_eq!(exact.translation.options.float, FloatContract::Exact);
    assert_eq!(relaxed.translation.options.float, FloatContract::NvObservation);
    assert_ne!(exact.translation, relaxed.translation);
    for (from, to) in [(&exact, &relaxed), (&relaxed, &exact)] {
        assert_ne!(from.header(), to.header());
        assert_eq!(to.reopen(&from.header()), None);
        assert_eq!(CacheIdentity::decode(&to.header()).as_ref(), Some(to));
    }
    let mut flipped = exact.clone();
    flipped.translation.options.float = FloatContract::NvObservation;
    assert_eq!(flipped.header(), relaxed.header());
    assert_eq!(options().target.profile.bits(), SpirvProfile::new(true, false, true, false, false, false).bits());
    assert_eq!(FloatContract::from_tag(2), None);
}

#[test]
fn translation_reports_the_float_contract_it_was_given() {
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        let out = output_with(float);
        assert_eq!(out.float_contract(), float);
        assert_eq!(out.identity().options.float, float);
    }
}

fn output_robust(robust: bool) -> V2Output {
    let mut o = options();
    o.robust_ssbo_loads = robust;
    CertifiedRoute::certify(simple(), o, pairs())
        .map(WavePlan::seal)
        .unwrap()
        .emit(&FixtureEmitter(|_| {}))
        .unwrap()
}

#[test]
fn robust_ssbo_loads_are_part_of_the_translation_identity() {
    let plain = output_robust(false).cache_identity(host(), [3; 32], [4; 32]);
    let robust = output_robust(true).cache_identity(host(), [3; 32], [4; 32]);
    assert!(!plain.translation.options.robust_ssbo_loads && robust.translation.options.robust_ssbo_loads);
    assert_ne!(plain.translation, robust.translation);
    for (from, to) in [(&plain, &robust), (&robust, &plain)] {
        assert_ne!(from.header(), to.header());
        assert_eq!(to.reopen(&from.header()), None);
        assert_eq!(CacheIdentity::decode(&to.header()).as_ref(), Some(to));
    }
    let mut flipped = plain.clone();
    flipped.translation.options.robust_ssbo_loads = true;
    assert_eq!(flipped.header(), robust.header());
    let at = 5 + 8 + plain.translation.entry_point.len() + 12;
    let (p, r) = (plain.header(), robust.header());
    assert_eq!((p[at], r[at]), (0, 1), "the flag byte follows the float contract tag");
    assert!(p.iter().zip(&r).enumerate().all(|(i, (a, b))| i == at || a == b), "the flag is the only differing byte");
    for bad in [2u8, 0xff] {
        let mut corrupt = r.clone();
        corrupt[at] = bad;
        assert_eq!(CacheIdentity::decode(&corrupt), None, "flag byte {bad}");
    }
    let mut stale = r.clone();
    stale[4] = HEADER_SCHEMA - 1;
    assert_eq!(CacheIdentity::decode(&stale), None, "an older schema's header never decodes");
    assert_eq!(HEADER_SCHEMA, 16);
}

#[test]
fn what_the_driver_was_seen_to_do_is_part_of_the_translation_identity() {
    let ids: Vec<_> = (0..4u8)
        .map(|bits| {
            let mut id = output_robust(false).cache_identity(host(), [3; 32], [4; 32]);
            id.translation.options.driver_floats = DriverFloats::from_bits(bits).unwrap();
            id
        })
        .collect();
    for (i, a) in ids.iter().enumerate() {
        assert_eq!(CacheIdentity::decode(&a.header()).as_ref(), Some(a));
        for b in ids.iter().skip(i + 1) {
            assert_ne!(a.translation, b.translation);
            assert_eq!((a.reopen(&b.header()), b.reopen(&a.header())), (None, None));
        }
    }
    let (none, all) = (ids[0].header(), ids[3].header());
    let at = none.iter().zip(&all).position(|(a, b)| a != b).unwrap();
    assert_eq!((none[at], all[at]), (0, 3));
    let mut corrupt = none;
    corrupt[at] = 4;
    assert_eq!(CacheIdentity::decode(&corrupt), None, "a fact this build does not know");
}

#[test]
fn w14_caps_flags_are_part_of_the_translation_identity() {
    let plain = output_robust(false).cache_identity(host(), [3; 32], [4; 32]);
    let flags: [fn(&mut TargetCaps); 3] = [
        |t| t.zero_init_workgroup_memory = true,
        |t| t.host_isa_rdna2_aco = true,
        |t| t.float_controls_32_only = true,
    ];
    let base = 5 + 8 + plain.translation.entry_point.len();
    let p = plain.header();
    let mut combos = vec![plain.clone()];
    for mask in 1u32..8 {
        let mut id = plain.clone();
        for (bit, set) in flags.iter().enumerate() {
            if mask & (1 << bit) != 0 {
                set(&mut id.translation.options.target);
            }
        }
        let h = id.header();
        assert_ne!(h, p, "mask {mask}");
        assert_eq!(id.reopen(&p), None, "mask {mask}");
        assert_eq!(plain.reopen(&h), None, "mask {mask}");
        assert_eq!(CacheIdentity::decode(&h).as_ref(), Some(&id), "mask {mask} round-trips");
        let flipped: Vec<usize> = (0..3).filter(|bit| mask & (1 << bit) != 0).map(|bit| base + 13 + bit).collect();
        assert_eq!(h.len(), p.len());
        for (i, (a, b)) in p.iter().zip(&h).enumerate() {
            if flipped.contains(&i) {
                assert_eq!((*a, *b), (0, 1), "mask {mask} byte {i}");
            } else {
                assert_eq!(a, b, "mask {mask}: byte {i} is not a flag byte");
            }
        }
        combos.push(id);
    }
    for (i, a) in combos.iter().enumerate() {
        for b in &combos[i + 1..] {
            assert_ne!(a.header(), b.header());
            assert_eq!(b.reopen(&a.header()), None);
        }
    }
    for off in 13..16 {
        for bad in [2u8, 0xff] {
            let mut corrupt = p.clone();
            corrupt[base + off] = bad;
            assert_eq!(CacheIdentity::decode(&corrupt), None, "byte +{off} value {bad}");
        }
    }
    for zero_init in [false, true] {
        let mut o = options();
        o.target.zero_init_workgroup_memory = zero_init;
        let plan = WavePlan::seal(CertifiedRoute::certify(simple(), o, pairs()).unwrap());
        assert_eq!(plan.route().zero_init_workgroup_memory, zero_init);
    }
}

#[test]
fn compute_limits_are_part_of_the_translation_identity() {
    use super::super::contracts::ComputeLimits;
    let base = output_robust(false).cache_identity(host(), [3; 32], [4; 32]);
    let limits = [
        ComputeLimits::UNKNOWN,
        ComputeLimits::device(true, 16 * 1024),
        ComputeLimits::device(true, 48 * 1024),
        ComputeLimits::device(false, 64 * 1024),
        ComputeLimits::stage_limits(true, 48 * 1024, 1024, 1024, false, 16 * 1024, 128, 128),
        ComputeLimits::stage_limits(true, 48 * 1024, 1024, 512, false, 16 * 1024, 128, 128),
        ComputeLimits::stage_limits(true, 48 * 1024, 1024, 1024, true, 28 * 1024, 128, 128),
        ComputeLimits::stage_limits(true, 48 * 1024, 1024, 1024, true, 32 * 1024, 256, 256),
        ComputeLimits::stage_limits(true, 48 * 1024, 1024, 1024, true, 32 * 1024, 256, 128),
    ];
    let ids: Vec<CacheIdentity> = limits
        .iter()
        .map(|&compute| {
            let mut id = base.clone();
            id.translation.options.target.compute = compute;
            id
        })
        .collect();
    for (i, a) in ids.iter().enumerate() {
        assert_eq!(CacheIdentity::decode(&a.header()).as_ref(), Some(a), "{:?} round-trips", limits[i]);
        for b in &ids[i + 1..] {
            assert_ne!(a.header(), b.header());
            assert_eq!(b.reopen(&a.header()), None);
        }
    }
    let unknown = ComputeLimits::device(true, 0);
    assert_eq!(unknown.shared_bytes, ComputeLimits::CORE_SHARED_BYTES, "no device reports below core");
    assert_eq!((unknown.max_compute_wg_x, unknown.max_compute_invocations), (128, 128));
    assert_eq!((unknown.mesh_full_subgroups, unknown.mesh_shared_bytes, unknown.max_mesh_wg_x, unknown.max_mesh_invocations), (false, 16 * 1024, 128, 128));
    let full = ComputeLimits::stage_limits(true, 48 * 1024, 1024, 1024, true, 28 * 1024, 256, 128);
    assert_eq!((full.stage_full_subgroups(HwStage::Cs), full.stage_full_subgroups(HwStage::Ms), full.stage_full_subgroups(HwStage::Ps)), (true, true, false));
    assert_eq!((full.stage_shared_bytes(HwStage::Cs), full.stage_shared_bytes(HwStage::Ms)), (48 * 1024, 28 * 1024));
    assert_eq!((full.stage_max_wg_x(HwStage::Cs), full.stage_max_wg_x(HwStage::Ms)), (1024, 256));
    assert_eq!((full.stage_max_invocations(HwStage::Cs), full.stage_max_invocations(HwStage::Ms)), (1024, 128));
}

#[test]
fn translation_reports_robust_ssbo_loads() {
    for robust in [false, true] {
        let out = output_robust(robust);
        assert_eq!(out.robust_ssbo_loads(), robust);
        assert_eq!(out.identity().options.robust_ssbo_loads, robust);
    }
}

#[test]
fn strict_float_is_not_a_vesuvite_shader_switch() {
    assert!(!crate::SWITCHES.contains(&"VSV_STRICT_FLOAT"));
}

#[test]
fn leaving_out_the_per_lane_values_is_part_of_the_translation_identity() {
    let base = output().cache_identity(host(), [3; 32], [4; 32]);
    assert_eq!(base.translation.options.pass_values, PassValues::PerLane);
    let mut left_out = base.clone();
    left_out.translation.options.pass_values = PassValues::Joined;
    assert_ne!(left_out.header(), base.header());
    assert_eq!(left_out.reopen(&base.header()), None);
    assert_eq!(CacheIdentity::decode(&left_out.header()), Some(left_out));
}

#[test]
fn loop_policy_is_part_of_the_translation_identity() {
    assert_eq!(POLICY_REVISION >> 5, 15, "policy 15: the changes its text in `contracts.rs` lists");
    let parts = [RELEASED.threads, RELEASED.exact_minmax, RELEASED.narrow_barriers, RELEASED.plain_views, RELEASED.keep_skips];
    let bits = parts.into_iter().zip(0u32..).map(|(on, at)| u32::from(on) << at).sum::<u32>();
    assert_eq!(POLICY_REVISION & 31, bits, "a switched-off part has its own keys");
    let base = output().cache_identity(host(), [3; 32], [4; 32]);
    assert_eq!(base.translation.options.loops, LoopPolicy::DEFAULT);
    let edits: [fn(&mut LoopPolicy); 4] = [
        |l| l.limit = 0,
        |l| l.limit = 77,
        |l| l.report_slot = Some(0),
        |l| l.report_slot = Some(3),
    ];
    let mut headers = std::collections::HashSet::new();
    headers.insert(base.header());
    for edit in edits {
        let mut changed = base.clone();
        edit(&mut changed.translation.options.loops);
        assert_ne!(changed.translation, base.translation);
        assert!(headers.insert(changed.header()), "{:?}", changed.translation.options.loops);
        assert_eq!(changed.reopen(&base.header()), None);
        assert_eq!(CacheIdentity::decode(&changed.header()), Some(changed));
    }
    // The flag's place, by the only byte that a slot of 0 changes.
    let mut header = base.header();
    let mut with_slot = base.clone();
    with_slot.translation.options.loops.report_slot = Some(0);
    let moved: Vec<usize> = header.iter().zip(with_slot.header()).enumerate().filter(|(_, (a, b))| **a != *b).map(|(at, _)| at).collect();
    let &[flag] = &moved[..] else { panic!("{moved:?}") };
    assert_eq!(header[flag - 4..flag], DEFAULT_LOOP_LIMIT.to_le_bytes(), "the limit stands before it");
    assert_eq!(header[flag], 0, "no report slot");
    header[flag + 1] = 1;
    assert_eq!(CacheIdentity::decode(&header), None, "a slot word without its flag");
}

#[test]
fn cache_identity_header_decode_round_trip_and_truncation() {
    let identity = output().cache_identity(host(), [3; 32], [4; 32]);
    let header = identity.header();
    assert_eq!(CacheIdentity::decode(&header), Some(identity.clone()));
    for len in 0..header.len() {
        assert_eq!(CacheIdentity::decode(&header[..len]), None, "{len}");
    }
    let mut extra = header.clone();
    extra.push(0);
    assert_eq!(CacheIdentity::decode(&extra), None);
    let mut record = header.clone();
    record.extend(b"spirv");
    assert_eq!(
        CacheIdentity::decode_prefix(&record),
        Some((identity.clone(), header.len()))
    );
    let mut barriers = identity.clone();
    barriers.translation.execution.barriers = BarrierTrace(ids(&[5, 9]));
    barriers.translation.execution.remap = Remap::SplitScratch { bytes: 256 };
    assert_eq!(
        CacheIdentity::decode(&barriers.header()),
        Some(barriers.clone())
    );
    let mut renamed = identity.clone();
    renamed.translation.entry_point = "test";
    assert_eq!(CacheIdentity::decode(&renamed.header()), None);
    let profile_at = 5 + 8 + "main".len() + 1;
    for (at, byte) in [(4, 2u8), (profile_at, 4), (profile_at + 3, 2)] {
        let mut bad = header.clone();
        bad[at] = byte;
        assert_eq!(CacheIdentity::decode(&bad), None, "{at}");
    }
}

#[test]
fn compiler_provenance_is_v2_only() {
    assert_eq!(CompilerProvenance::default(), CompilerProvenance::V2);
    assert_eq!(CompilerProvenance::V2.tag(), 2);
    assert_eq!(CompilerProvenance::from_tag(2), Some(CompilerProvenance::V2));
    assert_eq!(CompilerProvenance::from_tag(1), None);
    assert_eq!(CompilerProvenance::from_tag(0), None);
}

#[test]
fn loop_header_exit_and_body_break_keep_distinct_merge_inputs() {
    let mut m = simple();
    m.values.extend([
        value(Ty::BOOL, Op::Input(Input::UserSgpr(0))),
        value(Ty::BOOL, Op::Input(Input::UserSgpr(1))),
        value(Ty::U32, Op::Bits(7)),
        value(Ty::U32, Op::Bits(9)),
        value(
            Ty::U32,
            Op::Phi(vec![(from(1, 1), ValueId(3)), (from(3, 0), ValueId(4))]),
        ),
        value(
            Ty::Mask,
            Op::Phi(vec![(from(1, 1), ValueId(0)), (from(3, 0), ValueId(0))]),
        ),
    ]);
    m.blocks = vec![
        block(&[0, 1, 2, 3], Terminator::Jump(edge(1))),
        block(
            &[],
            Terminator::If {
                condition: ValueId(1),
                yes: edge(2),
                no: edge(5),
            },
        ),
        block(
            &[],
            Terminator::If {
                condition: ValueId(2),
                yes: edge(3),
                no: edge(4),
            },
        ),
        block(&[4], Terminator::Break(edge(5))),
        block(&[], Terminator::Continue(edge(1))),
        block(&[5, 6], Terminator::Return),
    ];
    m.blocks[5].exec = ExecMask(ValueId(6));
    m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(1),
            body: vec![
                StructuredNode::If {
                    header: BlockId(2),
                    yes: vec![StructuredNode::Break(BlockId(3))],
                    no: vec![],
                    merge: BlockId(4),
                },
                StructuredNode::Continue(BlockId(4)),
            ],
            exit: vec![],
            continuing: BlockId(4),
            merge: BlockId(5),
        },
        StructuredNode::Return(BlockId(5)),
    ];
    let plan = plan(m, halves()).unwrap();
    let m = plan.module();
    assert_eq!(m.blocks.len(), 7);
    assert_eq!(
        m.blocks[1].terminator.edges().nth(1).unwrap().to,
        BlockId(6)
    );
    assert!(matches!(
        m.blocks[6].terminator,
        Terminator::Break(Edge { to: BlockId(5), .. })
    ));
    let StructuredNode::Loop {
        exit,
        continuing,
        merge,
        ..
    } = &m.regions[1]
    else {
        panic!()
    };
    assert!(matches!(exit[..], [StructuredNode::Break(BlockId(6))]));
    assert_eq!((*continuing, *merge), (BlockId(4), BlockId(5)));
    for (id, a, b) in [(5, 3, 4), (6, 0, 0)] {
        let Op::Phi(args) = &m.values[id].op else {
            panic!()
        };
        assert_eq!(args, &[(from(6, 0), ValueId(a)), (from(3, 0), ValueId(b))]);
    }
}

#[test]
fn verified_entry_name_partitions_warm_records() {
    let p = plan(simple(), pairs()).unwrap();
    for bad in [
        FixtureEmitter(|out| out.entry_point = "other"),
        FixtureEmitter(|out| out.words[NAME + 1] = 1),
        FixtureEmitter(|out| out.entry_point = "main\0"),
        FixtureEmitter(|out| {
            out.entry_point = "test";
            out.words[NAME] = u32::from_le_bytes(*b"test");
        }),
    ] {
        assert!(p.emit(&bad).is_err());
    }
    let main = output().cache_identity(host(), [3; 32], [4; 32]);
    let mut other = main.clone();
    other.translation.entry_point = "test";
    assert!(main.reopen(&other.header()).is_none());
    assert!(other.reopen(&main.header()).is_none());
    assert_eq!(CacheIdentity::decode(&other.header()), None);
}

#[test]
fn ordinary_branch_to_second_effect_free_block_is_valid() {
    let p = branch_plan();
    let fixture = || branch_fixture(&p);
    let (mut out, ret) = fixture();
    p.check_emission(&out).unwrap();
    let (mut self_copy, _) = fixture();
    self_copy.words[ret + 12] = 9;
    assert!(p.check_emission(&self_copy).is_err());
    for source in [8, 7] {
        let (mut duplicate, _) = fixture();
        duplicate
            .words
            .splice(ret + 13..ret + 13, [(4 << 16) | 83, 6, 9, source]);
        assert!(p.check_emission(&duplicate).is_err());
    }
    let (mut unlisted, _) = fixture();
    unlisted.layout.blocks.pop();
    assert!(p.check_emission(&unlisted).is_err(), "every scheduled block names its label");
    out.words[ret + 6] = 6;
    assert!(p.check_emission(&out).is_err());
}

#[test]
fn header_carries_compute_derivative_group_flags() {
    let base = output().cache_identity(host(), [3; 32], [4; 32]);
    let mut headers = std::collections::HashSet::new();
    headers.insert(base.header());
    let edits: [fn(&mut CacheIdentity); 3] = [
        |c| c.translation.options.target.compute_derivative_group_quads = true,
        |c| c.translation.options.target.compute_derivative_group_linear = true,
        |c| {
            let t = &mut c.translation.options.target;
            t.compute_derivative_group_quads = true;
            t.compute_derivative_group_linear = true;
        },
    ];
    for edit in edits {
        let mut changed = base.clone();
        edit(&mut changed);
        assert!(headers.insert(changed.header()));
        assert_eq!(CacheIdentity::decode(&changed.header()), Some(changed.clone()));
        assert_eq!(changed.reopen(&base.header()), None);
    }
}
