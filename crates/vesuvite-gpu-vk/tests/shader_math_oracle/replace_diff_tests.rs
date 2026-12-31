//! CPU tests of the replacement differential: specs, ledgers, fixtures and the RT census.

use super::corpus_diff::replace_diff::*;
use super::corpus_diff::*;
use std::path::Path;
use crate::gpu::{ComputeDerivativeCaps, spirv_compute_derivatives};
use crate::oracle::{Origin, Provenanced, selected_compiler};
use std::collections::{BTreeMap, BTreeSet};
use ash::vk;
use vesuvite_shader::emit::{USER_GROUP_BASE, UserData};
use vesuvite_shader::emit_spirv::{GLOBAL_OFF_POOL, GLOBAL_OFF_RT_COUNTS, ROOT_OFF_INSTANCES, ROOT_OFF_RTAS_SLOTS, SpirvShader};
use vesuvite_shader::{HwStage, RootType};
use super::gpu::{SpirvExtCaps, JobImage, Set0Desc};
use super::oracle::spirv_val;

fn cpu_compute_caps() -> SpirvExtCaps {
    let cs = vesuvite_shader::emit_spirv::SubgroupPinStages::CS;
    SpirvExtCaps {
        maximal_reconvergence: true,
        quad_control: true,
        compute_derivative_group_linear: true,
        pin32_stages: cs,
        pin64_stages: cs,
        ..Default::default()
    }
}

fn module(body: &[u32]) -> Vec<u32> {
    let mut w = vec![SPIRV_MAGIC, 0x0001_0600, 0, 100, 0];
    w.extend_from_slice(body);
    w
}

fn judged(findings: &[Finding], written: [usize; 2]) -> Fate {
    Fate::Judged(Judgement {
        per_gpu: [GpuJudgement { findings: findings.iter().copied().collect(), written }, GpuJudgement::default()],
        lines: Vec::new(),
    })
}

#[test]
fn water_tiles_reorder_only_whole_records_within_each_class() {
    let list = OutRegion { name: "tiles".into(), source: Source::Buffer(B_ARENA), offset: 128, len: 4096, policy: Policy::Exact, float: false };
    let regions = water_regions(list).unwrap();
    assert_eq!(regions.iter().map(|r| (r.offset, r.len)).collect::<Vec<_>>(), [(128, 1024), (1152, 1024), (2176, 1024), (3200, 1024)]);
    assert_eq!(regions[3].policy, Policy::Exact);
    let initial = [0u8; 32];
    let a = [[1u8; 16], [2; 16]].concat();
    let b = [[2u8; 16], [1; 16]].concat();
    let mut torn = b.clone();
    torn.swap(0, 16);
    for r in &regions[..3] {
        assert_eq!(classify_replacement(&[&a, &b], &[&b], false, r.policy, &initial), Some(Finding::OrderOnly));
        assert_eq!(classify_replacement(&[&a], &[&torn], false, r.policy, &initial), Some(Finding::Divergent));
        assert_eq!(classify_replacement(&[&a], &[&initial], false, r.policy, &initial), Some(Finding::Divergent));
    }
    let mut args = vec![0u8; 256];
    args[32..36].copy_from_slice(&2u32.to_le_bytes());
    let written = [0x11u8; 32];
    let empty = [0u8; 32];
    assert!(check_water_appends(32, &args, &[(&written, &empty), (&empty, &empty), (&empty, &empty)]).is_ok());
    assert!(check_water_appends(32, &args, &[(&empty, &empty), (&empty, &empty), (&empty, &empty)]).is_err(), "appends without class-slice writes must fail");
    args[96..100].copy_from_slice(&((WATER_CAPACITY as u32) + 1).to_le_bytes());
    assert!(check_water_appends(32, &args, &[(&written, &empty), (&written, &empty), (&empty, &empty)]).is_err(), "overflowed class counter must fail");
}

#[test]
fn packed_atlas_and_water_replacements_bind_the_console_output_types() {
    let explicit_dir = std::env::var_os("VSV_ORACLE_REPLACE_DIR").is_some();
    let data = match std::fs::read(corpus_path()) {
        Ok(data) => data,
        Err(e) if explicit_dir => panic!("missing corpus {}: {e}", corpus_path().display()),
        Err(_) => return,
    };
    let corpus = parse_corpus(data).expect("corpus");
    let dir = replace_dir();
    let mut checked = 0usize;
    for hash in [0x2561_af95_77c4_7289, WATER_TILES.hash, WATER_BOUNDS.hash] {
        let path = dir.join(format!("{hash:016x}.compute.spv"));
        if !path.exists() {
            if explicit_dir {
                panic!("missing replacement artifact {}", path.display());
            }
            continue;
        }
        checked += 1;
        let spec = spec_for(hash);
        let loaded = load_replacement(&ReplacementFile { hash, stage: "compute".into(), path }, false).unwrap_or_else(|f| panic!("{f:?}"));
        let pr = prepare(&corpus, &corpus.find(hash).expect("compute program"), spec.layout, cpu_compute_caps()).expect("translation admitted");
        let rep = replaced_module(&pr.w64, loaded.code, loaded.interface.as_ref(), &loaded.user_reads).unwrap_or_else(|e| panic!("{hash:016x}: {e}"));
        for (variant, &seed) in spec.seeds.iter().enumerate() {
            let f = build_fixture_bound_with_provenance(spec, &pr.resources, &pr.views(), &[FixtureShader::External(&rep)], seed, variant).unwrap_or_else(|e| panic!("{hash:016x} seed {seed}: {e}"));
            let abi = table_abi_errors(&f, &rep);
            assert!(abi.is_empty(), "{hash:016x} seed {seed}: F264 table ABI: {abi:?}");
            if hash == 0x2561_af95_77c4_7289 {
                assert!(f.images.iter().any(|(im, slot)| *slot == Some(2065) && matches!(im.format, vk::Format::R32G32B32A32_UINT | vk::Format::R32_UINT)));
            } else {
                assert_eq!(f.texel_format_at(LIST_BINDING, 6), Some(vk::Format::R32G32B32A32_UINT));
                let expected_patches = (spec.patches)();
                let expected_base = if hash == WATER_BOUNDS.hash { 32 } else { 0 };
                assert_eq!(expected_patches[0].at, expected_base);
                assert_eq!(expected_patches[1].at, 64 + expected_base);
                assert_eq!(expected_patches[2].at, 128 + expected_base);
                for patch in expected_patches {
                    let r = f.regions.iter().find(|r| (r.table, r.entry) == (patch.table, patch.entry)).unwrap();
                    let at = r.offset + patch.at;
                    assert_eq!(f.arena[at..at + 4], patch.words[0].to_le_bytes());
                }
            }
        }
    }
    assert!(checked == 3 || (!explicit_dir && checked == 0), "unexpected partial replacement set: {checked}/3");
}

#[test]
fn heap_constants_are_patched_on_u32_constants_only() {
    let words = module(&[4 << 16 | OP_TYPE_INT, 1, 32, 0, 4 << 16 | OP_TYPE_INT, 2, 32, 1, 4 << 16 | OP_CONSTANT, 1, 3, REPLACE_HEAP_LIMIT, 4 << 16 | OP_CONSTANT, 1, 4, REPLACE_HEAP_VIEW, 4 << 16 | OP_CONSTANT, 1, 5, REPLACE_TITLE_LIMIT, 4 << 16 | OP_CONSTANT, 2, 6, REPLACE_HEAP_LIMIT]);
    let p = patch_heap_constants(&words, 2, 1, 8196);
    assert_eq!((p[16], p[20], p[24], p[28]), (8196, 2, 1, REPLACE_HEAP_LIMIT));
}

#[test]
fn capabilities_are_found_by_walking_instructions_and_malformed_streams_refused() {
    use crate::gpu::{CAP_COMPUTE_DERIVATIVE_LINEAR, CAP_COMPUTE_DERIVATIVE_QUADS, OP_EXTENSION, SPV_KHR_COMPUTE_SHADER_DERIVATIVES, SPV_NV_COMPUTE_SHADER_DERIVATIVES};
    let ext_words = |name: &str| {
        let mut bytes = name.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        let mut w = vec![(((1 + bytes.len() / 4) as u32) << 16) | OP_EXTENSION];
        w.extend(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())));
        w
    };
    assert_eq!(has_capability(&module(&[2 << 16 | OP_CAPABILITY, 1, 2 << 16 | OP_CAPABILITY, CAP_RAY_QUERY]), CAP_RAY_QUERY), Ok(true));
    assert_eq!(has_capability(&module(&[2 << 16 | OP_CAPABILITY, 1, 3 << 16 | 5, CAP_RAY_QUERY, 0]), CAP_RAY_QUERY), Ok(false));
    assert!(has_capability(&module(&[2 << 16 | OP_CAPABILITY, 1, 0]), CAP_RAY_QUERY).is_err(), "a zero word count");
    assert!(has_capability(&module(&[2 << 16 | OP_CAPABILITY, 1, 9 << 16 | 5, 0]), CAP_RAY_QUERY).is_err(), "an instruction past the end");
    assert_eq!(
        spirv_compute_derivatives(&module(&[2 << 16 | OP_CAPABILITY, CAP_COMPUTE_DERIVATIVE_QUADS])),
        Ok(ComputeDerivativeCaps { quads: true, linear: false, ext_khr: false, ext_nv: false }),
    );
    assert_eq!(
        spirv_compute_derivatives(&module(&[2 << 16 | OP_CAPABILITY, CAP_COMPUTE_DERIVATIVE_LINEAR])),
        Ok(ComputeDerivativeCaps { quads: false, linear: true, ext_khr: false, ext_nv: false }),
    );
    assert_eq!(
        spirv_compute_derivatives(&module(&ext_words(SPV_KHR_COMPUTE_SHADER_DERIVATIVES))),
        Ok(ComputeDerivativeCaps { quads: false, linear: false, ext_khr: true, ext_nv: false }),
    );
    assert_eq!(
        spirv_compute_derivatives(&module(&ext_words(SPV_NV_COMPUTE_SHADER_DERIVATIVES))),
        Ok(ComputeDerivativeCaps { quads: false, linear: false, ext_khr: false, ext_nv: true }),
    );
    assert_eq!(spirv_compute_derivatives(&module(&[2 << 16 | OP_CAPABILITY, 5289])), Ok(ComputeDerivativeCaps::default()));
    assert_eq!(spirv_compute_derivatives(&module(&[2 << 16 | OP_CAPABILITY, 5351])), Ok(ComputeDerivativeCaps::default()));
    assert_eq!(spirv_compute_derivatives(&module(&[2 << 16 | OP_CAPABILITY, CAP_RAY_QUERY])), Ok(ComputeDerivativeCaps::default()));
    assert!(spirv_compute_derivatives(&module(&[2 << 16 | OP_CAPABILITY, 1, 0])).is_err());
}

#[test]
fn replacement_regions_need_stable_repeats_and_only_float_images_tolerate_near_values() {
    let a = 1.0f32.to_bits().to_le_bytes();
    let near = (1.0f32.to_bits() + 3).to_le_bytes();
    let far = 2.0f32.to_bits().to_le_bytes();
    let exact = |t: &[&[u8]], r: &[&[u8]], float| classify_replacement(t, r, float, Policy::Exact, &[]);
    assert_eq!(exact(&[&a, &a], &[&a, &a], false), None);
    assert_eq!(exact(&[&a, &a], &[&near, &near], true), Some(Finding::NearFp));
    assert_eq!(exact(&[&a, &a], &[&near, &near], false), Some(Finding::Divergent), "raw and integer outputs stay byte-exact");
    assert_eq!(exact(&[&a, &a], &[&far, &far], true), Some(Finding::Divergent));
    assert_eq!(exact(&[&a, &a], &[&a, &far], true), Some(Finding::Unstable));
    let initial = [0u8; 8];
    let (ab, ba, a_tail) = ([1u8, 1, 1, 1, 2, 2, 2, 2], [2u8, 2, 2, 2, 1, 1, 1, 1], [1u8, 1, 1, 1, 0, 0, 0, 0]);
    let list = |t: &[&[u8]], r: &[&[u8]]| classify_replacement(t, r, false, Policy::Multiset(4), &initial);
    assert_eq!(list(&[&ab, &ba], &[&ba, &ba]), Some(Finding::OrderOnly), "an append list may reorder its written slots, across repeats too");
    assert_eq!(list(&[&ab, &ab], &[&a_tail, &a_tail]), Some(Finding::Divergent), "but never drop a record into an unwritten slot");
}

#[test]
fn an_empty_selection_fails_in_every_mode() {
    assert_eq!(summarize(0, &[], false), ["the replacement selection matched no file"]);
    assert_eq!(parse_only("1aa247ed3653b616,"), Err("VSV_ORACLE_REPLACE_ONLY entry \"\": cannot parse integer from empty string".into()));
}

#[test]
fn a_failed_dispatch_fails_and_never_counts_as_verified() {
    let lost = ("x seed 1".to_string(), Fate::Failed("incomplete: ReplacedRtx: wait: ERROR_DEVICE_LOST".into()));
    let ok = ("y seed 1".to_string(), judged(&[], [1, 1]));
    assert_eq!(summarize(2, &[lost.clone(), ok.clone()], true), ["x seed 1: incomplete: ReplacedRtx: wait: ERROR_DEVICE_LOST"]);
    assert_eq!(summarize(1, &[lost], true).len(), 2, "the failure and no active comparison");
    assert!(summarize(1, &[ok], true).is_empty());
}

#[test]
fn a_loop_cap_never_masks_a_divergence() {
    let both = ("x seed 1".to_string(), judged(&[Finding::LoopCap, Finding::Divergent], [2, 2]));
    assert_eq!(summarize(1, std::slice::from_ref(&both), false), ["x seed 1: Divergent"]);
    let capped = ("x seed 7".to_string(), judged(&[Finding::LoopCap], [2, 2]));
    assert!(summarize(1, std::slice::from_ref(&capped), false).is_empty());
    assert_eq!(summarize(1, &[capped], true).len(), 1, "a capped variant is no active comparison");
}

#[test]
fn strict_runs_need_an_active_comparison() {
    let skipped = ("a".to_string(), Fate::Skipped("ray query".into()));
    let unwritten = ("b seed 1".to_string(), judged(&[], [0, 0]));
    assert!(summarize(2, &[skipped.clone(), unwritten.clone()], false).is_empty());
    assert_eq!(summarize(2, &[skipped, unwritten], true).len(), 1);
}

/// A cohort with host-vs-native rows, so the ledger arithmetic covers every RT category V2's real cohort leaves empty.
const MIXED_RT_COHORT: ExpectedRtCohort = ExpectedRtCohort { host_vs_native: 7, bvh_cross_gpu: 52, standalone_cross_gpu: 5 };

#[test]
fn gpu_ledger_enforces_fail_closed_accounting_and_rt_skip_rules() {
    let mut ok_rt = GpuLedger::new("RTX 4090", true, true, Some(MIXED_RT_COHORT));
    for i in 0..7 {
        ok_rt.record(format!("host_{i}"), RtCategory::RtHostVsNative, false, ShaderOutcome::Compared);
    }
    for i in 0..52 {
        ok_rt.record(format!("bvh_{i}"), RtCategory::RtBvhCrossGpu, false, ShaderOutcome::Compared);
    }
    for i in 0..5 {
        ok_rt.record(format!("sa_{i}"), RtCategory::RtStandaloneCrossGpu, false, ShaderOutcome::Compared);
    }
    ok_rt.record("ps_0", RtCategory::NonComputeStage, false, ShaderOutcome::Skipped(SkipReason::NonComputeStage));
    assert!(ok_rt.validate().is_empty(), "{:?}", ok_rt.validate());
    assert_eq!((ok_rt.expected(), ok_rt.executed(), ok_rt.compared(), ok_rt.skipped(), ok_rt.failed()), (65, 64, 64, 1, 0));
    assert!(ok_rt.format_line().contains("mode=full"));
    assert!(ok_rt.format_line().contains("rt_host_vs_native=7 rt_bvh_cross_gpu=52 rt_standalone_cross_gpu=5 rt_skipped=0"));

    let mut missing_cohort = GpuLedger::new("RTX 4090", true, true, Some(MIXED_RT_COHORT));
    for i in 0..6 {
        missing_cohort.record(format!("host_{i}"), RtCategory::RtHostVsNative, false, ShaderOutcome::Compared);
    }
    for i in 0..52 {
        missing_cohort.record(format!("bvh_{i}"), RtCategory::RtBvhCrossGpu, false, ShaderOutcome::Compared);
    }
    for i in 0..5 {
        missing_cohort.record(format!("sa_{i}"), RtCategory::RtStandaloneCrossGpu, false, ShaderOutcome::Compared);
    }
    let errs = missing_cohort.validate();
    assert!(errs.iter().any(|e| e.contains("RT cohort mismatch") && e.contains("host=6") && e.contains("host=7")), "{errs:?}");

    let single_gpu_cross = classify_seed_outcomes(
        RtCategory::RtBvhCrossGpu,
        false,
        &[SeedVerdict::Executed { written: true, loop_cap: false, failed_reason: None }],
    );
    assert!(matches!(single_gpu_cross, ShaderOutcome::Failed { executed: true, .. }), "{single_gpu_cross:?}");
    let mut single_cross_ledger = GpuLedger::new("RTX 4090", true, true, None);
    single_cross_ledger.record("bvh_0", RtCategory::RtBvhCrossGpu, false, single_gpu_cross);
    assert_eq!((single_cross_ledger.executed(), single_cross_ledger.compared(), single_cross_ledger.failed()), (1, 0, 1));
    assert!(single_cross_ledger.validate().iter().any(|e| e.contains("compared == 0")), "{:?}", single_cross_ledger.validate());

    let untouched = classify_seed_outcomes(
        RtCategory::RtHostVsNative,
        true,
        &[SeedVerdict::Executed { written: false, loop_cap: false, failed_reason: None }],
    );
    assert_eq!(untouched, ShaderOutcome::ExecutedNotCompared(NonComparableReason::Untouched));
    let loop_capped = classify_seed_outcomes(
        RtCategory::RtHostVsNative,
        true,
        &[SeedVerdict::Executed { written: true, loop_cap: true, failed_reason: None }],
    );
    assert_eq!(loop_capped, ShaderOutcome::ExecutedNotCompared(NonComparableReason::LoopCap));
    let mut non_cmp_ledger = GpuLedger::new("RTX 4090", true, true, None);
    non_cmp_ledger.record("h_0", RtCategory::RtHostVsNative, false, untouched);
    non_cmp_ledger.record("h_1", RtCategory::RtHostVsNative, false, loop_capped);
    assert_eq!((non_cmp_ledger.executed(), non_cmp_ledger.compared(), non_cmp_ledger.failed()), (2, 0, 0));
    assert!(non_cmp_ledger.validate().iter().any(|e| e.contains("compared == 0")), "{:?}", non_cmp_ledger.validate());

    let (non_rt_f113_fate, non_rt_f113_seed) = classify_fixture_error(RtCategory::NonRtCompute, "set-0 binding 3 slot 5: no view type [F113]");
    assert!(matches!(non_rt_f113_fate, Fate::Failed(_)), "{non_rt_f113_fate:?}");
    let non_rt_f113_outcome = classify_seed_outcomes(RtCategory::NonRtCompute, true, &[non_rt_f113_seed]);
    assert!(matches!(non_rt_f113_outcome, ShaderOutcome::Failed { executed: false, .. }), "{non_rt_f113_outcome:?}");
    let mut non_rt_f113_ledger = GpuLedger::new("RTX 4090", true, true, None);
    non_rt_f113_ledger.record("1aa247ed3653b616.compute", RtCategory::NonRtCompute, false, non_rt_f113_outcome);
    assert_eq!((non_rt_f113_ledger.skipped(), non_rt_f113_ledger.failed(), non_rt_f113_ledger.f113_failures().len()), (0, 1, 1));

    let (non_rt_other_fate, non_rt_other_seed) = classify_fixture_error(RtCategory::NonRtCompute, "unsupported image shape");
    assert!(matches!(non_rt_other_fate, Fate::Skipped(_)), "{non_rt_other_fate:?}");
    assert_eq!(classify_seed_outcomes(RtCategory::NonRtCompute, true, &[non_rt_other_seed]), ShaderOutcome::Skipped(SkipReason::NonRtFixtureIncompatible));

    let mut rt_skip_on_rt_gpu = GpuLedger::new("RADV gfx1036", true, true, None);
    rt_skip_on_rt_gpu.record("bvh_0", RtCategory::RtBvhCrossGpu, false, ShaderOutcome::Skipped(SkipReason::GpuLacksRayQuery));
    let errs = rt_skip_on_rt_gpu.validate();
    assert!(errs.iter().any(|e| e.contains("RT-capable GPU skipped")), "{errs:?}");
    assert!(errs.iter().any(|e| e.contains("unexpected skip")), "{errs:?}");

    let mut non_rt_gpu = GpuLedger::new("llvmpipe", false, true, None);
    non_rt_gpu.record("bvh_0", RtCategory::RtBvhCrossGpu, false, ShaderOutcome::Skipped(SkipReason::GpuLacksRayQuery));
    assert!(non_rt_gpu.validate().is_empty(), "{:?}", non_rt_gpu.validate());

    let mut zero_exec = GpuLedger::new("RTX 4090", true, true, None);
    zero_exec.record("c_0", RtCategory::NonRtCompute, false, ShaderOutcome::Skipped(SkipReason::NonRtFixtureIncompatible));
    assert!(zero_exec.validate().iter().any(|e| e.contains("executed == 0")), "{:?}", zero_exec.validate());

    let mut pre_fail = GpuLedger::new("RTX 4090", true, true, None);
    pre_fail.record(
        "0873f80dd84a3c5c.compute",
        RtCategory::RtHostVsNative,
        false,
        ShaderOutcome::Failed { executed: false, reason: "set-0 binding 3: no view type [F113]".into() },
    );
    let errs = pre_fail.validate();
    assert!(errs.iter().any(|e| e.contains("executed (0) + skipped (0) != expected (1)")), "{errs:?}");
    assert_eq!(pre_fail.f113_failures().len(), 1);

    for reason in [NonComparableReason::Untouched, NonComparableReason::LoopCap] {
        let mut partial_rt = GpuLedger::new("RTX 4090", true, true, Some(MIXED_RT_COHORT));
        for i in 0..6 {
            partial_rt.record(format!("host_{i}"), RtCategory::RtHostVsNative, false, ShaderOutcome::Compared);
        }
        partial_rt.record("host_6", RtCategory::RtHostVsNative, false, ShaderOutcome::ExecutedNotCompared(reason));
        for i in 0..52 {
            partial_rt.record(format!("bvh_{i}"), RtCategory::RtBvhCrossGpu, false, ShaderOutcome::Compared);
        }
        for i in 0..5 {
            partial_rt.record(format!("sa_{i}"), RtCategory::RtStandaloneCrossGpu, false, ShaderOutcome::Compared);
        }
        assert_eq!((partial_rt.executed(), partial_rt.compared(), partial_rt.rt_compared()), (64, 63, 63));
        let errs = partial_rt.validate();
        assert!(errs.iter().any(|e| e.contains("executed-not-compared") && e.contains("host_6")), "{reason:?}: {errs:?}");
        assert!(errs.iter().any(|e| e.contains("comparison incomplete") && e.contains("total=63")), "{reason:?}: {errs:?}");
    }

    let make_non_rt_full = |name: &str| {
        let mut l = GpuLedger::new(name, false, true, Some(MIXED_RT_COHORT));
        for i in 0..7 {
            l.record(format!("host_{i}"), RtCategory::RtHostVsNative, false, ShaderOutcome::Skipped(SkipReason::GpuLacksRayQuery));
        }
        for i in 0..52 {
            l.record(format!("bvh_{i}"), RtCategory::RtBvhCrossGpu, false, ShaderOutcome::Skipped(SkipReason::GpuLacksRayQuery));
        }
        for i in 0..5 {
            l.record(format!("sa_{i}"), RtCategory::RtStandaloneCrossGpu, false, ShaderOutcome::Skipped(SkipReason::GpuLacksRayQuery));
        }
        l.record("non_rt_0", RtCategory::NonRtCompute, false, ShaderOutcome::Compared);
        l
    };
    let two_non_rt = [make_non_rt_full("NonRT-A"), make_non_rt_full("NonRT-B")];
    let run_errs = validate_run_ledgers(&two_non_rt);
    assert!(run_errs.iter().any(|e| e.contains("at least one RT-capable GPU is required") && e.contains("64")), "{run_errs:?}");
}

#[test]
fn rt_host_vs_native_credits_write_evidence_per_gpu_strictly() {
    let f = Fixture {
        layout: Layout::TABLES,
        groups: [1, 1, 1],
        tables: vec![0],
        regions: vec![Region { table: 0, entry: 0, slot: Layout::TABLES.live_slot(0, 0), offset: 0, len: 16, declared: None }],
        arena: vec![0xaa; 16],
        root_descs: Vec::new(),
        faults: false,
        set0: BTreeMap::new(),
        images: Vec::new(),
        set0_images: BTreeMap::new(),
        set0_texels: BTreeMap::new(),
        samplers: Vec::new(),
        constants: BTreeMap::new(),
    };
    let initial = f.job_initial();
    let mut radv_written = initial.clone();
    radv_written.buffers[B_ARENA][0] ^= 0xff;
    let runs = BTreeMap::from([
        (Side::TranslatedRtx32, vec![Ok(initial.clone()); REPEATS]),
        (Side::ReplacedRtx, vec![Ok(initial.clone()); REPEATS]),
        (Side::TranslatedRadv64, vec![Ok(radv_written.clone()); REPEATS]),
        (Side::ReplacedRadv, vec![Ok(radv_written); REPEATS]),
    ]);
    let j = judge_replacement(&REPLACE_SPEC, &f, &runs, true, true).expect("judgement");
    assert_eq!(j.per_gpu[0].written, [0, 0], "RTX readbacks matched initial");
    assert_eq!(j.per_gpu[1].written, [1, 1], "RADV readbacks wrote 1 region");
    let verdicts = seed_verdicts_from_judgement(&j, [true, true], &[None, None]);
    let rtx_seed = verdicts[0].clone().expect("RTX verdict");
    let radv_seed = verdicts[1].clone().expect("RADV verdict");
    assert_eq!(
        classify_seed_outcomes(RtCategory::RtHostVsNative, true, &[rtx_seed]),
        ShaderOutcome::ExecutedNotCompared(NonComparableReason::Untouched),
    );
    assert_eq!(
        classify_seed_outcomes(RtCategory::RtHostVsNative, true, &[radv_seed]),
        ShaderOutcome::Compared,
    );
}

#[test]
fn replacement_files_are_keyed_by_hash_and_stage() {
    let dir = std::env::temp_dir().join(format!("vesuvite-replace-diff-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for n in ["1aa247ed3653b616.compute.spv", "7c649c422f6208e4.pixel.spv", "1aa247ed3653b616.compute.views", "short.compute.spv"] {
        std::fs::write(dir.join(n), b"").unwrap();
    }
    let got = list_replacements(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(got.iter().map(|r| (r.hash, r.stage.as_str())).collect::<Vec<_>>(), [(0x1aa2_47ed_3653_b616, "compute"), (0x7c64_9c42_2f62_08e4, "pixel")]);
}

#[test]
fn the_sort_lists_resolve_to_the_16_byte_texel_view_the_translation_binds() {
    let hash = 0xa1bf_269d_5b19_f025;
    let data = match std::fs::read(corpus_path()) {
        Ok(data) => data,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("skipped: the corpus is absent");
            return;
        }
        Err(e) => panic!("{}: {e}", corpus_path().display()),
    };
    let corpus = parse_corpus(data).expect("corpus");
    let rec = corpus.find(hash).expect("CS_SortRayTiles is in the corpus");
    let spec = spec_for(hash);
    let pr = prepare(
        &corpus,
        &rec,
        spec.layout,
        cpu_compute_caps(),
    )
    .expect("translation admitted");
    let f = build_fixture_with_provenance(spec, &pr.resources, &pr.views(), 1, 0).expect("fixture");
    assert_eq!(f.texel_format(LIST_BINDING), Some(vk::Format::R32G32B32A32_UINT));
    let lists: Vec<(String, Policy, usize)> = out_regions(spec, &f).into_iter().filter(|r| r.policy != Policy::Exact).map(|r| (r.name, r.policy, r.len)).collect();
    assert_eq!(lists.len(), 2, "{lists:?}");
    for (name, policy, len) in &lists {
        assert!(matches!(policy, Policy::RadixRuns { elem: 16, count: SORTED_WORDS, .. }), "{name}: {policy:?}");
        assert!(*len >= SORTED_WORDS * 16, "{name}: a {len}-byte region cannot hold {SORTED_WORDS} 16-byte elements (3,200 bytes)");
    }
}

#[test]
fn a_remapped_replacement_proves_its_reads_and_is_held_to_its_translations_views() {
    let hash = 0x1aa2_47ed_3653_b616;
    let path = replace_dir().join(format!("{hash:016x}.compute.spv"));
    let (Ok(_), Ok(data)) = (std::fs::metadata(&path), std::fs::read(corpus_path())) else {
        eprintln!("skipped: {} or the corpus is absent", path.display());
        return;
    };
    let corpus = parse_corpus(data).expect("corpus");
    let rec = corpus.find(hash).expect("the water tiles program is in the corpus");
    let loaded = load_replacement(&ReplacementFile { hash, stage: "compute".into(), path }, false).unwrap_or_else(|f| panic!("{f:?}"));
    let pr = prepare(&corpus, &rec, Layout::TABLES, cpu_compute_caps()).expect("translation admitted");
    let rep = replaced_module(&pr.w64, loaded.code, loaded.interface.as_ref(), &loaded.user_reads).unwrap_or_else(|e| panic!("{e}"));
    let tables = table_slots(&[&pr.w32, &pr.w64, &rep]);
    let push = |dword: u32| {
        let index = dword.checked_sub((PC_USER_DATA / 4) as u32);
        match index.and_then(|i| rep.user_data.iter().find(|u| u.index == i)) {
            Some(u) if u.root == RootType::Table => tables.iter().position(|&t| t == u.slot).map_or(Sym::Invalid, Sym::table),
            Some(_) => Sym::Const(0),
            None => Sym::Dynamic,
        }
    };
    let arms: Vec<Arm> = set0_accesses(&rep.spirv, &push, Layout::TABLES).into_iter().flat_map(|a| a.arms).collect();
    assert!(arms.iter().any(|a| matches!(a, Arm::Table { .. })), "the inline checked tables reads resolve to table entries");
    assert!(arms.iter().all(|a| !matches!(a, Arm::UnknownDirect | Arm::Ambiguous)), "{arms:?}");
    let refused = build_fixture_bound_with_provenance(&REPLACE_SPEC, &pr.resources, &pr.views(), &[FixtureShader::External(&rep)], 1, 0).err().expect("the replacement's incompatible view reads are refused");
    assert!(refused.contains("set-0 binding") && refused.contains("no view type") && refused.contains("[F113]"), "{refused}");
}

fn rt_job_layout(hash: u64, f: &Fixture, rep: &SpirvShader) -> Result<(), String> {
    let ensure = |ok: bool, what: String| if ok { Ok(()) } else { Err(format!("{hash:016x}: {what}")) };
    let b5 = f.set0_bindings().into_iter().find(|b| b.binding == 5).ok_or_else(|| format!("{hash:016x}: missing TLAS binding 5"))?;
    ensure(b5.ty == vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, format!("TLAS binding 5 has type {:?}", b5.ty))?;
    ensure(b5.slots.len() == TLAS_SLOTS, format!("TLAS binding has {} slots", b5.slots.len()))?;
    ensure(b5.slots[NULL_SLOT as usize] == Set0Desc::Null, "TLAS null slot is bound".into())?;
    for slot in 1..TLAS_SLOTS {
        ensure(b5.slots[slot] == Set0Desc::Accel, format!("TLAS slot {slot} is {:?}", b5.slots[slot]))?;
    }
    let job = f.job(rep);
    for k in 0..4usize {
        let at = ROOT_OFF_RTAS_SLOTS as usize + 4 * k;
        ensure(u32::from_le_bytes(job.buffers[B_ROOT][at..at + 4].try_into().unwrap()) == 1, format!("ROOT_OFF_RTAS_SLOTS[{k}]"))?;
        ensure(
            job.ptrs.iter().any(|p| p.buf == B_ROOT && p.at == ROOT_OFF_INSTANCES as usize + 16 * k && p.target == B_RT_INSTANCES && p.offset == 0 && p.size == Some(16)),
            format!("missing ROOT_OFF_INSTANCES[{k}] pointer"),
        )?;
    }
    ensure(
        job.ptrs
            .iter()
            .any(|p| p.buf == B_GLOBALS && p.at == GLOBAL_OFF_RT_COUNTS as usize && p.target == B_SINK && p.offset == 0 && p.size == Some(job.buffers[B_SINK].len() as u32)),
        "missing GLOBAL_OFF_RT_COUNTS pointer".into(),
    )?;
    ensure(!job.buffers[B_SINK].is_empty(), "empty RT count sink".into())?;
    let expected_instances: Vec<u8> = [0u32, u32::MAX, u32::MAX, u32::MAX].iter().flat_map(|w| w.to_le_bytes()).collect();
    ensure(job.buffers[B_RT_INSTANCES] == expected_instances, "B_RT_INSTANCES".into())?;
    let expected_pool: Vec<u8> = [1u32, 0, 1, 0.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 4.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 4.0f32.to_bits(), 0.0f32.to_bits()]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    ensure(job.buffers[B_RT_POOL] == expected_pool, "B_RT_POOL".into())?;
    ensure(
        job.ptrs
            .iter()
            .any(|p| p.buf == B_GLOBALS && p.at == GLOBAL_OFF_POOL as usize && p.target == B_RT_POOL && p.offset == 0 && p.size == Some(expected_pool.len() as u32)),
        "missing GLOBAL_OFF_POOL pointer".into(),
    )
}

/// The §4.0 producer contract over a tables buffer: the reserved empty table at word 0, and before every bound root a tagged length covering the entries it serves.
fn table_words_abi_errors(words: &[u32], roots: &[(u32, Vec<u32>)]) -> Vec<String> {
    use vesuvite_shader::{TABLE_HEADER_LEN_MASK, TABLE_HEADER_TAG, TABLE_HEADER_TAG_MASK};
    let mut errs = Vec::new();
    if words.first() != Some(&TABLE_HEADER_TAG) {
        errs.push(format!("word 0 is {:#010x?}, not the empty table {TABLE_HEADER_TAG:#010x}", words.first()));
    }
    for (root, entries) in roots {
        let s = (root >> 5) as usize;
        if *root == 0 {
            continue;
        }
        if root & 31 != 0 || s == 0 || s - 1 >= words.len() {
            errs.push(format!("root {root:#x} is misaligned or outside the {}-word buffer", words.len()));
            continue;
        }
        let header = words[s - 1];
        if header & TABLE_HEADER_TAG_MASK != TABLE_HEADER_TAG {
            errs.push(format!("root {root:#x}: word {} is {header:#010x}, not a tagged header", s - 1));
            continue;
        }
        let len = header & TABLE_HEADER_LEN_MASK;
        if s + len as usize > words.len() {
            errs.push(format!("root {root:#x}: header length {len} runs past the {}-word buffer", words.len()));
        }
        if let Some(e) = entries.iter().find(|&&e| e >= len) {
            errs.push(format!("root {root:#x}: entry {e} is outside the header length {len}"));
        }
    }
    errs
}

fn table_abi_errors(f: &Fixture, s: &SpirvShader) -> Vec<String> {
    let job = f.job(s);
    let words: Vec<u32> = job.buffers[B_TABLES].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let roots: Vec<(u32, Vec<u32>)> = f
        .tables
        .iter()
        .map(|&slot| (f.ud_value(RootType::Table, slot, 0), f.regions.iter().filter(|r| r.table == slot).map(|r| r.entry).collect()))
        .collect();
    table_words_abi_errors(&words, &roots)
}

#[test]
fn table_abi_check_rejects_untagged_misaligned_and_short_tables() {
    use vesuvite_shader::{TABLE_EMPTY_ROOT, TABLE_HEADER_TAG};
    let mut words = vec![TABLE_HEADER_TAG, TABLE_HEADER_TAG | 4, 10, 11, 12, 13];
    let root = 2 << 5;
    assert!(table_words_abi_errors(&words, &[(root, vec![0, 3]), (TABLE_EMPTY_ROOT, vec![]), (0, vec![7])]).is_empty());
    assert!(table_words_abi_errors(&words, &[(root, vec![4])]).iter().any(|e| e.contains("outside the header length 4")));
    assert!(table_words_abi_errors(&words, &[(root | 1, vec![0])]).iter().any(|e| e.contains("misaligned")));
    assert!(table_words_abi_errors(&words, &[(64 << 5, vec![0])]).iter().any(|e| e.contains("outside the 6-word buffer")));
    assert!(table_words_abi_errors(&words, &[(3 << 5, vec![0])]).iter().any(|e| e.contains("not a tagged header")), "a direct-heap value landing on an entry");
    words[1] = TABLE_HEADER_TAG | 9;
    assert!(table_words_abi_errors(&words, &[(root, vec![0])]).iter().any(|e| e.contains("runs past")));
    words[0] = 7;
    assert!(table_words_abi_errors(&words, &[]).iter().any(|e| e.contains("not the empty table")));
}

fn load_cpu_rt_inputs(dir: &Path, corpus_file: &Path, strict: bool) -> Result<Option<(Vec<ReplacementFile>, Vec<u8>)>, String> {
    match std::fs::metadata(dir) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !strict => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", dir.display())),
    }
    let files = list_replacements(dir)?;
    let data = match std::fs::read(corpus_file) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !strict => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", corpus_file.display())),
    };
    Ok(Some((files, data)))
}

#[test]
fn cpu_rt_input_loader_skips_only_not_found_when_unstrict() {
    let base = std::env::temp_dir().join(format!("vesuvite-cpu-rt-inputs-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let missing = base.join("missing");
    let reg_file = base.join("file.bin");
    std::fs::write(&reg_file, b"x").unwrap();
    assert_eq!(load_cpu_rt_inputs(&missing, &reg_file, false), Ok(None));
    assert!(load_cpu_rt_inputs(&missing, &reg_file, true).is_err());
    assert_eq!(load_cpu_rt_inputs(&base, &missing, false), Ok(None));
    assert!(load_cpu_rt_inputs(&base, &missing, true).is_err());
    assert!(load_cpu_rt_inputs(&reg_file, &reg_file, false).is_err(), "non-directory replace dir must fail even when unstrict");
    assert!(load_cpu_rt_inputs(&base, &base, false).is_err(), "unreadable/directory corpus file must fail even when unstrict");
    std::fs::remove_dir_all(&base).unwrap();
}

/// One runtime fixture of the CPU census: what the GPU run would dispatch for `(hash, variant, seed)`.
#[derive(Debug)]
struct CensusRow {
    category: RtCategory,
    fixture_built: bool,
    tlas_bound: bool,
    table_abi: Vec<String>,
    fate: Result<(), Fate>,
}

/// The CPU census of every RT replacement, keyed `(rf.hash, variant_idx, seed)` from `spec_for(rf.hash).seeds`.
#[derive(Debug, Default)]
struct RtCensus {
    rows: BTreeMap<(u64, usize, u64), CensusRow>,
    rt_hashes: BTreeSet<u64>,
    categories: BTreeMap<RtCategory, usize>,
    origins: BTreeMap<u64, Vec<Origin>>,
    f117: usize,
    prep_failures: Vec<String>,
}

fn rt_cpu_census(corpus: &Corpus, files: &[ReplacementFile]) -> RtCensus {
    let mut census = RtCensus::default();
    for rf in files.iter().filter(|rf| rf.stage == "compute") {
        let loaded = match load_replacement(rf, false) {
            Ok(l) => l,
            Err(fate) => {
                census.prep_failures.push(format!("{:016x}: load: {fate:?}", rf.hash));
                continue;
            }
        };
        if !loaded.is_rt {
            continue;
        }
        census.rt_hashes.insert(rf.hash);
        census.f117 += usize::from(loaded.deriv_caps.any());
        let spec = spec_for(rf.hash);
        let prep = match prepare_replacement(corpus, rf, loaded, spec.layout, cpu_compute_caps()) {
            Ok(p) => p,
            Err((cat, skip, why)) => {
                census.prep_failures.push(format!("{:016x}: prepare ({cat:?}, {skip:?}): {why}", rf.hash));
                continue;
            }
        };
        let category = prep.category();
        *census.categories.entry(category).or_default() += 1;
        census.origins.insert(rf.hash, prep.origins().to_vec());
        for (variant, &seed) in spec.seeds.iter().enumerate() {
            let (built, programs): (Result<Fixture, String>, Vec<&SpirvShader>) = match &prep {
                PreparedReplacement::NativeVsReplacement { resources, w32, w32_provenance, w64, w64_provenance, rep, .. } => (
                    build_fixture_bound_with_provenance(
                        spec,
                        resources,
                        &[FixtureShader::V2(w32, w32_provenance), FixtureShader::V2(w64, w64_provenance)],
                        &[FixtureShader::External(rep)],
                        seed,
                        variant,
                    ),
                    vec![rep, w64],
                ),
                PreparedReplacement::CrossGpuReplacement { resources, rep, .. } => (build_fixture_with_provenance(spec, resources, &[FixtureShader::External(rep)], seed, variant), vec![rep]),
            };
            let row = match built {
                Err(e) => CensusRow { category, fixture_built: false, tlas_bound: false, table_abi: Vec::new(), fate: Err(Fate::Failed(format!("fixture: {e}"))) },
                Ok(f) => {
                    let tlas = programs.iter().try_for_each(|p| rt_job_layout(rf.hash, &f, p));
                    CensusRow { category, fixture_built: true, tlas_bound: tlas.is_ok(), table_abi: table_abi_errors(&f, programs[0]), fate: tlas.map_err(Fate::Failed) }
                }
            };
            census.rows.insert((rf.hash, variant, seed), row);
        }
    }
    census
}

/// Every key is a loaded RT replacement's real hash (never the sentinel 0) with exactly its runtime seeds, and no row is a skip.
fn census_key_errors(c: &RtCensus) -> Vec<String> {
    let mut errs = Vec::new();
    let mut seeds_by_hash = BTreeMap::<u64, Vec<(usize, u64)>>::new();
    for (&(hash, variant, seed), row) in &c.rows {
        if hash == REPLACE_SPEC.hash {
            errs.push(format!("key ({hash:#x}, {variant}, {seed}) uses the sentinel spec hash"));
        }
        if !c.rt_hashes.contains(&hash) {
            errs.push(format!("key ({hash:016x}, {variant}, {seed}) is not a loaded RT replacement"));
        }
        if let Err(Fate::Skipped(why)) = &row.fate {
            errs.push(format!("key ({hash:016x}, {variant}, {seed}) is an unlisted skip: {why}"));
        }
        seeds_by_hash.entry(hash).or_default().push((variant, seed));
    }
    for &hash in &c.rt_hashes {
        let want: Vec<(usize, u64)> = spec_for(hash).seeds.iter().copied().enumerate().collect();
        let got = seeds_by_hash.get(&hash).cloned().unwrap_or_default();
        if got != want {
            errs.push(format!("{hash:016x}: census (variant, seed) {got:?} != runtime {want:?}"));
        }
    }
    errs
}

fn shared_rt_census() -> Option<&'static RtCensus> {
    static CENSUS: std::sync::OnceLock<Option<RtCensus>> = std::sync::OnceLock::new();
    CENSUS
        .get_or_init(|| {
            let strict = env_on("VSV_ORACLE_REQUIRE_CORPUS");
            let (dir, corpus_file) = (replace_dir(), corpus_path());
            let Some((files, data)) = load_cpu_rt_inputs(&dir, &corpus_file, strict).unwrap_or_else(|e| panic!("failed to load CPU RT inputs: {e}")) else {
                eprintln!("CPU RT census: skipped, {} or {} absent", dir.display(), corpus_file.display());
                return None;
            };
            Some(rt_cpu_census(&parse_corpus(data).expect("corpus"), &files))
        })
        .as_ref()
}

struct Bound {
    hash: u64,
    sidecar: Vec<UserData>,
    reads: BTreeSet<u32>,
    rep: Result<SpirvShader, String>,
}

/// Every compute replacement prepared under the selected compiler, as the GPU run binds it.
fn bound_replacements() -> Option<&'static [Bound]> {
    static BOUND: std::sync::OnceLock<Option<Vec<Bound>>> = std::sync::OnceLock::new();
    BOUND
        .get_or_init(|| {
            let strict = env_on("VSV_ORACLE_REQUIRE_CORPUS");
            let (files, data) = load_cpu_rt_inputs(&replace_dir(), &corpus_path(), strict).unwrap_or_else(|e| panic!("{e}"))?;
            let corpus = parse_corpus(data).expect("corpus");
            let bound = files.iter().filter(|rf| rf.stage == "compute").map(|rf| {
                let loaded = load_replacement(rf, false).unwrap_or_else(|f| panic!("{:016x}: {f:?}", rf.hash));
                let sidecar = loaded.interface.as_ref().map_or_else(Vec::new, |f| f.user.clone());
                let reads = loaded.user_reads.clone();
                let rep = prepare_replacement(&corpus, rf, loaded, spec_for(rf.hash).layout, cpu_compute_caps()).map(|p| match p {
                    PreparedReplacement::NativeVsReplacement { rep, .. } | PreparedReplacement::CrossGpuReplacement { rep, .. } => rep,
                });
                Bound { hash: rf.hash, sidecar, reads, rep: rep.map_err(|(_, _, why)| why) }
            });
            let bound: Vec<Bound> = bound.collect();
            Some(bound)
        })
        .as_deref()
}

#[test]
fn the_02737aba_replacement_reads_its_pinned_host_words_under_either_compiler() {
    use vesuvite_shader::emit::{USER_MEMORY_BASE, USER_VIEW_ADDRESS};
    let Some(all) = bound_replacements() else { return };
    let b = all.iter().find(|b| b.hash == 0x0273_7aba_304c_298a).expect("02737aba is a replacement");
    let rep = b.rep.as_ref().unwrap_or_else(|e| panic!("{e}"));
    let ud = |index, slot, root, dword| UserData { index, slot, root, dword };
    assert_eq!(
        rep.user_data,
        [
            ud(4, 0, RootType::Table, 0),
            ud(5, 1, RootType::Table, 0),
            ud(6, 0, RootType::Other(USER_GROUP_BASE), 0),
            ud(7, 1, RootType::Other(USER_VIEW_ADDRESS), 0),
            ud(8, 1, RootType::Other(USER_VIEW_ADDRESS + 1), 0),
            ud(9, 0, RootType::Other(USER_MEMORY_BASE), 0),
        ],
        "under {:?}",
        selected_compiler()
    );
    assert_eq!(b.reads, BTreeSet::from([4, 5, 6]), "its code reads the tables and the group base");
}

#[test]
fn every_replacement_reads_only_dwords_bound_by_the_console_layout_and_its_sidecar() {
    let Some(all) = bound_replacements() else { return };
    let mut misbound = Vec::new();
    let mut refused = Vec::new();
    let mut checked = 0usize;
    for b in all {
        match &b.rep {
            Err(why) if why.contains("user data") => misbound.push(format!("{:016x}: {why}", b.hash)),
            Err(why) => refused.push(format!("{:016x}: {why}", b.hash)),
            Ok(rep) => {
                checked += 1;
                let mut host: Vec<UserData> = rep.user_data.iter().copied().filter(|u| matches!(u.root, RootType::Other(_))).collect();
                let mut want = b.sidecar.clone();
                host.sort_by_key(|u| u.index);
                want.sort_by_key(|u| u.index);
                if host != want {
                    misbound.push(format!("{:016x}: host words {host:?}, its sidecar pins {want:?}", b.hash));
                }
                let unbound: Vec<u32> = b.reads.iter().copied().filter(|&r| !rep.user_data.iter().any(|u| u.index == r)).collect();
                if !unbound.is_empty() {
                    misbound.push(format!("{:016x}: reads unbound user-data dwords {unbound:?}", b.hash));
                }
            }
        }
    }
    eprintln!("{checked} replacements bound under {:?}; not prepared (translation refused): {refused:#?}", selected_compiler());
    assert!(misbound.is_empty(), "{misbound:#?}");
    assert!(checked >= 60, "only {checked} replacements were prepared");
}

#[test]
fn all_rt_replacements_load_remap_validate_and_bind_tlas_on_cpu() {
    let Some(c) = shared_rt_census() else { return };
    let failed: Vec<String> = c.rows.iter().filter_map(|((h, v, s), r)| r.fate.as_ref().err().map(|f| format!("{h:016x} variant {v} seed {s}: {f:?}"))).collect();
    let cat = |k| c.categories.get(&k).copied().unwrap_or(0);
    eprintln!(
        "CPU RT census: {} keys over {} RT replacements; host={} bvh={} standalone={} f117_cap={}",
        c.rows.len(),
        c.rt_hashes.len(),
        cat(RtCategory::RtHostVsNative),
        cat(RtCategory::RtBvhCrossGpu),
        cat(RtCategory::RtStandaloneCrossGpu),
        c.f117
    );
    assert!(c.prep_failures.is_empty(), "{:#?}", c.prep_failures);
    assert!(failed.is_empty(), "{failed:#?}");
    assert!(c.rows.values().all(|r| r.fixture_built && r.tlas_bound));
    let members = |k: RtCategory| c.rows.iter().filter(|(_, r)| r.category == k).map(|((h, _, _), _)| format!("{h:016x}")).collect::<BTreeSet<_>>();
    let expected = EXPECTED_RT_COHORT;
    assert_eq!(cat(RtCategory::RtHostVsNative), expected.host_vs_native, "host-vs-native: {:?}", members(RtCategory::RtHostVsNative));
    assert_eq!(cat(RtCategory::RtBvhCrossGpu), expected.bvh_cross_gpu, "bvh cross-GPU: {:?}", members(RtCategory::RtBvhCrossGpu));
    assert_eq!(cat(RtCategory::RtStandaloneCrossGpu), expected.standalone_cross_gpu, "standalone: {:?}", members(RtCategory::RtStandaloneCrossGpu));
    assert!(c.rows.values().all(|r| r.category.is_rt()));
}

#[test]
fn cpu_census_keys_are_real_hashes_with_runtime_seeds() {
    assert_eq!(REPLACE_SPEC.seeds, [1, 7], "the default runtime variants");
    let Some(c) = shared_rt_census() else { return };
    assert_eq!(c.rt_hashes.len(), EXPECTED_RT_COHORT.total());
    let errs = census_key_errors(c);
    assert!(errs.is_empty(), "{errs:#?}");
    let seeds: BTreeSet<u64> = c.rows.keys().map(|k| k.2).collect();
    assert_eq!(seeds, BTreeSet::from([1, 7]), "every RT replacement runs the default spec's seeds");
}

#[test]
fn census_key_check_rejects_sentinel_hash_stale_seeds_and_unlisted_skips() {
    let row = |fate| CensusRow { category: RtCategory::RtBvhCrossGpu, fixture_built: true, tlas_bound: true, table_abi: Vec::new(), fate };
    let hash = 0x0873_f80d_d84a_3c5c;
    let good = || {
        let mut c = RtCensus { rt_hashes: BTreeSet::from([hash]), ..Default::default() };
        c.rows.insert((hash, 0, 1), row(Ok(())));
        c.rows.insert((hash, 1, 7), row(Ok(())));
        c
    };
    assert!(census_key_errors(&good()).is_empty());
    let mut stale = good();
    stale.rows.remove(&(hash, 1, 7));
    stale.rows.insert((hash, 1, 2), row(Ok(())));
    assert!(census_key_errors(&stale).iter().any(|e| e.contains("!= runtime")), "the stale (1, 2) audit seed");
    let mut sentinel = good();
    sentinel.rows.insert((REPLACE_SPEC.hash, 0, 1), row(Ok(())));
    assert!(census_key_errors(&sentinel).iter().any(|e| e.contains("sentinel")));
    let mut skipped = good();
    skipped.rows.insert((hash, 1, 7), row(Err(Fate::Skipped("ray query".into()))));
    assert!(census_key_errors(&skipped).iter().any(|e| e.contains("unlisted skip")));
    let mut missing = good();
    missing.rt_hashes.insert(0x0e64_f14f_ae06_0d04);
    assert!(census_key_errors(&missing).iter().any(|e| e.contains("0e64f14fae060d04")), "a loaded replacement with no keys");
}

#[test]
fn census_consoles_follow_the_selector_and_replacements_stay_dxc() {
    let Some(c) = shared_rt_census() else { return };
    let selected = selected_compiler();
    for (hash, origins) in &c.origins {
        assert_eq!(origins.last(), Some(&Origin::Dxc), "{hash:016x}: the imported replacement keeps DXC provenance: {origins:?}");
        assert_eq!(origins.iter().filter(|o| **o == Origin::Dxc).count(), 1, "{hash:016x}: {origins:?}");
        for o in &origins[..origins.len() - 1] {
            assert_eq!(*o, Origin::Console(selected), "{hash:016x}: console translations come from the selected compiler, never a retry: {origins:?}");
        }
    }
    let standalone = c.rows.iter().filter(|(_, r)| r.category == RtCategory::RtStandaloneCrossGpu).map(|(k, _)| k.0).collect::<BTreeSet<_>>();
    assert!(standalone.iter().all(|h| c.origins[h] == [Origin::Dxc]), "a standalone replacement dispatches no console program");
}

/// The RT cross-GPU replacements that wrote 0 on both GPUs under the default spec (Wave 6X-R2).
const RT_UNTOUCHED: [u64; 30] = [
    0x0873_f80d_d84a_3c5c, 0x08e5_0a38_1bf0_a55d, 0x0fa0_a1fc_b90a_8d21, 0x1250_dc06_56b3_c091, 0x1782_9ac7_1aab_4e8d, 0x2219_25bf_9ed4_e06e,
    0x22f3_f0f7_4693_bff9, 0x381e_f164_94cc_782d, 0x41d9_4341_5588_0e8a, 0x47c4_6db3_87f3_0d7e, 0x51ad_a146_938b_49a2, 0x534b_3645_dd34_4ab2,
    0x645f_9200_02a6_a43f, 0x693d_1d78_7d4a_22eb, 0x6d7f_e774_5ab9_c6d8, 0x7ec1_22fc_9eed_f367, 0x8137_8347_8ebb_80e6, 0xa1b2_0bc4_7e3c_9597,
    0xa41f_0b55_3a07_e79d, 0xa74a_0746_279f_960d, 0xafee_a48b_bb99_13ad, 0xb0f7_1128_0e29_8008, 0xb58e_b3ca_6ee4_6427, 0xbe1e_7049_f0bd_75d0,
    0xbe59_cd59_3738_e557, 0xc446_97c4_f620_d86e, 0xcaf9_6a32_2914_5fa6, 0xe8c9_6235_8d86_2e3f, 0xfb51_5ca9_5d69_4c18, 0xffd9_788b_a9fe_c033,
];
type GateFixture = Result<(Fixture, SpirvShader), String>;

fn gate_fixtures() -> Option<&'static BTreeMap<u64, GateFixture>> {
    static FIXTURES: std::sync::OnceLock<Option<BTreeMap<u64, GateFixture>>> = std::sync::OnceLock::new();
    FIXTURES
        .get_or_init(|| {
            let strict = env_on("VSV_ORACLE_REQUIRE_CORPUS");
            let (files, data) = load_cpu_rt_inputs(&replace_dir(), &corpus_path(), strict).unwrap_or_else(|e| panic!("{e}"))?;
            let corpus = parse_corpus(data).expect("corpus");
            let build = |hash: u64| -> GateFixture {
                let rf = files.iter().find(|rf| rf.hash == hash && rf.stage == "compute").ok_or("no compute replacement")?;
                let spec = spec_for(hash);
                let loaded = load_replacement(rf, false).map_err(|f| format!("load: {f:?}"))?;
                let rep = match prepare_replacement(&corpus, rf, loaded, spec.layout, cpu_compute_caps()).map_err(|(c, _, why)| format!("prepare ({c:?}): {why}"))? {
                    PreparedReplacement::CrossGpuReplacement { resources, rep, .. } => (build_fixture_with_provenance(spec, &resources, &[FixtureShader::External(&rep)], spec.seeds[0], 0)?, rep),
                    PreparedReplacement::NativeVsReplacement { .. } => return Err("not a cross-GPU replacement".into()),
                };
                Ok(rep)
            };
            Some(RT_UNTOUCHED.iter().map(|&h| (h, build(h))).collect())
        })
        .as_ref()
}

fn gate_region(f: &Fixture, table: u8, entry: u32) -> &[u8] {
    let r = f.regions.iter().find(|r| r.table == table && r.entry == entry).unwrap_or_else(|| panic!("no region t{table}e{entry}"));
    &f.arena[r.offset..r.offset + r.len]
}

fn gate_slot(f: &Fixture, table: u8, entry: u32) -> u32 {
    f.regions.iter().find(|r| r.table == table && r.entry == entry).map(|r| r.slot).unwrap_or_else(|| panic!("no region t{table}e{entry}"))
}

fn le_word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

/// The bytes per element of the texel view the fixture binds at `table` `entry`.
fn view_stride(f: &Fixture, table: u8, entry: u32) -> Result<usize, String> {
    let slot = gate_slot(f, table, entry);
    let format = [3, 6].into_iter().find_map(|b| f.texel_format_at(b, slot)).ok_or_else(|| format!("t{table}e{entry}: no texel view bound"))?;
    Ok(JobImage::texel_bytes(format) as usize)
}

/// Elements the texel view bound at `table` `entry` holds: what a typed store index must stay below.
fn view_len(f: &Fixture, table: u8, entry: u32) -> Result<usize, String> {
    Ok(gate_region(f, table, entry).len() / view_stride(f, table, entry)?)
}

/// Dword `w` of element `i` of the texel view the fixture binds at `table` `entry`.
fn view_word(f: &Fixture, table: u8, entry: u32, i: usize, w: usize) -> Result<u32, String> {
    let region = gate_region(f, table, entry);
    let at = i * view_stride(f, table, entry)? + 4 * w;
    if at + 4 > region.len() {
        return Err(format!("t{table}e{entry} element {i} dword {w} is past its {}-byte region", region.len()));
    }
    Ok(le_word(region, at))
}

/// Element `i` of the texel view the fixture binds at `table` `entry`, at that view's element size.
fn view_element(f: &Fixture, table: u8, entry: u32, i: usize) -> Result<u32, String> {
    view_word(f, table, entry, i, 0)
}

/// What IrradianceCache_GatherVBuffer's stores depend on, in the built fixture (b58eb3ca / a74a0746).
struct IrradianceInputs {
    records: Vec<[u32; 2]>,
    grid: [u32; 2],
    origin: [u32; 3],
    range: [u32; 2],
    flags: Vec<u32>,
    stores: Vec<(u32, usize)>,
    image: [u32; 2],
}

fn irradiance_inputs(f: &Fixture) -> Result<IrradianceInputs, String> {
    let elements = |entry, words: usize| (0..RT_ELEMS).map(|i| (0..words).map(|w| view_word(f, RT_TABLE, entry, i, w)).collect::<Result<Vec<_>, _>>()).collect::<Result<Vec<_>, _>>();
    let words_at = |table, entry, at: usize, n: usize| -> Vec<u32> { (0..n).map(|k| le_word(gate_region(f, table, entry), at + 4 * k)).collect() };
    let image = gate_image(f, 1, RT_TABLE, RT_PROBE_IMAGE).ok_or("no binding-1 image at the probe store entry")?;
    Ok(IrradianceInputs {
        records: elements(RT_PROBE_RECORDS, 2)?.into_iter().map(|w| [w[0], w[1]]).collect(),
        grid: words_at(RT_TILE_TABLE, RT_PROBE_GRID_VIEW, RT_PROBE_GRID_AT, 2).try_into().unwrap(),
        origin: words_at(RT_TABLE, RT_PROBE_VIEWS, RT_PROBE_ORIGIN_AT, 3).try_into().unwrap(),
        range: words_at(RT_TABLE, RT_PROBE_VIEWS, RT_PROBE_RANGE_AT, 2).try_into().unwrap(),
        flags: (0..RT_ELEMS).map(|i| view_word(f, RT_TILE_TABLE, RT_PROBE_FLAGS, i, 0)).collect::<Result<_, _>>()?,
        stores: [RT_PROBE_RADIANCE, RT_PROBE_RAYS, RT_PROBE_LANES, RT_PROBE_ROWS].into_iter().map(|e| Ok((e, view_len(f, RT_TABLE, e)?))).collect::<Result<_, String>>()?,
        image: [f.images[image].0.mip_extent(0)[0], f.images[image].0.mip_extent(0)[1]],
    })
}

/// Why one of the shader's stores would not land: the conditions on the record, grid, flags and output views that reach and fit them (b58eb3ca lines 427-475 for `_732` and the flag word, 546 for `int(_261) > -1`, 7361-7370 / 7682 / 8155-8194 for the stores).
fn irradiance_gate_errors(g: &IrradianceInputs) -> Vec<String> {
    let mut errs = Vec::new();
    let [a, b] = g.grid;
    if a == 0 || b == 0 {
        return vec![format!("grid extents {:?} hold a zero, which the cell decode divides by", g.grid)];
    }
    for (i, &[x, _]) in g.records.iter().enumerate() {
        if x >> 31 != 0 {
            errs.push(format!("record {i}: word {x:#x} has bit 31 set, so int(x) > -1 skips every store"));
            continue;
        }
        if x >> 29 != 0 {
            errs.push(format!("record {i}: word {x:#x} names a view other than 0, whose origin block this spec does not patch"));
            continue;
        }
        let cell = x & 0x0fff_ffff;
        let at = [cell / (a * b), cell / b % a, cell % b].iter().zip(g.origin).map(|(c, o)| o.wrapping_add(*c)).collect::<Vec<_>>();
        if ((at[0] | at[1] | at[2]) as i32) < 0 || a <= at[0] || a <= at[1] || b <= at[2] {
            errs.push(format!("record {i}: cell {cell} lands at {at:?}, outside the {a}x{b} grid"));
            continue;
        }
        let index = (b * at[1] + at[2] + b * at[0] * a) as usize;
        match g.flags.get(index) {
            Some(flag) if flag & RT_PROBE_RANGE_FLAG != 0 => {}
            Some(flag) => errs.push(format!("record {i}: cell flag {flag:#x} at element {index} lacks bit 29, so the trace range comes from the unpatched distance texture")),
            None => errs.push(format!("record {i}: cell flag element {index} is past the {} patched flags", g.flags.len())),
        }
    }
    if g.range.iter().any(|w| !(f32::from_bits(*w) > 0.0 && f32::from_bits(*w).is_finite())) {
        errs.push(format!("view range words {:?} are not positive finite floats", g.range));
    }
    let rows = |y: u32| (u64::from(y) << 6) + RT_PROBE_LANE_COUNT as u64;
    let top = g.records.iter().map(|r| u64::from(r[1])).max().unwrap_or(0);
    for (entry, name, per) in [(RT_PROBE_RADIANCE, "radiance triples", 3), (RT_PROBE_RAYS, "ray sextets", 6), (RT_PROBE_LANES, "lane words", 1)] {
        let (need, have) = (per * rows(top as u32), g.stores.iter().find(|s| s.0 == entry).map_or(0, |s| s.1 as u64));
        if have < need {
            errs.push(format!("entry {entry} holds {have} elements, but row {top}'s {name} reach {need}: the typed stores past it are dropped"));
        }
    }
    let have = g.stores.iter().find(|s| s.0 == RT_PROBE_ROWS).map_or(0, |s| s.1 as u64);
    if have < top + 1 {
        errs.push(format!("entry {RT_PROBE_ROWS} holds {have} elements, below the row index {top}"));
    }
    let reach = |f: fn(u32) -> u32| 10 + g.records.iter().map(|r| f(r[1])).max().unwrap_or(0);
    let want = [reach(|y| (y & 127) * 10), reach(|y| (y >> 7) * 10)];
    if g.image[0] < want[0] || g.image[1] < want[1] {
        errs.push(format!("probe image is {:?}, below the {want:?} its texel stores reach", g.image));
    }
    errs
}

fn gate_image(f: &Fixture, binding: u32, table: u8, entry: u32) -> Option<usize> {
    f.set0_images.get(&binding).and_then(|v| v[gate_slot(f, table, entry) as usize])
}

fn gate_texel(f: &Fixture, image: usize, x: u32, y: u32) -> u32 {
    let im = &f.images[image].0;
    let [w, _, _] = im.mip_extent(0);
    le_word(&im.texels, (y * w + x) as usize * JobImage::texel_bytes(im.format) as usize)
}

fn mixed_gate(v: u32) -> bool {
    v != u32::MAX && v & 0xa800_0000 == 0x8800_0000
}

fn vbuffer_gate(v: u32) -> bool {
    v != u32::MAX && v >> 31 == 1 && (v >> 29) & 1 == 0
}

/// The set-0 binding and entry of the image each image-gated family reads its gate from (the HLSL's Texture2D / RWTexture2D), and the flag test the spec must make passable.
fn image_gate(spec: &Spec) -> Option<(u32, u32, fn(u32) -> bool)> {
    match spec.name {
        "CS_RaytraceShadows_Mixed" | "RaytraceShadows_Shared" => Some((0, 6, mixed_gate)),
        "RaytraceVBuffer" => Some((1, 20, vbuffer_gate)),
        "RaytraceVBuffer tiles" => Some((1, 19, vbuffer_gate)),
        _ => None,
    }
}

fn gate_fixture(all: &'static BTreeMap<u64, GateFixture>, hash: u64) -> &'static Fixture {
    &all[&hash].as_ref().unwrap_or_else(|e| panic!("{hash:016x}: {e}")).0
}

#[test]
fn every_untouched_rt_replacement_has_a_gate_spec_that_builds_cleanly() {
    let mut errs = Vec::new();
    for &h in &RT_UNTOUCHED {
        if spec_for(h).hash != h {
            errs.push(format!("{h:016x}: no gate spec (fell back to {:?})", spec_for(h).name));
        }
    }
    if let Some(all) = gate_fixtures() {
        for (&h, built) in all {
            let (f, rep) = match built {
                Ok(b) => b,
                Err(e) => {
                    errs.push(format!("{h:016x}: {e}"));
                    continue;
                }
            };
            errs.extend(table_abi_errors(f, rep).into_iter().map(|e| format!("{h:016x}: {e}")));
            for (index, table) in [(4, RT_TILE_TABLE), (5, RT_TABLE)] {
                if !rep.user_data.iter().any(|u| u.index == index && u.root == RootType::Table && u.slot == table) {
                    errs.push(format!("{h:016x}: user dword {index} does not root table {table}: {:?}", rep.user_data));
                }
            }
        }
    }
    assert!(errs.is_empty(), "{errs:#?}");
}

#[test]
fn rt_list_words_address_inside_the_fixture_image() {
    let Some(all) = gate_fixtures() else { return };
    let mut errs = Vec::new();
    let groups = REPLACE_SPEC.groups[0] as usize;
    for &h in &RT_UNTOUCHED {
        let f = gate_fixture(all, h);
        let spec = spec_for(h);
        let mut check = |ok: Result<bool, String>, what: &str| match ok {
            Ok(true) => {}
            Ok(false) => errs.push(format!("{h:016x} {}: {what}", spec.name)),
            Err(e) => errs.push(format!("{h:016x} {}: {what}: {e}", spec.name)),
        };
        let in_image = |w: u32| (w & 0xffff) < RT_EXTENT && (w >> 16) < RT_EXTENT;
        let f32_at = |entry: u32, at: usize| f32::from_bits(le_word(gate_region(f, RT_TABLE, entry), at));
        match spec.name {
            "CS_RaytraceShadows_Mixed" | "RaytraceShadows_Shared" | "RaytraceVBuffer" => {
                for g in 0..groups {
                    let listed = view_element(f, RT_TABLE, RT_LIST_HEADERS, g).and_then(|w| {
                        let (count, base) = ((w >> 27) as usize, (w & 0x07ff_ffff) as usize);
                        if count == 0 {
                            return Ok(false);
                        }
                        (base..base + count).map(|i| view_element(f, RT_TABLE, RT_LIST_PIXELS, i).map(in_image)).try_fold(true, |a, b| Ok(a && b?))
                    });
                    check(listed, &format!("group {g}'s header lists a pixel outside the {RT_EXTENT}x{RT_EXTENT} image"));
                }
            }
            "RaytraceVBuffer tiles" => check((0..RT_ELEMS).map(|i| view_element(f, RT_TABLE, RT_VBUFFER_TILE_LIST, i).map(|w| w == 0)).try_fold(true, |a, b| Ok(a && b?)), "tile origins are not (0, 0)"),
            "RTShadowTrace" | "CS_RTDistantShadowTrace_Tiled" | "RTDistantLODLightShadow" => {
                let [w, hgt, iw, ih] = [0, 4, 8, 12].map(|o| f32_at(RT_VIEWPORT.0, RT_VIEWPORT.1 + o));
                let last = 2.0 * RT_EXTENT as f32 - 0.5;
                check(Ok(w >= RT_EXTENT as f32 && hgt >= RT_EXTENT as f32 && iw > 0.0 && ih > 0.0 && last * iw < 1.0 && last * ih < 1.0), "viewport rejects pixels inside the image");
                if spec.name != "RTDistantLODLightShadow" {
                    let selector = if spec.name == "RTShadowTrace" { RT_SHADOW_SELECTOR } else { RT_DISTANT_SELECTOR };
                    check(Ok(le_word(gate_region(f, RT_TABLE, selector), 0) & 31 == 0), "tile-list selector is not list 0");
                    let bases = gate_region(f, RT_TABLE, RT_TILE_BASES);
                    check(Ok(le_word(bases, 0) == 0 && le_word(bases, 4) > (groups as u32) << 1), "tile list base/count");
                    check((0..RT_ELEMS).map(|i| view_element(f, RT_TILE_TABLE, RT_TILES, i).map(|w| w & 0xffff == 0)).try_fold(true, |a, b| Ok(a && b?)), "tiles are not tile (0, 0)");
                }
            }
            "DeferredGather" | "PPR_Raytrace" => {
                let entry = if spec.name == "DeferredGather" { RT_GATHER_BOUNDS } else { RT_PPR_BOUNDS };
                check(Ok(f32_at(entry, 0) >= RT_EXTENT as f32 && f32_at(entry, 4) >= RT_EXTENT as f32), "bounds reject pixels inside the image");
            }
            "CollisionRaytraced" => check((0..RT_ELEMS).map(|i| view_element(f, RT_TABLE, RT_COLLISION_COUNTS, i).map(|w| w as usize >= groups * 64)).try_fold(true, |a, b| Ok(a && b?)), "record count admits no lane"),
            "IrradianceCache_GatherVBuffer" => match irradiance_inputs(f) {
                Ok(inputs) => errs.extend(irradiance_gate_errors(&inputs).into_iter().map(|e| format!("{h:016x} {}: {e}", spec.name))),
                Err(e) => errs.push(format!("{h:016x} {}: {e}", spec.name)),
            },
            _ => check(Ok(false), "no gate check for this family"),
        }
    }
    assert!(errs.is_empty(), "{errs:#?}");
}

#[test]
fn rt_gate_texels_can_pass_their_flag_test() {
    let Some(all) = gate_fixtures() else { return };
    let mut errs = Vec::new();
    let mut checked = 0;
    for &h in &RT_UNTOUCHED {
        let spec = spec_for(h);
        let Some((binding, entry, gate)) = image_gate(spec) else { continue };
        checked += 1;
        let f = gate_fixture(all, h);
        let Some(image) = gate_image(f, binding, RT_TABLE, entry) else {
            errs.push(format!("{h:016x}: no binding-{binding} image at the gate entry {entry}"));
            continue;
        };
        let im = &f.images[image].0;
        if im.mip_extent(0)[..2] != [RT_EXTENT, RT_EXTENT] {
            errs.push(format!("{h:016x}: gate image is {:?}", im.mip_extent(0)));
            continue;
        }
        let pixels = (0..RT_EXTENT).flat_map(|y| (0..RT_EXTENT).map(move |x| (x, y)));
        let passing = pixels.clone().filter(|&(x, y)| gate(gate_texel(f, image, x, y))).count();
        if passing == 0 || passing == pixels.count() {
            errs.push(format!("{h:016x}: {passing} of 256 gate texels pass; want some passing lanes and some controls"));
        }
        if binding == 0 && f.set0_images[&0].iter().enumerate().any(|(s, i)| *i == Some(image) && s as u32 != gate_slot(f, RT_TABLE, entry)) {
            errs.push(format!("{h:016x}: the patched sampled image is shared with another slot"));
        }
        if matches!(spec.name, "CS_RaytraceShadows_Mixed" | "RaytraceShadows_Shared" | "RaytraceVBuffer") {
            let listed = (0..RT_LIST_LANES as usize).filter_map(|i| view_element(f, RT_TABLE, RT_LIST_PIXELS, i).ok()).any(|w| gate(gate_texel(f, image, w & 0xffff, w >> 16)));
            if !listed {
                errs.push(format!("{h:016x}: no listed pixel passes the gate"));
            }
        }
    }
    assert_eq!(checked, 7, "image-gated replacements");
    assert!(errs.is_empty(), "{errs:#?}");
}

/// The fixture's one BLAS triangle (gpu.rs `ensure_rt_scene`), under the identity instance.
const RT_BLAS_TRIANGLE: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]];

/// Where a ray meets the BLAS triangle: its t and the smallest barycentric, the hit's margin from the nearest edge (Moller-Trumbore, both faces).
fn rt_triangle_hit(o: [f64; 3], d: [f64; 3]) -> Option<(f64, f64)> {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let [v0, v1, v2] = RT_BLAS_TRIANGLE;
    let (e1, e2) = (sub(v1, v0), sub(v2, v0));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-12 {
        return None;
    }
    let s = sub(o, v0);
    let u = dot(s, p) / det;
    let q = cross(s, e1);
    let v = dot(d, q) / det;
    Some((dot(e2, q) / det, u.min(v).min(1.0 - u - v)))
}

fn f32_word(f: &Fixture, table: u8, entry: u32, at: usize) -> f32 {
    f32::from_bits(le_word(gate_region(f, table, entry), at))
}

const RT_SHADOW_HASHES: [u64; 2] = [RT_MIXED.hash, RT_SHARED.hash];
const RT_UNJITTERED_HASHES: [u64; 7] =
    [RT_MIXED.hash, RT_SHARED.hash, RT_VBUFFER.hash, 0x41d9_4341_5588_0e8a, 0x6d7f_e774_5ab9_c6d8, RT_VBUFFER_TILES.hash, 0x381e_f164_94cc_782d];

#[test]
fn rt_view_scales_agree_under_every_selector_so_no_lane_is_jittered() {
    let Some(all) = gate_fixtures() else { return };
    let mut errs = Vec::new();
    for h in RT_UNJITTERED_HASHES {
        let f = gate_fixture(all, h);
        for (sel, (a, b)) in [(0, 48), (16, 64), (32, 80)].into_iter().enumerate() {
            let (x, y) = (f32_word(f, RT_TILE_TABLE, RT_VIEW_SCALES, a), f32_word(f, RT_TILE_TABLE, RT_VIEW_SCALES, b));
            if x != y || !x.is_normal() {
                errs.push(format!("{h:016x} {}: selector {sel}'s scale words +{a} {x:e} and +{b} {y:e} differ or are not normal floats, so the uint(round(a * b)) jitter hash runs", spec_for(h).name));
            }
        }
    }
    assert!(errs.is_empty(), "{errs:#?}");
}

/// The first component of texel (x, y) of image `image` as a float, 32-bit or half.
fn rt_first_float(f: &Fixture, image: usize, x: u32, y: u32) -> f64 {
    let im = &f.images[image].0;
    let at = (y * im.mip_extent(0)[0] + x) as usize * JobImage::texel_bytes(im.format) as usize;
    if im.format == vk::Format::R16G16B16A16_SFLOAT { crate::ref_eval::f16_to_f64(u16::from_le_bytes(im.texels[at..at + 2].try_into().unwrap())) } else { f64::from(f32::from_bits(le_word(&im.texels, at))) }
}

const RT_VBUFFER_HASHES: [u64; 5] = [RT_VBUFFER.hash, 0x41d9_4341_5588_0e8a, 0x6d7f_e774_5ab9_c6d8, RT_VBUFFER_TILES.hash, 0x381e_f164_94cc_782d];

/// The reflected ray RaytraceVBuffer traces from pixel (x, y), rebuilt from the fixture's own camera rows, depth and gate texel as the HLSL does (0fa0a1fc `_958`..`_1003`, `_1022`..`_1028`): the view vector V from the camera rows, the octahedral normal N from the gate texel's low 24 bits, I = -V / |V|, d = 2 (I . N) N - I and o = 0.9995 depth V. The variants swap the first two components of o and d together, which the symmetric inputs asserted by the caller make no difference.
fn rt_vbuffer_ray(f: &Fixture, l: &RtVBufferLayout, (x, y): (u32, u32), gate: u32, depth: f64) -> ([f64; 3], [f64; 3]) {
    let m = |at: usize| f32_word(f, RT_TABLE, l.camera, at) as f64;
    let (a, b) = (1.0 - 2.0 * m(80) * (0.5 + y as f64), 2.0 * m(76) * (0.5 + x as f64) - 1.0);
    let v = [m(36) + m(28) * b + m(32) * a, m(24) + m(16) * b + m(20) * a, m(48) + m(40) * b + m(44) * a];
    let oct = |bits: u32| 2.0 * (bits & 4095) as f64 / 4095.0 - 1.0;
    let (ox, oy) = (oct(gate), oct(gate >> 12));
    let z = 1.0 - ox.abs() - oy.abs();
    let fold = (-z).clamp(0.0, 1.0);
    let n = [ox + if ox >= 0.0 { -fold } else { fold }, oy + if oy >= 0.0 { -fold } else { fold }, z];
    let unit = |w: [f64; 3]| {
        let len = w.iter().map(|c| c * c).sum::<f64>().sqrt();
        w.map(|c| c / len)
    };
    let (n, i) = (unit(n), unit(v).map(|c| -c));
    let dot = n[0] * i[0] + n[1] * i[1] + n[2] * i[2];
    (v.map(|c| 0.9995 * depth * c), [0, 1, 2].map(|k| 2.0 * dot * n[k] - i[k]))
}

#[test]
fn rt_vbuffer_rays_are_finite_and_cross_the_blas_clear_of_its_edges() {
    let Some(all) = gate_fixtures() else { return };
    let mut errs = Vec::new();
    for h in RT_VBUFFER_HASHES {
        let (f, spec) = (gate_fixture(all, h), spec_for(h));
        let l = rt_vbuffer_layout(spec.name);
        let (Some(gate), Some(depth)) = (gate_image(f, 1, RT_TABLE, l.gate), gate_image(f, 0, RT_TABLE, l.depth)) else {
            errs.push(format!("{h:016x} {}: no gate or depth image", spec.name));
            continue;
        };
        let m = |at: usize| f32_word(f, RT_TABLE, l.camera, at);
        if m(76) != 0.0 || m(80) != 0.0 || m(36) + m(32) - m(28) != m(24) + m(20) - m(16) {
            errs.push(format!("{h:016x} {}: camera rows give a view vector that moves with the pixel or differs in x and y", spec.name));
        }
        let mut traced = 0;
        for (x, y) in (0..RT_EXTENT).flat_map(|y| (0..RT_EXTENT).map(move |x| (x, y))) {
            let texel = gate_texel(f, gate, x, y);
            if !vbuffer_gate(texel) {
                continue;
            }
            if (texel & 4095) != ((texel >> 12) & 4095) {
                errs.push(format!("{h:016x} {}: pixel ({x}, {y}) normal bits {:#x} differ in x and y", spec.name, texel & 0xff_ffff));
            }
            let depth = rt_first_float(f, depth, x, y);
            let (o, d) = rt_vbuffer_ray(f, &l, (x, y), texel, depth);
            let len = d.iter().map(|c| c * c).sum::<f64>().sqrt();
            match rt_triangle_hit(o, d) {
                Some((t, margin)) if o.iter().chain(&d).all(|c| c.is_finite()) && (len - 1.0).abs() < 1e-6 && d[2] <= -0.5 && depth > 0.0 && t > 0.0 && t < 100.0 && margin >= 0.2 => traced += 1,
                got => errs.push(format!("{h:016x} {}: pixel ({x}, {y}) depth {depth:e} ray {o:?} -> {d:?}: {got:?}, not a finite, steep, in-range hit clear of the triangle's edges", spec.name)),
            }
        }
        if traced == 0 {
            errs.push(format!("{h:016x} {}: no listed pixel passes the gate and traces", spec.name));
        }
    }
    assert!(errs.is_empty(), "{} problem(s), first: {:#?}", errs.len(), &errs[..errs.len().min(6)]);
}

#[test]
fn rt_shadow_rays_leave_the_listed_pixels_and_hit_the_blas_inside_t_max() {
    let Some(all) = gate_fixtures() else { return };
    let mut errs = Vec::new();
    for h in RT_SHADOW_HASHES {
        let f = gate_fixture(all, h);
        let c = |dword: u32| f.constants.get(&(RT_ROOT_CONSTANTS, dword)).copied();
        if c(0) != Some(0) || c(1).is_none_or(|w| w == 0) || c(3).is_none_or(|w| w == 0) {
            errs.push(format!("{h:016x}: root constants {:?} do not select scale 0, the frustum test alone and site 1", f.constants));
        }
        let tmax = c(2).unwrap_or(0) as f64;
        let m = |at: usize| f32_word(f, RT_TABLE, RT_SHADOW_CAMERA, at) as f64;
        if m(76) != 0.0 || m(80) != 0.0 {
            errs.push(format!("{h:016x}: camera pixel scales {} {} are not 0, so the view vector moves with the pixel", m(76), m(80)));
        }
        let view = [-m(16) + m(20) + m(24), -m(28) + m(32) + m(36), -m(40) + m(44) + m(48)];
        let light = [0, 4, 8].map(|o| -(f32_word(f, RT_TABLE, RT_SHADOW_LIGHT.0, RT_SHADOW_LIGHT.1 + o) as f64));
        if (0..16).any(|k| le_word(gate_region(f, RT_TABLE, RT_SHADOW_FRUSTUM.0), RT_SHADOW_FRUSTUM.1 + 4 * k) != 0) {
            errs.push(format!("{h:016x}: the frustum rows are not 0, so a pixel may pass the reprojection test and skip its trace"));
        }
        let (Some(image), Some(depth)) = (gate_image(f, RT_MIXED_GATE.binding, RT_TABLE, RT_MIXED_GATE.entry), gate_image(f, RT_SHADOW_DEPTH_TEXELS.binding, RT_TABLE, RT_SHADOW_DEPTH_TEXELS.entry)) else {
            errs.push(format!("{h:016x}: no gate or depth image"));
            continue;
        };
        let mut traced = 0;
        for i in 0..RT_LIST_LANES as usize {
            let w = view_element(f, RT_TABLE, RT_LIST_PIXELS, i).unwrap_or(u32::MAX);
            let (x, y) = (w & 0xffff, w >> 16);
            if !mixed_gate(gate_texel(f, image, x, y)) {
                continue;
            }
            let record = (3 * x) as usize;
            match view_element(f, RT_TABLE, RT_SHADOW_RECORDS, record) {
                Ok(r) if r & 0x7fff == 0 => {}
                got => errs.push(format!("{h:016x}: pixel ({x}, {y})'s record {record} is {got:?}, not a zero normal offset (t min 0, origin on the view ray)")),
            }
            let z = f32::from_bits(gate_texel(f, depth, x, y)) as f64;
            let origin = view.map(|v| v * z);
            match rt_triangle_hit(origin, light) {
                Some((t, margin)) if t > 0.0 && t < tmax && margin >= 0.2 => traced += 1,
                got => errs.push(format!("{h:016x}: pixel ({x}, {y}) ray {origin:?} -> {light:?} t max {tmax}: {got:?}, not a hit in [0, t max) clear of the triangle's edges")),
            }
        }
        if traced == 0 {
            errs.push(format!("{h:016x}: no listed pixel passes the gate and traces"));
        }
    }
    assert!(errs.is_empty(), "{errs:#?}");
}

#[test]
fn collision_points_simulate_miss_cleanly_and_rewrite_their_alpha_byte() {
    let Some(all) = gate_fixtures() else { return };
    let f = gate_fixture(all, RT_COLLISION.hash);
    let mut errs = Vec::new();
    let sel = f.constants.get(&(RT_ROOT_CONSTANTS, 0)).copied().unwrap_or(u32::MAX) as usize;
    let lanes = REPLACE_SPEC.groups[0] as usize * 64;
    if view_element(f, RT_TABLE, RT_COLLISION_COUNTS, sel).map_or(true, |n| (n as usize) < lanes) {
        errs.push(format!("selector {sel}'s point count admits fewer than the {lanes} lanes"));
    }
    let base = le_word(gate_region(f, RT_TABLE, RT_COLLISION_BASES), sel * 12 + 8) as usize;
    let points = gate_region(f, RT_TABLE, RT_COLLISION_POINTS);
    if (base + lanes) * RT_COLLISION_RECORD_BYTES > points.len() {
        errs.push(format!("records {base}..{} run past the {}-byte point buffer, so their stores are dropped", base + lanes, points.len()));
    }
    let param = |at: usize| le_word(gate_region(f, RT_TABLE, RT_COLLISION_PARAMS), sel * 1420 + at);
    let pf = |at: usize| f32::from_bits(param(at));
    let flags = param(900);
    if pf(896) < 1.0 || flags & 16 == 0 || flags & 15 == 0 || pf(876) != 0.0 || pf(880) != 0.0 || param(1252) != 0 {
        errs.push(format!("parameters +876 {} +880 {} +896 {} +900 {flags:#x} +1252 {}: not every point simulates and traces under a non-zero mask with the alpha rewrite", pf(876), pf(880), pf(896), param(1252)));
    }
    if (0..4).any(|k| le_word(gate_region(f, RT_TABLE, RT_COLLISION_CELL.0), RT_COLLISION_CELL.1 + 4 * k) != 0) {
        errs.push("the cell origin row is not 0, so the ray's origin moves off the start point".into());
    }
    let word = |rec: &[u8], k: usize| le_word(rec, 4 * k);
    for i in base..(base + lanes).min(points.len() / RT_COLLISION_RECORD_BYTES) {
        let rec = &points[i * RT_COLLISION_RECORD_BYTES..(i + 1) * RT_COLLISION_RECORD_BYTES];
        let fw = |k: usize| f32::from_bits(word(rec, k));
        let (life, age) = (fw(16), fw(17));
        if fw(12) == 0.0 || word(rec, 19) & 12 != 0 || !(pf(892) <= age / life) {
            errs.push(format!("record {i}: +48 {} flags {:#x} age {age} life {life}: the point skips its simulation and trace", fw(12), word(rec, 19)));
        }
        if word(rec, 19) & 4 != 0 || word(rec, 13) >> 24 == RT_COLLISION_ALPHA {
            errs.push(format!("record {i}: +52 {:#x} with flags {:#x}: the alpha rewrite leaves its bytes as they were", word(rec, 13), word(rec, 19)));
        }
        let prev = gate_region(f, RT_TABLE, RT_COLLISION_PREVIOUS);
        let from = [0, 1, 2].map(|k| f32::from_bits(le_word(prev, i * 12 + 4 * k)) as f64);
        let to = [0, 1, 2].map(|k| fw(k) as f64);
        let len = ((to[0] - from[0]).powi(2) + (to[1] - from[1]).powi(2) + (to[2] - from[2]).powi(2)).sqrt();
        let d = [0, 1, 2].map(|k| (to[k] - from[k]) / len);
        if len == 0.0 || rt_triangle_hit(from, d).is_some_and(|(t, margin)| t >= -1.0 && t <= len + 1.0 && margin >= -0.25) {
            errs.push(format!("record {i}: the trace {from:?} -> {to:?} comes within a unit of the BLAS triangle, so hit or miss may split between GPUs"));
        }
    }
    assert!(errs.is_empty(), "{errs:#?}");
}

fn irradiance_inputs_as_patched() -> IrradianceInputs {
    let range = 20.0f32.to_bits();
    IrradianceInputs {
        records: vec![[0, 0]; RT_ELEMS],
        grid: [RT_PROBE_GRID; 2],
        origin: [0; 3],
        range: [range; 2],
        flags: vec![RT_PROBE_RANGE_FLAG; RT_ELEMS],
        stores: vec![(RT_PROBE_RADIANCE, 256), (RT_PROBE_RAYS, 512), (RT_PROBE_LANES, 256), (RT_PROBE_ROWS, 256)],
        image: [16, 16],
    }
}

#[test]
fn irradiance_gate_accepts_the_patched_inputs_and_rejects_each_broken_gate() {
    assert_eq!(irradiance_gate_errors(&irradiance_inputs_as_patched()), Vec::<String>::new());
    type Break = fn(&mut IrradianceInputs);
    let breaks: [(&str, Break); 8] = [
        ("bit 31", |g| g.records[3][0] = 0x8000_0000),
        ("view other than 0", |g| g.records[0][0] = 1 << 29),
        ("outside the 8x8 grid", |g| g.origin[1] = RT_PROBE_GRID),
        ("lacks bit 29", |g| g.flags[0] = 0),
        ("positive finite", |g| g.range[1] = f32::NAN.to_bits()),
        ("typed stores past it are dropped", |g| g.records[5][1] = 1),
        ("below the row index", |g| g.stores[3].1 = 0),
        ("texel stores reach", |g| g.image = [9, 16]),
    ];
    for (want, apply) in breaks {
        let mut g = irradiance_inputs_as_patched();
        apply(&mut g);
        let errs = irradiance_gate_errors(&g);
        assert!(errs.iter().any(|e| e.contains(want)), "{want}: {errs:#?}");
    }
    let mut zero = irradiance_inputs_as_patched();
    zero.grid[0] = 0;
    assert!(irradiance_gate_errors(&zero)[0].contains("hold a zero"));
}

#[test]
fn rt_replacement_fixtures_carry_tagged_table_headers() {
    let Some(c) = shared_rt_census() else { return };
    let bad: Vec<String> = c.rows.iter().filter(|(_, r)| !r.table_abi.is_empty()).map(|((h, v, s), r)| format!("{h:016x} variant {v} seed {s}: {}", r.table_abi.join("; "))).collect();
    assert!(c.rows.values().any(|r| r.fixture_built), "no fixture was built");
    assert!(bad.is_empty(), "F264 table ABI:\n{}", bad.join("\n"));
}

#[test]
fn ledger_reports_console_and_dxc_origins() {
    let selected = selected_compiler();
    let mut l = GpuLedger::new("RTX 4090", true, true, None);
    l.record("a", RtCategory::NonRtCompute, false, ShaderOutcome::Compared).origins = vec![Origin::Console(selected), Origin::Console(selected), Origin::Dxc];
    assert!(l.validate().is_empty(), "{:?}", l.validate());
    assert!(l.format_line().contains("Dxc") && l.format_line().contains("Console(V2)"), "{}", l.format_line());
}

#[test]
fn console_translations_are_reused_per_bytes_wave_heap_and_caps() {
    use crate::asm::{op::S_ENDPGM, sopp};
    let bytes = crate::container::container(&[sopp(S_ENDPGM, 0)], 64, 0);
    let caps = cpu_compute_caps();
    // A heap no other test translates under, so the first lookups here are cold.
    let heap = crate::oracle::HeapLimits { view: 977, title: 13 };
    let run = |wave: u32, heap, caps| crate::oracle::with_translator(wave, Some(heap), || translate_cached(crate::oracle::locked_token(), "cache_probe", &bytes, wave, caps));
    let summary = |r: &Result<Provenanced<SpirvShader>, String>| r.as_ref().map(|p| (p.value.spirv.clone(), p.compiler, p.loop_caps.clone())).map_err(Clone::clone);
    let (first, _) = run(64, heap, caps);
    let (again, hit) = run(64, heap, caps);
    assert!(hit, "an identical (bytes, wave, heap, caps) translation must come from the cache");
    assert_eq!(summary(&first), summary(&again));
    let (_, w32_hit) = run(32, heap, caps);
    let (_, w32_again) = run(32, heap, caps);
    assert!(!w32_hit && w32_again, "wave32 is its own cache entry");
    let other_heap = crate::oracle::HeapLimits { view: heap.view + 1, ..heap };
    assert!(!run(64, other_heap, caps).1, "heap limits are part of the key");
    assert!(!run(64, heap, SpirvExtCaps::default()).1, "device caps are part of the key");
}

#[test]
fn worker_translations_run_under_the_lock_token_and_keep_their_compiler() {
    use crate::asm::{op::S_ENDPGM, sopp};
    let bytes = crate::container::container(&[sopp(S_ENDPGM, 0)], 64, 0);
    let results = crate::oracle::with_translator(64, None, || {
        let token = crate::oracle::locked_token();
        crate::gpu::parallel_map(&[0u8; 4], |i, _| translate_already_locked(token, &format!("endpgm{i}"), &bytes, 64, SpirvExtCaps::default()).map(|p| (p.compiler, p.loop_caps.is_some())))
    });
    for r in results {
        assert_eq!(r, Ok((selected_compiler(), true)), "v2 translates the endpgm kernel with loop caps");
    }
}

#[test]
fn a_loaded_replacement_is_labelled_dxc() {
    let dir = replace_dir();
    let path = dir.join("0e64f14fae060d04.compute.spv");
    if !path.exists() {
        assert!(!env_on("VSV_ORACLE_REQUIRE_CORPUS"), "missing {}", path.display());
        eprintln!("skipped: {} absent", path.display());
        return;
    }
    let loaded = load_replacement(&ReplacementFile { hash: 0x0e64_f14f_ae06_0d04, stage: "compute".into(), path }, false).unwrap_or_else(|f| panic!("{f:?}"));
    assert_eq!(loaded.origin, Origin::Dxc);
}

/// F253: the workgroup-counter and tile-acceptance protocols of the six RT replacements, proven on the compiled SPIR-V and modelled in pure Rust.
mod sync_invariants {
    use super::*;

    const OP_NOP: u32 = 0;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_SELECT: u32 = 169;
    const OP_IEQUAL: u32 = 170;
    const OP_CONTROL_BARRIER: u32 = 224;
    const OP_ATOMIC_LOAD: u32 = 227;
    const OP_ATOMIC_STORE: u32 = 228;
    const OP_ATOMIC_IADD: u32 = 234;
    const OP_ATOMIC_XOR: u32 = 242;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_LABEL: u32 = 248;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_CONDITIONAL: u32 = 250;
    const OP_SWITCH: u32 = 251;
    const EXIT_OPS: [u32; 5] = [252, 253, 254, 255, 4416];
    const DECORATION_BUILTIN: u32 = 11;
    const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
    const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
    const STORAGE_WORKGROUP: u32 = 4;
    const SCOPE_WORKGROUP: u32 = 2;
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    const SUB_WIDTH: usize = 32;
    /// Every subgroup's lane 0 adds this to the counter (`InterlockedAdd(..., (WaveGetLaneIndex() == 0u) ? 32u : 0u)`, 07c93bfb:70, f76abe01:114).
    const SUBGROUP_ADD: u32 = 32;

    const SCREEN_PROBES: [u64; 4] = [0xf76a_be01_1ea6_78b3, 0x0f93_82de_7390_1605, 0xca91_c139_2fd0_98a4, 0xd5f6_125b_5272_3fc9];
    const SHADOW_RAYS_FULL: u64 = 0x07c9_3bfb_77fe_cebb;
    const SHADOW_RAYS_QUARTER: u64 = 0x0e64_f14f_ae06_0d04;
    const SCREEN_PROBE_FACTS: SyncFacts = SyncFacts { words: 1027, counter: Some(1026), participants: 64 };
    const SHADOW_FULL_FACTS: SyncFacts = SyncFacts { words: 1155, counter: Some(1154), participants: 64 };
    const SHADOW_QUARTER_FACTS: SyncFacts = SyncFacts { words: 640, counter: None, participants: 32 };

    fn expected_facts(hash: u64) -> SyncFacts {
        match hash {
            SHADOW_RAYS_FULL => SHADOW_FULL_FACTS,
            SHADOW_RAYS_QUARTER => SHADOW_QUARTER_FACTS,
            h if SCREEN_PROBES.contains(&h) => SCREEN_PROBE_FACTS,
            h => panic!("{h:016x} is not a synchronizing replacement"),
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct SyncFacts {
        words: u32,
        counter: Option<u32>,
        participants: u32,
    }

    /// Instruction indices the counter proof rests on, used to derive mutations of a proven module.
    #[derive(Clone, Copy, Debug)]
    struct Sites {
        header_merge: usize,
        chain: Option<usize>,
        store: usize,
        barrier: usize,
        atomic: usize,
    }

    #[derive(Clone)]
    struct Module {
        header: Vec<u32>,
        insts: Vec<Vec<u32>>,
    }

    impl Module {
        fn parse(words: &[u32]) -> Result<Self, String> {
            if words.len() < 5 {
                return Err("module shorter than its header".into());
            }
            let mut insts = Vec::new();
            let mut i = 5;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                if wc == 0 || i + wc > words.len() {
                    return Err(format!("malformed instruction at word {i}"));
                }
                insts.push(words[i..i + wc].to_vec());
                i += wc;
            }
            Ok(Self { header: words[..5].to_vec(), insts })
        }

        fn words(&self) -> Vec<u32> {
            self.header.iter().copied().chain(self.insts.iter().flatten().copied()).collect()
        }
    }

    fn op(inst: &[u32]) -> u32 {
        inst[0] & 0xffff
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Elem {
        Const(u32),
        Dynamic,
    }

    struct Block {
        label: u32,
        end: usize,
        succs: Vec<usize>,
    }

    /// Cooper-Harvey-Kennedy immediate dominators of the graph rooted at `root`; unreachable nodes get None.
    fn idoms(succs: &[Vec<usize>], root: usize) -> Vec<Option<usize>> {
        let n = succs.len();
        let (mut post, mut seen, mut stack) = (Vec::new(), vec![false; n], vec![(root, 0usize)]);
        seen[root] = true;
        while let Some((v, i)) = stack.last_mut() {
            if let Some(&w) = succs[*v].get(*i) {
                *i += 1;
                if !seen[w] {
                    seen[w] = true;
                    stack.push((w, 0));
                }
            } else {
                post.push(*v);
                stack.pop();
            }
        }
        let mut num = vec![usize::MAX; n];
        for (i, &v) in post.iter().enumerate() {
            num[v] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for (v, ss) in succs.iter().enumerate() {
            for &w in ss {
                preds[w].push(v);
            }
        }
        let mut idom = vec![None; n];
        idom[root] = Some(root);
        let intersect = |idom: &[Option<usize>], mut a: usize, mut b: usize| {
            while a != b {
                while num[a] < num[b] {
                    a = idom[a].expect("processed");
                }
                while num[b] < num[a] {
                    b = idom[b].expect("processed");
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &v in post.iter().rev().filter(|&&v| v != root) {
                let mut new = None;
                for &p in preds[v].iter().filter(|&&p| idom[p].is_some()) {
                    new = Some(new.map_or(p, |x| intersect(&idom, p, x)));
                }
                if new.is_some() && new != idom[v] {
                    idom[v] = new;
                    changed = true;
                }
            }
        }
        idom
    }

    fn dominates(idom: &[Option<usize>], a: usize, b: usize) -> bool {
        let mut x = b;
        loop {
            if x == a {
                return true;
            }
            match idom[x] {
                Some(p) if p != x => x = p,
                _ => return false,
            }
        }
    }

    /// Extracts the shared-array facts and, for a counter shader, proves (i) the lane-0 initializer, (ii) the common barrier and (iii) no other writer.
    fn analyze(m: &Module) -> Result<(SyncFacts, Option<Sites>), String> {
        let mut entry = None;
        let mut local_size = BTreeMap::new();
        let mut builtins = BTreeMap::new();
        let mut u32_types = BTreeSet::new();
        let mut consts = BTreeMap::new();
        let mut arrays = BTreeMap::new();
        let mut ptrs = BTreeMap::new();
        let mut wg = Vec::new();
        let (mut in_fn, mut body) = (false, None::<(usize, Option<usize>)>);
        let mut int_width = BTreeMap::new();
        let mut result_ty = BTreeMap::new();
        for (k, inst) in m.insts.iter().enumerate() {
            if op(inst) == OP_TYPE_INT && inst.len() >= 3 {
                int_width.insert(inst[1], inst[2]);
            }
            if result_slot(op(inst)) == Some(2) && inst.len() > 2 {
                result_ty.insert(inst[2], inst[1]);
            }
            match op(inst) {
                OP_ENTRY_POINT if inst[1] == EXEC_MODEL_GL_COMPUTE && entry.is_none() => entry = Some(inst[2]),
                OP_EXECUTION_MODE if inst.len() == 6 && inst[2] == EXEC_LOCAL_SIZE => {
                    local_size.insert(inst[1], inst[3] * inst[4] * inst[5]);
                }
                OP_DECORATE if inst.len() == 4 && inst[2] == DECORATION_BUILTIN => {
                    builtins.insert(inst[3], inst[1]);
                }
                OP_TYPE_INT if inst[2] == 32 && inst[3] == 0 => {
                    u32_types.insert(inst[1]);
                }
                OP_CONSTANT if inst.len() == 4 && u32_types.contains(&inst[1]) => {
                    consts.insert(inst[2], inst[3]);
                }
                OP_TYPE_ARRAY => {
                    arrays.insert(inst[1], (inst[2], inst[3]));
                }
                OP_TYPE_POINTER => {
                    ptrs.insert(inst[1], (inst[2], inst[3]));
                }
                OP_VARIABLE if !in_fn && inst[3] == STORAGE_WORKGROUP => {
                    if let Some(&(_, pointee)) = ptrs.get(&inst[1])
                        && let Some(&(elem, len)) = arrays.get(&pointee)
                        && u32_types.contains(&elem)
                    {
                        wg.push((inst[2], *consts.get(&len).ok_or("workgroup array length is not a u32 constant")?));
                    }
                }
                OP_FUNCTION => {
                    in_fn = true;
                    if entry == Some(inst[2]) {
                        body = Some((k, None));
                    }
                }
                OP_FUNCTION_END => {
                    in_fn = false;
                    if let Some((_, end @ None)) = &mut body {
                        *end = Some(k);
                    }
                }
                _ => {}
            }
        }
        let entry = entry.ok_or("no GLCompute entry point")?;
        let participants = *local_size.get(&entry).ok_or("no LocalSize")?;
        let [(wg_var, words)] = wg[..] else { return Err(format!("expected one Workgroup u32 array, found {}", wg.len())) };
        let (start, end) = match body {
            Some((s, Some(e))) => (s, e),
            _ => return Err("entry function body not found".into()),
        };

        let mut blocks: Vec<Block> = Vec::new();
        let mut block_of = BTreeMap::new();
        let mut loads = BTreeMap::new();
        let mut chains = BTreeMap::new();
        let mut iequal = BTreeMap::new();
        let mut selects = BTreeMap::new();
        for k in start + 1..end {
            let inst = &m.insts[k];
            match op(inst) {
                OP_LABEL => blocks.push(Block { label: inst[1], end: k, succs: Vec::new() }),
                OP_LOAD => {
                    loads.insert(inst[2], inst[3]);
                }
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                    chains.insert(inst[2], (k, inst[3], inst[4..].to_vec()));
                }
                OP_IEQUAL => {
                    iequal.insert(inst[2], (inst[3], inst[4]));
                }
                OP_SELECT => {
                    selects.insert(inst[2], (inst[3], inst[4], inst[5]));
                }
                _ => {}
            }
            let b = blocks.len().checked_sub(1).ok_or("instruction before the first label")?;
            block_of.insert(k, b);
            if matches!(op(inst), OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH) || EXIT_OPS.contains(&op(inst)) {
                blocks[b].end = k;
            }
        }
        let label_block: BTreeMap<u32, usize> = blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
        let target = |l: u32| label_block.get(&l).copied().ok_or_else(|| format!("branch to unknown label %{l}"));
        let mut exits = Vec::new();
        for i in 0..blocks.len() {
            let t = &m.insts[blocks[i].end];
            let succs = match op(t) {
                OP_BRANCH => vec![target(t[1])?],
                OP_BRANCH_CONDITIONAL => vec![target(t[2])?, target(t[3])?],
                OP_SWITCH => switch_targets(t, result_ty.get(&t[1]).and_then(|ty| int_width.get(ty)).copied()).map(&target).collect::<Result<_, _>>()?,
                o if EXIT_OPS.contains(&o) => {
                    exits.push(i);
                    Vec::new()
                }
                o => return Err(format!("block %{} ends in opcode {o}", blocks[i].label)),
            };
            blocks[i].succs = succs;
        }
        let succs: Vec<Vec<usize>> = blocks.iter().map(|b| b.succs.clone()).collect();
        let dom = idoms(&succs, 0);
        let exit = blocks.len();
        let mut rev = vec![Vec::new(); exit + 1];
        for (v, ss) in succs.iter().enumerate() {
            for &w in ss {
                rev[w].push(v);
            }
        }
        rev[exit] = exits;
        let pdom = idoms(&rev, exit);
        let preds = |b: usize| (0..blocks.len()).filter(|&p| succs[p].contains(&b)).collect::<Vec<_>>();

        let loads_of = |builtin: u32| -> BTreeSet<u32> { builtins.get(&builtin).map_or_else(BTreeSet::new, |var| loads.iter().filter(|(_, p)| *p == var).map(|(id, _)| *id).collect()) };
        let lii = loads_of(BUILTIN_LOCAL_INVOCATION_INDEX);
        let lane = loads_of(BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID);
        let is_const = |id: u32, v: u32| consts.get(&id) == Some(&v);
        let eq_zero = |cond: u32, of: &BTreeSet<u32>| iequal.get(&cond).is_some_and(|&(a, b)| (of.contains(&a) && is_const(b, 0)) || (of.contains(&b) && is_const(a, 0)));
        let elem_of = |ptr: u32| -> Option<Elem> {
            if ptr == wg_var {
                return Some(Elem::Dynamic);
            }
            let (_, base, idx) = chains.get(&ptr)?;
            (*base == wg_var).then(|| match idx[..] {
                [i] => consts.get(&i).map_or(Elem::Dynamic, |&v| Elem::Const(v)),
                _ => Elem::Dynamic,
            })
        };
        let mut writers = Vec::new();
        let mut counter_atomics = Vec::new();
        for k in start + 1..end {
            let inst = &m.insts[k];
            let o = op(inst);
            let ptr = match o {
                OP_STORE | OP_ATOMIC_STORE => inst[1],
                o if (OP_ATOMIC_LOAD + 1..=OP_ATOMIC_XOR).contains(&o) => inst[3],
                _ => continue,
            };
            let Some(elem) = elem_of(ptr) else { continue };
            writers.push((k, elem));
            if o == OP_ATOMIC_IADD
                && let Elem::Const(c) = elem
                && let Some(&(cond, a, b)) = selects.get(&inst[6])
                && is_const(a, SUBGROUP_ADD)
                && is_const(b, 0)
                && eq_zero(cond, &lane)
            {
                counter_atomics.push((k, c));
            }
        }
        let facts = |counter| SyncFacts { words, counter, participants };
        let (atomic, counter) = match counter_atomics[..] {
            [] => return Ok((facts(None), None)),
            [one] => one,
            _ => return Err(format!("{} lane-0 counter atomics", counter_atomics.len())),
        };
        let counter_writers: Vec<usize> = writers.iter().filter(|w| w.1 == Elem::Const(counter)).map(|w| w.0).collect();

        let store = *counter_writers
            .iter()
            .find(|&&k| op(&m.insts[k]) == OP_STORE && is_const(m.insts[k][2], 0))
            .ok_or("(i) no store of 0 to the counter")?;
        let s = block_of[&store];
        let not_guarded = || format!("(i) the counter store in %{} is not the true arm of a LocalInvocationIndex == 0 selection", blocks[s].label);
        let [h] = preds(s)[..] else { return Err(not_guarded()) };
        let branch = &m.insts[blocks[h].end];
        let merge = &m.insts[blocks[h].end - 1];
        if op(branch) != OP_BRANCH_CONDITIONAL || !eq_zero(branch[1], &lii) || target(branch[2])? != s || target(branch[3])? == s || op(merge) != OP_SELECTION_MERGE {
            return Err(not_guarded());
        }
        let mb = target(merge[1])?;
        if mb == s || !dominates(&pdom, mb, s) {
            return Err(format!("(i) the lane-0 store in %{} does not reach the merge %{}", blocks[s].label, blocks[mb].label));
        }

        let barrier = (start + 1..end)
            .find(|&k| op(&m.insts[k]) == OP_CONTROL_BARRIER && is_const(m.insts[k][1], SCOPE_WORKGROUP))
            .ok_or("(ii) no workgroup OpControlBarrier")?;
        let (bb, ab) = (block_of[&barrier], block_of[&atomic]);
        if !dominates(&pdom, bb, h) {
            return Err(format!("(ii) the first workgroup barrier in %{} does not postdominate the guard header %{}", blocks[bb].label, blocks[h].label));
        }
        if !dominates(&dom, mb, bb) {
            return Err(format!("(ii) the merge %{} does not dominate the barrier block %{}", blocks[mb].label, blocks[bb].label));
        }
        if !dominates(&dom, bb, ab) || (bb == ab && barrier > atomic) {
            return Err(format!("(ii) the barrier (%{}, inst {barrier}) does not precede the counter atomic (%{}, inst {atomic})", blocks[bb].label, blocks[ab].label));
        }

        if let Some(&k) = counter_writers.iter().find(|&&k| k != store && k != atomic) {
            return Err(format!("(iii) another counter writer at inst {k} (opcode {})", op(&m.insts[k])));
        }
        let mut pre_b = BTreeSet::from([0usize]);
        let mut work = vec![0usize];
        while let Some(v) = work.pop() {
            if v == bb {
                continue;
            }
            for &w in &succs[v] {
                if pre_b.insert(w) {
                    work.push(w);
                }
            }
        }
        let before_barrier = |k: usize| pre_b.contains(&block_of[&k]) && (block_of[&k] != bb || k < barrier);
        if let Some(&(k, elem)) = writers.iter().find(|&&(k, _)| k != store && before_barrier(k)) {
            return Err(format!("(iii) workgroup array write {elem:?} at inst {k} may run before the common barrier"));
        }
        let chain = chains.values().find(|c| c.0 < store && block_of[&c.0] == s && m.insts[store][1] == m.insts[c.0][2]).map(|c| c.0);
        Ok((facts(Some(counter)), Some(Sites { header_merge: blocks[h].end - 1, chain, store, barrier, atomic })))
    }

    #[derive(Clone, Copy, Debug)]
    enum Mutation {
        RemoveBarrier,
        MoveBarrierAfterAtomic,
        HoistUnguardedStore,
        DuplicateStore,
    }

    fn nop() -> Vec<u32> {
        vec![1 << 16 | OP_NOP]
    }

    fn mutate(m: &Module, s: Sites, kind: Mutation) -> Module {
        let mut out = m.clone();
        let insts = &mut out.insts;
        match kind {
            Mutation::RemoveBarrier => insts[s.barrier] = nop(),
            Mutation::MoveBarrierAfterAtomic => {
                assert!(s.barrier < s.atomic);
                let b = std::mem::replace(&mut insts[s.barrier], nop());
                insts.insert(s.atomic + 1, b);
            }
            Mutation::HoistUnguardedStore => {
                let moved: Vec<usize> = s.chain.into_iter().chain([s.store]).collect();
                assert!(moved.iter().all(|&k| k > s.header_merge));
                let hoisted: Vec<Vec<u32>> = moved.iter().map(|&k| std::mem::replace(&mut insts[k], nop())).collect();
                for (i, inst) in hoisted.into_iter().enumerate() {
                    insts.insert(s.header_merge + i, inst);
                }
            }
            Mutation::DuplicateStore => {
                let store = insts[s.store].clone();
                insts.insert(s.store + 1, store);
            }
        }
        out
    }

    /// The six artifacts, or None when none is built and the run is not strict; a partial set always fails.
    fn artifacts(hashes: &[u64]) -> Option<Vec<(u64, Vec<u32>)>> {
        let dir = replace_dir();
        let strict = env_on("VSV_ORACLE_REQUIRE_CORPUS");
        let mut out = Vec::new();
        let mut missing = Vec::new();
        for &h in hashes {
            let path = dir.join(format!("{h:016x}.compute.spv"));
            match std::fs::read(&path) {
                Ok(bytes) => out.push((h, spirv_words(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display())))),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => missing.push(path.display().to_string()),
                Err(e) => panic!("{}: {e}", path.display()),
            }
        }
        if out.is_empty() && !strict {
            eprintln!("sync_invariants: artifact layer skipped, no replacement build in {} (missing {})", dir.display(), missing.join(", "));
            return None;
        }
        assert!(missing.is_empty(), "replacement artifacts missing: {}", missing.join(", "));
        Some(out)
    }

    fn assert_artifact_facts(hashes: &[u64]) -> Option<Vec<(u64, Module, Option<Sites>)>> {
        let mut out = Vec::new();
        for (h, words) in artifacts(hashes)? {
            let m = Module::parse(&words).unwrap_or_else(|e| panic!("{h:016x}: {e}"));
            let (facts, sites) = analyze(&m).unwrap_or_else(|e| panic!("{h:016x}: {e}"));
            assert_eq!(facts, expected_facts(h), "{h:016x}: extracted shared-array facts");
            assert_eq!(sites.is_some(), facts.counter.is_some(), "{h:016x}");
            let remapped = vesuvite_shader::emit_spirv::remap_dxc_spirv(&words, HwStage::Cs).unwrap_or_else(|e| panic!("{h:016x}: remap_dxc_spirv: {e}"));
            let (rf, _) = analyze(&Module::parse(&remapped).expect("remapped module")).unwrap_or_else(|e| panic!("{h:016x} after remap_dxc_spirv: {e}"));
            assert_eq!(rf, facts, "{h:016x}: the runtime (remapped) module keeps the protocol");
            out.push((h, m, sites));
        }
        Some(out)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Who {
        All,
        Lane0,
        HalfLeaders,
        TileLeaders,
        AcceptLeader,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Step {
        Write(usize, Who),
        Barrier(Who),
        Read(usize),
    }

    /// Every barrier is visited by every invocation, and every cross-invocation read-after-write or write-after-read of a shared word has a barrier between.
    fn check_steps(steps: &[Step]) -> Result<(), String> {
        for (i, s) in steps.iter().enumerate() {
            match *s {
                Step::Barrier(who) if who != Who::All => return Err(format!("step {i}: barrier visited only by {who:?}, not uniformly")),
                Step::Read(w) => {
                    let last = steps[..i].iter().rposition(|p| matches!(p, Step::Write(x, _) if *x == w)).ok_or_else(|| format!("step {i}: word {w} consumed before publication"))?;
                    if let Step::Write(_, writer) = steps[last]
                        && !steps[last..i].iter().any(|p| matches!(p, Step::Barrier(_)))
                    {
                        return Err(format!("step {i}: unbarriered read of word {w} published by {writer:?} at step {last}"));
                    }
                }
                Step::Write(w, _) => {
                    if let Some(last) = steps[..i].iter().rposition(|p| matches!(p, Step::Read(x) if *x == w))
                        && !steps[last..i].iter().any(|p| matches!(p, Step::Barrier(_)))
                    {
                        return Err(format!("step {i}: unbarriered overwrite of word {w} read at step {last}"));
                    }
                }
                Step::Barrier(_) => {}
            }
        }
        Ok(())
    }

    /// The counter handout and its first consumers: lane 0 resets, the common barrier, then each subgroup's atomic (07c93bfb:62-70, f76abe01:106-114).
    fn counter_steps(counter: usize) -> Vec<Step> {
        vec![Step::Write(counter, Who::Lane0), Step::Barrier(Who::All), Step::Read(counter)]
    }

    /// The ScreenProbes half-ballot: each half's leader publishes word 1024 + half, the barrier, then every lane reads both (f76abe01:3362-3369, :3397-3398).
    fn screen_probe_steps() -> Vec<Step> {
        let mut s = counter_steps(1026);
        s.extend([Step::Write(1024, Who::HalfLeaders), Step::Write(1025, Who::HalfLeaders), Step::Barrier(Who::All), Step::Read(1024), Step::Read(1025)]);
        s
    }

    /// The ShadowRays Quarter tiles: flags at 522+tile, barrier, read both, barrier, the accepting leader publishes the base over 522, barrier, read (0e64f14f:5722-5735).
    fn quarter_tile_steps() -> Vec<Step> {
        vec![
            Step::Write(522, Who::TileLeaders),
            Step::Write(523, Who::TileLeaders),
            Step::Barrier(Who::All),
            Step::Read(522),
            Step::Read(523),
            Step::Barrier(Who::All),
            Step::Write(522, Who::AcceptLeader),
            Step::Barrier(Who::All),
            Step::Read(522),
        ]
    }

    #[derive(Clone, Copy, Debug)]
    struct CounterShape {
        words: usize,
        counter: usize,
        participants: usize,
    }

    impl CounterShape {
        fn of(f: SyncFacts) -> Self {
            Self { words: f.words as usize, counter: f.counter.expect("a counter shader") as usize, participants: f.participants as usize }
        }
    }

    /// Where each logical id publishes and what every invocation consumes.
    #[derive(Clone, Copy, Debug)]
    enum LaneSlots {
        /// ScreenProbes: id % 32 == 0 writes 1024 + ((id >> 6) << 1) + ((id & 63) >> 5); everyone reads the pair at 1024 + ((id >> 6) << 1) (f76abe01:126-128, :3362-3365, :3397-3398).
        HalfBallot,
        /// ShadowRays Full: every id writes base + (id & 63) for each base; every lane reads all 64 of each (07c93bfb:81, :3957-3961, :3963-3980).
        PerLane(&'static [usize]),
    }

    const SHADOW_FULL_BASES: [usize; 5] = [0, 64, 128, 192, 256];

    impl LaneSlots {
        fn written(self, id: usize) -> Vec<usize> {
            match self {
                LaneSlots::HalfBallot => (id % 32 == 0).then(|| 1024 + ((id >> 6) << 1) + ((id & 63) >> 5)).into_iter().collect(),
                LaneSlots::PerLane(bases) => bases.iter().map(|b| b + (id & 63)).collect(),
            }
        }

        fn consumed(self, id: usize) -> Vec<usize> {
            match self {
                LaneSlots::HalfBallot => vec![1024 + ((id >> 6) << 1), 1025 + ((id >> 6) << 1)],
                LaneSlots::PerLane(bases) => bases.iter().flat_map(|b| (0..64).map(move |k| b + k)).collect(),
            }
        }
    }

    #[derive(Clone, Debug)]
    struct CounterSchedule {
        sub_width: usize,
        init_writers: Vec<usize>,
        barrier_visitors: Vec<usize>,
        barrier_between: bool,
        arrival: Vec<usize>,
    }

    impl CounterSchedule {
        /// The protocol as compiled: only LocalInvocationIndex 0 resets, every invocation (including those that skipped the reset) visits the barrier.
        fn compiled(shape: CounterShape, sub_width: usize, arrival: Vec<usize>) -> Self {
            Self { sub_width, init_writers: vec![0], barrier_visitors: (0..shape.participants).collect(), barrier_between: true, arrival }
        }
    }

    /// Runs the handout and returns each invocation's logical id, refusing every broken publication, barrier or id.
    fn run_counter(shape: CounterShape, slots: LaneSlots, s: &CounterSchedule) -> Result<Vec<usize>, String> {
        match s.init_writers[..] {
            [] => return Err("missing publication: nobody resets the counter".into()),
            [0] => {}
            [w] => return Err(format!("invocation {w} resets the counter; only LocalInvocationIndex 0 may")),
            _ => return Err(format!("duplicate writers {:?} reset the counter", s.init_writers)),
        }
        let visitors: BTreeSet<usize> = s.barrier_visitors.iter().copied().collect();
        if let Some(i) = (0..shape.participants).find(|i| !visitors.contains(i)) {
            return Err(format!("missing participant: invocation {i} never visits the common barrier"));
        }
        if !s.barrier_between {
            return Err("unbarriered: a subgroup's atomic may consume the counter before lane 0 publishes 0".into());
        }
        let subgroups = shape.participants.div_ceil(s.sub_width);
        let mut sorted = s.arrival.clone();
        sorted.sort_unstable();
        if sorted != (0..subgroups).collect::<Vec<_>>() {
            return Err(format!("missing participant: arrival order {:?} is not a permutation of {subgroups} subgroups", s.arrival));
        }
        let mut counter = 0u32;
        let mut ids = vec![usize::MAX; shape.participants];
        for &sub in &s.arrival {
            let base = counter;
            counter += SUBGROUP_ADD;
            if ![0, 32].contains(&base) {
                return Err(format!("subgroup {sub} got base {base}, not 0 or 32"));
            }
            for lane in 0..s.sub_width {
                if let Some(id) = ids.get_mut(sub * s.sub_width + lane) {
                    *id = base as usize + lane;
                }
            }
        }
        check_slots(shape, slots, &ids)?;
        Ok(ids)
    }

    /// Unique in-range ids; every published word is inside the array, never the counter, written once, and every consumed word is published.
    fn check_slots(shape: CounterShape, slots: LaneSlots, ids: &[usize]) -> Result<(), String> {
        let unique: BTreeSet<usize> = ids.iter().copied().collect();
        if unique.len() != ids.len() {
            return Err(format!("duplicate logical ids among {ids:?}"));
        }
        let mut writer = BTreeMap::new();
        for &id in ids {
            for w in slots.written(id) {
                if w >= shape.words {
                    return Err(format!("overflow: id {id} writes word {w} of a {}-word array", shape.words));
                }
                if w == shape.counter {
                    return Err(format!("overflow: id {id} writes the counter word {w}"));
                }
                if let Some(prev) = writer.insert(w, id) {
                    return Err(format!("duplicate writer: ids {prev} and {id} both publish word {w}"));
                }
            }
        }
        for &id in ids {
            if let Some(w) = slots.consumed(id).into_iter().find(|w| !writer.contains_key(w)) {
                return Err(format!("missing participant: id {id} consumes word {w}, which nobody publishes"));
            }
        }
        Ok(())
    }

    /// The protocol over every admitted arrival: both half orders on wave32, and one wave64 participant.
    fn assert_counter_protocol(facts: SyncFacts, slots: LaneSlots) {
        let shape = CounterShape::of(facts);
        assert_eq!(shape.participants, 64);
        for arrival in [vec![0, 1], vec![1, 0]] {
            let ids = run_counter(shape, slots, &CounterSchedule::compiled(shape, SUB_WIDTH, arrival.clone())).unwrap_or_else(|e| panic!("arrival {arrival:?}: {e}"));
            assert_eq!(ids.iter().copied().collect::<BTreeSet<_>>(), (0..64).collect(), "arrival {arrival:?}");
            let late = arrival[1] * SUB_WIDTH;
            assert_eq!(ids[late], 32, "the later half starts at 32 ({arrival:?})");
        }
        let ids = run_counter(shape, slots, &CounterSchedule::compiled(shape, 64, vec![0])).expect("one wave64 participant");
        assert_eq!(ids, (0..64).collect::<Vec<_>>());
        assert!(shape.counter < shape.words && slots.consumed(63).iter().all(|&w| w < shape.counter));
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct TileRound {
        accept: [bool; 2],
        base: u32,
        capacity: u32,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct TileOutcome {
        leader: Option<usize>,
        added: u32,
        slots: [Option<u32>; 2],
    }

    /// 0e64f14f:5722-5736 as written: the first accepting tile reserves w0 + w1, tile 1 offsets by w0, and a tile keeps its slot only below `_984` (the capacity).
    fn run_tiles(r: TileRound) -> TileOutcome {
        let w = r.accept.map(u32::from);
        let leader = (0..2).find(|&t| r.accept[t] && (t == 0 || w[0] == 0));
        let added = if leader.is_some() { w[0] + w[1] } else { 0 };
        let slots = std::array::from_fn(|t| {
            let slot = r.base + if t == 1 { w[0] } else { 0 };
            (r.accept[t] && slot < r.capacity).then_some(slot)
        });
        TileOutcome { leader, added, slots }
    }

    /// Refuses overflow, a lost or duplicated tile, a slot outside the reservation, and a reservation without its single leader.
    fn check_tiles(r: TileRound, o: TileOutcome) -> Result<(), String> {
        let accepted = r.accept.iter().filter(|&&a| a).count() as u32;
        let first = (0..2).find(|&t| r.accept[t]);
        if o.leader != first {
            return Err(format!("leader {:?} where the first accepting tile is {first:?}", o.leader));
        }
        if o.added != accepted {
            return Err(format!("reserved {} for {accepted} accepted tile(s)", o.added));
        }
        let mut seen = BTreeSet::new();
        for (t, slot) in o.slots.iter().enumerate() {
            let Some(s) = *slot else {
                let legal = r.base + if t == 1 { u32::from(r.accept[0]) } else { 0 };
                if r.accept[t] && legal < r.capacity {
                    return Err(format!("missing participant: accepted tile {t} lost its legal slot {legal}"));
                }
                continue;
            };
            if !r.accept[t] {
                return Err(format!("tile {t} holds slot {s} without accepting"));
            }
            if s >= r.capacity {
                return Err(format!("overflow: tile {t} slot {s} at capacity {}", r.capacity));
            }
            if !(r.base..r.base + o.added).contains(&s) {
                return Err(format!("tile {t} slot {s} outside the reservation [{}, {})", r.base, r.base + o.added));
            }
            if !seen.insert(s) {
                return Err(format!("duplicate writer: both tiles hold slot {s}"));
            }
        }
        Ok(())
    }

    #[test]
    fn artifact_counter_initializer_branch_barrier_atomic_structure() {
        let all: Vec<u64> = SCREEN_PROBES.iter().copied().chain([SHADOW_RAYS_FULL, SHADOW_RAYS_QUARTER]).collect();
        let Some(proven) = assert_artifact_facts(&all) else { return };
        assert_eq!(proven.len(), 6);
        for (h, m, sites) in &proven {
            if let Some(s) = sites {
                assert!(s.header_merge < s.store && s.store < s.barrier && s.barrier < s.atomic, "{h:016x}: {s:?}");
                assert_eq!(op(&m.insts[s.barrier]), OP_CONTROL_BARRIER);
            }
            eprintln!("sync_invariants {h:016x}: {:?} proven", expected_facts(*h));
        }
    }

    #[test]
    fn artifact_checker_rejects_removed_moved_or_unguarded_barrier_mutations() {
        let counters: Vec<u64> = SCREEN_PROBES.iter().copied().chain([SHADOW_RAYS_FULL]).collect();
        let Some(proven) = assert_artifact_facts(&counters) else { return };
        for (h, m, sites) in proven {
            let sites = sites.expect("counter sites");
            for (kind, tag) in [
                (Mutation::RemoveBarrier, "(ii)"),
                (Mutation::MoveBarrierAfterAtomic, "(ii)"),
                (Mutation::HoistUnguardedStore, "(i)"),
                (Mutation::DuplicateStore, "(iii)"),
            ] {
                let mutated = mutate(&m, sites, kind);
                let bytes: Vec<u8> = mutated.words().iter().flat_map(|w| w.to_le_bytes()).collect();
                spirv_val(&bytes).unwrap_or_else(|e| panic!("{h:016x} {kind:?}: the mutation must stay valid SPIR-V so only the checker rejects it: {e}"));
                match analyze(&mutated) {
                    Ok(_) => panic!("{h:016x} {kind:?}: accepted"),
                    Err(e) => assert!(e.starts_with(tag), "{h:016x} {kind:?}: rejected for the wrong reason: {e}"),
                }
            }
        }
    }

    #[test]
    fn screen_probes_sync_invariants() {
        assert_counter_protocol(SCREEN_PROBE_FACTS, LaneSlots::HalfBallot);
        check_steps(&screen_probe_steps()).expect("half-ballot publication");
        assert_artifact_facts(&SCREEN_PROBES);
    }

    #[test]
    fn shadow_rays_full_sync_invariants() {
        assert_counter_protocol(SHADOW_FULL_FACTS, LaneSlots::PerLane(&SHADOW_FULL_BASES));
        let mut steps = counter_steps(1154);
        steps.extend(SHADOW_FULL_BASES.iter().map(|&b| Step::Write(b, Who::All)));
        steps.push(Step::Barrier(Who::All));
        steps.extend(SHADOW_FULL_BASES.iter().map(|&b| Step::Read(b)));
        check_steps(&steps).expect("per-lane publication");
        assert_artifact_facts(&[SHADOW_RAYS_FULL]);
    }

    #[test]
    fn shadow_rays_quarter_sync_invariants() {
        let words = SHADOW_QUARTER_FACTS.words;
        assert!([522u32, 523, 524, 525].iter().all(|&w| w < words), "tile flags and flag bits stay inside _91[640]");
        check_steps(&quarter_tile_steps()).expect("tile publication before consumption");
        let capacity = 8;
        let round = |accept, base| TileRound { accept, base, capacity };
        let cases = [
            ([false, false], 3, TileOutcome { leader: None, added: 0, slots: [None, None] }),
            ([true, false], 3, TileOutcome { leader: Some(0), added: 1, slots: [Some(3), None] }),
            ([false, true], 3, TileOutcome { leader: Some(1), added: 1, slots: [None, Some(3)] }),
            ([true, true], 3, TileOutcome { leader: Some(0), added: 2, slots: [Some(3), Some(4)] }),
            ([true, true], capacity - 1, TileOutcome { leader: Some(0), added: 2, slots: [Some(capacity - 1), None] }),
        ];
        for (accept, base, want) in cases {
            let r = round(accept, base);
            let got = run_tiles(r);
            assert_eq!(got, want, "{r:?}");
            check_tiles(r, got).unwrap_or_else(|e| panic!("{r:?}: {e}"));
        }
        let boundary = run_tiles(round([true, true], capacity - 1));
        assert_eq!(boundary.slots[0], Some(capacity - 1), "the final legal index at the capacity boundary");
        assert_artifact_facts(&[SHADOW_RAYS_QUARTER]);
    }

    #[test]
    fn sync_model_rejects_overflow_missing_duplicate_and_unbarriered() {
        let shape = CounterShape::of(SCREEN_PROBE_FACTS);
        let slots = LaneSlots::HalfBallot;
        let good = CounterSchedule::compiled(shape, SUB_WIDTH, vec![0, 1]);
        let refuse = |s: CounterSchedule, why: &str| {
            let e = run_counter(shape, slots, &s).expect_err(why);
            assert!(e.contains(why), "{e}");
        };
        refuse(CounterSchedule { barrier_between: false, ..good.clone() }, "unbarriered");
        refuse(CounterSchedule { init_writers: vec![], ..good.clone() }, "missing publication");
        refuse(CounterSchedule { init_writers: vec![0, 32], ..good.clone() }, "duplicate writers");
        refuse(CounterSchedule { init_writers: vec![32], ..good.clone() }, "only LocalInvocationIndex 0");
        refuse(CounterSchedule { barrier_visitors: (1..64).collect(), ..good.clone() }, "missing participant");
        refuse(CounterSchedule { arrival: vec![0], ..good.clone() }, "missing participant");
        refuse(CounterSchedule { arrival: vec![0, 1, 1], ..good }, "missing participant");

        let stale: Vec<usize> = (64..128).collect();
        assert!(check_slots(shape, slots, &stale).unwrap_err().contains("overflow"), "a counter never reset hands out ids past the array");
        let full = CounterShape::of(SHADOW_FULL_FACTS);
        let twice: Vec<usize> = (0..32).chain(0..32).collect();
        assert!(check_slots(full, LaneSlots::PerLane(&SHADOW_FULL_BASES), &twice).unwrap_err().contains("duplicate"), "both halves at base 0");

        let mut steps = counter_steps(1154);
        steps.retain(|s| !matches!(s, Step::Barrier(_)));
        assert!(check_steps(&steps).unwrap_err().contains("unbarriered"));
        for i in [2usize, 5, 7] {
            let mut tiles = quarter_tile_steps();
            assert!(matches!(tiles.remove(i), Step::Barrier(_)));
            assert!(check_steps(&tiles).unwrap_err().contains("unbarriered"), "removing tile barrier {i}");
        }
        let mut leaders_only = quarter_tile_steps();
        leaders_only[5] = Step::Barrier(Who::TileLeaders);
        assert!(check_steps(&leaders_only).unwrap_err().contains("not uniformly"), "inactive lanes must visit every barrier");
        assert!(check_steps(&[Step::Read(522)]).unwrap_err().contains("before publication"));

        let r = TileRound { accept: [true, true], base: 7, capacity: 8 };
        let ok = run_tiles(r);
        assert!(check_tiles(r, TileOutcome { slots: [Some(7), Some(8)], ..ok }).unwrap_err().contains("overflow"));
        assert!(check_tiles(r, TileOutcome { slots: [Some(7), Some(7)], ..ok }).unwrap_err().contains("duplicate"));
        let both = TileRound { accept: [true, true], base: 0, capacity: 8 };
        assert!(check_tiles(both, TileOutcome { slots: [Some(0), Some(2)], ..run_tiles(both) }).unwrap_err().contains("outside the reservation"));
        assert!(check_tiles(both, TileOutcome { slots: [Some(0), None], ..run_tiles(both) }).unwrap_err().contains("missing participant"));
        assert!(check_tiles(both, TileOutcome { leader: None, ..run_tiles(both) }).unwrap_err().contains("leader"));
        assert!(check_tiles(both, TileOutcome { added: 1, ..run_tiles(both) }).unwrap_err().contains("reserved"));
    }
}
