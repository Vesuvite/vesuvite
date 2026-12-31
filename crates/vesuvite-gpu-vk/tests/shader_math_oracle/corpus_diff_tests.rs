//! CPU tests of the real-corpus differential: corpus parsing, fixtures, layouts and judging.

use super::corpus_diff::*;
use std::collections::{BTreeMap, BTreeSet};
use ash::vk;
use vesuvite_shader::emit::{LOOP_REPORT_ENTRIES, StaticSampler, UserData};
use vesuvite_shader::emit_spirv::{GLOBAL_OFF_TABLES, GLOBAL_OFF_ZERO_VA, PC_OFF_GLOBALS_BDA, SpirvShader};
use vesuvite_shader::v2::ir::{AccessRole, DescKind, ImageDim, ImageShape};
use vesuvite_shader::{
    AccessProvenance, AccessTexel, LoopCap, LoopCapGuard, ProvenanceArm, ResourceType, RootType,
    TABLE_HEADER_LEN_MASK, TABLE_HEADER_TAG, UsedResource, VerifiedProvenance,
};
use super::gpu::{CorpusReadback, GpuInfo, SpirvExtCaps, JobImage, Set0Desc, VENDOR_AMD, VENDOR_NVIDIA};
use super::oracle::{HeapLimits, cpu_compute_caps, translate_container_in_heap, translate_container_in_heap_with_provenance};

fn rec(bytes: &[u8]) -> Vec<u8> {
    let mut v = (bytes.len() as u32).to_le_bytes().to_vec();
    v.extend_from_slice(bytes);
    v
}

#[test]
fn corpus_records_are_hashed_like_by_hash_and_deduplicated() {
    let mut data = TAG.to_vec();
    data.extend(rec(b"abc"));
    data.extend(rec(b"defg"));
    data.extend(rec(b"abc"));
    let c = parse_corpus(data).expect("parse");
    assert_eq!(c.records.len(), 2);
    assert_eq!(c.duplicates, 1);
    assert_eq!(c.records[0].hash, u64::from_be_bytes(blake3::hash(b"abc").as_bytes()[..8].try_into().unwrap()));
    assert_eq!(c.bytes(&c.records[1]), b"defg");
    assert_eq!((c.records[0].offset, c.records[1].offset), (12, 19));
}

#[test]
fn corpus_rejects_bad_tags_and_truncated_records() {
    assert!(parse_corpus(b"NOTACORP".to_vec()).is_err());
    let mut data = TAG.to_vec();
    data.extend(9u32.to_le_bytes());
    data.extend(b"short");
    assert!(matches!(parse_corpus(data), Err(e) if e.contains("past the end")));
    let mut data = TAG.to_vec();
    data.extend(rec(b"ok"));
    data.extend([1, 2]);
    assert!(matches!(parse_corpus(data), Err(e) if e.contains("trailing")));
}

fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn uav(stride: u32) -> UsedResource {
    UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride, dwords: 4, user_data: 0, slot: 0 }
}

fn fixture(tables: &[u8]) -> Fixture {
    let mut regions = Vec::new();
    let mut at = 0;
    for (k, &t) in tables.iter().enumerate() {
        for e in 0..TABLE_ENTRIES {
            regions.push(Region { table: t, entry: e, slot: Layout::TABLES.live_slot(k, e), offset: at, len: SMALL_REGION, declared: (e % 2 == 0).then(|| uav(16)) });
            at += SMALL_REGION;
        }
    }
    let r32 = ImageTy { dim: 5, depth: 0, arrayed: false, ms: false, numeric: Numeric::Uint, format: 33 };
    let mut texel_slots = vec![None; Layout::TABLES.n_slots()];
    for r in &regions {
        texel_slots[r.slot as usize] = Some(view_format(&r32, false));
    }
    Fixture {
        layout: Layout::TABLES,
        groups: [1, 1, 1],
        tables: tables.to_vec(),
        regions,
        arena: vec![0; at],
        root_descs: Vec::new(),
        faults: false,
        set0: BTreeMap::from([(2, BTreeSet::from([VarTy::Block])), (6, BTreeSet::from([VarTy::Image(r32)]))]),
        images: Vec::new(),
        set0_images: BTreeMap::new(),
        set0_texels: BTreeMap::from([(6, texel_slots)]),
        samplers: Vec::new(),
        constants: BTreeMap::new(),
    }
}

fn config(pairs: &[(&str, &str)]) -> Result<RunConfig, String> {
    let map: BTreeMap<&str, &str> = pairs.iter().copied().collect();
    run_config(&|name| map.get(name).map(|v| v.to_string()))
}

fn outcome(spec: &Spec, variant: usize, verdict: Verdict, complete: impl IntoIterator<Item = RunId>) -> Outcome {
    Outcome {
        hash: spec.hash,
        offset: 0,
        name: String::new(),
        stratum: "seed".into(),
        variant,
        seed: spec.seeds[variant],
        runs: Vec::new(),
        writes: String::new(),
        verdict,
        complete: complete.into_iter().collect(),
    }
}

fn gpu_info(vendor: u32, wave: u32) -> GpuInfo {
    GpuInfo {
        name: format!("probe{vendor:x}"),
        vendor,
        subgroup_size: wave,
        min_subgroup_size: wave,
        max_subgroup_size: wave,
        required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE,
        has_graphics: false,
        has_mesh_shader: false,
        has_ray_query: false,
        has_khr_compute_derivatives: false,
        has_nv_compute_derivatives: false,
        has_compute_derivative_quads: false,
        has_compute_derivative_linear: false,
        has_maximal_reconvergence: false,
        has_quad_control: false,
        zero_init_workgroup_memory: false,
        max_compute_shared_bytes: 0,
        float_facts: Default::default(),
    }
}

fn device(index: usize, name: &str) -> DeviceId {
    DeviceId { index, uuid: [index as u8 + 1; 16], name: name.into() }
}

fn pair() -> GpuPair {
    GpuPair { caps: SpirvExtCaps::default(), rtx: device(1, "rtx"), radv: device(0, "radv") }
}

fn run_id(mode: Mode, repeat: usize) -> RunId {
    RunId { device: pair().device(mode).clone(), mode, repeat }
}

fn run(id: RunId, out: Result<CorpusReadback, String>) -> Run {
    Run { id, out }
}

fn all_runs(base: &CorpusReadback, odd: &RunId, out: Result<CorpusReadback, String>) -> Vec<Run> {
    let mut out = Some(out);
    pair().required().into_iter().map(|id| if id == *odd { run(id, out.take().expect("one odd run")) } else { run(id, Ok(base.clone())) }).collect()
}

/// A readback whose buffer 0 holds `region` and whose loop report holds each `(hash, raw offset)` at its real entry.
fn readback(region: &[u8], hits: &[(u64, u32)]) -> CorpusReadback {
    let mut buffers = vec![Vec::new(); B_LOOP_REPORT + 1];
    buffers[0] = region.to_vec();
    buffers[B_LOOP_REPORT] = vec![0; LOOP_REPORT_BYTES];
    for &(hash, offset) in hits {
        let (entry, d) = vesuvite_shader::emit::loop_report_entry(hash, offset);
        let at = 16 * entry as usize;
        buffers[B_LOOP_REPORT][at..at + 16].copy_from_slice(&words(&d));
    }
    CorpusReadback { buffers, images: Vec::new() }
}

fn split(v: Verdict) -> (Vec<String>, Vec<String>) {
    match v {
        Verdict::Divergent { divergent, unstable, .. } => (divergent, unstable),
        other => panic!("expected a divergent verdict, got {other:?}"),
    }
}

#[test]
fn strict_mode_rejects_search_and_sweep_disabling_overrides() {
    let strict = ("VSV_ORACLE_REQUIRE_CORPUS", "1");
    for bad in [
        ("VSV_ORACLE_CORPUS_SEARCH", "64"),
        ("VSV_ORACLE_CORPUS_SEARCH", "0"),
        ("VSV_ORACLE_CORPUS_SWEEP", "0"),
        ("VSV_ORACLE_CORPUS_SWEEP", "1"),
        ("VSV_ORACLE_CORPUS_ONLY", "55679a0547649d0b"),
    ] {
        assert!(config(&[strict, bad]).is_err(), "a strict run accepted {bad:?}");
    }
    let plain = config(&[strict]).expect("a plain strict run");
    assert_eq!(plain, RunConfig { strict: true, search: None, only: None, sweep: DEFAULT_SWEEP_PER_STRATUM });
    assert_eq!(config(&[strict, ("VSV_ORACLE_CORPUS_SWEEP", "5")]).expect("a wider strict sweep").sweep, 5);
    let loose = config(&[("VSV_ORACLE_CORPUS_SEARCH", "0"), ("VSV_ORACLE_CORPUS_SWEEP", "0")]).expect("overrides outside strict mode");
    assert_eq!((loose.strict, loose.search, loose.sweep), (false, Some(0), 0));
    assert!(config(&[("VSV_ORACLE_CORPUS_SWEEP", "lots")]).is_err(), "an unparsable sweep never falls back silently");
}

#[test]
fn manifest_catches_missing_skipped_and_truncated_readbacks() {
    let spec = &SEEDS[0];
    let required = pair().required();
    let manifest = expected(spec, spec.hash, spec.name);
    assert_eq!(manifest.len(), spec.seeds.len());
    let full = || (0..spec.seeds.len()).map(|v| outcome(spec, v, Verdict::Exact, required.clone())).collect::<Vec<_>>();
    assert!(enforce_manifest(&manifest, &full(), &required).is_empty());
    let mut missing = full();
    missing.pop();
    let bad = enforce_manifest(&manifest, &missing, &required);
    assert!(bad.len() == 1 && bad[0].contains("never executed"), "{bad:?}");
    let short = run_id(Mode::RadvW64, 2);
    let mut truncated = full();
    truncated[1] = outcome(spec, 1, Verdict::Incomplete("truncated readback".into()), required.iter().filter(|&id| *id != short).cloned());
    let bad = enforce_manifest(&manifest, &truncated, &required);
    assert!(bad.len() == 2 && bad[0].contains("skipped or incomplete") && bad[1].ends_with(&format!("no complete readback from {short}")), "{bad:?}");
    let mut dup = full();
    dup.push(outcome(spec, 0, Verdict::Exact, required.clone()));
    assert!(enforce_manifest(&manifest, &dup, &required).iter().any(|b| b.contains("executed 2 times")));
    let mut stray = full();
    stray.push(outcome(&SEEDS[1], 0, Verdict::Exact, required.clone()));
    assert!(enforce_manifest(&manifest, &stray, &required).iter().any(|b| b.contains("outside the manifest")));
    assert_eq!(enforce_manifest(&manifest, &[], &required).len(), spec.seeds.len(), "an empty run never passes");

    let regions = [
        OutRegion { name: "t0e1".into(), source: Source::Buffer(0), offset: 256, len: 256, policy: Policy::Exact, float: false },
        OutRegion { name: "image".into(), source: Source::Image(0), offset: 0, len: 64, policy: Policy::Exact, float: false },
    ];
    let with_image = |buffer: Vec<u8>, image: Option<Vec<u8>>| CorpusReadback { images: vec![image], ..readback(&buffer, &[]) };
    let whole = with_image(vec![0; 512], Some(vec![0; 64]));
    let short_rb = with_image(vec![0; 511], Some(vec![0; 64]));
    let no_image = with_image(vec![0; 512], None);
    let mut no_loops = whole.clone();
    no_loops.buffers[B_LOOP_REPORT].pop();
    assert!(readback_gaps(&whole, &regions).is_empty());
    assert_eq!(readback_gaps(&short_rb, &regions), ["t0e1"]);
    assert_eq!(readback_gaps(&no_image, &regions), ["image"]);
    assert_eq!(readback_gaps(&no_loops, &regions), [LOOP_REPORT_MISSING], "the loop report is part of every run's completeness");
    let err = gather(&all_runs(&whole, &required[3], Ok(no_loops.clone())), &regions, &required).expect_err("a run without its loop report");
    assert_eq!(err, format!("{}: truncated readback for {LOOP_REPORT_MISSING}", required[3]));
    assert!(!complete_runs(&all_runs(&whole, &required[3], Ok(no_loops)), &regions).contains(&required[3]));
    let complete = all_runs(&whole, &required[0], Ok(whole.clone()));
    let ok = gather(&complete, &regions, &required).expect("complete runs");
    assert!(ok.iter().all(|s| s.len() == REPEATS));
    assert_eq!(complete_runs(&complete, &regions), required);
    for odd in &required {
        let tag = odd.to_string();
        let err = gather(&all_runs(&whole, odd, Ok(short_rb.clone())), &regions, &required).expect_err("a truncated run");
        assert!(err.starts_with(&tag) && err.contains("truncated readback for t0e1"), "{err}");
        assert!(!complete_runs(&all_runs(&whole, odd, Ok(short_rb.clone())), &regions).contains(odd));
        let err = gather(&all_runs(&whole, odd, Err("device lost".into())), &regions, &required).expect_err("a failed run");
        assert!(err.starts_with(&tag) && err.contains("device lost"), "{err}");
        let mut fewer = all_runs(&whole, odd, Ok(whole.clone()));
        fewer.retain(|r| r.id != *odd);
        let err = gather(&fewer, &regions, &required).expect_err("a missing run");
        assert_eq!(err, format!("{tag} did not run"));
    }
}

#[test]
fn duplicate_and_stray_runs_are_refused() {
    let required = pair().required();
    let regions = [OutRegion { name: "t0e1".into(), source: Source::Buffer(0), offset: 0, len: 8, policy: Policy::Exact, float: false }];
    let rb = |w: &[u32]| readback(&words(w), &[]);
    let (good, other) = (rb(&[1, 2]), rb(&[3, 4]));
    let twice = run_id(Mode::RadvW32, 5);
    for (extra, why) in [
        (run(twice.clone(), Ok(other.clone())), "a conflicting duplicate readback"),
        (run(twice.clone(), Ok(good.clone())), "an identical duplicate readback"),
        (run(twice.clone(), Err("device lost".into())), "a duplicate that failed"),
    ] {
        let mut runs = all_runs(&good, &required[0], Ok(good.clone()));
        runs.push(extra);
        let err = gather(&runs, &regions, &required).expect_err(why);
        assert_eq!(err, format!("{twice} ran 2 times"), "{why}");
        let complete = complete_runs(&runs, &regions);
        let doubled = complete.iter().filter(|c| **c == twice).count() == 2;
        let bad = enforce_manifest(&expected(&SEEDS[0], SEEDS[0].hash, "seed")[..1], &[outcome(&SEEDS[0], 0, Verdict::Incomplete(err), complete)], &required);
        assert!(bad[0].contains("skipped or incomplete") && bad[0].contains("ran 2 times"), "{why}: {bad:?}");
        assert_eq!(bad.iter().any(|b| b.contains(&format!("2 complete readbacks from {twice}"))), doubled, "{why}: {bad:?}");
    }
    let second_amd = device(2, "radv-second");
    for (stray, why) in [
        (RunId { device: second_amd.clone(), mode: Mode::RadvW64, repeat: 0 }, "a second AMD device"),
        (RunId { device: pair().rtx, mode: Mode::RadvW64, repeat: 0 }, "a wave64 run on the RTX device"),
        (run_id(Mode::RtxW32, REPEATS), "a repeat past the manifest"),
    ] {
        let mut runs = all_runs(&good, &required[0], Ok(good.clone()));
        runs.push(run(stray.clone(), Ok(other.clone())));
        let err = gather(&runs, &regions, &required).expect_err(why);
        assert_eq!(err, format!("stray run {stray} outside the selected pair's run manifest"), "{why}");
        let o = outcome(&SEEDS[0], 0, Verdict::Exact, required.iter().cloned().chain([stray.clone()]));
        let bad = enforce_manifest(&expected(&SEEDS[0], SEEDS[0].hash, "seed")[..1], &[o], &required);
        assert_eq!(bad, [format!("{:016x} v0 seed 10 (seed): readback from stray run {stray}", SEEDS[0].hash)], "{why}");
    }

    let supported = |vendor, wave| GpuInfo { has_maximal_reconvergence: true, has_quad_control: true, ..gpu_info(vendor, wave) };
    let infos = [
        (device(0, "radv-a"), supported(VENDOR_AMD, 64)),
        (device(1, "rtx"), supported(VENDOR_NVIDIA, 32)),
        (device(2, "radv-b"), gpu_info(VENDOR_AMD, 64)),
        (device(3, "nv-w64"), gpu_info(VENDOR_NVIDIA, 64)),
    ];
    let (chosen, ignored) = select_pair(&infos).expect("one pair");
    let caps = SpirvExtCaps { maximal_reconvergence: true, quad_control: true, k_high: SpirvExtCaps::MANY_K, ..SpirvExtCaps::default() };
    assert_eq!(chosen, GpuPair { caps, rtx: device(1, "rtx"), radv: device(0, "radv-a") });
    assert_eq!(ignored.len(), 2);
    assert!(ignored[0].starts_with("gpu2 radv-b") && ignored[1].starts_with("gpu3 nv-w64"), "{ignored:?}");
    assert!(chosen.required().iter().all(|id| (id.device == chosen.rtx) == (id.mode == Mode::RtxW32)));
    assert_eq!(chosen.required().len(), Mode::ALL.len() * REPEATS);
    assert!(select_pair(&infos[..1]).is_err() && select_pair(&[infos[1].clone(), infos[3].clone()]).is_err());
}

/// The module has its records' addresses compiled in, so one for both cards would read the other's.
#[test]
fn on_records_each_card_has_a_module_of_its_own() {
    use super::gpu::records_host::memory::k_high_of;
    let caps = |vendor| SpirvExtCaps { k_high: k_high_of(vendor), ..SpirvExtCaps::default() };
    let common = SpirvExtCaps::common([caps(VENDOR_NVIDIA), caps(VENDOR_AMD)]);
    assert_eq!(caps_by_mode(common, true).map(|c| c.k_high), [0, 0xffff_9000, 0xffff_9000], "RTX wave32, RADV wave64, RADV wave32");
    assert_eq!(caps_by_mode(common, false), [common; 3], "the lists' module has no such address, and the control is the very module of the RTX");
    assert_eq!(caps_by_mode(caps(VENDOR_AMD), true), [caps(VENDOR_AMD); 3]);
}

#[test]
fn judge_classifies_every_agreement_pattern() {
    let (x, y, z) = (words(&[1, 2]), words(&[1, 3]), words(&[4, 2]));
    let st = |b: &[u8]| vec![b.to_vec(); REPEATS];
    let flaky = |b: &[u8], other: &[u8]| {
        let mut v = st(b);
        v[REPEATS - 1] = other.to_vec();
        v
    };
    let cases: [([Vec<Vec<u8>>; 3], Class); 10] = [
        ([st(&x), st(&x), st(&x)], Class::Exact),
        ([st(&x), st(&y), st(&x)], Class::WaveLowering),
        ([st(&x), st(&y), st(&y)], Class::VendorSplit),
        ([st(&x), st(&y), st(&z)], Class::Mixed),
        ([st(&x), st(&x), st(&y)], Class::ControlDiffers),
        ([st(&x), flaky(&x, &y), st(&x)], Class::Unstable([false, true, false])),
        ([st(&x), flaky(&y, &z), st(&x)], Class::Unstable([false, true, false])),
        ([flaky(&x, &z), st(&y), st(&x)], Class::Unstable([true, false, false])),
        ([st(&x), st(&y), flaky(&x, &y)], Class::Unstable([false, false, true])),
        ([flaky(&x, &y), st(&y), flaky(&y, &x)], Class::Unstable([true, false, true])),
    ];
    for (runs, want) in &cases {
        let refs: Vec<Vec<&[u8]>> = runs.iter().map(|s| s.iter().map(Vec::as_slice).collect()).collect();
        assert_eq!(classify([&refs[0], &refs[1], &refs[2]], Policy::Exact, false, &[]), *want, "{runs:?}");
    }
    let regions = [OutRegion { name: "t0e1".into(), source: Source::Buffer(0), offset: 0, len: 8, policy: Policy::Exact, float: false }];
    let rb = |b: &[u8]| readback(b, &[]);
    let (a, b, c) = (rb(&x), rb(&y), rb(&z));
    let judge = |rtx: Vec<&CorpusReadback>, w64: Vec<&CorpusReadback>, w32: Vec<&CorpusReadback>| {
        let (verdict, notes) = compare_runs(&regions, &[rtx, w64, w32], &blank());
        assert!(notes.is_empty(), "no loop report, no notes: {notes:?}");
        verdict
    };
    let all = |x| vec![x; REPEATS];
    let once = |x, odd| {
        let mut v = vec![x; REPEATS];
        v[REPEATS / 2] = odd;
        v
    };
    let one = |v: Verdict, tag: &str| {
        let (divergent, unstable) = split(v);
        assert!(divergent.len() == 1 && unstable.is_empty() && divergent[0].contains(tag), "{tag}: {divergent:?} {unstable:?}");
        assert!(divergent[0].contains("RTX wave32") && divergent[0].contains("RADV wave64") && divergent[0].contains("RADV wave32"), "every run is shown: {divergent:?}");
    };
    assert_eq!(judge(all(&a), all(&a), all(&a)), Verdict::Exact);
    one(judge(all(&a), all(&a), all(&b)), "RADV WAVE32 CONTROL DIFFERS");
    one(judge(all(&a), all(&b), all(&a)), "WAVE LOWERING");
    one(judge(all(&a), all(&b), all(&b)), "VENDOR SPLIT");
    one(judge(all(&a), all(&b), all(&c)), "MIXED");
    for (rtx, w64, w32, who) in [(once(&a, &c), all(&b), all(&a), "rtx_w32 differs"), (all(&a), once(&b, &c), all(&a), "radv_w64 differs"), (all(&a), all(&b), once(&a, &c), "radv_w32_control differs")] {
        let (divergent, unstable) = split(judge(rtx, w64, w32));
        assert!(divergent.is_empty() && unstable.len() == 1 && unstable[0].contains("UNSTABLE") && unstable[0].contains(who), "an unstable region is never attributed: {divergent:?} {unstable:?}");
    }
}

const ZEROS: [u8; 32] = [0; 32];

fn blank() -> CorpusReadback {
    readback(&[], &[])
}

#[test]
fn an_incompatible_replacement_view_at_an_occupied_slot_is_refused() {
    let tex = |dim: u32, format: u32| VarTy::Image(ImageTy { dim, depth: 0, arrayed: false, ms: false, numeric: Numeric::Float, format });
    let view = BTreeSet::from([tex(1, 0)]);
    assert_eq!(view_conflict(&view, &BTreeSet::from([tex(1, 0)]), false), None);
    assert_eq!(view_conflict(&view, &BTreeSet::from([tex(1, 1)]), false), None, "an Rgba32f read names the R32G32B32A32_SFLOAT view the fixture binds");
    assert!(view_conflict(&view, &BTreeSet::from([tex(2, 0)]), false).is_some_and(|w| w.contains("no view type")), "a 3D read of a 2D view");
    let typed = BTreeSet::from([tex(1, 1)]);
    assert!(view_conflict(&typed, &BTreeSet::from([tex(1, 3)]), false).is_some(), "two known formats must match");
    assert!(view_conflict(&view, &BTreeSet::from([VarTy::Block]), false).is_some(), "a buffer read of an image view");
    let int = VarTy::Image(ImageTy { numeric: Numeric::Uint, ..match tex(1, 0) { VarTy::Image(t) => t, _ => unreachable!() } });
    assert!(view_conflict(&view, &BTreeSet::from([int]), false).is_some(), "an integer read of a float view");
}

#[test]
fn a_concrete_replacement_format_must_name_the_view_the_fixture_binds() {
    let texel = |format: u32| VarTy::Image(ImageTy { dim: 5, depth: 0, arrayed: false, ms: false, numeric: Numeric::Float, format });
    let unknown = BTreeSet::from([texel(0)]);
    let VarTy::Image(view) = texel(0) else { unreachable!() };
    assert_eq!(view_format(&view, false), vk::Format::R32G32B32A32_SFLOAT, "an unknown float texel view binds R32G32B32A32_SFLOAT");
    assert!(view_conflict(&unknown, &BTreeSet::from([texel(3)]), false).is_some_and(|w| w.contains("no view type")), "an R32f read of the R32G32B32A32_SFLOAT view");
    assert_eq!(view_conflict(&unknown, &BTreeSet::from([texel(1)]), false), None, "an Rgba32f read of it");
    assert_eq!(view_conflict(&unknown, &BTreeSet::from([texel(0)]), false), None, "a read without a format takes any view");
    let sampled = |format: u32| VarTy::Image(ImageTy { dim: 1, depth: 0, arrayed: false, ms: false, numeric: Numeric::Float, format });
    assert!(view_conflict(&BTreeSet::from([sampled(0)]), &BTreeSet::from([sampled(1)]), true).is_some(), "a filtered sampled view binds R16G16B16A16_SFLOAT, not Rgba32f");
    assert!(view_conflict(&unknown, &BTreeSet::from([texel(4)]), false).is_some(), "Rgba8, a concrete format the fixture never binds");
    assert!(view_conflict(&unknown, &BTreeSet::from([texel(2)]), false).is_some(), "Rgba16f names the filtered sampled view, not this R32G32B32A32_SFLOAT texel view");
}

#[test]
fn radix_outputs_reorder_only_inside_equal_key_runs() {
    let (k1a, k1b, k2) = (!0x0100_0000u32 & !0xff, !0x0100_0000u32 & !0xfe, !0x0200_0000u32);
    let policy = Policy::RadixRuns { elem: 4, key_shift: 24, count: 3 };
    let sorted = words(&[k1a, k1b, k2, 77]);
    let equal_keys_swapped = words(&[k1b, k1a, k2, 77]);
    assert!(radix_runs_agree(&sorted, &equal_keys_swapped, 4, 24, 3), "two words with one key may trade places");
    let keys_swapped = words(&[k2, k1b, k1a, 77]);
    assert!(!radix_runs_agree(&sorted, &keys_swapped, 4, 24, 3), "two words with different keys never trade places");
    let into_tail = words(&[k1a, k1b, 77, k2]);
    assert!(!radix_runs_agree(&sorted, &into_tail, 4, 24, 3), "a word moved past the list");
    let other_word = words(&[k1a, k1a, k2, 77]);
    assert!(!radix_runs_agree(&sorted, &other_word, 4, 24, 3), "a run must hold the same words");
    let wide = |x: [u32; 3], y: u32| words(&[x[0], y, x[1], 5, x[2], 5]);
    assert!(!radix_runs_agree(&wide([k1a, k1b, k2], 1), &wide([k1b, k1a, k2], 9), 8, 24, 3), "the components a scatter keeps stay exact");
    assert_eq!(agree(&sorted, &equal_keys_swapped, policy, &[]), Agreement::OrderOnly);
    assert_eq!(agree(&sorted, &keys_swapped, policy, &[]), Agreement::Differs);
}

#[test]
fn radix_runs_over_16_byte_elements_keep_y_z_w_and_the_tail_exact() {
    const COUNT: usize = 200;
    let x = |i: usize| !(((i / 4) as u32) << 24) & !(i as u32 & 3);
    let element = |i: usize, w: u32| [w, 0x1000 + i as u32, 0x2000 + i as u32, 0x3000 + i as u32];
    let list = |xs: &[u32]| {
        let mut v: Vec<u32> = xs.iter().enumerate().flat_map(|(i, &w)| element(i, w)).collect();
        v.extend([0xdead_0000, 0xdead_0001, 0xdead_0002, 0xdead_0003]);
        words(&v)
    };
    let sorted: Vec<u32> = (0..COUNT).map(x).collect();
    let a = list(&sorted);
    assert_eq!(a.len(), COUNT * 16 + 16, "200 elements span 3,200 bytes before the tail");
    let policy = Policy::RadixRuns { elem: 16, key_shift: 24, count: COUNT };
    let mut run_permuted = sorted.clone();
    run_permuted.swap(4, 7);
    assert_eq!(agree(&a, &list(&run_permuted), policy, &[]), Agreement::OrderOnly, "elements 4 and 7 share a key");
    let mut cross = sorted.clone();
    cross.swap(3, 4);
    assert_eq!(agree(&a, &list(&cross), policy, &[]), Agreement::Differs, "elements 3 and 4 have different keys");
    let mut y = a.clone();
    y[4 * 16 + 4] ^= 1;
    assert_eq!(agree(&a, &y, policy, &[]), Agreement::Differs, "a kept y component changed");
    let mut tail = a.clone();
    tail[COUNT * 16] ^= 1;
    assert_eq!(agree(&a, &tail, policy, &[]), Agreement::Differs, "a byte past the 3,200-byte list changed");
    assert_eq!(agree(&a, &list(&run_permuted), Policy::RadixRuns { elem: 4, key_shift: 24, count: COUNT }, &[]), Agreement::Differs, "a 4-byte stride misreads the 16-byte list");
}

#[test]
fn radix_lists_take_their_element_size_from_the_bound_texel_view() {
    let mut f = fixture(&[0]);
    let texel = |numeric, format| VarTy::Image(ImageTy { dim: 5, depth: 0, arrayed: false, ms: false, numeric, format });
    let slot0 = f.regions[0].slot;
    assert_eq!(f.resolve_policy(Policy::RadixRunsOf { binding: 6, key_shift: 24, count: 200 }, slot0), Policy::RadixRuns { elem: 4, key_shift: 24, count: 200 });
    f.set0_texels.remove(&6);
    f.set0.insert(6, BTreeSet::from([texel(Numeric::Uint, 0)]));
    assert_eq!(f.texel_format(6), Some(vk::Format::R32G32B32A32_UINT));
    assert_eq!(f.resolve_policy(Policy::RadixRunsOf { binding: 6, key_shift: 24, count: 200 }, slot0), Policy::RadixRuns { elem: 16, key_shift: 24, count: 200 });
    f.set0.insert(6, BTreeSet::from([texel(Numeric::Uint, 33)]));
    assert_eq!(f.resolve_policy(Policy::RadixRunsOf { binding: 6, key_shift: 24, count: 200 }, slot0), Policy::RadixRuns { elem: 4, key_shift: 24, count: 200 });
    let unresolved = Policy::RadixRunsOf { binding: 3, key_shift: 24, count: 200 };
    assert_eq!(f.resolve_policy(unresolved, slot0), unresolved);
    assert_eq!(agree(&[1, 2, 3, 4], &[1, 2, 3, 5], unresolved, &[]), Agreement::Differs, "an unresolved list agrees only byte for byte");

    f.set0.insert(6, BTreeSet::from([texel(Numeric::Uint, 0), texel(Numeric::Uint, 33)]));
    assert_eq!(f.texel_format(6), None);
    let (s1, s2, s3) = (f.regions[1].slot, f.regions[2].slot, f.regions[3].slot);
    let mut per_slot = vec![None; f.layout.n_slots()];
    per_slot[s1 as usize] = Some(vk::Format::R32G32B32A32_UINT);
    per_slot[s2 as usize] = Some(vk::Format::R32_UINT);
    f.set0_texels.insert(6, per_slot);
    assert_eq!(f.texel_format_at(6, s1), Some(vk::Format::R32G32B32A32_UINT));
    assert_eq!(f.texel_format_at(6, s2), Some(vk::Format::R32_UINT));
    assert_eq!(f.texel_format_at(6, s3), None);
    const RADIX: Policy = Policy::RadixRunsOf { binding: 6, key_shift: 24, count: 200 };
    const POLICIES: [(u8, u32, Policy); 3] = [(0, 1, RADIX), (0, 2, RADIX), (0, 3, RADIX)];
    assert_eq!(f.resolve_policy(RADIX, s1), Policy::RadixRuns { elem: 16, key_shift: 24, count: 200 });
    assert_eq!(f.resolve_policy(RADIX, s2), Policy::RadixRuns { elem: 4, key_shift: 24, count: 200 });
    assert_eq!(f.resolve_policy(RADIX, s3), RADIX);
    assert_eq!((f.regions[1].table, f.regions[1].entry), (0, 1));
    assert_eq!((f.regions[2].table, f.regions[2].entry), (0, 2));
    assert_eq!((f.regions[3].table, f.regions[3].entry), (0, 3));
    let spec = Spec { policies: &POLICIES, ..SWEEP_SPEC };
    let outs = out_regions(&spec, &f);
    assert_eq!(outs[1].policy, Policy::RadixRuns { elem: 16, key_shift: 24, count: 200 });
    assert_eq!(outs[2].policy, Policy::RadixRuns { elem: 4, key_shift: 24, count: 200 });
    assert_eq!(outs[3].policy, RADIX);
}

/// A module that only declares set-0 image variables `(binding, dim, float, format)`: what `build_fixture_bound` reflects for views and reads.
fn set0_module(vars: &[(u32, u32, bool, u32)]) -> Vec<u32> {
    let (float, uint) = (2, 3);
    let mut w = vec![0x0723_0203, 0x0001_0600, 0, 1000, 0, 3 << 16 | 22, float, 32, 4 << 16 | OP_TYPE_INT, uint, 32, 0];
    for (i, &(binding, dim, is_float, format)) in vars.iter().enumerate() {
        let (img, arr, ptr, var) = (10 + 4 * i as u32, 11 + 4 * i as u32, 12 + 4 * i as u32, 13 + 4 * i as u32);
        w.extend([9 << 16 | 25, img, if is_float { float } else { uint }, dim, 0, 0, 0, 1, format]);
        w.extend([3 << 16 | 29, arr, img, 4 << 16 | OP_TYPE_POINTER, ptr, 0, arr, 4 << 16 | OP_VARIABLE, ptr, var, 0]);
        w.extend([4 << 16 | OP_DECORATE, var, 34, 0, 4 << 16 | OP_DECORATE, var, 33, binding]);
    }
    w
}

fn bound_probe(translation: &[(u32, u32, bool, u32)], replacement: &[(u32, u32, bool, u32)], samplers: bool) -> Result<Fixture, String> {
    let mut view = probe();
    view.spirv = set0_module(translation);
    view.user_data = vec![UserData { index: 0, slot: 0, root: RootType::Table, dword: 0 }];
    let mut rep = view.clone();
    rep.spirv = set0_module(replacement);
    if samplers {
        let s = StaticSampler { filter: 0x15, address: [1; 3], mip_lod_bias: 0.0, max_anisotropy: 1, comparison: 0, border: 0, min_lod: 0.0, max_lod: 15.0 };
        view.static_samplers = vec![s];
        rep.static_samplers = vec![s];
    }
    build_fixture_bound(&SWEEP_SPEC, &[], &[&view], &[&rep], 1, 0)
}

#[test]
fn rgba16f_reads_are_admitted_on_the_filtered_sampled_view() {
    let unknown_2d = [(0, 1, true, 0)];
    let filtered = bound_probe(&unknown_2d, &[(0, 1, true, 2)], true).expect("Rgba16f names the R16G16B16A16_SFLOAT view a filtered sampled binding binds");
    assert_eq!(filtered.tables, [0]);
    assert_eq!(filtered.regions.len(), TABLE_ENTRIES as usize);
    assert!(!filtered.images.is_empty());
    assert!(filtered.images.iter().all(|(im, slot)| !im.storage && im.view_type == vk::ImageViewType::TYPE_2D && im.format == vk::Format::R16G16B16A16_SFLOAT && slot.is_none()));
    let set0 = filtered.set0_bindings();
    assert_eq!(set0.len(), 1);
    assert_eq!((set0[0].binding, set0[0].ty), (0, vk::DescriptorType::SAMPLED_IMAGE));
    assert_eq!(set0[0].slots.len(), Layout::TABLES.n_slots());
    let active_filtered: BTreeSet<usize> = filtered.regions.iter().map(|r| r.slot as usize).collect();
    for (slot, desc) in set0[0].slots.iter().enumerate() {
        if active_filtered.contains(&slot) {
            match *desc {
                Set0Desc::Image { image } => assert_eq!(filtered.images[image].0.format, vk::Format::R16G16B16A16_SFLOAT),
                other => panic!("expected live sampled image at slot {slot}, got {other:?}"),
            }
        } else {
            assert_eq!(*desc, Set0Desc::Null, "inactive filtered slot {slot} must be Null");
        }
    }
    for refused in [1, 3] {
        assert!(bound_probe(&unknown_2d, &[(0, 1, true, refused)], true).is_err_and(|e| e.contains("set-0 binding 0")), "format {refused} on the filtered view");
    }
    let unfiltered = bound_probe(&unknown_2d, &[(0, 1, true, 1)], false).expect("unfiltered, the same view binds R32G32B32A32_SFLOAT, which Rgba32f names");
    assert_eq!(unfiltered.regions.len(), TABLE_ENTRIES as usize);
    let unset0 = unfiltered.set0_bindings();
    assert_eq!(unset0.len(), 1);
    assert_eq!(unset0[0].slots.len(), Layout::TABLES.n_slots());
    let active_unfiltered: BTreeSet<usize> = unfiltered.regions.iter().map(|r| r.slot as usize).collect();
    for (slot, desc) in unset0[0].slots.iter().enumerate() {
        if active_unfiltered.contains(&slot) {
            match *desc {
                Set0Desc::Image { image } => assert_eq!(unfiltered.images[image].0.format, vk::Format::R32G32B32A32_SFLOAT),
                other => panic!("expected unfiltered sampled image at slot {slot}, got {other:?}"),
            }
        } else {
            assert_eq!(*desc, Set0Desc::Null, "inactive unfiltered slot {slot} must be Null");
        }
    }
}

#[test]
fn a_replacement_never_reads_a_null_texel_binding() {
    let two_types = [(6, 5, false, 0), (6, 5, true, 0)];
    let mut view = probe();
    view.spirv = set0_module(&two_types);
    view.user_data = vec![UserData { index: 0, slot: 0, root: RootType::Table, dword: 0 }];
    let null_fix = build_fixture(&SWEEP_SPEC, &[], &[&view], 1, 0).expect("translation-only multi-type unindexed texel fixture builds");
    assert_eq!(null_fix.regions.len(), TABLE_ENTRIES as usize);
    let null_set0 = null_fix.set0_bindings();
    assert_eq!((null_set0[0].binding, null_set0[0].ty), (6, vk::DescriptorType::STORAGE_TEXEL_BUFFER));
    assert_eq!(null_set0[0].slots.len(), Layout::TABLES.n_slots());
    assert!(null_set0[0].slots.iter().all(|d| *d == Set0Desc::Null));
    let refused = bound_probe(&two_types, &[(6, 5, false, 0)], false).err().expect("no single type: the translations' texel descriptors there are Null");
    assert!(refused.contains("Null texel descriptor"), "{refused}");
    let typed_fix = bound_probe(&[(6, 5, false, 0)], &[(6, 5, false, 30)], false).expect("Rgba32ui names the R32G32B32A32_UINT view of a single unknown-format uint type");
    assert_eq!(typed_fix.regions.len(), TABLE_ENTRIES as usize);
    let typed_set0 = typed_fix.set0_bindings();
    assert_eq!(typed_set0[0].slots.len(), Layout::TABLES.n_slots());
    let active_texel: BTreeMap<usize, &Region> = typed_fix.regions.iter().map(|r| (r.slot as usize, r)).collect();
    for (slot, desc) in typed_set0[0].slots.iter().enumerate() {
        if let Some(r) = active_texel.get(&slot) {
            assert_eq!(*desc, Set0Desc::Texel { buf: B_ARENA, offset: r.offset as u64, range: r.len as u64, format: vk::Format::R32G32B32A32_UINT });
        } else {
            assert_eq!(*desc, Set0Desc::Null, "inactive texel slot {slot} must be Null");
        }
    }
    assert!(bound_probe(&[(6, 5, false, 0)], &[(6, 5, false, 33)], false).is_err(), "R32ui does not name it");
}

fn live_typed_module(accesses: &[(u32, u32, bool, u32, Option<u32>)], vec4_push: bool) -> Vec<u32> {
    let (float, ulong, func, fn_ty, ext, pc_arr, pc_block, pc_ptr, pc_var, v4f, v4u, v4f_ptr, dyn_id) = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 18);
    let mut m = Module { w: vec![0x0723_0203, 0x0001_0600, 0, 4096, 0], next: 200 };
    m.op(OP_TYPE_INT, &[Module::UINT, 32, 0]);
    m.op(OP_TYPE_FLOAT, &[float, 32]);
    m.op(OP_TYPE_INT, &[ulong, 64, 0]);
    m.op(OP_TYPE_VECTOR, &[v4f, float, 4]);
    m.op(OP_TYPE_VECTOR, &[v4u, Module::UINT, 4]);
    let arr_len = m.constant(5);
    m.op(OP_TYPE_ARRAY, &[pc_arr, v4f, arr_len]);
    m.op(OP_DECORATE, &[pc_arr, DECORATION_ARRAY_STRIDE, 16]);
    if vec4_push {
        m.op(OP_TYPE_STRUCT, &[pc_block, pc_arr]);
        m.op(OP_MEMBER_DECORATE, &[pc_block, 0, DECORATION_OFFSET, 0]);
        m.op(OP_TYPE_POINTER, &[v4f_ptr, STORAGE_PUSH_CONSTANT, v4f]);
    } else {
        m.op(OP_TYPE_STRUCT, &[pc_block, Module::UINT]);
    }
    m.op(OP_TYPE_POINTER, &[pc_ptr, STORAGE_PUSH_CONSTANT, pc_block]);
    m.op(OP_VARIABLE, &[pc_ptr, pc_var, STORAGE_PUSH_CONSTANT]);
    m.op(33, &[fn_ty, Module::UINT, ulong, Module::UINT, Module::UINT, ulong]);
    m.op(OP_FUNCTION, &[Module::UINT, func, 0, fn_ty]);
    for (id, ty) in [(14, ulong), (15, Module::UINT), (16, Module::UINT), (17, ulong)] {
        m.op(OP_FUNCTION_PARAMETER, &[ty, id]);
    }
    m.op(56, &[]);
    let (c0, c1, c2, c5, c32, limit, umin_cap) = (m.constant(0), m.constant(1), m.constant(2), m.constant(5), m.constant(32), m.constant(HEAP_LIMIT), m.constant(2_147_483_584));
    let pc_word_flat = |m: &mut Module, dword: u32| {
        let at = m.constant(dword);
        let chain = m.value(OP_ACCESS_CHAIN, &[pc_var, c0, at]);
        m.value(OP_LOAD, &[chain])
    };
    let globals = |m: &mut Module, off: u32| {
        let g = PC_OFF_GLOBALS_BDA / 4;
        let (lo, hi) = if vec4_push {
            let chain = m.value(OP_ACCESS_CHAIN, &[pc_var, c0, c0]);
            m.next += 1;
            let ld = m.next;
            m.op(OP_LOAD, &[v4f, ld, chain]);
            m.next += 1;
            let bc = m.next;
            m.op(OP_BITCAST, &[v4u, bc, ld]);
            (m.value(OP_COMPOSITE_EXTRACT, &[bc, g]), m.value(OP_COMPOSITE_EXTRACT, &[bc, g + 1]))
        } else {
            (pc_word_flat(m, g), pc_word_flat(m, g + 1))
        };
        let (lo, hi) = (m.value(OP_UCONVERT, &[lo]), m.value(OP_UCONVERT, &[hi]));
        let hi = m.value(OP_SHIFT_LEFT, &[hi, c32]);
        let mut addr = m.value(OP_BITWISE_OR, &[lo, hi]);
        if off != 0 {
            let c = m.constant(off);
            addr = m.value(OP_IADD, &[addr, c]);
        }
        let p = m.value(OP_CONVERT_U_TO_PTR, &[addr]);
        m.value(OP_LOAD, &[p])
    };
    let ud0 = if vec4_push {
        let chain = m.value(OP_ACCESS_CHAIN, &[pc_var, c0, c1]);
        m.next += 1;
        let ld = m.next;
        m.op(OP_LOAD, &[v4f, ld, chain]);
        m.next += 1;
        let bc = m.next;
        m.op(OP_BITCAST, &[v4u, bc, ld]);
        m.value(OP_COMPOSITE_EXTRACT, &[bc, 0])
    } else {
        pc_word_flat(&mut m, (PC_USER_DATA / 4) as u32)
    };
    for (i, &(binding, dim, is_float, format, entry)) in accesses.iter().enumerate() {
        let base = 40 + 4 * i as u32;
        let (img, arr, ptr, var) = (base, base + 1, base + 2, base + 3);
        m.op(25, &[img, if is_float { float } else { Module::UINT }, dim, 0, 0, 0, 1, format]);
        m.op(OP_TYPE_RUNTIME_ARRAY, &[arr, img]);
        m.op(OP_TYPE_POINTER, &[ptr, 0, arr]);
        m.op(OP_VARIABLE, &[ptr, var, 0]);
        m.op(OP_DECORATE, &[var, 34, 0]);
        m.op(OP_DECORATE, &[var, 33, binding]);
        let addr = match entry {
            Some(e) => {
                let off = m.constant(e * ENTRY_BYTES);
                m.value(OP_IADD, &[ud0, off])
            }
            None => m.value(OP_IADD, &[ud0, dyn_id]),
        };
        let sh = m.value(OP_SHIFT_RIGHT_LOGICAL, &[addr, c5]);
        let mut byte = m.value(OP_SHIFT_LEFT, &[sh, c2]);
        if vec4_push {
            byte = m.value(OP_EXT_INST, &[ext, GLSL_UMIN, byte, umin_cap]);
        }
        let (t_addr, t_size, zero) = (globals(&mut m, GLOBAL_OFF_TABLES), globals(&mut m, GLOBAL_OFF_TABLES + 8), globals(&mut m, GLOBAL_OFF_ZERO_VA));
        let slot = m.value(OP_FUNCTION_CALL, &[func, t_addr, t_size, byte, zero]);
        let clamped = m.value(OP_EXT_INST, &[ext, GLSL_UMIN, slot, limit]);
        m.next += 1;
        let ac = m.next;
        m.op(OP_ACCESS_CHAIN, &[ptr, ac, var, clamped]);
    }
    m.w
}

#[test]
fn live_table_per_slot_texel_and_sampled_descriptors_and_f113_guardrail() {
    let make_shader = |accesses: &[(u32, u32, bool, u32, Option<u32>)], vec4_push: bool| {
        let mut s = probe();
        s.spirv = live_typed_module(accesses, vec4_push);
        s.user_data = vec![UserData { index: 0, slot: 0, root: RootType::Table, dword: 0 }];
        s
    };
    let view_accesses = [
        (0, 1, true, 0, Some(1)),
        (0, 1, false, 0, Some(2)),
        (3, 5, true, 0, Some(1)),
        (3, 5, false, 0, Some(2)),
        (6, 5, true, 0, Some(1)),
        (6, 5, false, 0, Some(2)),
    ];
    let view = make_shader(&view_accesses, false);
    let rep_ok = make_shader(
        &[
            (0, 1, true, 1, Some(1)),
            (0, 1, false, 30, Some(2)),
            (3, 5, true, 1, Some(1)),
            (3, 5, false, 30, Some(2)),
            (6, 5, true, 1, Some(1)),
            (6, 5, false, 30, Some(2)),
        ],
        true,
    );
    let f = build_fixture_bound(&SWEEP_SPEC, &[], &[&view], &[&rep_ok], 1, 0).expect("distinct live slots carry distinct sampled and texel formats");
    assert_eq!(f.tables, [0]);
    assert_eq!(f.regions.len(), TABLE_ENTRIES as usize);
    let set0 = f.set0_bindings();
    let b0 = set0.iter().find(|b| b.binding == 0).expect("sampled binding 0");
    let b3 = set0.iter().find(|b| b.binding == 3).expect("uniform texel binding 3");
    let b6 = set0.iter().find(|b| b.binding == 6).expect("storage texel binding 6");
    let (s1, s2) = (Layout::TABLES.live_slot(0, 1), Layout::TABLES.live_slot(0, 2));
    let r1 = &f.regions[1];
    let r2 = &f.regions[2];
    assert_eq!(b0.slots.len(), Layout::TABLES.n_slots());
    assert_eq!(b3.slots.len(), Layout::TABLES.n_slots());
    assert_eq!(b6.slots.len(), Layout::TABLES.n_slots());
    for slot in 0..Layout::TABLES.n_slots() {
        let slot_u32 = slot as u32;
        match (slot_u32, b0.slots[slot]) {
            (s, Set0Desc::Image { image }) if s == s1 => assert_eq!(f.images[image].0.format, vk::Format::R32G32B32A32_SFLOAT),
            (s, Set0Desc::Image { image }) if s == s2 => assert_eq!(f.images[image].0.format, vk::Format::R32G32B32A32_UINT),
            (s, Set0Desc::Null) if s != s1 && s != s2 => {}
            (s, other) => panic!("binding 0 slot {s}: unexpected {other:?}"),
        }
        for (b_num, binding) in [(3u32, b3), (6u32, b6)] {
            let want = if slot_u32 == s1 {
                Set0Desc::Texel { buf: B_ARENA, offset: r1.offset as u64, range: r1.len as u64, format: vk::Format::R32G32B32A32_SFLOAT }
            } else if slot_u32 == s2 {
                Set0Desc::Texel { buf: B_ARENA, offset: r2.offset as u64, range: r2.len as u64, format: vk::Format::R32G32B32A32_UINT }
            } else {
                Set0Desc::Null
            };
            assert_eq!(binding.slots[slot], want, "binding {b_num} slot {slot}");
        }
    }

    for b_num in [3u32, 6] {
        let rep_wrong_numeric = make_shader(&[(b_num, 5, false, 30, Some(1))], true);
        let err = build_fixture_bound(&SWEEP_SPEC, &[], &[&view], &[&rep_wrong_numeric], 1, 0).err().expect("same-slot float-vs-uint mismatch must fail");
        assert!(err.contains("F113") && err.contains(&format!("binding {b_num}")) && err.contains(&format!("slot {s1}")), "{err}");

        let same_slot_alias = make_shader(&[(b_num, 5, true, 0, Some(1)), (b_num, 5, false, 0, Some(1))], true);
        let err = build_fixture(&SWEEP_SPEC, &[], &[&same_slot_alias], 1, 0).err().expect("same-slot cross-numeric aliasing in one module is F113");
        assert!(err.contains("F113") && err.contains(&format!("binding {b_num}")) && err.contains(&format!("slot {s1}")), "{err}");

        let dyn_view_alias = make_shader(&[(b_num, 5, true, 0, Some(1)), (b_num, 5, false, 0, None)], false);
        let err = build_fixture(&SWEEP_SPEC, &[], &[&dyn_view_alias], 1, 0).err().expect("dynamic view-side uint read reaching static float slot is F113");
        assert!(err.contains("F113") && err.contains(&format!("binding {b_num}")) && err.contains(&format!("slot {s1}")), "{err}");

        let single_view = make_shader(&[(b_num, 5, true, 0, Some(1))], false);
        let rep_disjoint_multi = make_shader(&[(b_num, 5, true, 1, Some(1)), (b_num, 5, false, 30, Some(2))], true);
        let df = build_fixture_bound(&SWEEP_SPEC, &[], &[&single_view], &[&rep_disjoint_multi], 1, 0).expect("disjoint-slot multi-class replacement must succeed");
        let dset = df.set0_bindings();
        let db = dset.iter().find(|b| b.binding == b_num).expect("texel binding");
        for slot in 0..Layout::TABLES.n_slots() {
            let want = if slot as u32 == s1 {
                Set0Desc::Texel { buf: B_ARENA, offset: df.regions[1].offset as u64, range: df.regions[1].len as u64, format: vk::Format::R32G32B32A32_SFLOAT }
            } else if slot as u32 == s2 {
                Set0Desc::Texel { buf: B_ARENA, offset: df.regions[2].offset as u64, range: df.regions[2].len as u64, format: vk::Format::R32G32B32A32_UINT }
            } else {
                Set0Desc::Null
            };
            assert_eq!(db.slots[slot], want, "disjoint binding {b_num} slot {slot}");
        }
    }
}

#[test]
fn push_constant_bitcast_extraction_rejects_width_changing_casts() {
    let make_pc_cast = |src_elem_bits: u32, src_lanes: u32, dst_elem_bits: u32, dst_lanes: u32, extract_lane: u32| -> Option<u32> {
        let (src_scalar, dst_scalar, src_ty, dst_ty, pc_arr, pc_block, pc_ptr, pc_var) = (1, 2, 3, 4, 5, 6, 7, 8);
        let mut m = Module { w: vec![0x0723_0203, 0x0001_0600, 0, 256, 0], next: 50 };
        m.op(OP_TYPE_INT, &[src_scalar, src_elem_bits, 0]);
        m.op(OP_TYPE_INT, &[dst_scalar, dst_elem_bits, 0]);
        if src_lanes > 1 {
            m.op(OP_TYPE_VECTOR, &[src_ty, src_scalar, src_lanes]);
        }
        if dst_lanes > 1 {
            m.op(OP_TYPE_VECTOR, &[dst_ty, dst_scalar, dst_lanes]);
        }
        let load_ty = if src_lanes > 1 { src_ty } else { src_scalar };
        let cast_ty = if dst_lanes > 1 { dst_ty } else { dst_scalar };
        let c5 = {
            m.next += 1;
            let id = m.next;
            m.op(OP_CONSTANT, &[if src_elem_bits == 32 { src_scalar } else { dst_scalar }, id, 5]);
            id
        };
        let c0 = {
            m.next += 1;
            let id = m.next;
            m.op(OP_CONSTANT, &[if src_elem_bits == 32 { src_scalar } else { dst_scalar }, id, 0]);
            id
        };
        let c1 = {
            m.next += 1;
            let id = m.next;
            m.op(OP_CONSTANT, &[if src_elem_bits == 32 { src_scalar } else { dst_scalar }, id, 1]);
            id
        };
        let stride = (src_elem_bits / 8) * src_lanes;
        m.op(OP_TYPE_ARRAY, &[pc_arr, load_ty, c5]);
        m.op(OP_DECORATE, &[pc_arr, DECORATION_ARRAY_STRIDE, stride]);
        m.op(OP_TYPE_STRUCT, &[pc_block, pc_arr]);
        m.op(OP_MEMBER_DECORATE, &[pc_block, 0, DECORATION_OFFSET, 0]);
        m.op(OP_TYPE_POINTER, &[pc_ptr, STORAGE_PUSH_CONSTANT, pc_block]);
        m.op(OP_VARIABLE, &[pc_ptr, pc_var, STORAGE_PUSH_CONSTANT]);
        m.next += 1;
        let chain = m.next;
        m.op(OP_ACCESS_CHAIN, &[pc_ptr, chain, pc_var, c0, c1]);
        m.next += 1;
        let ld = m.next;
        m.op(OP_LOAD, &[load_ty, ld, chain]);
        m.next += 1;
        let bc = m.next;
        m.op(OP_BITCAST, &[cast_ty, bc, ld]);
        let probe_id = if dst_lanes > 1 {
            m.next += 1;
            let ex = m.next;
            m.op(OP_COMPOSITE_EXTRACT, &[dst_scalar, ex, bc, extract_lane]);
            ex
        } else {
            bc
        };
        let spv = SpvModule::parse(&m.w, &|_| Sym::Dynamic);
        spv.pc_word(probe_id)
    };
    assert_eq!(make_pc_cast(32, 4, 32, 4, 2), Some(6));
    assert_eq!(make_pc_cast(64, 1, 32, 2, 0), None);
    assert_eq!(make_pc_cast(64, 2, 32, 4, 1), None);
    assert_eq!(make_pc_cast(8, 4, 32, 1, 0), None);
    assert_eq!(make_pc_cast(32, 1, 8, 4, 1), None);
    assert_eq!(make_pc_cast(16, 4, 32, 2, 0), None);
}

#[test]
fn binding5_tlas_indices_are_validated_against_8_slot_layout() {
    let make_tlas_ex = |kind: &str, val: u32, access_op: u32, load_ty_kind: &str| -> Result<(), String> {
        let (ulong, i32_ty, u16_ty, f32_ty, v2u_ty, as_ty, arr, ptr, var, pc_block, pc_ptr, pc_var, ext, dyn_id) = (2, 12, 13, 14, 15, 3, 4, 5, 6, 7, 8, 9, 10, 11);
        let mut m = Module { w: vec![0x0723_0203, 0x0001_0600, 0, 512, 0], next: 50 };
        m.op(OP_TYPE_INT, &[Module::UINT, 32, 0]);
        m.op(OP_TYPE_INT, &[ulong, 64, 0]);
        m.op(OP_TYPE_INT, &[i32_ty, 32, 1]);
        m.op(OP_TYPE_INT, &[u16_ty, 16, 0]);
        m.op(OP_TYPE_FLOAT, &[f32_ty, 32]);
        m.op(OP_TYPE_VECTOR, &[v2u_ty, Module::UINT, 2]);
        m.op(5341, &[as_ty]);
        m.op(OP_TYPE_RUNTIME_ARRAY, &[arr, as_ty]);
        m.op(OP_TYPE_POINTER, &[ptr, 0, arr]);
        m.op(OP_VARIABLE, &[ptr, var, 0]);
        m.op(OP_DECORATE, &[var, 34, 0]);
        m.op(OP_DECORATE, &[var, 33, 5]);
        m.op(OP_TYPE_STRUCT, &[pc_block, ulong, ulong]);
        m.op(OP_MEMBER_DECORATE, &[pc_block, 0, DECORATION_OFFSET, 0]);
        m.op(OP_MEMBER_DECORATE, &[pc_block, 1, DECORATION_OFFSET, PC_ROOT as u32]);
        m.op(OP_TYPE_POINTER, &[pc_ptr, STORAGE_PUSH_CONSTANT, pc_block]);
        m.op(OP_VARIABLE, &[pc_ptr, pc_var, STORAGE_PUSH_CONSTANT]);
        let c1 = m.constant(1);
        let idx = match kind {
            "const" => m.constant(val),
            "umin_dyn" => {
                let c = m.constant(val);
                m.value(OP_EXT_INST, &[ext, GLSL_UMIN, dyn_id, c])
            }
            "dynamic" => dyn_id,
            "root" | "root_umin_heap" => {
                let chain = m.value(access_op, &[pc_var, c1]);
                m.next += 1;
                let root_va = m.next;
                m.op(OP_LOAD, &[ulong, root_va, chain]);
                let addr = if val == 0 {
                    root_va
                } else {
                    m.next += 1;
                    let off = m.next;
                    m.op(OP_CONSTANT, &[ulong, off, val, 0]);
                    m.next += 1;
                    let sum = m.next;
                    m.op(OP_IADD, &[ulong, sum, root_va, off]);
                    sum
                };
                let p = m.value(OP_CONVERT_U_TO_PTR, &[addr]);
                let load_ty = match load_ty_kind {
                    "u32" => Module::UINT,
                    "i32" => i32_ty,
                    "u64" => ulong,
                    "u16" => u16_ty,
                    "f32" => f32_ty,
                    "v2u" => v2u_ty,
                    _ => unreachable!(),
                };
                m.next += 1;
                let loaded = m.next;
                m.op(OP_LOAD, &[load_ty, loaded, p]);
                if kind == "root_umin_heap" {
                    let lim = m.constant(HEAP_LIMIT);
                    m.value(OP_EXT_INST, &[ext, GLSL_UMIN, loaded, lim])
                } else {
                    loaded
                }
            }
            _ => unreachable!(),
        };
        m.next += 1;
        let ac = m.next;
        m.op(access_op, &[ptr, ac, var, idx]);
        let accesses = set0_accesses(&m.w, &|_| Sym::Dynamic, Layout::TABLES);
        assert_eq!(accesses.len(), 1, "access opcode {access_op} must be scanned");
        check_isolation(&[0], &accesses, Layout::TABLES)
    };
    let make_tlas = |kind: &str, val: u32| make_tlas_ex(kind, val, OP_ACCESS_CHAIN, "u32");
    assert_eq!(make_tlas("const", 0), Ok(()));
    assert_eq!(make_tlas("const", 1), Ok(()));
    assert_eq!(make_tlas("const", 7), Ok(()));
    assert_eq!(make_tlas("umin_dyn", 7), Ok(()));
    assert_eq!(make_tlas("root", 0), Ok(()));
    assert_eq!(make_tlas("root", 12), Ok(()));
    assert_eq!(make_tlas_ex("root", 4, OP_ACCESS_CHAIN, "i32"), Ok(()));
    assert_eq!(make_tlas("root_umin_heap", 4), Ok(()));

    for bad_ty in ["u64", "u16", "f32", "v2u"] {
        let err = make_tlas_ex("root", 0, OP_ACCESS_CHAIN, bad_ty).unwrap_err();
        assert!(err.contains("binding 5 (TLAS)") && err.contains("8-slot"), "root({bad_ty}): {err}");
    }
    let err_u64_umin = make_tlas_ex("root_umin_heap", 0, OP_ACCESS_CHAIN, "u64").unwrap_err();
    assert!(err_u64_umin.contains("binding 5 (TLAS)") && err_u64_umin.contains("8-slot"), "root_umin_heap(u64): {err_u64_umin}");

    assert_eq!(make_tlas_ex("const", 1, OP_IN_BOUNDS_ACCESS_CHAIN, "u32"), Ok(()));
    assert_eq!(make_tlas_ex("const", 7, OP_IN_BOUNDS_ACCESS_CHAIN, "u32"), Ok(()));
    assert_eq!(make_tlas_ex("root", 0, OP_IN_BOUNDS_ACCESS_CHAIN, "u32"), Ok(()));
    for (kind, val) in [("const", 8), ("const", HEAP_LIMIT), ("dynamic", 0), ("root", 16)] {
        let err = make_tlas_ex(kind, val, OP_IN_BOUNDS_ACCESS_CHAIN, "u32").unwrap_err();
        assert!(err.contains("binding 5 (TLAS)") && err.contains("8-slot"), "in_bounds {kind}({val}): {err}");
    }

    for (kind, val) in [("const", 8), ("const", 9), ("const", HEAP_LIMIT), ("umin_dyn", 8), ("umin_dyn", HEAP_LIMIT), ("dynamic", 0), ("root", 16)] {
        let err = make_tlas(kind, val).unwrap_err();
        assert!(err.contains("binding 5 (TLAS)") && err.contains("8-slot"), "{kind}({val}): {err}");
    }

    let make_guarded_tlas = |limit: u32, leaky_phi: bool, quad_bcast: bool| -> Result<(), String> {
        let (bool_ty, as_ty, arr, ptr, var, dyn_id, c_false, c_true, extra_cond) = (2, 3, 4, 5, 6, 11, 12, 13, 14);
        let (bb_entry, bb_check, bb_merge, bb_use, bb_exit) = (20, 21, 22, 23, 24);
        let mut m = Module { w: vec![0x0723_0203, 0x0001_0600, 0, 512, 0], next: 50 };
        m.op(OP_TYPE_INT, &[Module::UINT, 32, 0]);
        m.op(20, &[bool_ty]);
        m.op(OP_CONSTANT_FALSE, &[bool_ty, c_false]);
        m.op(OP_CONSTANT_TRUE, &[bool_ty, c_true]);
        m.op(5341, &[as_ty]);
        m.op(OP_TYPE_RUNTIME_ARRAY, &[arr, as_ty]);
        m.op(OP_TYPE_POINTER, &[ptr, 0, arr]);
        m.op(OP_VARIABLE, &[ptr, var, 0]);
        m.op(OP_DECORATE, &[var, 34, 0]);
        m.op(OP_DECORATE, &[var, 33, 5]);
        let lim = m.constant(limit);
        let sg = m.constant(3);
        let lane1 = m.constant(1);
        m.op(OP_LABEL, &[bb_entry]);
        m.next += 1;
        let cmp = m.next;
        m.op(OP_ULESS_THAN, &[bool_ty, cmp, dyn_id, lim]);
        m.op(OP_BRANCH_CONDITIONAL, &[cmp, bb_check, bb_merge]);
        m.op(OP_LABEL, &[bb_check]);
        m.op(OP_BRANCH, &[bb_merge]);
        m.op(OP_LABEL, &[bb_merge]);
        m.next += 1;
        let phi = m.next;
        let fallback = if leaky_phi { c_true } else { c_false };
        m.op(OP_PHI, &[bool_ty, phi, fallback, bb_entry, extra_cond, bb_check]);
        m.op(OP_BRANCH_CONDITIONAL, &[phi, bb_use, bb_exit]);
        m.op(OP_LABEL, &[bb_use]);
        let use_id = if quad_bcast {
            m.next += 1;
            let qb = m.next;
            m.op(OP_GROUP_NON_UNIFORM_QUAD_BROADCAST, &[Module::UINT, qb, sg, dyn_id, lane1]);
            qb
        } else {
            dyn_id
        };
        m.next += 1;
        let ac = m.next;
        m.op(OP_ACCESS_CHAIN, &[ptr, ac, var, use_id]);
        m.op(OP_BRANCH, &[bb_exit]);
        m.op(OP_LABEL, &[bb_exit]);
        let accesses = set0_accesses(&m.w, &|_| Sym::Dynamic, Layout::TABLES);
        check_isolation(&[0], &accesses, Layout::TABLES)
    };
    assert_eq!(make_guarded_tlas(1, false, false), Ok(()));
    assert_eq!(make_guarded_tlas(8, false, false), Ok(()));
    let err_oob = make_guarded_tlas(9, false, false).unwrap_err();
    assert!(err_oob.contains("binding 5 (TLAS)") && err_oob.contains("8-slot"), "{err_oob}");
    let err_leak = make_guarded_tlas(1, true, false).unwrap_err();
    assert!(err_leak.contains("binding 5 (TLAS)") && err_leak.contains("8-slot"), "{err_leak}");
    let err_qb = make_guarded_tlas(8, false, true).unwrap_err();
    assert!(err_qb.contains("binding 5 (TLAS)") && err_qb.contains("8-slot"), "{err_qb}");
}

#[test]
fn append_reorders_stay_inside_the_written_slots() {
    let (initial, a, b) = (words(&[90, 91, 92, 93, 94, 95, 96, 97]), words(&[1, 2, 3, 4, 92, 93, 94, 95]), words(&[5, 6, 7, 8, 92, 93, 94, 95]));
    let written = words(&[1, 2, 3, 4, 5, 6, 7, 8, 96, 97, 98, 99, 70, 71, 72, 73]);
    let initial4 = words(&[60, 61, 62, 63, 64, 65, 66, 67, 96, 97, 98, 99, 70, 71, 72, 73]);
    let reordered = words(&[5, 6, 7, 8, 1, 2, 3, 4, 96, 97, 98, 99, 70, 71, 72, 73]);
    assert_eq!(agree(&written, &reordered, Policy::Multiset(16), &initial4), Agreement::OrderOnly, "two appended records in swapped slots");
    let into_tail = words(&[1, 2, 3, 4, 96, 97, 98, 99, 5, 6, 7, 8, 70, 71, 72, 73]);
    assert_eq!(agree(&written, &into_tail, Policy::Multiset(16), &initial4), Agreement::Differs, "a valid record swapped with an untouched tail slot is no reorder");
    assert_eq!(agree(&a, &b, Policy::Multiset(16), &initial), Agreement::Differs, "different records in the same slot");
    let mut stray = reordered.clone();
    stray[60] ^= 1;
    assert_eq!(agree(&written, &stray, Policy::Multiset(16), &initial4), Agreement::Differs, "a changed byte outside the written slots");
    assert_eq!(agree(&written, &reordered, Policy::Multiset(16), &initial4[..32]), Agreement::Differs, "no initial bytes of the same length, no reorder");
}

#[test]
fn texel_patches_write_the_first_component_of_32_bit_and_half_float_images() {
    let image = |format, texels: Vec<u8>| JobImage { view_type: vk::ImageViewType::TYPE_2D, format, extent: [2, 1, 1], layers: 1, mips: 1, storage: false, texels };
    fn texel(x: u32, _: u32, filled: u32) -> u32 {
        if x == 0 { 1.0f32.to_bits() } else { filled }
    }
    let mut half = image(vk::Format::R16G16B16A16_SFLOAT, (0..16u8).collect());
    patch_texels(&mut half, texel).expect("half float patch");
    assert_eq!(half.texels[..8], [0x00, 0x3c, 2, 3, 4, 5, 6, 7], "1.0f as f16 in component 0, the rest untouched");
    assert_eq!(half.texels[8..], [8, 9, 10, 11, 12, 13, 14, 15], "an unchanged f32 round trip keeps the f16 bits");
    let mut full = image(vk::Format::R32_SFLOAT, vec![0, 0, 0, 0, 9, 9, 9, 9]);
    patch_texels(&mut full, texel).expect("32-bit patch");
    assert_eq!(full.texels, [0, 0, 0x80, 0x3f, 9, 9, 9, 9]);
    assert!(patch_texels(&mut image(vk::Format::R8G8B8A8_UNORM, vec![0; 8]), texel).is_err(), "formats with no 32-bit or half-float component are refused");
}

#[test]
fn tree_cull_visible_index_list_is_a_four_byte_multiset() {
    let policy_of = |table: u8, entry: u32| TREE_CULL_POLICIES.iter().find(|p| p.0 == table && p.1 == entry).map(|p| p.2);
    assert_eq!(policy_of(0, 185), Some(Policy::Multiset(4)), "table 0 entry 185 is appended dword by dword across workgroups");
    assert_eq!(policy_of(1, 2), Some(Policy::Multiset(16)));
    let policy = policy_of(0, 185).expect("entry 185 policy");
    let initial = words(&[0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7]);
    let run = words(&[2, 1, 7, 9, 0xa4, 0xa5, 0xa6, 0xa7]);
    let reordered = words(&[7, 9, 1, 2, 0xa4, 0xa5, 0xa6, 0xa7]);
    assert_eq!(agree(&run, &reordered, policy, &initial), Agreement::OrderOnly, "appended dwords land in any workgroup order");
    let other_value = words(&[7, 9, 1, 3, 0xa4, 0xa5, 0xa6, 0xa7]);
    assert_eq!(agree(&run, &other_value, policy, &initial), Agreement::Differs, "a different appended value is no reorder");
    let into_tail = words(&[7, 9, 1, 0xa3, 2, 0xa5, 0xa6, 0xa7]);
    assert_eq!(agree(&run, &into_tail, policy, &initial), Agreement::Differs, "an append into a slot the other run left untouched is no reorder");
    for spec in [&SEEDS[0], &SEEDS[1]] {
        assert!(std::ptr::eq(spec.policies, TREE_CULL_POLICIES), "{} shares the BatchCull policies", spec.name);
    }
}

#[test]
fn tree_cull_workgroups_append_into_disjoint_output_lists() {
    let mut patched = BTreeMap::<usize, u32>::new();
    for p in tree_cull_batches().iter().filter(|p| p.table == 0 && p.entry == 86) {
        for (i, &w) in p.words.iter().enumerate() {
            assert!(patched.insert(p.at + 4 * i, w).is_none(), "two patches write table 0 entry 86 +{:#x}", p.at + 4 * i);
        }
    }
    let mut lists = Vec::new();
    for g in 0..TREE_BATCHES.len() {
        for l in 0..TREE_CULL_LISTS {
            let at = g * TREE_BATCH_BYTES as usize + TREE_LIST_WORD + 4 * l;
            let base = *patched.get(&at).unwrap_or_else(|| panic!("batch {g} list {l}: +{at:#x} is unpatched seed noise, a base every workgroup may share"));
            lists.push((base, base + TREE_LIST_BYTES, g, l));
        }
    }
    lists.sort_unstable();
    for pair in lists.windows(2) {
        assert!(pair[0].1 <= pair[1].0, "batch {} list {} overlaps batch {} list {}", pair[0].2, pair[0].3, pair[1].2, pair[1].3);
    }
    let region = region_len(&SEEDS[0], None, 0, 185) as u32;
    assert!(lists.iter().all(|l| l.1 <= region), "a list ends past the {region}-byte table 0 entry 185 region, where its stores are dropped");
    assert!(lists[0].0 >= TREE_LISTS_AT, "lists start below the per-batch counter area");
    assert_eq!(region_len(&SEEDS[1], None, 0, 185), region as usize, "the ImposterOnly twin shares the BatchCull layout");
}

#[test]
fn torn_records_are_never_accepted_as_reorders() {
    let a = words(&[1, 2, 3, 4, 5, 6, 7, 8]);
    let b = words(&[5, 6, 7, 8, 1, 2, 3, 4]);
    let torn = words(&[1, 6, 7, 8, 5, 2, 3, 4]);
    assert_eq!(agree(&a, &a, Policy::Exact, &ZEROS), Agreement::Exact);
    assert_eq!(agree(&a, &b, Policy::Exact, &ZEROS), Agreement::Differs, "exact regions never fall back to a multiset");
    assert_eq!(agree(&a, &torn, Policy::Exact, &ZEROS), Agreement::Differs);
    assert_eq!(agree(&a, &b, Policy::Multiset(16), &ZEROS), Agreement::OrderOnly);
    assert_eq!(agree(&a, &torn, Policy::Multiset(16), &ZEROS), Agreement::Differs, "a record split across appends is no reorder");
    assert_eq!(agree(&a, &b, Policy::Multiset(12), &ZEROS), Agreement::Differs, "a region that is no whole number of records never compares as one");
    fn all(x: &[u8]) -> Vec<&[u8]> {
        vec![x; REPEATS]
    }
    fn last<'a>(x: &'a [u8], odd: &'a [u8]) -> Vec<&'a [u8]> {
        let mut v = all(x);
        v[REPEATS - 1] = odd;
        v
    }
    assert_eq!(classify([&all(&a), &last(&a, &torn), &all(&a)], Policy::Exact, false, &ZEROS), Class::Unstable([false, true, false]));
    assert_eq!(classify([&all(&a), &last(&a, &torn), &all(&a)], Policy::Multiset(16), false, &ZEROS), Class::Unstable([false, true, false]), "a torn repeat is instability, not a reorder");
    assert_eq!(classify([&all(&a), &last(&b, &a), &all(&b)], Policy::Multiset(16), false, &ZEROS), Class::Unstable([false, true, false]), "a reordered later RADV wave64 repeat is instability, not a reorder");
    assert_eq!(classify([&all(&b), &all(&b), &last(&b, &a)], Policy::Multiset(16), false, &ZEROS), Class::Unstable([false, false, true]), "and so is a reordered RADV wave32 repeat");
    assert_eq!(classify([&last(&b, &a), &all(&b), &all(&b)], Policy::Multiset(16), false, &ZEROS), Class::OrderOnly, "only RTX repeats may reorder an append list");
    assert_eq!(classify([&all(&a), &last(&b, &a), &all(&b)], Policy::Exact, false, &ZEROS), Class::Unstable([false, true, false]));
    assert_eq!(classify([&all(&a), &all(&torn), &all(&torn)], Policy::Multiset(16), false, &ZEROS), Class::VendorSplit);
    assert_eq!(classify([&all(&a), &all(&a), &all(&b)], Policy::Multiset(16), false, &ZEROS), Class::WaveLowering, "RADV wave64 and wave32 never differ by record order alone");
    assert_eq!(classify([&all(&b), &all(&a), &all(&b)], Policy::Multiset(16), false, &ZEROS), Class::WaveLowering);
    assert_eq!(classify([&all(&b), &all(&a), &all(&a)], Policy::Multiset(16), false, &ZEROS), Class::OrderOnly, "only RTX may reorder an append list");
    let f = fixture(&[0]);
    assert!(f.regions[0].declared.is_some_and(|u| u.kind == ResourceType::Uav && u.stride == 16));
    assert!(out_regions(&SWEEP_SPEC, &f).iter().all(|r| matches!(r.policy, Policy::Exact)), "structured UAVs compare exactly unless a per-hash spec names an append list");
    let tree = out_regions(&SEEDS[0], &fixture(&[0, 1]));
    let lists: Vec<&str> = tree.iter().filter(|r| matches!(r.policy, Policy::Multiset(_))).map(|r| r.name.as_str()).collect();
    assert!(lists.len() == 2 && lists[0].starts_with("table 0 entry 185 ") && lists[1].starts_with("table 1 entry 2 "), "{lists:?}");
}

#[test]
fn tables_are_guarded_and_slot_zero_is_null() {
    for n in 1..=MAX_TABLES as usize {
        let table = Layout::TABLES.heap_table(n);
        assert_eq!(table.len() as u32, heap_entries(n));
        let mut live = BTreeSet::new();
        for k in 0..n {
            for e in [0, 1, TABLE_ENTRIES - 1] {
                assert_eq!(resolve_heap(&table, table_base(k) + e), Layout::TABLES.live_slot(k, e));
            }
            assert_eq!(resolve_heap(&table, table_base(k) + TABLE_ENTRIES), TITLE_NULL, "entry {TABLE_ENTRIES} of table {k} must not alias the next table");
            if k + 1 == n {
                assert_eq!(resolve_heap(&table, table_base(k) + 2 * TABLE_ENTRIES - 1), TITLE_NULL);
            }
            assert_eq!(resolve_heap(&table, table_base(k) - 1), table_header(TABLE_ENTRIES), "the word before table {k} is its tagged header");
            assert_eq!(Layout::TABLES.slot_of_heap(n, table_base(k) + TABLE_ENTRIES), None);
            live.extend((0..TABLE_ENTRIES).map(|e| Layout::TABLES.live_slot(k, e)));
        }
        assert_eq!(live.len(), n * TABLE_ENTRIES as usize);
        assert!(live.iter().all(|&s| Layout::TABLES.is_live(s)) && [NULL_SLOT, TITLE_NULL, HEAP_LIMIT].iter().all(|s| !Layout::TABLES.is_live(*s)), "live slots sit above the title range and below the heap limit");
        assert!(live.iter().all(|&s| s > CORPUS_HEAP.title), "no index the title heap clamp lets through is live");
        assert!(!table.contains(&NULL_SLOT), "no heap entry names the null slot");
        for h in [heap_entries(n), heap_entries(n) + 7, u32::MAX] {
            assert_eq!(resolve_heap(&table, h), NULL_SLOT, "a checked read past the tables yields 0");
        }
    }
    let f = fixture(&[0, 3]);
    assert_eq!(ud_word(&f.tables, &f.constants, RootType::Table, 3, 0), table_base(1) * ENTRY_BYTES);
    let set0 = f.set0_bindings();
    assert_eq!(set0.iter().map(|b| b.binding).collect::<Vec<_>>(), [2, 6]);
    for b in &set0 {
        assert_eq!(b.slots.len(), N_SLOTS);
        for s in (0..FIRST_LIVE).chain([HEAP_LIMIT]) {
            let want = if (b.binding, s) == (2, LOOP_SLOT) { Set0Desc::Buffer { buf: B_LOOP_REPORT, offset: 0, range: LOOP_REPORT_BYTES as u64 } } else { Set0Desc::Null };
            assert_eq!(b.slots[s as usize], want, "binding {} slot {s}", b.binding);
        }
        for r in &f.regions {
            let (offset, range) = match b.slots[r.slot as usize] {
                Set0Desc::Buffer { offset, range, .. } | Set0Desc::Texel { offset, range, .. } => (offset, range),
                other => panic!("binding {} slot {}: {other:?}", b.binding, r.slot),
            };
            assert_eq!((offset, range), (r.offset as u64, r.len as u64), "each view covers exactly its own region");
        }
    }
    let mut spans: Vec<(usize, usize)> = f.regions.iter().map(|r| (r.offset, r.offset + r.len)).collect();
    spans.sort_unstable();
    assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "regions are disjoint");
    let table = Layout::TABLES.heap_table(f.tables.len());
    let first = &f.regions[0];
    assert_eq!(set0[0].slots[resolve_heap(&table, table_base(0)) as usize], Set0Desc::Buffer { buf: B_ARENA, offset: first.offset as u64, range: first.len as u64 });
    assert_eq!(set0[0].slots[resolve_heap(&table, table_base(0) + TABLE_ENTRIES) as usize], Set0Desc::Null, "entry {TABLE_ENTRIES} of table 0 reads the title null, not table 1 entry 0");
    assert_eq!(set0[0].slots[resolve_heap(&table, heap_entries(2) + 1) as usize], Set0Desc::Null, "an out-of-range checked read lands on the null slot");
}

enum Index {
    Table { ud: u32, entry: u32 },
    Dynamic { ud: u32 },
    Absolute { heap: u32 },
    Clamped { at_most: u32 },
    QuadSlot { bounded: bool },
    Scaled { ud: u32, mul: u32, entry: u32 },
    Sum { a: u32, b: u32, entry: u32 },
    ShiftWrap { ud: u32, by: u32 },
    Masked { ud: u32, mask: u32 },
    MergedMask { ud: u32, mask: u32 },
    UMaxDirect { at_least: u32, at_most: u32 },
    OtherGlobal { ud: u32, entry: u32, global: u32 },
    VectorRoute { ud: u32, insert: bool },
    DirectConst { slot: u32 },
    AddThenMul { ud: u32, add: u32, mul: u32 },
    PairedNull { ud: u32, entry: u32, ty: u32 },
    NullByte { ud: u32, entry: u32 },
    UMaxNull { at_least: u32 },
}

struct Module {
    w: Vec<u32>,
    next: u32,
}

impl Module {
    const UINT: u32 = 1;

    fn op(&mut self, code: u32, args: &[u32]) {
        self.w.push(((args.len() as u32 + 1) << 16) | code);
        self.w.extend_from_slice(args);
    }

    fn value(&mut self, code: u32, args: &[u32]) -> u32 {
        self.next += 1;
        let id = self.next;
        let mut full = vec![Self::UINT, id];
        full.extend_from_slice(args);
        self.op(code, &full);
        id
    }

    fn constant(&mut self, v: u32) -> u32 {
        self.value(OP_CONSTANT, &[v])
    }

    fn null(&mut self, ty: u32) -> u32 {
        self.next += 1;
        let id = self.next;
        self.op(OP_CONSTANT_NULL, &[ty, id]);
        id
    }
}

const FLOAT: u32 = 21;
const UVEC4: u32 = 22;
const USTRUCT: u32 = 23;

/// A compute module whose set-0 binding 2 is indexed the way the translator lowers table views: the checked-load helper `u32 f(u64, u32, u32, u64)` called with the tables global's address and size (loaded from the globals block through push dwords 0-1) and byte ((user data + offset) >> 5) << 2, clamped to the heap limit.
fn table_module(reads: &[Index]) -> Vec<u32> {
    table_module_signed(reads, false)
}

/// `table_module` with the helper declared over signed `i32`/`i64` types when `signed` is set.
fn table_module_signed(reads: &[Index], signed: bool) -> Vec<u32> {
    let (block, array, ptr, var, pc_block, pc_ptr, pc_var, unknown, ext, func, ulong, fn_ty, sint, slong) = (2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 19, 20);
    let mut m = Module { w: vec![0x0723_0203, 0x0001_0600, 0, 4096, 0], next: 100 };
    m.op(OP_TYPE_INT, &[Module::UINT, 32, 0]);
    m.op(OP_TYPE_INT, &[ulong, 64, 0]);
    m.op(OP_TYPE_INT, &[sint, 32, 1]);
    m.op(OP_TYPE_INT, &[slong, 64, 1]);
    m.op(22, &[FLOAT, 32]);
    m.op(23, &[UVEC4, Module::UINT, 4]);
    m.op(30, &[USTRUCT, Module::UINT]);
    let (ret, wide, narrow) = if signed { (sint, slong, sint) } else { (Module::UINT, ulong, Module::UINT) };
    m.op(30, &[block, Module::UINT]);
    m.op(29, &[array, block]);
    m.op(32, &[ptr, 12, array]);
    m.op(OP_VARIABLE, &[ptr, var, 12]);
    m.op(71, &[var, 34, 0]);
    m.op(71, &[var, 33, 2]);
    m.op(30, &[pc_block, Module::UINT]);
    m.op(32, &[pc_ptr, 9, pc_block]);
    m.op(OP_VARIABLE, &[pc_ptr, pc_var, 9]);
    m.op(33, &[fn_ty, ret, wide, narrow, narrow, wide]);
    m.op(OP_FUNCTION, &[ret, func, 0, fn_ty]);
    for (id, ty) in [(15, wide), (16, narrow), (17, narrow), (18, wide)] {
        m.op(OP_FUNCTION_PARAMETER, &[ty, id]);
    }
    m.op(56, &[]);
    let (c0, c2, c5, limit) = (m.constant(0), m.constant(2), m.constant(5), m.constant(HEAP_LIMIT));
    let pc_word = |m: &mut Module, dword: u32| {
        let at = m.constant(dword);
        let chain = m.value(OP_ACCESS_CHAIN, &[pc_var, c0, at]);
        m.value(OP_LOAD, &[chain])
    };
    let globals = |m: &mut Module, off: u32| {
        let g = PC_OFF_GLOBALS_BDA / 4;
        let (lo, hi) = (pc_word(m, g), pc_word(m, g + 1));
        let (lo, hi) = (m.value(OP_UCONVERT, &[lo]), m.value(OP_UCONVERT, &[hi]));
        let c32 = m.constant(32);
        let hi = m.value(OP_SHIFT_LEFT, &[hi, c32]);
        let mut addr = m.value(OP_BITWISE_OR, &[lo, hi]);
        if off != 0 {
            let c = m.constant(off);
            addr = m.value(OP_IADD, &[addr, c]);
        }
        let p = m.value(OP_CONVERT_U_TO_PTR, &[addr]);
        m.value(OP_LOAD, &[p])
    };
    let call = |m: &mut Module, global: u32, byte: u32| {
        let (addr, size, zero) = (globals(m, global), globals(m, global + 8), globals(m, GLOBAL_OFF_ZERO_VA));
        m.value(OP_FUNCTION_CALL, &[func, addr, size, byte, zero])
    };
    let checked_read = |m: &mut Module, global: u32, byte: u32| {
        let slot = call(m, global, byte);
        m.value(OP_EXT_INST, &[ext, GLSL_UMIN, slot, limit])
    };
    let ud_word = |m: &mut Module, ud: u32| pc_word(m, (PC_USER_DATA / 4) as u32 + ud);
    let entry_byte = |m: &mut Module, ud: u32, entry: u32| {
        let base = ud_word(m, ud);
        let off = m.constant(entry * ENTRY_BYTES);
        let addr = m.value(OP_IADD, &[base, off]);
        let e = m.value(194, &[addr, c5]);
        m.value(OP_SHIFT_LEFT, &[e, c2])
    };
    let at_entry = |m: &mut Module, addr: u32, global: u32| {
        let entry = m.value(194, &[addr, c5]);
        let byte = m.value(OP_SHIFT_LEFT, &[entry, c2]);
        checked_read(m, global, byte)
    };
    let (taken, skipped) = (30, 31);
    let tables = GLOBAL_OFF_TABLES;
    for read in reads {
        let index = match *read {
            Index::Table { ud, entry } | Index::OtherGlobal { ud, entry, .. } => {
                let global = if let Index::OtherGlobal { global, .. } = *read { global } else { tables };
                let base = ud_word(&mut m, ud);
                let off = m.constant(entry * ENTRY_BYTES);
                let addr = m.value(OP_IADD, &[base, off]);
                at_entry(&mut m, addr, global)
            }
            Index::Dynamic { ud } => {
                let base = ud_word(&mut m, ud);
                let off = m.value(OP_LOAD, &[unknown]);
                let addr = m.value(OP_IADD, &[base, off]);
                at_entry(&mut m, addr, tables)
            }
            Index::Absolute { heap } => {
                let byte = m.constant(heap * 4);
                checked_read(&mut m, tables, byte)
            }
            Index::QuadSlot { bounded } => {
                let data = m.value(OP_LOAD, &[unknown]);
                let scope = m.constant(3);
                let bound = m.constant(FIRST_LIVE - 1);
                let slot = if bounded { m.value(OP_EXT_INST, &[ext, GLSL_UMIN, data, bound]) } else { data };
                let lane = m.value(OP_GROUP_NON_UNIFORM_QUAD_BROADCAST, &[scope, slot, c0]);
                let cond = m.value(OP_IEQUAL, &[data, c0]);
                let selected = m.value(OP_SELECT, &[cond, lane, c0]);
                m.value(OP_EXT_INST, &[ext, GLSL_UMIN, selected, limit])
            }
            Index::Clamped { at_most } => {
                let data = m.value(OP_LOAD, &[unknown]);
                let bound = m.constant(at_most);
                let clamped = m.value(OP_EXT_INST, &[ext, GLSL_UMIN, data, bound]);
                m.value(OP_EXT_INST, &[ext, GLSL_UMIN, clamped, limit])
            }
            Index::UMaxDirect { at_least, at_most } => {
                let data = m.value(OP_LOAD, &[unknown]);
                let (lo, hi) = (m.constant(at_least), m.constant(at_most));
                let clamped = m.value(OP_EXT_INST, &[ext, GLSL_UMIN, data, hi]);
                m.value(OP_EXT_INST, &[ext, GLSL_UMAX, lo, clamped])
            }
            Index::Scaled { ud, mul, entry } => {
                let base = ud_word(&mut m, ud);
                let k = m.constant(mul);
                let scaled = m.value(132, &[base, k]);
                let off = m.constant(entry * ENTRY_BYTES);
                let addr = m.value(OP_IADD, &[scaled, off]);
                at_entry(&mut m, addr, tables)
            }
            Index::Sum { a, b, entry } => {
                let (x, y) = (ud_word(&mut m, a), ud_word(&mut m, b));
                let sum = m.value(OP_IADD, &[x, y]);
                let off = m.constant(entry * ENTRY_BYTES);
                let addr = m.value(OP_IADD, &[sum, off]);
                at_entry(&mut m, addr, tables)
            }
            Index::ShiftWrap { ud, by } => {
                let base = ud_word(&mut m, ud);
                let c = m.constant(by);
                let up = m.value(OP_SHIFT_LEFT, &[base, c]);
                let down = m.value(194, &[up, c]);
                at_entry(&mut m, down, tables)
            }
            Index::Masked { ud, mask } => {
                let base = ud_word(&mut m, ud);
                let c = m.constant(mask);
                let masked = m.value(199, &[base, c]);
                let addr = m.value(OP_IADD, &[base, masked]);
                at_entry(&mut m, addr, tables)
            }
            Index::VectorRoute { ud, insert } => {
                let base = ud_word(&mut m, ud);
                let vector = if insert {
                    let lanes = m.value(OP_LOAD, &[unknown]);
                    m.value(78, &[lanes, base, c0])
                } else {
                    base
                };
                let lane = m.value(77, &[vector, c0]);
                let addr = m.value(OP_IADD, &[base, lane]);
                at_entry(&mut m, addr, tables)
            }
            Index::DirectConst { slot } => m.constant(slot),
            Index::AddThenMul { ud, add, mul } => {
                let base = ud_word(&mut m, ud);
                let (a, k) = (m.constant(add), m.constant(mul));
                let sum = m.value(OP_IADD, &[base, a]);
                let product = m.value(132, &[sum, k]);
                at_entry(&mut m, product, tables)
            }
            Index::MergedMask { ud, mask } => {
                let base = ud_word(&mut m, ud);
                let (c, step) = (m.constant(mask), m.constant(ENTRY_BYTES));
                let masked = m.value(199, &[base, c]);
                let next = m.value(OP_IADD, &[base, step]);
                let cond = m.value(OP_LOAD, &[unknown]);
                let merged = m.value(OP_SELECT, &[cond, next, masked]);
                at_entry(&mut m, merged, tables)
            }
            Index::PairedNull { ud, entry, ty } => {
                let byte = entry_byte(&mut m, ud, entry);
                let slot = call(&mut m, tables, byte);
                let null = m.null(ty);
                let phi = m.value(OP_PHI, &[slot, taken, null, skipped]);
                m.value(OP_EXT_INST, &[ext, GLSL_UMIN, phi, limit])
            }
            Index::NullByte { ud, entry } => {
                let byte = entry_byte(&mut m, ud, entry);
                let null = m.null(Module::UINT);
                let phi = m.value(OP_PHI, &[byte, taken, null, skipped]);
                checked_read(&mut m, tables, phi)
            }
            Index::UMaxNull { at_least } => {
                let null = m.null(Module::UINT);
                let lo = m.constant(at_least);
                m.value(OP_EXT_INST, &[ext, GLSL_UMAX, null, lo])
            }
        };
        m.next += 1;
        let id = m.next;
        m.op(OP_ACCESS_CHAIN, &[ptr, id, var, index]);
    }
    m.w
}

fn probe() -> SpirvShader {
    use crate::asm::{op::S_ENDPGM, sopp};
    crate::oracle::translate_container("isolation_probe", &crate::container::container(&[sopp(S_ENDPGM, 0)], 64, 0), 64).expect("translate the probe")
}

/// Runs the real fixture builder (the admission path) on the probe with `reads` as its set-0 indexing and `tables` bound by user data.
fn admit_probe(tables: &[u8], reads: &[Index], resources: &[UsedResource]) -> Result<Fixture, String> {
    let mut s = probe();
    s.spirv = table_module(reads);
    s.user_data = tables.iter().enumerate().map(|(i, &t)| UserData { index: i as u32, slot: t, root: RootType::Table, dword: 0 }).collect();
    build_fixture(&SWEEP_SPEC, resources, &[&s, &s], 1, 0)
}

fn verified_prov(accesses: Vec<AccessProvenance>) -> VerifiedProvenance {
    VerifiedProvenance {
        compiler_verified: true,
        accesses: Some(accesses),
        loop_caps: Vec::new(),
        loop_cap_guards: Some(Vec::new()),
        has_loop_back_edges: false,
        has_loop_report: false,
    }
}

#[test]
fn v2_translated_kernel_builds_fixture_via_verified_provenance_without_scanner() {
    let kernel = crate::fuzz::loaded_buffer(crate::fuzz::DescriptorSource::Table);
    let container = crate::container::table_container(&kernel.code, false);
    let (shader, prov) = translate_container_in_heap_with_provenance(
        "v2_provenance_table_kernel",
        &container,
        64,
        Some(CORPUS_HEAP),
        cpu_compute_caps(),
    )
    .expect("translate real V2 table kernel");
    assert!(prov.compiler_verified);
    assert!(prov.accesses.is_some());
    assert!(prov.loop_cap_guards.is_some());
    verify_v2_provenance(&prov).expect("verified V2 provenance");
    assert!(
        prov.accesses.as_deref().unwrap().iter().any(|ap| {
            matches!(ap.kind, DescKind::Buffer)
                && ap.bounds_verified
                && ap.arms.iter().any(|arm| matches!(arm, ProvenanceArm::Table { slot: 0, .. } | ProvenanceArm::TableDynamic { slot: 0 }))
        }),
        "expected table-backed buffer provenance: {:?}",
        prov.accesses
    );
    let fixture = build_fixture_with_provenance(&SWEEP_SPEC, &[], &[FixtureShader::V2(&shader, &prov)], 1, 0)
        .expect("V2 kernel builds fixture from VerifiedProvenance");
    assert_eq!(fixture.tables, [0]);
    assert_eq!(
        refused(build_fixture(&SWEEP_SPEC, &[], &[&shader], 1, 0)),
        DIRECT,
        "retired V2 SPIR-V opcode scanner must not accept V2 table lookups without VerifiedProvenance"
    );
}

#[test]
fn verified_provenance_dynamic_table_access_requires_single_bound_table() {
    let dyn_prov = verified_prov(vec![AccessProvenance {
        offset: 0,
        kind: DescKind::Buffer,
        role: AccessRole::Read,
        arms: vec![ProvenanceArm::TableDynamic { slot: 0 }, ProvenanceArm::Direct(NULL_SLOT)],
        bounds_verified: true,
        non_uniform: false,
        storage: false,
        texel: None,
        depth: false,
        title_limit: None,
    }]);
    let mut one_table = probe();
    one_table.user_data = vec![UserData { index: 0, slot: 0, root: RootType::Table, dword: 0 }];
    build_fixture_with_provenance(&SWEEP_SPEC, &[], &[FixtureShader::V2(&one_table, &dyn_prov)], 1, 0)
        .expect("dynamic table access is admitted when a single table is bound");

    let mut two_tables = one_table.clone();
    two_tables.user_data.push(UserData { index: 1, slot: 3, root: RootType::Table, dword: 0 });
    assert_eq!(
        refused(build_fixture_with_provenance(&SWEEP_SPEC, &[], &[FixtureShader::V2(&two_tables, &dyn_prov)], 1, 0)),
        "set-0 binding 2 has a dynamic table index with 2 tables bound; table isolation is unproven"
    );

    let oob_prov = verified_prov(vec![AccessProvenance {
        offset: 4,
        kind: DescKind::Buffer,
        role: AccessRole::Read,
        arms: vec![ProvenanceArm::Table { slot: 3, entry: TABLE_ENTRIES }, ProvenanceArm::Direct(NULL_SLOT)],
        bounds_verified: true,
        non_uniform: false,
        storage: false,
        texel: None,
        depth: false,
        title_limit: None,
    }]);
    assert_eq!(
        refused(build_fixture_with_provenance(&SWEEP_SPEC, &[], &[FixtureShader::V2(&two_tables, &oob_prov)], 1, 0)),
        format!("set-0 binding 2 reads table 3 entry {TABLE_ENTRIES}, outside its own {TABLE_ENTRIES}-entry table")
    );
}

#[test]
fn verified_provenance_routes_sampled_vs_storage_bindings_and_enforces_f113() {
    let spirv = set0_module(&[
        (0, 1, true, 0),
        (1, 1, true, 0),
        (3, 5, true, 0),
        (6, 5, false, 0),
    ]);
    let resources = [
        UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 16, dwords: 8, user_data: 0, slot: 0 },
        UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 16, dwords: 8, user_data: 0, slot: 0 },
    ];
    let img2d = DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false });
    let prov = verified_prov(vec![
        AccessProvenance { offset: 0, kind: img2d, role: AccessRole::Sample, arms: vec![ProvenanceArm::Table { slot: 0, entry: 0 }], bounds_verified: true, non_uniform: false, storage: false, texel: Some(AccessTexel::Float), depth: false, title_limit: None },
        AccessProvenance { offset: 4, kind: img2d, role: AccessRole::Read, arms: vec![ProvenanceArm::Table { slot: 0, entry: 0 }], bounds_verified: true, non_uniform: false, storage: false, texel: Some(AccessTexel::Float), depth: false, title_limit: None },
        AccessProvenance { offset: 8, kind: img2d, role: AccessRole::Read, arms: vec![ProvenanceArm::Table { slot: 0, entry: 1 }], bounds_verified: true, non_uniform: false, storage: true, texel: Some(AccessTexel::Float), depth: false, title_limit: None },
        AccessProvenance { offset: 12, kind: img2d, role: AccessRole::Write, arms: vec![ProvenanceArm::Table { slot: 0, entry: 1 }], bounds_verified: true, non_uniform: false, storage: true, texel: Some(AccessTexel::Float), depth: false, title_limit: None },
        AccessProvenance { offset: 16, kind: img2d, role: AccessRole::Atomic, arms: vec![ProvenanceArm::Table { slot: 0, entry: 1 }], bounds_verified: true, non_uniform: false, storage: true, texel: Some(AccessTexel::Float), depth: false, title_limit: None },
        AccessProvenance { offset: 20, kind: DescKind::TypedBuffer, role: AccessRole::Sample, arms: vec![ProvenanceArm::Table { slot: 0, entry: 0 }], bounds_verified: true, non_uniform: false, storage: false, texel: Some(AccessTexel::Float), depth: false, title_limit: None },
        AccessProvenance { offset: 24, kind: DescKind::TypedBuffer, role: AccessRole::Read, arms: vec![ProvenanceArm::Table { slot: 0, entry: 0 }], bounds_verified: true, non_uniform: false, storage: false, texel: Some(AccessTexel::Float), depth: false, title_limit: None },
        AccessProvenance { offset: 28, kind: DescKind::TypedBuffer, role: AccessRole::Read, arms: vec![ProvenanceArm::Table { slot: 0, entry: 1 }], bounds_verified: true, non_uniform: false, storage: true, texel: Some(AccessTexel::Uint), depth: false, title_limit: None },
        AccessProvenance { offset: 32, kind: DescKind::TypedBuffer, role: AccessRole::Write, arms: vec![ProvenanceArm::Table { slot: 0, entry: 1 }], bounds_verified: true, non_uniform: false, storage: true, texel: Some(AccessTexel::Uint), depth: false, title_limit: None },
        AccessProvenance { offset: 36, kind: DescKind::TypedBuffer, role: AccessRole::Atomic, arms: vec![ProvenanceArm::Table { slot: 0, entry: 1 }], bounds_verified: true, non_uniform: false, storage: true, texel: Some(AccessTexel::Uint), depth: false, title_limit: None },
    ]);
    let accesses = set0_accesses_from_provenance(&prov, &[0], &resources, &spirv, Layout::TABLES).expect("provenance accesses");
    let got: Vec<(u32, Option<Numeric>)> = accesses
        .iter()
        .map(|a| (a.binding, match a.ty { VarTy::Image(t) => Some(t.numeric), _ => None }))
        .collect();
    assert_eq!(
        got,
        vec![
            (0, Some(Numeric::Float)),
            (0, Some(Numeric::Float)),
            (1, Some(Numeric::Float)),
            (1, Some(Numeric::Float)),
            (1, Some(Numeric::Float)),
            (3, Some(Numeric::Float)),
            (3, Some(Numeric::Float)),
            (6, Some(Numeric::Uint)),
            (6, Some(Numeric::Uint)),
            (6, Some(Numeric::Uint)),
        ]
    );

    let mut v2_float = probe();
    v2_float.spirv = set0_module(&[(0, 1, true, 0), (3, 5, true, 0)]);
    v2_float.user_data = vec![UserData { index: 0, slot: 0, root: RootType::Table, dword: 0 }];
    let v2_float_prov = verified_prov(vec![
        AccessProvenance { offset: 0, kind: img2d, role: AccessRole::Sample, arms: vec![ProvenanceArm::Table { slot: 0, entry: 0 }], bounds_verified: true, non_uniform: false, storage: false, texel: Some(AccessTexel::Float), depth: false, title_limit: None },
        AccessProvenance { offset: 4, kind: DescKind::TypedBuffer, role: AccessRole::Sample, arms: vec![ProvenanceArm::Table { slot: 0, entry: 0 }], bounds_verified: true, non_uniform: false, storage: false, texel: Some(AccessTexel::Float), depth: false, title_limit: None },
    ]);
    let mut v2_uint_texel = v2_float.clone();
    v2_uint_texel.spirv = set0_module(&[(3, 5, false, 0)]);
    let v2_uint_texel_prov = verified_prov(vec![AccessProvenance {
        offset: 0,
        kind: DescKind::TypedBuffer,
        role: AccessRole::Sample,
        arms: vec![ProvenanceArm::Table { slot: 0, entry: 0 }],
        bounds_verified: true,
        non_uniform: false,
        storage: false,
        texel: Some(AccessTexel::Uint),
        depth: false,
        title_limit: None,
    }]);
    let texel_err = refused(build_fixture_with_provenance(
        &SWEEP_SPEC,
        &resources,
        &[FixtureShader::V2(&v2_float, &v2_float_prov), FixtureShader::V2(&v2_uint_texel, &v2_uint_texel_prov)],
        1,
        0,
    ));
    assert!(texel_err.contains("F113") && texel_err.contains("binding 3"), "{texel_err}");

    let mut rep_img_uint = v2_float.clone();
    rep_img_uint.spirv = live_typed_module(&[(0, 1, false, 30, Some(0))], false);
    let img_err = refused(build_fixture_bound_with_provenance(
        &SWEEP_SPEC,
        &resources,
        &[FixtureShader::V2(&v2_float, &v2_float_prov)],
        &[FixtureShader::External(&rep_img_uint)],
        1,
        0,
    ));
    assert!(img_err.contains("F113") && img_err.contains("binding 0"), "{img_err}");

    let mut v2_mixed = v2_float.clone();
    v2_mixed.spirv = set0_module(&[(0, 1, true, 0), (0, 1, false, 0)]);
    let v2_mixed_prov = verified_prov(vec![
        AccessProvenance { offset: 0, kind: img2d, role: AccessRole::Sample, arms: vec![ProvenanceArm::Table { slot: 0, entry: 0 }], bounds_verified: true, non_uniform: false, storage: false, texel: Some(AccessTexel::Float), depth: false, title_limit: None },
        AccessProvenance { offset: 4, kind: img2d, role: AccessRole::Read, arms: vec![ProvenanceArm::Table { slot: 0, entry: 1 }], bounds_verified: true, non_uniform: false, storage: false, texel: Some(AccessTexel::Uint), depth: false, title_limit: None },
    ]);
    let mixed_accesses = set0_accesses_from_provenance(&v2_mixed_prov, &[0], &resources, &v2_mixed.spirv, Layout::TABLES).expect("mixed texel accesses");
    let mixed_got: Vec<(u32, Option<Numeric>, BTreeSet<Arm>)> = mixed_accesses
        .iter()
        .map(|a| (a.binding, match a.ty { VarTy::Image(t) => Some(t.numeric), _ => None }, a.arms.clone()))
        .collect();
    assert_eq!(
        mixed_got,
        vec![
            (0, Some(Numeric::Float), BTreeSet::from([Arm::Table { k: 0, entry: 0 }])),
            (0, Some(Numeric::Uint), BTreeSet::from([Arm::Table { k: 0, entry: 1 }])),
        ]
    );
    build_fixture_with_provenance(&SWEEP_SPEC, &resources, &[FixtureShader::V2(&v2_mixed, &v2_mixed_prov)], 1, 0)
        .expect("distinct float and uint entries on binding 0 resolve without cross-product F113 ambiguity");
}

#[test]
fn verified_provenance_fails_closed_on_missing_unverified_or_mismatched_guards() {
    let base = verified_prov(vec![]);
    verify_v2_provenance(&base).expect("clean verified provenance");

    let unverified = VerifiedProvenance { compiler_verified: false, ..base.clone() };
    assert!(verify_v2_provenance(&unverified).is_err());

    let missing_accesses = VerifiedProvenance { accesses: None, ..base.clone() };
    assert!(verify_v2_provenance(&missing_accesses).is_err());

    let missing_guards = VerifiedProvenance { loop_cap_guards: None, ..base.clone() };
    assert!(verify_v2_provenance(&missing_guards).is_err());

    let matching_caps = VerifiedProvenance {
        loop_caps: vec![LoopCap { offset: 0x20, limit: 64 }],
        loop_cap_guards: Some(vec![LoopCapGuard { offset: 0x20, limit: 64, has_report: true }]),
        ..base.clone()
    };
    verify_v2_provenance(&matching_caps).expect("matching loop_caps and loop_cap_guards");

    let cap_without_guard = VerifiedProvenance {
        loop_caps: vec![LoopCap { offset: 0x20, limit: 64 }],
        loop_cap_guards: Some(vec![]),
        ..base.clone()
    };
    assert!(verify_v2_provenance(&cap_without_guard).is_err());

    let guard_without_cap = VerifiedProvenance {
        loop_caps: vec![],
        loop_cap_guards: Some(vec![LoopCapGuard { offset: 0x20, limit: 64, has_report: true }]),
        ..base.clone()
    };
    assert!(verify_v2_provenance(&guard_without_cap).is_err());

    let mismatched_limit = VerifiedProvenance {
        loop_caps: vec![LoopCap { offset: 0x20, limit: 64 }],
        loop_cap_guards: Some(vec![LoopCapGuard { offset: 0x20, limit: 128, has_report: true }]),
        ..base.clone()
    };
    assert!(verify_v2_provenance(&mismatched_limit).is_err());

    let zero_limit = VerifiedProvenance {
        loop_caps: vec![LoopCap { offset: 0x20, limit: 0 }],
        loop_cap_guards: Some(vec![LoopCapGuard { offset: 0x20, limit: 0, has_report: true }]),
        ..base.clone()
    };
    assert!(verify_v2_provenance(&zero_limit).is_err());

    let mut s = probe();
    s.user_data = vec![UserData { index: 0, slot: 0, root: RootType::Table, dword: 0 }];

    let bounds_unverified = verified_prov(vec![AccessProvenance {
        offset: 0,
        kind: DescKind::Buffer,
        role: AccessRole::Read,
        arms: vec![ProvenanceArm::Table { slot: 0, entry: 0 }],
        bounds_verified: false,
        non_uniform: false,
        storage: false,
        texel: None,
        depth: false,
        title_limit: None,
    }]);
    assert!(
        build_fixture_with_provenance(&SWEEP_SPEC, &[], &[FixtureShader::V2(&s, &bounds_unverified)], 1, 0).is_err(),
        "bounds_verified == false must fail closed"
    );

    let heap_dyn = verified_prov(vec![AccessProvenance {
        offset: 0,
        kind: DescKind::Buffer,
        role: AccessRole::Read,
        arms: vec![ProvenanceArm::HeapDynamic],
        bounds_verified: true,
        non_uniform: false,
        storage: false,
        texel: None,
        depth: false,
        title_limit: None,
    }]);
    assert_eq!(
        refused(build_fixture_with_provenance(&SWEEP_SPEC, &[], &[FixtureShader::V2(&s, &heap_dyn)], 1, 0)),
        DIRECT,
        "HeapDynamic without title_limit must fail closed as an unproven direct index"
    );

    let heap_dyn_unbounded_limit = verified_prov(vec![AccessProvenance {
        offset: 0,
        kind: DescKind::Buffer,
        role: AccessRole::Read,
        arms: vec![ProvenanceArm::HeapDynamic],
        bounds_verified: true,
        non_uniform: false,
        storage: false,
        texel: None,
        depth: false,
        title_limit: Some(FIRST_LIVE),
    }]);
    assert_eq!(
        refused(build_fixture_with_provenance(&SWEEP_SPEC, &[], &[FixtureShader::V2(&s, &heap_dyn_unbounded_limit)], 1, 0)),
        DIRECT,
        "HeapDynamic with title_limit >= FIRST_LIVE must fail closed"
    );

    let heap_dyn_clamped = verified_prov(vec![AccessProvenance {
        offset: 0,
        kind: DescKind::Buffer,
        role: AccessRole::Read,
        arms: vec![ProvenanceArm::HeapDynamic],
        bounds_verified: true,
        non_uniform: false,
        storage: false,
        texel: None,
        depth: false,
        title_limit: Some(TITLE_NULL),
    }]);
    let clamped_accesses = set0_accesses_from_provenance(&heap_dyn_clamped, &[0], &[], &s.spirv, Layout::TABLES).expect("clamped HeapDynamic accesses");
    assert_eq!(clamped_accesses[0].arms, BTreeSet::from([Arm::Direct(TITLE_NULL)]));
    build_fixture_with_provenance(&SWEEP_SPEC, &[], &[FixtureShader::V2(&s, &heap_dyn_clamped)], 1, 0)
        .expect("HeapDynamic clamped to TITLE_NULL (< FIRST_LIVE) is admitted");

    let heap_const_unclamped = verified_prov(vec![AccessProvenance {
        offset: 0,
        kind: DescKind::Buffer,
        role: AccessRole::Read,
        arms: vec![ProvenanceArm::Heap { entry: FIRST_LIVE }],
        bounds_verified: true,
        non_uniform: false,
        storage: false,
        texel: None,
        depth: false,
        title_limit: None,
    }]);
    assert_eq!(
        refused(build_fixture_with_provenance(&SWEEP_SPEC, &[], &[FixtureShader::V2(&s, &heap_const_unclamped)], 1, 0)),
        DIRECT,
        "Heap entry >= FIRST_LIVE without title_limit must fail closed"
    );

    let heap_const_clamped = verified_prov(vec![AccessProvenance {
        offset: 0,
        kind: DescKind::Buffer,
        role: AccessRole::Read,
        arms: vec![ProvenanceArm::Heap { entry: FIRST_LIVE }],
        bounds_verified: true,
        non_uniform: false,
        storage: false,
        texel: None,
        depth: false,
        title_limit: Some(TITLE_NULL),
    }]);
    let heap_const_accesses = set0_accesses_from_provenance(&heap_const_clamped, &[0], &[], &s.spirv, Layout::TABLES).expect("clamped Heap entry accesses");
    assert_eq!(heap_const_accesses[0].arms, BTreeSet::from([Arm::Direct(TITLE_NULL)]));
    build_fixture_with_provenance(&SWEEP_SPEC, &[], &[FixtureShader::V2(&s, &heap_const_clamped)], 1, 0)
        .expect("Heap entry clamped to TITLE_NULL (< FIRST_LIVE) is admitted");

    let bad_direct = verified_prov(vec![AccessProvenance {
        offset: 0,
        kind: DescKind::Buffer,
        role: AccessRole::Read,
        arms: vec![ProvenanceArm::Direct(FIRST_LIVE)],
        bounds_verified: true,
        non_uniform: false,
        storage: false,
        texel: None,
        depth: false,
        title_limit: None,
    }]);
    assert_eq!(
        refused(build_fixture_with_provenance(&SWEEP_SPEC, &[], &[FixtureShader::V2(&s, &bad_direct)], 1, 0)),
        DIRECT,
        "Direct(FIRST_LIVE) must fail closed"
    );
}

#[test]
fn external_dxc_replacement_never_uses_v2_provenance_and_is_independently_validated() {
    let kernel = crate::fuzz::loaded_buffer(crate::fuzz::DescriptorSource::Table);
    let container = crate::container::table_container(&kernel.code, false);
    let (v2_shader, v2_prov) = translate_container_in_heap_with_provenance(
        "v2_external_rep_control",
        &container,
        64,
        Some(CORPUS_HEAP),
        cpu_compute_caps(),
    )
    .expect("translate V2 control kernel");
    assert!(v2_prov.compiler_verified);

    let clean_rep = replace_diff::replaced_module(
        &v2_shader,
        table_module(&[Index::Table { ud: 0, entry: 0 }]),
        None,
        &BTreeSet::new(),
    )
    .expect("build clean external replacement");
    build_fixture_bound_with_provenance(
        &SWEEP_SPEC,
        &[],
        &[FixtureShader::V2(&v2_shader, &v2_prov)],
        &[FixtureShader::External(&clean_rep)],
        1,
        0,
    )
    .expect("valid external DXC replacement is admitted alongside V2 provenance");

    let bad_direct_rep = replace_diff::replaced_module(
        &v2_shader,
        table_module(&[Index::DirectConst { slot: FIRST_LIVE }]),
        None,
        &BTreeSet::new(),
    )
    .expect("build bad-direct external replacement");
    assert_eq!(
        refused(build_fixture_bound_with_provenance(
            &SWEEP_SPEC,
            &[],
            &[FixtureShader::V2(&v2_shader, &v2_prov)],
            &[FixtureShader::External(&bad_direct_rep)],
            1,
            0,
        )),
        DIRECT,
        "external replacement with unproven direct slot must be refused despite valid V2 provenance"
    );

    let mut v2_img = probe();
    v2_img.spirv = set0_module(&[(0, 1, true, 0)]);
    v2_img.user_data = vec![UserData { index: 0, slot: 0, root: RootType::Table, dword: 0 }];
    let v2_img_prov = verified_prov(vec![AccessProvenance {
        offset: 0,
        kind: DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }),
        role: AccessRole::Sample,
        arms: vec![ProvenanceArm::Table { slot: 0, entry: 0 }],
        bounds_verified: true,
        non_uniform: false,
        storage: false,
        texel: Some(AccessTexel::Float),
        depth: false,
        title_limit: None,
    }]);
    let f113_rep = replace_diff::replaced_module(
        &v2_img,
        live_typed_module(&[(0, 1, false, 30, Some(0))], false),
        None,
        &BTreeSet::new(),
    )
    .expect("build F113-conflicting external replacement");
    let err = refused(build_fixture_bound_with_provenance(
        &SWEEP_SPEC,
        &[],
        &[FixtureShader::V2(&v2_img, &v2_img_prov)],
        &[FixtureShader::External(&f113_rep)],
        1,
        0,
    ));
    assert!(err.contains("F113") && err.contains("binding 0"), "external replacement F113 conflict must be refused: {err}");
}

#[test]
fn quad_slot_waterfall_preserves_only_proven_bounds() {
    admit_probe(&[0], &[Index::QuadSlot { bounded: true }], &[]).unwrap();
    let rejection = refused(admit_probe(&[0], &[Index::QuadSlot { bounded: false }], &[]));
    assert_eq!(rejection, "set-0 binding 2 has a direct set-0 index not proven below the first live slot 4");
}

fn admit_signed_probe(reads: &[Index]) -> Result<Fixture, String> {
    let mut s = probe();
    s.spirv = table_module_signed(reads, true);
    s.user_data = vec![UserData { index: 0, slot: 0, root: RootType::Table, dword: 0 }];
    build_fixture(&SWEEP_SPEC, &[], &[&s, &s], 1, 0)
}

fn refused(r: Result<Fixture, String>) -> String {
    r.err().unwrap_or_else(|| "admitted".into())
}

#[test]
fn table_reads_past_their_own_table_are_refused() {
    assert_eq!(table_base(0) + 2 * TABLE_ENTRIES, table_base(1), "table 0 entry 4096 is the heap index of table 1 entry 0");
    let both = &[0, 1];
    let f = admit_probe(both, &[Index::Table { ud: 0, entry: 7 }, Index::Table { ud: 1, entry: TABLE_ENTRIES - 1 }], &[]).expect("in-table reads");
    assert_eq!(f.tables, [0, 1]);
    assert_eq!(refused(admit_probe(both, &[Index::Table { ud: 0, entry: 2 * TABLE_ENTRIES }], &[])), "set-0 binding 2 reads table 0 entry 4096, outside its own 2048-entry table");
    assert_eq!(refused(admit_probe(both, &[Index::Table { ud: 0, entry: TABLE_ENTRIES }], &[])), "set-0 binding 2 reads table 0 entry 2048, outside its own 2048-entry table");
    assert_eq!(refused(admit_probe(both, &[Index::Table { ud: 1, entry: 2 * TABLE_ENTRIES }], &[])), "set-0 binding 2 reads table 1 entry 4096, outside its own 2048-entry table");
    assert_eq!(refused(admit_probe(&[0], &[Index::Table { ud: 0, entry: 2 * TABLE_ENTRIES }], &[])), "set-0 binding 2 reads table 0 entry 4096, outside its own 2048-entry table");
    assert_eq!(refused(admit_probe(both, &[Index::Absolute { heap: table_base(1) }], &[])), format!("set-0 binding 2 reads heap entry {}, which no single bound table's base reaches", table_base(1)));
    admit_probe(both, &[Index::Absolute { heap: 0 }], &[]).expect("an absolute guard entry reaches no live slot");
}

#[test]
fn declared_descriptors_must_stay_inside_one_entry_of_their_table() {
    let at = |table_offset_dwords: u32, dwords: u8| UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords, lower_bound: 3, stride: 0, dwords, user_data: 0, slot: 1 };
    let read = [Index::Table { ud: 0, entry: 1 }];
    admit_probe(&[0, 1], &read, &[at((TABLE_ENTRIES - 1) * 8, 8), at(4, 4)]).expect("descriptors inside their entries");
    assert_eq!(refused(admit_probe(&[0, 1], &read, &[at(TABLE_ENTRIES * 8, 4)])), "Srv reg 3 spans table 1 dwords 16384..16388, past the 2048-entry table");
    assert_eq!(refused(admit_probe(&[0, 1], &read, &[at((TABLE_ENTRIES - 1) * 8 + 4, 8)])), "Srv reg 3 spans table 1 dwords 16380..16388, past the 2048-entry table");
    assert_eq!(refused(admit_probe(&[0, 1], &read, &[at(12, 8)])), "Srv reg 3 spans table 1 dwords 12..20, across an entry boundary");
}

#[test]
fn dynamic_table_indices_need_a_single_table() {
    let dynamic = [Index::Dynamic { ud: 0 }];
    assert_eq!(refused(admit_probe(&[0, 1], &dynamic, &[])), "set-0 binding 2 has a dynamic table index with 2 tables bound; table isolation is unproven");
    let one = admit_probe(&[0], &dynamic, &[]).expect("a dynamic index into the only bound table");
    assert_eq!(one.tables, [0]);
    let table = Layout::TABLES.heap_table(1);
    let inside = table_base(0)..table_base(0) + TABLE_ENTRIES;
    for h in (0..heap_entries(1) + 64).chain([u32::MAX >> 5, u32::MAX]).filter(|h| !inside.contains(h)) {
        assert!(!Layout::TABLES.is_live(resolve_heap(&table, h)), "with one table, heap entry {h} outside it reaches no live slot");
    }
    admit_probe(&[0, 1], &[Index::Clamped { at_most: CORPUS_HEAP.title }], &[]).expect("a direct heap index clamped to the title null never reaches a table");
    assert_eq!(refused(admit_probe(&[0, 1], &[Index::Clamped { at_most: FIRST_LIVE }], &[])), "set-0 binding 2 has a direct set-0 index not proven below the first live slot 4");
}

#[test]
fn unproven_direct_slots_are_refused_even_with_one_table() {
    assert!(Layout::TABLES.is_live(FIRST_LIVE) && Layout::TABLES.is_live(Layout::TABLES.live_slot(0, 0)), "a clamp to FIRST_LIVE still reaches table 0 entry 0");
    let direct = "set-0 binding 2 has a direct set-0 index not proven below the first live slot 4";
    assert_eq!(refused(admit_probe(&[0], &[Index::Clamped { at_most: FIRST_LIVE }], &[])), direct);
    assert_eq!(refused(admit_probe(&[0], &[Index::Clamped { at_most: HEAP_LIMIT }], &[])), direct);
    for at_most in 0..FIRST_LIVE {
        admit_probe(&[0], &[Index::Clamped { at_most }], &[]).unwrap_or_else(|e| panic!("a direct slot clamped to {at_most} is never live: {e}"));
    }
    admit_probe(&[0], &[Index::Dynamic { ud: 0 }], &[]).expect("a dynamic offset through the tables read of the only table");
}

#[test]
fn table_provenance_is_symbolic_not_numeric() {
    assert_eq!(2 * table_base(0) + TABLE_ENTRIES, table_base(1), "2 * base(0) + 2048 is numerically table 1 entry 0");
    let ambiguous = "set-0 binding 2 reads the tables global at an offset not affine in exactly one bound table's base";
    assert_eq!(refused(admit_probe(&[0, 1], &[Index::Scaled { ud: 0, mul: 2, entry: TABLE_ENTRIES }], &[])), ambiguous);
    assert_eq!(refused(admit_probe(&[0], &[Index::Scaled { ud: 0, mul: 2, entry: 0 }], &[])), ambiguous);
    assert_eq!(refused(admit_probe(&[0, 1], &[Index::Sum { a: 0, b: 1, entry: 0 }], &[])), ambiguous);
    admit_probe(&[0, 1], &[Index::Scaled { ud: 1, mul: 1, entry: 9 }], &[]).expect("a unit-scaled base is still that table's entry");
    let table = Sym::table(0);
    let byte = Sym::apply(196, Sym::apply(194, Sym::apply(128, table, Sym::Const(5 * ENTRY_BYTES)), Sym::Const(5)), Sym::Const(2));
    assert_eq!(byte, Sym::Table { k: 0, base: i64::from(table_base(0)), scale: 4, off: Some(20) });
    assert_eq!(Sym::apply(128, table, Sym::table(1)), Sym::Invalid, "a sum of two bases has no single table");
    assert_eq!(Sym::apply(197, table, Sym::Const(1)), Sym::Invalid, "bit operations on a base are invalid");
    assert_eq!(Sym::apply(OP_IADD, Sym::Invalid, Sym::Const(1)), Sym::Invalid, "invalid poisons");
    assert_eq!(Sym::apply(OP_IADD, Sym::Dynamic, Sym::Const(1)), Sym::Dynamic);
    assert_eq!(Sym::apply(194, Sym::apply(132, table, Sym::Const(3)), Sym::Const(5)), Sym::Table { k: 0, base: i64::from(table_base(0)), scale: 3, off: Some(0) });
    assert_eq!(Sym::apply(194, Sym::apply(132, table, Sym::Const(3)), Sym::Const(6)), Sym::Invalid, "a shift that does not divide the scale is invalid");
    assert_eq!(Sym::apply(OP_SHIFT_LEFT, Sym::table(1), Sym::Const(15)), Sym::Invalid, "a shift that wraps 32 bits is invalid");
    assert_eq!(Sym::apply(OP_SHIFT_LEFT, Sym::table(0), Sym::Const(15)), Sym::Table { k: 0, base: i64::from(table_base(0)), scale: 32 << 15, off: Some(0) }, "65536 << 15 still fits");
    assert_eq!(Sym::apply(128, table, Sym::Dynamic), Sym::Table { k: 0, base: i64::from(table_base(0)), scale: 32, off: None });
}

const AMBIGUOUS: &str = "set-0 binding 2 reads the tables global at an offset not affine in exactly one bound table's base";
const DIRECT: &str = "set-0 binding 2 has a direct set-0 index not proven below the first live slot 4";

#[test]
fn wrapping_table_arithmetic_is_refused() {
    assert_eq!((table_base(1) * ENTRY_BYTES) << 15 >> 15, table_base(0) * ENTRY_BYTES, "u32 wrap turns table 1's address into table 0's");
    assert_eq!(refused(admit_probe(&[0, 1], &[Index::ShiftWrap { ud: 1, by: 15 }], &[])), AMBIGUOUS);
    admit_probe(&[0, 1], &[Index::ShiftWrap { ud: 0, by: 15 }], &[]).expect("a shift that fits 32 bits keeps table 0 entry 0");
}

#[test]
fn umax_direct_slots_are_bounded_by_both_operands() {
    assert_eq!(refused(admit_probe(&[0], &[Index::UMaxDirect { at_least: 4, at_most: 3 }], &[])), DIRECT, "UMax(4, UMin(x, 3)) is live slot 4");
    admit_probe(&[0], &[Index::UMaxDirect { at_least: 2, at_most: 3 }], &[]).expect("UMax(2, UMin(x, 3)) stays below the first live slot");
}

#[test]
fn invalid_table_provenance_poisons_adds_and_merges() {
    assert_eq!(refused(admit_probe(&[0], &[Index::Masked { ud: 0, mask: 65536 }], &[])), AMBIGUOUS, "ud0 + (ud0 & 65536) reaches entry 2048, not a dynamic offset");
    assert_eq!(refused(admit_probe(&[0], &[Index::MergedMask { ud: 0, mask: 65536 }], &[])), AMBIGUOUS, "an invalid arm poisons a select");
    admit_probe(&[0], &[Index::Dynamic { ud: 0 }], &[]).expect("ud0 plus table-independent data stays a dynamic offset into table 0");
}

#[test]
fn only_tables_global_checked_loads_are_table_lookups() {
    assert_eq!(refused(admit_probe(&[0], &[Index::OtherGlobal { ud: 0, entry: 1, global: vesuvite_shader::emit_spirv::GLOBAL_OFF_SHIFTS }], &[])), DIRECT, "a checked load of the shifts global is no table lookup");
    admit_probe(&[0], &[Index::OtherGlobal { ud: 0, entry: 1, global: GLOBAL_OFF_TABLES }], &[]).expect("the same call on the tables global is");
}

#[test]
fn table_values_through_dynamic_vector_ops_stay_invalid() {
    for insert in [false, true] {
        assert_eq!(refused(admit_probe(&[0], &[Index::VectorRoute { ud: 0, insert }], &[])), AMBIGUOUS, "ud0 + lane of a vector holding ud0 (insert {insert})");
    }
    assert_eq!((result_slot(77), result_slot(78)), (Some(2), Some(2)), "OpVectorExtractDynamic and OpVectorInsertDynamic have typed results");
}

#[test]
fn switch_targets_skip_case_literals_of_the_selector_width() {
    let hdr = (7 << 16) | OP_SWITCH;
    let narrow = [hdr, 1, 10, 0, 11, 1, 12];
    assert_eq!(switch_targets(&narrow, Some(32)).collect::<Vec<_>>(), [10, 11, 12]);
    assert_eq!(switch_targets(&narrow, None).collect::<Vec<_>>(), [10, 11, 12], "an unknown selector width means 32 bits");
    let wide = [(9 << 16) | OP_SWITCH, 1, 10, 0, 0, 11, 1, 0, 12];
    assert_eq!(switch_targets(&wide, Some(64)).collect::<Vec<_>>(), [10, 11, 12]);
    assert_eq!(switch_targets(&wide[..3], Some(64)).collect::<Vec<_>>(), [10], "a switch without cases keeps only the default");
}

#[test]
fn direct_constants_must_name_allocated_null_slots() {
    for slot in [NULL_SLOT, TITLE_NULL, FIRST_LIVE - 1, HEAP_LIMIT] {
        admit_probe(&[0], &[Index::DirectConst { slot }], &[]).unwrap_or_else(|e| panic!("direct slot {slot} is an allocated null: {e}"));
    }
    for slot in [FIRST_LIVE, HEAP_LIMIT - 1, HEAP_LIMIT + 1, u32::MAX] {
        assert_eq!(refused(admit_probe(&[0], &[Index::DirectConst { slot }], &[])), DIRECT, "direct slot {slot}");
    }
    assert_eq!(N_SLOTS as u32, HEAP_LIMIT + 1, "HEAP_LIMIT + 1 is past the descriptor array");
}

#[test]
fn descriptor_access_isolation_one_at_a_time() {
    let outside =|t: u32, e: u32| format!("set-0 binding 2 reads table {t} entry {e}, outside its own {TABLE_ENTRIES}-entry table");
    let heap_miss = format!("set-0 binding 2 reads heap entry {}, which no single bound table's base reaches", table_base(1));
    let reads = |bad: Option<usize>| -> Vec<Index> {
        let pick = |i: usize, ok: Index, no: Index| if bad == Some(i) { no } else { ok };
        vec![
            pick(0, Index::Table { ud: 0, entry: 7 }, Index::Table { ud: 0, entry: TABLE_ENTRIES }),
            pick(1, Index::Table { ud: 1, entry: TABLE_ENTRIES - 1 }, Index::Table { ud: 1, entry: 2 * TABLE_ENTRIES }),
            pick(2, Index::Absolute { heap: 0 }, Index::Absolute { heap: table_base(1) }),
            pick(3, Index::Clamped { at_most: CORPUS_HEAP.title }, Index::Clamped { at_most: FIRST_LIVE }),
            pick(4, Index::DirectConst { slot: NULL_SLOT }, Index::DirectConst { slot: HEAP_LIMIT - 1 }),
            pick(5, Index::Scaled { ud: 1, mul: 1, entry: 9 }, Index::Scaled { ud: 0, mul: 2, entry: 0 }),
        ]
    };
    let run = |bad: Option<usize>| admit_probe(&[0, 1], &reads(bad), &[]);
    run(None).expect("the control, with every access valid, is admitted");
    let expected = [outside(0, TABLE_ENTRIES), outside(1, 2 * TABLE_ENTRIES), heap_miss, DIRECT.into(), DIRECT.into(), AMBIGUOUS.into()];
    assert_eq!(expected.len(), reads(None).len(), "one expected rejection per access");
    for (bad, want) in expected.iter().enumerate() {
        assert_eq!(&refused(run(Some(bad))), want, "access {bad} alone is invalid and every other access valid");
    }
}

#[test]
fn fixture_tables_carry_tagged_headers() {
    use vesuvite_shader::{TABLE_EMPTY_ROOT, TABLE_HEADER_TAG_MASK};
    assert!(TABLE_ENTRIES <= TABLE_HEADER_LEN_MASK, "a table's length fits its header");
    let tagged = |w: u32| w & TABLE_HEADER_TAG_MASK == TABLE_HEADER_TAG;
    for n in 1..=MAX_TABLES as usize {
        let words = Layout::TABLES.heap_table(n);
        assert_eq!(words[0], TABLE_HEADER_TAG, "word 0 is the reserved empty table");
        assert_eq!(TABLE_EMPTY_ROOT & 31, 0);
        assert_eq!(words[(TABLE_EMPTY_ROOT >> 5) as usize - 1] & TABLE_HEADER_LEN_MASK, 0, "the empty root reads the empty table's header");
        let tagged_words: Vec<usize> = words.iter().enumerate().filter(|&(_, &w)| tagged(w)).map(|(i, _)| i).collect();
        let want: Vec<usize> = std::iter::once(0).chain((0..n).map(|k| table_base(k) as usize - 1)).collect();
        assert_eq!(tagged_words, want, "the empty table and one header per bound table, nothing else");
        for k in 0..n {
            let root = table_base(k) * ENTRY_BYTES;
            assert_eq!(root & 31, 0, "table {k} root is entry-aligned");
            assert_eq!(root, table_base(k) << 5, "root is s << 5");
            let header = words[(root >> 5) as usize - 1];
            assert_eq!(header, TABLE_HEADER_TAG | TABLE_ENTRIES, "table {k} header");
            assert_eq!(header & TABLE_HEADER_LEN_MASK, TABLE_ENTRIES);
            for e in [0, 1, TABLE_ENTRIES - 1] {
                assert_eq!(words[(root >> 5) as usize + e as usize], Layout::TABLES.live_slot(k, e), "table {k} entry {e} follows its header");
            }
        }
    }
    let f = fixture(&[0, 3]);
    let words = Layout::TABLES.heap_table(f.tables.len());
    for (k, slot) in f.tables.iter().enumerate() {
        let root = ud_word(&f.tables, &f.constants, RootType::Table, *slot, 0);
        assert_eq!(words[(root >> 5) as usize - 1], TABLE_HEADER_TAG | TABLE_ENTRIES, "fixture table {k} root points at its header");
    }
}

#[test]
fn overflowing_arithmetic_and_wide_shifts_are_invalid() {
    assert_eq!(refused(admit_probe(&[0], &[Index::AddThenMul { ud: 0, add: 0xBFFF_0000, mul: u32::MAX }], &[])), AMBIGUOUS);
    assert_eq!(Sym::apply(132, Sym::apply(OP_IADD, Sym::table(0), Sym::Const(0xBFFF_0000)), Sym::Const(u32::MAX)), Sym::Invalid);
    for by in [32, 33, 63, u32::MAX] {
        assert_eq!(refused(admit_probe(&[0], &[Index::ShiftWrap { ud: 0, by }], &[])), AMBIGUOUS, "a shift by {by}");
        assert_eq!(Sym::apply(OP_SHIFT_LEFT, Sym::Const(1), Sym::Const(by)), Sym::Invalid, "a shift by {by} is not masked");
    }
}

#[test]
fn signed_checked_load_helpers_are_no_table_lookups() {
    assert_eq!(refused(admit_signed_probe(&[Index::Table { ud: 0, entry: 1 }])), DIRECT);
    admit_probe(&[0], &[Index::Table { ud: 0, entry: 1 }], &[]).expect("the unsigned helper is the tables lookup");
}

#[test]
fn corpus_heap_limits_never_leak_into_parallel_translations() {
    use crate::asm::{op::S_ENDPGM, sopp};
    use crate::oracle::{translate_container, with_translator};
    let outside = with_translator(64, None, HeapLimits::current);
    assert_ne!(outside, CORPUS_HEAP);
    let probe = crate::container::container(&[sopp(S_ENDPGM, 0)], 64, 0);
    std::thread::scope(|s| {
        for t in 0..4usize {
            let probe = &probe;
            s.spawn(move || {
                for i in 0..100usize {
                    let wave = if i % 3 == 0 { 32 } else { 64 };
                    if (t + i) % 2 == 0 {
                        assert_eq!(with_translator(wave, Some(CORPUS_HEAP), HeapLimits::current), CORPUS_HEAP);
                        translate_container_in_heap("lock_probe", probe, wave, Some(CORPUS_HEAP), SpirvExtCaps::default()).expect("translate under corpus limits");
                    } else {
                        assert_eq!(with_translator(wave, None, HeapLimits::current), outside, "a default translation observed corpus heap limits");
                        translate_container("lock_probe", probe, wave).expect("translate under default limits");
                    }
                }
            });
        }
    });
    assert_eq!(with_translator(64, None, HeapLimits::current), outside);
}

#[test]
fn reflection_reads_aliased_set0_image_types() {
    let mut w = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
    let mut op = |code: u32, args: &[u32]| {
        w.push(((args.len() as u32 + 1) << 16) | code);
        w.extend_from_slice(args);
    };
    op(22, &[1, 32]);
    op(21, &[2, 32, 0]);
    op(25, &[3, 1, 1, 0, 0, 0, 1, 0]);
    op(25, &[4, 2, 2, 0, 1, 0, 1, 0]);
    op(29, &[5, 3]);
    op(29, &[6, 4]);
    op(32, &[7, 0, 5]);
    op(32, &[8, 0, 6]);
    op(59, &[7, 9, 0]);
    op(59, &[8, 10, 0]);
    for v in [9, 10] {
        op(71, &[v, 34, 0]);
        op(71, &[v, 33, 0]);
    }
    let b = reflect_bindings(&w);
    let tys: Vec<_> = b[&(0, 0)].iter().copied().collect();
    assert_eq!(tys.len(), 2);
    assert!(tys.contains(&VarTy::Image(ImageTy { dim: 1, depth: 0, arrayed: false, ms: false, numeric: Numeric::Float, format: 0 })));
    assert!(tys.contains(&VarTy::Image(ImageTy { dim: 2, depth: 0, arrayed: true, ms: false, numeric: Numeric::Uint, format: 0 })));
}

#[test]
fn content_palette_is_deterministic_and_mixes_ints_and_floats() {
    let a: Vec<u32> = (0..256).map(|i| word(7, i)).collect();
    assert_eq!(a, (0..256).map(|i| word(7, i)).collect::<Vec<_>>());
    assert_ne!(a, (0..256).map(|i| word(8, i)).collect::<Vec<_>>());
    assert!(a.iter().any(|&x| x < 16) && a.iter().any(|&x| FLOATS.iter().any(|f| f.to_bits() == x && x > 0x100)));
    assert!(a.iter().all(|&x| x < 256 || FLOATS.iter().any(|f| f.to_bits() == x)), "no NaN, infinity or denormal");
}

#[test]
fn half_conversion_keeps_palette_values() {
    assert_eq!(f16_bits(1.0), 0x3c00);
    assert_eq!(f16_bits(-2.0), 0xc000);
    assert_eq!(f16_bits(0.5), 0x3800);
    assert_eq!(f16_bits(65504.0), 0x7bff);
    assert_eq!(f16_bits(0.0), 0);
}

#[test]
fn paired_constant_null_arms_are_exact_zero() {
    let ud0 = (PC_USER_DATA / 4) as u32;
    let push = |dword: u32| if dword == ud0 { Sym::table(0) } else { Sym::Dynamic };
    let paired = table_module(&[Index::PairedNull { ud: 0, entry: 7, ty: Module::UINT }, Index::NullByte { ud: 0, entry: 9 }]);
    let arms: Vec<BTreeSet<Arm>> = set0_accesses(&paired, &push, Layout::TABLES).into_iter().map(|a| a.arms).collect();
    assert_eq!(arms[0], BTreeSet::from([Arm::Table { k: 0, entry: 7 }, Arm::Direct(0), Arm::Direct(HEAP_LIMIT)]), "UMin(Phi(tables read, OpConstantNull), HEAP_LIMIT)");
    assert_eq!(arms[1], BTreeSet::from([Arm::Table { k: 0, entry: 9 }, Arm::Absolute(0), Arm::Direct(HEAP_LIMIT)]), "a null byte offset reads heap entry 0, a guard");
    assert!(!Layout::TABLES.is_live(resolve_heap(&Layout::TABLES.heap_table(2), 0)), "heap entry 0 is no live slot");
    let f = admit_probe(&[0, 1], &[Index::PairedNull { ud: 1, entry: 7, ty: Module::UINT }, Index::NullByte { ud: 0, entry: 3 }], &[]).expect("a paired helper's skipped arm is the null slot");
    assert_eq!(f.tables, [0, 1]);
    assert_eq!(refused(admit_probe(&[0], &[Index::UMaxNull { at_least: FIRST_LIVE }], &[])), DIRECT, "UMax(OpConstantNull, FIRST_LIVE) is live slot 4");
    admit_probe(&[0], &[Index::UMaxNull { at_least: FIRST_LIVE - 1 }], &[]).expect("UMax(OpConstantNull, 3) stays below the first live slot");
    for (ty, what) in [(FLOAT, "float"), (UVEC4, "vector"), (USTRUCT, "composite")] {
        assert_eq!(refused(admit_probe(&[0], &[Index::PairedNull { ud: 0, entry: 7, ty }], &[])), DIRECT, "a {what} null is no scalar integer constant 0");
    }
}

#[test]
fn loop_report_slot_is_backed_by_a_zeroed_buffer() {
    use crate::oracle::with_translator;
    assert_eq!(with_translator(64, Some(CORPUS_HEAP), HeapLimits::current).title + 2, LOOP_SLOT);
    assert!(LOOP_SLOT > TITLE_NULL && LOOP_SLOT < FIRST_LIVE, "the loop report sits on an allocated non-live slot");
    let f = fixture(&[0]);
    let s = probe();
    let job = f.job(&s);
    assert_eq!(job.buffers.len(), B_ROOT_DESCS + f.root_descs.len());
    assert!(job.buffers[B_LOOP_REPORT].len() == LOOP_REPORT_BYTES && job.buffers[B_LOOP_REPORT].iter().all(|&b| b == 0));
    let backed: Vec<(u32, usize)> = job.set0.iter().flat_map(|b| b.slots.iter().enumerate().filter(|(_, d)| matches!(d, Set0Desc::Buffer { buf: B_LOOP_REPORT, .. })).map(move |(s, _)| (b.binding, s))).collect();
    assert_eq!(backed, [(2, LOOP_SLOT as usize)], "only the storage-buffer binding's loop slot reaches the loop report");
    let empty = LoopReport::read(&readback(&[], &[])).expect("a zeroed report");
    assert_eq!(empty, LoopReport::default());
    assert_eq!(LoopReport::read(&CorpusReadback { buffers: vec![Vec::new()], images: Vec::new() }), None);
    let hash = 0x0123_4567_89ab_cdef;
    let placed = LoopReport::read(&readback(&[], &[(hash, 0x40)])).expect("a report");
    assert_eq!((placed.hits.len(), placed.corrupt), (1, 0));
    let mut moved = readback(&[], &[]);
    let (entry, d) = vesuvite_shader::emit::loop_report_entry(hash, 0x40);
    let at = 16 * ((entry as usize + 1) % LOOP_REPORT_ENTRIES as usize);
    moved.buffers[B_LOOP_REPORT][at..at + 16].copy_from_slice(&words(&d));
    let moved = LoopReport::read(&moved).expect("a report");
    assert_eq!((moved.hits.len(), moved.corrupt), (0, 1), "a valid entry away from the index its words hash to is a stray write");
}

#[test]
fn loop_cap_hits_fail_the_variant_as_loop_cap_never_wave_lowering() {
    let regions = [OutRegion { name: "t0e1".into(), source: Source::Buffer(0), offset: 0, len: 8, policy: Policy::Exact, float: false }];
    let (x, y, z) = (words(&[1, 2]), words(&[1, 3]), words(&[4, 2]));
    let hash = 0x0123_4567_89ab_cdef;
    let step = 0x44 | 2 << vesuvite_shader::emit::LOOP_REPORT_REASON_SHIFT;
    let (clean_x, clean_y, clean_z) = (readback(&x, &[]), readback(&y, &[]), readback(&z, &[]));
    let (capped_x, capped_y) = (readback(&x, &[(hash, 0x40)]), readback(&y, &[(hash, 0x40), (hash, step)]));
    let all = |r| vec![r; REPEATS];
    let loop_cap = |v: Verdict, who: &str| {
        let (divergent, unstable) = split(v);
        assert!(unstable.is_empty() && divergent.iter().any(|l| l.contains(&format!("LOOP CAP: {who} hit"))), "{divergent:?} {unstable:?}");
        assert!(divergent.iter().all(|l| !l.contains("WAVE LOWERING") && !l.contains("VENDOR SPLIT") && !l.contains("UNSTABLE")), "{divergent:?}");
        divergent
    };
    let (verdict, notes) = compare_runs(&regions, &[all(&clean_x), all(&clean_y), all(&clean_x)], &blank());
    assert!(notes.is_empty() && split(verdict).0[0].contains("WAVE LOWERING"), "without a loop report hit the same outputs are wave lowering");
    let (verdict, notes) = compare_runs(&regions, &[all(&clean_x), all(&capped_y), all(&clean_x)], &blank());
    assert_eq!(loop_cap(verdict, "radv_w64").len(), 2, "the variant-level loop cap and the relabelled region");
    assert_eq!(notes, [format!("LOOP CAP hit by radv_w64 in {REPEATS} of {REPEATS} dispatches: {hash:016x}@0x40 loop body, {hash:016x}@0x44 dispatch step")]);
    let (verdict, _) = compare_runs(&regions, &[all(&capped_x), all(&clean_y), all(&clean_y)], &blank());
    loop_cap(verdict, "rtx_w32");
    let mut once = all(&clean_x);
    once[REPEATS - 1] = &capped_y;
    let (verdict, notes) = compare_runs(&regions, &[all(&clean_x), once, all(&clean_z)], &blank());
    loop_cap(verdict, "radv_w64");
    assert!(notes[0].contains(&format!("in 1 of {REPEATS} dispatches")), "{notes:?}");
    let (verdict, notes) = compare_runs(&regions, &[all(&capped_x), all(&capped_x), all(&capped_x)], &blank());
    let divergent = loop_cap(verdict, "rtx_w32 and radv_w64 and radv_w32_control");
    assert_eq!((divergent.len(), notes.len()), (1, PRIMARY_RUNS.len()), "identical truncated outputs still fail as LOOP CAP");
    let one = 1f32.to_bits();
    let float = OutRegion { name: "storage image".into(), source: Source::Buffer(0), offset: 0, len: 4, policy: Policy::Exact, float: true };
    let (rtx, radv) = (readback(&words(&[one + 1]), &[(hash, 0x40)]), readback(&words(&[one]), &[]));
    let (verdict, _) = compare_runs(&[float], &[all(&rtx), all(&radv), all(&radv)], &blank());
    assert!(loop_cap(verdict, "rtx_w32").iter().all(|l| !l.contains(VENDOR_FP_TOLERATED)), "a tolerable float delta after a cap hit is the loop cap");
    let mut stray = readback(&x, &[]);
    stray.buffers[B_LOOP_REPORT][16] = 1;
    let mut strays = all(&clean_x);
    strays[0] = &stray;
    let (verdict, _) = compare_runs(&regions, &[all(&clean_x), all(&clean_x), strays], &blank());
    let (divergent, _) = split(verdict);
    assert!(divergent.len() == 1 && divergent[0].contains(&format!("LOOP REPORT CORRUPT: radv_w32_control left 1 invalid entries in 1 of {REPEATS} dispatches")), "a stray write into the loop slot never passes: {divergent:?}");
    let missing = CorpusReadback { buffers: vec![x.clone()], images: Vec::new() };
    assert_eq!(compare_runs(&regions, &[all(&clean_x), all(&missing), all(&clean_x)], &blank()).0, Verdict::Incomplete(format!("{LOOP_REPORT_MISSING} is missing from a readback")));
}

#[test]
fn a_missing_loop_report_keeps_other_runs_corruption_in_the_verdict() {
    let f = fixture(&[0]);
    let required = pair().required();
    let mut base = readback(&[], &[]);
    base.buffers[B_ARENA] = f.arena.clone();
    let mut no_loops = base.clone();
    no_loops.buffers[B_LOOP_REPORT].clear();
    let mut corrupt = base.clone();
    corrupt.buffers[B_LOOP_REPORT][32] = 7;
    let hash = 0x0123_4567_89ab_cdef;
    let mut capped = readback(&[], &[(hash, 0x40)]);
    capped.buffers[B_ARENA] = f.arena.clone();
    let (gone, bad, hit) = (run_id(Mode::RtxW32, 2), run_id(Mode::RadvW64, 3), run_id(Mode::RadvW32, 5));
    let pick = |id: &RunId| [(&gone, &no_loops), (&bad, &corrupt), (&hit, &capped)].into_iter().find(|(k, _)| *k == id).map_or(&base, |(_, rb)| rb).clone();
    let runs: Vec<Run> = required.iter().map(|id| run(id.clone(), Ok(pick(id)))).collect();
    let (verdict, _, complete) = judge(&SWEEP_SPEC, &f, &runs, &required);
    let Verdict::Incomplete(why) = verdict else { panic!("expected an incomplete verdict, got {verdict:?}") };
    assert!(why.starts_with(&format!("{gone}: truncated readback for {LOOP_REPORT_MISSING}")), "{why}");
    assert!(why.contains(&format!("LOOP REPORT CORRUPT: {bad} left 1 invalid loop report entries")), "the missing report never hides another run's corruption: {why}");
    assert!(why.contains(&format!("LOOP CAP hit by {hit}: {hash:016x}@0x40 loop body")), "nor another run's decoded loop-cap hits: {why}");
    assert!(!complete.contains(&gone) && complete.contains(&bad) && complete.contains(&hit));
}

fn f32_class(rtx: u32, w64: u32, w32: u32, float: bool) -> Class {
    let (a, b, c) = (words(&[rtx]), words(&[w64]), words(&[w32]));
    classify([&vec![&a[..]; REPEATS], &vec![&b[..]; REPEATS], &vec![&c[..]; REPEATS]], Policy::Exact, float, &[])
}

#[test]
fn vendor_fp_policy_keeps_radv_exact_and_strict_categories() {
    let one = 1f32.to_bits();
    let fp = |max_ulp, both_nan, denorm_zero| Class::VendorFp(VendorFp { words: 1, max_ulp, both_nan, denorm_zero });
    assert_eq!(f32_class(one, one + 1, one, true), Class::WaveLowering, "RADV wave64 vs wave32 by 1 ULP is wave lowering");
    assert_eq!(f32_class(one, 0xffc0_0000, 0x7fff_ffff, true), Class::Mixed, "a RADV NaN payload split is never tolerated");
    assert_eq!(f32_class(0, 0x8000_0000, 0, true), Class::WaveLowering, "a RADV ±0 split is never tolerated");
    assert_eq!(f32_class(one + 2, one + 1, one, true), Class::Mixed, "no tolerance once RADV wave64 and wave32 differ");
    assert_eq!(f32_class(0x7fc0_0000, one, one, true), Class::VendorSplit, "RTX NaN vs RADV finite");
    assert_eq!(f32_class(0, 0x7fc0_0000, 0x7fc0_0000, true), Class::VendorSplit, "RTX zero vs RADV NaN");
    assert_eq!(f32_class(0x7f80_0000, 0x7fc0_0000, 0x7fc0_0000, true), Class::VendorSplit, "infinity vs NaN");
    assert_eq!(f32_class(one + 33, one, one, true), Class::VendorSplit, "33 ULP");
    assert_eq!(f32_class(one - 33, one, one, true), Class::VendorSplit, "33 ULP below");
    assert_eq!(f32_class(0x7f80_0000, 0x7f7f_ffff, 0x7f7f_ffff, true), Class::VendorSplit, "infinity vs the largest finite value");
    assert_eq!(f32_class(0xff80_0000, 0x7f80_0000, 0x7f80_0000, true), Class::VendorSplit, "-inf vs +inf");
    assert_eq!(f32_class(one | 1 << 31, one, one, true), Class::VendorSplit, "a sign flip");
    assert_eq!(f32_class(6, 0x0080_0000, 0x0080_0000, true), Class::VendorSplit, "a denormal against a far normal");
    assert_eq!(f32_class(0x0000_0001, 0x8000_0001, 0x8000_0001, true), Class::VendorSplit, "opposite-sign nonzero denormals");
    assert_eq!(f32_class(0x0000_0001, 0x007f_ffff, 0x007f_ffff, true), Class::VendorSplit, "distant denormals");
    assert_eq!(f32_class(0x8000_0001, 0x8000_0003, 0x8000_0003, true), fp(2, 0, 0), "nearby same-sign denormals take the ULP rule");
    assert_eq!(f32_class(0x8000_0006, 0, 0, true), fp(0, 0, 1), "a negative denormal vs a flushed zero");
    assert_eq!(f32_class(0, 0x807f_ffff, 0x807f_ffff, true), fp(0, 0, 1), "a zero vs a denormal on the RADV side");
    assert_eq!(f32_class(one + 1, one, one, false), Class::VendorSplit, "integer and untyped regions stay bit-exact");
    assert_eq!(f32_class(0x7fff_ffff, 0xffc0_0000, 0xffc0_0000, false), Class::VendorSplit, "no NaN rule on integer regions");
    assert_eq!(f32_class(one + 32, one, one, true), fp(32, 0, 0));
    assert_eq!(f32_class(one - 17, one, one, true), fp(17, 0, 0));
    assert_eq!(f32_class(0x7fff_ffff, 0xffc0_0000, 0xffc0_0000, true), fp(0, 1, 0), "both NaN");
    assert_eq!(f32_class(6, 0, 0, true), fp(0, 0, 1), "an FP32 denormal RTX keeps vs RADV's flushed zero");
    assert_eq!(f32_class(0x8000_0000, 0, 0, true), fp(0, 0, 1), "-0 vs +0");
    assert_eq!(f32_class(0x007f_ffff, 0x0080_0000, 0x0080_0000, true), fp(1, 0, 0), "the largest denormal is 1 ULP below the smallest normal");
    assert_eq!(f32_class(one, one, one, true), Class::Exact);
    let mut acc = VendorFp::default();
    assert!(acc.admit(one, one) && acc == VendorFp::default(), "equal words are not counted");
    assert_eq!(VendorFp::region(&words(&[one + 3, 0x7fff_ffff, 6, one]), &words(&[one, 0xffc0_0000, 0, one])), Some(VendorFp { words: 3, max_ulp: 3, both_nan: 1, denorm_zero: 1 }));
    assert_eq!(VendorFp::region(&words(&[one + 3, 0x7fc0_0000]), &words(&[one, one])), None, "one word outside the policy fails the region");
    assert_eq!(VendorFp::region(&words(&[one]), &words(&[one, one])), None);
}

#[test]
fn vendor_fp_tolerance_passes_float_images_and_logs_it() {
    let one = 1f32.to_bits();
    let float = OutRegion { name: "storage image".into(), source: Source::Buffer(0), offset: 0, len: 12, policy: Policy::Exact, float: true };
    let (rtx, radv) = (readback(&words(&[one + 17, 0x7fff_ffff, 6]), &[]), readback(&words(&[one, 0xffc0_0000, 0]), &[]));
    let all = |r| vec![r; REPEATS];
    let (verdict, notes) = compare_runs(std::slice::from_ref(&float), &[all(&rtx), all(&radv), all(&radv)], &blank());
    assert!(notes.is_empty());
    let Verdict::Tolerated { order_only: 0, regions } = verdict else { panic!("expected a tolerated verdict, got {verdict:?}") };
    assert!(regions.len() == 1 && regions[0].contains("VENDOR FP TOLERATED (max_ulp=17, both_nan=1, denorm_zero=1, words=3)"), "{regions:?}");
    let off = readback(&words(&[one + 1, 0xffc0_0000, 0]), &[]);
    let (verdict, _) = compare_runs(std::slice::from_ref(&float), &[all(&rtx), all(&radv), all(&off)], &blank());
    assert!(split(verdict).0[0].contains("MIXED"), "a RADV wave split disables the tolerance");
    let int = OutRegion { float: false, ..float.clone() };
    let (verdict, _) = compare_runs(std::slice::from_ref(&int), &[all(&rtx), all(&radv), all(&radv)], &blank());
    assert!(split(verdict).0[0].contains("VENDOR SPLIT"));
    let list = OutRegion { name: "append list".into(), offset: 12, len: 32, policy: Policy::Multiset(16), float: false, ..float.clone() };
    let record = |a: u32, b: u32| words(&[a, a, a, a, b, b, b, b]);
    let joined = |head: &[u8], tail: Vec<u8>| readback(&[head, &tail[..]].concat(), &[]);
    let (rtx_l, radv64_l, radv32_l) = (joined(&rtx.buffers[0], record(1, 2)), joined(&radv.buffers[0], record(1, 2)), joined(&radv.buffers[0], record(2, 1)));
    let regions = [float.clone(), list];
    let unwritten = readback(&vec![0u8; rtx_l.buffers[0].len()], &[]);
    let (verdict, _) = compare_runs(&regions, &[all(&rtx_l), all(&radv64_l), all(&radv32_l)], &unwritten);
    let (divergent, _) = split(verdict);
    assert!(divergent.len() == 2 && divergent[0].starts_with("    storage image") && divergent[0].contains("VENDOR SPLIT"), "a reordered RADV pair anywhere in the variant disables the tolerance: {divergent:?}");
    assert!(divergent[1].starts_with("    append list") && divergent[1].contains("WAVE LOWERING"), "and the reordered RADV pair fails itself: {divergent:?}");
    let (rtx_w, radv_w) = (joined(&rtx.buffers[0], record(1, 2)), joined(&radv.buffers[0], record(1, 2)));
    let radv_low = joined(&radv.buffers[0], record(1, 3));
    let wave = OutRegion { policy: Policy::Exact, ..regions[1].clone() };
    let (verdict, _) = compare_runs(&[float.clone(), wave], &[all(&rtx_w), all(&radv_low), all(&radv_w)], &blank());
    let Verdict::Divergent { divergent, tolerated, .. } = verdict else { panic!("expected a divergent verdict, got {verdict:?}") };
    assert!(divergent.len() == 2 && divergent[0].starts_with("    storage image") && divergent[0].contains("VENDOR SPLIT") && divergent[1].contains("WAVE LOWERING"), "{divergent:?}");
    assert!(tolerated.is_empty(), "RADV wave64 and wave32 differ in the variant, so nothing is tolerated: {tolerated:?}");
    let other = OutRegion { name: "uav".into(), offset: 12, len: 4, float: false, ..float.clone() };
    let (rtx_o, radv_o) = (joined(&rtx.buffers[0], words(&[5])), joined(&radv.buffers[0], words(&[6])));
    let (verdict, _) = compare_runs(&[float.clone(), other], &[all(&rtx_o), all(&radv_o), all(&radv_o)], &blank());
    let Verdict::Divergent { divergent, tolerated, .. } = verdict else { panic!("expected a divergent verdict, got {verdict:?}") };
    assert!(divergent.len() == 1 && divergent[0].contains("VENDOR SPLIT"), "{divergent:?}");
    assert!(tolerated.len() == 1 && tolerated[0].contains("VENDOR FP TOLERATED (max_ulp=17, both_nan=1, denorm_zero=1, words=3)"), "tolerated details survive another region's failure: {tolerated:?}");
    let mut f = fixture(&[0]);
    for (format, slot) in [(1, 5), (3, 6), (33, 7), (30, 8)] {
        let t = ImageTy { dim: 1, depth: 0, arrayed: false, ms: false, numeric: if format >= 30 { Numeric::Uint } else { Numeric::Float }, format };
        f.images.push((job_image(&t, true, false, 1, slot).expect("a storage image"), Some(slot as usize)));
    }
    let typed: Vec<(bool, String)> = out_regions(&SWEEP_SPEC, &f).into_iter().filter(|r| matches!(r.source, Source::Image(_))).map(|r| (r.float, r.name)).collect();
    assert_eq!(typed.iter().map(|t| t.0).collect::<Vec<_>>(), [true, true, false, false], "{typed:?}");
    assert!(out_regions(&SWEEP_SPEC, &f).iter().filter(|r| matches!(r.source, Source::Buffer(_))).all(|r| !r.float), "raw buffers stay bit-exact");
}
