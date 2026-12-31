#![allow(dead_code)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ash::vk;
use vesuvite_shader::emit_spirv::{BIND_SAMPLER_HEAP, SpirvShader};
use vesuvite_shader::{FloatContract, HwStage, NativeProgram, UsedResource, VerifiedProvenance};

use crate::corpus_diff::replace_diff::{
    self, LIST_BINDING, LoadedReplacement, build_standalone_module_opt, check_static_samplers,
    check_water_appends, is_rt_host_vs_native, load_replacement_with_layout, replace_dir,
    replaced_module, water_counter_base, water_regions,
};
use crate::corpus_diff::{
    Agreement, FixtureShader, LoopHit, LoopReport, OutRegion, PlaytestFixture, PlaytestLayout,
    Policy, REPEATS, SEEDS, SWEEP_SPEC, SamplerHeapMode, Spec, VarTy, VendorFp,
    admit_playtest, agree, build_fixture_playtest, native, reflect_bindings,
    region_bytes, rewrite_mixed_dref_sampler_heap, sampler_heap_mode, stratum_of, table_slots,
    verify_v2_provenance,
};
use crate::gpu::{
    CorpusReadback, DeviceCaps, GpuRunError, GpuRunPhase, Host, VENDOR_AMD, VENDOR_NVIDIA, on_both,
    parallel_map, spirv_compute_derivatives, try_open_host_fresh,
};
use crate::oracle::{
    device_float_contract, locked_token, select_error_string, spirv_val,
    translate_selected_with_provenance_with, with_translator,
};

use super::checkpoint::{CheckpointStore, DiffMetrics, PipelineRecord, VerdictKind};
use super::manifest::{FastCatalogs, PipelineKind, PlaytestEntry, hex16};

const CHUNK_SIZE: usize = 64;
const MAX_PROBE_SEEDS: usize = 6;
const MAX_CONCRETE_SAMPLES: usize = 4;
const PROGRESS_INTERVAL: usize = 25;
const CAP_FLOAT64: u32 = 10;
const DECO_NON_WRITABLE: u32 = 24;

const APPEND_U56_SPEC: Spec = Spec {
    hash: 0x022e_b453_1da1_421b,
    name: "append u56",
    policies: &[(1, 3, Policy::Multiset(16))],
    ..SWEEP_SPEC
};

pub(super) fn playtest_repeats() -> usize {
    std::env::var("VSV_PLAYTEST_REPEATS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(REPEATS)
}

fn spec_for_compute(hash: u64) -> &'static Spec {
    if let Some(s) = SEEDS.iter().find(|s| s.hash == hash) {
        return s;
    }
    if hash == APPEND_U56_SPEC.hash {
        return &APPEND_U56_SPEC;
    }
    let rep_spec = replace_diff::spec_for(hash);
    if rep_spec.hash == hash {
        return rep_spec;
    }
    &SWEEP_SPEC
}

fn candidate_seeds_for(spec: &Spec, hash: u64) -> Vec<(usize, u64)> {
    let mut out = Vec::new();
    if spec.hash == hash {
        for (idx, &seed) in spec.seeds.iter().enumerate() {
            if !out.iter().any(|&(_, s)| s == seed) {
                out.push((idx, seed));
            }
        }
    }
    for seed in 1..=(MAX_PROBE_SEEDS as u64) {
        if out.len() >= MAX_PROBE_SEEDS {
            break;
        }
        if !out.iter().any(|&(_, s)| s == seed) {
            out.push((0, seed));
        }
    }
    if out.is_empty() {
        out.push((0, 1));
    }
    out
}

fn is_hang_or_lost(err: &GpuRunError) -> bool {
    err.phase == GpuRunPhase::Wait
        || err.detail.contains("TIMEOUT")
        || err.detail.contains("ERROR_DEVICE_LOST")
}

struct ComputeGpuSession {
    host: Option<Host>,
    rtx_idx: usize,
    radv_idx: usize,
    rtx_caps: DeviceCaps,
    radv_caps: DeviceCaps,
    rtx_float: FloatContract,
}

impl ComputeGpuSession {
    fn open() -> Result<Self, String> {
        let host = try_open_host_fresh().map_err(|e| format!("open Vulkan host: {e}"))?;
        let mut rtx_idx: Option<usize> = None;
        let mut radv_idx: Option<usize> = None;
        let mut labels = Vec::new();
        for (idx, g) in host.gpus.iter().enumerate() {
            let g = g.lock().unwrap_or_else(|e| e.into_inner());
            labels.push(format!("gpu{idx}: {}", g.info.label()));
            if rtx_idx.is_none() && g.info.vendor == VENDOR_NVIDIA && g.info.host_wave() == 32 {
                rtx_idx = Some(idx);
            }
            if g.info.vendor == VENDOR_AMD && g.info.host_wave() == 64 {
                let multi_width = g.info.min_subgroup_size <= 32 && g.info.max_subgroup_size >= 64;
                if radv_idx.is_none() || multi_width {
                    let prev_multi = radv_idx.is_some_and(|pi| {
                        let pg = host.gpus[pi].lock().unwrap_or_else(|e| e.into_inner());
                        pg.info.min_subgroup_size <= 32 && pg.info.max_subgroup_size >= 64
                    });
                    if !prev_multi {
                        radv_idx = Some(idx);
                    }
                }
            }
        }
        let (Some(rtx_idx), Some(radv_idx)) = (rtx_idx, radv_idx) else {
            return Err(format!(
                "playtest compute replay requires RTX wave32 + RADV wave64 GPUs (found: {}; skipped: {:?})",
                labels.join(", "),
                host.skipped
            ));
        };
        let rtx_caps = host.gpus[rtx_idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .device_caps();
        let radv_caps = host.gpus[radv_idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .device_caps();
        let rtx_float = device_float_contract(&rtx_caps.info);
        Ok(Self {
            host: Some(host),
            rtx_idx,
            radv_idx,
            rtx_caps,
            radv_caps,
            rtx_float,
        })
    }

    fn host(&self) -> &Host {
        self.host.as_ref().expect("active Vulkan host")
    }

    fn flush_caches(&self) {
        if let Some(h) = &self.host {
            h.flush_pipeline_cache();
        }
    }

    fn any_poisoned(&self) -> bool {
        let Some(h) = &self.host else { return true };
        let rtx_bad = h.gpus[self.rtx_idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_poisoned();
        let radv_bad = h.gpus[self.radv_idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_poisoned();
        rtx_bad || radv_bad
    }

    fn recover_if_poisoned(&mut self) -> Result<(), String> {
        if !self.any_poisoned() {
            return Ok(());
        }
        eprintln!("[playtest_replay/compute] GPU poisoned; leaking old Host and reopening fresh Vulkan session");
        if let Some(old) = self.host.take() {
            std::mem::forget(old);
        }
        let fresh = Self::open()?;
        *self = fresh;
        Ok(())
    }

    fn run_probe_radv64(
        &self,
        fixture: &PlaytestFixture,
        radv64: &SpirvShader,
    ) -> Result<CorpusReadback, GpuRunError> {
        let mut g = self.host().gpus[self.radv_idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let job = fixture.job_on(radv64, g.info.k_high());
        let mut rbs = g.run_corpus_repeated(&job, 1)?;
        Ok(rbs.pop().expect("single repeat readback"))
    }

    fn run_three_way(
        &self,
        fixture: &PlaytestFixture,
        rtx32: &SpirvShader,
        radv64: &SpirvShader,
        radv32: &SpirvShader,
        repeats: usize,
    ) -> [Result<Vec<CorpusReadback>, GpuRunError>; 3] {
        let host = self.host();
        let k_high = |idx: usize| host.gpus[idx].lock().unwrap_or_else(|e| e.into_inner()).info.k_high();
        let (rtx, radv) = (k_high(self.rtx_idx), k_high(self.radv_idx));
        let job_rtx32 = fixture.job_on(rtx32, rtx);
        let job_radv64 = fixture.job_on(radv64, radv);
        let job_radv32 = fixture.job_on(radv32, radv);
        let (rtx_res, (r64_res, r32_res)) = on_both(
            || {
                let mut g = host.gpus[self.rtx_idx]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                g.run_corpus_repeated(&job_rtx32, repeats)
            },
            || {
                let mut g = host.gpus[self.radv_idx]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let r64 = g.run_corpus_repeated(&job_radv64, repeats);
                let r32 = if r64.is_ok() && !g.is_poisoned() {
                    g.run_corpus_repeated(&job_radv32, repeats)
                } else {
                    Err(GpuRunError::new(
                        GpuRunPhase::Setup,
                        "skipped radv32 after radv64 failure/poison",
                    ))
                };
                (r64, r32)
            },
        );
        [rtx_res, r64_res, r32_res]
    }
}

fn scan_spirv_flags(words: &[u32]) -> (bool, bool) {
    const OP_CAPABILITY: u32 = 17;
    const OP_DECORATE: u32 = 71;
    let mut float64 = false;
    let mut non_writable = false;
    let mut at = 5;
    while let Some(&w) = words.get(at) {
        let len = (w >> 16) as usize;
        if len == 0 || at + len > words.len() {
            break;
        }
        let op = w & 0xffff;
        if op == OP_CAPABILITY && len >= 2 && words[at + 1] == CAP_FLOAT64 {
            float64 = true;
        } else if op == OP_DECORATE && len >= 3 && words[at + 2] == DECO_NON_WRITABLE {
            non_writable = true;
        }
        at += len;
    }
    (float64, non_writable)
}

fn extract_feature_tags(
    entry: &PlaytestEntry,
    nat: Option<&NativeProgram>,
    layout: PlaytestLayout,
    shader: &SpirvShader,
    sh_mode: SamplerHeapMode,
    extra: &[&str],
) -> Vec<String> {
    let mut tags = BTreeSet::<String>::new();
    if let Some(p) = nat {
        tags.insert(if p.wave64 { "wave64_console" } else { "wave32_console" }.into());
        if p.stage == HwStage::Cs {
            let st = stratum_of(p);
            if st.lds {
                tags.insert("lds".into());
            }
            if st.wave_ops {
                tags.insert("wave_ops".into());
            }
            if st.wide {
                tags.insert("workgroup_wide".into());
            }
        }
    } else if shader
        .workgroup_size
        .is_some_and(|wg| wg.iter().product::<u32>() > 64)
    {
        tags.insert("workgroup_wide".into());
    }
    if layout.direct > 0 {
        tags.insert("heap_direct".into());
    }
    if table_slots(&[shader]).len() > 4 {
        tags.insert("multi_table_gt4".into());
    }
    if shader.lds_meetings != [0, 0] {
        tags.insert("split_exchange".into());
    }
    let reflected = reflect_bindings(&shader.spirv);
    if reflected.contains_key(&(0, BIND_SAMPLER_HEAP)) {
        tags.insert("sampler_heap".into());
        match sh_mode {
            SamplerHeapMode::CompareOnly => {
                tags.insert("sampler_heap_compare".into());
            }
            SamplerHeapMode::Mixed => {
                tags.insert("sampler_heap_mixed".into());
            }
            _ => {}
        }
    }
    let has_rt = reflected.contains_key(&(0, 5))
        || replace_diff::has_capability(&shader.spirv, replace_diff::CAP_RAY_QUERY).unwrap_or(false);
    if has_rt {
        tags.insert("rt".into());
    }
    if reflected
        .values()
        .flat_map(|s| s.iter())
        .any(|ty| matches!(ty, VarTy::Image(im) if im.ms))
    {
        tags.insert("multisampled".into());
    }
    if let Ok(deriv) = spirv_compute_derivatives(&shader.spirv) {
        if deriv.quads {
            tags.insert("compute_deriv_quads".into());
        }
        if deriv.linear {
            tags.insert("compute_deriv_linear".into());
        }
    }
    let (float64, non_writable) = scan_spirv_flags(&shader.spirv);
    if float64 {
        tags.insert("float64_emitted".into());
    }
    if non_writable {
        tags.insert("non_writable_ssbo".into());
    }
    if entry.is_replaced_in_playtest {
        tags.insert("replaced_in_playtest".into());
    }
    for &e in extra {
        tags.insert(e.into());
    }
    tags.into_iter().collect()
}

fn prepare_mixed_dref(shaders: &mut [&mut SpirvShader]) -> Result<SamplerHeapMode, String> {
    let mut any_mixed = false;
    let mut any_compare = false;
    let mut any_non_compare = false;
    for s in shaders.iter() {
        match sampler_heap_mode(&s.spirv)? {
            SamplerHeapMode::Unused => {}
            SamplerHeapMode::NonCompareOnly => any_non_compare = true,
            SamplerHeapMode::CompareOnly => any_compare = true,
            SamplerHeapMode::Mixed => any_mixed = true,
        }
    }
    let mode = if any_mixed || (any_compare && any_non_compare) {
        SamplerHeapMode::Mixed
    } else if any_compare {
        SamplerHeapMode::CompareOnly
    } else if any_non_compare {
        SamplerHeapMode::NonCompareOnly
    } else {
        SamplerHeapMode::Unused
    };
    if mode == SamplerHeapMode::Mixed {
        let max_static = shaders
            .iter()
            .map(|s| s.static_samplers.len())
            .max()
            .unwrap_or(0);
        let max_set1 = shaders
            .iter()
            .flat_map(|s| reflect_bindings(&s.spirv).into_keys())
            .filter_map(|(set, b)| (set == 1).then_some(b as usize + 1))
            .max()
            .unwrap_or(0);
        let cmp_binding = max_static.max(max_set1) as u32;
        for s in shaders.iter_mut() {
            let rewritten = rewrite_mixed_dref_sampler_heap(&s.spirv, cmp_binding)?;
            let bytes: Vec<u8> = rewritten.iter().flat_map(|w| w.to_le_bytes()).collect();
            spirv_val(&bytes).map_err(|e| format!("spirv-val after mixed Dref rewrite: {e}"))?;
            s.spirv = rewritten;
        }
    }
    Ok(mode)
}

fn check_gpu_caps_for_shader(
    shader: &SpirvShader,
    info: &crate::gpu::GpuInfo,
) -> Result<(), String> {
    let deriv = spirv_compute_derivatives(&shader.spirv)?;
    info.check_compute_derivatives(deriv)?;
    let needs_rt = reflect_bindings(&shader.spirv).contains_key(&(0, 5))
        || replace_diff::has_capability(&shader.spirv, replace_diff::CAP_RAY_QUERY)?;
    if needs_rt && !info.has_ray_query {
        return Err(format!(
            "{} lacks VK_KHR_ray_query + VK_KHR_acceleration_structure",
            info.label()
        ));
    }
    Ok(())
}

fn split_water_regions(
    spec: &Spec,
    fixture: &PlaytestFixture,
    mut regions: Vec<OutRegion>,
) -> Result<(Vec<OutRegion>, Option<(usize, OutRegion, [OutRegion; 3])>), String> {
    let Some(base) = water_counter_base(spec.hash) else {
        return Ok((regions, None));
    };
    let Some(args_i) = fixture
        .regions
        .iter()
        .position(|r| (r.table, r.entry) == (1, 1))
    else {
        return Ok((regions, None));
    };
    let Some(i) = fixture
        .regions
        .iter()
        .position(|r| (r.table, r.entry) == (1, 2))
    else {
        return Ok((regions, None));
    };
    if fixture.texel_format_at(LIST_BINDING, fixture.regions[i].slot)
        != Some(vk::Format::R32G32B32A32_UINT)
    {
        return Ok((regions, None));
    }
    let args_r = regions[args_i].clone();
    let list = regions.remove(i);
    let split = water_regions(list)?;
    let classes = [split[0].clone(), split[1].clone(), split[2].clone()];
    regions.extend(split);
    Ok((regions, Some((base, args_r, classes))))
}

fn update_pair_metrics(a: u32, b: u32, metrics: &mut DiffMetrics) {
    if a == b {
        return;
    }
    let a_zero = (a & 0x7fff_ffff) == 0;
    let b_zero = (b & 0x7fff_ffff) == 0;
    if a_zero != b_zero {
        metrics.has_zero_vs_nonzero = true;
    }
    let fa = f32::from_bits(a);
    let fb = f32::from_bits(b);
    if fa.is_nan() || fb.is_nan() || fa.is_infinite() || fb.is_infinite() {
        if !(fa.is_nan() && fb.is_nan()) {
            metrics.has_nan_or_inf_diff = true;
        }
        return;
    }
    if !a_zero && !b_zero && ((a ^ b) >> 31 != 0) {
        metrics.has_sign_flip = true;
    }
    let abs_d = (f64::from(fa) - f64::from(fb)).abs();
    metrics.max_abs_diff = Some(metrics.max_abs_diff.map_or(abs_d, |prev| prev.max(abs_d)));
    if abs_d > 100.0 {
        metrics.has_huge_hdr_diff = true;
    }
    if (a ^ b) >> 31 == 0 {
        let ulp = u64::from(a.abs_diff(b));
        metrics.max_ulp = Some(metrics.max_ulp.map_or(ulp, |prev| prev.max(ulp)));
    }
}

fn fmt_word(w: u32) -> String {
    let f = f32::from_bits(w);
    format!("0x{w:08x} ({f})")
}

fn collect_region_word_metrics(
    region_name: &str,
    rtx: &[u8],
    r64: &[u8],
    r32: &[u8],
    metrics: &mut DiffMetrics,
) -> usize {
    let w = |buf: &[u8], i: usize| -> u32 {
        buf.get(4 * i..4 * i + 4)
            .map_or(0, |s| u32::from_le_bytes(s.try_into().expect("4 bytes")))
    };
    let n_words = rtx.len().max(r64.len()).max(r32.len()) / 4;
    let mut diff_words = 0usize;
    for i in 0..n_words {
        let (wr, w6, w3) = (w(rtx, i), w(r64, i), w(r32, i));
        if wr == w6 && w6 == w3 {
            continue;
        }
        diff_words += 1;
        update_pair_metrics(wr, w6, metrics);
        if w6 != w3 {
            update_pair_metrics(w6, w3, metrics);
        }
        if wr != w3 && w6 != w3 {
            update_pair_metrics(wr, w3, metrics);
        }
        if metrics.concrete_samples.len() < MAX_CONCRETE_SAMPLES {
            metrics.concrete_samples.push(format!(
                "{region_name} +{:#06x}: rtx32={} radv64={} radv32={}",
                4 * i,
                fmt_word(wr),
                fmt_word(w6),
                fmt_word(w3),
            ));
        }
    }
    diff_words
}

fn collect_unstable_samples(
    mode_label: &str,
    region_name: &str,
    repeats: &[&[u8]],
    metrics: &mut DiffMetrics,
) {
    let w = |buf: &[u8], i: usize| -> u32 {
        buf.get(4 * i..4 * i + 4)
            .map_or(0, |s| u32::from_le_bytes(s.try_into().expect("4 bytes")))
    };
    let first = repeats[0];
    let n_words = first.len() / 4;
    for i in 0..n_words {
        let w0 = w(first, i);
        if let Some((rep_idx, &other)) = repeats
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, r)| w(r, i) != w0)
        {
            let wk = w(other, i);
            update_pair_metrics(w0, wk, metrics);
            if metrics.concrete_samples.len() < MAX_CONCRETE_SAMPLES {
                metrics.concrete_samples.push(format!(
                    "{mode_label} {region_name} +{:#06x}: rep0={} rep{rep_idx}={}",
                    4 * i,
                    fmt_word(w0),
                    fmt_word(wk),
                ));
            }
            if metrics.concrete_samples.len() >= MAX_CONCRETE_SAMPLES {
                break;
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LoopReportDecodeError {
    Missing,
    Corrupt(usize),
}

impl std::fmt::Display for LoopReportDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing => write!(f, "loop report missing or truncated"),
            Self::Corrupt(n) => write!(f, "{n} corrupt loop report entries"),
        }
    }
}

fn decode_loop_report_fail_closed(rb: &CorpusReadback) -> Result<LoopReport, LoopReportDecodeError> {
    let Some(lr) = LoopReport::read(rb) else {
        return Err(LoopReportDecodeError::Missing);
    };
    if lr.corrupt > 0 {
        return Err(LoopReportDecodeError::Corrupt(lr.corrupt));
    }
    Ok(lr)
}

struct JudgeOutput {
    verdict: VerdictKind,
    reason: String,
    written_regions: usize,
    written_region_names: Vec<String>,
    total_regions: usize,
    loop_cap_hits: usize,
    diff: DiffMetrics,
    detail: String,
}

fn region_has_nonzero_write(before: &[u8], after: &[u8]) -> bool {
    let mut b_chunks = before.chunks_exact(4);
    let mut a_chunks = after.chunks_exact(4);
    for (bc, ac) in b_chunks.by_ref().zip(a_chunks.by_ref()) {
        let bw = u32::from_le_bytes(bc.try_into().expect("4 bytes"));
        let aw = u32::from_le_bytes(ac.try_into().expect("4 bytes"));
        if aw != bw && aw != 0 {
            return true;
        }
    }
    if b_chunks
        .remainder()
        .iter()
        .zip(a_chunks.remainder().iter())
        .any(|(&b, &a)| a != b && a != 0)
    {
        return true;
    }
    after.len() > before.len() && after[before.len()..].iter().any(|&a| a != 0)
}

fn judge_three_way(
    spec: &Spec,
    fixture: &PlaytestFixture,
    rbs: &[Vec<CorpusReadback>; 3],
) -> JudgeOutput {
    let raw_regions = fixture.out_regions(spec);
    let (regions, water_check) = match split_water_regions(spec, fixture, raw_regions) {
        Ok(x) => x,
        Err(e) => {
            return JudgeOutput {
                verdict: VerdictKind::Failed,
                reason: format!("water_regions: {e}"),
                written_regions: 0,
                written_region_names: Vec::new(),
                total_regions: 0,
                loop_cap_hits: 0,
                diff: DiffMetrics::default(),
                detail: e,
            };
        }
    };
    let total_regions = regions.len();
    let initial = fixture.job_initial();
    let mode_names = ["rtx32", "radv64", "radv32"];

    for (m, list) in rbs.iter().enumerate() {
        if list.is_empty() {
            return JudgeOutput {
                verdict: VerdictKind::Failed,
                reason: format!("{}: empty readback list", mode_names[m]),
                written_regions: 0,
                written_region_names: Vec::new(),
                total_regions,
                loop_cap_hits: 0,
                diff: DiffMetrics::default(),
                detail: String::new(),
            };
        }
        for (rep, rb) in list.iter().enumerate() {
            let gaps: Vec<String> = regions
                .iter()
                .filter(|r| region_bytes(rb, r).is_none())
                .map(|r| r.name.clone())
                .collect();
            if !gaps.is_empty() {
                let msg = format!("{}#{rep}: truncated readback: {}", mode_names[m], gaps.join("; "));
                return JudgeOutput {
                    verdict: VerdictKind::Failed,
                    reason: msg.clone(),
                    written_regions: 0,
                    written_region_names: Vec::new(),
                    total_regions,
                    loop_cap_hits: 0,
                    diff: DiffMetrics::default(),
                    detail: msg,
                };
            }
        }
    }

    let written_regions = regions
        .iter()
        .filter(|r| {
            let before = region_bytes(&initial, r);
            rbs.iter().any(|list| region_bytes(&list[0], r) != before)
        })
        .count();
    let written_region_names: Vec<String> = regions
        .iter()
        .filter(|r| {
            matches!(
                (region_bytes(&initial, r), region_bytes(&rbs[1][0], r)),
                (Some(before), Some(after)) if region_has_nonzero_write(before, after)
            )
        })
        .map(|r| r.name.clone())
        .collect();

    if let Some((base, ref args_r, ref classes)) = water_check {
        let init_slices = [
            region_bytes(&initial, &classes[0]).unwrap_or(&[]),
            region_bytes(&initial, &classes[1]).unwrap_or(&[]),
            region_bytes(&initial, &classes[2]).unwrap_or(&[]),
        ];
        for (m, list) in rbs.iter().enumerate() {
            let args = region_bytes(&list[0], args_r).unwrap_or(&[]);
            let got_slices = [
                (region_bytes(&list[0], &classes[0]).unwrap_or(&[]), init_slices[0]),
                (region_bytes(&list[0], &classes[1]).unwrap_or(&[]), init_slices[1]),
                (region_bytes(&list[0], &classes[2]).unwrap_or(&[]), init_slices[2]),
            ];
            if let Err(e) = check_water_appends(base, args, &got_slices) {
                let msg = format!("{}: {e}", mode_names[m]);
                return JudgeOutput {
                    verdict: VerdictKind::Divergent,
                    reason: "water_append_invariant".into(),
                    written_regions,
                    written_region_names,
                    total_regions,
                    loop_cap_hits: 0,
                    diff: DiffMetrics {
                        first_diff_region: Some(args_r.name.clone()),
                        concrete_samples: vec![msg.clone()],
                        ..Default::default()
                    },
                    detail: msg,
                };
            }
        }
    }

    let mut all_hits: BTreeSet<LoopHit> = BTreeSet::new();
    let mut hit_modes: Vec<&str> = Vec::new();
    let mut missing_notes: Vec<String> = Vec::new();
    let mut corrupt_notes: Vec<String> = Vec::new();
    for (m, list) in rbs.iter().enumerate() {
        let mut mode_hit = false;
        let mut corrupt_total = 0usize;
        for (rep, rb) in list.iter().enumerate() {
            match decode_loop_report_fail_closed(rb) {
                Ok(lr) => {
                    if !lr.hits.is_empty() {
                        mode_hit = true;
                        all_hits.extend(lr.hits);
                    }
                }
                Err(LoopReportDecodeError::Missing) => {
                    missing_notes.push(format!("{}#{rep}: loop report missing or truncated", mode_names[m]));
                }
                Err(LoopReportDecodeError::Corrupt(n)) => {
                    corrupt_total += n;
                }
            }
        }
        if mode_hit {
            hit_modes.push(mode_names[m]);
        }
        if corrupt_total > 0 {
            corrupt_notes.push(format!("{}: {corrupt_total} corrupt loop report entries", mode_names[m]));
        }
    }
    let loop_cap_hits = all_hits.len();
    if !missing_notes.is_empty() {
        let detail = missing_notes.join("; ");
        return JudgeOutput {
            verdict: VerdictKind::Failed,
            reason: "loop_report_missing".into(),
            written_regions,
            written_region_names,
            total_regions,
            loop_cap_hits,
            diff: DiffMetrics::default(),
            detail,
        };
    }
    if !corrupt_notes.is_empty() {
        let detail = corrupt_notes.join("; ");
        return JudgeOutput {
            verdict: VerdictKind::Divergent,
            reason: "loop_report_corrupt".into(),
            written_regions,
            written_region_names,
            total_regions,
            loop_cap_hits,
            diff: DiffMetrics {
                first_diff_region: Some("loop_report".into()),
                concrete_samples: corrupt_notes,
                ..Default::default()
            },
            detail,
        };
    }
    if loop_cap_hits > 0 {
        let hits_str: Vec<String> = all_hits.iter().take(8).map(ToString::to_string).collect();
        let detail = format!("loop cap hit on [{}]: {}", hit_modes.join(","), hits_str.join(", "));
        return JudgeOutput {
            verdict: VerdictKind::LoopCap,
            reason: format!("loop_cap({})", hit_modes.join("+")),
            written_regions,
            written_region_names,
            total_regions,
            loop_cap_hits,
            diff: DiffMetrics::default(),
            detail,
        };
    }

    let mut metrics = DiffMetrics::default();
    let mut unstable_flags = [false; 3];
    let mut unstable_details = Vec::new();
    for r in &regions {
        let init_b = region_bytes(&initial, r).unwrap_or(&[]);
        let repeat_policies = [r.policy, Policy::Exact, Policy::Exact];
        for m in 0..3 {
            let reps: Vec<&[u8]> = rbs[m]
                .iter()
                .map(|rb| region_bytes(rb, r).expect("validated"))
                .collect();
            if reps
                .iter()
                .any(|x| agree(reps[0], x, repeat_policies[m], init_b) == Agreement::Differs)
            {
                unstable_flags[m] = true;
                if metrics.first_diff_region.is_none() {
                    metrics.first_diff_region = Some(r.name.clone());
                }
                collect_unstable_samples(mode_names[m], &r.name, &reps, &mut metrics);
                if unstable_details.len() < 4 {
                    unstable_details.push(format!("{} unstable in {}", mode_names[m], r.name));
                }
            }
        }
    }
    if unstable_flags.contains(&true) {
        for (m, &bad) in unstable_flags.iter().enumerate() {
            if bad {
                metrics.unstable_modes.push(mode_names[m].into());
            }
        }
        return JudgeOutput {
            verdict: VerdictKind::Unstable,
            reason: format!("unstable({})", metrics.unstable_modes.join("+")),
            written_regions,
            written_region_names,
            total_regions,
            loop_cap_hits: 0,
            diff: metrics,
            detail: unstable_details.join("; "),
        };
    }

    let radv_all_exact = regions.iter().all(|r| {
        let r64 = region_bytes(&rbs[1][0], r).expect("validated");
        let r32 = region_bytes(&rbs[2][0], r).expect("validated");
        r64 == r32
    });

    let mut all_rtx_eq_r64 = true;
    let mut all_rtx_eq_r32 = true;
    let mut all_r64_eq_r32 = true;
    let mut order_only_regions = 0usize;
    let mut tolerated_regions = Vec::new();
    let mut divergent_regions = Vec::new();

    for r in &regions {
        let init_b = region_bytes(&initial, r).unwrap_or(&[]);
        let rtx0 = region_bytes(&rbs[0][0], r).expect("validated");
        let r64 = region_bytes(&rbs[1][0], r).expect("validated");
        let r32 = region_bytes(&rbs[2][0], r).expect("validated");

        let eq_rtx_r64 = agree(rtx0, r64, r.policy, init_b);
        let eq_r64_r32 = agree(r32, r64, r.policy, init_b);
        let eq_rtx_r32 = agree(rtx0, r32, r.policy, init_b);

        if eq_rtx_r64 == Agreement::Differs {
            all_rtx_eq_r64 = false;
        }
        if eq_r64_r32 == Agreement::Differs {
            all_r64_eq_r32 = false;
        }
        if eq_rtx_r32 == Agreement::Differs {
            all_rtx_eq_r32 = false;
        }

        let repeats_reordered = rbs[0]
            .iter()
            .any(|rb| agree(rtx0, region_bytes(rb, r).expect("validated"), r.policy, init_b) == Agreement::OrderOnly);
        match (
            eq_rtx_r64 != Agreement::Differs,
            eq_r64_r32 != Agreement::Differs,
            eq_rtx_r32 != Agreement::Differs,
        ) {
            (true, true, true) => {
                if repeats_reordered
                    || eq_rtx_r64 == Agreement::OrderOnly
                    || eq_r64_r32 == Agreement::OrderOnly
                    || eq_rtx_r32 == Agreement::OrderOnly
                {
                    order_only_regions += 1;
                }
            }
            (false, true, false) if r.float && radv_all_exact => {
                if let Some(fp) = VendorFp::region(rtx0, r64) {
                    let ulp = u64::from(fp.max_ulp);
                    metrics.max_ulp = Some(metrics.max_ulp.map_or(ulp, |prev| prev.max(ulp)));
                    let w = |buf: &[u8], i: usize| u32::from_le_bytes(buf[4 * i..4 * i + 4].try_into().unwrap());
                    for i in 0..rtx0.len() / 4 {
                        let (a, b) = (w(rtx0, i), w(r64, i));
                        if a != b {
                            let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
                            if fa.is_finite() && fb.is_finite() {
                                let d = (f64::from(fa) - f64::from(fb)).abs();
                                metrics.max_abs_diff = Some(metrics.max_abs_diff.map_or(d, |p| p.max(d)));
                            }
                        }
                    }
                    tolerated_regions.push(format!("{}: {fp}", r.name));
                } else {
                    if metrics.first_diff_region.is_none() {
                        metrics.first_diff_region = Some(r.name.clone());
                    }
                    let n = collect_region_word_metrics(&r.name, rtx0, r64, r32, &mut metrics);
                    divergent_regions.push(format!("{} ({n} words)", r.name));
                }
            }
            _ => {
                if metrics.first_diff_region.is_none() {
                    metrics.first_diff_region = Some(r.name.clone());
                }
                let n = collect_region_word_metrics(&r.name, rtx0, r64, r32, &mut metrics);
                divergent_regions.push(format!("{} ({n} words)", r.name));
            }
        }
    }

    metrics.rtx32_eq_radv64 = Some(all_rtx_eq_r64);
    metrics.rtx32_eq_radv32 = Some(all_rtx_eq_r32);
    metrics.radv64_eq_radv32 = Some(all_r64_eq_r32);

    if !divergent_regions.is_empty() {
        let split = match (all_rtx_eq_r64, all_r64_eq_r32, all_rtx_eq_r32) {
            (false, true, false) => "VENDOR_SPLIT",
            (_, false, true) => "WAVE_LOWERING",
            (true, false, false) => "RADV_W32_DIFFERS",
            _ => "MIXED",
        };
        metrics.split_class = Some(split.into());
        let detail = format!(
            "{split} in {} region(s): {}",
            divergent_regions.len(),
            divergent_regions.iter().take(4).cloned().collect::<Vec<_>>().join("; ")
        );
        JudgeOutput {
            verdict: VerdictKind::Divergent,
            reason: split.into(),
            written_regions,
            written_region_names,
            total_regions,
            loop_cap_hits: 0,
            diff: metrics,
            detail,
        }
    } else if !tolerated_regions.is_empty() {
        JudgeOutput {
            verdict: VerdictKind::VendorFpTolerated,
            reason: format!("vendor_fp_tolerated({} regions)", tolerated_regions.len()),
            written_regions,
            written_region_names,
            total_regions,
            loop_cap_hits: 0,
            diff: metrics,
            detail: tolerated_regions.iter().take(4).cloned().collect::<Vec<_>>().join("; "),
        }
    } else if order_only_regions > 0 {
        JudgeOutput {
            verdict: VerdictKind::OrderOnly,
            reason: format!("order_only({order_only_regions} regions)"),
            written_regions,
            written_region_names,
            total_regions,
            loop_cap_hits: 0,
            diff: metrics,
            detail: String::new(),
        }
    } else {
        JudgeOutput {
            verdict: VerdictKind::Exact,
            reason: if written_regions > 0 {
                "exact".into()
            } else {
                "exact_zero_writes".into()
            },
            written_regions,
            written_region_names,
            total_regions,
            loop_cap_hits: 0,
            diff: metrics,
            detail: String::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make_record(
    entry: &PlaytestEntry,
    verdict: VerdictKind,
    reason: String,
    selected_seed: Option<u64>,
    written_regions: usize,
    written_region_names: Vec<String>,
    total_regions: usize,
    loop_cap_hits: usize,
    elapsed_ms: u64,
    diff: DiffMetrics,
    feature_tags: Vec<String>,
    modes_run: Vec<String>,
    detail: String,
) -> PipelineRecord {
    PipelineRecord {
        id: entry.id.clone(),
        kind: entry.kind,
        label: entry.label.clone(),
        rank: entry.rank,
        gpu_us_total: entry.gpu_us_total,
        invocations: entry.invocations,
        first_hash: hex16(entry.first_hash),
        pixel_hash: entry.pixel_hash.map(hex16),
        verdict,
        reason,
        selected_seed,
        written_regions,
        written_region_names,
        total_regions,
        pixel_contributed: false,
        depth_contributed: false,
        uav_contributed: written_regions > 0,
        stage_tap_contributed: false,
        loop_cap_hits,
        elapsed_ms,
        diff,
        feature_tags,
        modes_run,
        detail,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ProbeSeedDisposition {
    CleanWrite,
    CleanZeroWrite,
    LoopCapFallback(usize),
    InvalidReport(LoopReportDecodeError),
}

fn classify_probe_seed(rb: &CorpusReadback, written: usize) -> ProbeSeedDisposition {
    match decode_loop_report_fail_closed(rb) {
        Ok(lr) if lr.hits.is_empty() => {
            if written > 0 {
                ProbeSeedDisposition::CleanWrite
            } else {
                ProbeSeedDisposition::CleanZeroWrite
            }
        }
        Ok(lr) => ProbeSeedDisposition::LoopCapFallback(lr.hits.len()),
        Err(err) => ProbeSeedDisposition::InvalidReport(err),
    }
}

struct ProbeSeedPicker<T> {
    best_clean: Option<(usize, u64, T)>,
    best_any: Option<(usize, u64, T)>,
    last_report_err: Option<LoopReportDecodeError>,
    last_fixture_err: Option<String>,
}

impl<T> ProbeSeedPicker<T> {
    fn new() -> Self {
        Self {
            best_clean: None,
            best_any: None,
            last_report_err: None,
            last_fixture_err: None,
        }
    }

    fn record_fixture_err(&mut self, err: String) {
        self.last_fixture_err = Some(err);
    }

    fn record_probe(
        &mut self,
        seed: u64,
        fixture: T,
        written: usize,
        rb: &CorpusReadback,
    ) -> Option<(u64, T)> {
        match classify_probe_seed(rb, written) {
            ProbeSeedDisposition::CleanWrite => Some((seed, fixture)),
            ProbeSeedDisposition::CleanZeroWrite => {
                if self.best_clean.as_ref().is_none_or(|(w, _, _)| written > *w) {
                    self.best_clean = Some((written, seed, fixture));
                }
                None
            }
            ProbeSeedDisposition::LoopCapFallback(_) => {
                if self.best_any.as_ref().is_none_or(|(w, _, _)| written > *w) {
                    self.best_any = Some((written, seed, fixture));
                }
                None
            }
            ProbeSeedDisposition::InvalidReport(err) => {
                self.last_report_err = Some(err);
                None
            }
        }
    }

    fn finish(self) -> Result<(u64, T), String> {
        if let Some((_, seed, fixture)) = self.best_clean {
            Ok((seed, fixture))
        } else if let Some((_, seed, fixture)) = self.best_any {
            Ok((seed, fixture))
        } else if let Some(err) = self.last_report_err {
            Err(format!("probe loop report decode failed: {err}"))
        } else {
            Err(self.last_fixture_err.unwrap_or_else(|| "no fixture built".into()))
        }
    }
}

fn probe_best_seed(
    session: &mut ComputeGpuSession,
    spec: &Spec,
    hash: u64,
    layout: PlaytestLayout,
    resources: &[UsedResource],
    views: &[FixtureShader<'_>],
    bound: &[FixtureShader<'_>],
    radv64: &SpirvShader,
    heap_image_dims: bool,
) -> Result<Result<(u64, PlaytestFixture), String>, GpuRunError> {
    let seeds = candidate_seeds_for(spec, hash);
    let mut picker = ProbeSeedPicker::new();

    for (variant, seed) in seeds {
        let fixture = match build_fixture_playtest(
            spec,
            layout,
            resources,
            views,
            bound,
            seed,
            variant,
            heap_image_dims,
        ) {
            Ok(f) => f,
            Err(e) => {
                picker.record_fixture_err(e);
                continue;
            }
        };
        let regions = fixture.out_regions(spec);
        let initial = fixture.job_initial();
        let rb = session.run_probe_radv64(&fixture, radv64)?;
        let written = regions
            .iter()
            .filter(|r| region_bytes(&rb, r) != region_bytes(&initial, r))
            .count();
        if let Some(chosen) = picker.record_probe(seed, fixture, written, &rb) {
            return Ok(Ok(chosen));
        }
    }

    Ok(picker.finish())
}

struct PreparedCompute {
    entry: PlaytestEntry,
    spec: &'static Spec,
    layout: PlaytestLayout,
    resources: Vec<UsedResource>,
    rtx32: SpirvShader,
    radv64: SpirvShader,
    radv32: SpirvShader,
    provenances: Option<[VerifiedProvenance; 3]>,
    heap_image_dims: bool,
    feature_tags: Vec<String>,
    v2_refusal_note: Option<String>,
    prewarm_fixture: Option<PlaytestFixture>,
}

impl PreparedCompute {
    fn view_shaders(&self) -> [FixtureShader<'_>; 3] {
        match &self.provenances {
            Some([p0, p1, p2]) => [
                FixtureShader::V2(&self.rtx32, p0),
                FixtureShader::V2(&self.radv64, p1),
                FixtureShader::V2(&self.radv32, p2),
            ],
            None => [
                FixtureShader::External(&self.rtx32),
                FixtureShader::External(&self.radv64),
                FixtureShader::External(&self.radv32),
            ],
        }
    }
}

enum ComputePrepResult {
    Ready(PreparedCompute),
    Unadmitted {
        entry: PlaytestEntry,
        reason: String,
        feature_tags: Vec<String>,
    },
    Failed {
        entry: PlaytestEntry,
        reason: String,
        feature_tags: Vec<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ComputeTranslateError {
    /// V2 compiler provenance check failed (hard bug — never falls back to replacement or Unadmitted).
    Provenance(String),
    /// Ordinary V2 translation, validation, or admission refusal.
    Refused(String),
}

impl ComputeTranslateError {
    fn as_str(&self) -> &str {
        match self {
            Self::Provenance(s) | Self::Refused(s) => s,
        }
    }
}

fn first_provenance_error<'a, T>(
    r64: &'a Result<T, ComputeTranslateError>,
    rtx: &'a Result<T, ComputeTranslateError>,
    r32: &'a Result<T, ComputeTranslateError>,
) -> Option<&'a str> {
    [r64, rtx, r32].into_iter().find_map(|r| match r {
        Err(ComputeTranslateError::Provenance(msg)) => Some(msg.as_str()),
        _ => None,
    })
}

fn provenance_failed_compute(entry: PlaytestEntry, reason: String) -> ComputePrepResult {
    ComputePrepResult::Failed {
        entry,
        reason,
        feature_tags: vec!["v2_provenance_failed".into()],
    }
}

fn resolve_compute_translate_failure<T>(
    entry: &PlaytestEntry,
    r64: &Result<T, ComputeTranslateError>,
    rtx: &Result<T, ComputeTranslateError>,
    r32: &Result<T, ComputeTranslateError>,
    wave64: bool,
    direct: u32,
    try_replacement: impl FnOnce(&Path, &str) -> ComputePrepResult,
) -> ComputePrepResult {
    if let Some(prov_err) = first_provenance_error(r64, rtx, r32) {
        return provenance_failed_compute(entry.clone(), prov_err.to_owned());
    }
    let v2_err = r64
        .as_ref()
        .err()
        .or_else(|| rtx.as_ref().err())
        .or_else(|| r32.as_ref().err())
        .map(ComputeTranslateError::as_str)
        .unwrap_or("v2 translation refused")
        .to_owned();
    if let Some(spv_path) = entry.replacement_spv_path.as_deref() {
        return try_replacement(Path::new(spv_path), &v2_err);
    }
    let mut tags = vec!["v2_refused".to_owned()];
    if wave64 {
        tags.push("wave64_console".into());
    } else {
        tags.push("wave32_console".into());
    }
    if direct > 0 {
        tags.push("heap_direct".into());
    }
    ComputePrepResult::Unadmitted {
        entry: entry.clone(),
        reason: v2_err,
        feature_tags: tags,
    }
}

fn replacement_provenance_failure<T>(
    entry: &PlaytestEntry,
    w64_res: &Result<T, ComputeTranslateError>,
    w32_pair: Option<&(Result<T, ComputeTranslateError>, Result<T, ComputeTranslateError>)>,
) -> Option<RepPrepResult> {
    let reason = match (w64_res, w32_pair) {
        (Err(ComputeTranslateError::Provenance(e)), _) => Some(e.clone()),
        (_, Some((Err(ComputeTranslateError::Provenance(e)), _)))
        | (_, Some((_, Err(ComputeTranslateError::Provenance(e))))) => Some(e.clone()),
        _ => None,
    }?;
    Some(RepPrepResult::Failed {
        entry: entry.clone(),
        reason,
        feature_tags: vec!["v2_provenance_failed".into()],
    })
}

fn translate_compute_target(
    token: crate::oracle::LockedToken,
    bytes: &[u8],
    caps: &DeviceCaps,
    wave: u32,
    float_contract: FloatContract,
    guest_wave64: bool,
) -> Result<(SpirvShader, VerifiedProvenance), ComputeTranslateError> {
    let opts = caps.spirv_options_for(wave, float_contract, true);
    let (selected, prov) = translate_selected_with_provenance_with(token, bytes, &opts)
        .map_err(|e| ComputeTranslateError::Refused(select_error_string(&e)))?;
    verify_v2_provenance(&prov)
        .map_err(|e| ComputeTranslateError::Provenance(format!("provenance (w{wave}): {e}")))?;
    let mut shader = selected.value.shader;
    spirv_val(shader.spirv_bytes())
        .map_err(|e| ComputeTranslateError::Refused(format!("spirv-val (w{wave}): {e}")))?;
    admit_playtest(&shader)
        .map_err(|e| ComputeTranslateError::Refused(format!("admit_playtest (w{wave}): {e}")))?;
    check_gpu_caps_for_shader(&shader, &caps.info)
        .map_err(ComputeTranslateError::Refused)?;
    shader.required_subgroup_size =
        caps.enforce_subgroup_pin(wave, shader.spirv_bytes(), shader.required_subgroup_size, guest_wave64);
    Ok((shader, prov))
}

fn prepare_compute_chunk(
    chunk: &[PlaytestEntry],
    catalogs: &FastCatalogs,
    session: &ComputeGpuSession,
) -> Vec<ComputePrepResult> {
    struct Decoded<'a> {
        entry: PlaytestEntry,
        bytes: &'a [u8],
        nat: NativeProgram,
        layout: PlaytestLayout,
        spec: &'static Spec,
    }
    enum Stage1<'a> {
        Done(ComputePrepResult),
        Decoded(Decoded<'a>),
    }

    let stage1: Vec<Stage1<'_>> = parallel_map(chunk, |_, entry| {
        let Some(bytes) = catalogs.get(entry.first_hash) else {
            return Stage1::Done(ComputePrepResult::Unadmitted {
                entry: entry.clone(),
                reason: format!("hash {} missing from shader catalog", hex16(entry.first_hash)),
                feature_tags: vec!["missing_from_catalog".into()],
            });
        };
        let Some(nat) = native(bytes) else {
            return Stage1::Done(ComputePrepResult::Unadmitted {
                entry: entry.clone(),
                reason: "container has no native program".into(),
                feature_tags: vec!["no_native_program".into()],
            });
        };
        if nat.stage != HwStage::Cs {
            return Stage1::Done(ComputePrepResult::Unadmitted {
                entry: entry.clone(),
                reason: format!("native stage is {:?}, expected Cs", nat.stage),
                feature_tags: vec!["non_compute_stage".into()],
            });
        }
        let layout = PlaytestLayout::for_program(&nat);
        let spec = spec_for_compute(entry.first_hash);
        Stage1::Decoded(Decoded {
            entry: entry.clone(),
            bytes,
            nat,
            layout,
            spec,
        })
    });

    let mut out_slots: Vec<Option<ComputePrepResult>> = (0..chunk.len()).map(|_| None).collect();
    let mut decoded: Vec<Option<Decoded<'_>>> = (0..chunk.len()).map(|_| None).collect();
    let mut by_heap: std::collections::BTreeMap<(u32, u32), Vec<usize>> =
        std::collections::BTreeMap::new();

    for (i, item) in stage1.into_iter().enumerate() {
        match item {
            Stage1::Done(res) => out_slots[i] = Some(res),
            Stage1::Decoded(d) => {
                let h = d.layout.heap();
                by_heap.entry((h.view, h.title)).or_default().push(i);
                decoded[i] = Some(d);
            }
        }
    }

    for ((view, title), indices) in by_heap {
        let heap = crate::oracle::HeapLimits { view, title };
        type TargetRes = Result<(SpirvShader, VerifiedProvenance), ComputeTranslateError>;
        let w32_pair: Vec<(TargetRes, TargetRes)> =
            with_translator(32, Some(heap), || {
                let token = locked_token();
                parallel_map(&indices, |_, &idx| {
                    let d = decoded[idx].as_ref().unwrap();
                    let rtx = translate_compute_target(
                        token,
                        d.bytes,
                        &session.rtx_caps,
                        32,
                        session.rtx_float,
                        d.nat.wave64,
                    );
                    let r32 = translate_compute_target(
                        token,
                        d.bytes,
                        &session.radv_caps,
                        32,
                        FloatContract::Exact,
                        d.nat.wave64,
                    );
                    (rtx, r32)
                })
            });
        let w64_res: Vec<TargetRes> = with_translator(64, Some(heap), || {
            let token = locked_token();
            parallel_map(&indices, |_, &idx| {
                let d = decoded[idx].as_ref().unwrap();
                translate_compute_target(
                    token,
                    d.bytes,
                    &session.radv_caps,
                    64,
                    FloatContract::Exact,
                    d.nat.wave64,
                )
            })
        });

        let cells: Vec<std::sync::Mutex<Option<(usize, TargetRes, TargetRes, TargetRes)>>> =
            indices
                .into_iter()
                .zip(w32_pair)
                .zip(w64_res)
                .map(|((idx, (rtx, r32)), r64)| std::sync::Mutex::new(Some((idx, rtx, r64, r32))))
                .collect();

        let assembled: Vec<(usize, ComputePrepResult)> = parallel_map(&cells, |_, cell| {
            let (idx, rtx, r64, r32) = cell.lock().unwrap().take().unwrap();
            let d = decoded[idx].as_ref().unwrap();
            let resources: Vec<UsedResource> = d.nat.resources().copied().collect();
            match (rtx, r64, r32) {
                (Ok((mut rtx32, rtx32_prov)), Ok((mut radv64, radv64_prov)), Ok((mut radv32, radv32_prov))) => {
                    let sh_mode = match prepare_mixed_dref(&mut [&mut rtx32, &mut radv64, &mut radv32]) {
                        Ok(m) => m,
                        Err(e) => {
                            return (
                                idx,
                                ComputePrepResult::Failed {
                                    entry: d.entry.clone(),
                                    reason: format!("sampler heap rewrite: {e}"),
                                    feature_tags: vec!["sampler_heap_mixed".into()],
                                },
                            );
                        }
                    };
                    let feature_tags = extract_feature_tags(
                        &d.entry,
                        Some(&d.nat),
                        d.layout,
                        &radv64,
                        sh_mode,
                        &[],
                    );
                    let first_seed = candidate_seeds_for(d.spec, d.entry.first_hash)[0];
                    let prewarm_fixture = build_fixture_playtest(
                        d.spec,
                        d.layout,
                        &resources,
                        &[
                            FixtureShader::V2(&rtx32, &rtx32_prov),
                            FixtureShader::V2(&radv64, &radv64_prov),
                            FixtureShader::V2(&radv32, &radv32_prov),
                        ],
                        &[],
                        first_seed.1,
                        first_seed.0,
                        true,
                    )
                    .ok();
                    (
                        idx,
                        ComputePrepResult::Ready(PreparedCompute {
                            entry: d.entry.clone(),
                            spec: d.spec,
                            layout: d.layout,
                            resources,
                            rtx32,
                            radv64,
                            radv32,
                            provenances: Some([rtx32_prov, radv64_prov, radv32_prov]),
                            heap_image_dims: true,
                            feature_tags,
                            v2_refusal_note: None,
                            prewarm_fixture,
                        }),
                    )
                }
                (rtx_r, r64_r, r32_r) => {
                    let res = resolve_compute_translate_failure(
                        &d.entry,
                        &r64_r,
                        &rtx_r,
                        &r32_r,
                        d.nat.wave64,
                        d.layout.direct,
                        |spv_path, v2_err| {
                            let rep_layout = if d.spec.hash == d.entry.first_hash {
                                PlaytestLayout::from_layout(d.spec.layout)
                            } else {
                                d.layout
                            };
                            match build_replacement_fallback(
                                spv_path,
                                &d.nat,
                                rep_layout,
                                &session.rtx_caps,
                                &session.radv_caps,
                            ) {
                                Ok((rtx32, radv64, radv32, sh_mode)) => {
                                    let feature_tags = extract_feature_tags(
                                        &d.entry,
                                        Some(&d.nat),
                                        rep_layout,
                                        &radv64,
                                        sh_mode,
                                        &["v2_refused_replayed_via_replacement", "replaced"],
                                    );
                                    let first_seed =
                                        candidate_seeds_for(d.spec, d.entry.first_hash)[0];
                                    let prewarm_fixture = build_fixture_playtest(
                                        d.spec,
                                        rep_layout,
                                        &resources,
                                        &[
                                            FixtureShader::External(&rtx32),
                                            FixtureShader::External(&radv64),
                                            FixtureShader::External(&radv32),
                                        ],
                                        &[],
                                        first_seed.1,
                                        first_seed.0,
                                        false,
                                    )
                                    .ok();
                                    ComputePrepResult::Ready(PreparedCompute {
                                        entry: d.entry.clone(),
                                        spec: d.spec,
                                        layout: rep_layout,
                                        resources,
                                        rtx32,
                                        radv64,
                                        radv32,
                                        provenances: None,
                                        heap_image_dims: false,
                                        feature_tags,
                                        v2_refusal_note: Some(format!(
                                            "v2_refused_replayed_via_replacement: {v2_err}"
                                        )),
                                        prewarm_fixture,
                                    })
                                }
                                Err(rep_err) => ComputePrepResult::Unadmitted {
                                    entry: d.entry.clone(),
                                    reason: format!(
                                        "v2 refused ({v2_err}); replacement fallback failed ({rep_err})"
                                    ),
                                    feature_tags: vec![
                                        "v2_refused".into(),
                                        "replaced_in_playtest".into(),
                                    ],
                                },
                            }
                        },
                    );
                    (idx, res)
                }
            }
        });

        for (idx, res) in assembled {
            out_slots[idx] = Some(res);
        }
    }

    out_slots.into_iter().map(|o| o.expect("all slots filled")).collect()
}

fn build_replacement_fallback(
    spv_path: &Path,
    nat: &NativeProgram,
    layout: PlaytestLayout,
    rtx_caps: &DeviceCaps,
    radv_caps: &DeviceCaps,
) -> Result<(SpirvShader, SpirvShader, SpirvShader, SamplerHeapMode), String> {
    let loaded = load_replacement_with_layout(spv_path, layout, false)?;
    let mut base = build_standalone_module_opt(nat, loaded.interface.as_ref(), loaded.code, &loaded.user_reads)?;
    check_static_samplers(&base)?;
    admit_playtest(&base)?;
    check_gpu_caps_for_shader(&base, &rtx_caps.info)?;
    check_gpu_caps_for_shader(&base, &radv_caps.info)?;
    let sh_mode = prepare_mixed_dref(&mut [&mut base])?;
    let mut rtx32 = base.clone();
    let mut radv64 = base.clone();
    let mut radv32 = base;
    rtx32.required_subgroup_size =
        rtx_caps.enforce_subgroup_pin(32, rtx32.spirv_bytes(), None, nat.wave64);
    radv64.required_subgroup_size =
        radv_caps.enforce_subgroup_pin(64, radv64.spirv_bytes(), None, nat.wave64);
    radv32.required_subgroup_size =
        radv_caps.enforce_subgroup_pin(32, radv32.spirv_bytes(), None, nat.wave64);
    Ok((rtx32, radv64, radv32, sh_mode))
}

fn prewarm_compute_chunk(items: &[ComputePrepResult], session: &ComputeGpuSession) {
    let rtx_fac = session.host().pipeline_factory(session.rtx_idx);
    let radv_fac = session.host().pipeline_factory(session.radv_idx);
    let mut work: Vec<(bool, &PlaytestFixture, &SpirvShader)> = Vec::new();
    for item in items {
        let ComputePrepResult::Ready(p) = item else { continue };
        let Some(f) = p.prewarm_fixture.as_ref() else { continue };
        work.push((true, f, &p.rtx32));
        work.push((false, f, &p.radv64));
        work.push((false, f, &p.radv32));
    }
    if work.is_empty() {
        return;
    }
    let _ = parallel_map(&work, |_, &(is_rtx, f, module)| {
        let fac = if is_rtx { rtx_fac.as_ref() } else { radv_fac.as_ref() };
        fac.is_some_and(|factory| factory.prewarm_corpus(&f.job_on(module, factory.k_high())).is_ok())
    });
    session.flush_caches();
}

struct PreparedRepCompute {
    entry: PlaytestEntry,
    spec: &'static Spec,
    layout: PlaytestLayout,
    resources: Vec<UsedResource>,
    rep_rtx32: SpirvShader,
    rep_radv64: SpirvShader,
    rep_radv32: SpirvShader,
    v2_triad: Option<([SpirvShader; 3], [VerifiedProvenance; 3])>,
    feature_tags: Vec<String>,
    prewarm_fixture: Option<PlaytestFixture>,
}

enum RepPrepResult {
    Ready(PreparedRepCompute),
    Unadmitted {
        entry: PlaytestEntry,
        reason: String,
        feature_tags: Vec<String>,
    },
    Failed {
        entry: PlaytestEntry,
        reason: String,
        feature_tags: Vec<String>,
    },
}

fn prepare_replacements_chunk(
    chunk: &[PlaytestEntry],
    catalogs: &FastCatalogs,
    session: &ComputeGpuSession,
) -> Vec<RepPrepResult> {
    struct LoadedItem<'a> {
        entry: PlaytestEntry,
        spec: &'static Spec,
        layout: PlaytestLayout,
        bytes: &'a [u8],
        nat: NativeProgram,
        loaded: LoadedReplacement,
    }
    enum Stage1<'a> {
        Done(RepPrepResult),
        NeedTranslate(LoadedItem<'a>),
        Standalone(LoadedItem<'a>),
    }

    let stage1: Vec<Stage1<'_>> = parallel_map(chunk, |_, entry| {
        let spv_path = entry
            .replacement_spv_path
            .as_deref()
            .map(PathBuf::from)
            .unwrap_or_else(|| replace_dir().join(format!("{}.compute.spv", hex16(entry.first_hash))));
        let Some(bytes) = catalogs.get(entry.first_hash) else {
            return Stage1::Done(RepPrepResult::Unadmitted {
                entry: entry.clone(),
                reason: format!("replacement {} missing console blob in catalog", hex16(entry.first_hash)),
                feature_tags: vec!["replaced".into(), "missing_from_catalog".into()],
            });
        };
        let Some(nat) = native(bytes) else {
            return Stage1::Done(RepPrepResult::Unadmitted {
                entry: entry.clone(),
                reason: "console container has no native program".into(),
                feature_tags: vec!["replaced".into(), "no_native_program".into()],
            });
        };
        let spec = replace_diff::spec_for(entry.first_hash);
        let layout = if spec.hash == entry.first_hash {
            PlaytestLayout::from_layout(spec.layout)
        } else {
            PlaytestLayout::for_program(&nat)
        };
        let loaded = match load_replacement_with_layout(&spv_path, layout, false) {
            Ok(l) => l,
            Err(e) => {
                return Stage1::Done(RepPrepResult::Failed {
                    entry: entry.clone(),
                    reason: format!("load replacement {}: {e}", spv_path.display()),
                    feature_tags: vec!["replaced".into()],
                });
            }
        };
        let is_standalone = loaded
            .interface
            .as_ref()
            .is_some_and(replace_diff::Interface::is_standalone);
        let item = LoadedItem {
            entry: entry.clone(),
            spec,
            layout,
            bytes,
            nat,
            loaded,
        };
        if is_standalone {
            Stage1::Standalone(item)
        } else {
            Stage1::NeedTranslate(item)
        }
    });

    let mut out_slots: Vec<Option<RepPrepResult>> = (0..chunk.len()).map(|_| None).collect();
    let mut need_tr: Vec<Option<LoadedItem<'_>>> = (0..chunk.len()).map(|_| None).collect();
    let mut by_heap: std::collections::BTreeMap<(u32, u32), Vec<usize>> =
        std::collections::BTreeMap::new();

    for (i, st) in stage1.into_iter().enumerate() {
        match st {
            Stage1::Done(res) => out_slots[i] = Some(res),
            Stage1::Standalone(item) => {
                let resources: Vec<UsedResource> = item.nat.resources().copied().collect();
                let res = finalize_replacement_module(
                    item.entry,
                    item.spec,
                    item.layout,
                    &item.nat,
                    resources,
                    item.loaded,
                    None,
                    None,
                    session,
                );
                out_slots[i] = Some(res);
            }
            Stage1::NeedTranslate(item) => {
                let h = item.layout.heap();
                by_heap.entry((h.view, h.title)).or_default().push(i);
                need_tr[i] = Some(item);
            }
        }
    }

    for ((view, title), indices) in by_heap {
        let heap = crate::oracle::HeapLimits { view, title };
        type TargetRes = Result<(SpirvShader, VerifiedProvenance), ComputeTranslateError>;
        let w64_results: Vec<TargetRes> = with_translator(64, Some(heap), || {
            let token = locked_token();
            parallel_map(&indices, |_, &idx| {
                let item = need_tr[idx].as_ref().unwrap();
                let opts = session
                    .radv_caps
                    .spirv_options_for(64, FloatContract::Exact, true);
                let (p, prov) = translate_selected_with_provenance_with(token, item.bytes, &opts)
                    .map_err(|e| ComputeTranslateError::Refused(select_error_string(&e)))?;
                verify_v2_provenance(&prov)
                    .map_err(|e| ComputeTranslateError::Provenance(format!("provenance (w64): {e}")))?;
                Ok((p.value.shader, prov))
            })
        });

        let need_v2_32: Vec<usize> = indices
            .iter()
            .enumerate()
            .filter_map(|(pos, &idx)| {
                let item = need_tr[idx].as_ref().unwrap();
                let (w64_ok, _) = w64_results[pos].as_ref().ok()?;
                let want_v2_cmp = !item.loaded.is_rt || is_rt_host_vs_native(w64_ok);
                want_v2_cmp.then_some(pos)
            })
            .collect();

        let w32_results: Vec<(TargetRes, TargetRes)> =
            if need_v2_32.is_empty() {
                Vec::new()
            } else {
                with_translator(32, Some(heap), || {
                    let token = locked_token();
                    parallel_map(&need_v2_32, |_, &pos| {
                        let item = need_tr[indices[pos]].as_ref().unwrap();
                        let rtx = translate_compute_target(
                            token,
                            item.bytes,
                            &session.rtx_caps,
                            32,
                            session.rtx_float,
                            item.nat.wave64,
                        );
                        let r32 = translate_compute_target(
                            token,
                            item.bytes,
                            &session.radv_caps,
                            32,
                            FloatContract::Exact,
                            item.nat.wave64,
                        );
                        (rtx, r32)
                    })
                })
            };

        let mut w32_by_pos: Vec<Option<(TargetRes, TargetRes)>> =
            (0..indices.len()).map(|_| None).collect();
        for (pos, pair) in need_v2_32.into_iter().zip(w32_results) {
            w32_by_pos[pos] = Some(pair);
        }

        for (pos, (&idx, w64_res)) in indices.iter().zip(w64_results).enumerate() {
            let item = need_tr[idx].take().unwrap();
            let resources: Vec<UsedResource> = item.nat.resources().copied().collect();
            let w32_pair = w32_by_pos[pos].take();
            if let Some(failed) =
                replacement_provenance_failure(&item.entry, &w64_res, w32_pair.as_ref())
            {
                out_slots[idx] = Some(failed);
                continue;
            }
            let v2_triad = match (&w64_res, w32_pair) {
                (Ok((w64, w64_prov)), Some((Ok((rtx32, rtx32_prov)), Ok((radv32, radv32_prov)))))
                    if spirv_val(w64.spirv_bytes()).is_ok()
                        && admit_playtest(w64).is_ok()
                        && check_gpu_caps_for_shader(w64, &session.radv_caps.info).is_ok() =>
                {
                    let mut w64_pinned = w64.clone();
                    w64_pinned.required_subgroup_size = session.radv_caps.enforce_subgroup_pin(
                        64,
                        w64_pinned.spirv_bytes(),
                        w64_pinned.required_subgroup_size,
                        item.nat.wave64,
                    );
                    Some(([rtx32, w64_pinned, radv32], [rtx32_prov, w64_prov.clone(), radv32_prov]))
                }
                _ => None,
            };
            let res = finalize_replacement_module(
                item.entry,
                item.spec,
                item.layout,
                &item.nat,
                resources,
                item.loaded,
                w64_res.as_ref().ok().map(|(s, _)| s),
                v2_triad,
                session,
            );
            out_slots[idx] = Some(res);
        }
    }

    out_slots.into_iter().map(|o| o.expect("all replacement slots filled")).collect()
}

#[allow(clippy::too_many_arguments)]
fn finalize_replacement_module(
    entry: PlaytestEntry,
    spec: &'static Spec,
    layout: PlaytestLayout,
    nat: &NativeProgram,
    resources: Vec<UsedResource>,
    loaded: LoadedReplacement,
    w64_iface: Option<&SpirvShader>,
    mut v2_triad: Option<([SpirvShader; 3], [VerifiedProvenance; 3])>,
    session: &ComputeGpuSession,
) -> RepPrepResult {
    let rep_res = match w64_iface {
        Some(w64) => replaced_module(w64, loaded.code, loaded.interface.as_ref(), &loaded.user_reads),
        None => build_standalone_module_opt(nat, loaded.interface.as_ref(), loaded.code, &loaded.user_reads),
    };
    let mut base = match rep_res {
        Ok(s) => s,
        Err(e) => {
            return RepPrepResult::Failed {
                entry,
                reason: format!("build replacement module: {e}"),
                feature_tags: vec!["replaced".into()],
            };
        }
    };
    if let Err(e) = check_static_samplers(&base).and_then(|()| admit_playtest(&base)) {
        return RepPrepResult::Failed {
            entry,
            reason: format!("replacement admission: {e}"),
            feature_tags: vec!["replaced".into()],
        };
    }
    if let Err(e) = check_gpu_caps_for_shader(&base, &session.rtx_caps.info)
        .and_then(|()| check_gpu_caps_for_shader(&base, &session.radv_caps.info))
    {
        return RepPrepResult::Unadmitted {
            entry,
            reason: e,
            feature_tags: vec!["replaced".into()],
        };
    }
    let sh_mode = match &mut v2_triad {
        Some(([v_rtx, v_r64, v_r32], _)) => {
            match prepare_mixed_dref(&mut [&mut base, v_rtx, v_r64, v_r32]) {
                Ok(m) => m,
                Err(_) => {
                    v2_triad = None;
                    match prepare_mixed_dref(&mut [&mut base]) {
                        Ok(m) => m,
                        Err(e) => {
                            return RepPrepResult::Failed {
                                entry,
                                reason: format!("replacement sampler heap rewrite: {e}"),
                                feature_tags: vec!["replaced".into()],
                            };
                        }
                    }
                }
            }
        }
        None => match prepare_mixed_dref(&mut [&mut base]) {
            Ok(m) => m,
            Err(e) => {
                return RepPrepResult::Failed {
                    entry,
                    reason: format!("replacement sampler heap rewrite: {e}"),
                    feature_tags: vec!["replaced".into()],
                };
            }
        },
    };
    let mut rep_rtx32 = base.clone();
    let mut rep_radv64 = base.clone();
    let mut rep_radv32 = base;
    rep_rtx32.required_subgroup_size = session
        .rtx_caps
        .enforce_subgroup_pin(32, rep_rtx32.spirv_bytes(), None, nat.wave64);
    rep_radv64.required_subgroup_size = session
        .radv_caps
        .enforce_subgroup_pin(64, rep_radv64.spirv_bytes(), None, nat.wave64);
    rep_radv32.required_subgroup_size = session
        .radv_caps
        .enforce_subgroup_pin(32, rep_radv32.spirv_bytes(), None, nat.wave64);

    let first_seed = candidate_seeds_for(spec, entry.first_hash)[0];
    // Drop v2_triad if it cannot share a fixture with the replacement; primary 3-way replacement parity still runs.
    let prewarm_fixture = if let Some(([v_rtx, v_r64, v_r32], [p_rtx, p_r64, p_r32])) = &v2_triad {
        match build_fixture_playtest(
            spec,
            layout,
            &resources,
            &[
                FixtureShader::V2(v_rtx, p_rtx),
                FixtureShader::V2(v_r64, p_r64),
                FixtureShader::V2(v_r32, p_r32),
            ],
            &[FixtureShader::External(&rep_rtx32)],
            first_seed.1,
            first_seed.0,
            true,
        ) {
            Ok(f) => Some(f),
            Err(_) => {
                v2_triad = None;
                build_fixture_playtest(
                    spec,
                    layout,
                    &resources,
                    &[FixtureShader::External(&rep_rtx32)],
                    &[],
                    first_seed.1,
                    first_seed.0,
                    false,
                )
                .ok()
            }
        }
    } else {
        build_fixture_playtest(
            spec,
            layout,
            &resources,
            &[FixtureShader::External(&rep_rtx32)],
            &[],
            first_seed.1,
            first_seed.0,
            false,
        )
        .ok()
    };

    let mut extra = vec!["replaced"];
    if loaded.is_rt {
        extra.push("rt_replacement");
    }
    if v2_triad.is_some() {
        extra.push("v2_vs_replacement_checked");
    }
    let feature_tags = extract_feature_tags(&entry, Some(nat), layout, &rep_radv64, sh_mode, &extra);

    RepPrepResult::Ready(PreparedRepCompute {
        entry,
        spec,
        layout,
        resources,
        rep_rtx32,
        rep_radv64,
        rep_radv32,
        v2_triad,
        feature_tags,
        prewarm_fixture,
    })
}

fn prewarm_replacements_chunk(items: &[RepPrepResult], session: &ComputeGpuSession) {
    let rtx_fac = session.host().pipeline_factory(session.rtx_idx);
    let radv_fac = session.host().pipeline_factory(session.radv_idx);
    let mut work: Vec<(bool, &PlaytestFixture, &SpirvShader)> = Vec::new();
    for item in items {
        let RepPrepResult::Ready(p) = item else { continue };
        let Some(f) = p.prewarm_fixture.as_ref() else { continue };
        work.push((true, f, &p.rep_rtx32));
        work.push((false, f, &p.rep_radv64));
        work.push((false, f, &p.rep_radv32));
        if let Some(([v_rtx, v_r64, v_r32], _)) = &p.v2_triad {
            work.push((true, f, v_rtx));
            work.push((false, f, v_r64));
            work.push((false, f, v_r32));
        }
    }
    if work.is_empty() {
        return;
    }
    let _ = parallel_map(&work, |_, &(is_rtx, f, module)| {
        let fac = if is_rtx { rtx_fac.as_ref() } else { radv_fac.as_ref() };
        fac.is_some_and(|factory| factory.prewarm_corpus(&f.job_on(module, factory.k_high())).is_ok())
    });
    session.flush_caches();
}

enum V2CompareResult {
    Agreed,
    V2LoopCap(usize),
    Diverged(String, DiffMetrics, String),
}

fn compare_rep_vs_v2_on_modes(
    spec: &Spec,
    fixture: &PlaytestFixture,
    rep_rbs: &[Vec<CorpusReadback>; 3],
    v2_rbs: &[Vec<CorpusReadback>; 3],
) -> Result<V2CompareResult, String> {
    let raw_regions = fixture.out_regions(spec);
    let (regions, _) = split_water_regions(spec, fixture, raw_regions)?;
    let initial = fixture.job_initial();
    let mode_names = ["rtx32", "radv64", "radv32"];

    let mut v2_loop_hits = 0usize;
    for (m, list) in v2_rbs.iter().enumerate() {
        if list.is_empty() {
            return Err(format!("v2 {}: empty readback list", mode_names[m]));
        }
        for (rep, rb) in list.iter().enumerate() {
            let lr = decode_loop_report_fail_closed(rb)
                .map_err(|err| format!("v2 {}#{rep}: {err}", mode_names[m]))?;
            v2_loop_hits += lr.hits.len();
        }
    }
    if v2_loop_hits > 0 {
        return Ok(V2CompareResult::V2LoopCap(v2_loop_hits));
    }

    let mut metrics = DiffMetrics::default();
    let mut diffs = Vec::new();
    for (m, label) in mode_names.iter().enumerate() {
        if v2_rbs[m].is_empty() || rep_rbs[m].is_empty() {
            continue;
        }
        let v0 = &v2_rbs[m][0];
        let r0 = &rep_rbs[m][0];
        for r in &regions {
            let Some(vb) = region_bytes(v0, r) else { continue };
            let Some(rb) = region_bytes(r0, r) else { continue };
            let init_b = region_bytes(&initial, r).unwrap_or(&[]);
            if agree(vb, rb, r.policy, init_b) != Agreement::Differs {
                continue;
            }
            if r.float && VendorFp::region(vb, rb).is_some() {
                continue;
            }
            if metrics.first_diff_region.is_none() {
                metrics.first_diff_region = Some(format!("{label}:{}", r.name));
            }
            let w = |buf: &[u8], i: usize| -> u32 {
                buf.get(4 * i..4 * i + 4)
                    .map_or(0, |s| u32::from_le_bytes(s.try_into().expect("4 bytes")))
            };
            let n_words = vb.len().max(rb.len()) / 4;
            let mut bad = 0usize;
            for i in 0..n_words {
                let (wv, wr) = (w(vb, i), w(rb, i));
                if wv == wr {
                    continue;
                }
                bad += 1;
                update_pair_metrics(wv, wr, &mut metrics);
                if metrics.concrete_samples.len() < MAX_CONCRETE_SAMPLES {
                    metrics.concrete_samples.push(format!(
                        "rep_vs_v2 {label} {} +{:#06x}: v2={} rep={}",
                        r.name,
                        4 * i,
                        fmt_word(wv),
                        fmt_word(wr),
                    ));
                }
            }
            if diffs.len() < 4 {
                diffs.push(format!("{label} {} ({bad} words)", r.name));
            }
        }
    }
    if diffs.is_empty() {
        Ok(V2CompareResult::Agreed)
    } else {
        metrics.split_class = Some("REPLACEMENT_VS_V2".into());
        let detail = format!("replacement diverges from V2: {}", diffs.join("; "));
        Ok(V2CompareResult::Diverged(
            "replacement_vs_v2_divergent".into(),
            metrics,
            detail,
        ))
    }
}

enum V2CompareOutcome {
    Compared(Result<V2CompareResult, String>),
    RunFailed(VerdictKind, String),
}

fn append_detail(detail: &mut String, note: &str) {
    if detail.is_empty() {
        detail.push_str(note);
    } else {
        detail.push_str(" | ");
        detail.push_str(note);
    }
}

fn apply_v2_compare_outcome(
    judged: &mut JudgeOutput,
    feature_tags: &mut Vec<String>,
    outcome: V2CompareOutcome,
) {
    match outcome {
        V2CompareOutcome::Compared(Ok(V2CompareResult::Agreed)) => {}
        V2CompareOutcome::Compared(Ok(V2CompareResult::Diverged(
            v2_reason,
            v2_diff,
            v2_detail,
        ))) => {
            if judged.verdict.is_accepted() {
                judged.verdict = VerdictKind::Divergent;
                judged.reason = v2_reason;
                judged.diff = v2_diff;
                judged.detail = v2_detail;
            } else {
                append_detail(&mut judged.detail, &v2_detail);
            }
        }
        V2CompareOutcome::Compared(Ok(V2CompareResult::V2LoopCap(hits))) => {
            feature_tags.push("v2_loop_cap".into());
            judged.loop_cap_hits += hits;
            let note = format!("v2_loop_cap({hits} hits)");
            if judged.verdict.is_accepted() {
                judged.verdict = VerdictKind::LoopCap;
                judged.reason = note.clone();
            }
            append_detail(&mut judged.detail, &note);
        }
        V2CompareOutcome::Compared(Err(e)) => {
            feature_tags.push("v2_cmp_error".into());
            let note = format!("v2_cmp_error: {e}");
            if judged.verdict.is_accepted() {
                judged.verdict = VerdictKind::Failed;
                judged.reason = note.clone();
            }
            append_detail(&mut judged.detail, &note);
        }
        V2CompareOutcome::RunFailed(verdict, err_msg) => {
            if verdict == VerdictKind::GpuHang {
                feature_tags.push("v2_gpu_hang".into());
            } else {
                feature_tags.push("v2_run_failed".into());
            }
            let note = format!("v2_run_{}: {err_msg}", verdict.as_str());
            if judged.verdict.is_accepted() {
                judged.verdict = verdict;
                judged.reason = note.clone();
            }
            append_detail(&mut judged.detail, &note);
        }
    }
}

fn log_progress(
    tag: &str,
    done: usize,
    total: usize,
    rec: &PipelineRecord,
    always: bool,
) {
    let notable = matches!(
        rec.verdict,
        VerdictKind::Divergent
            | VerdictKind::Unstable
            | VerdictKind::LoopCap
            | VerdictKind::GpuHang
            | VerdictKind::Failed
    );
    if !always && !notable && done % PROGRESS_INTERVAL != 0 && done != total {
        return;
    }
    eprintln!(
        "[playtest_replay/{tag}] {done}/{total} {} => {} ({}) written={}/{} seed={:?} {}ms{}",
        rec.id,
        rec.verdict.as_str(),
        rec.reason,
        rec.written_regions,
        rec.total_regions,
        rec.selected_seed,
        rec.elapsed_ms,
        if rec.detail.is_empty() {
            String::new()
        } else {
            format!(" | {}", rec.detail)
        }
    );
}

fn unwrap_three_way_or_hang(
    res: [Result<Vec<CorpusReadback>, GpuRunError>; 3],
) -> Result<[Vec<CorpusReadback>; 3], (VerdictKind, String)> {
    let mode_names = ["rtx32", "radv64", "radv32"];
    let [r0, r1, r2] = res;
    let mut errs = Vec::new();
    let mut hang = false;
    for (m, r) in [r0.as_ref(), r1.as_ref(), r2.as_ref()].into_iter().enumerate() {
        if let Err(e) = r {
            hang |= is_hang_or_lost(e);
            errs.push(format!("{}: {e}", mode_names[m]));
        }
    }
    if !errs.is_empty() {
        let verdict = if hang { VerdictKind::GpuHang } else { VerdictKind::Failed };
        return Err((verdict, errs.join("; ")));
    }
    Ok([r0.unwrap(), r1.unwrap(), r2.unwrap()])
}

pub fn run_playtest_compute_and_replacements(
    entries: &[PlaytestEntry],
    replacements: &[PlaytestEntry],
    catalogs: &FastCatalogs,
    checkpoint: &mut CheckpointStore,
) -> Result<(), String> {
    let cs_todo: Vec<PlaytestEntry> = entries
        .iter()
        .filter(|e| e.kind == PipelineKind::Compute && !checkpoint.should_skip(&e.id))
        .cloned()
        .collect();
    let rep_todo: Vec<PlaytestEntry> = replacements
        .iter()
        .filter(|e| e.kind == PipelineKind::ReplaceCompute && !checkpoint.should_skip(&e.id))
        .cloned()
        .collect();

    if cs_todo.is_empty() && rep_todo.is_empty() {
        eprintln!("[playtest_replay/compute] all compute and compute-replacement entries already checkpointed");
        return Ok(());
    }

    let repeats = playtest_repeats();
    let mut session = ComputeGpuSession::open()?;
    eprintln!(
        "[playtest_replay/compute] starting: {} compute + {} compute-replacements to run | RTX={} (float={:?}) RADV={} (float=Exact) repeats={} loop_report={}",
        cs_todo.len(),
        rep_todo.len(),
        session.rtx_caps.info.label(),
        session.rtx_float,
        session.radv_caps.info.label(),
        repeats,
        vesuvite_shader::emit::loop_report(),
    );

    let mut done_cs = 0usize;
    let total_cs = cs_todo.len();
    for chunk in cs_todo.chunks(CHUNK_SIZE) {
        let prepared = prepare_compute_chunk(chunk, catalogs, &session);
        prewarm_compute_chunk(&prepared, &session);

        for item in prepared {
            let started = Instant::now();
            done_cs += 1;
            let rec = match item {
                ComputePrepResult::Unadmitted { entry, reason, feature_tags } => make_record(
                    &entry,
                    VerdictKind::Unadmitted,
                    reason.clone(),
                    None,
                    0,
                    Vec::new(),
                    0,
                    0,
                    started.elapsed().as_millis() as u64,
                    DiffMetrics::default(),
                    feature_tags,
                    Vec::new(),
                    reason,
                ),
                ComputePrepResult::Failed { entry, reason, feature_tags } => make_record(
                    &entry,
                    VerdictKind::Failed,
                    reason.clone(),
                    None,
                    0,
                    Vec::new(),
                    0,
                    0,
                    started.elapsed().as_millis() as u64,
                    DiffMetrics::default(),
                    feature_tags,
                    Vec::new(),
                    reason,
                ),
                ComputePrepResult::Ready(p) => {
                    let views = p.view_shaders();
                    let probe = probe_best_seed(
                        &mut session,
                        p.spec,
                        p.entry.first_hash,
                        p.layout,
                        &p.resources,
                        &views,
                        &[],
                        &p.radv64,
                        p.heap_image_dims,
                    );
                    match probe {
                        Err(gpu_err) => {
                            let verdict = if is_hang_or_lost(&gpu_err) {
                                VerdictKind::GpuHang
                            } else {
                                VerdictKind::Failed
                            };
                            session.recover_if_poisoned()?;
                            make_record(
                                &p.entry,
                                verdict,
                                format!("probe_radv64: {gpu_err}"),
                                None,
                                0,
                                Vec::new(),
                                0,
                                0,
                                started.elapsed().as_millis() as u64,
                                DiffMetrics::default(),
                                p.feature_tags,
                                vec!["radv64_probe".into()],
                                gpu_err.detail,
                            )
                        }
                        Ok(Err(fix_err)) => make_record(
                            &p.entry,
                            VerdictKind::Failed,
                            format!("fixture: {fix_err}"),
                            None,
                            0,
                            Vec::new(),
                            0,
                            0,
                            started.elapsed().as_millis() as u64,
                            DiffMetrics::default(),
                            p.feature_tags,
                            Vec::new(),
                            fix_err,
                        ),
                        Ok(Ok((seed, fixture))) => {
                            let run_res = session.run_three_way(
                                &fixture,
                                &p.rtx32,
                                &p.radv64,
                                &p.radv32,
                                repeats,
                            );
                            match unwrap_three_way_or_hang(run_res) {
                                Err((verdict, err_msg)) => {
                                    session.recover_if_poisoned()?;
                                    make_record(
                                        &p.entry,
                                        verdict,
                                        err_msg.clone(),
                                        Some(seed),
                                        0,
                                        Vec::new(),
                                        fixture.out_regions(p.spec).len(),
                                        0,
                                        started.elapsed().as_millis() as u64,
                                        DiffMetrics::default(),
                                        p.feature_tags,
                                        vec!["rtx32".into(), "radv64".into(), "radv32".into()],
                                        err_msg,
                                    )
                                }
                                Ok(rbs) => {
                                    let mut judged = judge_three_way(p.spec, &fixture, &rbs);
                                    if let Some(note) = &p.v2_refusal_note {
                                        judged.reason = format!("{} | {note}", judged.reason);
                                        append_detail(&mut judged.detail, note);
                                    }
                                    make_record(
                                        &p.entry,
                                        judged.verdict,
                                        judged.reason,
                                        Some(seed),
                                        judged.written_regions,
                                        judged.written_region_names,
                                        judged.total_regions,
                                        judged.loop_cap_hits,
                                        started.elapsed().as_millis() as u64,
                                        judged.diff,
                                        p.feature_tags,
                                        vec!["rtx32".into(), "radv64".into(), "radv32".into()],
                                        judged.detail,
                                    )
                                }
                            }
                        }
                    }
                }
            };
            log_progress("compute", done_cs, total_cs, checkpoint.record(rec)?, false);
        }
        session.flush_caches();
    }

    let mut done_rep = 0usize;
    let total_rep = rep_todo.len();
    for chunk in rep_todo.chunks(CHUNK_SIZE) {
        let prepared = prepare_replacements_chunk(chunk, catalogs, &session);
        prewarm_replacements_chunk(&prepared, &session);

        for item in prepared {
            let started = Instant::now();
            done_rep += 1;
            let rec = match item {
                RepPrepResult::Unadmitted { entry, reason, feature_tags } => make_record(
                    &entry,
                    VerdictKind::Unadmitted,
                    reason.clone(),
                    None,
                    0,
                    Vec::new(),
                    0,
                    0,
                    started.elapsed().as_millis() as u64,
                    DiffMetrics::default(),
                    feature_tags,
                    Vec::new(),
                    reason,
                ),
                RepPrepResult::Failed { entry, reason, feature_tags } => make_record(
                    &entry,
                    VerdictKind::Failed,
                    reason.clone(),
                    None,
                    0,
                    Vec::new(),
                    0,
                    0,
                    started.elapsed().as_millis() as u64,
                    DiffMetrics::default(),
                    feature_tags,
                    Vec::new(),
                    reason,
                ),
                RepPrepResult::Ready(p) => {
                    let probe = match &p.v2_triad {
                        Some(([v_rtx, v_r64, v_r32], [p_rtx, p_r64, p_r32])) => probe_best_seed(
                            &mut session,
                            p.spec,
                            p.entry.first_hash,
                            p.layout,
                            &p.resources,
                            &[
                                FixtureShader::V2(v_rtx, p_rtx),
                                FixtureShader::V2(v_r64, p_r64),
                                FixtureShader::V2(v_r32, p_r32),
                            ],
                            &[FixtureShader::External(&p.rep_rtx32)],
                            &p.rep_radv64,
                            true,
                        ),
                        None => probe_best_seed(
                            &mut session,
                            p.spec,
                            p.entry.first_hash,
                            p.layout,
                            &p.resources,
                            &[FixtureShader::External(&p.rep_rtx32)],
                            &[],
                            &p.rep_radv64,
                            false,
                        ),
                    };
                    match probe {
                        Err(gpu_err) => {
                            let verdict = if is_hang_or_lost(&gpu_err) {
                                VerdictKind::GpuHang
                            } else {
                                VerdictKind::Failed
                            };
                            session.recover_if_poisoned()?;
                            make_record(
                                &p.entry,
                                verdict,
                                format!("probe_rep_radv64: {gpu_err}"),
                                None,
                                0,
                                Vec::new(),
                                0,
                                0,
                                started.elapsed().as_millis() as u64,
                                DiffMetrics::default(),
                                p.feature_tags,
                                vec!["rep_radv64_probe".into()],
                                gpu_err.detail,
                            )
                        }
                        Ok(Err(fix_err)) => make_record(
                            &p.entry,
                            VerdictKind::Failed,
                            format!("fixture: {fix_err}"),
                            None,
                            0,
                            Vec::new(),
                            0,
                            0,
                            started.elapsed().as_millis() as u64,
                            DiffMetrics::default(),
                            p.feature_tags,
                            Vec::new(),
                            fix_err,
                        ),
                        Ok(Ok((seed, fixture))) => {
                            let rep_runs = session.run_three_way(
                                &fixture,
                                &p.rep_rtx32,
                                &p.rep_radv64,
                                &p.rep_radv32,
                                repeats,
                            );
                            match unwrap_three_way_or_hang(rep_runs) {
                                Err((verdict, err_msg)) => {
                                    session.recover_if_poisoned()?;
                                    make_record(
                                        &p.entry,
                                        verdict,
                                        err_msg.clone(),
                                        Some(seed),
                                        0,
                                        Vec::new(),
                                        fixture.out_regions(p.spec).len(),
                                        0,
                                        started.elapsed().as_millis() as u64,
                                        DiffMetrics::default(),
                                        p.feature_tags,
                                        vec!["rep_rtx32".into(), "rep_radv64".into(), "rep_radv32".into()],
                                        err_msg,
                                    )
                                }
                                Ok(rep_rbs) => {
                                    let mut judged = judge_three_way(p.spec, &fixture, &rep_rbs);
                                    let mut modes_run = vec![
                                        "rep_rtx32".to_owned(),
                                        "rep_radv64".to_owned(),
                                        "rep_radv32".to_owned(),
                                    ];
                                    let mut feature_tags = p.feature_tags;
                                    if let Some(([v_rtx, v_r64, v_r32], _)) = &p.v2_triad {
                                        let v2_runs = session.run_three_way(
                                            &fixture, v_rtx, v_r64, v_r32, repeats,
                                        );
                                        let outcome = match unwrap_three_way_or_hang(v2_runs) {
                                            Ok(v2_rbs) => {
                                                modes_run.extend([
                                                    "v2_rtx32".to_owned(),
                                                    "v2_radv64".to_owned(),
                                                    "v2_radv32".to_owned(),
                                                ]);
                                                V2CompareOutcome::Compared(
                                                    compare_rep_vs_v2_on_modes(
                                                        p.spec, &fixture, &rep_rbs, &v2_rbs,
                                                    ),
                                                )
                                            }
                                            Err((verdict, err_msg)) => {
                                                session.recover_if_poisoned()?;
                                                V2CompareOutcome::RunFailed(verdict, err_msg)
                                            }
                                        };
                                        apply_v2_compare_outcome(
                                            &mut judged,
                                            &mut feature_tags,
                                            outcome,
                                        );
                                    }
                                    make_record(
                                        &p.entry,
                                        judged.verdict,
                                        judged.reason,
                                        Some(seed),
                                        judged.written_regions,
                                        judged.written_region_names,
                                        judged.total_regions,
                                        judged.loop_cap_hits,
                                        started.elapsed().as_millis() as u64,
                                        judged.diff,
                                        feature_tags,
                                        modes_run,
                                        judged.detail,
                                    )
                                }
                            }
                        }
                    }
                }
            };
            log_progress("replace_compute", done_rep, total_rep, checkpoint.record(rec)?, false);
        }
        session.flush_caches();
    }

    session.flush_caches();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus_diff::{B_ARENA, B_LOOP_REPORT, LOOP_REPORT_BYTES};
    use crate::playtest_replay::manifest::{PipelineKind, PlaytestManifest};
    use crate::playtest_replay::report::build_summary;
    use crate::playtest_replay::run_key::RunKey;

    fn make_test_fixture() -> PlaytestFixture {
        build_fixture_playtest(
            &SWEEP_SPEC,
            PlaytestLayout {
                direct: 1,
                max_tables: 0,
            },
            &[],
            &[],
            &[],
            1,
            0,
            false,
        )
        .expect("build synthetic playtest fixture")
    }

    fn make_clean_readback(fixture: &PlaytestFixture) -> CorpusReadback {
        let mut rb = fixture.job_initial();
        rb.buffers[B_LOOP_REPORT] = vec![0u8; LOOP_REPORT_BYTES];
        rb
    }

    fn encode_loop_hit(rb: &mut CorpusReadback, hash: u64, offset: u32) {
        let (entry, words) = vesuvite_shader::emit::loop_report_entry(hash, offset);
        let at = 16 * entry as usize;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        rb.buffers[B_LOOP_REPORT][at..at + 16].copy_from_slice(&bytes);
    }

    fn sample_judge_output(verdict: VerdictKind) -> JudgeOutput {
        JudgeOutput {
            verdict,
            reason: "exact".into(),
            written_regions: 1,
            written_region_names: vec!["table 255 entry 1 (slot 1, undeclared)".into()],
            total_regions: 1,
            loop_cap_hits: 0,
            diff: DiffMetrics::default(),
            detail: String::new(),
        }
    }

    fn sample_entry(replacement_spv_path: Option<&str>) -> PlaytestEntry {
        PlaytestEntry {
            id: "cs:0000000000001234".into(),
            kind: PipelineKind::Compute,
            label: "cs_prov_test".into(),
            rank: Some(1),
            gpu_us_total: 100,
            gpu_ms_total: 0.1,
            pct_gpu_time: 1.0,
            invocations: 1,
            longest_us: 100,
            first_hash: 0x1234,
            pixel_hash: None,
            is_replaced_in_playtest: replacement_spv_path.is_some(),
            replacement_spv_path: replacement_spv_path.map(str::to_owned),
        }
    }

    #[test]
    fn invalid_v2_provenance_fails_gate_with_and_without_replacement() {
        for replacement in [Some("/nonexistent/replacement.compute.spv"), None] {
            let entry = sample_entry(replacement);
            let r64: Result<(), ComputeTranslateError> = Ok(());
            let rtx: Result<(), ComputeTranslateError> =
                Err(ComputeTranslateError::Provenance("provenance (w32): unsealed".into()));
            let r32: Result<(), ComputeTranslateError> = Ok(());
            let mut fallback_called = false;
            let res = resolve_compute_translate_failure(
                &entry,
                &r64,
                &rtx,
                &r32,
                true,
                0,
                |_, _| {
                    fallback_called = true;
                    ComputePrepResult::Unadmitted {
                        entry: entry.clone(),
                        reason: "unexpected fallback".into(),
                        feature_tags: Vec::new(),
                    }
                },
            );
            assert!(
                !fallback_called,
                "replacement={replacement:?}: invalid V2 provenance must never fall back to DXC replacement"
            );
            let ComputePrepResult::Failed { entry: fe, reason, feature_tags } = res else {
                panic!("replacement={replacement:?}: expected ComputePrepResult::Failed");
            };
            assert!(reason.contains("provenance (w32): unsealed"));
            assert!(feature_tags.iter().any(|t| t == "v2_provenance_failed"));

            let rec = make_record(
                &fe,
                VerdictKind::Failed,
                reason.clone(),
                None,
                0,
                Vec::new(),
                0,
                0,
                0,
                DiffMetrics::default(),
                feature_tags,
                Vec::new(),
                reason,
            );
            let manifest = PlaytestManifest {
                source_path: "unit-test".into(),
                total_frames: 1,
                total_gpu_us: 100,
                layer_entries: Vec::new(),
                sentinel_entries: Vec::new(),
                entries: vec![entry],
                replacements: Vec::new(),
            };
            let tmp = std::env::temp_dir().join(format!(
                "vesuvite-compute-prov-test-{}-{}.jsonl",
                std::process::id(),
                replacement.is_some()
            ));
            let mut checkpoint = CheckpointStore::open_fresh(
                &tmp,
                &RunKey::new("unit".into(), &[], &std::collections::BTreeMap::new()),
            )
            .unwrap();
            checkpoint.record(rec).unwrap();
            let report = build_summary(&manifest, &checkpoint);
            let _ = std::fs::remove_file(&tmp);
            assert_eq!(
                report.blocking_failures(true),
                ["failed=1"],
                "replacement={replacement:?}: Failed provenance record must block playtest gate"
            );
            assert_eq!(report.grand_totals.failed, 1);
            assert_eq!(report.grand_totals.unadmitted, 0);
        }

        // Ordinary translation refusal without replacement still classifies as Unadmitted,
        // while a replacement-track provenance failure classifies as RepPrepResult::Failed.
        let no_rep = sample_entry(None);
        let ok: Result<(), ComputeTranslateError> = Ok(());
        let refused: Result<(), ComputeTranslateError> =
            Err(ComputeTranslateError::Refused("v2 refused".into()));
        assert!(matches!(
            resolve_compute_translate_failure(&no_rep, &refused, &ok, &ok, true, 0, |_, _| unreachable!()),
            ComputePrepResult::Unadmitted { .. }
        ));
        let prov_err: Result<(), ComputeTranslateError> =
            Err(ComputeTranslateError::Provenance("provenance (w64): unsealed".into()));
        assert!(matches!(
            replacement_provenance_failure(&sample_entry(Some("/rep.spv")), &prov_err, None),
            Some(RepPrepResult::Failed { .. })
        ));
    }

    #[test]
    fn decode_loop_report_fail_closed_rejects_missing_truncated_and_corrupt() {
        let fixture = make_test_fixture();

        let missing = CorpusReadback {
            buffers: Vec::new(),
            images: Vec::new(),
        };
        assert_eq!(
            decode_loop_report_fail_closed(&missing),
            Err(LoopReportDecodeError::Missing)
        );

        let mut truncated = make_clean_readback(&fixture);
        truncated.buffers[B_LOOP_REPORT].pop();
        assert_eq!(
            decode_loop_report_fail_closed(&truncated),
            Err(LoopReportDecodeError::Missing)
        );

        let mut corrupt = make_clean_readback(&fixture);
        corrupt.buffers[B_LOOP_REPORT][32] = 7;
        assert_eq!(
            decode_loop_report_fail_closed(&corrupt),
            Err(LoopReportDecodeError::Corrupt(1))
        );

        let clean = make_clean_readback(&fixture);
        let lr = decode_loop_report_fail_closed(&clean).expect("clean loop report");
        assert!(lr.hits.is_empty());
        assert_eq!(lr.corrupt, 0);

        let mut with_hit = make_clean_readback(&fixture);
        encode_loop_hit(&mut with_hit, 0x1234_5678_9abc_def0, 0x40);
        let lr = decode_loop_report_fail_closed(&with_hit).expect("valid loop cap hit");
        assert_eq!(lr.hits.len(), 1);
        assert_eq!(lr.corrupt, 0);
    }

    #[test]
    fn judge_three_way_fails_closed_on_missing_corrupt_and_hit_loop_report_and_records_written_regions() {
        let fixture = make_test_fixture();
        let expected_region = fixture.out_regions(&SWEEP_SPEC)[0].name.clone();

        let clean = make_clean_readback(&fixture);
        let mut missing_rb = clean.clone();
        missing_rb.buffers[B_LOOP_REPORT].clear();
        let out = judge_three_way(
            &SWEEP_SPEC,
            &fixture,
            &[vec![missing_rb], vec![clean.clone()], vec![clean.clone()]],
        );
        assert_eq!(out.verdict, VerdictKind::Failed);
        assert_eq!(out.reason, "loop_report_missing");

        let mut corrupt_rb = clean.clone();
        corrupt_rb.buffers[B_LOOP_REPORT][16] = 1;
        let out = judge_three_way(
            &SWEEP_SPEC,
            &fixture,
            &[vec![clean.clone()], vec![corrupt_rb], vec![clean.clone()]],
        );
        assert_eq!(out.verdict, VerdictKind::Divergent);
        assert_eq!(out.reason, "loop_report_corrupt");

        let mut hit_rb = clean.clone();
        encode_loop_hit(&mut hit_rb, 0xdead_beef, 0x80);
        let out = judge_three_way(
            &SWEEP_SPEC,
            &fixture,
            &[vec![clean.clone()], vec![clean.clone()], vec![hit_rb]],
        );
        assert_eq!(out.verdict, VerdictKind::LoopCap);
        assert_eq!(out.loop_cap_hits, 1);

        let mut written_rb = clean.clone();
        written_rb.buffers[B_ARENA][0] ^= 0x5a;
        written_rb.buffers[B_ARENA][1] |= 0x01;
        let out = judge_three_way(
            &SWEEP_SPEC,
            &fixture,
            &[vec![written_rb.clone()], vec![written_rb.clone()], vec![written_rb]],
        );
        assert_eq!(out.verdict, VerdictKind::Exact);
        assert_eq!(out.written_regions, 1);
        assert_eq!(out.written_region_names, vec![expected_region]);

        let out = judge_three_way(
            &SWEEP_SPEC,
            &fixture,
            &[vec![clean.clone()], vec![clean.clone()], vec![clean.clone()]],
        );
        assert_eq!(out.verdict.settled(out.written_regions), VerdictKind::Inert);
        assert_eq!(out.reason, "exact_zero_writes");

        let mut rtx_only_rb = clean.clone();
        rtx_only_rb.buffers[B_ARENA][0] ^= 0x5a;
        let out = judge_three_way(
            &SWEEP_SPEC,
            &fixture,
            &[vec![rtx_only_rb], vec![clean.clone()], vec![clean.clone()]],
        );
        assert_eq!(out.verdict, VerdictKind::Divergent);
        assert_eq!(out.written_regions, 1, "a write on any mode counts");

        let mut partial_zeroed_rb = clean.clone();
        let nz_word = clean.buffers[B_ARENA]
            .chunks_exact(4)
            .position(|c| c != [0, 0, 0, 0])
            .expect("seeded arena has at least one nonzero dword");
        partial_zeroed_rb.buffers[B_ARENA][4 * nz_word..4 * nz_word + 4].fill(0);
        let out = judge_three_way(
            &SWEEP_SPEC,
            &fixture,
            &[
                vec![partial_zeroed_rb.clone()],
                vec![partial_zeroed_rb.clone()],
                vec![partial_zeroed_rb],
            ],
        );
        assert_eq!(out.verdict, VerdictKind::Exact);
        assert_eq!(out.written_regions, 1);
        assert!(
            out.written_region_names.is_empty(),
            "partial zeroing of a nonzero-seeded region must not count as a nonzero write"
        );

        let mut zeroed_rb = clean;
        zeroed_rb.buffers[B_ARENA].fill(0);
        let out = judge_three_way(
            &SWEEP_SPEC,
            &fixture,
            &[vec![zeroed_rb.clone()], vec![zeroed_rb.clone()], vec![zeroed_rb]],
        );
        assert_eq!(out.verdict, VerdictKind::Exact);
        assert_eq!(out.written_regions, 1);
        assert!(out.written_region_names.is_empty());
    }

    #[test]
    fn region_has_nonzero_write_rejects_partial_zeroing_of_seeded_region() {
        assert!(!region_has_nonzero_write(&[1, 2], &[0, 2]));
        assert!(region_has_nonzero_write(&[1, 2], &[1, 3]));
        let w = |xs: &[u32]| xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        assert!(!region_has_nonzero_write(&w(&[1, 2]), &w(&[0, 2])));
        assert!(region_has_nonzero_write(&w(&[1, 2]), &w(&[1, 3])));
        assert!(region_has_nonzero_write(&w(&[0x3f80_0001, 2]), &w(&[0x3f80_0000, 2])));
        assert!(!region_has_nonzero_write(&w(&[1, 2]), &w(&[1, 2])));
    }

    #[test]
    fn probe_seed_picker_rejects_missing_and_corrupt_loop_reports() {
        let fixture = make_test_fixture();
        let clean = make_clean_readback(&fixture);

        let mut missing = clean.clone();
        missing.buffers[B_LOOP_REPORT].clear();
        assert_eq!(
            classify_probe_seed(&missing, 3),
            ProbeSeedDisposition::InvalidReport(LoopReportDecodeError::Missing)
        );

        let mut corrupt = clean.clone();
        corrupt.buffers[B_LOOP_REPORT][48] = 9;
        assert_eq!(
            classify_probe_seed(&corrupt, 3),
            ProbeSeedDisposition::InvalidReport(LoopReportDecodeError::Corrupt(1))
        );

        let mut picker = ProbeSeedPicker::new();
        assert!(picker.record_probe(1, "f1", 3, &missing).is_none());
        assert!(picker.record_probe(2, "f2", 3, &corrupt).is_none());
        let err = picker.finish().expect_err("all invalid reports must fail closed");
        assert!(err.contains("probe loop report decode failed"), "{err}");

        let mut hit = clean.clone();
        encode_loop_hit(&mut hit, 0xabcd, 0x10);
        let mut picker = ProbeSeedPicker::new();
        assert!(picker.record_probe(1, "f1", 3, &corrupt).is_none());
        assert!(picker.record_probe(2, "f2", 1, &hit).is_none());
        assert_eq!(picker.finish().expect("fallback to decoded hit seed"), (2, "f2"));

        let mut picker = ProbeSeedPicker::new();
        assert!(picker.record_probe(1, "f1", 3, &missing).is_none());
        assert_eq!(picker.record_probe(2, "f2", 1, &clean), Some((2, "f2")));
    }

    #[test]
    fn compare_rep_vs_v2_on_modes_fails_closed_on_missing_corrupt_and_reports_loop_cap() {
        let fixture = make_test_fixture();
        let clean = make_clean_readback(&fixture);
        let rep = [vec![clean.clone()], vec![clean.clone()], vec![clean.clone()]];

        let mut missing = clean.clone();
        missing.buffers[B_LOOP_REPORT].clear();
        let err = compare_rep_vs_v2_on_modes(
            &SWEEP_SPEC,
            &fixture,
            &rep,
            &[vec![clean.clone()], vec![missing], vec![clean.clone()]],
        )
        .err()
        .expect("missing v2 loop report must error");
        assert!(err.contains("v2 radv64#0"), "{err}");
        assert!(err.contains("missing"), "{err}");

        let mut corrupt = clean.clone();
        corrupt.buffers[B_LOOP_REPORT][64] = 3;
        let err = compare_rep_vs_v2_on_modes(
            &SWEEP_SPEC,
            &fixture,
            &rep,
            &[vec![clean.clone()], vec![clean.clone()], vec![corrupt]],
        )
        .err()
        .expect("corrupt v2 loop report must error");
        assert!(err.contains("v2 radv32#0"), "{err}");
        assert!(err.contains("corrupt"), "{err}");

        let mut hit = clean.clone();
        encode_loop_hit(&mut hit, 0x7777, 0x20);
        let res = compare_rep_vs_v2_on_modes(
            &SWEEP_SPEC,
            &fixture,
            &rep,
            &[vec![hit], vec![clean.clone()], vec![clean.clone()]],
        )
        .expect("decoded loop cap hit");
        assert!(matches!(res, V2CompareResult::V2LoopCap(1)));

        let res = compare_rep_vs_v2_on_modes(&SWEEP_SPEC, &fixture, &rep, &rep)
            .expect("clean identical readbacks");
        assert!(matches!(res, V2CompareResult::Agreed));
    }

    #[test]
    fn apply_v2_compare_outcome_transitions_accepted_verdicts_to_failure() {
        for accepted in [
            VerdictKind::Exact,
            VerdictKind::OrderOnly,
            VerdictKind::VendorFpTolerated,
        ] {
            let mut judged = sample_judge_output(accepted);
            let mut tags = Vec::new();
            apply_v2_compare_outcome(
                &mut judged,
                &mut tags,
                V2CompareOutcome::Compared(Ok(V2CompareResult::V2LoopCap(3))),
            );
            assert_eq!(judged.verdict, VerdictKind::LoopCap);
            assert_eq!(judged.loop_cap_hits, 3);
            assert_eq!(judged.reason, "v2_loop_cap(3 hits)");
            assert!(tags.iter().any(|t| t == "v2_loop_cap"));

            let mut judged = sample_judge_output(accepted);
            let mut tags = Vec::new();
            apply_v2_compare_outcome(
                &mut judged,
                &mut tags,
                V2CompareOutcome::Compared(Err("v2 rtx32#0: loop report missing or truncated".into())),
            );
            assert_eq!(judged.verdict, VerdictKind::Failed);
            assert!(judged.reason.contains("v2_cmp_error"));
            assert!(tags.iter().any(|t| t == "v2_cmp_error"));

            let mut judged = sample_judge_output(accepted);
            let mut tags = Vec::new();
            apply_v2_compare_outcome(
                &mut judged,
                &mut tags,
                V2CompareOutcome::RunFailed(VerdictKind::GpuHang, "wait timeout".into()),
            );
            assert_eq!(judged.verdict, VerdictKind::GpuHang);
            assert!(judged.reason.contains("v2_run_GPU_HANG"));
            assert!(tags.iter().any(|t| t == "v2_gpu_hang"));

            let mut judged = sample_judge_output(accepted);
            let mut tags = Vec::new();
            apply_v2_compare_outcome(
                &mut judged,
                &mut tags,
                V2CompareOutcome::RunFailed(VerdictKind::Failed, "vk submit error".into()),
            );
            assert_eq!(judged.verdict, VerdictKind::Failed);
            assert!(judged.reason.contains("v2_run_FAILED"));
            assert!(tags.iter().any(|t| t == "v2_run_failed"));
        }

        let mut judged = sample_judge_output(VerdictKind::Divergent);
        judged.reason = "VENDOR_SPLIT".into();
        let mut tags = Vec::new();
        apply_v2_compare_outcome(
            &mut judged,
            &mut tags,
            V2CompareOutcome::Compared(Ok(V2CompareResult::V2LoopCap(2))),
        );
        assert_eq!(judged.verdict, VerdictKind::Divergent);
        assert_eq!(judged.reason, "VENDOR_SPLIT");
        assert_eq!(judged.loop_cap_hits, 2);
        assert!(tags.iter().any(|t| t == "v2_loop_cap"));
    }
}
