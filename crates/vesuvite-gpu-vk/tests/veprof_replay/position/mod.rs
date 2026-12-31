//! `VSV_VEPROF_POSITION_PAIRS`: do the depth and the g-buffer geometry shader of one mesh export the same position bits?

mod compare;
pub mod coverage;
mod generate;
mod meshlets;
mod pairs;
mod report;
pub mod tap;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use super::admit::{stage1_filter_captures_for_mode, stage2_finalize_coverage_diff_on};
use super::diff::OutputClass;
use super::executor::bench_run::build_bench_pipeline;
use super::executor::tap_run::TapBuffer;
use super::executor::{RunOutput, run_plan_once};
use super::pipeline_state::indirect_record_words;
use super::translate::{run_float_contracts, translate_stage1_batch_with, uniform_float_contracts};
use super::types::{ENV_VEPROF_REPEATS, ReplayDispatch, ReplayEnvConfig, ReplayMode, ReplayPlan, SampleDisposition, TargetId};
use super::vk_device::{ReplayHost, TargetDevice};
use crate::{Coverage, LiveInputs};
use compare::{Row, compare_depth_images, compare_vertices};
use meshlets::{Aligned, align, listed_meshlets};
use vesuvite_perf_format::ValidatedPipelineInputs;
use vesuvite_perf_format::v1::PipelineInputSample;
use generate::{DataSet, camera_offset, parse_generated};
use pairs::{SamplePair, geometry_only, pair_samples, parse_pairs, renumber};
use report::{PairResult, Report, verdict};
use tap::{TapRows, read_rows, tap_positions};

/// `<depth hash>:<g-buffer hash>[,...]`, or `auto` to match by shader name.
const ENV_PAIRS: &str = "VSV_VEPROF_POSITION_PAIRS";
/// `rtx` (default) or `radv`, the control that keeps separate multiplies and adds.
const ENV_GPU: &str = "VSV_VEPROF_POSITION_GPU";
/// `nv` (default, what production selects) or `exact`.
const ENV_FLOAT: &str = "VSV_VEPROF_POSITION_FLOAT";
/// Buffers to fill with random floats in both draws, for a vertex buffer the capture lost; see [`generate::Generated`].
const ENV_GENERATE: &str = "VSV_VEPROF_POSITION_GENERATE";
/// How many generated data sets to draw per pair; each has other vertices and, with a camera offset, another camera.
const ENV_SETS: &str = "VSV_VEPROF_POSITION_SETS";
/// Byte offset of the row-vector view-projection matrix in the constant buffer both draws share; sets after the first move it.
const ENV_CAMERA: &str = "VSV_VEPROF_POSITION_CAMERA";
const MAX_SETS: usize = 256;
const EMPTY_WORK: &str = "the captured work is empty, so the draw exports no vertex";
const MAX_ROWS: u32 = 8 << 20;

fn choice<T: Copy>(name: &str, options: &[(&str, T)]) -> T {
    let raw = std::env::var(name).unwrap_or_else(|_| options[0].0.to_owned());
    let names: Vec<&str> = options.iter().map(|o| o.0).collect();
    options.iter().find(|o| o.0 == raw).map_or_else(|| panic!("{name}={raw:?} is none of {names:?}"), |o| o.1)
}

/// The rows both draws of a pair write: every vertex the work can export, by workgroup or instance.
pub fn tap_rows(plan: &ReplayPlan) -> Result<TapRows, String> {
    let mesh = |groups: [u32; 3], draws: u32| {
        let vertices = plan.stages.iter().find_map(|s| s.requirements.mesh_output_vertices).ok_or("no mesh vertex count")?;
        Ok(TapRows::Mesh { vertices, groups, draws })
    };
    match plan.dispatch {
        ReplayDispatch::Mesh { groups } => mesh(groups, 1),
        ReplayDispatch::MeshIndirect { args_buf_idx, stride, effective_count, .. } => {
            let args = &plan.buffers.get(args_buf_idx).ok_or("no indirect arguments")?.bytes;
            let mut most = [0u32; 3];
            for i in 0..effective_count {
                let groups = indirect_record_words::<3>(args, stride, i).ok_or("short indirect arguments")?;
                most = std::array::from_fn(|k| most[k].max(groups[k]));
            }
            mesh(most, effective_count)
        }
        ReplayDispatch::Draw { vertex_count, instance_count, first_vertex, first_instance } => {
            Ok(TapRows::Vertex { first_vertex: first_vertex as i32, vertices: vertex_count, first_instance, instances: instance_count })
        }
        ReplayDispatch::DrawIndexed { index_count, instance_count, first_index, base_vertex, first_instance } => {
            let (at, wide) = plan.index_buffer.ok_or("an indexed draw without its index buffer")?;
            let size = if wide { 4 } else { 2 };
            let bytes = plan.buffers.get(at).and_then(|b| b.bytes.get(plan.index_buffer_offset as usize..)).ok_or("no index bytes")?;
            let indices = bytes.chunks_exact(size).skip(first_index as usize).take(index_count as usize).map(|c| match *c {
                [a, b] => u32::from(u16::from_le_bytes([a, b])),
                _ => u32::from_le_bytes(c.try_into().expect("4 bytes")),
            });
            let restart = plan.primitive_restart_enable.then_some(if wide { u32::MAX } else { 0xffff });
            let (lo, hi) = indices.filter(|&i| Some(i) != restart).fold((u32::MAX, 0), |(lo, hi), i| (lo.min(i), hi.max(i)));
            if lo > hi {
                return Err("the draw reads no vertex".into());
            }
            Ok(TapRows::Vertex { first_vertex: base_vertex.wrapping_add(lo as i32), vertices: hi - lo + 1, first_instance, instances: instance_count })
        }
        ref other => Err(format!("no vertex rows for {other:?}")),
    }
}

/// Rows for each draw with the same number per workgroup; two mesh draws may show different numbers of meshlets.
fn common_rows(a: TapRows, b: TapRows) -> Result<[TapRows; 2], String> {
    let both = match (a, b) {
        (TapRows::Mesh { vertices: va, groups: ga, draws: da }, TapRows::Mesh { vertices: vb, groups: gb, draws: db }) if da == db => {
            [ga, gb].map(|groups| TapRows::Mesh { vertices: va.max(vb), groups, draws: da })
        }
        _ if a == b => [a, b],
        _ => return Err(format!("the draws do different work: {a:?} against {b:?}")),
    };
    for rows in both {
        match rows.rows() {
            Some(0) => return Err(EMPTY_WORK.into()),
            Some(n) if n <= MAX_ROWS => {}
            _ => return Err(format!("{rows:?} is over the limit of {MAX_ROWS} vertex rows")),
        }
    }
    Ok(both)
}

/// The rows of both draws meshlet by meshlet; draws that are no mesh draws already agree row by row.
fn align_draws(samples: [&PipelineInputSample; 2], blobs: &ValidatedPipelineInputs<'_>, rows: [TapRows; 2], drawn: [&Drawn; 2]) -> Result<Option<Aligned>, String> {
    let [TapRows::Mesh { vertices, groups: ga, draws }, TapRows::Mesh { groups: gb, .. }] = rows else { return Ok(None) };
    let count = |g: [u32; 3]| g.into_iter().product::<u32>() * draws;
    let listed = |k: usize, groups: [u32; 3]| if draws == 1 { listed_meshlets(samples[k], blobs, count(groups)) } else { Ok(None) };
    let (p, g) = (listed(0, ga)?, listed(1, gb)?);
    let by_list = p.is_some() && g.is_some();
    if !by_list && ga != gb {
        return Err(format!("the draws show {ga:?} and {gb:?} workgroups and no list says which meshlets those are"));
    }
    let own = |ids: Option<Vec<u32>>, groups| ids.unwrap_or_else(|| (0..count(groups)).collect());
    let mut out = align(&drawn[0].rows, &drawn[1].rows, vertices as usize, &own(p, ga), &own(g, gb))?;
    out.report.by_list = by_list;
    Ok(Some(out))
}

pub(super) fn run_checked(dev: &TargetDevice, plan: &ReplayPlan) -> Result<RunOutput, String> {
    let bundle = build_bench_pipeline(dev, plan, false)?;
    let out = run_plan_once(dev, plan, &bundle)?;
    if !out.loop_report_zero || !out.faults_zero {
        return Err(format!("the shader reported loop caps={} faults={}", !out.loop_report_zero, !out.faults_zero));
    }
    Ok(out)
}

fn depth_image(out: &RunOutput) -> Option<&[u8]> {
    let depth = |o: &&super::diff::TypedOutput| o.class == OutputClass::DepthAttachment && o.aspect.contains(ash::vk::ImageAspectFlags::DEPTH);
    out.outputs.iter().find(depth).map(|o| o.bytes.as_slice())
}

struct Drawn {
    rows: Vec<Row>,
    depth: Option<Vec<u8>>,
    neutral: bool,
}

fn draw(dev: &TargetDevice, plan: &ReplayPlan, rows: TapRows) -> Result<Drawn, String> {
    let plain = run_checked(dev, plan)?;
    let tap = TapBuffer::new(dev, rows.bytes().ok_or("position rows overflow")?)?;
    let mut tapped = plan.clone();
    let &mut [ref mut stage] = tapped.stages.as_mut_slice() else { return Err("a geometry-only plan has one stage".into()) };
    stage.spirv_words = tap_positions(&stage.spirv_words, matches!(rows, TapRows::Mesh { .. }), rows, tap.va())?;
    let bytes: Vec<u8> = stage.spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    vesuvite_shader::spirv_val::validate(&bytes, super::translate::SPIRV_VAL_ENV).map_err(|e| format!("tapped module: {e}"))?;
    let run = run_checked(dev, &tapped)?;
    Ok(Drawn { rows: read_rows(&tap.words()?, rows)?, depth: depth_image(&plain).map(<[u8]>::to_vec), neutral: plain.outputs == run.outputs })
}

pub fn run() {
    let raw = std::env::var(ENV_PAIRS).unwrap_or_else(|_| panic!("{ENV_PAIRS} is unset: name <depth hash>:<g-buffer hash> pairs, or auto"));
    let wanted = if raw == "auto" { Vec::new() } else { parse_pairs(&raw).unwrap_or_else(|e| panic!("{ENV_PAIRS}: {e}")) };
    let target = choice(ENV_GPU, &[("rtx", TargetId::Rtx4090W32), ("radv", TargetId::RadvW64)]);
    let exact = choice(ENV_FLOAT, &[("nv", false), ("exact", true)]);
    let generated = match std::env::var(ENV_GENERATE) {
        Ok(raw) => parse_generated(&raw).unwrap_or_else(|e| panic!("{ENV_GENERATE}: {e}")),
        Err(_) => Vec::new(),
    };
    let sets = match std::env::var(ENV_SETS) {
        Ok(raw) => raw.parse().ok().filter(|n| (1..=MAX_SETS).contains(n)).unwrap_or_else(|| panic!("{ENV_SETS}={raw:?} is not 1..={MAX_SETS}")),
        Err(_) => 1,
    };
    let camera = std::env::var(ENV_CAMERA).ok().map(|raw| camera_offset(&raw).unwrap_or_else(|| panic!("{ENV_CAMERA}={raw:?} is no 4-byte aligned offset")));
    assert!(!generated.is_empty() || (sets == 1 && camera.is_none()), "{ENV_SETS} and {ENV_CAMERA} need {ENV_GENERATE}");
    for g in &generated {
        println!("GENERATED INPUTS, not captured ones: {g:?}, {sets} set(s), camera matrix at {camera:?}");
    }
    let cfg = ReplayEnvConfig::from_process_env(ReplayMode::Diff).unwrap_or_else(|e| panic!("{e}"));
    crate::reject_readback_dump(&cfg, "veprof_position_pairs");
    assert!(std::env::var_os(ENV_VEPROF_REPEATS).is_none(), "{ENV_VEPROF_REPEATS} is not used by veprof_position_pairs");

    let mut inputs = LiveInputs::load_unpinned(&cfg.sweep_paths, cfg.unpinned_max_gib).unwrap_or_else(|e| panic!("{e}"));
    let shaders = &inputs.shaders;
    let name_of = |h: u64| shaders.get(h).and_then(vesuvite_perf_format::title_shader_name).map(ToOwned::to_owned);
    let mut failed: Vec<(String, String)> = Vec::new();
    // Per capture: the pairs, whose draws become samples 2n and 2n + 1 of the reduced capture.
    let mut kept: Vec<Vec<(SamplePair, u64, usize)>> = Vec::new();
    let mut without_prepass = 0;
    for (tag, cap) in &mut inputs.captures {
        let samples = std::mem::take(&mut cap.read.capture.pipeline_inputs);
        let pairing = pair_samples(&samples, &cap.read.strings, &wanted, name_of);
        println!("{tag}: {} pair(s), {} g-buffer draw(s) without their prepass", pairing.pairs.len(), pairing.alone.len());
        without_prepass += pairing.alone.len();
        let mut list = Vec::new();
        for p in pairing.pairs {
            for set in 0..sets {
                let drawn = geometry_only(&samples[p.prepass]).and_then(|a| Ok((a, geometry_only(&samples[p.gbuffer])?))).and_then(|(mut a, mut b)| {
                    let blobs = DataSet { generated: &generated, camera, index: set }.apply(&mut a, &mut b, &cap.read.capture.input_blobs)?;
                    Ok((a, b, blobs))
                });
                match drawn {
                    Ok((a, b, blobs)) => {
                        list.push((p, samples[p.gbuffer].frame_index, set));
                        cap.read.capture.pipeline_inputs.extend([a, b]);
                        // A file holds each content once, and two pairs of one set share theirs.
                        for blob in blobs {
                            if !cap.read.capture.input_blobs.iter().any(|b| b.sha256 == blob.sha256) {
                                cap.read.capture.input_blobs.push(blob);
                            }
                        }
                    }
                    Err(e) => failed.push((format!("{tag} samples {} and {}, set {set}", p.prepass, p.gbuffer), e)),
                }
            }
        }
        renumber(&mut cap.read.capture.pipeline_inputs);
        kept.push(list);
    }

    let host;
    let only;
    let dev: &TargetDevice = if target == TargetId::Rtx4090W32 {
        only = ReplayHost::open_rtx4090().unwrap_or_else(|e| panic!("{e}"));
        &only
    } else {
        host = ReplayHost::open_required_pair().unwrap_or_else(|e| panic!("{e}"));
        host.device(target)
    };
    let profiles = BTreeMap::from([(target, dev.profile_for(target))]);
    let contracts = if exact { uniform_float_contracts(&profiles, vesuvite_shader::FloatContract::Exact) } else { run_float_contracts(&profiles) };
    let captures = inputs.capture_refs();
    let stage1 = stage1_filter_captures_for_mode(&captures, &inputs.shaders, &inputs.pipelines, ReplayMode::Diff);
    let translated = translate_stage1_batch_with(&stage1.candidates, &inputs.shaders, &profiles, &contracts);
    let coverage = stage2_finalize_coverage_diff_on(&[target], &stage1, &captures, &inputs.pipelines, &translated, &profiles)
        .unwrap_or_else(|errors| crate::fail_with("position pairs admission failed", &errors));
    let cov = Coverage { mode: ReplayMode::Diff, plan: coverage.plan, translated, contracts, hard_failures: coverage.hard_failures };
    let (validated, strings) = (inputs.validated(), inputs.string_tables());
    for (id, d) in &cov.plan.dispositions {
        if let SampleDisposition::Excluded { reason } = d {
            println!("EXCLUDED {id}: {}", reason.key());
        }
    }

    let (mut compared, mut empty) = (Vec::new(), 0);
    for (capture, list) in kept.iter().enumerate() {
        for (n, &(pair, frame, set)) in list.iter().enumerate() {
            let side = |k: usize| cov.plan.admitted.iter().find(|a| (a.candidate.capture_index, a.candidate.capture_sample_ordinal) == (capture, 2 * n + k));
            let name = |k: usize| {
                let sample = &captures[capture].1.read.capture.pipeline_inputs[2 * n + k];
                let hash = pairs::geometry_hash(sample, strings[capture]).unwrap_or_default();
                format!("{hash:016x} {}", name_of_shader(&inputs, hash))
            };
            let one = || -> Result<PairResult, String> {
                let plan = |k: usize| {
                    let sample = side(k).ok_or_else(|| format!("{} is not admitted, see EXCLUDED above", name(k)))?;
                    cov.replay_plan(sample, target, &validated, &strings, &profiles)
                };
                let (prepass, gbuffer) = (plan(0)?, plan(1)?);
                let [rows_a, rows_b] = common_rows(tap_rows(&prepass)?, tap_rows(&gbuffer)?)?;
                let state = gbuffer.graphics_state.as_ref().ok_or("no graphics state")?;
                let (func, clear) = (state.depth_stencil.depth_func, prepass.graphics_state.as_ref().ok_or("no graphics state")?.clear_depth_value());
                let (mut a, mut b) = (draw(dev, &prepass, rows_a)?, draw(dev, &gbuffer, rows_b)?);
                let per_group = match rows_a {
                    TapRows::Mesh { vertices, .. } | TapRows::Vertex { vertices, .. } => vertices,
                };
                let of = |k: usize| &captures[capture].1.read.capture.pipeline_inputs[2 * n + k];
                let aligned = align_draws([of(0), of(1)], &validated[capture], [rows_a, rows_b], [&a, &b])?;
                let meshlets = aligned.as_ref().map(|x| x.report);
                let mut ids = Vec::new();
                if let Some(x) = aligned {
                    (a.rows, b.rows, ids) = (x.prepass, x.gbuffer, x.ids);
                }
                let mut vertices = compare_vertices(&a.rows, &b.rows, per_group, func)?;
                for v in &mut vertices.listed {
                    v.group = ids.get(v.group as usize).copied().unwrap_or(v.group);
                }
                let pixels = match (&a.depth, &b.depth) {
                    // Meshlets only one pass shows would look like lost pixels.
                    _ if meshlets.is_some_and(|m| !m.same_set()) => None,
                    (Some(x), Some(y)) => Some(compare_depth_images(x, y, clear, func)?),
                    _ => None,
                };
                if vertices.compared == 0 {
                    return Err("no vertex was exported by both draws, so nothing was compared".into());
                }
                Ok(PairResult { verdict: verdict(&vertices, pixels.as_ref()), prepass: name(0), gbuffer: name(1), frame, set, shared_inputs: pair.shared_inputs, depth_func: func, vertices, meshlets, pixels, tap_is_neutral: a.neutral && b.neutral })
            };
            match one() {
                Ok(r) => {
                    println!("{r}");
                    compared.push(r);
                }
                Err(e) if e == EMPTY_WORK => empty += 1,
                Err(e) => failed.push((format!("{} against {}, frame {frame}, set {set}", name(0), name(1)), e)),
            }
        }
    }
    dev.flush_persistent_cache();
    let report = Report {
        device: dev.label(),
        float_contract: format!("{:?}", cov.contracts[&target]),
        generated: generated.iter().map(|g| format!("{g:?}")).collect(),
        sets,
        compared,
        failed,
        empty,
        without_prepass,
    };
    println!("{}", report.summary());
    if let Some(path) = &cfg.diff_report_path {
        crate::emit_json_report(Some(path), &serde_json::to_string_pretty(&report).expect("report serializes"), "VEPROF_POSITION_JSON");
    }
    if let Err(why) = report.passes() {
        panic!("position pairs do not pass: {why}");
    }
}

fn name_of_shader(inputs: &LiveInputs, hash: u64) -> String {
    inputs.shaders.get(hash).and_then(vesuvite_perf_format::title_shader_name).unwrap_or("?").to_owned()
}
