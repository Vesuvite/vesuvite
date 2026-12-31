//! Which captured draws are the depth prepass and the g-buffer pass of one mesh, and the same draws without their pixel stage.

use std::collections::{BTreeSet, HashMap};

use vesuvite_perf_format::v1::{self, BindingSourceKind, ShaderStageKind, UnsupportedBindingReason};
use vesuvite_perf_format::pair::{is_gbuffer_pixel, is_prepass_geometry};
use vesuvite_perf_format::{MeshFamily, StringTable, judge_pairs};

use super::super::admit::known_heap_places;
use super::super::capture::parse_shader_hash;

/// `<depth hash>:<g-buffer hash>`, geometry stages both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderPair {
    pub prepass: u64,
    pub gbuffer: u64,
}

pub fn parse_pairs(raw: &str) -> Result<Vec<ShaderPair>, String> {
    raw.split(',')
        .map(str::trim)
        .map(|token| {
            let (prepass, gbuffer) = token.split_once(':').ok_or_else(|| format!("{token:?} is not <depth hash>:<g-buffer hash>"))?;
            let hash = |h: &str| parse_shader_hash(h.trim()).ok_or_else(|| format!("{h:?} in {token:?} is no 16-digit shader hash"));
            Ok(ShaderPair { prepass: hash(prepass)?, gbuffer: hash(gbuffer)? })
        })
        .collect()
}

fn is_geometry(stage: i32) -> bool {
    [ShaderStageKind::Vertex, ShaderStageKind::Mesh].iter().any(|&k| k as i32 == stage)
}

pub fn geometry_hash(sample: &v1::PipelineInputSample, strings: &StringTable) -> Option<u64> {
    let mut stages = sample.stages.iter().filter(|s| is_geometry(s.stage));
    let (one, None) = (stages.next()?, stages.next()) else { return None };
    strings.resolve(one.shader_hash_id).and_then(parse_shader_hash)
}

fn pixel_hash(sample: &v1::PipelineInputSample, strings: &StringTable) -> Option<u64> {
    let ps = sample.stages.iter().find(|s| s.stage == ShaderStageKind::Pixel as i32)?;
    strings.resolve(ps.shader_hash_id).and_then(parse_shader_hash)
}

fn is_source(b: &v1::BoundResourceInput, kind: BindingSourceKind) -> bool {
    b.source == kind as i32
}

/// The contents a geometry stage reads, by hash: vertex, bone, instance and index data.
fn geometry_blobs(sample: &v1::PipelineInputSample) -> BTreeSet<&[u8]> {
    sample
        .bindings
        .iter()
        .filter(|b| is_geometry(b.stage) && !b.blob_sha256.is_empty())
        .filter(|b| ![BindingSourceKind::IndirectArgs, BindingSourceKind::IndirectCount].iter().any(|&k| is_source(b, k)))
        .map(|b| b.blob_sha256.as_slice())
        .collect()
}

fn work_blobs(sample: &v1::PipelineInputSample) -> Vec<&[u8]> {
    sample
        .bindings
        .iter()
        .filter(|b| [BindingSourceKind::IndirectArgs, BindingSourceKind::IndirectCount].iter().any(|&k| is_source(b, k)))
        .map(|b| b.blob_sha256.as_slice())
        .collect()
}

/// The depth target's address; a shadow map is another one than the g-buffer's.
fn depth_target(sample: &v1::PipelineInputSample) -> Option<u64> {
    sample.bindings.iter().find(|b| is_source(b, BindingSourceKind::DepthTarget)).map(|b| b.title_gpu_va)
}

/// The pairs the recorder itself linked; a pair that is not whole counts as a g-buffer draw without its prepass.
fn linked_pairs(samples: &[v1::PipelineInputSample]) -> Pairing {
    let mut out = Pairing::default();
    for pair in judge_pairs(samples) {
        match (pair.prepass, pair.gbuffer) {
            (Some(prepass), Some(gbuffer)) if pair.problems.is_empty() => {
                let shared_inputs = geometry_blobs(&samples[prepass]).intersection(&geometry_blobs(&samples[gbuffer])).count();
                out.pairs.push(SamplePair { prepass, gbuffer, shared_inputs });
            }
            (_, Some(gbuffer)) => out.alone.push(gbuffer),
            _ => {}
        }
    }
    out
}

/// Same frame, same work items and the same work arguments: what two draws of one mesh must share.
fn same_work(a: &v1::PipelineInputSample, b: &v1::PipelineInputSample) -> bool {
    a.frame_index == b.frame_index && a.dispatch_kind == b.dispatch_kind && a.dispatch_args == b.dispatch_args && work_blobs(a) == work_blobs(b)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplePair {
    pub prepass: usize,
    pub gbuffer: usize,
    /// Buffers with equal contents both geometry stages read.
    pub shared_inputs: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pairing {
    pub pairs: Vec<SamplePair>,
    /// G-buffer samples with no prepass draw of the same mesh in the capture.
    pub alone: Vec<usize>,
}

/// Matches each g-buffer sample with the prepass sample that shares its work and the most geometry inputs.
pub fn pair_samples(
    samples: &[v1::PipelineInputSample],
    strings: &StringTable,
    wanted: &[ShaderPair],
    name_of: impl Fn(u64) -> Option<String>,
) -> Pairing {
    if wanted.is_empty() && samples.iter().any(|s| s.pair.is_some()) {
        return linked_pairs(samples);
    }
    let named = |h: Option<u64>, is: fn(&str) -> bool| h.and_then(&name_of).is_some_and(|n| is(&n));
    let geometry: Vec<Option<u64>> = samples.iter().map(|s| geometry_hash(s, strings)).collect();
    let is_prepass = |i: usize| match geometry[i] {
        None => false,
        Some(h) if !wanted.is_empty() => wanted.iter().any(|p| p.prepass == h),
        h => named(h, is_prepass_geometry),
    };
    let is_gbuffer = |i: usize| match geometry[i] {
        None => false,
        Some(h) if !wanted.is_empty() => wanted.iter().any(|p| p.gbuffer == h),
        h => named(pixel_hash(&samples[i], strings), is_gbuffer_pixel) && named(h, |n| MeshFamily::of_geometry(n).is_some() && !is_prepass_geometry(n)),
    };
    let allowed = |p: usize, g: usize| wanted.is_empty() || wanted.iter().any(|w| Some(w.prepass) == geometry[p] && Some(w.gbuffer) == geometry[g]);
    let mut out = Pairing::default();
    let prepasses: Vec<usize> = (0..samples.len()).filter(|&i| is_prepass(i)).collect();
    for g in (0..samples.len()).filter(|&i| is_gbuffer(i)) {
        let blobs = geometry_blobs(&samples[g]);
        let best = prepasses
            .iter()
            .filter(|&&p| depth_target(&samples[p]) == depth_target(&samples[g]))
            .filter(|&&p| allowed(p, g) && same_work(&samples[p], &samples[g]))
            .map(|&p| (geometry_blobs(&samples[p]).intersection(&blobs).count(), std::cmp::Reverse(p)))
            .filter(|&(shared, _)| shared > 0)
            .max();
        match best {
            Some((shared_inputs, std::cmp::Reverse(prepass))) => out.pairs.push(SamplePair { prepass, gbuffer: g, shared_inputs }),
            None => out.alone.push(g),
        }
    }
    out
}

/// `sample` without its pixel stage: the same geometry and depth state, no colour targets.
pub fn geometry_only(sample: &v1::PipelineInputSample) -> Result<v1::PipelineInputSample, String> {
    let mut s = sample.clone();
    s.stages.retain(|st| is_geometry(st.stage));
    let &[ref stage] = s.stages.as_slice() else { return Err(format!("{} vertex or mesh stages", s.stages.len())) };
    let geometry = stage.stage;
    s.bindings.retain(|b| b.stage == geometry && !is_source(b, BindingSourceKind::RenderTarget) || is_source(b, BindingSourceKind::DepthTarget));
    for b in s.bindings.iter_mut().filter(|b| is_source(b, BindingSourceKind::DepthTarget)) {
        b.stage = geometry;
    }
    s.unsupported_bindings.retain(|u| u.stage == geometry && u.source != BindingSourceKind::RenderTarget as i32);
    let capped = |u: &v1::UnsupportedBinding| u.reason == UnsupportedBindingReason::PassCapExceeded as i32;
    // A sample cut short names every binding the cut left out, so the pixel stage's losses do not count here.
    if sample.truncated_by_pass_cap && sample.unsupported_bindings.iter().any(capped) {
        s.truncated_by_pass_cap = s.unsupported_bindings.iter().any(capped);
    }
    // The pixel stage's own places went with it. A place the whole draw did not account for stays missing.
    if sample.touched_heap_slots == Some(known_heap_places(sample).len() as u32) {
        s.touched_heap_slots = Some(known_heap_places(&s).len() as u32);
    }
    let state = s.graphics_state.as_mut().ok_or("the capture did not record this draw's depth and raster state")?;
    state.num_render_targets = 0;
    state.rt_formats.clear();
    s.blend_constants.clear();
    Ok(s)
}

/// Numbers each pipeline's samples from 0 again; a reader refuses the gaps that picking pairs leaves.
pub fn renumber(samples: &mut [v1::PipelineInputSample]) {
    let mut next: HashMap<u64, u32> = HashMap::new();
    for s in samples {
        let n = next.entry(s.pipeline_id).or_default();
        s.sample_index = *n;
        *n += 1;
    }
}
