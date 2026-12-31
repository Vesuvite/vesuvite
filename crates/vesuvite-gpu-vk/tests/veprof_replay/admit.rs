use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use ash::vk;
use vesuvite_gpu_abi::{DxgiFormat, format_geometry};
use vesuvite_gpu_vk::resource::dxgi_to_vk_format;
use vesuvite_shader::RootType;
use vesuvite_shader::emit::{USER_GROUP_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
use vesuvite_shader::emit_spirv::{
    BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_TLAS, INLINE_USER_DATA_CS, INLINE_USER_DATA_GFX,
    IoSemantic, RootDescKind,
};
use vesuvite_perf_format::v1::{self, BindingSourceKind, DispatchKind, ResourceKind, ShaderStageKind};
use vesuvite_perf_format::{ReadError, ValidatedPipelineInputs};

use super::capture::{LoadedCapture, dispatch_kind_label, parse_shader_hash};
use super::catalog::{PipelineCatalog, PipelineRecord, ShaderCatalog};
use super::own_depth;
use super::pipeline_state::*;
use super::stored_only;
use super::types::*;

pub const ENV_INDIRECT_DIRECT: &str = "VSV_INDIRECT_DIRECT";
pub const SPLIT_SIZE_MIN: u32 = 65_535;
pub const SPLIT_WINDOW_MAX: u32 = 1_048_576;
pub const SPLIT_DEFAULT_GROUPS: u32 = 276_480;
pub const MAX_SPLIT_PARTS: u32 = 16;
pub const NATIVE_LAYOUT_CONSTANTS: u8 = 0;
pub const NATIVE_LAYOUT_TABLE: u8 = 1;
pub const REPLAY_PUSH_CONSTANT_BYTES: u32 = 128;
pub const MAX_VIEW_SUBRESOURCES: u32 = 1024;
pub const REPLAY_DESCRIPTOR_SETS: u32 = 3;
const SPIRV_DIM_1D: u32 = 0;
const SPIRV_DIM_2D: u32 = 1;
const SPIRV_DIM_3D: u32 = 2;
const SPIRV_DIM_CUBE: u32 = 3;
const SPIRV_SAMPLED_IMAGE: u32 = 1;
const SPIRV_STORAGE_IMAGE: u32 = 2;

pub fn compute_split_indirect_parts(given: [u32; 3], parts: u32, part_size: u32) -> Vec<[u32; 3]> {
    let split_size = part_size.clamp(SPLIT_SIZE_MIN, SPLIT_WINDOW_MAX);
    let mut split_parts = parts;
    if split_parts == 0 {
        split_parts = SPLIT_DEFAULT_GROUPS.div_ceil(split_size);
    }
    split_parts = split_parts.clamp(1, MAX_SPLIT_PARTS);
    let split_window = SPLIT_WINDOW_MAX.min(split_size.wrapping_mul(split_parts));
    let mut g = given.map(|v| v.min(SPLIT_SIZE_MIN));
    if g[1] <= 1 && g[2] <= 1 {
        if given[0] <= split_window {
            g[0] = given[0];
        } else if given[0] <= SPLIT_WINDOW_MAX {
            g[0] = split_window;
        } else {
            g = [0; 3];
        }
    }
    if g[2] != 0 && g[0].wrapping_mul(g[1]) > SPLIT_WINDOW_MAX / g[2] {
        g = [0; 3];
    }
    (0..split_parts)
        .map(|part| {
            let before = part.wrapping_mul(split_size);
            let x = if g[0] > before { (g[0] - before).min(split_size) } else { 0 };
            [x, g[1], g[2]]
        })
        .collect()
}

fn parse_indirect_direct_env(val: Option<&str>) -> bool {
    !matches!(
        val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

pub fn direct_indirect_enabled_in_headers(headers: &[v1::RunHeader]) -> bool {
    !headers.is_empty()
        && headers.iter().all(|h| {
            h.env_flags
                .iter()
                .filter(|(k, _)| k.eq_ignore_ascii_case(ENV_INDIRECT_DIRECT))
                .all(|(_, v)| parse_indirect_direct_env(Some(v)))
        })
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stage1Output {
    pub total_samples: usize,
    pub candidates: Vec<Stage1Candidate>,
    pub pre_excluded: BTreeMap<CaseId, ExclusionReason>,
}

enum Reject {
    Exclude(ExclusionReason),
    Fatal(String),
}

impl From<ExclusionReason> for Reject {
    fn from(r: ExclusionReason) -> Self {
        Self::Exclude(r)
    }
}

impl From<ReadError> for Reject {
    fn from(err: ReadError) -> Self {
        Self::Fatal(format!("blob read failed: {err}"))
    }
}

fn source_is(b: &v1::BoundResourceInput, kind: BindingSourceKind) -> bool {
    b.source == kind as i32
}

fn source_of(b: &v1::BoundResourceInput) -> BindingSourceKind {
    BindingSourceKind::try_from(b.source).unwrap_or(BindingSourceKind::Unspecified)
}

fn is_texture(b: &v1::BoundResourceInput) -> bool {
    matches!(
        ResourceKind::try_from(b.resource_kind),
        Ok(ResourceKind::Texture1d | ResourceKind::Texture2d | ResourceKind::Texture3d)
    )
}

fn is_buffer(b: &v1::BoundResourceInput) -> bool {
    b.resource_kind == ResourceKind::Buffer as i32
}

fn is_sampler(b: &v1::BoundResourceInput) -> bool {
    b.resource_kind == ResourceKind::Sampler as i32
}

/// Places of the resource heap that the draw touched and found null: no view could be made of what the title put there, or, in a recording of records, the title left them empty by name.
pub fn null_heap_places(sample: &v1::PipelineInputSample) -> impl Iterator<Item = u32> {
    let named = sample.records.iter().flat_map(|records| &records.nulls).filter(|null| null.source == BindingSourceKind::ResourceHeap as i32);
    sample.null_heap_slots.iter().copied().chain(named.map(|null| null.entry))
}

/// The distinct places of the resource heap that the recording accounts for: captured, null, or lost by name.
pub fn known_heap_places(sample: &v1::PipelineInputSample) -> BTreeSet<u32> {
    let views = sample.bindings.iter().filter(|b| source_is(b, BindingSourceKind::ResourceHeap) && !is_sampler(b)).map(|b| b.table_slot_offset);
    let lost = sample.unsupported_bindings.iter().filter(|u| u.source == BindingSourceKind::ResourceHeap as i32).map(|u| u.table_slot_offset);
    views.chain(lost).chain(null_heap_places(sample)).collect()
}

/// Of a draw whose touched places were counted, each must be accounted for: an empty view in the replay would stand for a lost one.
fn check_touched_places(sample: &v1::PipelineInputSample, sets: &[&TranslatedStageSet]) -> Result<(), ExclusionReason> {
    let picks = |r: &TranslatedStageRequirements| r.dynamic_heap_unsafe || r.user_data.iter().any(|u| u.root == RootType::ResourceHeap) || r.diff_heap_compat.null_clamped_heap_reads > 0;
    let known = known_heap_places(sample);
    match sample.touched_heap_slots {
        Some(touched) if touched as usize != known.len() && sets.iter().flat_map(|set| &set.stages).any(|m| picks(&m.requirements)) => {
            warn_diff_once(sample.pipeline_id, "touched_heap_slots", &format!("the draw touched {touched} heap slots and the recording accounts for {}: {known:?}", known.len()));
            Err(ExclusionReason::UnrecordedHeapRead)
        }
        _ => Ok(()),
    }
}

/// Whether the recording says what the draw found in the resource heap, be it null at every place.
pub fn sample_has_resource_heap(sample: &v1::PipelineInputSample) -> bool {
    sample.bindings.iter().any(|b| source_is(b, BindingSourceKind::ResourceHeap)) || null_heap_places(sample).next().is_some()
}

/// Whether every heap slot the draw may have touched was captured; one lost slot spoils the whole heap.
pub fn sample_has_clean_resource_heap(sample: &v1::PipelineInputSample, mode: ReplayMode) -> bool {
    if !sample_has_resource_heap(sample) {
        return false;
    }
    if sample.bindings.iter().any(|b| source_is(b, BindingSourceKind::ResourceHeap) && b.root_slot != 0) {
        return false;
    }
    if sample.unsupported_bindings.iter().any(|u| u.source == BindingSourceKind::ResourceHeap as i32) {
        return false;
    }
    mode.is_diff() || (!sample.truncated_by_pass_cap && sample.unsupported_bindings.is_empty())
}

/// The highest place the draw touched. Null ones count: past the end of the replay's heap lie its own slots, where the shader would find another view.
pub fn sample_resource_heap_max_slot(sample: &v1::PipelineInputSample) -> Option<u32> {
    sample
        .bindings
        .iter()
        .filter(|b| source_is(b, BindingSourceKind::ResourceHeap) && b.root_slot == 0)
        .map(|b| b.table_slot_offset)
        .chain(null_heap_places(sample))
        .max()
}

pub fn sample_heap_layout(sample: &v1::PipelineInputSample, mode: ReplayMode) -> Result<ReplayHeapLayout, String> {
    if !sample_has_clean_resource_heap(sample, mode) {
        return Ok(ReplayHeapLayout::default());
    }
    ReplayHeapLayout::for_max_heap_slot(sample_resource_heap_max_slot(sample))
}

pub const fn role_proto(role: StageRole) -> ShaderStageKind {
    match role {
        StageRole::Compute => ShaderStageKind::Compute,
        StageRole::Vertex => ShaderStageKind::Vertex,
        StageRole::Mesh => ShaderStageKind::Mesh,
        StageRole::Geometry => ShaderStageKind::Geometry,
        StageRole::Pixel => ShaderStageKind::Pixel,
    }
}

pub const fn role_catalog_idx(role: StageRole) -> u8 {
    match role {
        StageRole::Vertex => 0,
        StageRole::Pixel => 1,
        StageRole::Geometry => 4,
        StageRole::Compute => 5,
        StageRole::Mesh => 7,
    }
}

fn pipeline_records<'a>(pipelines: &'a PipelineCatalog, stage_hashes: &[(StageRole, u64)]) -> &'a [PipelineRecord] {
    let key: Vec<(u8, u64)> = stage_hashes.iter().map(|&(r, h)| (role_catalog_idx(r), h)).collect();
    pipelines.lookup(&key)
}

fn resolve_graphics_state_for_sample(
    pipelines: &PipelineCatalog,
    stage_hashes: &[(StageRole, u64)],
    sample: &v1::PipelineInputSample,
    vs: Option<&[IoSemantic]>,
    ps: Option<&[IoSemantic]>,
    writes_depth: bool,
    mode: ReplayMode,
) -> Result<(DecodedGraphicsState, Option<[u32; 2]>), ExclusionReason> {
    if let Some(snap) = sample.graphics_state.as_ref() {
        return decode_embedded_graphics_state_for_mode(snap, sample, vs, ps, writes_depth, mode);
    }
    let records = pipeline_records(pipelines, stage_hashes);
    if records.is_empty() {
        return Err(ExclusionReason::MissingShaderOrCatalogEntry);
    }
    disambiguate_graphics_state_for_mode(records, sample, vs, ps, writes_depth, mode)
}

fn single_source_blob<'a>(
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'a>,
    source: BindingSourceKind,
) -> Result<Option<Cow<'a, [u8]>>, ReadError> {
    let mut matches = sample.bindings.iter().filter(|b| source_is(b, source));
    let Some(b) = matches.next() else {
        return Ok(None);
    };
    if matches.next().is_some() || b.byte_len == 0 || b.blob_sha256.is_empty() {
        return Ok(None);
    }
    match blobs.read_blob(&b.blob_sha256)? {
        Some(data) if data.len() as u64 == b.byte_len => Ok(Some(data)),
        _ => Ok(None),
    }
}

fn indirect_args_blob<'a>(
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'a>,
) -> Result<Option<Cow<'a, [u8]>>, ReadError> {
    single_source_blob(sample, blobs, BindingSourceKind::IndirectArgs)
}

fn indirect_count_blob<'a>(
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'a>,
) -> Result<Option<Cow<'a, [u8]>>, ReadError> {
    single_source_blob(sample, blobs, BindingSourceKind::IndirectCount)
}

const DISPATCH_INDIRECT_RECORD_BYTES: u32 = 12;

fn valid_indirect_span(stride: u32, max: u32, blob: Option<&[u8]>) -> bool {
    valid_indirect_span_min(stride, max, DISPATCH_INDIRECT_RECORD_BYTES, blob)
}

fn valid_indirect_span_min(stride: u32, max: u32, min_record_bytes: u32, blob: Option<&[u8]>) -> bool {
    stride >= min_record_bytes
        && stride.is_multiple_of(4)
        && max >= 1
        && blob.is_some_and(|d| u64::from(max) * u64::from(stride) <= d.len() as u64)
}

fn indirect_record(blob: &[u8], stride: u32, i: u32) -> Option<[u32; 3]> {
    indirect_record_words::<3>(blob, stride, i)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GraphicsIndirect {
    stride: u32,
    max_count: u32,
    has_count: bool,
    effective_count: u32,
}

fn checked_indirect_count<'a>(
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'a>,
    has_count: bool,
) -> Result<Option<Cow<'a, [u8]>>, Reject> {
    let bound = sample.bindings.iter().filter(|b| source_is(b, BindingSourceKind::IndirectCount)).count();
    match (has_count, bound) {
        (false, 0) => Ok(None),
        (true, 1) => indirect_count_blob(sample, blobs)?
            .filter(|d| d.len() >= 4)
            .map(Some)
            .ok_or(Reject::Exclude(ExclusionReason::UnsupportedIndirectCount)),
        _ => Err(ExclusionReason::UnsupportedIndirectCount.into()),
    }
}

// Diff-only ExecuteIndirect draws: [kind, stride, max_count, has_count, direct] with kind per vesuvite-gpu draw.rs (0 draw, 1 indexed, 10 mesh).
fn check_graphics_indirect(
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'_>,
    kind_word: u32,
    min_record_bytes: u32,
) -> Result<GraphicsIndirect, Reject> {
    let bad_args = || Err(Reject::Exclude(ExclusionReason::UnsupportedIndirectArgs));
    let &[kind, stride, max_count, has_count, direct] = sample.dispatch_args.as_slice() else {
        return bad_args();
    };
    let args_blob = indirect_args_blob(sample, blobs)?;
    if kind != kind_word
        || has_count > 1
        || direct > 1
        || !valid_indirect_span_min(stride, max_count, min_record_bytes, args_blob.as_deref())
    {
        return bad_args();
    }
    let has_count = has_count == 1;
    let count_data = checked_indirect_count(sample, blobs, has_count)?;
    let effective_count = indirect_effective_count(max_count, has_count, count_data.as_deref())
        .ok_or(ExclusionReason::UnsupportedIndirectCount)?;
    Ok(GraphicsIndirect { stride, max_count, has_count, effective_count })
}

fn check_dispatch_indirect(
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'_>,
    direct_enabled: bool,
) -> Result<(), Reject> {
    let a = &sample.dispatch_args;
    let has_count_binding = sample.bindings.iter().any(|b| source_is(b, BindingSourceKind::IndirectCount));
    match a.len() {
        5 => {
            if a[0] != 2 {
                return Err(ExclusionReason::UnsupportedIndirectArgs.into());
            }
            if a[4] != 1 || a[3] != 0 || !direct_enabled {
                return Err(ExclusionReason::IndirectBudgetDependent.into());
            }
        }
        9 => {
            if a[0] != 2 || a[2] != 1 || a[3] != 0 || a[4] != 1 || !(1..=MAX_SPLIT_PARTS).contains(&a[5]) || a[6] == 0 || a[8] > 1 {
                return Err(ExclusionReason::UnsupportedIndirectArgs.into());
            }
        }
        _ => return Err(ExclusionReason::UnsupportedIndirectArgs.into()),
    }
    if has_count_binding {
        return Err(ExclusionReason::UnsupportedIndirectCount.into());
    }
    let args_blob = indirect_args_blob(sample, blobs)?;
    if !valid_indirect_span(a[1], a[2], args_blob.as_deref()) {
        return Err(ExclusionReason::UnsupportedIndirectArgs.into());
    }
    Ok(())
}

fn check_dispatch_shape(
    combo: StageCombo,
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'_>,
    direct_enabled: bool,
    mode: ReplayMode,
) -> Result<(), Reject> {
    let kind = DispatchKind::try_from(sample.dispatch_kind).map_err(|_| ExclusionReason::UnsupportedDispatchKind)?;
    let a = &sample.dispatch_args;
    let vertex = matches!(combo, StageCombo::VertexPixel | StageCombo::VertexOnly);
    let mesh = matches!(combo, StageCombo::MeshPixel | StageCombo::MeshOnly);
    let diff = mode.is_diff();
    match kind {
        DispatchKind::DrawIndirect if diff && vertex => {
            check_graphics_indirect(sample, blobs, 0, DRAW_INDIRECT_RECORD_BYTES).map(|_| ())
        }
        DispatchKind::DrawIndexedIndirect if diff && vertex => {
            check_graphics_indirect(sample, blobs, 1, DRAW_INDEXED_INDIRECT_RECORD_BYTES).map(|_| ())
        }
        DispatchKind::DispatchMeshIndirect if diff && mesh => {
            check_graphics_indirect(sample, blobs, 10, MESH_INDIRECT_RECORD_BYTES).map(|_| ())
        }
        DispatchKind::DrawIndirect | DispatchKind::DrawIndexedIndirect | DispatchKind::DispatchMeshIndirect => {
            Err(ExclusionReason::IndirectBudgetDependent.into())
        }
        DispatchKind::Dispatch if combo == StageCombo::Compute => match a.len() {
            3 => Ok(()),
            7 if a[4] > 0 && a[0] > a[4] && a[3] == a[0].div_ceil(a[4]) && a[6] <= 1 => Ok(()),
            _ => Err(ExclusionReason::UnsupportedDispatchKind.into()),
        },
        DispatchKind::DispatchIndirect if combo == StageCombo::Compute => check_dispatch_indirect(sample, blobs, direct_enabled),
        DispatchKind::Draw if vertex && a.len() == 4 => Ok(()),
        DispatchKind::DrawIndexed if vertex && a.len() == 5 => Ok(()),
        DispatchKind::DispatchMesh if mesh && a.len() == 3 => Ok(()),
        _ => Err(ExclusionReason::UnsupportedDispatchKind.into()),
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_stage1(
    case_id: CaseId,
    capture_index: usize,
    capture_tag: &str,
    ordinal: usize,
    sample: &v1::PipelineInputSample,
    resolved: &[(ShaderStageKind, Option<u64>)],
    blobs: &ValidatedPipelineInputs<'_>,
    direct_enabled: bool,
    shaders: &ShaderCatalog,
    pipelines: &PipelineCatalog,
    mode: ReplayMode,
) -> Result<Stage1Candidate, Reject> {
    // Diff defers both to Stage 2, which knows which slots the translated shaders read.
    if !mode.is_diff() {
        if sample.truncated_by_pass_cap {
            return Err(ExclusionReason::TruncatedByPassCap.into());
        }
        if !sample.unsupported_bindings.is_empty() {
            return Err(ExclusionReason::HasUnsupportedBindings.into());
        }
    }
    let roles = resolved
        .iter()
        .map(|&(k, _)| StageRole::from_proto(k))
        .collect::<Option<Vec<_>>>()
        .ok_or(ExclusionReason::UnsupportedStageCombo)?;
    let combo = StageCombo::from_roles(&roles).ok_or(ExclusionReason::UnsupportedStageCombo)?;
    check_dispatch_shape(combo, sample, blobs, direct_enabled, mode)?;
    let mut stage_hashes = Vec::with_capacity(roles.len());
    for (&role, &(_, hash)) in roles.iter().zip(resolved) {
        let hash = hash.ok_or(ExclusionReason::MissingShaderOrCatalogEntry)?;
        if shaders.get(hash).is_none() {
            return Err(ExclusionReason::MissingShaderOrCatalogEntry.into());
        }
        stage_hashes.push((role, hash));
    }
    let (graphics_state, viewport_extent) = if combo == StageCombo::Compute {
        (None, None)
    } else {
        let (state, extent) =
            resolve_graphics_state_for_sample(pipelines, &stage_hashes, sample, None, None, false, mode)?;
        (Some(state), extent)
    };
    let heap_layout = sample_heap_layout(sample, mode)
        .map_err(|_| ExclusionReason::DynamicOrDirectHeapAccess)?;
    Ok(Stage1Candidate {
        case_id,
        capture_index,
        capture_tag: capture_tag.to_owned(),
        capture_sample_ordinal: ordinal,
        pipeline_id: sample.pipeline_id,
        stage_combo: combo,
        dispatch_kind: sample.dispatch_kind,
        stage_hashes,
        quad_mask_needed: combo.roles().contains(&StageRole::Pixel) && sample.quad_bits != 0xf,
        dual_src_blend: graphics_state.as_ref().is_some_and(|g| g.dual_src_blend),
        rect_list_gs_needed: rect_list_gs_eligible(combo, sample.topology),
        graphics_state,
        viewport_extent,
        heap_layout,
    })
}

pub fn stage1_filter_captures(
    captures: &[(&str, &LoadedCapture)],
    shaders: &ShaderCatalog,
    pipelines: &PipelineCatalog,
) -> Stage1Output {
    stage1_filter_captures_for_mode(captures, shaders, pipelines, ReplayMode::Acceptance)
}

pub fn stage1_filter_captures_for_mode(
    captures: &[(&str, &LoadedCapture)],
    shaders: &ShaderCatalog,
    pipelines: &PipelineCatalog,
    mode: ReplayMode,
) -> Stage1Output {
    let tags: BTreeSet<&str> = captures.iter().map(|&(t, _)| t).collect();
    assert_eq!(tags.len(), captures.len(), "capture tags must be unique");
    let mut out = Stage1Output {
        total_samples: 0,
        candidates: Vec::new(),
        pre_excluded: BTreeMap::new(),
    };
    for (capture_index, &(tag, cap)) in captures.iter().enumerate() {
        let blobs = cap
            .validated_inputs()
            .unwrap_or_else(|e| panic!("capture {tag} failed pipeline input validation: {e}"));
        let direct_enabled = direct_indirect_enabled_in_headers(&cap.read.capture.headers);
        let mut tuple_ordinals: HashMap<Vec<(i32, u64)>, usize> = HashMap::new();
        for (ordinal, sample) in cap.read.capture.pipeline_inputs.iter().enumerate() {
            out.total_samples += 1;
            let resolved: Vec<(ShaderStageKind, Option<u64>)> = sample
                .stages
                .iter()
                .map(|st| {
                    (
                        ShaderStageKind::try_from(st.stage).unwrap_or(ShaderStageKind::Unspecified),
                        cap.read.strings.resolve(st.shader_hash_id).and_then(parse_shader_hash),
                    )
                })
                .collect();
            let id_stages: Vec<(ShaderStageKind, u64)> = resolved.iter().map(|&(k, h)| (k, h.unwrap_or(0))).collect();
            let counter = tuple_ordinals
                .entry(id_stages.iter().map(|&(k, h)| (k as i32, h)).collect())
                .or_insert(0);
            let case_id = CaseId::new(tag, &id_stages, *counter);
            *counter += 1;
            match classify_stage1(
                case_id.clone(),
                capture_index,
                tag,
                ordinal,
                sample,
                &resolved,
                &blobs,
                direct_enabled,
                shaders,
                pipelines,
                mode,
            ) {
                Ok(c) => out.candidates.push(c),
                Err(Reject::Exclude(reason)) => {
                    out.pre_excluded.insert(case_id, reason);
                }
                Err(Reject::Fatal(msg)) => {
                    panic!("capture {tag} case {case_id}: {msg}");
                }
            }
        }
    }
    out
}

fn has_nonempty_blob(b: &v1::BoundResourceInput, blobs: &ValidatedPipelineInputs<'_>) -> bool {
    b.byte_len > 0
        && !b.blob_sha256.is_empty()
        && blobs.blob_len(&b.blob_sha256) == Some(b.byte_len)
}

fn stage_bindings(sample: &v1::PipelineInputSample, role: StageRole) -> impl Iterator<Item = &v1::BoundResourceInput> {
    sample.bindings.iter().filter(move |b| b.stage == role_proto(role) as i32)
}

const fn root_desc_source(kind: RootDescKind) -> BindingSourceKind {
    match kind {
        RootDescKind::Cbv => BindingSourceKind::RootCbv,
        RootDescKind::Srv => BindingSourceKind::RootSrv,
        RootDescKind::Uav => BindingSourceKind::RootUav,
    }
}

fn warn_diff_once(shader_hash: u64, tag: &str, msg: &str) {
    static SEEN: std::sync::OnceLock<std::sync::Mutex<BTreeSet<(u64, String)>>> = std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(|| std::sync::Mutex::new(BTreeSet::new()));
    let mut guard = seen.lock().unwrap_or_else(|e| e.into_inner());
    if guard.insert((shader_hash, tag.to_owned())) {
        eprintln!("WARN [veprof_replay/diff] shader={shader_hash:016x} {tag}: {msg}");
    }
}

#[allow(dead_code)]
pub fn check_binding_coverage(
    role: StageRole,
    r: &TranslatedStageRequirements,
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'_>,
) -> Result<(), ExclusionReason> {
    check_binding_coverage_for_mode(role, r, sample, blobs, ReplayMode::Acceptance)
}

pub fn check_binding_coverage_for_mode(
    role: StageRole,
    r: &TranslatedStageRequirements,
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'_>,
    mode: ReplayMode,
) -> Result<(), ExclusionReason> {
    check_binding_coverage_for_mode_with_strings(role, r, sample, blobs, None, mode)
}

pub fn table_slot_allows_null_substitution(
    sample: &v1::PipelineInputSample,
    role: StageRole,
    root_slot: u8,
    table_slot: u32,
    mode: ReplayMode,
    strings: Option<&vesuvite_perf_format::StringTable>,
) -> bool {
    if !mode.is_diff() || sample.truncated_by_pass_cap {
        return false;
    }
    let stage_proto = role_proto(role) as i32;
    // A capture of a draw on records names what the title left empty, so any other missing entry is a gap.
    if let Some(records) = &sample.records {
        return super::records::recorded::is_named_empty(records, role, root_slot, table_slot);
    }
    !sample.unsupported_bindings.iter().any(|u| {
        !is_known_null_table_unsupported(u, strings)
            && match BindingSourceKind::try_from(u.source) {
                Ok(BindingSourceKind::Unspecified) | Err(_) => true,
                Ok(
                    BindingSourceKind::TableCbv
                    | BindingSourceKind::TableSrv
                    | BindingSourceKind::TableUav
                    | BindingSourceKind::TableUavCounter,
                ) => {
                    (u.stage == stage_proto || u.stage == ShaderStageKind::Unspecified as i32)
                        && u.root_slot == u32::from(root_slot)
                        && u.table_slot_offset == table_slot
                }
                Ok(_) => false,
            }
    })
}

pub fn check_binding_coverage_for_mode_with_strings(
    role: StageRole,
    r: &TranslatedStageRequirements,
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'_>,
    strings: Option<&vesuvite_perf_format::StringTable>,
    mode: ReplayMode,
) -> Result<(), ExclusionReason> {
    let covered = |matches: Vec<&v1::BoundResourceInput>| !matches.is_empty() && matches.iter().all(|b| has_nonempty_blob(b, blobs));
    for rb in &r.root_bindings {
        let source = root_desc_source(rb.kind);
        let matches = stage_bindings(sample, role)
            .filter(|b| source_is(b, source) && b.root_slot == u32::from(rb.slot))
            .collect();
        if !covered(matches) {
            return Err(ExclusionReason::MissingRequiredBinding);
        }
    }
    let table_slots: BTreeSet<(u8, u32)> = if mode.is_diff() {
        r.required_table_slots.union(&r.diff_heap_compat.multi_table_slots).copied().collect()
    } else {
        r.required_table_slots.clone()
    };
    for (slot, k) in table_slots {
        let matches: Vec<&v1::BoundResourceInput> = stage_bindings(sample, role)
            .filter(|b| {
                matches!(source_of(b), BindingSourceKind::TableCbv | BindingSourceKind::TableSrv | BindingSourceKind::TableUav)
                    && b.root_slot == u32::from(slot)
                    && b.table_slot_offset == k
            })
            .collect();
        if matches.is_empty() {
            if table_slot_allows_null_substitution(sample, role, slot, k, mode, strings) {
                warn_diff_once(
                    r.shader_hash,
                    &format!("null_table_slot_{slot}_{k}"),
                    &format!(
                        "uncaptured required table slot ({slot}, {k}) with no blocking unsupported entry and not truncated; substituting null descriptor (REPLAY_TITLE_NULL={REPLAY_TITLE_NULL})"
                    ),
                );
                continue;
            }
            return Err(ExclusionReason::MissingRequiredBinding);
        }
        if !matches.iter().all(|b| has_nonempty_blob(b, blobs)) {
            return Err(ExclusionReason::MissingRequiredBinding);
        }
    }
    Ok(())
}

pub fn check_replay_buffer_blobs(
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'_>,
) -> Result<(), ExclusionReason> {
    let mut seen: BTreeMap<BufferBindingKey, (bool, u64, u64, u64, u32, &[u8])> = BTreeMap::new();
    for b in sample.bindings.iter().filter(|b| is_buffer(b)) {
        let key = buffer_binding_key(b);
        let sig = (
            b.writable_uav,
            b.title_gpu_va,
            b.byte_offset,
            b.byte_len,
            b.dxgi_format,
            b.blob_sha256.as_slice(),
        );
        if let Some(prev) = seen.insert(key, sig) {
            if source_is(b, BindingSourceKind::ResourceHeap)
                && prev.1 == sig.1
                && prev.2 == sig.2
                && prev.3 == sig.3
                && prev.4 == sig.4
                && prev.5 == sig.5
            {
                if let Some(entry) = seen.get_mut(&key) {
                    entry.0 |= prev.0;
                }
            } else {
                return Err(if prev.0 || b.writable_uav {
                    ExclusionReason::WritableResourceAliasing
                } else {
                    ExclusionReason::MissingRequiredBinding
                });
            }
        }
        if !has_nonempty_blob(b, blobs) {
            return Err(ExclusionReason::MissingRequiredBinding);
        }
    }
    Ok(())
}

type BufferBindingKey = (i32, i32, u32, u32);

fn buffer_binding_key(b: &v1::BoundResourceInput) -> BufferBindingKey {
    (b.stage, b.source, b.root_slot, b.table_slot_offset)
}

fn check_binding_kinds(bindings: &[v1::BoundResourceInput]) -> Result<(), ExclusionReason> {
    if bindings.iter().any(|b| {
        let src = source_of(b);
        match src {
            BindingSourceKind::TableUavCounter | BindingSourceKind::Unspecified => true,
            BindingSourceKind::TableSampler | BindingSourceKind::SamplerHeap => !valid_sampler_binding(b, src),
            BindingSourceKind::ResourceHeap => b.root_slot != 0 || !(is_buffer(b) || is_texture(b) || is_sampler(b)),
            _ => !(is_buffer(b) || is_texture(b)),
        }
    }) {
        return Err(ExclusionReason::UnsupportedBindingKind);
    }
    Ok(())
}

fn valid_sampler_binding(b: &v1::BoundResourceInput, src: BindingSourceKind) -> bool {
    is_sampler(b)
        && matches!(b.sampler_words.len(), 4 | 13)
        && b.table_slot_offset < REPLAY_SAMPLER_HEAP_LEN
        && (src != BindingSourceKind::SamplerHeap || b.root_slot == 0)
}

pub fn sample_has_sampler_heap(sample: &v1::PipelineInputSample) -> bool {
    sample
        .bindings
        .iter()
        .any(|b| source_is(b, BindingSourceKind::SamplerHeap) && valid_sampler_binding(b, BindingSourceKind::SamplerHeap))
}

fn stage_uses_dynamic_samplers(r: &TranslatedStageRequirements) -> bool {
    r.uses_dynamic_sampler_heap
        || !r.required_sampler_table_slots.is_empty()
        || !r.sampler_heap_const_slots.is_empty()
        || r.sampler_heap_dynamic
}

fn stage_needs_sampler_heap_snapshot(r: &TranslatedStageRequirements) -> bool {
    r.sampler_heap_dynamic
        || (r.uses_dynamic_sampler_heap
            && r.required_sampler_table_slots.is_empty()
            && r.sampler_heap_const_slots.is_empty())
}

pub fn check_sampler_coverage(
    role: StageRole,
    r: &TranslatedStageRequirements,
    sample: &v1::PipelineInputSample,
) -> Result<(), ExclusionReason> {
    if !stage_uses_dynamic_samplers(r) {
        return Ok(());
    }
    for &(slot, k) in &r.required_sampler_table_slots {
        let covered = stage_bindings(sample, role).any(|b| {
            source_is(b, BindingSourceKind::TableSampler)
                && b.root_slot == u32::from(slot)
                && b.table_slot_offset == k
                && valid_sampler_binding(b, BindingSourceKind::TableSampler)
        });
        if !covered {
            return Err(ExclusionReason::UnsupportedDynamicSampler);
        }
    }
    for &entry in &r.sampler_heap_const_slots {
        let covered = sample.bindings.iter().any(|b| {
            source_is(b, BindingSourceKind::SamplerHeap)
                && b.table_slot_offset == entry
                && valid_sampler_binding(b, BindingSourceKind::SamplerHeap)
        });
        if !covered {
            return Err(ExclusionReason::UnsupportedDynamicSampler);
        }
    }
    if stage_needs_sampler_heap_snapshot(r) && !sample_has_sampler_heap(sample) {
        return Err(ExclusionReason::UnsupportedDynamicSampler);
    }
    Ok(())
}

pub fn slot_allowed_for_heap(
    binding: u32,
    slot: ProvenSlot,
    r: &TranslatedStageRequirements,
    mode: ReplayMode,
    layout: ReplayHeapLayout,
    has_clean_resource_heap: bool,
) -> Result<(), ExclusionReason> {
    slot_allowed_for_heap_and_samplers(binding, slot, r, mode, layout, has_clean_resource_heap, false)
}

pub fn slot_allowed_for_heap_and_samplers(
    binding: u32,
    slot: ProvenSlot,
    r: &TranslatedStageRequirements,
    mode: ReplayMode,
    layout: ReplayHeapLayout,
    has_clean_resource_heap: bool,
    samplers_covered: bool,
) -> Result<(), ExclusionReason> {
    if binding == BIND_SAMPLER_HEAP && mode.is_diff() && samplers_covered {
        return match slot {
            ProvenSlot::ExactConst(c)
                if c == REPLAY_NULL_SLOT
                    || (c < REPLAY_SAMPLER_HEAP_LEN
                        && (r.sampler_heap_const_slots.contains(&c) || stage_needs_sampler_heap_snapshot(r))) =>
            {
                Ok(())
            }
            ProvenSlot::BoundedRange { max, .. }
                if max < REPLAY_SAMPLER_HEAP_LEN && stage_needs_sampler_heap_snapshot(r) =>
            {
                Ok(())
            }
            ProvenSlot::Table { root_slot, table_slot }
                if r.required_sampler_table_slots.contains(&(root_slot, table_slot)) =>
            {
                Ok(())
            }
            ProvenSlot::DynamicOrUnknown if stage_needs_sampler_heap_snapshot(r) => Ok(()),
            // A constant heap index has no slot form of its own, but without a run-time one every sampler the stage can pick is
            // listed, and `check_sampler_coverage` found each of them captured.
            ProvenSlot::DynamicOrUnknown if !r.sampler_heap_dynamic && !r.sampler_heap_const_slots.is_empty() => Ok(()),
            ProvenSlot::Table { .. } => Err(ExclusionReason::MissingRequiredBinding),
            ProvenSlot::ExactConst(_) | ProvenSlot::BoundedRange { .. } | ProvenSlot::DynamicOrUnknown => {
                Err(ExclusionReason::DynamicOrDirectHeapAccess)
            }
        };
    }
    match slot {
        ProvenSlot::ExactConst(c) if c == REPLAY_NULL_SLOT || c == layout.title_limit || c == layout.view_null => Ok(()),
        ProvenSlot::ExactConst(c) if c == layout.loop_report_slot() && binding == BIND_STORAGE_BUFFER => Ok(()),
        ProvenSlot::ExactConst(c) if has_clean_resource_heap && c < layout.title_limit => Ok(()),
        ProvenSlot::BoundedRange { max, .. } if has_clean_resource_heap && max < layout.title_limit => Ok(()),
        ProvenSlot::Table { root_slot, table_slot } => {
            if table_binding_is_required_for_mode(r, root_slot, table_slot, mode) {
                Ok(())
            } else {
                Err(ExclusionReason::MissingRequiredBinding)
            }
        }
        ProvenSlot::DynamicOrUnknown
            if (has_clean_resource_heap && binding != BIND_SAMPLER_HEAP && binding != BIND_TLAS)
                || (mode.is_diff()
                    && r.diff_heap_compat.diff_only_allowed
                    && r.diff_heap_compat.allowed_diff_dynamic_bindings.contains(&binding)) =>
        {
            Ok(())
        }
        ProvenSlot::ExactConst(_) | ProvenSlot::BoundedRange { .. } | ProvenSlot::DynamicOrUnknown => {
            Err(ExclusionReason::DynamicOrDirectHeapAccess)
        }
    }
}

pub fn check_proven_slots(r: &TranslatedStageRequirements) -> Result<(), ExclusionReason> {
    check_proven_slots_for_heap(r, ReplayMode::Acceptance, ReplayHeapLayout::default(), false)
}

pub fn check_proven_slots_for_mode(r: &TranslatedStageRequirements, mode: ReplayMode) -> Result<(), ExclusionReason> {
    check_proven_slots_for_heap(r, mode, ReplayHeapLayout::default(), false)
}

pub fn check_proven_slots_for_heap(
    r: &TranslatedStageRequirements,
    mode: ReplayMode,
    layout: ReplayHeapLayout,
    has_clean_resource_heap: bool,
) -> Result<(), ExclusionReason> {
    check_proven_slots_for_heap_and_samplers(r, mode, layout, has_clean_resource_heap, false)
}

pub fn check_proven_slots_for_heap_and_samplers(
    r: &TranslatedStageRequirements,
    mode: ReplayMode,
    layout: ReplayHeapLayout,
    has_clean_resource_heap: bool,
    samplers_covered: bool,
) -> Result<(), ExclusionReason> {
    for &(binding, slot) in &r.proven_set0_slots {
        slot_allowed_for_heap_and_samplers(binding, slot, r, mode, layout, has_clean_resource_heap, samplers_covered)?;
    }
    Ok(())
}

#[allow(dead_code)]
pub fn check_shader_features(r: &TranslatedStageRequirements) -> Result<(), ExclusionReason> {
    check_shader_features_for_heap(r, ReplayMode::Acceptance, false)
}

pub fn check_shader_features_for_mode(r: &TranslatedStageRequirements, mode: ReplayMode) -> Result<(), ExclusionReason> {
    check_shader_features_for_heap(r, mode, false)
}

pub fn check_shader_features_for_heap(
    r: &TranslatedStageRequirements,
    mode: ReplayMode,
    has_clean_resource_heap: bool,
) -> Result<(), ExclusionReason> {
    check_shader_features_for_sample(r.stage, r, None, mode, has_clean_resource_heap)
}

pub fn check_shader_features_for_sample(
    role: StageRole,
    r: &TranslatedStageRequirements,
    sample: Option<&v1::PipelineInputSample>,
    mode: ReplayMode,
    has_clean_resource_heap: bool,
) -> Result<(), ExclusionReason> {
    if r.dynamic_heap_unsafe {
        if has_clean_resource_heap {
            // Live ResourceDescriptorHeap slots are captured and mapped directly at table_slot_offset.
        } else if mode.is_diff() && r.diff_heap_compat.diff_only_allowed {
            // An empty view there would replay another draw: every ped workgroup then shows meshlet 0.
            let read_nothing = sample.is_none_or(|s| s.touched_heap_slots == Some(0));
            if r.diff_heap_compat.null_clamped_heap_reads > 0 && !read_nothing {
                return Err(ExclusionReason::UnrecordedHeapRead);
            }
            if r.diff_heap_compat.null_clamped_heap_reads > 0 || r.diff_heap_compat.multi_table_selects > 0 {
                warn_diff_once(
                    r.shader_hash,
                    "diff_heap_compat",
                    &format!(
                        "admitted in Diff mode only: null_clamped_heap_reads={} (clamped to REPLAY_TITLE_NULL={REPLAY_TITLE_NULL}), multi_table_selects={} (slots={:?})",
                        r.diff_heap_compat.null_clamped_heap_reads,
                        r.diff_heap_compat.multi_table_selects,
                        r.diff_heap_compat.multi_table_slots,
                    ),
                );
            }
        } else {
            return Err(ExclusionReason::DynamicOrDirectHeapAccess);
        }
    }
    if mode.is_diff() {
        if let Some(sample) = sample {
            check_sampler_coverage(role, r, sample)?;
        } else if stage_uses_dynamic_samplers(r) {
            return Err(ExclusionReason::UnsupportedDynamicSampler);
        }
    } else if stage_uses_dynamic_samplers(r) {
        return Err(ExclusionReason::UnsupportedDynamicSampler);
    }
    if r.uses_rtas || r.uses_global_memory_or_pool {
        warn_diff_once(
            r.shader_hash,
            "unsupported_shader_feature",
            &format!(
                "uses_rtas={} uses_global_memory_or_pool={}",
                r.uses_rtas, r.uses_global_memory_or_pool
            ),
        );
        return Err(ExclusionReason::UnsupportedShaderFeature);
    }
    Ok(())
}

pub fn check_user_data(
    role: StageRole,
    r: &TranslatedStageRequirements,
    sample: &v1::PipelineInputSample,
) -> Result<(), ExclusionReason> {
    check_user_data_for_mode(role, r, sample, ReplayMode::Acceptance)
}

pub fn check_user_data_for_mode(
    role: StageRole,
    r: &TranslatedStageRequirements,
    sample: &v1::PipelineInputSample,
    mode: ReplayMode,
) -> Result<(), ExclusionReason> {
    let mismatch = ExclusionReason::UserDataProvenanceMismatch;
    let mut snapshots = sample.stages.iter().filter(|s| s.stage == role_proto(role) as i32);
    let (Some(snapshot), None) = (snapshots.next(), snapshots.next()) else {
        return Err(mismatch);
    };
    let snapshot = super::records::recorded::stage_words(role, r, sample, snapshot).map_err(|why| {
        warn_diff_once(r.shader_hash, "words_of_a_draw_on_records", &why);
        mismatch
    })?;
    let len = snapshot.user_data.len();
    let inline_cap = (if role == StageRole::Compute { INLINE_USER_DATA_CS } else { INLINE_USER_DATA_GFX }) as usize;
    // The words of a list bind are as many as the lists' module asked for, which one for records does not know.
    let of_a_list_bind = r.push_plan.is_some() && sample.records.is_none();
    if !of_a_list_bind && len != r.user_data_dwords as usize || snapshot.inline_dwords as usize != len.min(inline_cap) {
        return Err(mismatch);
    }
    let mut listed = BTreeSet::new();
    for u in &r.user_data {
        let idx = u.index as usize;
        let from_the_title = matches!(u.root, RootType::Constants);
        if idx >= len && (!of_a_list_bind || from_the_title) {
            return Err(mismatch);
        }
        listed.insert(idx);
        let layout_tag = match u.root {
            RootType::Constants => Some(NATIVE_LAYOUT_CONSTANTS),
            RootType::Table => Some(NATIVE_LAYOUT_TABLE),
            // The heap's base as the layer passes it: 0, since the replay keeps every slot number. Each slot the draw touched must be captured.
            RootType::ResourceHeap => {
                let lost = |u: &v1::UnsupportedBinding| u.source == BindingSourceKind::ResourceHeap as i32;
                if !(mode.is_diff() && sample_has_resource_heap(sample)) || sample.unsupported_bindings.iter().any(lost) {
                    return Err(ExclusionReason::DynamicOrDirectHeapAccess);
                }
                if !of_a_list_bind && snapshot.user_data[idx] != 0 {
                    return Err(mismatch);
                }
                None
            }
            RootType::SamplerHeap => {
                if !(mode.is_diff() && sample_has_sampler_heap(sample)) {
                    return Err(ExclusionReason::UnsupportedDynamicSampler);
                }
                None
            }
            RootType::Descriptor | RootType::ImmediateSampler => return Err(ExclusionReason::UnsupportedShaderFeature),
            RootType::Other(USER_VIEW_BIAS) => return Err(mismatch),
            RootType::Other(USER_QUAD_MASK) if role == StageRole::Pixel && sample.quad_bits <= 0xf => None,
            RootType::Other(USER_GROUP_BASE) if role == StageRole::Compute => None,
            RootType::Other(USER_QUAD_MASK | USER_GROUP_BASE) => return Err(mismatch),
            RootType::Other(k) if mode.is_diff() && (k == USER_VIEW_ADDRESS || k == USER_VIEW_ADDRESS + 1) && u.dword.is_multiple_of(8) => {
                warn_diff_once(
                    r.shader_hash,
                    "user_view_address",
                    &format!("admitted USER_VIEW_ADDRESS{}(slot={}, dword={}) in Diff mode only; patched with replay buffer VA", if k == USER_VIEW_ADDRESS + 1 { "_HI" } else { "" }, u.slot, u.dword),
                );
                None
            }
            RootType::Other(_) => return Err(ExclusionReason::UnsupportedShaderFeature),
        };
        if let Some(tag) = layout_tag
            && r.native_layout_indices.get(&(tag, u.slot, u.dword)) != Some(&u.index)
        {
            return Err(mismatch);
        }
    }
    for (i, &word) in snapshot.user_data.iter().enumerate() {
        // Behind the console's words lie those the layer added for its lists.
        if listed.contains(&i) || word == 0 || of_a_list_bind && i >= r.host_word_base as usize {
            continue;
        }
        if mode.is_diff() && r.unused_native_layout_dwords.contains(&(i as u32)) {
            warn_diff_once(
                r.shader_hash,
                &format!("unused_native_layout_dword_{i}"),
                &format!(
                    "unlisted nonzero user_data[{i}]={word:#x} is a proven-unused FSSM native.layout dword; admitted in Diff mode only"
                ),
            );
            continue;
        }
        return Err(mismatch);
    }
    Ok(())
}

type ImageGroupKey = (i32, i32, u32, u32);

fn image_group_key(b: &v1::BoundResourceInput) -> ImageGroupKey {
    (b.stage, b.source, b.root_slot, b.table_slot_offset)
}

pub fn check_writable_aliasing(bindings: &[v1::BoundResourceInput]) -> Result<(), ExclusionReason> {
    check_writable_aliasing_for_mode(bindings, ReplayMode::Acceptance)
}

pub fn check_writable_aliasing_for_mode(
    bindings: &[v1::BoundResourceInput],
    mode: ReplayMode,
) -> Result<(), ExclusionReason> {
    if mode.is_diff() {
        check_writable_aliasing_by_footprint(bindings, &v1::PipelineInputSample::default(), None, &BTreeSet::new(), true, mode)
    } else {
        check_writable_aliasing_strict(bindings)
    }
}

// Gate footprint VA aliasing on post-W13 captures (pso_state_hash != 0) where every texture records its real GPU VA.
pub fn check_writable_aliasing_for_sample(
    bindings: &[v1::BoundResourceInput],
    sample: &v1::PipelineInputSample,
    mode: ReplayMode,
) -> Result<(), ExclusionReason> {
    check_writable_aliasing_for_sample_with_blobs(bindings, sample, None, mode)
}

/// `check_writable_aliasing_for_sample_with_blobs` for work whose shaders are translated, which tells the images they only store to, and whose state is known: a depth target it does not write (`depth_written`) is only read, and has an image of its own here.
pub fn check_writable_aliasing_for_translated(
    bindings: &[v1::BoundResourceInput],
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'_>,
    stored_only: &BTreeSet<stored_only::Slot>,
    depth_written: bool,
    mode: ReplayMode,
) -> Result<(), ExclusionReason> {
    if sample_carries_pass_state(sample, mode) {
        check_writable_aliasing_by_footprint(bindings, sample, Some(blobs), stored_only, depth_written, mode)
    } else {
        check_writable_aliasing_strict(bindings)
    }
}

pub fn check_writable_aliasing_for_sample_with_blobs(
    bindings: &[v1::BoundResourceInput],
    sample: &v1::PipelineInputSample,
    blobs: Option<&ValidatedPipelineInputs<'_>>,
    mode: ReplayMode,
) -> Result<(), ExclusionReason> {
    if sample_carries_pass_state(sample, mode) {
        check_writable_aliasing_by_footprint(bindings, sample, blobs, &BTreeSet::new(), true, mode)
    } else {
        check_writable_aliasing_strict(bindings)
    }
}

fn check_writable_aliasing_strict(bindings: &[v1::BoundResourceInput]) -> Result<(), ExclusionReason> {
    let mut image_groups: BTreeMap<ImageGroupKey, bool> = BTreeMap::new();
    for b in bindings.iter().filter(|b| is_texture(b)) {
        let writable = match source_of(b) {
            BindingSourceKind::RenderTarget | BindingSourceKind::DepthTarget | BindingSourceKind::TableUav => true,
            BindingSourceKind::ResourceHeap => b.writable_uav,
            _ => false,
        };
        *image_groups.entry(image_group_key(b)).or_insert(false) |= writable;
    }
    if image_groups.values().any(|&w| w) && image_groups.len() > 1 {
        return Err(ExclusionReason::WritableResourceAliasing);
    }
    let buffers: Vec<&v1::BoundResourceInput> = bindings.iter().filter(|b| is_buffer(b)).collect();
    let writable_buffer = |b: &v1::BoundResourceInput| {
        b.writable_uav
            && matches!(
                source_of(b),
                BindingSourceKind::RootUav | BindingSourceKind::TableUav | BindingSourceKind::ResourceHeap
            )
    };
    if !buffers.iter().any(|b| writable_buffer(b)) {
        return Ok(());
    }
    if buffers.iter().any(|b| b.title_gpu_va == 0) {
        return Err(ExclusionReason::WritableResourceAliasing);
    }
    let interval = |b: &v1::BoundResourceInput| (b.title_gpu_va, b.title_gpu_va.saturating_add(b.byte_len));
    for (i, w) in buffers.iter().enumerate().filter(|(_, b)| writable_buffer(b)) {
        let (ws, we) = interval(w);
        for (j, o) in buffers.iter().enumerate() {
            let (os, oe) = interval(o);
            if i != j && ws < oe && os < we {
                return Err(ExclusionReason::WritableResourceAliasing);
            }
        }
    }
    Ok(())
}

pub(crate) type SubresourceRect = (std::ops::Range<u32>, std::ops::Range<u32>, u8);

pub(crate) const PLANE_DEPTH: u8 = 0b01;
pub(crate) const PLANE_STENCIL: u8 = 0b10;
const PLANE_UNKNOWN: u8 = 0xff;

fn texture_plane_mask(source: BindingSourceKind, dxgi_format: u32) -> u8 {
    if source == BindingSourceKind::DepthTarget {
        return match depth_family(dxgi_format) {
            Some(DepthFamily::D32S8 | DepthFamily::D24S8) => PLANE_DEPTH | PLANE_STENCIL,
            Some(DepthFamily::D32 | DepthFamily::D16) => PLANE_DEPTH,
            None => PLANE_UNKNOWN,
        };
    }
    match pc_format(dxgi_format) {
        19 | 20 | 44 | 45 => PLANE_DEPTH | PLANE_STENCIL,
        21 | 40 | 46 | 55 => PLANE_DEPTH,
        22 | 47 => PLANE_STENCIL,
        _ if image_block(dxgi_format, false, ReplayMode::Diff).is_some() => PLANE_DEPTH,
        _ => PLANE_UNKNOWN,
    }
}

pub(crate) fn texture_subresource_rect(b: &v1::BoundResourceInput) -> SubresourceRect {
    let source = source_of(b);
    let (mips, layers) = match source {
        BindingSourceKind::RenderTarget | BindingSourceKind::DepthTarget => {
            (b.view_mip_count.max(1), b.view_layer_count.max(1))
        }
        BindingSourceKind::TableSrv | BindingSourceKind::TableUav | BindingSourceKind::ResourceHeap => (1, 1),
        _ => return (0..u32::MAX, 0..u32::MAX, PLANE_UNKNOWN),
    };
    let plane_fmt = if b.view_dxgi_format != 0 { b.view_dxgi_format } else { b.dxgi_format };
    (
        b.mip_level..b.mip_level.saturating_add(mips),
        b.array_slice..b.array_slice.saturating_add(layers),
        texture_plane_mask(source, plane_fmt),
    )
}

fn ranges_overlap(a: &std::ops::Range<u32>, b: &std::ops::Range<u32>) -> bool {
    a.start < b.end && b.start < a.end
}

pub(crate) fn rect_overlaps(a: &SubresourceRect, b: &SubresourceRect) -> bool {
    ranges_overlap(&a.0, &b.0) && ranges_overlap(&a.1, &b.1) && (a.2 & b.2) != 0
}

fn rects_overlap(a: &[SubresourceRect], b: &[SubresourceRect]) -> bool {
    a.iter().any(|ra| b.iter().any(|rb| rect_overlaps(ra, rb)))
}

fn texture_bytes_per_texel(dxgi_format: u32) -> u64 {
    if let Some(block) = image_block(dxgi_format, false, ReplayMode::Diff) {
        return if block.dim == 4 {
            u64::from(block.bytes).div_ceil(16)
        } else {
            u64::from(block.bytes)
        };
    }
    match depth_family(dxgi_format) {
        Some(DepthFamily::D32S8) => 8,
        Some(DepthFamily::D32 | DepthFamily::D24S8) => 4,
        Some(DepthFamily::D16) => 2,
        None => 16,
    }
}

fn texture_group_span_with_mips(subs: &[&v1::BoundResourceInput], force_view_mips: bool) -> u64 {
    let captured = subs.iter().fold(0u64, |acc, b| acc.saturating_add(b.byte_len));
    let (mut base_w, mut base_h, mut layers, mut texel, mut max_mip_end) = (1u64, 1u64, 1u64, 1u64, 1u32);
    for b in subs {
        let attachment = matches!(source_of(b), BindingSourceKind::RenderTarget | BindingSourceKind::DepthTarget);
        let shift = if attachment { 0 } else { b.mip_level.min(31) };
        let base = |v: u32| (u64::from(v.max(1)) << shift) | ((1u64 << shift) - 1);
        base_w = base_w.max(base(b.width));
        base_h = base_h.max(base(b.height));
        let (mips, slices, _) = texture_subresource_rect(b);
        if mips.end < u32::MAX {
            max_mip_end = max_mip_end.max(mips.end);
        }
        layers = layers.max(u64::from(b.depth_or_layers.max(1)));
        if slices.end < u32::MAX {
            layers = layers.max(u64::from(slices.end));
        }
        texel = texel.max(texture_bytes_per_texel(b.dxgi_format));
    }
    let has_metadata_only = subs.iter().any(|b| {
        b.byte_len == 0 || matches!(source_of(b), BindingSourceKind::RenderTarget | BindingSourceKind::DepthTarget)
    });
    let mip_limit = if force_view_mips {
        max_mip_end.min(64)
    } else if has_metadata_only {
        if !subs.is_empty() && subs.iter().all(|b| b.resource_mip_levels > 0) {
            subs.iter().map(|b| b.resource_mip_levels).max().unwrap_or(1).min(64)
        } else {
            64
        }
    } else {
        max_mip_end.min(64)
    };
    let mut chain = 0u64;
    for m in 0..mip_limit {
        let (w, h) = ((base_w >> m).max(1), (base_h >> m).max(1));
        chain = chain.saturating_add(w.saturating_mul(h));
        if w == 1 && h == 1 {
            break;
        }
    }
    captured.max(chain.saturating_mul(layers).saturating_mul(texel)).max(1)
}

// Upper bound on the resource's bytes from its VA: the larger of the captured bytes and a full mip chain over every layer seen.
pub(crate) fn texture_group_span(subs: &[&v1::BoundResourceInput]) -> u64 {
    texture_group_span_with_mips(subs, false)
}

struct TextureFootprint<'a> {
    va: u64,
    end: u64,
    view_span: u64,
    is_attachment: bool,
    has_resource_mips: bool,
    writable: bool,
    /// A table UAV no stage reads.
    stored_only: bool,
    rects: Vec<SubresourceRect>,
    subs: Vec<&'a v1::BoundResourceInput>,
}

fn intervals_overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SharedImageFormatClass {
    ColorUncompressedBytes(u32),
    ColorBlockCompressedFamily(u32),
    DepthExact(vk::Format),
    D24UnormToF32,
}

fn bc_format_family(format: u32) -> Option<u32> {
    match pc_format(format) {
        70..=72 => Some(70),
        73..=75 => Some(73),
        76..=78 => Some(76),
        79..=81 => Some(79),
        82..=84 => Some(82),
        94..=96 => Some(94),
        97..=99 => Some(97),
        _ => None,
    }
}

fn shared_image_format_class(b: &v1::BoundResourceInput) -> Option<SharedImageFormatClass> {
    let source = source_of(b);
    match source {
        BindingSourceKind::RenderTarget => {
            let eff = if b.view_dxgi_format != 0 { b.view_dxgi_format } else { b.dxgi_format };
            if is_dsv_format(eff) {
                return None;
            }
            let blk = image_block(eff, false, ReplayMode::Diff)?;
            (blk.dim == 1).then_some(SharedImageFormatClass::ColorUncompressedBytes(blk.bytes))
        }
        BindingSourceKind::DepthTarget => {
            let eff = if b.view_dxgi_format != 0 { b.view_dxgi_format } else { b.dxgi_format };
            let vk_fmt = dxgi_to_vk_format(DxgiFormat(pc_format(eff)), true);
            (vk_fmt != vk::Format::UNDEFINED && depth_family(eff).is_some())
                .then_some(SharedImageFormatClass::DepthExact(vk_fmt))
        }
        _ => {
            let storage = if source == BindingSourceKind::ResourceHeap {
                b.writable_uav
            } else {
                source == BindingSourceKind::TableUav
            };
            if is_d24_depth_plane_view(b.dxgi_format, b.view_dxgi_format) {
                return (!storage).then_some(SharedImageFormatClass::D24UnormToF32);
            }
            let fmt = replay_texture_format(b, storage, ReplayMode::Diff)?;
            let vk_fmt = dxgi_to_vk_format(DxgiFormat(pc_format(fmt.dxgi)), false);
            if vk_fmt == vk::Format::UNDEFINED {
                return None;
            }
            if is_dsv_format(fmt.dxgi) {
                return Some(SharedImageFormatClass::DepthExact(vk_fmt));
            }
            let blk = image_block(fmt.layout, storage, ReplayMode::Diff)?;
            if blk.dim == 1 {
                Some(SharedImageFormatClass::ColorUncompressedBytes(blk.bytes))
            } else {
                bc_format_family(fmt.dxgi).map(SharedImageFormatClass::ColorBlockCompressedFamily)
            }
        }
    }
}

fn ensure_cached_blob<'s, 'b>(
    sha: &'s [u8],
    blobs: &ValidatedPipelineInputs<'b>,
    cache: &mut HashMap<&'s [u8], Cow<'b, [u8]>>,
) -> Result<(), ExclusionReason> {
    if !cache.contains_key(sha) {
        let Ok(Some(bytes)) = blobs.read_blob(sha) else {
            return Err(ExclusionReason::WritableResourceAliasing);
        };
        cache.insert(sha, bytes);
    }
    Ok(())
}

/// Views at one address as the groups that share an image: all of them, or one a format class where the shaders only store to them.
fn one_image_each<'t, 'a>(cluster: Vec<&'t TextureFootprint<'a>>) -> Vec<Vec<&'t TextureFootprint<'a>>> {
    if !cluster.iter().all(|t| t.stored_only) {
        return vec![cluster];
    }
    let mut groups: Vec<(Option<SharedImageFormatClass>, Vec<&TextureFootprint<'_>>)> = Vec::new();
    for t in cluster {
        let class = shared_image_format_class(t.subs[0]);
        match groups.iter_mut().find(|g| g.0 == class) {
            Some(group) => group.1.push(t),
            None => groups.push((class, vec![t])),
        }
    }
    groups.into_iter().map(|g| g.1).collect()
}

fn check_shared_image_cluster(
    cluster: &[&TextureFootprint<'_>],
    blobs: Option<&ValidatedPipelineInputs<'_>>,
) -> Result<(), ExclusionReason> {
    let alias = Err(ExclusionReason::WritableResourceAliasing);
    let mut all_subs: Vec<&v1::BoundResourceInput> = Vec::new();
    for g in cluster {
        all_subs.extend(g.subs.iter().copied());
    }
    let Some(&first) = all_subs.first() else { return alias };
    let Ok(kind) = ResourceKind::try_from(first.resource_kind) else { return alias };
    let Some(first_class) = shared_image_format_class(first) else { return alias };
    let mut anchor: Option<(u32, u32, u32)> = None;
    let mut min_mip_sub: Option<&v1::BoundResourceInput> = None;
    for &b in &all_subs {
        if b.resource_kind != first.resource_kind
            || b.sample_count > 1
            || b.mip_level >= 32
            || b.width == 0
            || b.height == 0
            || shared_image_format_class(b) != Some(first_class)
        {
            return alias;
        }
        let att = matches!(source_of(b), BindingSourceKind::RenderTarget | BindingSourceKind::DepthTarget);
        if att || b.mip_level == 0 {
            let d = if kind == ResourceKind::Texture3d { b.depth_or_layers.max(1) } else { 1 };
            anchor.get_or_insert((b.width, b.height, d));
        } else if min_mip_sub.is_none_or(|prev| b.mip_level < prev.mip_level) {
            min_mip_sub = Some(b);
        }
    }
    let (base_w, base_h, base_d) = match anchor {
        Some(dims) => dims,
        None => {
            let Some(m) = min_mip_sub else { return alias };
            let Some(w) = m.width.checked_shl(m.mip_level) else { return alias };
            let Some(h) = m.height.checked_shl(m.mip_level) else { return alias };
            let d = if kind == ResourceKind::Texture3d {
                let Some(d) = m.depth_or_layers.max(1).checked_shl(m.mip_level) else { return alias };
                d
            } else {
                1
            };
            (w, h, d)
        }
    };
    for &b in &all_subs {
        let att = matches!(source_of(b), BindingSourceKind::RenderTarget | BindingSourceKind::DepthTarget);
        if att {
            if b.width != base_w || b.height != base_h {
                return alias;
            }
        } else {
            let want_w = (base_w >> b.mip_level).max(1);
            let want_h = (base_h >> b.mip_level).max(1);
            let want_d = if kind == ResourceKind::Texture3d { (base_d >> b.mip_level).max(1) } else { 1 };
            let got_d = if kind == ResourceKind::Texture3d { b.depth_or_layers.max(1) } else { 1 };
            if b.width != want_w || b.height != want_h || got_d != want_d {
                return alias;
            }
        }
    }
    let mut blob_cache: HashMap<&[u8], Cow<'_, [u8]>> = HashMap::new();
    for (i, ga) in cluster.iter().enumerate() {
        for gb in &cluster[i + 1..] {
            if !rects_overlap(&ga.rects, &gb.rects) {
                continue;
            }
            if ga.is_attachment || gb.is_attachment {
                if ga.writable || gb.writable {
                    return alias;
                }
                continue;
            }
            for (&sa, ra) in ga.subs.iter().zip(&ga.rects) {
                for (&sb, rb) in gb.subs.iter().zip(&gb.rects) {
                    if !rect_overlaps(ra, rb) {
                        continue;
                    }
                    if sa.byte_len == 0
                        || sb.byte_len == 0
                        || sa.byte_len != sb.byte_len
                        || sa.row_pitch != sb.row_pitch
                        || sa.width != sb.width
                        || sa.height != sb.height
                        || sa.depth_or_layers != sb.depth_or_layers
                    {
                        return alias;
                    }
                    let Some(blobs) = blobs else { return alias };
                    if !has_nonempty_blob(sa, blobs) || !has_nonempty_blob(sb, blobs) {
                        return alias;
                    }
                    if sa.blob_sha256 != sb.blob_sha256 {
                        let a_sha = sa.blob_sha256.as_slice();
                        let b_sha = sb.blob_sha256.as_slice();
                        ensure_cached_blob(a_sha, blobs, &mut blob_cache)?;
                        ensure_cached_blob(b_sha, blobs, &mut blob_cache)?;
                        if blob_cache[a_sha].as_ref() != blob_cache[b_sha].as_ref() {
                            return alias;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn check_shared_buffer_cluster(
    cluster: &[(&v1::BoundResourceInput, u64)],
    blobs: Option<&ValidatedPipelineInputs<'_>>,
) -> Result<(), ExclusionReason> {
    let alias = Err(ExclusionReason::WritableResourceAliasing);
    let Some(blobs) = blobs else { return alias };
    let cluster_min_va = cluster[0].1;
    for &(b, base_va) in cluster {
        if !has_nonempty_blob(b, blobs) || base_va.checked_add(b.byte_len).is_none() {
            return alias;
        }
        let rel_off = base_va - cluster_min_va;
        if !rel_off.is_multiple_of(16) {
            return alias;
        }
    }
    let mut blob_cache: HashMap<&[u8], Cow<'_, [u8]>> = HashMap::new();
    for (i, &(a, a_start)) in cluster.iter().enumerate() {
        let a_end = a_start + a.byte_len;
        for &(b, b_start) in &cluster[i + 1..] {
            if b_start >= a_end {
                break;
            }
            let b_end = b_start + b.byte_len;
            if a_start == b_start && a.byte_len == b.byte_len && a.blob_sha256 == b.blob_sha256 {
                continue;
            }
            let ov_start = a_start.max(b_start);
            let ov_end = a_end.min(b_end);
            let a_sha = a.blob_sha256.as_slice();
            let b_sha = b.blob_sha256.as_slice();
            ensure_cached_blob(a_sha, blobs, &mut blob_cache)?;
            ensure_cached_blob(b_sha, blobs, &mut blob_cache)?;
            let Ok(a_off) = usize::try_from(ov_start - a_start) else { return alias };
            let Ok(b_off) = usize::try_from(ov_start - b_start) else { return alias };
            let Ok(ov_len) = usize::try_from(ov_end - ov_start) else { return alias };
            let Some(a_end_off) = a_off.checked_add(ov_len) else { return alias };
            let Some(b_end_off) = b_off.checked_add(ov_len) else { return alias };
            let a_slice = blob_cache[a_sha].get(a_off..a_end_off);
            let b_slice = blob_cache[b_sha].get(b_off..b_end_off);
            if a_slice.is_none() || a_slice != b_slice {
                return alias;
            }
        }
    }
    Ok(())
}

// Diff: resources alias only when a writable one conflicts on VA bytes or incompatible shared backing; unknown VAs fail closed.
fn check_writable_aliasing_by_footprint(
    bindings: &[v1::BoundResourceInput],
    sample: &v1::PipelineInputSample,
    blobs: Option<&ValidatedPipelineInputs<'_>>,
    stored_only: &BTreeSet<stored_only::Slot>,
    depth_written: bool,
    mode: ReplayMode,
) -> Result<(), ExclusionReason> {
    let alias = Err(ExclusionReason::WritableResourceAliasing);
    let writable_texture = |b: &v1::BoundResourceInput| {
        is_texture(b)
            && match source_of(b) {
                BindingSourceKind::RenderTarget | BindingSourceKind::TableUav => true,
                BindingSourceKind::DepthTarget => depth_written,
                BindingSourceKind::ResourceHeap => b.writable_uav,
                _ => false,
            }
    };
    let writable_buffer = |b: &v1::BoundResourceInput| {
        is_buffer(b)
            && b.writable_uav
            && matches!(
                source_of(b),
                BindingSourceKind::RootUav | BindingSourceKind::TableUav | BindingSourceKind::ResourceHeap
            )
    };
    if !bindings.iter().any(|b| writable_texture(b) || writable_buffer(b)) {
        return Ok(());
    }
    if bindings.iter().any(|b| {
        (is_texture(b) && b.title_gpu_va == 0)
            || (is_buffer(b) && buffer_blob_base_va(b, sample, mode).is_none())
    }) {
        return alias;
    }
    let mut groups: BTreeMap<ImageGroupKey, Vec<&v1::BoundResourceInput>> = BTreeMap::new();
    for b in bindings.iter().filter(|b| is_texture(b)) {
        groups.entry(image_group_key(b)).or_default().push(b);
    }
    let mut textures = Vec::with_capacity(groups.len());
    for subs in groups.into_values() {
        let va = subs[0].title_gpu_va;
        if subs.iter().any(|b| b.title_gpu_va != va) {
            return alias;
        }
        let is_attachment = matches!(source_of(subs[0]), BindingSourceKind::RenderTarget | BindingSourceKind::DepthTarget);
        let has_resource_mips = !subs.is_empty() && subs.iter().all(|b| b.resource_mip_levels > 0);
        let end = va.saturating_add(texture_group_span(&subs));
        let view_span = texture_group_span_with_mips(&subs, true);
        let writable = subs.iter().any(|b| writable_texture(b));
        let rects = subs.iter().map(|b| texture_subresource_rect(b)).collect();
        textures.push(TextureFootprint {
            va,
            end,
            view_span,
            is_attachment,
            has_resource_mips,
            writable,
            stored_only: source_is(subs[0], BindingSourceKind::TableUav)
                && stored_only.contains(&(subs[0].stage, subs[0].root_slot, subs[0].table_slot_offset)),
            rects,
            subs,
        });
    }
    let mut by_va: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (idx, t) in textures.iter().enumerate() {
        by_va.entry(t.va).or_default().push(idx);
    }
    for (i, a) in textures.iter().enumerate() {
        for b in &textures[i + 1..] {
            if !(a.writable || b.writable) || a.va == b.va || (a.stored_only && b.stored_only) {
                continue;
            }
            let (a_end, b_end) = if a.is_attachment && b.is_attachment {
                (
                    if a.has_resource_mips { a.end } else { a.va.saturating_add(a.view_span) },
                    if b.has_resource_mips { b.end } else { b.va.saturating_add(b.view_span) },
                )
            } else {
                (a.end, b.end)
            };
            if intervals_overlap((a.va, a_end), (b.va, b_end)) {
                return alias;
            }
        }
    }
    for idxs in by_va.values() {
        if idxs.len() <= 1 || !idxs.iter().any(|&i| textures[i].writable) {
            continue;
        }
        let overlap = |a: &TextureFootprint<'_>, b: &TextureFootprint<'_>| (a.writable || b.writable) && rects_overlap(&a.rects, &b.rects);
        for shared in one_image_each(idxs.iter().map(|&i| &textures[i]).collect()) {
            if shared.iter().enumerate().any(|(pos, a)| shared[pos + 1..].iter().any(|b| overlap(a, b))) {
                check_shared_image_cluster(&shared, blobs)?;
            }
        }
    }
    let mut buf_entries: Vec<(&v1::BoundResourceInput, u64, u64, bool)> = Vec::new();
    for b in bindings.iter().filter(|b| is_buffer(b)) {
        let Some(base_va) = buffer_blob_base_va(b, sample, mode) else {
            return alias;
        };
        buf_entries.push((b, base_va, base_va.saturating_add(b.byte_len.max(1)), writable_buffer(b)));
    }
    buf_entries.sort_by_key(|&(_, start, end, _)| (start, end));
    let mut cluster_start = 0usize;
    while cluster_start < buf_entries.len() {
        let mut cluster_max_end = buf_entries[cluster_start].2;
        let mut cluster_has_writable = buf_entries[cluster_start].3;
        let mut cluster_end = cluster_start + 1;
        while cluster_end < buf_entries.len() && buf_entries[cluster_end].1 < cluster_max_end {
            cluster_max_end = cluster_max_end.max(buf_entries[cluster_end].2);
            cluster_has_writable |= buf_entries[cluster_end].3;
            cluster_end += 1;
        }
        if cluster_end - cluster_start > 1 && cluster_has_writable {
            let cluster: Vec<(&v1::BoundResourceInput, u64)> =
                buf_entries[cluster_start..cluster_end].iter().map(|&(b, start, _, _)| (b, start)).collect();
            check_shared_buffer_cluster(&cluster, blobs)?;
        }
        cluster_start = cluster_end;
    }
    for t in &textures {
        for &(_, b_start, b_end, b_writable) in &buf_entries {
            if (t.writable || b_writable) && intervals_overlap((t.va, t.end), (b_start, b_end)) {
                return alias;
            }
        }
    }
    Ok(())
}

fn stage_requirements_for<'s>(
    sets: &[&'s TranslatedStageSet],
    stage: i32,
) -> Option<Vec<&'s TranslatedStageRequirements>> {
    let role = ShaderStageKind::try_from(stage).ok().and_then(StageRole::from_proto)?;
    let reqs: Vec<&TranslatedStageRequirements> =
        sets.iter().filter_map(|&s| module_for(s, role)).map(|m| &m.requirements).collect();
    (!reqs.is_empty()).then_some(reqs)
}

// Diff: whether any translated stage (or the fixed-function state) can read this slot; anything unresolvable counts as read.
fn slot_is_required_for_diff(
    stage: i32,
    source: i32,
    root_slot: u32,
    table_slot_offset: u32,
    sample: &v1::PipelineInputSample,
    sets: &[&TranslatedStageSet],
    graphics_state: Option<&DecodedGraphicsState>,
) -> bool {
    let Ok(kind) = BindingSourceKind::try_from(source) else { return true };
    let dispatch = DispatchKind::try_from(sample.dispatch_kind).ok();
    let indirect = matches!(
        dispatch,
        Some(
            DispatchKind::DispatchIndirect
                | DispatchKind::DrawIndirect
                | DispatchKind::DrawIndexedIndirect
                | DispatchKind::DispatchMeshIndirect
        )
    );
    let mut pixel = sets.iter().filter_map(|s| module_for(s, StageRole::Pixel)).map(|m| &m.requirements);
    match kind {
        BindingSourceKind::Unspecified => true,
        BindingSourceKind::DepthBeforeDraw => false,
        BindingSourceKind::TableCbv
        | BindingSourceKind::TableSrv
        | BindingSourceKind::TableUav
        | BindingSourceKind::TableUavCounter => {
            let Some(reqs) = stage_requirements_for(sets, stage) else { return true };
            let Ok(slot) = u8::try_from(root_slot) else { return true };
            reqs.iter().any(|r| {
                (r.dynamic_heap_unsafe && !r.diff_heap_compat.diff_only_allowed)
                    || table_binding_is_required_for_mode(r, slot, table_slot_offset, ReplayMode::Diff)
                    || r.required_table_slots.contains(&(slot, vesuvite_shader::emit::EVERY_ENTRY))
            })
        }
        BindingSourceKind::TableSampler => {
            let Some(reqs) = stage_requirements_for(sets, stage) else { return true };
            let Ok(slot) = u8::try_from(root_slot) else { return true };
            reqs.iter().any(|r| {
                r.required_sampler_table_slots.contains(&(slot, table_slot_offset))
                    || stage_needs_sampler_heap_snapshot(r)
            })
        }
        BindingSourceKind::SamplerHeap => {
            sets.is_empty()
                || sets.iter().any(|set| {
                    set.stages.iter().any(|m| {
                        let r = &m.requirements;
                        r.sampler_heap_const_slots.contains(&table_slot_offset) || stage_needs_sampler_heap_snapshot(r)
                    })
                })
        }
        BindingSourceKind::RootCbv | BindingSourceKind::RootSrv | BindingSourceKind::RootUav => {
            stage_requirements_for(sets, stage).is_none_or(|reqs| {
                reqs.iter().any(|r| {
                    r.root_bindings
                        .iter()
                        .any(|rb| root_desc_source(rb.kind) == kind && u32::from(rb.slot) == root_slot)
                })
            })
        }
        BindingSourceKind::VertexBuffer => {
            graphics_state.is_none_or(|gs| gs.resolved_vertex_attrs.iter().any(|a| a.input_slot == root_slot))
        }
        BindingSourceKind::IndexBuffer => {
            matches!(dispatch, Some(DispatchKind::DrawIndexed | DispatchKind::DrawIndexedIndirect))
        }
        BindingSourceKind::IndirectArgs => indirect,
        BindingSourceKind::IndirectCount => indirect && sample.dispatch_args.get(3) == Some(&1),
        BindingSourceKind::RenderTarget => {
            graphics_state.is_none_or(|gs| {
                root_slot < gs.num_render_targets && gs.rt_formats.get(root_slot as usize).is_some_and(|&f| f != 0)
            }) || pixel.any(|r| r.output_semantics.iter().any(|s| s.kind == IO_KIND_TARGET && s.index == root_slot))
        }
        BindingSourceKind::DepthTarget => {
            graphics_state.is_none_or(|gs| {
                gs.depth_format != 0 || gs.depth_stencil.depth_enable || gs.depth_stencil.stencil_enable
            }) || pixel.any(|r| ps_writes_depth(&r.output_semantics))
        }
        BindingSourceKind::ResourceHeap => {
            stage_requirements_for(sets, stage).is_none_or(|reqs| {
                reqs.iter().any(|r| {
                    r.dynamic_heap_unsafe
                        || r.user_data.iter().any(|u| u.root == RootType::ResourceHeap)
                        || r.uses_dynamic_sampler_heap
                        || r.diff_heap_compat.null_clamped_heap_reads > 0
                })
            })
        }
    }
}

pub fn binding_is_required_for_diff(
    b: &v1::BoundResourceInput,
    sample: &v1::PipelineInputSample,
    sets: &[&TranslatedStageSet],
    graphics_state: Option<&DecodedGraphicsState>,
) -> bool {
    slot_is_required_for_diff(b.stage, b.source, b.root_slot, b.table_slot_offset, sample, sets, graphics_state)
}

pub fn unsupported_is_required_for_diff(
    u: &v1::UnsupportedBinding,
    sample: &v1::PipelineInputSample,
    sets: &[&TranslatedStageSet],
    graphics_state: Option<&DecodedGraphicsState>,
) -> bool {
    slot_is_required_for_diff(u.stage, u.source, u.root_slot, u.table_slot_offset, sample, sets, graphics_state)
}

pub fn is_known_null_table_unsupported(
    u: &v1::UnsupportedBinding,
    strings: Option<&vesuvite_perf_format::StringTable>,
) -> bool {
    matches!(
        BindingSourceKind::try_from(u.source),
        Ok(BindingSourceKind::TableCbv | BindingSourceKind::TableSrv | BindingSourceKind::TableUav)
    ) && u.reason == v1::UnsupportedBindingReason::UnresolvedBacking as i32
        && strings.and_then(|s| s.resolve(u.detail_id)) == Some("table_slot_bound_null")
}

// Diff: a truncated or partially unsupported capture is replayable only when every dropped slot is unread or a table slot bound null.
pub fn check_diff_unsupported_and_truncation(
    sample: &v1::PipelineInputSample,
    sets: &[&TranslatedStageSet],
    graphics_state: Option<&DecodedGraphicsState>,
) -> Result<(), ExclusionReason> {
    check_diff_unsupported_and_truncation_with_strings(sample, sets, graphics_state, None)
}

pub fn check_diff_unsupported_and_truncation_with_strings(
    sample: &v1::PipelineInputSample,
    sets: &[&TranslatedStageSet],
    graphics_state: Option<&DecodedGraphicsState>,
    strings: Option<&vesuvite_perf_format::StringTable>,
) -> Result<(), ExclusionReason> {
    if !sample.null_heap_slots.is_empty() {
        let what = format!("heap slots {:?} were null for the draw itself (no host view of what the title put there); the replay leaves them null", sample.null_heap_slots);
        warn_diff_once(sample.pipeline_id, "null_heap_slots", &what);
    }
    let pass_cap = v1::UnsupportedBindingReason::PassCapExceeded as i32;
    let required = |u: &v1::UnsupportedBinding| unsupported_is_required_for_diff(u, sample, sets, graphics_state);
    let capped: Vec<&v1::UnsupportedBinding> =
        sample.unsupported_bindings.iter().filter(|u| u.reason == pass_cap).collect();
    if (sample.truncated_by_pass_cap && capped.is_empty()) || capped.iter().any(|&u| required(u)) {
        return Err(ExclusionReason::TruncatedByPassCap);
    }
    for u in sample.unsupported_bindings.iter().filter(|u| u.reason != pass_cap && required(u)) {
        if is_known_null_table_unsupported(u, strings) {
            warn_diff_once(
                sample.pipeline_id,
                &format!("table_slot_bound_null_{}_{}_{}", u.stage, u.root_slot, u.table_slot_offset),
                &format!(
                    "required table slot (stage={}, root={}, offset={}) recorded table_slot_bound_null; substituting null descriptor (REPLAY_TITLE_NULL={REPLAY_TITLE_NULL})",
                    u.stage, u.root_slot, u.table_slot_offset
                ),
            );
            continue;
        }
        return Err(ExclusionReason::HasUnsupportedBindings);
    }
    check_touched_places(sample, sets)
}

pub fn table_binding_is_required(
    r: &TranslatedStageRequirements,
    root_slot: u8,
    table_slot_offset: u32,
) -> bool {
    table_binding_is_required_for_mode(r, root_slot, table_slot_offset, ReplayMode::Acceptance)
}

pub fn table_binding_is_required_for_mode(
    r: &TranslatedStageRequirements,
    root_slot: u8,
    table_slot_offset: u32,
    mode: ReplayMode,
) -> bool {
    r.required_table_slots.contains(&(root_slot, table_slot_offset))
        || (mode.is_diff() && r.diff_heap_compat.multi_table_slots.contains(&(root_slot, table_slot_offset)))
}

pub fn check_buffer_shifts(
    role: StageRole,
    r: &TranslatedStageRequirements,
    sample: &v1::PipelineInputSample,
    mode: ReplayMode,
) -> Result<(), ExclusionReason> {
    for b in stage_bindings(sample, role).filter(|b| is_buffer(b)) {
        let source = source_of(b);
        let is_heap = source == BindingSourceKind::ResourceHeap;
        if !matches!(
            source,
            BindingSourceKind::TableCbv
                | BindingSourceKind::TableSrv
                | BindingSourceKind::TableUav
                | BindingSourceKind::ResourceHeap
        ) {
            continue;
        }
        let declared = if is_heap {
            if b.root_slot != 0 {
                return Err(ExclusionReason::UnsupportedBindingKind);
            }
            (b.buffer_stride > 0).then_some(b.buffer_stride)
        } else {
            let slot = u8::try_from(b.root_slot).map_err(|_| ExclusionReason::UnsupportedBindingKind)?;
            if !table_binding_is_required_for_mode(r, slot, b.table_slot_offset, mode) {
                continue;
            }
            if b.buffer_stride > 0 {
                Some(b.buffer_stride)
            } else if r.raw_buffer_table_slots.contains(&(slot, b.table_slot_offset)) {
                Some(1)
            } else {
                r.structured_strides.get(&(slot, b.table_slot_offset)).copied()
            }
        };
        prove_buffer_shift(
            source,
            b.dxgi_format,
            b.byte_offset,
            b.byte_len,
            b.title_gpu_va,
            declared,
            r.uses_shifts_table,
            r.uses_strides_table && !is_heap,
            captured_buffer_shift(b, sample, mode),
        )?;
    }
    Ok(())
}

pub const MAX_BUFFER_SHIFT: u32 = 16;

// The shift mc_raw_window recorded, trusted only on Diff samples whose capture site stamped pass state.
pub fn captured_buffer_shift(b: &v1::BoundResourceInput, sample: &v1::PipelineInputSample, mode: ReplayMode) -> Option<u32> {
    sample_carries_pass_state(sample, mode).then_some(b.buffer_shift)
}

// Captured buffer blobs start at title_gpu_va - buffer_shift (16B-aligned); fail closed on zero VA or underflow.
pub(crate) fn buffer_blob_base_va(
    b: &v1::BoundResourceInput,
    sample: &v1::PipelineInputSample,
    mode: ReplayMode,
) -> Option<u64> {
    if b.title_gpu_va == 0 {
        return None;
    }
    let shift = u64::from(captured_buffer_shift(b, sample, mode).unwrap_or(0));
    b.title_gpu_va.checked_sub(shift)
}

// mc_raw_window captures `shift` leading bytes before view byte 0; only a 16-aligned structured stride leaves that remainder in byte_len.
#[allow(clippy::too_many_arguments)]
pub fn prove_buffer_shift(
    source: v1::BindingSourceKind,
    dxgi_format: u32,
    byte_offset: u64,
    byte_len: u64,
    title_gpu_va: u64,
    declared_stride: Option<u32>,
    uses_shifts_table: bool,
    uses_strides_table: bool,
    captured_shift: Option<u32>,
) -> Result<(u32, u32), ExclusionReason> {
    if source == BindingSourceKind::TableCbv {
        return Ok((0, 0));
    }
    if let Some(shift) = captured_shift {
        return prove_captured_buffer_shift(shift, dxgi_format, byte_offset, byte_len, declared_stride, uses_strides_table);
    }
    match dxgi_format {
        DXGI_R32_TYPELESS if uses_shifts_table => Err(ExclusionReason::UnprovenBufferShift),
        DXGI_R32_TYPELESS => Ok((0, 1)),
        0 => {
            let stride = match declared_stride {
                Some(1) => return if uses_shifts_table { Err(ExclusionReason::UnprovenBufferShift) } else { Ok((0, 1)) },
                Some(s) if s > 0 && s.is_multiple_of(4) => s,
                Some(_) => return Err(ExclusionReason::MissingBufferStride),
                None if uses_strides_table => return Err(ExclusionReason::MissingBufferStride),
                None if uses_shifts_table => return Err(ExclusionReason::UnprovenBufferShift),
                None => return Ok((0, 1)),
            };
            if !stride.is_multiple_of(16) {
                return if uses_shifts_table { Err(ExclusionReason::UnprovenBufferShift) } else { Ok((0, stride)) };
            }
            let shift = (byte_len % 16) as u32;
            let proven = byte_offset.is_multiple_of(16)
                && shift.is_multiple_of(4)
                && u64::from(shift) < byte_len
                && (title_gpu_va == 0 || (title_gpu_va & 15) as u32 == shift);
            if proven { Ok((shift, stride)) } else { Err(ExclusionReason::UnprovenBufferShift) }
        }
        typed => typed_buffer_stride(typed).map(|stride| (0, stride)),
    }
}

fn typed_buffer_stride(typed: u32) -> Result<u32, ExclusionReason> {
    let geometry = format_geometry(DxgiFormat(pc_format(typed)));
    if geometry.element.is_none() || geometry.texel_buffer_stride == 0 {
        return Err(ExclusionReason::MissingBufferStride);
    }
    Ok(geometry.texel_buffer_stride)
}

// A captured shift is the window's own remainder: dword-aligned, below 16, inside the window, past a 16-aligned copy start.
fn prove_captured_buffer_shift(
    shift: u32,
    dxgi_format: u32,
    byte_offset: u64,
    byte_len: u64,
    declared_stride: Option<u32>,
    uses_strides_table: bool,
) -> Result<(u32, u32), ExclusionReason> {
    let unproven = Err(ExclusionReason::UnprovenBufferShift);
    let window = shift < MAX_BUFFER_SHIFT
        && shift.is_multiple_of(4)
        && byte_offset.is_multiple_of(16)
        && u64::from(shift) < byte_len;
    match dxgi_format {
        _ if shift >= MAX_BUFFER_SHIFT => unproven,
        DXGI_R32_TYPELESS | 0 if !window => unproven,
        DXGI_R32_TYPELESS => Ok((shift, 1)),
        0 => {
            let stride = match declared_stride {
                Some(1) => return Ok((shift, 1)),
                Some(s) if s > 0 && s.is_multiple_of(4) => s,
                Some(_) => return Err(ExclusionReason::MissingBufferStride),
                None if uses_strides_table => return Err(ExclusionReason::MissingBufferStride),
                None => return Ok((shift, 1)),
            };
            if stride.is_multiple_of(16) && (byte_len % 16) as u32 != shift {
                return unproven;
            }
            Ok((shift, stride))
        }
        _ if shift != 0 => unproven,
        typed => typed_buffer_stride(typed).map(|stride| (0, stride)),
    }
}

pub fn typed_buffer_vk_format(dxgi_format: u32) -> Option<vk::Format> {
    let vk_format = dxgi_to_vk_format(DxgiFormat(pc_format(dxgi_format)), false);
    (vk_format != vk::Format::UNDEFINED).then_some(vk_format)
}

pub fn check_typed_buffer_formats(
    role: StageRole,
    sample: &v1::PipelineInputSample,
    profiles: &[&TargetDeviceProfile],
) -> Result<(), ExclusionReason> {
    for b in stage_bindings(sample, role).filter(|b| is_buffer(b)) {
        let storage = match source_of(b) {
            BindingSourceKind::TableSrv => false,
            BindingSourceKind::TableUav => true,
            BindingSourceKind::ResourceHeap => b.writable_uav,
            _ => continue,
        };
        if b.dxgi_format == 0 || b.dxgi_format == DXGI_R32_TYPELESS {
            continue;
        }
        let Some(vk_format) = typed_buffer_vk_format(b.dxgi_format) else {
            warn_diff_once(sample.pipeline_id, &format!("typed_buf_nofmt_{}_{}", b.root_slot, b.table_slot_offset), &format!("dxgi={} src={} storage={storage}", b.dxgi_format, b.source));
            return Err(ExclusionReason::IncompatibleImageView);
        };
        for p in profiles {
            let supported = p
                .format(vk_format)
                .is_some_and(|s| s.uniform_texel && (!storage || s.storage_texel));
            if !supported {
                warn_diff_once(sample.pipeline_id, &format!("typed_buf_unsup_{}_{}", b.root_slot, b.table_slot_offset), &format!("dxgi={} vk={vk_format:?} storage={storage} on={}", b.dxgi_format, p.target));
                return Err(ExclusionReason::IncompatibleImageView);
            }
        }
    }
    Ok(())
}

fn view_type_matches(r: &TranslatedStageRequirements, class: u32, kind: ResourceKind, layers: u32, square: bool) -> bool {
    r.reflected_images.iter().filter(|i| i.sampled == class && !i.multisampled).any(|i| match kind {
        ResourceKind::Texture1d => i.dim == SPIRV_DIM_1D && (i.arrayed || layers == 1),
        ResourceKind::Texture2d => {
            (i.dim == SPIRV_DIM_2D && (i.arrayed || layers == 1))
                || (i.dim == SPIRV_DIM_CUBE && square && layers.is_multiple_of(6) && (i.arrayed || layers == 6))
        }
        ResourceKind::Texture3d => i.dim == SPIRV_DIM_3D && !i.arrayed,
        _ => false,
    })
}

const TYPELESS_DXGI: [u32; 22] = [1, 5, 9, 15, 19, 23, 27, 33, 39, 44, 48, 53, 60, 70, 73, 76, 79, 82, 90, 92, 94, 97];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayTextureFormat {
    /// The format the replay image and its view are made in.
    pub dxgi: u32,
    /// The colour format whose texel block lays out the captured bytes.
    pub layout: u32,
}

pub fn is_d24_depth_plane_view(dxgi_format: u32, view_dxgi_format: u32) -> bool {
    matches!(pc_format(dxgi_format), 44 | 45) && pc_format(view_dxgi_format) == 46
}

// A D32/D24/D16 depth-plane SRV replays in the depth format whose depth aspect takes the captured plane bytes.
fn depth_plane_view(resource: u32, view: u32) -> Option<ReplayTextureFormat> {
    match (pc_format(resource), pc_format(view)) {
        (19 | 20, 21) | (40, 41) | (44 | 45, 46) => Some(ReplayTextureFormat { dxgi: 40, layout: 41 }),
        (19 | 20, 22) | (44 | 45, 47) => Some(ReplayTextureFormat { dxgi: 62, layout: 62 }),
        (55, 56) => Some(ReplayTextureFormat { dxgi: 55, layout: 56 }),
        _ => None,
    }
}

// Diff mode makes a cast SRV/UAV image directly in its view format, so one upload of the captured bytes serves the only view.
pub fn replay_texture_format(b: &v1::BoundResourceInput, storage: bool, mode: ReplayMode) -> Option<ReplayTextureFormat> {
    let (resource, view) = (b.dxgi_format, b.view_dxgi_format);
    if view == 0 || pc_format(view) == pc_format(resource) {
        return Some(ReplayTextureFormat { dxgi: resource, layout: resource });
    }
    if !mode.is_diff() {
        return None;
    }
    // vesuvite-gpu `buffer_views::fits`: a view that names the title's refused format is made in the host image's stand-in format.
    if is_standin_for(pc_format(view), pc_format(resource)) {
        return Some(ReplayTextureFormat { dxgi: resource, layout: resource });
    }
    if TYPELESS_DXGI.contains(&pc_format(view)) {
        return None;
    }
    if let Some(depth) = depth_plane_view(resource, view) {
        if storage {
            return None;
        }
        if depth.dxgi == 62 {
            warn_diff_once(0, &format!("stencil_plane_{resource}_{view}"), "replaying 1-byte stencil-plane SRV as R8_UINT (dxgi=62) in Diff mode");
        } else if is_d24_depth_plane_view(resource, view) {
            warn_diff_once(
                0,
                &format!("d24_depth_plane_{resource}_{view}"),
                "replaying D24 depth-plane SRV (R24_UNORM_X8_TYPELESS) as unpacked D32_SFLOAT (dxgi=40) in Diff mode",
            );
        }
        return Some(depth);
    }
    let same_texel = image_block(resource, storage, mode)
        .is_some_and(|own| image_block(view, storage, mode) == Some(own));
    same_texel.then_some(ReplayTextureFormat { dxgi: view, layout: view })
}

fn replay_texture_vk_format(format: ReplayTextureFormat, storage: bool, mode: ReplayMode) -> Option<vk::Format> {
    image_block(format.layout, storage, mode)?;
    let vk = dxgi_to_vk_format(DxgiFormat(pc_format(format.dxgi)), false);
    (vk != vk::Format::UNDEFINED).then_some(vk)
}

pub fn check_image_group(
    r: &TranslatedStageRequirements,
    subs: &[&v1::BoundResourceInput],
    blobs: &ValidatedPipelineInputs<'_>,
    profiles: &[&TargetDeviceProfile],
    mode: ReplayMode,
) -> Result<(), ExclusionReason> {
    let bad = Err(ExclusionReason::IncompatibleImageView);
    let Some(&first) = subs.first() else { return bad };
    let Ok(kind) = ResourceKind::try_from(first.resource_kind) else { return bad };
    let is_heap = source_is(first, BindingSourceKind::ResourceHeap);
    let storage = if is_heap { first.writable_uav } else { source_is(first, BindingSourceKind::TableUav) };
    let Some(format) = replay_texture_format(first, storage, mode) else { return bad };
    let consistent = subs.iter().all(|b| {
        b.dxgi_format == first.dxgi_format
            && replay_texture_format(b, storage, mode) == Some(format)
            && b.resource_kind == first.resource_kind
            && b.view_mip_count == first.view_mip_count
            && b.view_layer_count == first.view_layer_count
            && (!is_heap || b.writable_uav == first.writable_uav)
            && b.sample_count <= 1
            && b.mip_level < 32
    });
    let (mips, layers) = (first.view_mip_count, first.view_layer_count);
    if !consistent || mips == 0 || layers == 0 {
        return bad;
    }
    let Some(grid) = mips.checked_mul(layers).filter(|&n| n <= MAX_VIEW_SUBRESOURCES) else { return bad };
    if subs.len() != grid as usize {
        return bad;
    }
    let first_mip = subs.iter().map(|b| b.mip_level).min().unwrap_or(0);
    let Some(end_mip) = first_mip.checked_add(mips) else { return bad };
    let first_slice = subs.iter().map(|b| b.array_slice).min().unwrap_or(0);
    let Some(end_slice) = first_slice.checked_add(layers) else { return bad };
    if kind == ResourceKind::Texture3d && (layers != 1 || first_slice != 0) {
        return bad;
    }
    let actual: BTreeSet<(u32, u32)> = subs.iter().map(|b| (b.mip_level, b.array_slice)).collect();
    let expected: BTreeSet<(u32, u32)> = (first_mip..end_mip)
        .flat_map(|m| (first_slice..end_slice).map(move |s| (m, s)))
        .collect();
    if actual.len() != subs.len() || actual != expected {
        return bad;
    }
    let Some(block) = image_block(format.layout, storage, mode) else { return bad };
    let Some(base) = subs.iter().find(|b| b.mip_level == first_mip && b.array_slice == first_slice) else { return bad };
    let (w0, h0, d0) = (base.width, base.height, base.depth_or_layers);
    if w0 == 0 || h0 == 0 || d0 == 0 || (kind == ResourceKind::Texture1d && h0 != 1) {
        return bad;
    }
    for b in subs {
        let m = b.mip_level - first_mip;
        let depth = if kind == ResourceKind::Texture3d { (d0 >> m).max(1) } else { 1 };
        if b.width != (w0 >> m).max(1) || b.height != (h0 >> m).max(1) || b.depth_or_layers != depth {
            return bad;
        }
        let row = u64::from(b.width.div_ceil(block.dim)) * u64::from(block.bytes);
        let packed = row
            .checked_mul(u64::from(b.height.div_ceil(block.dim)))
            .and_then(|v| v.checked_mul(u64::from(depth)));
        if u64::from(b.row_pitch) != row || Some(b.byte_len) != packed || !has_nonempty_blob(b, blobs) {
            return bad;
        }
    }
    let sampled = if storage {
        if is_heap {
            false
        } else {
            let Ok(root_slot) = u8::try_from(first.root_slot) else { return bad };
            r.table_image_usages.get(&(root_slot, first.table_slot_offset)).is_some_and(|u| u.sampled)
        }
    } else {
        true
    };
    if !is_heap {
        let class = if storage { SPIRV_STORAGE_IMAGE } else { SPIRV_SAMPLED_IMAGE };
        if !view_type_matches(r, class, kind, layers, w0 == h0) {
            return bad;
        }
    }
    let Some(vk_format) = replay_texture_vk_format(format, storage, mode) else { return bad };
    for p in profiles {
        let supported = p.format(vk_format).is_some_and(|s| {
            s.transfer_dst && (!storage || (s.storage && s.transfer_src)) && (!sampled || s.sampled)
        });
        if !supported {
            return bad;
        }
    }
    Ok(())
}

fn check_stage_images(
    role: StageRole,
    r: &TranslatedStageRequirements,
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'_>,
    profiles: &[&TargetDeviceProfile],
    mode: ReplayMode,
) -> Result<(), ExclusionReason> {
    let mut groups: BTreeMap<ImageGroupKey, Vec<&v1::BoundResourceInput>> = BTreeMap::new();
    for b in stage_bindings(sample, role).filter(|b| is_texture(b)) {
        match source_of(b) {
            BindingSourceKind::TableSrv | BindingSourceKind::TableUav | BindingSourceKind::ResourceHeap => {
                groups.entry(image_group_key(b)).or_default().push(b);
            }
            BindingSourceKind::RenderTarget | BindingSourceKind::DepthTarget => {}
            _ => return Err(ExclusionReason::UnsupportedBindingKind),
        }
    }
    for subs in groups.values() {
        check_image_group(r, subs, blobs, profiles, mode)?;
    }
    Ok(())
}

fn resolve_depth_vk_format(profile: &TargetDeviceProfile, depth_format: u32) -> Option<vk::Format> {
    let vk_format = if depth_family(depth_format) == Some(DepthFamily::D24S8) {
        if profile.d24_s8_depth_attachment_supported {
            vk::Format::D24_UNORM_S8_UINT
        } else {
            vk::Format::D32_SFLOAT_S8_UINT
        }
    } else {
        dxgi_to_vk_format(DxgiFormat(pc_format(depth_format)), true)
    };
    let supported = if vk_format == vk::Format::D24_UNORM_S8_UINT {
        profile.d24_s8_depth_attachment_supported
    } else {
        profile.format(vk_format).is_some_and(|s| s.depth_stencil_attachment && s.transfer_src)
    };
    (vk_format != vk::Format::UNDEFINED && supported).then_some(vk_format)
}

fn check_attachment_formats(
    state: &DecodedGraphicsState,
    profile: &TargetDeviceProfile,
) -> Result<Option<i32>, ExclusionReason> {
    for slot in 0..(state.num_render_targets as usize).min(8) {
        let f = state.rt_formats[slot];
        if f == 0 {
            continue;
        }
        let vk_format = dxgi_to_vk_format(DxgiFormat(pc_format(f)), false);
        let ok = vk_format != vk::Format::UNDEFINED
            && profile.format(vk_format).is_some_and(|s| s.color_attachment && s.transfer_src);
        if !ok {
            return Err(ExclusionReason::IncompatibleImageView);
        }
    }
    if state.depth_format == 0 {
        return Ok(None);
    }
    resolve_depth_vk_format(profile, state.depth_format)
        .map(|f| Some(f.as_raw()))
        .ok_or(ExclusionReason::IncompatibleImageView)
}

fn within(groups: [u32; 3], max: [u32; 3]) -> bool {
    groups.iter().zip(max).all(|(&g, m)| g <= m)
}

pub fn mesh_groups_within(profile: &TargetDeviceProfile, groups: [u32; 3]) -> bool {
    let total = groups.iter().fold(1u64, |acc, &v| acc.saturating_mul(u64::from(v)));
    within(groups, profile.max_mesh_work_group_count) && total <= u64::from(profile.max_mesh_work_group_total_count)
}

// The executor's 3-set layout: set 0 = 2x sampled+uniform-texel, 2x storage+storage-texel, storage buffers, sampler heap; sets 1/2 = static samplers.
pub fn check_descriptor_layout_limits(
    profile: &TargetDeviceProfile,
    stage0_static_samplers: usize,
    ps_static_samplers: usize,
    color_attachments: u32,
) -> Result<(), ExclusionReason> {
    check_descriptor_layout_limits_for_heap(
        profile,
        stage0_static_samplers,
        ps_static_samplers,
        color_attachments,
        REPLAY_VIEW_ARRAY_LEN,
    )
}

pub fn check_descriptor_layout_limits_for_heap(
    profile: &TargetDeviceProfile,
    stage0_static_samplers: usize,
    ps_static_samplers: usize,
    color_attachments: u32,
    view_array_len: u32,
) -> Result<(), ExclusionReason> {
    let over = Err(ExclusionReason::ExceedsDeviceLimits);
    let (Ok(stage0), Ok(ps)) = (u64::try_from(stage0_static_samplers), u64::try_from(ps_static_samplers)) else {
        return over;
    };
    let view = u64::from(view_array_len);
    let heap = u64::from(REPLAY_SAMPLER_HEAP_LEN);
    let sampled_and_texel = 2 * view;
    let storage_and_texel = 2 * view;
    let storage_buffers = view;
    let per_stage_samplers = heap + stage0.max(ps);
    let set_total_samplers = heap + stage0 + ps;
    let per_stage_resources = sampled_and_texel + storage_and_texel + storage_buffers + u64::from(color_attachments);
    let fits = [
        (u64::from(REPLAY_PUSH_CONSTANT_BYTES), profile.max_push_constants_size),
        (u64::from(REPLAY_DESCRIPTOR_SETS), profile.max_bound_descriptor_sets),
        (sampled_and_texel, profile.max_per_stage_sampled_images),
        (storage_and_texel, profile.max_per_stage_storage_images),
        (storage_buffers, profile.max_per_stage_storage_buffers),
        (per_stage_samplers, profile.max_per_stage_samplers),
        (per_stage_resources, profile.max_per_stage_resources),
        (sampled_and_texel, profile.max_descriptor_set_sampled_images),
        (storage_and_texel, profile.max_descriptor_set_storage_images),
        (storage_buffers, profile.max_descriptor_set_storage_buffers),
        (set_total_samplers, profile.max_descriptor_set_samplers),
    ];
    if fits.iter().all(|&(need, limit)| need <= u64::from(limit)) { Ok(()) } else { over }
}

fn check_device_limits(
    profile: &TargetDeviceProfile,
    set: &TranslatedStageSet,
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'_>,
    graphics: Option<&DecodedGraphicsState>,
    extent: Option<[u32; 2]>,
    heap_layout: ReplayHeapLayout,
) -> Result<(), Reject> {
    let over = || Err(Reject::Exclude(ExclusionReason::ExceedsDeviceLimits));
    let stage0_samplers = set.stages.iter().find(|m| m.role != StageRole::Pixel).map_or(0, |m| m.static_samplers.len());
    let ps_samplers = module_for(set, StageRole::Pixel).map_or(0, |m| m.static_samplers.len());
    let color_attachments = graphics.map_or(0, |g| (0..8).filter(|&i| i < g.num_render_targets as usize && g.rt_formats[i] != 0).count() as u32);
    check_descriptor_layout_limits_for_heap(
        profile,
        stage0_samplers,
        ps_samplers,
        color_attachments,
        heap_layout.view_array_len(),
    )?;
    for m in &set.stages {
        let r = &m.requirements;
        if let Some(s) = r.required_subgroup_size
            && !(profile.min_subgroup_size..=profile.max_subgroup_size).contains(&s)
        {
            return over();
        }
        if m.role == StageRole::Compute {
            if let Some(size) = r.compute_workgroup_size {
                let invocations = size.iter().map(|&v| u64::from(v)).product::<u64>();
                if !within(size, profile.max_compute_work_group_size)
                    || invocations > u64::from(profile.max_compute_work_group_invocations)
                {
                    return over();
                }
            }
            if r.shared_memory_bytes > profile.max_compute_shared_memory_size {
                return over();
            }
        }
        if r.mesh_output_vertices.is_some_and(|v| v > profile.max_mesh_output_vertices)
            || r.mesh_output_primitives.is_some_and(|v| v > profile.max_mesh_output_primitives)
        {
            return over();
        }
    }
    let a = &sample.dispatch_args;
    let max_cs = profile.max_compute_work_group_count;
    match DispatchKind::try_from(sample.dispatch_kind) {
        Ok(DispatchKind::Dispatch) if a.len() == 3 => {
            if !within([a[0], a[1], a[2]], max_cs) {
                return over();
            }
        }
        Ok(DispatchKind::Dispatch) if a.len() == 7 => {
            if !within([a[4], a[1], a[2]], max_cs) {
                return over();
            }
        }
        Ok(DispatchKind::DispatchIndirect) if a.len() == 5 => {
            let Some(blob) = indirect_args_blob(sample, blobs)? else { return over() };
            if a[2] > profile.max_draw_indirect_count {
                return over();
            }
            for i in 0..a[2] {
                if indirect_record(&blob, a[1], i).is_none_or(|g| !within(g, max_cs)) {
                    return over();
                }
            }
        }
        Ok(DispatchKind::DispatchIndirect) if a.len() == 9 => {
            let Some(given) = indirect_args_blob(sample, blobs)?.and_then(|b| indirect_record(&b, a[1], 0)) else {
                return over();
            };
            if compute_split_indirect_parts(given, a[5], a[6]).into_iter().any(|g| !within(g, max_cs)) {
                return over();
            }
        }
        Ok(DispatchKind::DispatchMesh) if a.len() == 3 => {
            if !mesh_groups_within(profile, [a[0], a[1], a[2]]) {
                return over();
            }
        }
        Ok(DispatchKind::DrawIndirect | DispatchKind::DrawIndexedIndirect) if a.len() == 5 => {
            if a[2] > profile.max_draw_indirect_count {
                return over();
            }
        }
        Ok(DispatchKind::DispatchMeshIndirect) if a.len() == 5 => {
            if a[2] > profile.max_draw_indirect_count {
                return over();
            }
            let g = check_graphics_indirect(sample, blobs, 10, MESH_INDIRECT_RECORD_BYTES)?;
            let Some(blob) = indirect_args_blob(sample, blobs)? else { return over() };
            for i in 0..g.effective_count {
                if indirect_record(&blob, g.stride, i).is_none_or(|groups| !mesh_groups_within(profile, groups)) {
                    return over();
                }
            }
        }
        _ => {}
    }
    if let Some(g) = graphics
        && (g.num_render_targets > profile.max_color_attachments
            || (g.depth_stencil.depth_bounds_test_enable && !profile.depth_bounds_supported)
            || (g.rasterizer.conservative_raster != 0 && !profile.conservative_raster_supported))
    {
        return over();
    }
    if let Some([w, h]) = extent
        && (w > profile.max_framebuffer_width || h > profile.max_framebuffer_height)
    {
        return over();
    }
    Ok(())
}

fn observable_output_count(sample: &v1::PipelineInputSample, set: &TranslatedStageSet) -> usize {
    let mut images: BTreeSet<ImageGroupKey> = BTreeSet::new();
    let mut buffers = 0usize;
    for b in &sample.bindings {
        let source = source_of(b);
        let attachment = matches!(source, BindingSourceKind::RenderTarget | BindingSourceKind::DepthTarget);
        let uav = b.writable_uav
            && match source {
                BindingSourceKind::RootUav | BindingSourceKind::ResourceHeap => true,
                BindingSourceKind::TableUav => u8::try_from(b.root_slot).ok().is_some_and(|slot| {
                    set.stages.iter().any(|m| {
                        role_proto(m.role) as i32 == b.stage
                            && table_binding_is_required(&m.requirements, slot, b.table_slot_offset)
                    })
                }),
                _ => false,
            };
        if is_texture(b) && (attachment || uav) {
            images.insert(image_group_key(b));
        } else if is_buffer(b) && uav {
            buffers += 1;
        }
    }
    images.len() + buffers
}

fn module_for(set: &TranslatedStageSet, role: StageRole) -> Option<&TranslatedStageModule> {
    set.stages.iter().find(|m| m.role == role)
}

// Production records the USER_GROUP_BASE entry's index as `dword` and the shader's BDA user-data mode as `uses_bda`.
fn check_group_base(cs: &TranslatedStageRequirements, dword: u32, uses_bda: u32) -> Result<bool, ExclusionReason> {
    if cs.push_plan.is_some() {
        // The parts are those of the layer's lists: a records module is started whole, and nothing is taken from this word.
        return Ok(uses_bda == 1);
    }
    let declared = cs
        .user_data
        .iter()
        .any(|u| u.root == RootType::Other(USER_GROUP_BASE) && u.index == dword);
    let translator_bda = cs.uses_bda_user_data;
    let spill_consistent = translator_bda || dword < INLINE_USER_DATA_CS;
    if !declared || uses_bda > 1 || !spill_consistent || (uses_bda == 1) != translator_bda {
        return Err(ExclusionReason::UserDataProvenanceMismatch);
    }
    Ok(translator_bda)
}

fn check_indexed_indirect_index_buffer(
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'_>,
) -> Result<(), ExclusionReason> {
    let mut ibs = sample.bindings.iter().filter(|b| source_is(b, BindingSourceKind::IndexBuffer));
    let ib = match (ibs.next(), ibs.next()) {
        (Some(ib), None) => ib,
        (None, _) => return Err(ExclusionReason::MissingRequiredBinding),
        (Some(_), Some(_)) => return Err(ExclusionReason::UnsupportedBindingKind),
    };
    if !matches!(ib.dxgi_format, DXGI_R16_UINT | DXGI_R32_UINT) {
        return Err(ExclusionReason::UnsupportedBindingKind);
    }
    if !has_nonempty_blob(ib, blobs) {
        return Err(ExclusionReason::MissingRequiredBinding);
    }
    Ok(())
}

fn validate_dispatch_for_mode(
    combo: StageCombo,
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'_>,
    set: &TranslatedStageSet,
    mode: ReplayMode,
) -> Result<ValidatedDispatch, Reject> {
    let kind = DispatchKind::try_from(sample.dispatch_kind).map_err(|_| ExclusionReason::UnsupportedDispatchKind)?;
    let compute = || {
        module_for(set, StageRole::Compute)
            .map(|m| &m.requirements)
            .ok_or(ExclusionReason::UnsupportedStageCombo)
    };
    let vertex = matches!(combo, StageCombo::VertexPixel | StageCombo::VertexOnly);
    let mesh = matches!(combo, StageCombo::MeshPixel | StageCombo::MeshOnly);
    let cs = combo == StageCombo::Compute;
    match (kind, sample.dispatch_args.as_slice()) {
        (DispatchKind::Dispatch, &[x, y, z]) if cs => Ok(ValidatedDispatch::ComputeDirect { groups: [x, y, z] }),
        (DispatchKind::Dispatch, &[x, y, z, parts, part_size, dword, uses_bda])
            if cs && part_size > 0 && x > part_size && parts == x.div_ceil(part_size) =>
        {
            let uses_bda = check_group_base(compute()?, dword, uses_bda)?;
            Ok(ValidatedDispatch::ComputeSplit { groups: [x, y, z], parts, part_size, dword, uses_bda })
        }
        (DispatchKind::DispatchIndirect, &[2, stride, count, 0, 1]) if cs => {
            Ok(ValidatedDispatch::ComputeIndirectDirect { stride, count })
        }
        (DispatchKind::DispatchIndirect, &[2, stride, 1, 0, 1, parts, part_size, dword, uses_bda])
            if cs && (1..=MAX_SPLIT_PARTS).contains(&parts) && part_size > 0 =>
        {
            let uses_bda = check_group_base(compute()?, dword, uses_bda)?;
            let given = indirect_args_blob(sample, blobs)?
                .and_then(|b| indirect_record(&b, stride, 0))
                .ok_or(ExclusionReason::UnsupportedIndirectArgs)?;
            let precomputed_parts = compute_split_indirect_parts(given, parts, part_size);
            if precomputed_parts.len() != parts as usize {
                return Err(ExclusionReason::UnsupportedIndirectArgs.into());
            }
            Ok(ValidatedDispatch::ComputeIndirectSplit { stride, parts, part_size, dword, uses_bda, precomputed_parts })
        }
        (DispatchKind::DispatchIndirect, _) if cs => Err(ExclusionReason::UnsupportedIndirectArgs.into()),
        (DispatchKind::Draw, &[vertex_count, instance_count, first_vertex, first_instance]) if vertex => {
            Ok(ValidatedDispatch::Draw { vertex_count, instance_count, first_vertex, first_instance })
        }
        (DispatchKind::DrawIndexed, &[index_count, instance_count, first_index, base_vertex, first_instance]) if vertex => {
            Ok(ValidatedDispatch::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex: base_vertex as i32,
                first_instance,
            })
        }
        (DispatchKind::DispatchMesh, &[x, y, z]) if mesh => Ok(ValidatedDispatch::Mesh { groups: [x, y, z] }),
        (DispatchKind::DrawIndirect, _) if vertex && mode.is_diff() => {
            let g = check_graphics_indirect(sample, blobs, 0, DRAW_INDIRECT_RECORD_BYTES)?;
            Ok(ValidatedDispatch::DrawIndirect {
                stride: g.stride,
                max_count: g.max_count,
                has_count: g.has_count,
                effective_count: g.effective_count,
            })
        }
        (DispatchKind::DrawIndexedIndirect, _) if vertex && mode.is_diff() => {
            check_indexed_indirect_index_buffer(sample, blobs)?;
            let g = check_graphics_indirect(sample, blobs, 1, DRAW_INDEXED_INDIRECT_RECORD_BYTES)?;
            Ok(ValidatedDispatch::DrawIndexedIndirect {
                stride: g.stride,
                max_count: g.max_count,
                has_count: g.has_count,
                effective_count: g.effective_count,
            })
        }
        (DispatchKind::DispatchMeshIndirect, _) if mesh && mode.is_diff() => {
            let g = check_graphics_indirect(sample, blobs, 10, MESH_INDIRECT_RECORD_BYTES)?;
            Ok(ValidatedDispatch::MeshIndirect {
                stride: g.stride,
                max_count: g.max_count,
                has_count: g.has_count,
                effective_count: g.effective_count,
            })
        }
        _ => Err(ExclusionReason::UnsupportedDispatchKind.into()),
    }
}

pub fn check_loop_instrumentation(
    case_id: &CaseId,
    target: TargetId,
    set: &TranslatedStageSet,
    loop_report_enabled: bool,
) -> Result<(), String> {
    if !loop_report_enabled {
        return Ok(());
    }
    match set
        .stages
        .iter()
        .find(|m| m.requirements.has_loop_backedge && !m.requirements.loop_report_store_emitted)
    {
        Some(m) => Err(format!(
            "{case_id} on {target}: {:?} shader {:016x} has a loop back-edge but no loop-report store",
            m.role, m.shader_hash
        )),
        None => Ok(()),
    }
}

/// F343: a v2 stage's emitted caps and compiler-verified guards must match by limit and clear the stage floor.
pub fn verify_loop_cap_provenance(case_id: &CaseId, target: TargetId, set: &TranslatedStageSet) -> Result<(), String> {
    for m in &set.stages {
        let req = &m.requirements;
        let LoopCapProvenance::Emitted(emitted) = &req.loop_caps else {
            continue;
        };
        let at = || format!("{case_id} on {target}: {:?} shader {:016x}", m.role, m.shader_hash);
        let floor = super::translate::stage_loop_limit(m.role);
        if let Some(cap) = emitted.iter().find(|c| c.limit < floor) {
            return Err(format!(
                "{}: emitted loop-cap at {:#x} limit {} is below the stage floor {floor}",
                at(),
                cap.offset,
                cap.limit
            ));
        }
        if let Some(limit) = req.verified_loop_cap_guards.iter().find(|&&l| l < floor) {
            return Err(format!(
                "{}: verified loop-cap guard limit {limit} is below the stage floor {floor}",
                at()
            ));
        }
        if let Some(limit) = req.verified_loop_cap_guards.iter().find(|&&l| !emitted.iter().any(|c| c.limit == l)) {
            return Err(format!("{}: verified loop-cap guard (limit {limit}) without emitted provenance", at()));
        }
        if let Some(cap) = emitted.iter().find(|c| !req.verified_loop_cap_guards.contains(&c.limit)) {
            return Err(format!(
                "{}: emitted loop-cap at {:#x} limit {} with no matching verified guard",
                at(),
                cap.offset,
                cap.limit
            ));
        }
    }
    Ok(())
}

fn validate_set_shape(cand: &Stage1Candidate, target: TargetId, set: &TranslatedStageSet) -> Result<(), String> {
    let mut want: Vec<(StageRole, u64)> = cand.stage_hashes.clone();
    let mut got: Vec<(StageRole, u64)> = set.stages.iter().map(|m| (m.role, m.shader_hash)).collect();
    want.sort_unstable();
    got.sort_unstable();
    let consistent = set
        .stages
        .iter()
        .all(|m| m.requirements.stage == m.role && m.requirements.shader_hash == m.shader_hash);
    if want != got || !consistent {
        return Err(format!(
            "{} on {target}: translated stages {got:?} do not match candidate stages {want:?}",
            cand.case_id
        ));
    }
    Ok(())
}

fn index_buffer_data<'a>(
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'a>,
) -> Result<Option<Cow<'a, [u8]>>, ReadError> {
    let Some(ib) = sample.bindings.iter().find(|b| source_is(b, BindingSourceKind::IndexBuffer)) else {
        return Ok(None);
    };
    if ib.byte_len == 0 || ib.blob_sha256.is_empty() {
        return Ok(None);
    }
    match blobs.read_blob(&ib.blob_sha256)? {
        Some(data) if data.len() as u64 == ib.byte_len => Ok(Some(data)),
        _ => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn admit_candidate(
    cand: &Stage1Candidate,
    sample: &v1::PipelineInputSample,
    blobs: &ValidatedPipelineInputs<'_>,
    strings: &vesuvite_perf_format::StringTable,
    sets: &BTreeMap<TargetId, &TranslatedStageSet>,
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
    pipelines: &PipelineCatalog,
    loop_report_enabled: bool,
    mode: ReplayMode,
) -> Result<AdmittedSample, Reject> {
    for (&target, set) in sets {
        validate_set_shape(cand, target, set).map_err(Reject::Fatal)?;
    }
    let mut admitted = cand.clone();
    if cand.stage_combo != StageCombo::Compute {
        let index_data = index_buffer_data(sample, blobs)?;
        let (indirect_args_data, indirect_count_data) = if mode.is_diff() {
            (indirect_args_blob(sample, blobs)?, indirect_count_blob(sample, blobs)?)
        } else {
            (None, None)
        };
        let mut resolved: Option<(DecodedGraphicsState, Option<[u32; 2]>)> = None;
        for set in sets.values() {
            let vs = module_for(set, StageRole::Vertex).map(|m| m.requirements.input_semantics.as_slice());
            let ps = module_for(set, StageRole::Pixel).map(|m| m.requirements.output_semantics.as_slice());
            let writes_depth = ps.is_some_and(ps_writes_depth);
            let (state, extent) = resolve_graphics_state_for_sample(
                pipelines,
                &cand.stage_hashes,
                sample,
                vs,
                ps,
                writes_depth,
                mode,
            )?;
            if let Some(vs) = vs {
                verify_vb_stride_proof_for_mode(
                    &state,
                    vs,
                    sample,
                    index_data.as_deref(),
                    indirect_args_data.as_deref(),
                    indirect_count_data.as_deref(),
                    mode,
                )?;
            }
            let current = (state, extent);
            if resolved.as_ref().is_some_and(|prev| *prev != current) {
                return Err(ExclusionReason::AmbiguousPipelineState.into());
            }
            resolved.get_or_insert(current);
        }
        let (state, extent) = resolved.expect("three translated targets");
        admitted.dual_src_blend = state.dual_src_blend;
        admitted.graphics_state = Some(state);
        admitted.viewport_extent = extent;
    }
    // Diff checks only the bindings some stage can read; the full sample still feeds coverage, user data and dispatch shape.
    let diff_view;
    let view: &v1::PipelineInputSample = if mode.is_diff() {
        let set_slice: Vec<&TranslatedStageSet> = sets.values().copied().collect();
        let graphics_state = admitted.graphics_state.as_ref();
        check_diff_unsupported_and_truncation_with_strings(sample, &set_slice, graphics_state, Some(strings))?;
        let mut active = sample.clone();
        active.bindings.retain(|b| binding_is_required_for_diff(b, sample, &set_slice, graphics_state));
        diff_view = active;
        &diff_view
    } else {
        sample
    };
    let has_clean_resource_heap = sample_has_clean_resource_heap(sample, mode);
    check_binding_kinds(&view.bindings)?;
    check_replay_buffer_blobs(view, blobs)?;
    let mut validated_dispatch: Option<ValidatedDispatch> = None;
    for set in sets.values() {
        let current = validate_dispatch_for_mode(cand.stage_combo, sample, blobs, set, mode)?;
        if validated_dispatch.as_ref().is_some_and(|prev| *prev != current) {
            return Err(ExclusionReason::UserDataProvenanceMismatch.into());
        }
        validated_dispatch.get_or_insert(current);
    }
    let validated_dispatch = validated_dispatch.expect("three translated targets");
    let mut output_count = usize::MAX;
    for set in sets.values() {
        let count = observable_output_count(view, set);
        if count == 0 {
            return Err(ExclusionReason::NoObservableOutputs.into());
        }
        output_count = output_count.min(count);
    }
    let all_profiles: Vec<&TargetDeviceProfile> = REQUIRED_TARGETS.iter().filter_map(|t| profiles.get(t)).collect();
    for set in sets.values() {
        for m in &set.stages {
            let r = &m.requirements;
            check_shader_features_for_sample(m.role, r, Some(sample), mode, has_clean_resource_heap)?;
            let samplers_covered = stage_uses_dynamic_samplers(r);
            check_proven_slots_for_heap_and_samplers(
                r,
                mode,
                cand.heap_layout,
                has_clean_resource_heap,
                samplers_covered,
            )?;
            check_binding_coverage_for_mode_with_strings(m.role, r, sample, blobs, Some(strings), mode)?;
            check_user_data_for_mode(m.role, r, sample, mode)?;
        }
    }
    let per_target = sets.values().map(|set| set.stages.iter().flat_map(stored_only::slots).collect::<BTreeSet<_>>());
    let stored_only = per_target.reduce(|a, b| &a & &b).unwrap_or_default();
    let depth_written = admitted.graphics_state.as_ref().is_none_or(|gs| gs.depth_stencil.writes_target());
    check_writable_aliasing_for_translated(&view.bindings, sample, blobs, &stored_only, depth_written, mode)?;
    if let Some(gs) = admitted.graphics_state.as_ref().filter(|_| mode.is_diff()) {
        let read = |b: &v1::BoundResourceInput| blobs.read_blob(&b.blob_sha256).ok().flatten().map(Cow::into_owned);
        if let Err(why) = own_depth::recorded(&sample.bindings, &|b| view.bindings.contains(b), &gs.depth_stencil, &read) {
            eprintln!("LEFT OUT {}: {why}", cand.case_id);
            return Err(ExclusionReason::OwnDepthNotRecorded.into());
        }
    }
    for set in sets.values() {
        for m in &set.stages {
            check_buffer_shifts(m.role, &m.requirements, view, mode)?;
            check_typed_buffer_formats(m.role, view, &all_profiles)?;
            check_stage_images(m.role, &m.requirements, view, blobs, &all_profiles, mode)?;
        }
    }
    let mut resolved_depth_format_by_target = BTreeMap::new();
    for (&target, &set) in sets {
        let profile = &profiles[&target];
        let depth = match &admitted.graphics_state {
            Some(state) => check_attachment_formats(state, profile)?,
            None => None,
        };
        check_device_limits(
            profile,
            set,
            sample,
            blobs,
            admitted.graphics_state.as_ref(),
            admitted.viewport_extent,
            cand.heap_layout,
        )?;
        resolved_depth_format_by_target.insert(target, depth);
    }
    // Only a sample that survived every exclusion can abort coverage for missing loop instrumentation.
    for (&target, set) in sets {
        verify_loop_cap_provenance(&cand.case_id, target, set).map_err(Reject::Fatal)?;
        check_loop_instrumentation(&cand.case_id, target, set, loop_report_enabled).map_err(Reject::Fatal)?;
    }
    Ok(AdmittedSample {
        candidate: admitted,
        validated_dispatch,
        output_count,
        resolved_depth_format_by_target,
    })
}

pub fn stage2_finalize_coverage(
    stage1: &Stage1Output,
    captures: &[(&str, &LoadedCapture)],
    pipelines: &PipelineCatalog,
    translated: &BTreeMap<(CaseId, TargetId), TranslationOutcome>,
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
) -> Result<FrozenCoveragePlan, Vec<String>> {
    stage2_finalize_coverage_for_mode(stage1, captures, pipelines, translated, profiles, ReplayMode::Acceptance)
}

/// A Diff sweep's plan plus the per-case failures it recorded (as `ShaderTranslationUnsupported` exclusions) instead of aborting.
#[derive(Clone, Debug, PartialEq)]
pub struct DiffCoveragePlan {
    pub plan: FrozenCoveragePlan,
    pub hard_failures: Vec<String>,
}

pub fn stage2_finalize_coverage_for_mode(
    stage1: &Stage1Output,
    captures: &[(&str, &LoadedCapture)],
    pipelines: &PipelineCatalog,
    translated: &BTreeMap<(CaseId, TargetId), TranslationOutcome>,
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
    mode: ReplayMode,
) -> Result<FrozenCoveragePlan, Vec<String>> {
    let out = finalize_coverage_for_mode(
        &REQUIRED_TARGETS,
        stage1,
        captures,
        pipelines,
        translated,
        profiles,
        vesuvite_shader::emit::loop_report(),
        mode,
    )?;
    if out.hard_failures.is_empty() { Ok(out.plan) } else { Err(out.hard_failures) }
}

pub fn stage2_finalize_coverage_diff(
    stage1: &Stage1Output,
    captures: &[(&str, &LoadedCapture)],
    pipelines: &PipelineCatalog,
    translated: &BTreeMap<(CaseId, TargetId), TranslationOutcome>,
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
) -> Result<DiffCoveragePlan, Vec<String>> {
    stage2_finalize_coverage_diff_on(&REQUIRED_TARGETS, stage1, captures, pipelines, translated, profiles)
}

/// `stage2_finalize_coverage_diff` for a run that replays on `targets` only.
pub fn stage2_finalize_coverage_diff_on(
    targets: &[TargetId],
    stage1: &Stage1Output,
    captures: &[(&str, &LoadedCapture)],
    pipelines: &PipelineCatalog,
    translated: &BTreeMap<(CaseId, TargetId), TranslationOutcome>,
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
) -> Result<DiffCoveragePlan, Vec<String>> {
    let loop_report = vesuvite_shader::emit::loop_report();
    finalize_coverage_for_mode(targets, stage1, captures, pipelines, translated, profiles, loop_report, ReplayMode::Diff)
}

fn finalize_coverage(
    stage1: &Stage1Output,
    captures: &[(&str, &LoadedCapture)],
    pipelines: &PipelineCatalog,
    translated: &BTreeMap<(CaseId, TargetId), TranslationOutcome>,
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
    loop_report_enabled: bool,
) -> Result<FrozenCoveragePlan, Vec<String>> {
    finalize_coverage_for_mode(
        &REQUIRED_TARGETS,
        stage1,
        captures,
        pipelines,
        translated,
        profiles,
        loop_report_enabled,
        ReplayMode::Acceptance,
    )
    .map(|out| out.plan)
}

// Per-case failures abort the whole run outside Diff; Diff records them and excludes just that case.
#[allow(clippy::too_many_arguments)]
fn finalize_coverage_for_mode(
    targets: &[TargetId],
    stage1: &Stage1Output,
    captures: &[(&str, &LoadedCapture)],
    pipelines: &PipelineCatalog,
    translated: &BTreeMap<(CaseId, TargetId), TranslationOutcome>,
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
    loop_report_enabled: bool,
    mode: ReplayMode,
) -> Result<DiffCoveragePlan, Vec<String>> {
    let mut hard_failures: Vec<String> = Vec::new();
    let mut fatal: Vec<String> = targets
        .iter()
        .filter(|t| !profiles.contains_key(*t))
        .map(|t| format!("no device profile for required target {t}"))
        .collect();
    if !fatal.is_empty() {
        return Err(fatal);
    }
    let mut dispositions: BTreeMap<CaseId, SampleDisposition> = stage1
        .pre_excluded
        .iter()
        .map(|(id, &reason)| (id.clone(), SampleDisposition::Excluded { reason }))
        .collect();
    let mut admitted = Vec::new();
    let mut validated_inputs: HashMap<usize, ValidatedPipelineInputs<'_>> = HashMap::new();
    for cand in &stage1.candidates {
        let id = &cand.case_id;
        if dispositions.contains_key(id) {
            fatal.push(format!("case {id} appears twice in stage 1 output"));
            continue;
        }
        let Some(&(tag, cap)) = captures.get(cand.capture_index) else {
            fatal.push(format!("case {id} names missing capture index {}", cand.capture_index));
            continue;
        };
        let Some(sample) = cap.read.capture.pipeline_inputs.get(cand.capture_sample_ordinal) else {
            fatal.push(format!("case {id} names missing sample {}", cand.capture_sample_ordinal));
            continue;
        };
        if tag != cand.capture_tag {
            fatal.push(format!("case {id} capture tag {} != {tag}", cand.capture_tag));
            continue;
        }
        let blobs = match validated_inputs.entry(cand.capture_index) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => match cap.validated_inputs() {
                Ok(v) => e.insert(v),
                Err(err) => {
                    fatal.push(format!("capture {tag} failed pipeline input validation: {err}"));
                    continue;
                }
            },
        };
        let hard_failure = SampleDisposition::Excluded { reason: ExclusionReason::ShaderTranslationUnsupported };
        let mut case_errors: Vec<String> = Vec::new();
        let mut unsupported = false;
        let mut sets: BTreeMap<TargetId, &TranslatedStageSet> = BTreeMap::new();
        for &target in targets {
            match translated.get(&(id.clone(), target)) {
                None => case_errors.push(format!("case {id} has no translation outcome for {target}")),
                Some(TranslationOutcome::HardFailure(msg)) => case_errors.push(format!("case {id} on {target}: {msg}")),
                Some(TranslationOutcome::Unsupported(_)) => unsupported = true,
                Some(TranslationOutcome::Ok(set)) => {
                    sets.insert(target, set);
                }
            }
        }
        let disposition = if !case_errors.is_empty() {
            if !mode.is_diff() {
                fatal.extend(case_errors);
                continue;
            }
            hard_failures.extend(case_errors);
            hard_failure
        } else if unsupported {
            SampleDisposition::Excluded { reason: ExclusionReason::ShaderTranslationUnsupported }
        } else {
            match admit_candidate(
                cand,
                sample,
                blobs,
                &cap.read.strings,
                &sets,
                profiles,
                pipelines,
                loop_report_enabled,
                mode,
            ) {
                Ok(sample) => {
                    admitted.push(sample);
                    SampleDisposition::Admitted {
                        stage_combo: cand.stage_combo,
                        dispatch_kind: DispatchKind::try_from(cand.dispatch_kind)
                            .map_or("Unspecified", dispatch_kind_label)
                            .to_owned(),
                    }
                }
                Err(Reject::Exclude(reason)) => SampleDisposition::Excluded { reason },
                Err(Reject::Fatal(msg)) if mode.is_diff() => {
                    hard_failures.push(msg);
                    hard_failure
                }
                Err(Reject::Fatal(msg)) => {
                    fatal.push(msg);
                    continue;
                }
            }
        };
        dispositions.insert(id.clone(), disposition);
    }
    if fatal.is_empty() && dispositions.len() != stage1.total_samples {
        fatal.push(format!(
            "{} dispositions for {} captured samples",
            dispositions.len(),
            stage1.total_samples
        ));
    }
    if !fatal.is_empty() {
        return Err(fatal);
    }
    let mut cache_witness_ids: BTreeMap<StageCombo, CaseId> = BTreeMap::new();
    for a in &admitted {
        cache_witness_ids
            .entry(a.candidate.stage_combo)
            .or_insert_with(|| a.candidate.case_id.clone());
    }
    let plan = FrozenCoveragePlan::from_parts(dispositions, admitted, cache_witness_ids).map_err(|e| vec![e])?;
    Ok(DiffCoveragePlan { plan, hard_failures })
}

#[cfg(test)]
pub mod tests {
    use std::path::PathBuf;

    use vesuvite_shader::emit::sites::USER_RTAS;
    use vesuvite_shader::emit::{USER_MEMORY_BASE, USER_VIEW_ADDRESS, UserData};
    use vesuvite_shader::emit_spirv::{RootBinding, SubgroupPinStages};
    use vesuvite_perf_format::v1::StringEntry;
    use vesuvite_perf_format::{ReadCapture, StringTable};

    use super::super::catalog::{PIPELINES_TAG, SHADERS_TAG, blake3_shader_hash};
    use super::super::pipeline_state::tests as ps;
    use super::*;

    const CS_BYTES: &[u8] = b"DXBC_TEST_CS";
    const VS_BYTES: &[u8] = b"DXBC_TEST_VS";
    const PS_BYTES: &[u8] = b"DXBC_TEST_PS";

    fn shader_catalog() -> ShaderCatalog {
        let mut out = Vec::from(SHADERS_TAG.as_slice());
        for blob in [CS_BYTES, VS_BYTES, PS_BYTES] {
            out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            out.extend_from_slice(blob);
        }
        ShaderCatalog::from_bytes(out).unwrap()
    }

    fn pipeline_catalog(records: &[PipelineRecord]) -> PipelineCatalog {
        let mut out = Vec::from(PIPELINES_TAG.as_slice());
        for r in records {
            let mut body = vec![r.shaders.len() as u8];
            for &(stage, hash) in &r.shaders {
                body.push(stage);
                body.extend_from_slice(&hash.to_le_bytes());
            }
            body.push(u8::from(r.has_state));
            for (kind, data) in &r.raw_subobjects {
                body.extend_from_slice(&kind.to_le_bytes());
                body.extend_from_slice(&(data.len() as u32).to_le_bytes());
                body.extend_from_slice(data);
            }
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&body);
        }
        PipelineCatalog::from_bytes(&out).unwrap()
    }

    fn cs_hash() -> u64 {
        blake3_shader_hash(CS_BYTES)
    }

    fn vs_hash() -> u64 {
        blake3_shader_hash(VS_BYTES)
    }

    fn ps_hash() -> u64 {
        blake3_shader_hash(PS_BYTES)
    }

    pub struct Blobbed {
        binding: v1::BoundResourceInput,
        blob: Option<v1::PipelineInputBlob>,
    }

    fn with_blob(mut binding: v1::BoundResourceInput, fill: u8) -> Blobbed {
        let blob = v1::PipelineInputBlob::from_bytes(vec![fill; binding.byte_len as usize]);
        binding.blob_sha256 = blob.sha256.clone();
        Blobbed { binding, blob: Some(blob) }
    }

    pub fn with_data(mut binding: v1::BoundResourceInput, data: Vec<u8>) -> Blobbed {
        binding.byte_len = data.len() as u64;
        let blob = v1::PipelineInputBlob::from_bytes(data);
        binding.blob_sha256 = blob.sha256.clone();
        Blobbed { binding, blob: Some(blob) }
    }

    fn bare(binding: v1::BoundResourceInput) -> Blobbed {
        Blobbed { binding, blob: None }
    }

    fn buffer(stage: ShaderStageKind, source: BindingSourceKind, slot: u32, k: u32, va: u64, len: u64, writable: bool) -> v1::BoundResourceInput {
        v1::BoundResourceInput {
            stage: stage as i32,
            source: source as i32,
            resource_kind: ResourceKind::Buffer as i32,
            root_slot: slot,
            table_slot_offset: k,
            writable_uav: writable,
            title_gpu_va: va,
            byte_len: len,
            ..Default::default()
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn texture_sub(source: BindingSourceKind, slot: u32, k: u32, mip: u32, slice: u32, base: (u32, u32), mips: u32, layers: u32) -> v1::BoundResourceInput {
        let (w, h) = ((base.0 >> mip).max(1), (base.1 >> mip).max(1));
        v1::BoundResourceInput {
            stage: ShaderStageKind::Compute as i32,
            source: source as i32,
            resource_kind: ResourceKind::Texture2d as i32,
            root_slot: slot,
            table_slot_offset: k,
            writable_uav: source == BindingSourceKind::TableUav,
            title_gpu_va: 0x9000_0000,
            byte_len: u64::from(w) * 4 * u64::from(h),
            dxgi_format: 28,
            width: w,
            height: h,
            depth_or_layers: 1,
            mip_level: mip,
            array_slice: slice,
            row_pitch: w * 4,
            sample_count: 1,
            view_mip_count: mips,
            view_layer_count: layers,
            ..Default::default()
        }
    }

    pub fn header(env: &[(&str, &str)]) -> v1::RunHeader {
        v1::RunHeader {
            env_flags: env.iter().map(|&(k, v)| (k.to_owned(), v.to_owned())).collect(),
            ..Default::default()
        }
    }

    pub fn loaded(headers: Vec<v1::RunHeader>, samples: Vec<(v1::PipelineInputSample, Vec<Blobbed>)>) -> LoadedCapture {
        let entries = vec![
            StringEntry { id: 1, value: format!("{:016x}", cs_hash()) },
            StringEntry { id: 2, value: format!("{:016x}", vs_hash()) },
            StringEntry { id: 3, value: format!("{:016x}", ps_hash()) },
            StringEntry { id: 4, value: "not-hex".into() },
        ];
        let mut blobs: BTreeMap<Vec<u8>, v1::PipelineInputBlob> = BTreeMap::new();
        let mut next_sample_index: HashMap<u64, u32> = HashMap::new();
        let mut pipeline_inputs = Vec::new();
        for (mut sample, bindings) in samples {
            let next = next_sample_index.entry(sample.pipeline_id).or_insert(0);
            sample.sample_index = *next;
            *next += 1;
            let mut captured_bytes = 0u64;
            for b in bindings {
                if let Some(blob) = b.blob {
                    blobs.insert(blob.sha256.clone(), blob);
                }
                captured_bytes = captured_bytes.saturating_add(b.binding.byte_len);
                sample.bindings.push(b.binding);
            }
            if sample.pass_captured_bytes == 0 && captured_bytes > 0 {
                sample.pass_captured_bytes = captured_bytes;
            }
            pipeline_inputs.push(sample);
        }
        LoadedCapture {
            path: PathBuf::from("test.veprof"),
            byte_len: 0,
            sha256: String::new(),
            read: ReadCapture {
                capture: v1::Capture {
                    headers,
                    strings: entries.clone(),
                    input_blobs: blobs.into_values().collect(),
                    pipeline_inputs,
                    ..Default::default()
                },
                strings: StringTable::from_entries(&entries),
                truncated: false,
                finished: true,
                salvaged_fields: 0,
            },
            blob_store: None,
            depth_before: Default::default(),
        }
    }

    fn cs_sample(kind: DispatchKind, args: Vec<u32>, user_data: Vec<u32>) -> v1::PipelineInputSample {
        let inline = user_data.len().min(INLINE_USER_DATA_CS as usize) as u32;
        v1::PipelineInputSample {
            pipeline_id: 7,
            dispatch_kind: kind as i32,
            dispatch_args: args,
            stages: vec![v1::StageInputSnapshot {
                stage: ShaderStageKind::Compute as i32,
                shader_hash_id: 1,
                user_data,
                inline_dwords: inline,
            }],
            ..Default::default()
        }
    }

    fn uav_out() -> Blobbed {
        with_blob(buffer(ShaderStageKind::Compute, BindingSourceKind::RootUav, 0, 0, 0x1000, 64, true), 0x11)
    }

    fn requirements(role: StageRole, hash: u64) -> TranslatedStageRequirements {
        TranslatedStageRequirements {
            stage: role,
            shader_hash: hash,
            push_plan: None,
            user_data: Vec::new(),
            user_data_dwords: 0,
            uses_bda_user_data: false,
            uses_root_table: false,
            uses_globals_table: false,
            native_layout_indices: BTreeMap::new(),
            host_word_base: 0,
            root_bindings: Vec::new(),
            required_table_slots: BTreeSet::new(),
            half_views: BTreeSet::new(),
            required_sampler_table_slots: BTreeSet::new(),
            sampler_table_root_slots: BTreeSet::new(),
            sampler_heap_const_slots: BTreeSet::new(),
            sampler_heap_dynamic: false,
            unused_native_layout_dwords: BTreeSet::new(),
            raw_buffer_table_slots: BTreeSet::new(),
            structured_strides: BTreeMap::new(),
            set0_accesses: Vec::new(),
            proven_set0_slots: Vec::new(),
            reflected_images: Vec::new(),
            table_image_usages: BTreeMap::new(),
            dynamic_heap_unsafe: false,
            diff_heap_compat: Default::default(),
            uses_dynamic_sampler_heap: false,
            uses_rtas: false,
            uses_global_memory_or_pool: false,
            uses_shifts_table: false,
            uses_strides_table: false,
            input_semantics: Vec::new(),
            output_semantics: Vec::new(),
            prim_output_semantics: Vec::new(),
            required_subgroup_size: None,
            compute_workgroup_size: Some([64, 1, 1]),
            shared_memory_bytes: 0,
            mesh_output_vertices: None,
            mesh_output_primitives: None,
            loop_report_store_emitted: false,
            has_loop_backedge: false,
            verified_loop_cap_guards: BTreeSet::new(),
            loop_caps: LoopCapProvenance::Scanned,
        }
    }

    fn module(r: TranslatedStageRequirements) -> TranslatedStageModule {
        TranslatedStageModule {
            role: r.stage,
            shader_hash: r.shader_hash,
            spirv_words: vec![0x0723_0203],
            static_samplers: Vec::new(),
            required_subgroup_size: None,
            requirements: r,
        }
    }

    fn ok_set(reqs: Vec<TranslatedStageRequirements>) -> TranslationOutcome {
        TranslationOutcome::Ok(TranslatedStageSet {
            stages: reqs.into_iter().map(module).collect(),
            rect_list_gs_words: None,
            stage_waves: BTreeMap::new(),
        })
    }

    fn support(color: bool, depth: bool) -> FormatUsageSupport {
        FormatUsageSupport {
            sampled: true,
            storage: !depth,
            color_attachment: color,
            depth_stencil_attachment: depth,
            transfer_src: true,
            transfer_dst: true,
            uniform_texel: !depth,
            storage_texel: !depth,
        }
    }

    fn profile(target: TargetId) -> TargetDeviceProfile {
        let mut format_support = BTreeMap::new();
        for f in [vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB, vk::Format::R16G16B16A16_SFLOAT, vk::Format::R32_UINT] {
            format_support.insert(f.as_raw(), support(true, false));
        }
        for f in [vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT] {
            format_support.insert(f.as_raw(), support(false, true));
        }
        TargetDeviceProfile {
            target,
            device_name: target.as_str().into(),
            vendor_id: 0,
            device_id: 0,
            driver_version: 0,
            pipeline_cache_uuid: [0; 16],
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            compute_full_subgroups: true,
            max_compute_workgroup_subgroups: 32,
            required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE,
            pinnable_subgroup_stages: SubgroupPinStages::default(),
            maximal_reconvergence: true,
            quad_control: true,
            compute_derivatives_nv: false,
            compute_derivatives_khr: false,
            compute_derivative_quads: false,
            compute_derivative_linear: false,
            zero_init_workgroup_memory: true,
            pipeline_robustness_ssbo2: true,
            driver_floats: vesuvite_gpu_abi::DriverFloats::NONE,
            host_float: super::super::host_float::recorded_device_facts(target).process_options(),
            conservative_raster_supported: true,
            depth_bounds_supported: true,
            d24_s8_depth_attachment_supported: target != TargetId::Rtx4090W32,
            d24_s8_sampled_supported: true,
            d24_s8_storage_supported: false,
            max_compute_work_group_count: [65_535; 3],
            max_compute_work_group_size: [1024, 1024, 64],
            max_compute_work_group_invocations: 1024,
            max_compute_shared_memory_size: 65_536,
            max_mesh_work_group_count: [65_535; 3],
            max_mesh_work_group_size: [128, 128, 128],
            max_mesh_work_group_invocations: 128,
            max_mesh_shared_memory_size: 28_672,
            max_mesh_work_group_total_count: 1 << 22,
            max_mesh_output_vertices: 256,
            max_mesh_output_primitives: 256,
            max_push_constants_size: 256,
            max_draw_indirect_count: u32::MAX,
            max_color_attachments: 8,
            max_framebuffer_width: 16_384,
            max_framebuffer_height: 16_384,
            max_per_stage_sampled_images: 1 << 20,
            max_per_stage_storage_images: 1 << 20,
            max_per_stage_storage_buffers: 1 << 20,
            max_per_stage_samplers: 1 << 20,
            max_bound_descriptor_sets: 8,
            max_per_stage_resources: 1 << 20,
            max_descriptor_set_sampled_images: 1 << 20,
            max_descriptor_set_storage_images: 1 << 20,
            max_descriptor_set_storage_buffers: 1 << 20,
            max_descriptor_set_samplers: 1 << 20,
            format_support,
        }
    }

    fn profiles() -> BTreeMap<TargetId, TargetDeviceProfile> {
        REQUIRED_TARGETS.into_iter().map(|t| (t, profile(t))).collect()
    }

    fn run_stage1(cap: &LoadedCapture, pipelines: &PipelineCatalog) -> Stage1Output {
        stage1_filter_captures(&[("cap0", cap)], &shader_catalog(), pipelines)
    }

    fn only_reason(out: &Stage1Output) -> Option<ExclusionReason> {
        assert_eq!(out.total_samples, 1);
        out.pre_excluded.values().next().copied()
    }

    fn indirect_args(records: &[[u32; 3]], stride: u32) -> Blobbed {
        let mut data = Vec::new();
        for r in records {
            let mut rec = vec![0u8; stride as usize];
            for (i, v) in r.iter().enumerate() {
                rec[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            data.extend_from_slice(&rec);
        }
        with_data(buffer(ShaderStageKind::Compute, BindingSourceKind::IndirectArgs, 0, 0, 0x7000, 0, false), data)
    }

    fn indirect_reason(headers: Vec<v1::RunHeader>, args: Vec<u32>, extra: Vec<Blobbed>) -> Option<ExclusionReason> {
        let mut bindings = vec![indirect_args(&[[4, 1, 1]], 12), uav_out()];
        bindings.extend(extra);
        let cap = loaded(headers, vec![(cs_sample(DispatchKind::DispatchIndirect, args, Vec::new()), bindings)]);
        only_reason(&run_stage1(&cap, &pipeline_catalog(&[])))
    }

    #[test]
    fn split_clamp_matches_indirect_clamp_shader() {
        assert_eq!(compute_split_indirect_parts([70_000, 2, 1], 2, 65_535), vec![[65_535, 2, 1], [0, 2, 1]]);
        assert_eq!(compute_split_indirect_parts([70_000, 1, 1], 2, 65_535), vec![[65_535, 1, 1], [4_465, 1, 1]]);
        assert_eq!(compute_split_indirect_parts([2_000_000, 1, 1], 2, 65_535), vec![[0, 0, 0], [0, 0, 0]]);
        assert_eq!(compute_split_indirect_parts([200_000, 1, 1], 2, 65_535), vec![[65_535, 1, 1], [65_535, 1, 1]]);
        assert_eq!(compute_split_indirect_parts([10, 1, 1], 0, 1).len(), 5, "parts 0 derives ceil(276480 / 65535)");
        assert_eq!(compute_split_indirect_parts([65_535, 65_535, 2], 1, 65_535), vec![[0, 0, 0]]);
    }

    #[test]
    fn indirect_direct_header_parser_matches_cmd_rs() {
        for off in ["0", "false", "OFF", " No "] {
            assert!(!direct_indirect_enabled_in_headers(&[header(&[(ENV_INDIRECT_DIRECT, off)])]), "{off:?}");
        }
        assert!(direct_indirect_enabled_in_headers(&[header(&[(ENV_INDIRECT_DIRECT, "1")])]));
        assert!(direct_indirect_enabled_in_headers(&[header(&[])]), "unset is the runtime default: enabled");
        assert!(!direct_indirect_enabled_in_headers(&[]));
        assert!(!direct_indirect_enabled_in_headers(&[header(&[(ENV_INDIRECT_DIRECT, "1")]), header(&[(ENV_INDIRECT_DIRECT, "no")])]));
    }

    #[test]
    fn five_word_dispatch_indirect_admission_is_budget_aware() {
        let direct = vec![2, 12, 1, 0, 1];
        for off in ["0", "false", "OFF", " No "] {
            assert_eq!(
                indirect_reason(vec![header(&[(ENV_INDIRECT_DIRECT, off)])], direct.clone(), Vec::new()),
                Some(ExclusionReason::IndirectBudgetDependent),
                "{off:?}"
            );
        }
        let on = || vec![header(&[(ENV_INDIRECT_DIRECT, "1")])];
        assert_eq!(indirect_reason(on(), vec![2, 12, 1, 1, 1], Vec::new()), Some(ExclusionReason::IndirectBudgetDependent));
        assert_eq!(indirect_reason(Vec::new(), direct.clone(), Vec::new()), Some(ExclusionReason::IndirectBudgetDependent));
        assert_eq!(indirect_reason(on(), vec![2, 12, 1, 0, 0], Vec::new()), Some(ExclusionReason::IndirectBudgetDependent));
        assert_eq!(indirect_reason(on(), direct.clone(), Vec::new()), None);
        let count = with_blob(buffer(ShaderStageKind::Compute, BindingSourceKind::IndirectCount, 0, 0, 0x8000, 4, false), 1);
        assert_eq!(indirect_reason(on(), direct.clone(), vec![count]), Some(ExclusionReason::UnsupportedIndirectCount));
        assert_eq!(indirect_reason(on(), vec![2, 12, 2, 0, 1], Vec::new()), Some(ExclusionReason::UnsupportedIndirectArgs), "span past blob");
        assert_eq!(indirect_reason(on(), vec![2, 10, 1, 0, 1], Vec::new()), Some(ExclusionReason::UnsupportedIndirectArgs));
        assert_eq!(indirect_reason(on(), vec![2, 12, 1, 0], Vec::new()), Some(ExclusionReason::UnsupportedIndirectArgs));
    }

    #[test]
    fn nine_word_split_dispatch_indirect_and_indirect_draws() {
        let split = |parts| vec![2, 12, 1, 0, 1, parts, 65_535, 3, 0];
        assert_eq!(indirect_reason(Vec::new(), split(2), Vec::new()), None, "split never reads the header knob");
        assert_eq!(indirect_reason(Vec::new(), split(17), Vec::new()), Some(ExclusionReason::UnsupportedIndirectArgs));
        assert_eq!(indirect_reason(Vec::new(), split(0), Vec::new()), Some(ExclusionReason::UnsupportedIndirectArgs));

        for kind in [DispatchKind::DrawIndirect, DispatchKind::DrawIndexedIndirect, DispatchKind::DispatchMeshIndirect] {
            let mut s = cs_sample(kind, vec![0, 16, 1, 0, 0], Vec::new());
            s.stages[0] = v1::StageInputSnapshot { stage: ShaderStageKind::Vertex as i32, shader_hash_id: 2, ..Default::default() };
            let cap = loaded(Vec::new(), vec![(s, vec![uav_out()])]);
            assert_eq!(only_reason(&run_stage1(&cap, &pipeline_catalog(&[]))), Some(ExclusionReason::IndirectBudgetDependent));
        }
    }

    #[test]
    fn stage1_tier0_combo_and_catalog_exclusions() {
        let reason = |s: v1::PipelineInputSample| only_reason(&run_stage1(&loaded(Vec::new(), vec![(s, vec![uav_out()])]), &pipeline_catalog(&[])));
        let mut truncated = cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], Vec::new());
        truncated.truncated_by_pass_cap = true;
        truncated.unsupported_bindings.push(unsupported(
            BindingSourceKind::TableSrv,
            0,
            v1::UnsupportedBindingReason::PassCapExceeded,
        ));
        assert_eq!(reason(truncated), Some(ExclusionReason::TruncatedByPassCap));
        let mut unsupported_sample = cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], Vec::new());
        unsupported_sample.unsupported_bindings.push(unsupported(
            BindingSourceKind::TableSrv,
            0,
            v1::UnsupportedBindingReason::UnsupportedImageFormat,
        ));
        assert_eq!(reason(unsupported_sample), Some(ExclusionReason::HasUnsupportedBindings));
        let mut gs = cs_sample(DispatchKind::Draw, vec![3, 1, 0, 0], Vec::new());
        gs.stages[0].stage = ShaderStageKind::Geometry as i32;
        assert_eq!(reason(gs), Some(ExclusionReason::UnsupportedStageCombo));
        assert_eq!(reason(cs_sample(DispatchKind::Draw, vec![3, 1, 0, 0], Vec::new())), Some(ExclusionReason::UnsupportedDispatchKind));
        assert_eq!(reason(cs_sample(DispatchKind::Dispatch, vec![1, 1], Vec::new())), Some(ExclusionReason::UnsupportedDispatchKind));
        let mut missing = cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], Vec::new());
        missing.stages[0].shader_hash_id = 4;
        assert_eq!(reason(missing), Some(ExclusionReason::MissingShaderOrCatalogEntry));
        assert_eq!(reason(cs_sample(DispatchKind::Dispatch, vec![70_000, 1, 1, 2, 65_535, 0, 0], Vec::new())), None);
        assert_eq!(reason(cs_sample(DispatchKind::Dispatch, vec![70_000, 1, 1, 3, 65_535, 0, 0], Vec::new())), Some(ExclusionReason::UnsupportedDispatchKind));
    }

    #[test]
    fn stage1_case_ids_are_deterministic_per_stage_tuple() {
        let s = || (cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], Vec::new()), vec![uav_out()]);
        let cap = loaded(Vec::new(), vec![s(), s()]);
        let out = run_stage1(&cap, &pipeline_catalog(&[]));
        let ids: Vec<String> = out.candidates.iter().map(|c| c.case_id.0.clone()).collect();
        assert_eq!(ids, [format!("cap0:cs.{:016x}#0", cs_hash()), format!("cap0:cs.{:016x}#1", cs_hash())]);
        assert_eq!(out.candidates[1].capture_sample_ordinal, 1);
    }

    fn finalize_compute(
        sample: v1::PipelineInputSample,
        bindings: Vec<Blobbed>,
        tweak: impl Fn(&mut TranslatedStageRequirements),
        profiles: BTreeMap<TargetId, TargetDeviceProfile>,
    ) -> Result<SampleDisposition, Vec<String>> {
        let plan = compute_plan(sample, bindings, tweak, profiles)?;
        Ok(plan.dispositions.into_values().next().unwrap())
    }

    fn compute_plan(
        sample: v1::PipelineInputSample,
        bindings: Vec<Blobbed>,
        tweak: impl Fn(&mut TranslatedStageRequirements),
        profiles: BTreeMap<TargetId, TargetDeviceProfile>,
    ) -> Result<FrozenCoveragePlan, Vec<String>> {
        compute_plan_mode(sample, bindings, tweak, profiles, ReplayMode::Acceptance)
    }

    fn compute_plan_mode(
        sample: v1::PipelineInputSample,
        bindings: Vec<Blobbed>,
        tweak: impl Fn(&mut TranslatedStageRequirements),
        profiles: BTreeMap<TargetId, TargetDeviceProfile>,
        mode: ReplayMode,
    ) -> Result<FrozenCoveragePlan, Vec<String>> {
        let cap = loaded(vec![header(&[])], vec![(sample, bindings)]);
        let pipelines = pipeline_catalog(&[]);
        let stage1 = stage1_filter_captures_for_mode(&[("cap0", &cap)], &shader_catalog(), &pipelines, mode);
        let mut r = requirements(StageRole::Compute, cs_hash());
        tweak(&mut r);
        let translated = stage1
            .candidates
            .iter()
            .flat_map(|c| REQUIRED_TARGETS.map(|t| ((c.case_id.clone(), t), ok_set(vec![r.clone()]))))
            .collect();
        stage2_finalize_coverage_for_mode(&stage1, &[("cap0", &cap)], &pipelines, &translated, &profiles, mode)
    }

    fn finalize_compute_mode(
        sample: v1::PipelineInputSample,
        bindings: Vec<Blobbed>,
        tweak: impl Fn(&mut TranslatedStageRequirements),
        mode: ReplayMode,
    ) -> Result<SampleDisposition, Vec<String>> {
        let plan = compute_plan_mode(sample, bindings, tweak, profiles(), mode)?;
        Ok(plan.dispositions.into_values().next().unwrap())
    }

    fn excluded(reason: ExclusionReason) -> Result<SampleDisposition, Vec<String>> {
        Ok(SampleDisposition::Excluded { reason })
    }

    fn is_admitted(d: &Result<SampleDisposition, Vec<String>>) -> bool {
        matches!(d, Ok(SampleDisposition::Admitted { .. }))
    }

    fn dispatch() -> v1::PipelineInputSample {
        cs_sample(DispatchKind::Dispatch, vec![4, 1, 1], Vec::new())
    }

    fn root_uav(r: &mut TranslatedStageRequirements) {
        r.root_bindings.push(RootBinding { kind: RootDescKind::Uav, slot: 0 });
    }

    mod on_records;

    #[test]
    fn stage2_admits_minimal_compute_and_freezes_plan() {
        let d = finalize_compute(dispatch(), vec![uav_out()], root_uav, profiles());
        assert_eq!(d, Ok(SampleDisposition::Admitted { stage_combo: StageCombo::Compute, dispatch_kind: "Dispatch".into() }));
    }

    #[test]
    fn hard_failure_is_fatal_and_unsupported_is_excluded() {
        let cap = loaded(Vec::new(), vec![(dispatch(), vec![uav_out()])]);
        let pipelines = pipeline_catalog(&[]);
        let stage1 = run_stage1(&cap, &pipelines);
        let id = stage1.candidates[0].case_id.clone();
        let mut translated: BTreeMap<(CaseId, TargetId), TranslationOutcome> = REQUIRED_TARGETS
            .into_iter()
            .map(|t| ((id.clone(), t), ok_set(vec![requirements(StageRole::Compute, cs_hash())])))
            .collect();
        translated.insert((id.clone(), TargetId::RadvW64), TranslationOutcome::HardFailure("boom".into()));
        let err = stage2_finalize_coverage(&stage1, &[("cap0", &cap)], &pipelines, &translated, &profiles()).unwrap_err();
        assert!(err.iter().any(|e| e.contains("boom")), "{err:?}");
        translated.insert((id.clone(), TargetId::RadvW64), TranslationOutcome::Unsupported("nope".into()));
        let plan = stage2_finalize_coverage(&stage1, &[("cap0", &cap)], &pipelines, &translated, &profiles()).unwrap();
        assert_eq!(plan.excluded_counts, BTreeMap::from([(ExclusionReason::ShaderTranslationUnsupported, 1)]));
        translated.remove(&(id, TargetId::RadvW32));
        assert!(stage2_finalize_coverage(&stage1, &[("cap0", &cap)], &pipelines, &translated, &profiles()).is_err());
    }

    #[test]
    fn required_bindings_must_be_captured_and_non_empty() {
        let empty = bare(buffer(ShaderStageKind::Compute, BindingSourceKind::RootSrv, 1, 0, 0x2000, 0, false));
        let need_srv = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.root_bindings.push(RootBinding { kind: RootDescKind::Srv, slot: 1 });
        };
        assert_eq!(finalize_compute(dispatch(), vec![uav_out(), empty], need_srv, profiles()), excluded(ExclusionReason::MissingRequiredBinding));
        let full = with_blob(buffer(ShaderStageKind::Compute, BindingSourceKind::RootSrv, 1, 0, 0x2000, 32, false), 3);
        assert!(is_admitted(&finalize_compute(dispatch(), vec![uav_out(), full], need_srv, profiles())));
        let need_table = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.required_table_slots.insert((2, 5));
        };
        assert_eq!(finalize_compute(dispatch(), vec![uav_out()], need_table, profiles()), excluded(ExclusionReason::MissingRequiredBinding));
    }

    #[test]
    fn proven_slots_allow_only_fixed_replay_slots() {
        let loop_report = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.proven_set0_slots = vec![(BIND_STORAGE_BUFFER, ProvenSlot::ExactConst(REPLAY_LOOP_REPORT_SLOT)), (0, ProvenSlot::ExactConst(REPLAY_VIEW_NULL))];
        };
        assert!(is_admitted(&finalize_compute(dispatch(), vec![uav_out()], loop_report, profiles())));
        let loop_on_image = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.proven_set0_slots = vec![(0, ProvenSlot::ExactConst(REPLAY_LOOP_REPORT_SLOT))];
        };
        assert_eq!(finalize_compute(dispatch(), vec![uav_out()], loop_on_image, profiles()), excluded(ExclusionReason::DynamicOrDirectHeapAccess));
        let bounded = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.proven_set0_slots = vec![(BIND_STORAGE_BUFFER, ProvenSlot::BoundedRange { min: 4, max: 9 })];
        };
        assert_eq!(finalize_compute(dispatch(), vec![uav_out()], bounded, profiles()), excluded(ExclusionReason::DynamicOrDirectHeapAccess));
        let live = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.proven_set0_slots = vec![(BIND_STORAGE_BUFFER, ProvenSlot::ExactConst(REPLAY_FIRST_LIVE_SLOT))];
        };
        assert_eq!(finalize_compute(dispatch(), vec![uav_out()], live, profiles()), excluded(ExclusionReason::DynamicOrDirectHeapAccess));
        for binding in [BIND_STORAGE_BUFFER, 0] {
            let heap_view = move |r: &mut TranslatedStageRequirements| {
                root_uav(r);
                r.proven_set0_slots = vec![(binding, ProvenSlot::ExactConst(REPLAY_HEAP_VIEW_SLOT))];
            };
            assert_eq!(
                finalize_compute(dispatch(), vec![uav_out()], heap_view, profiles()),
                excluded(ExclusionReason::DynamicOrDirectHeapAccess),
                "heap view slot is never independently reachable (binding {binding})"
            );
        }
    }

    #[test]
    fn writable_image_aliasing_groups_subresources_first() {
        let uav_slice = |slice| texture_sub(BindingSourceKind::TableUav, 0, 0, 0, slice, (8, 8), 1, 2);
        assert_eq!(check_writable_aliasing(&[uav_slice(0), uav_slice(1)]), Ok(()));
        let srv = texture_sub(BindingSourceKind::TableSrv, 0, 1, 0, 0, (8, 8), 1, 1);
        assert_eq!(check_writable_aliasing(&[uav_slice(0), uav_slice(1), srv.clone()]), Err(ExclusionReason::WritableResourceAliasing));
        assert_eq!(check_writable_aliasing(&[srv.clone(), texture_sub(BindingSourceKind::TableSrv, 0, 2, 0, 0, (8, 8), 1, 1)]), Ok(()));
        let rt = ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 8, 8);
        let ds = ps::attachment(BindingSourceKind::DepthTarget, 0, 40, 8, 8);
        assert_eq!(check_writable_aliasing(&[rt.clone(), ds.clone()]), Err(ExclusionReason::WritableResourceAliasing));
        assert_eq!(check_writable_aliasing(&[ds, srv]), Err(ExclusionReason::WritableResourceAliasing));
        assert_eq!(check_writable_aliasing(&[rt]), Ok(()));
    }

    #[test]
    fn typed_table_buffers_need_texel_buffer_support_on_every_target() {
        let typed = |source, k, fmt| {
            let mut b = buffer(ShaderStageKind::Compute, source, 2, k, 0x8000 + u64::from(k) * 0x100, 64, source == BindingSourceKind::TableUav);
            b.dxgi_format = fmt;
            b
        };
        let srv = typed(BindingSourceKind::TableSrv, 0, 42);
        let uav = typed(BindingSourceKind::TableUav, 1, 42);
        let raw = typed(BindingSourceKind::TableUav, 2, DXGI_R32_TYPELESS);
        let structured = typed(BindingSourceKind::TableSrv, 3, 0);
        let sample = |bindings: Vec<v1::BoundResourceInput>| v1::PipelineInputSample { bindings, ..dispatch() };
        let with = |uniform: bool, storage: bool| {
            let mut ps = profiles();
            let s = ps.get_mut(&TargetId::RadvW32).unwrap().format_support.get_mut(&vk::Format::R32_UINT.as_raw()).unwrap();
            s.uniform_texel = uniform;
            s.storage_texel = storage;
            ps
        };
        let check = |s: &v1::PipelineInputSample, ps: &BTreeMap<TargetId, TargetDeviceProfile>| {
            let all: Vec<&TargetDeviceProfile> = ps.values().collect();
            check_typed_buffer_formats(StageRole::Compute, s, &all)
        };
        let bad = Err(ExclusionReason::IncompatibleImageView);
        assert_eq!(check(&sample(vec![srv.clone(), uav.clone(), raw.clone(), structured.clone()]), &with(true, true)), Ok(()));
        assert_eq!(check(&sample(vec![srv.clone()]), &with(false, true)), bad);
        assert_eq!(check(&sample(vec![srv.clone()]), &with(true, false)), Ok(()), "an SRV needs no storage texel");
        assert_eq!(check(&sample(vec![uav.clone()]), &with(true, false)), bad);
        assert_eq!(check(&sample(vec![uav.clone()]), &with(false, true)), bad);
        assert_eq!(check(&sample(vec![raw, structured]), &with(false, false)), Ok(()), "raw and structured views are not texel buffers");
        let mut missing = profiles();
        missing.get_mut(&TargetId::Rtx4090W32).unwrap().format_support.remove(&vk::Format::R32_UINT.as_raw());
        assert_eq!(check(&sample(vec![srv.clone()]), &missing), bad);
        assert_eq!(check(&sample(vec![typed(BindingSourceKind::TableSrv, 4, 0xfff)]), &profiles()), bad);

        let reqs = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.required_table_slots.insert((2, 0));
        };
        let srv_blob = || with_blob(srv.clone(), 0x22);
        assert!(is_admitted(&finalize_compute(dispatch(), vec![uav_out(), srv_blob()], reqs, with(true, true))));
        assert_eq!(
            finalize_compute(dispatch(), vec![uav_out(), srv_blob()], reqs, with(false, true)),
            excluded(ExclusionReason::IncompatibleImageView)
        );
    }

    #[test]
    fn writable_buffer_aliasing_needs_known_disjoint_vas() {
        let uav = buffer(ShaderStageKind::Compute, BindingSourceKind::RootUav, 0, 0, 0x1000, 64, true);
        let srv = |va| buffer(ShaderStageKind::Compute, BindingSourceKind::RootSrv, 1, 0, va, 64, false);
        assert_eq!(check_writable_aliasing(&[uav.clone(), srv(0x1040)]), Ok(()));
        assert_eq!(check_writable_aliasing(&[uav.clone(), srv(0x1020)]), Err(ExclusionReason::WritableResourceAliasing));
        assert_eq!(check_writable_aliasing(&[uav.clone(), srv(0)]), Err(ExclusionReason::WritableResourceAliasing));
        assert_eq!(check_writable_aliasing(&[uav.clone(), uav.clone()]), Err(ExclusionReason::WritableResourceAliasing));
        assert_eq!(check_writable_aliasing(&[srv(0x1020), srv(0x1020)]), Ok(()), "read-only overlap is fine");
    }

    fn storage_image_reqs(r: &mut TranslatedStageRequirements) {
        r.required_table_slots.insert((0, 0));
        r.reflected_images.push(ReflectedImageAccess { binding: 1, dim: SPIRV_DIM_2D, arrayed: true, multisampled: false, sampled: SPIRV_STORAGE_IMAGE });
    }

    #[test]
    fn multi_slice_single_uav_image_is_admitted_end_to_end() {
        let subs = (0..2).flat_map(|slice| (0..2).map(move |mip| with_blob(texture_sub(BindingSourceKind::TableUav, 0, 0, mip, slice, (8, 4), 2, 2), 5)));
        let d = finalize_compute(dispatch(), subs.collect(), storage_image_reqs, profiles());
        assert!(is_admitted(&d), "{d:?}");
    }

    #[test]
    fn image_views_allow_nonzero_first_mip_and_must_be_complete() {
        let one = |mip, slice, mips| with_blob(texture_sub(BindingSourceKind::TableUav, 0, 0, mip, slice, (8, 4), mips, 1), 5);
        assert!(is_admitted(&finalize_compute(dispatch(), vec![one(1, 0, 1)], storage_image_reqs, profiles())));
        assert!(is_admitted(&finalize_compute(dispatch(), vec![one(1, 0, 2), one(2, 0, 2)], storage_image_reqs, profiles())));
        assert_eq!(finalize_compute(dispatch(), vec![one(1, 0, 2)], storage_image_reqs, profiles()), excluded(ExclusionReason::IncompatibleImageView), "mip 2 missing");
        assert_eq!(finalize_compute(dispatch(), vec![one(1, 0, 2), one(3, 0, 2)], storage_image_reqs, profiles()), excluded(ExclusionReason::IncompatibleImageView), "gapped mip range");
        assert_eq!(finalize_compute(dispatch(), vec![one(0, 0, 2)], storage_image_reqs, profiles()), excluded(ExclusionReason::IncompatibleImageView), "mip 1 missing");
        let mut wrong_pitch = texture_sub(BindingSourceKind::TableUav, 0, 0, 0, 0, (8, 4), 1, 1);
        wrong_pitch.row_pitch = 64;
        assert_eq!(finalize_compute(dispatch(), vec![with_blob(wrong_pitch, 5)], storage_image_reqs, profiles()), excluded(ExclusionReason::IncompatibleImageView));
        let no_3d = |r: &mut TranslatedStageRequirements| {
            r.required_table_slots.insert((0, 0));
            r.reflected_images.push(ReflectedImageAccess { binding: 1, dim: SPIRV_DIM_3D, arrayed: false, multisampled: false, sampled: SPIRV_STORAGE_IMAGE });
        };
        assert_eq!(finalize_compute(dispatch(), vec![one(0, 0, 1)], no_3d, profiles()), excluded(ExclusionReason::IncompatibleImageView), "view type mismatch");
        let mut no_storage = profiles();
        no_storage.get_mut(&TargetId::RadvW32).unwrap().format_support.get_mut(&vk::Format::R8G8B8A8_UNORM.as_raw()).unwrap().storage = false;
        assert_eq!(finalize_compute(dispatch(), vec![one(0, 0, 1)], storage_image_reqs, no_storage), excluded(ExclusionReason::IncompatibleImageView));
        assert!(is_admitted(&finalize_compute(dispatch(), vec![one(0, 0, 1)], storage_image_reqs, profiles())));
    }

    #[test]
    fn uav_plus_srv_images_excluded_end_to_end() {
        let uav = with_blob(texture_sub(BindingSourceKind::TableUav, 0, 0, 0, 0, (8, 4), 1, 1), 5);
        let srv = with_blob(texture_sub(BindingSourceKind::TableSrv, 0, 1, 0, 0, (8, 4), 1, 1), 6);
        assert_eq!(finalize_compute(dispatch(), vec![uav, srv], storage_image_reqs, profiles()), excluded(ExclusionReason::WritableResourceAliasing));
    }

    fn view_data(r: &mut TranslatedStageRequirements, root: RootType, slot: u8, dword: u32, index: u32) {
        r.user_data.push(UserData { index, slot, root, dword });
        r.user_data_dwords = r.user_data_dwords.max(index + 1);
    }

    fn group_base_at(index: u32) -> impl Fn(&mut TranslatedStageRequirements) {
        move |r| {
            root_uav(r);
            view_data(r, RootType::Other(USER_GROUP_BASE), 0, 0, index);
        }
    }

    #[test]
    fn user_data_provenance_is_fail_closed() {
        let consts = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            view_data(r, RootType::Constants, 2, 1, 0);
            r.native_layout_indices.insert((NATIVE_LAYOUT_CONSTANTS, 2, 1), 0);
        };
        let sample = |ud: Vec<u32>| cs_sample(DispatchKind::Dispatch, vec![4, 1, 1], ud);
        assert!(is_admitted(&finalize_compute(sample(vec![7]), vec![uav_out()], consts, profiles())));
        let wrong_index = |r: &mut TranslatedStageRequirements| {
            consts(r);
            r.native_layout_indices.insert((NATIVE_LAYOUT_CONSTANTS, 2, 1), 1);
        };
        assert_eq!(finalize_compute(sample(vec![7]), vec![uav_out()], wrong_index, profiles()), excluded(ExclusionReason::UserDataProvenanceMismatch));
        let wrong_tag = |r: &mut TranslatedStageRequirements| {
            consts(r);
            r.native_layout_indices = BTreeMap::from([((NATIVE_LAYOUT_TABLE, 2, 1), 0)]);
        };
        assert_eq!(finalize_compute(sample(vec![7]), vec![uav_out()], wrong_tag, profiles()), excluded(ExclusionReason::UserDataProvenanceMismatch));
        assert_eq!(finalize_compute(sample(vec![7, 0]), vec![uav_out()], consts, profiles()), excluded(ExclusionReason::UserDataProvenanceMismatch), "length mismatch");
        let unlisted = |r: &mut TranslatedStageRequirements| {
            consts(r);
            r.user_data_dwords = 2;
        };
        assert!(is_admitted(&finalize_compute(sample(vec![7, 0]), vec![uav_out()], unlisted, profiles())));
        assert_eq!(finalize_compute(sample(vec![7, 9]), vec![uav_out()], unlisted, profiles()), excluded(ExclusionReason::UserDataProvenanceMismatch));
        let mut bad_inline = sample(vec![7]);
        bad_inline.stages[0].inline_dwords = 0;
        assert_eq!(finalize_compute(bad_inline, vec![uav_out()], consts, profiles()), excluded(ExclusionReason::UserDataProvenanceMismatch));

        let bias = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            view_data(r, RootType::Other(USER_VIEW_BIAS), 0, 0, 0);
        };
        assert_eq!(finalize_compute(sample(vec![0]), vec![uav_out()], bias, profiles()), excluded(ExclusionReason::UserDataProvenanceMismatch));
        let group_base = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            view_data(r, RootType::Other(USER_GROUP_BASE), 0, 0, 0);
        };
        assert!(is_admitted(&finalize_compute(sample(vec![0]), vec![uav_out()], group_base, profiles())));
        for kind in [USER_VIEW_ADDRESS, USER_MEMORY_BASE, USER_RTAS, 0x1ff] {
            let other = move |r: &mut TranslatedStageRequirements| {
                root_uav(r);
                view_data(r, RootType::Other(kind), 0, 0, 0);
            };
            assert_eq!(finalize_compute(sample(vec![0]), vec![uav_out()], other, profiles()), excluded(ExclusionReason::UnsupportedShaderFeature), "{kind:#x}");
        }
    }

    #[test]
    fn quad_mask_user_data_is_pixel_only_and_bounded() {
        let mut r = requirements(StageRole::Pixel, ps_hash());
        view_data(&mut r, RootType::Other(USER_QUAD_MASK), 0, 0, 0);
        let mut sample = ps::draw_sample(Vec::new(), DispatchKind::Draw, vec![3, 1, 0, 0]);
        sample.stages[1].user_data = vec![0xf];
        sample.stages[1].inline_dwords = 1;
        assert_eq!(check_user_data(StageRole::Pixel, &r, &sample), Ok(()));
        sample.quad_bits = 0x10;
        assert_eq!(check_user_data(StageRole::Pixel, &r, &sample), Err(ExclusionReason::UserDataProvenanceMismatch));
        let mut cs = requirements(StageRole::Compute, cs_hash());
        view_data(&mut cs, RootType::Other(USER_QUAD_MASK), 0, 0, 0);
        assert_eq!(
            check_user_data(StageRole::Compute, &cs, &cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], vec![0])),
            Err(ExclusionReason::UserDataProvenanceMismatch)
        );
    }

    #[test]
    fn buffer_shift_proof_with_shifts_table() {
        let table_srv = |va, offset| {
            let mut b = buffer(ShaderStageKind::Compute, BindingSourceKind::TableSrv, 1, 0, va, 64, false);
            b.byte_offset = offset;
            with_blob(b, 9)
        };
        let structured = |stride: u32| {
            move |r: &mut TranslatedStageRequirements| {
                root_uav(r);
                r.required_table_slots.insert((1, 0));
                r.structured_strides.insert((1, 0), stride);
                r.uses_shifts_table = true;
            }
        };
        assert!(is_admitted(&finalize_compute(dispatch(), vec![uav_out(), table_srv(0x4000, 32)], structured(16), profiles())));
        assert_eq!(finalize_compute(dispatch(), vec![uav_out(), table_srv(0x4004, 36)], structured(16), profiles()), excluded(ExclusionReason::UnprovenBufferShift));
        assert_eq!(finalize_compute(dispatch(), vec![uav_out(), table_srv(0x4000, 32)], structured(12), profiles()), excluded(ExclusionReason::UnprovenBufferShift));
        assert_eq!(finalize_compute(dispatch(), vec![uav_out(), table_srv(0x4000, 32)], structured(6), profiles()), excluded(ExclusionReason::MissingBufferStride));
        let no_stride = |shifts: bool, strides: bool| {
            move |r: &mut TranslatedStageRequirements| {
                root_uav(r);
                r.required_table_slots.insert((1, 0));
                r.uses_shifts_table = shifts;
                r.uses_strides_table = strides;
            }
        };
        assert_eq!(
            finalize_compute(dispatch(), vec![uav_out(), table_srv(0x4000, 32)], no_stride(false, true), profiles()),
            excluded(ExclusionReason::MissingBufferStride),
        );
        assert_eq!(
            finalize_compute(dispatch(), vec![uav_out(), table_srv(0x4000, 32)], no_stride(true, true), profiles()),
            excluded(ExclusionReason::MissingBufferStride),
        );
        assert_eq!(
            finalize_compute(dispatch(), vec![uav_out(), table_srv(0x4000, 32)], no_stride(true, false), profiles()),
            excluded(ExclusionReason::UnprovenBufferShift),
        );
        assert!(is_admitted(&finalize_compute(dispatch(), vec![uav_out(), table_srv(0x4000, 32)], no_stride(false, false), profiles())));
        let raw_srv = || {
            let mut b = buffer(ShaderStageKind::Compute, BindingSourceKind::TableSrv, 1, 0, 0x4000, 64, false);
            b.byte_offset = 32;
            b.dxgi_format = DXGI_R32_TYPELESS;
            with_blob(b, 9)
        };
        assert_eq!(finalize_compute(dispatch(), vec![uav_out(), raw_srv()], no_stride(true, false), profiles()), excluded(ExclusionReason::UnprovenBufferShift));
        assert!(is_admitted(&finalize_compute(dispatch(), vec![uav_out(), raw_srv()], no_stride(false, false), profiles())));
        let unrequired = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.uses_shifts_table = true;
        };
        assert!(is_admitted(&finalize_compute(dispatch(), vec![uav_out(), table_srv(0x4000, 32)], unrequired, profiles())));
    }

    #[test]
    fn prove_buffer_shift_never_bypasses_raw_windows() {
        let prove = |source, fmt, offset, len, va, stride, shifts, strides| {
            prove_buffer_shift(source, fmt, offset, len, va, stride, shifts, strides, None)
        };
        let (srv, uav) = (BindingSourceKind::TableSrv, BindingSourceKind::TableUav);
        let unproven = Err(ExclusionReason::UnprovenBufferShift);
        assert_eq!(prove(srv, DXGI_R32_TYPELESS, 0, 64, 0x4000, None, true, false), unproven, "16-aligned raw window still unproven");
        assert_eq!(prove(uav, DXGI_R32_TYPELESS, 16, 32, 0, Some(16), true, true), unproven);
        assert_eq!(prove(srv, DXGI_R32_TYPELESS, 4, 36, 0x4004, None, false, false), Ok((0, 1)));
        assert_eq!(prove(BindingSourceKind::TableCbv, 0, 4, 36, 0x4004, None, true, true), Ok((0, 0)));
        assert_eq!(prove(srv, 42, 4, 36, 0x4004, None, true, true), Ok((0, 4)), "typed views use the texel stride");
        assert_eq!(prove(srv, 0xfff, 0, 64, 0, None, false, false), Err(ExclusionReason::MissingBufferStride));
        assert_eq!(prove(srv, 0, 0, 36, 0x4004, Some(16), true, true), Ok((4, 16)), "shift = byte_len % 16 and matches the VA");
        assert_eq!(prove(srv, 0, 0, 36, 0, Some(32), false, true), Ok((4, 32)), "unknown VA defers to byte_len");
        assert_eq!(prove(srv, 0, 0, 36, 0x4008, Some(16), true, true), unproven, "VA remainder disagrees");
        assert_eq!(prove(srv, 0, 16, 34, 0, Some(16), true, true), unproven, "shift not dword aligned");
        assert_eq!(prove(srv, 0, 8, 64, 0, Some(16), true, true), unproven, "view offset not 16-aligned");
        assert_eq!(prove(srv, 0, 0, 0, 0, Some(16), false, true), unproven, "empty window");
        assert_eq!(prove(srv, 0, 4, 36, 0x4004, Some(12), false, true), Ok((0, 12)));
        assert_eq!(prove(srv, 0, 0, 36, 0, Some(12), true, true), unproven);
        assert_eq!(prove(srv, 0, 0, 64, 0, None, false, true), Err(ExclusionReason::MissingBufferStride));
        assert_eq!(prove(srv, 0, 0, 64, 0, None, true, true), Err(ExclusionReason::MissingBufferStride));
        assert_eq!(prove(srv, 0, 0, 64, 0, None, true, false), unproven);
        assert_eq!(prove(srv, 0, 0, 64, 0, None, false, false), Ok((0, 1)));
        for stride in [Some(0), Some(6)] {
            assert_eq!(prove(srv, 0, 0, 64, 0, stride, false, false), Err(ExclusionReason::MissingBufferStride), "{stride:?}");
        }
    }

    #[test]
    fn features_outputs_and_device_limits() {
        assert_eq!(finalize_compute(dispatch(), vec![uav_out()], |r| { root_uav(r); r.uses_rtas = true; }, profiles()), excluded(ExclusionReason::UnsupportedShaderFeature));
        assert_eq!(finalize_compute(dispatch(), vec![uav_out()], |r| { root_uav(r); r.dynamic_heap_unsafe = true; }, profiles()), excluded(ExclusionReason::DynamicOrDirectHeapAccess));
        assert_eq!(finalize_compute(dispatch(), vec![uav_out()], |r| { root_uav(r); r.uses_dynamic_sampler_heap = true; }, profiles()), excluded(ExclusionReason::UnsupportedDynamicSampler));
        let srv_only = with_blob(buffer(ShaderStageKind::Compute, BindingSourceKind::RootSrv, 1, 0, 0x2000, 32, false), 3);
        assert_eq!(finalize_compute(dispatch(), vec![srv_only], |_| {}, profiles()), excluded(ExclusionReason::NoObservableOutputs));
        let unreq_table_uav = || with_blob(buffer(ShaderStageKind::Compute, BindingSourceKind::TableUav, 1, 0, 0x3000, 64, true), 4);
        assert_eq!(
            finalize_compute(dispatch(), vec![unreq_table_uav()], |_| {}, profiles()),
            excluded(ExclusionReason::NoObservableOutputs),
            "unrequired TableUav omitted by ABI cannot satisfy NoObservableOutputs"
        );
        let req_table_uav = |r: &mut TranslatedStageRequirements| {
            r.required_table_slots.insert((1, 0));
            r.structured_strides.insert((1, 0), 16);
        };
        assert!(is_admitted(&finalize_compute(dispatch(), vec![unreq_table_uav()], req_table_uav, profiles())));
        let sampler = bare(v1::BoundResourceInput {
            stage: ShaderStageKind::Compute as i32,
            source: BindingSourceKind::TableSampler as i32,
            resource_kind: ResourceKind::Sampler as i32,
            ..Default::default()
        });
        assert_eq!(finalize_compute(dispatch(), vec![uav_out(), sampler], root_uav, profiles()), excluded(ExclusionReason::UnsupportedBindingKind));

        let mut small = profiles();
        small.get_mut(&TargetId::RadvW64).unwrap().max_compute_work_group_count = [3, 65_535, 65_535];
        assert_eq!(finalize_compute(dispatch(), vec![uav_out()], root_uav, small.clone()), excluded(ExclusionReason::ExceedsDeviceLimits));
        assert_eq!(finalize_compute(dispatch(), vec![uav_out()], |r| { root_uav(r); r.shared_memory_bytes = 1 << 20; }, profiles()), excluded(ExclusionReason::ExceedsDeviceLimits));
        assert_eq!(finalize_compute(dispatch(), vec![uav_out()], |r| { root_uav(r); r.compute_workgroup_size = Some([64, 32, 1]); }, profiles()), excluded(ExclusionReason::ExceedsDeviceLimits));
        let split = cs_sample(DispatchKind::DispatchIndirect, vec![2, 12, 1, 0, 1, 2, 65_535, 0, 0], vec![0]);
        assert!(is_admitted(&finalize_compute(split.clone(), vec![indirect_args(&[[70_000, 1, 1]], 12), uav_out()], group_base_at(0), profiles())));
        let mut narrow = profiles();
        narrow.get_mut(&TargetId::Rtx4090W32).unwrap().max_compute_work_group_count = [60_000, 65_535, 65_535];
        assert_eq!(finalize_compute(split, vec![indirect_args(&[[70_000, 1, 1]], 12), uav_out()], group_base_at(0), narrow), excluded(ExclusionReason::ExceedsDeviceLimits), "per-part split limit");
        let direct = cs_sample(DispatchKind::DispatchIndirect, vec![2, 12, 1, 0, 1], Vec::new());
        assert_eq!(finalize_compute(direct, vec![indirect_args(&[[70_000, 1, 1]], 12), uav_out()], root_uav, profiles()), excluded(ExclusionReason::ExceedsDeviceLimits));
    }

    fn admitted_dispatch(plan: Result<FrozenCoveragePlan, Vec<String>>) -> ValidatedDispatch {
        let plan = plan.unwrap();
        assert_eq!(plan.admitted.len(), 1, "{:?}", plan.dispositions);
        plan.admitted[0].validated_dispatch.clone()
    }

    #[test]
    fn split_dispatches_validate_group_base_and_freeze_the_dispatch() {
        let args = || indirect_args(&[[70_000, 1, 1]], 12);
        let split_indirect = |max: u32, dword: u32, bda: u32| {
            cs_sample(DispatchKind::DispatchIndirect, vec![2, 12, max, 0, 1, 2, 65_535, dword, bda], vec![0, 0])
        };
        assert_eq!(
            admitted_dispatch(compute_plan(split_indirect(1, 1, 0), vec![args(), uav_out()], group_base_at(1), profiles())),
            ValidatedDispatch::ComputeIndirectSplit {
                stride: 12,
                parts: 2,
                part_size: 65_535,
                dword: 1,
                uses_bda: false,
                precomputed_parts: vec![[65_535, 1, 1], [4_465, 1, 1]],
            }
        );
        let two = indirect_args(&[[70_000, 1, 1], [1, 1, 1]], 12);
        assert_eq!(
            finalize_compute(split_indirect(2, 1, 0), vec![two, uav_out()], group_base_at(1), profiles()),
            excluded(ExclusionReason::UnsupportedIndirectArgs),
            "split indirect needs exactly one record"
        );
        let mismatch = excluded(ExclusionReason::UserDataProvenanceMismatch);
        assert_eq!(finalize_compute(split_indirect(1, 0, 0), vec![args(), uav_out()], group_base_at(1), profiles()), mismatch, "wrong dword");
        assert_eq!(finalize_compute(split_indirect(1, 1, 1), vec![args(), uav_out()], group_base_at(1), profiles()), mismatch, "bda without spill");
        let undeclared = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.user_data_dwords = 2;
        };
        assert_eq!(finalize_compute(split_indirect(1, 1, 0), vec![args(), uav_out()], undeclared, profiles()), mismatch, "no USER_GROUP_BASE");
        let spilled = |r: &mut TranslatedStageRequirements| {
            group_base_at(1)(r);
            r.uses_bda_user_data = true;
        };
        assert_eq!(finalize_compute(split_indirect(1, 1, 0), vec![args(), uav_out()], spilled, profiles()), mismatch, "spilled shader without bda");
        assert!(matches!(
            admitted_dispatch(compute_plan(split_indirect(1, 1, 1), vec![args(), uav_out()], spilled, profiles())),
            ValidatedDispatch::ComputeIndirectSplit { uses_bda: true, dword: 1, .. }
        ));

        let split_direct = |dword: u32| cs_sample(DispatchKind::Dispatch, vec![70_000, 1, 1, 2, 65_535, dword, 0], vec![0, 0]);
        assert_eq!(
            admitted_dispatch(compute_plan(split_direct(1), vec![uav_out()], group_base_at(1), profiles())),
            ValidatedDispatch::ComputeSplit { groups: [70_000, 1, 1], parts: 2, part_size: 65_535, dword: 1, uses_bda: false }
        );
        assert_eq!(finalize_compute(split_direct(0), vec![uav_out()], group_base_at(1), profiles()), mismatch);
        assert_eq!(
            admitted_dispatch(compute_plan(dispatch(), vec![uav_out()], root_uav, profiles())),
            ValidatedDispatch::ComputeDirect { groups: [4, 1, 1] }
        );
        let direct = cs_sample(DispatchKind::DispatchIndirect, vec![2, 12, 1, 0, 1], Vec::new());
        assert_eq!(
            admitted_dispatch(compute_plan(direct, vec![indirect_args(&[[4, 1, 1]], 12), uav_out()], root_uav, profiles())),
            ValidatedDispatch::ComputeIndirectDirect { stride: 12, count: 1 }
        );
    }

    #[test]
    fn group_base_bda_mode_matches_translator_exactly() {
        let mismatch = Err(ExclusionReason::UserDataProvenanceMismatch);
        let mut r = requirements(StageRole::Compute, cs_hash());
        view_data(&mut r, RootType::Other(USER_GROUP_BASE), 0, 0, INLINE_USER_DATA_CS);
        for recorded in 0..=2 {
            assert_eq!(check_group_base(&r, INLINE_USER_DATA_CS, recorded), mismatch, "non-BDA translator never spills past the inline cap ({recorded})");
        }
        r.uses_bda_user_data = true;
        assert_eq!(check_group_base(&r, INLINE_USER_DATA_CS, 1), Ok(true), "a dword past the inline cap spills");
        assert_eq!(check_group_base(&r, INLINE_USER_DATA_CS, 0), mismatch);
        assert_eq!(check_group_base(&r, INLINE_USER_DATA_CS, 2), mismatch);

        let mut inline = requirements(StageRole::Compute, cs_hash());
        view_data(&mut inline, RootType::Other(USER_GROUP_BASE), 0, 0, 1);
        assert_eq!(check_group_base(&inline, 1, 0), Ok(false));
        assert_eq!(check_group_base(&inline, 1, 1), mismatch, "recorded bda must equal the translator's mode");
        inline.uses_bda_user_data = true;
        assert_eq!(check_group_base(&inline, 1, 1), Ok(true));
        assert_eq!(check_group_base(&inline, 1, 0), mismatch);
    }

    #[test]
    fn split_dispatch_past_inline_cap_requires_translator_bda() {
        let at_cap = group_base_at(INLINE_USER_DATA_CS);
        let split = |bda: u32| {
            cs_sample(DispatchKind::Dispatch, vec![70_000, 1, 1, 2, 65_535, INLINE_USER_DATA_CS, bda], vec![0; INLINE_USER_DATA_CS as usize + 1])
        };
        let mismatch = excluded(ExclusionReason::UserDataProvenanceMismatch);
        assert_eq!(finalize_compute(split(1), vec![uav_out()], &at_cap, profiles()), mismatch, "translator without bda cannot spill");
        assert_eq!(finalize_compute(split(0), vec![uav_out()], &at_cap, profiles()), mismatch);
        let bda = |r: &mut TranslatedStageRequirements| {
            at_cap(r);
            r.uses_bda_user_data = true;
        };
        assert!(matches!(
            admitted_dispatch(compute_plan(split(1), vec![uav_out()], bda, profiles())),
            ValidatedDispatch::ComputeSplit { uses_bda: true, dword: INLINE_USER_DATA_CS, .. }
        ));
    }

    #[test]
    fn duplicate_buffer_binding_keys_fail_closed() {
        let srv = |va: u64| with_blob(buffer(ShaderStageKind::Compute, BindingSourceKind::RootSrv, 3, 0, va, 16, false), 4);
        assert_eq!(
            finalize_compute(dispatch(), vec![uav_out(), srv(0x6000), srv(0x7000)], root_uav, profiles()),
            excluded(ExclusionReason::MissingRequiredBinding)
        );
        let twin_uav = with_blob(buffer(ShaderStageKind::Compute, BindingSourceKind::RootUav, 0, 0, 0x9000, 64, true), 0x22);
        assert_eq!(
            finalize_compute(dispatch(), vec![uav_out(), twin_uav], root_uav, profiles()),
            excluded(ExclusionReason::WritableResourceAliasing)
        );
        let other_offset = with_blob(buffer(ShaderStageKind::Compute, BindingSourceKind::RootSrv, 3, 1, 0x7000, 16, false), 4);
        assert!(is_admitted(&finalize_compute(dispatch(), vec![uav_out(), srv(0x6000), other_offset], root_uav, profiles())));
    }

    #[test]
    fn loop_instrumentation_only_gates_admitted_samples() {
        let missing_uav = || vec![bare(buffer(ShaderStageKind::Compute, BindingSourceKind::RootSrv, 1, 0, 0x2000, 0, false))];
        let cap = loaded(vec![header(&[])], vec![(dispatch(), vec![uav_out()]), (dispatch(), missing_uav())]);
        let pipelines = pipeline_catalog(&[]);
        let stage1 = run_stage1(&cap, &pipelines);
        let mut r = requirements(StageRole::Compute, cs_hash());
        root_uav(&mut r);
        r.verified_loop_cap_guards = BTreeSet::from([super::super::translate::stage_loop_limit(StageRole::Compute)]);
        r.has_loop_backedge = true;
        let translated: BTreeMap<(CaseId, TargetId), TranslationOutcome> = stage1
            .candidates
            .iter()
            .flat_map(|c| REQUIRED_TARGETS.map(|t| ((c.case_id.clone(), t), ok_set(vec![r.clone()]))))
            .collect();
        let err = finalize_coverage(&stage1, &[("cap0", &cap)], &pipelines, &translated, &profiles(), true).unwrap_err();
        assert_eq!(err.len(), 1, "only the admitted sample is checked: {err:?}");
        assert!(err[0].contains("#0") && err[0].contains("loop back-edge"), "{err:?}");

        let excluded_only = loaded(vec![header(&[])], vec![(dispatch(), missing_uav())]);
        let stage1 = run_stage1(&excluded_only, &pipelines);
        let translated: BTreeMap<(CaseId, TargetId), TranslationOutcome> = stage1
            .candidates
            .iter()
            .flat_map(|c| REQUIRED_TARGETS.map(|t| ((c.case_id.clone(), t), ok_set(vec![r.clone()]))))
            .collect();
        let plan = finalize_coverage(&stage1, &[("cap0", &excluded_only)], &pipelines, &translated, &profiles(), true).unwrap();
        assert!(plan.admitted.is_empty());
        assert_eq!(plan.excluded_counts.values().sum::<usize>(), 1, "an excluded sample never aborts coverage");
        assert!(finalize_coverage(&stage1, &[("cap0", &excluded_only)], &pipelines, &translated, &profiles(), false).is_ok());
    }

    #[test]
    fn every_replay_buffer_binding_needs_its_blob() {
        let ok = with_blob(buffer(ShaderStageKind::Compute, BindingSourceKind::RootSrv, 3, 0, 0x6000, 16, false), 4);
        assert!(is_admitted(&finalize_compute(dispatch(), vec![uav_out(), ok], root_uav, profiles())), "unrequired but captured");
        let unread_empty = bare(buffer(ShaderStageKind::Compute, BindingSourceKind::TableSrv, 3, 1, 0x6000, 0, false));
        assert_eq!(finalize_compute(dispatch(), vec![uav_out(), unread_empty], root_uav, profiles()), excluded(ExclusionReason::MissingRequiredBinding));
        let mut orphan = buffer(ShaderStageKind::Compute, BindingSourceKind::RootSrv, 3, 0, 0x6000, 16, false);
        orphan.blob_sha256 = vec![0xee; 32];
        let mut orphan_sample = dispatch();
        orphan_sample.bindings.push(orphan);
        let empty_cap = loaded(Vec::new(), Vec::new());
        let empty_inputs = empty_cap.validated_inputs().unwrap();
        assert_eq!(
            check_replay_buffer_blobs(&orphan_sample, &empty_inputs),
            Err(ExclusionReason::MissingRequiredBinding),
            "unresolvable blob"
        );

        let rt = || bare(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32));
        let target = vec![ps::semantic("SV_Target", 0, IO_KIND_TARGET, 0)];
        let empty_vb = bare(buffer(ShaderStageKind::Vertex, BindingSourceKind::VertexBuffer, 0, 0, 0x10_000, 0, false));
        let plan = gfx_case(ps::color_pso(&[28]), vec![rt(), empty_vb], target.clone()).unwrap();
        assert_eq!(plan.excluded_counts, BTreeMap::from([(ExclusionReason::MissingRequiredBinding, 1)]));
        let mut empty_ib = buffer(ShaderStageKind::Vertex, BindingSourceKind::IndexBuffer, 0, 0, 0x20_000, 0, false);
        empty_ib.dxgi_format = DXGI_R16_UINT;
        let plan = gfx_case(ps::color_pso(&[28]), vec![rt(), bare(empty_ib)], target.clone()).unwrap();
        assert_eq!(plan.excluded_counts, BTreeMap::from([(ExclusionReason::MissingRequiredBinding, 1)]));
        let vb = with_blob(buffer(ShaderStageKind::Vertex, BindingSourceKind::VertexBuffer, 0, 0, 0x10_000, 12, false), 1);
        assert_eq!(gfx_case(ps::color_pso(&[28]), vec![rt(), vb], target).unwrap().admitted.len(), 1);
    }

    #[test]
    fn descriptor_layout_limits_cover_all_three_sets() {
        let base = profile(TargetId::RadvW64);
        assert_eq!(check_descriptor_layout_limits(&base, 2, 3, 8), Ok(()));
        let over = Err(ExclusionReason::ExceedsDeviceLimits);
        let exact = |tweak: fn(&mut TargetDeviceProfile, u32), at: u32, s0: usize, ps: usize, rts: u32| {
            let mut p = base.clone();
            tweak(&mut p, at);
            let fits = check_descriptor_layout_limits(&p, s0, ps, rts);
            tweak(&mut p, at - 1);
            (fits, check_descriptor_layout_limits(&p, s0, ps, rts))
        };
        let cases: [(&str, fn(&mut TargetDeviceProfile, u32), u32); 11] = [
            ("push constants", |p, v| p.max_push_constants_size = v, 128),
            ("bound sets", |p, v| p.max_bound_descriptor_sets = v, 3),
            ("stage sampled", |p, v| p.max_per_stage_sampled_images = v, 514),
            ("stage storage images", |p, v| p.max_per_stage_storage_images = v, 514),
            ("stage storage buffers", |p, v| p.max_per_stage_storage_buffers = v, 257),
            ("stage samplers", |p, v| p.max_per_stage_samplers = v, 2048 + 3),
            ("stage resources", |p, v| p.max_per_stage_resources = v, 514 + 514 + 257 + 4),
            ("set sampled", |p, v| p.max_descriptor_set_sampled_images = v, 514),
            ("set storage images", |p, v| p.max_descriptor_set_storage_images = v, 514),
            ("set storage buffers", |p, v| p.max_descriptor_set_storage_buffers = v, 257),
            ("set samplers", |p, v| p.max_descriptor_set_samplers = v, 2048 + 2 + 3),
        ];
        for (name, tweak, at) in cases {
            assert_eq!(exact(tweak, at, 2, 3, 4), (Ok(()), over), "{name}");
        }
        let mut small = profiles();
        small.get_mut(&TargetId::RadvW32).unwrap().max_per_stage_sampled_images = 513;
        assert_eq!(finalize_compute(dispatch(), vec![uav_out()], root_uav, small), excluded(ExclusionReason::ExceedsDeviceLimits));
        let mut small = profiles();
        small.get_mut(&TargetId::Rtx4090W32).unwrap().max_per_stage_storage_images = 513;
        assert_eq!(finalize_compute(dispatch(), vec![uav_out()], root_uav, small), excluded(ExclusionReason::ExceedsDeviceLimits));
        let mut small = profiles();
        small.get_mut(&TargetId::RadvW64).unwrap().max_per_stage_resources = 514 + 514 + 256;
        assert_eq!(finalize_compute(dispatch(), vec![uav_out()], root_uav, small), excluded(ExclusionReason::ExceedsDeviceLimits));
    }

    #[test]
    fn uav_read_through_sampled_binding_needs_sampled_support() {
        let one = || with_blob(texture_sub(BindingSourceKind::TableUav, 0, 0, 0, 0, (8, 4), 1, 1), 5);
        let sampled_uav = |r: &mut TranslatedStageRequirements| {
            storage_image_reqs(r);
            r.table_image_usages.insert((0, 0), ImageBindingUsage { sampled: true, storage: true });
        };
        let mut no_sampled = profiles();
        no_sampled.get_mut(&TargetId::RadvW64).unwrap().format_support.get_mut(&vk::Format::R8G8B8A8_UNORM.as_raw()).unwrap().sampled = false;
        assert_eq!(finalize_compute(dispatch(), vec![one()], sampled_uav, no_sampled.clone()), excluded(ExclusionReason::IncompatibleImageView));
        assert!(is_admitted(&finalize_compute(dispatch(), vec![one()], storage_image_reqs, no_sampled)), "storage-only UAV needs no sampled support");
        assert!(is_admitted(&finalize_compute(dispatch(), vec![one()], sampled_uav, profiles())));
    }

    #[test]
    fn huge_view_grids_are_rejected_before_allocation() {
        let mut huge = texture_sub(BindingSourceKind::TableUav, 0, 0, 0, 0, (8, 4), 1, 1);
        huge.view_mip_count = u32::MAX;
        let blobbed = with_blob(huge.clone(), 5);
        let cap = loaded(Vec::new(), vec![(dispatch(), vec![with_blob(huge.clone(), 5)])]);
        let blobs = cap.validated_inputs().unwrap();
        let mut r = requirements(StageRole::Compute, cs_hash());
        storage_image_reqs(&mut r);
        let all = profiles();
        let refs: Vec<&TargetDeviceProfile> = all.values().collect();
        assert_eq!(check_image_group(&r, &[&blobbed.binding], &blobs, &refs, ReplayMode::Acceptance), Err(ExclusionReason::IncompatibleImageView));
        let mut wide = huge;
        wide.view_mip_count = 1;
        wide.view_layer_count = MAX_VIEW_SUBRESOURCES + 1;
        assert_eq!(check_image_group(&r, &[&wide], &blobs, &refs, ReplayMode::Acceptance), Err(ExclusionReason::IncompatibleImageView));
        assert_eq!(finalize_compute(dispatch(), vec![blobbed], storage_image_reqs, profiles()), excluded(ExclusionReason::IncompatibleImageView));
    }

    #[test]
    fn check_image_group_admits_576_and_rejects_more_than_the_limit() {
        assert_eq!(MAX_VIEW_SUBRESOURCES, 1024);
        let build_array = |layers: u32| -> Vec<Blobbed> {
            (0..layers)
                .map(|slice| with_blob(texture_sub(BindingSourceKind::TableUav, 0, 0, 0, slice, (4, 4), 1, layers), 7))
                .collect()
        };
        let mut r = requirements(StageRole::Compute, cs_hash());
        storage_image_reqs(&mut r);
        let all = profiles();
        let refs: Vec<&TargetDeviceProfile> = all.values().collect();

        let admitted = loaded(Vec::new(), vec![(dispatch(), build_array(576))]);
        let admitted_inputs = admitted.validated_inputs().unwrap();
        let admitted_subs: Vec<&v1::BoundResourceInput> = admitted.read.capture.pipeline_inputs[0].bindings.iter().collect();
        assert_eq!(check_image_group(&r, &admitted_subs, &admitted_inputs, &refs, ReplayMode::Acceptance), Ok(()));

        let over = loaded(Vec::new(), vec![(dispatch(), build_array(MAX_VIEW_SUBRESOURCES + 1))]);
        let over_inputs = over.validated_inputs().unwrap();
        let over_subs: Vec<&v1::BoundResourceInput> = over.read.capture.pipeline_inputs[0].bindings.iter().collect();
        assert_eq!(
            check_image_group(&r, &over_subs, &over_inputs, &refs, ReplayMode::Acceptance),
            Err(ExclusionReason::IncompatibleImageView)
        );
    }

    #[test]
    fn uninstrumented_loop_is_fatal_when_loop_report_is_on() {
        let id = CaseId("cap0:cs#0".into());
        let set = |backedge: bool, store: bool| {
            let mut r = requirements(StageRole::Compute, cs_hash());
            if backedge {
                r.verified_loop_cap_guards.insert(super::super::translate::stage_loop_limit(StageRole::Compute));
            }
            r.has_loop_backedge = backedge;
            r.loop_report_store_emitted = store;
            let TranslationOutcome::Ok(set) = ok_set(vec![r]) else { unreachable!() };
            set
        };
        let err = check_loop_instrumentation(&id, TargetId::RadvW64, &set(true, false), true).unwrap_err();
        assert!(err.contains("loop back-edge") && err.contains("radv_w64"), "{err}");
        assert_eq!(check_loop_instrumentation(&id, TargetId::RadvW64, &set(true, true), true), Ok(()));
        assert_eq!(check_loop_instrumentation(&id, TargetId::RadvW64, &set(false, false), true), Ok(()));
        assert_eq!(check_loop_instrumentation(&id, TargetId::RadvW64, &set(true, false), false), Ok(()), "uninstrumented runs check nothing");
    }

    fn provenance_set(role: StageRole, guards: &[u32], emitted: Option<&[u32]>) -> TranslatedStageSet {
        let mut r = requirements(role, cs_hash());
        r.verified_loop_cap_guards = guards.iter().copied().collect();
        r.has_loop_backedge = !r.verified_loop_cap_guards.is_empty();
        r.loop_caps = match emitted {
            Some(limits) => LoopCapProvenance::Emitted(
                limits.iter().enumerate().map(|(i, &limit)| vesuvite_shader::LoopCap { offset: 0x40 * i as u32, limit }).collect(),
            ),
            None => LoopCapProvenance::Scanned,
        };
        let TranslationOutcome::Ok(set) = ok_set(vec![r]) else { unreachable!() };
        set
    }

    fn check_provenance(set: &TranslatedStageSet) -> Result<(), String> {
        verify_loop_cap_provenance(&CaseId("cap0:cs#0".into()), TargetId::RadvW64, set)
    }

    #[test]
    fn loop_cap_provenance_admits_matching_emitted_and_verified_caps() {
        let floor = super::super::translate::stage_loop_limit(StageRole::Compute);
        assert_eq!(check_provenance(&provenance_set(StageRole::Compute, &[], Some(&[]))), Ok(()), "policy 1: no caps either way");
        assert_eq!(check_provenance(&provenance_set(StageRole::Compute, &[floor], Some(&[floor]))), Ok(()));
        assert_eq!(check_provenance(&provenance_set(StageRole::Compute, &[floor, 7 * floor], Some(&[7 * floor, floor]))), Ok(()));
        assert_eq!(check_provenance(&provenance_set(StageRole::Compute, &[floor], None)), Ok(()), "legacy non-emitted rows pass");
    }

    #[test]
    fn loop_cap_provenance_rejects_guard_without_emit() {
        let floor = super::super::translate::stage_loop_limit(StageRole::Compute);
        for (guards, emitted) in [(vec![floor], vec![]), (vec![floor, 2 * floor], vec![floor])] {
            let err = check_provenance(&provenance_set(StageRole::Compute, &guards, Some(&emitted))).unwrap_err();
            assert!(err.contains("verified loop-cap guard") && err.contains("without emitted provenance"), "{err}");
            assert!(err.contains("radv_w64") && err.contains("Compute"), "{err}");
        }
    }

    #[test]
    fn loop_cap_provenance_rejects_emit_without_guard() {
        let floor = super::super::translate::stage_loop_limit(StageRole::Compute);
        for (guards, emitted) in [(vec![], vec![floor]), (vec![floor], vec![floor, 2 * floor])] {
            let err = check_provenance(&provenance_set(StageRole::Compute, &guards, Some(&emitted))).unwrap_err();
            assert!(err.contains("emitted loop-cap") && err.contains("no matching verified guard"), "{guards:?} vs {emitted:?}: {err}");
        }
    }

    #[test]
    fn loop_cap_provenance_rejects_limit_below_floor() {
        for role in [StageRole::Compute, StageRole::Pixel] {
            let floor = super::super::translate::stage_loop_limit(role);
            let err = check_provenance(&provenance_set(role, &[floor - 1], Some(&[floor - 1]))).unwrap_err();
            assert!(err.contains("below the stage floor"), "{role:?}: {err}");
            let err = check_provenance(&provenance_set(role, &[floor, floor - 1], Some(&[floor, floor - 1]))).unwrap_err();
            assert!(err.contains("below the stage floor"), "{role:?}: {err}");
            let err = check_provenance(&provenance_set(role, &[floor - 1], Some(&[]))).unwrap_err();
            assert!(err.contains("below the stage floor"), "{role:?}: {err}");
        }
    }

    fn gfx_reqs(ps_outputs: Vec<IoSemantic>) -> Vec<TranslatedStageRequirements> {
        let vs = requirements(StageRole::Vertex, vs_hash());
        let mut ps = requirements(StageRole::Pixel, ps_hash());
        ps.output_semantics = ps_outputs;
        vec![vs, ps]
    }

    fn gfx_case(pso: PipelineRecord, bindings: Vec<Blobbed>, ps_outputs: Vec<IoSemantic>) -> Result<FrozenCoveragePlan, Vec<String>> {
        let pso = PipelineRecord { shaders: vec![(0, vs_hash()), (1, ps_hash())], ..pso };
        let mut sample = ps::draw_sample(Vec::new(), DispatchKind::Draw, vec![3, 1, 0, 0]);
        sample.stages[0].shader_hash_id = 2;
        sample.stages[1].shader_hash_id = 3;
        let cap = loaded(vec![header(&[])], vec![(sample, bindings)]);
        let pipelines = pipeline_catalog(&[pso]);
        let stage1 = run_stage1(&cap, &pipelines);
        let translated = stage1
            .candidates
            .iter()
            .flat_map(|c| REQUIRED_TARGETS.map(|t| ((c.case_id.clone(), t), ok_set(gfx_reqs(ps_outputs.clone())))))
            .collect();
        stage2_finalize_coverage(&stage1, &[("cap0", &cap)], &pipelines, &translated, &profiles())
    }

    #[test]
    fn graphics_single_target_draw_is_admitted_with_resolved_state() {
        let rt = bare(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32));
        let plan = gfx_case(ps::color_pso(&[29]), vec![rt], vec![ps::semantic("SV_Target", 0, IO_KIND_TARGET, 0)]).unwrap();
        assert_eq!(plan.admitted.len(), 1, "{:?}", plan.dispositions);
        let a = &plan.admitted[0];
        assert_eq!(a.candidate.graphics_state.as_ref().unwrap().rt_formats[0], 29);
        assert_eq!(a.candidate.viewport_extent, Some([64, 32]));
        assert_eq!(a.output_count, 1);
        assert!(a.resolved_depth_format_by_target.values().all(Option::is_none));
        assert_eq!(plan.cache_witness_ids.get(&StageCombo::VertexPixel), Some(&a.candidate.case_id));
    }

    #[test]
    fn graphics_rt_plus_depth_is_aliasing_and_pass2_uses_ps_outputs() {
        let rt = bare(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32));
        let ds = bare(ps::attachment(BindingSourceKind::DepthTarget, 0, 40, 64, 32));
        let mut pso = ps::color_pso(&[28]);
        pso.raw_subobjects.push((16, ps::u32_payload(40)));
        pso.raw_subobjects.push((11, ps::depth_payload(true, 2, false, 8, 1)));
        let plan = gfx_case(pso, vec![rt, ds], Vec::new()).unwrap();
        assert_eq!(plan.excluded_counts, BTreeMap::from([(ExclusionReason::WritableResourceAliasing, 1)]));

        let rt = bare(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32));
        let writes_depth = vec![ps::semantic("SV_Target", 0, IO_KIND_TARGET, 0), ps::semantic("SV_Depth", 0, IO_KIND_DEPTH, 1)];
        let plan = gfx_case(ps::color_pso(&[28]), vec![rt], writes_depth).unwrap();
        assert_eq!(plan.excluded_counts, BTreeMap::from([(ExclusionReason::NoMatchingPipelineState, 1)]));
    }

    fn gfx_sample_case(
        sample: v1::PipelineInputSample,
        bindings: Vec<Blobbed>,
        pipelines: &PipelineCatalog,
        ps_outputs: Vec<IoSemantic>,
        mode: ReplayMode,
    ) -> Result<FrozenCoveragePlan, Vec<String>> {
        let cap = loaded(vec![header(&[])], vec![(sample, bindings)]);
        let stage1 = stage1_filter_captures_for_mode(&[("cap0", &cap)], &shader_catalog(), pipelines, mode);
        let translated = stage1
            .candidates
            .iter()
            .flat_map(|c| REQUIRED_TARGETS.map(|t| ((c.case_id.clone(), t), ok_set(gfx_reqs(ps_outputs.clone())))))
            .collect();
        stage2_finalize_coverage_for_mode(&stage1, &[("cap0", &cap)], pipelines, &translated, &profiles(), mode)
    }

    fn vs_ps_draw_sample() -> v1::PipelineInputSample {
        let mut sample = ps::draw_sample(Vec::new(), DispatchKind::Draw, vec![3, 1, 0, 0]);
        sample.stages[0].shader_hash_id = 2;
        sample.stages[1].shader_hash_id = 3;
        sample
    }

    #[test]
    fn embedded_graphics_state_admits_without_catalog_and_eliminates_ambiguity() {
        let mut snap = ps::color_snapshot(&[29]);
        snap.rasterizer.as_mut().unwrap().front_ccw = true;
        let ps_out = vec![ps::semantic("SV_Target", 0, IO_KIND_TARGET, 0)];
        let rt = || bare(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32));

        let empty_catalog = pipeline_catalog(&[]);
        let legacy_empty = gfx_sample_case(vs_ps_draw_sample(), vec![rt()], &empty_catalog, ps_out.clone(), ReplayMode::Diff).unwrap();
        assert_eq!(legacy_empty.excluded_counts, BTreeMap::from([(ExclusionReason::MissingShaderOrCatalogEntry, 1)]));

        let mut embedded = vs_ps_draw_sample();
        embedded.graphics_state = Some(snap);
        let plan_empty = gfx_sample_case(embedded.clone(), vec![rt()], &empty_catalog, ps_out.clone(), ReplayMode::Diff).unwrap();
        assert_eq!(plan_empty.admitted.len(), 1, "{:?}", plan_empty.dispositions);
        let gs = plan_empty.admitted[0].candidate.graphics_state.as_ref().unwrap();
        assert_eq!(gs.rt_formats[0], 29);
        assert!(gs.rasterizer.front_ccw);
        assert_eq!(plan_empty.admitted[0].candidate.viewport_extent, Some([64, 32]));

        let pso_28 = PipelineRecord { shaders: vec![(0, vs_hash()), (1, ps_hash())], ..ps::color_pso(&[28]) };
        let pso_29 = PipelineRecord { shaders: vec![(0, vs_hash()), (1, ps_hash())], ..ps::color_pso(&[29]) };
        let ambiguous_catalog = pipeline_catalog(&[pso_28, pso_29]);
        let legacy_ambig = gfx_sample_case(vs_ps_draw_sample(), vec![rt()], &ambiguous_catalog, ps_out.clone(), ReplayMode::Diff).unwrap();
        assert_eq!(legacy_ambig.excluded_counts, BTreeMap::from([(ExclusionReason::AmbiguousPipelineState, 1)]));

        let plan_ambig = gfx_sample_case(embedded, vec![rt()], &ambiguous_catalog, ps_out, ReplayMode::Diff).unwrap();
        assert_eq!(plan_ambig.admitted.len(), 1, "{:?}", plan_ambig.dispositions);
        let gs_ambig = plan_ambig.admitted[0].candidate.graphics_state.as_ref().unwrap();
        assert_eq!(gs_ambig.rt_formats[0], 29);
        assert!(gs_ambig.rasterizer.front_ccw);
    }

    #[test]
    fn embedded_graphics_state_rect_list_topology_admits_cleanly() {
        let mut snap = ps::color_snapshot(&[28]);
        snap.topology_type = D3D_TOPOLOGY_TYPE_RECT_LIST;
        let mut sample = vs_ps_draw_sample();
        sample.topology = D3D_XBOX_TOPOLOGY_RECT_LIST;
        sample.graphics_state = Some(snap);
        let rt = bare(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32));
        let ps_out = vec![ps::semantic("SV_Target", 0, IO_KIND_TARGET, 0)];
        let plan = gfx_sample_case(sample, vec![rt], &pipeline_catalog(&[]), ps_out, ReplayMode::Diff).unwrap();
        assert_eq!(plan.admitted.len(), 1, "{:?}", plan.dispositions);
        let cand = &plan.admitted[0].candidate;
        assert!(cand.rect_list_gs_needed);
        let gs = cand.graphics_state.as_ref().unwrap();
        assert_eq!((gs.topology_type, gs.captured_topology, gs.primitive_restart_enable), (19, 17, false));
    }

    #[test]
    fn legacy_sample_without_embedded_graphics_state_falls_back_to_catalog() {
        let pso = PipelineRecord { shaders: vec![(0, vs_hash()), (1, ps_hash())], ..ps::color_pso(&[29]) };
        let catalog = pipeline_catalog(&[pso]);
        let rt = bare(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32));
        let ps_out = vec![ps::semantic("SV_Target", 0, IO_KIND_TARGET, 0)];
        let sample = vs_ps_draw_sample();
        assert!(sample.graphics_state.is_none());
        let plan = gfx_sample_case(sample, vec![rt], &catalog, ps_out, ReplayMode::Acceptance).unwrap();
        assert_eq!(plan.admitted.len(), 1, "{:?}", plan.dispositions);
        assert_eq!(plan.admitted[0].candidate.graphics_state.as_ref().unwrap().rt_formats[0], 29);
    }

    pub fn at_va(mut b: v1::BoundResourceInput, va: u64) -> v1::BoundResourceInput {
        b.title_gpu_va = va;
        b
    }

    fn with_format(mut b: v1::BoundResourceInput, dxgi_format: u32) -> v1::BoundResourceInput {
        b.dxgi_format = dxgi_format;
        b
    }

    fn diff_alias(bindings: &[v1::BoundResourceInput]) -> Result<(), ExclusionReason> {
        check_writable_aliasing_for_mode(bindings, ReplayMode::Diff)
    }

    const ALIAS: Result<(), ExclusionReason> = Err(ExclusionReason::WritableResourceAliasing);

    #[test]
    fn diff_aliasing_admits_distinct_resources_that_acceptance_rejects() {
        let rt0 = at_va(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32), 0x100_0000);
        let rt1 = at_va(ps::attachment(BindingSourceKind::RenderTarget, 1, 28, 64, 32), 0x200_0000);
        let ds = at_va(ps::attachment(BindingSourceKind::DepthTarget, 0, 40, 64, 32), 0x300_0000);
        let srv = at_va(texture_sub(BindingSourceKind::TableSrv, 0, 1, 0, 0, (8, 8), 1, 1), 0x400_0000);
        for set in [vec![rt0.clone(), srv.clone()], vec![rt0.clone(), rt1.clone()], vec![rt0.clone(), ds.clone()]] {
            assert_eq!(diff_alias(&set), Ok(()), "{set:?}");
            assert_eq!(check_writable_aliasing_for_mode(&set, ReplayMode::Acceptance), ALIAS);
            assert_eq!(check_writable_aliasing(&set), ALIAS, "the legacy entry point stays acceptance-strict");
        }
        assert_eq!(diff_alias(&[rt0, rt1, ds, srv]), Ok(()));
    }

    #[test]
    fn diff_aliasing_same_va_compares_mips_slices_and_planes() {
        const VA: u64 = 0x500_0000;
        let rt_mip0 = at_va(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32), VA);
        let srv = |mip, slice| at_va(texture_sub(BindingSourceKind::TableSrv, 0, 1, mip, slice, (64, 32), 1, 1), VA);
        assert_eq!(diff_alias(&[rt_mip0.clone(), srv(1, 0)]), Ok(()), "disjoint mips");
        assert_eq!(diff_alias(&[rt_mip0.clone(), srv(0, 0)]), ALIAS, "same mip, slice and plane");
        let uav_slice0 = at_va(texture_sub(BindingSourceKind::TableUav, 0, 0, 0, 0, (64, 32), 1, 1), VA);
        assert_eq!(diff_alias(&[uav_slice0.clone(), srv(0, 1)]), Ok(()), "disjoint slices");
        assert_eq!(diff_alias(&[uav_slice0.clone(), srv(0, 0)]), ALIAS);

        let depth_plane = with_format(uav_slice0, 46);
        let stencil_plane = with_format(srv(0, 0), 47);
        assert_eq!(diff_alias(&[depth_plane, stencil_plane.clone()]), Ok(()), "R24_UNORM_X8 vs X24_G8 are disjoint planes");
        let d24s8 = at_va(ps::attachment(BindingSourceKind::DepthTarget, 0, 45, 64, 32), VA);
        assert_eq!(diff_alias(&[d24s8.clone(), stencil_plane]), ALIAS, "a D24S8 depth target writes both planes");
        let unknown_plane = with_format(srv(0, 0), 0xfff);
        assert_eq!(diff_alias(&[d24s8, unknown_plane]), ALIAS, "unknown formats cover every plane");

        let mut rt_mips = rt_mip0;
        rt_mips.view_mip_count = 2;
        assert_eq!(diff_alias(&[rt_mips, srv(1, 0)]), ALIAS, "attachment views span view_mip_count mips");
    }

    #[test]
    fn diff_aliasing_gates_footprint_on_post_w13_pass_state_and_view_plane() {
        let rt0 = at_va(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32), 0x100_0000);
        let srv = at_va(texture_sub(BindingSourceKind::TableSrv, 0, 1, 0, 0, (8, 8), 1, 1), 0x400_0000);
        let set = [rt0, srv];
        let legacy = v1::PipelineInputSample { pso_state_hash: 0, ..Default::default() };
        let post_w13 = v1::PipelineInputSample { pso_state_hash: 0xdead_beef, ..Default::default() };
        assert_eq!(
            check_writable_aliasing_for_sample(&set, &legacy, ReplayMode::Diff),
            ALIAS,
            "legacy captures with pso_state_hash == 0 fall back to strict aliasing"
        );
        assert_eq!(
            check_writable_aliasing_for_sample(&set, &post_w13, ReplayMode::Diff),
            Ok(()),
            "post-W13 captures with real GPU VAs use footprint aliasing"
        );
        assert_eq!(
            check_writable_aliasing_for_sample(&set, &post_w13, ReplayMode::Acceptance),
            ALIAS,
            "Acceptance stays strict even when pso_state_hash is non-zero"
        );

        // Single-plane view_dxgi_format overrides the resource's two-plane dxgi_format for plane-mask separation.
        const VA: u64 = 0x500_0000;
        let mut depth_uav = at_va(texture_sub(BindingSourceKind::TableUav, 0, 0, 0, 0, (64, 32), 1, 1), VA);
        depth_uav.dxgi_format = 45;
        depth_uav.view_dxgi_format = 46;
        let mut stencil_srv = at_va(texture_sub(BindingSourceKind::TableSrv, 0, 1, 0, 0, (64, 32), 1, 1), VA);
        stencil_srv.dxgi_format = 45;
        stencil_srv.view_dxgi_format = 47;
        assert_eq!(
            check_writable_aliasing_for_sample(&[depth_uav, stencil_srv], &post_w13, ReplayMode::Diff),
            Ok(()),
            "view_dxgi_format separates R24_UNORM_X8 depth from X24_G8 stencil on the same D24S8 VA"
        );

        // Acceptance fails closed on a non-identity cast view_dxgi_format while keeping legacy view_dxgi_format == 0 identical.
        let mut cast_srv = texture_sub(BindingSourceKind::TableSrv, 0, 1, 0, 0, (8, 8), 1, 1);
        cast_srv.dxgi_format = 28;
        cast_srv.view_dxgi_format = 29;
        assert!(replay_texture_format(&cast_srv, false, ReplayMode::Acceptance).is_none());
        assert!(replay_texture_format(&cast_srv, false, ReplayMode::Diff).is_some());
        cast_srv.view_dxgi_format = 0;
        assert!(replay_texture_format(&cast_srv, false, ReplayMode::Acceptance).is_some());
    }

    #[test]
    fn a_draw_may_read_its_own_depth_target_only_if_its_state_does_not_write_it() {
        const VA: u64 = 0x500_0000;
        let state = |depth_enable, depth_write_mask, stencil_enable, stencil_write_mask| DecodedDepthStencilState { depth_enable, depth_write_mask, stencil_enable, stencil_write_mask, ..Default::default() };
        let read_only = [state(true, 0, false, 0xff), state(false, 1, false, 0xff), state(true, 0, true, 0)];
        let written = [state(true, 1, false, 0), state(true, 0, true, 0xff)];
        let sample = v1::PipelineInputSample { pso_state_hash: 0x5678, ..ps::draw_sample(Vec::new(), DispatchKind::Draw, vec![3, 1, 0, 0]) };
        let image = |source, entry| {
            let mut b = at_va(texture_sub(source, 1, entry, 0, 0, (8, 4), 1, 1), VA);
            (b.dxgi_format, b.view_dxgi_format) = (39, 41);
            with_data(b, vec![3; 8 * 4 * 4])
        };
        let admit = |bindings: Vec<Blobbed>, ds: &DecodedDepthStencilState| {
            let cap = loaded(vec![header(&[])], vec![(sample.clone(), bindings)]);
            let bound = &cap.read.capture.pipeline_inputs[0].bindings;
            check_writable_aliasing_for_translated(bound, &sample, &cap.validated_inputs().unwrap(), &BTreeSet::new(), ds.writes_target(), ReplayMode::Diff)
        };
        let target = || bare(at_va(ps::attachment(BindingSourceKind::DepthTarget, 0, 40, 8, 4), VA));
        let read = || image(BindingSourceKind::TableSrv, 104);
        for ds in &read_only {
            assert_eq!(admit(vec![target(), read()], ds), Ok(()), "{ds:?}");
            assert_eq!(admit(vec![target(), read(), image(BindingSourceKind::TableUav, 7)], ds), ALIAS, "a store to the same image still counts: {ds:?}");
        }
        for ds in &written {
            assert_eq!(admit(vec![target(), read()], ds), ALIAS, "{ds:?}");
            assert_eq!(admit(vec![target()], ds), Ok(()), "{ds:?}");
        }
        let color = bare(at_va(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 8, 4), VA));
        assert_eq!(admit(vec![color, read()], &read_only[0]), ALIAS, "a color target is always written");
    }

    #[test]
    fn diff_aliasing_different_vas_compare_conservative_byte_spans() {
        let rt = at_va(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32), 0x100_0000);
        let srv = |va| at_va(texture_sub(BindingSourceKind::TableSrv, 0, 1, 0, 0, (8, 8), 1, 1), va);
        assert_eq!(diff_alias(&[rt.clone(), srv(0x100_0100)]), ALIAS, "metadata-only RT span covers 64x32x4 bytes");
        assert_eq!(diff_alias(&[rt.clone(), srv(0x100_2000)]), ALIAS, "the span includes the mip tail");
        assert_eq!(diff_alias(&[rt.clone(), srv(0x100_4000)]), Ok(()));
        let ro_srv_a = srv(0x600_0000);
        let ro_srv_b = at_va(texture_sub(BindingSourceKind::TableSrv, 0, 2, 0, 0, (8, 8), 1, 1), 0x600_0010);
        assert_eq!(diff_alias(&[rt, ro_srv_a, ro_srv_b]), Ok(()), "read-only overlap is fine");
        let split_group = vec![
            at_va(texture_sub(BindingSourceKind::TableUav, 0, 0, 0, 0, (8, 8), 1, 2), 0x700_0000),
            at_va(texture_sub(BindingSourceKind::TableUav, 0, 0, 0, 1, (8, 8), 1, 2), 0x800_0000),
        ];
        assert_eq!(diff_alias(&split_group), ALIAS, "one view group with two VAs fails closed");
    }

    #[test]
    fn diff_aliasing_fails_closed_on_zero_vas_and_checks_textures_against_buffers() {
        let rt = at_va(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32), 0x100_0000);
        let srv_tex = |va| at_va(texture_sub(BindingSourceKind::TableSrv, 0, 1, 0, 0, (8, 8), 1, 1), va);
        let ro_buf = |va| buffer(ShaderStageKind::Compute, BindingSourceKind::RootSrv, 1, 0, va, 64, false);
        let rw_buf = |va| buffer(ShaderStageKind::Compute, BindingSourceKind::RootUav, 0, 0, va, 64, true);
        assert_eq!(diff_alias(&[rt.clone(), srv_tex(0)]), ALIAS, "zero-VA texture beside a writable one");
        assert_eq!(diff_alias(&[rt.clone(), ro_buf(0)]), ALIAS, "zero-VA buffer beside a writable texture");
        assert_eq!(diff_alias(&[rw_buf(0x900_0000), srv_tex(0)]), ALIAS, "zero-VA texture beside a writable buffer");
        assert_eq!(diff_alias(&[srv_tex(0), ro_buf(0)]), Ok(()), "nothing writable");

        assert_eq!(diff_alias(&[rt.clone(), ro_buf(0x100_0040)]), ALIAS, "writable texture over a read-only buffer");
        assert_eq!(diff_alias(&[srv_tex(0x200_0000), rw_buf(0x200_0040)]), ALIAS, "read-only texture under a writable buffer");
        assert_eq!(diff_alias(&[rt, ro_buf(0x900_0000), srv_tex(0x200_0000), rw_buf(0xa00_0000)]), Ok(()));

        assert_eq!(diff_alias(&[rw_buf(0x1000), ro_buf(0x1040)]), Ok(()));
        assert_eq!(diff_alias(&[rw_buf(0x1000), ro_buf(0x1020)]), ALIAS);
        assert_eq!(diff_alias(&[ro_buf(0x1020), ro_buf(0x1020), rw_buf(0x9000)]), Ok(()), "read-only buffer overlap is fine");
    }

    fn unsupported(source: BindingSourceKind, slot: u32, reason: v1::UnsupportedBindingReason) -> v1::UnsupportedBinding {
        v1::UnsupportedBinding {
            stage: ShaderStageKind::Compute as i32,
            source: source as i32,
            root_slot: slot,
            reason: reason as i32,
            ..Default::default()
        }
    }

    fn reads_table(slot: u8) -> impl Fn(&mut TranslatedStageRequirements) {
        move |r| {
            root_uav(r);
            r.required_table_slots.insert((slot, 0));
        }
    }

    #[test]
    fn diff_unsupported_bindings_only_exclude_slots_a_stage_reads() {
        let mut s = dispatch();
        s.unsupported_bindings.push(unsupported(BindingSourceKind::TableSrv, 2, v1::UnsupportedBindingReason::UnsupportedImageFormat));
        assert!(is_admitted(&finalize_compute_mode(s.clone(), vec![uav_out()], root_uav, ReplayMode::Diff)));
        assert_eq!(
            finalize_compute_mode(s.clone(), vec![uav_out()], root_uav, ReplayMode::Acceptance),
            excluded(ExclusionReason::HasUnsupportedBindings)
        );
        assert_eq!(
            finalize_compute_mode(s, vec![uav_out()], reads_table(2), ReplayMode::Diff),
            excluded(ExclusionReason::HasUnsupportedBindings)
        );
        let mut unknown = dispatch();
        unknown.unsupported_bindings.push(v1::UnsupportedBinding::default());
        let mut req = requirements(StageRole::Compute, cs_hash());
        root_uav(&mut req);
        let TranslationOutcome::Ok(set) = ok_set(vec![req]) else { unreachable!() };
        assert_eq!(
            check_diff_unsupported_and_truncation(&unknown, &[&set], None),
            Err(ExclusionReason::HasUnsupportedBindings),
            "an unspecified source fails closed"
        );
    }

    #[test]
    fn diff_pass_cap_truncation_needs_every_dropped_slot_unread() {
        let truncated = |dropped: &[u32]| {
            let mut s = dispatch();
            s.truncated_by_pass_cap = true;
            for &slot in dropped {
                s.unsupported_bindings.push(unsupported(BindingSourceKind::TableSrv, slot, v1::UnsupportedBindingReason::PassCapExceeded));
            }
            s
        };
        assert!(is_admitted(&finalize_compute_mode(truncated(&[2]), vec![uav_out()], root_uav, ReplayMode::Diff)));
        assert_eq!(
            finalize_compute_mode(truncated(&[2]), vec![uav_out()], root_uav, ReplayMode::Acceptance),
            excluded(ExclusionReason::TruncatedByPassCap)
        );
        assert_eq!(
            finalize_compute_mode(truncated(&[3, 2]), vec![uav_out()], reads_table(2), ReplayMode::Diff),
            excluded(ExclusionReason::TruncatedByPassCap)
        );
        assert_eq!(
            finalize_compute_mode(truncated(&[]), vec![uav_out()], root_uav, ReplayMode::Diff),
            excluded(ExclusionReason::TruncatedByPassCap),
            "truncation without a recorded dropped slot fails closed"
        );
    }

    #[test]
    fn diff_ignores_unread_sampler_counter_and_bad_texture_bindings() {
        let sampler = || {
            bare(v1::BoundResourceInput {
                stage: ShaderStageKind::Compute as i32,
                source: BindingSourceKind::TableSampler as i32,
                resource_kind: ResourceKind::Sampler as i32,
                root_slot: 3,
                ..Default::default()
            })
        };
        let counter = || with_blob(buffer(ShaderStageKind::Compute, BindingSourceKind::TableUavCounter, 4, 0, 0x5000, 4, true), 1);
        let bad_texture = || with_blob(with_format(texture_sub(BindingSourceKind::TableSrv, 5, 0, 0, 0, (8, 8), 1, 1), 0xfff), 9);
        let cases: [(Blobbed, ExclusionReason); 3] = [
            (sampler(), ExclusionReason::UnsupportedBindingKind),
            (counter(), ExclusionReason::UnsupportedBindingKind),
            (bad_texture(), ExclusionReason::IncompatibleImageView),
        ];
        for (extra, acceptance_reason) in cases {
            let label = format!("{:?}", extra.binding.source);
            let again = Blobbed { binding: extra.binding.clone(), blob: extra.blob.clone() };
            assert!(is_admitted(&finalize_compute_mode(dispatch(), vec![uav_out(), extra], root_uav, ReplayMode::Diff)), "{label}");
            assert_eq!(
                finalize_compute_mode(dispatch(), vec![uav_out(), again], root_uav, ReplayMode::Acceptance),
                excluded(acceptance_reason),
                "{label}"
            );
        }
        assert_eq!(
            finalize_compute_mode(dispatch(), vec![uav_out(), bad_texture()], reads_table(5), ReplayMode::Diff),
            excluded(ExclusionReason::IncompatibleImageView),
            "a read texture is still validated"
        );
        let dynamic_sampler = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.uses_dynamic_sampler_heap = true;
        };
        assert_eq!(
            finalize_compute_mode(dispatch(), vec![uav_out(), sampler()], dynamic_sampler, ReplayMode::Diff),
            excluded(ExclusionReason::UnsupportedBindingKind),
            "a sampler a stage reads is still unsupported"
        );
    }

    #[test]
    fn diff_required_slot_filter_covers_fixed_function_sources() {
        let set = match ok_set(gfx_reqs(vec![ps::semantic("SV_Target", 1, IO_KIND_TARGET, 1)])) {
            TranslationOutcome::Ok(set) => set,
            other => panic!("{other:?}"),
        };
        let sets = [&set];
        let gs = DecodedGraphicsState {
            num_render_targets: 1,
            rt_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            resolved_vertex_attrs: vec![ResolvedVertexAttribute {
                location: 0,
                input_slot: 2,
                dxgi_format: 6,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            }],
            ..DecodedGraphicsState::default()
        };
        let draw = ps::draw_sample(Vec::new(), DispatchKind::DrawIndexedIndirect, vec![1, 20, 1, 1, 0]);
        let req = |source: BindingSourceKind, slot: u32| {
            slot_is_required_for_diff(ShaderStageKind::Vertex as i32, source as i32, slot, 0, &draw, &sets, Some(&gs))
        };
        assert!(req(BindingSourceKind::VertexBuffer, 2));
        assert!(!req(BindingSourceKind::VertexBuffer, 3));
        assert!(req(BindingSourceKind::IndexBuffer, 0));
        assert!(req(BindingSourceKind::IndirectArgs, 0));
        assert!(req(BindingSourceKind::IndirectCount, 0));
        assert!(req(BindingSourceKind::RenderTarget, 0));
        assert!(req(BindingSourceKind::RenderTarget, 1), "the pixel shader writes SV_Target1");
        assert!(!req(BindingSourceKind::RenderTarget, 2));
        assert!(!req(BindingSourceKind::DepthTarget, 0));
        assert!(req(BindingSourceKind::Unspecified, 0));
        assert!(slot_is_required_for_diff(ShaderStageKind::Vertex as i32, 99, 0, 0, &draw, &sets, Some(&gs)), "unknown source");
        assert!(
            slot_is_required_for_diff(ShaderStageKind::Compute as i32, BindingSourceKind::TableSrv as i32, 0, 0, &draw, &sets, Some(&gs)),
            "a stage the set does not translate fails closed"
        );
        let direct = ps::draw_sample(Vec::new(), DispatchKind::Draw, vec![3, 1, 0, 0]);
        let direct_req = |source: BindingSourceKind| {
            slot_is_required_for_diff(ShaderStageKind::Vertex as i32, source as i32, 0, 0, &direct, &sets, Some(&gs))
        };
        assert!(!direct_req(BindingSourceKind::IndexBuffer));
        assert!(!direct_req(BindingSourceKind::IndirectArgs));
        assert!(!direct_req(BindingSourceKind::IndirectCount));
        let b = buffer(ShaderStageKind::Vertex, BindingSourceKind::VertexBuffer, 2, 0, 0x1000, 12, false);
        assert!(binding_is_required_for_diff(&b, &draw, &sets, Some(&gs)));
        assert!(!binding_is_required_for_diff(&b, &draw, &sets, Some(&DecodedGraphicsState::default())));
    }

    #[test]
    fn diff_hard_failures_are_recorded_and_the_sweep_continues() {
        let s = || (dispatch(), vec![uav_out()]);
        let cap = loaded(vec![header(&[])], vec![s(), s()]);
        let pipelines = pipeline_catalog(&[]);
        let stage1 = stage1_filter_captures_for_mode(&[("cap0", &cap)], &shader_catalog(), &pipelines, ReplayMode::Diff);
        let mut reqs = requirements(StageRole::Compute, cs_hash());
        root_uav(&mut reqs);
        let mut translated: BTreeMap<(CaseId, TargetId), TranslationOutcome> = stage1
            .candidates
            .iter()
            .flat_map(|c| REQUIRED_TARGETS.map(|t| ((c.case_id.clone(), t), ok_set(vec![reqs.clone()]))))
            .collect();
        let broken = stage1.candidates[0].case_id.clone();
        translated.insert((broken.clone(), TargetId::RadvW64), TranslationOutcome::HardFailure("boom".into()));
        let out = stage2_finalize_coverage_diff(&stage1, &[("cap0", &cap)], &pipelines, &translated, &profiles()).unwrap();
        assert!(out.hard_failures.iter().any(|e| e.contains("boom")), "{:?}", out.hard_failures);
        assert_eq!(out.plan.dispositions[&broken], SampleDisposition::Excluded { reason: ExclusionReason::ShaderTranslationUnsupported });
        assert_eq!(out.plan.admitted.len(), 1, "the other case still runs");
        let err = stage2_finalize_coverage_for_mode(&stage1, &[("cap0", &cap)], &pipelines, &translated, &profiles(), ReplayMode::Diff)
            .unwrap_err();
        assert!(err.iter().any(|e| e.contains("boom")), "{err:?}");
        let mut missing = profiles();
        missing.remove(&TargetId::RadvW32);
        assert!(stage2_finalize_coverage_diff(&stage1, &[("cap0", &cap)], &pipelines, &translated, &missing).is_err());
    }

    fn indirect_words(records: &[&[u32]], stride: u32) -> Blobbed {
        let mut data = Vec::new();
        for r in records {
            let mut rec = vec![0u8; stride as usize];
            for (i, v) in r.iter().enumerate() {
                rec[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            data.extend_from_slice(&rec);
        }
        with_data(buffer(ShaderStageKind::Vertex, BindingSourceKind::IndirectArgs, 0, 0, 0x7000, 0, false), data)
    }

    fn indirect_count(data: Vec<u8>) -> Blobbed {
        with_data(buffer(ShaderStageKind::Vertex, BindingSourceKind::IndirectCount, 0, 0, 0x8000, 0, false), data)
    }

    fn index_buffer(indices: &[u16]) -> Blobbed {
        let mut ib = buffer(ShaderStageKind::Vertex, BindingSourceKind::IndexBuffer, 0, 0, 0x4_0000, 0, false);
        ib.dxgi_format = DXGI_R16_UINT;
        with_data(ib, indices.iter().flat_map(|i| i.to_le_bytes()).collect())
    }

    fn gfx_indirect_plan(
        first: StageRole,
        kind: DispatchKind,
        args: Vec<u32>,
        extra: Vec<Blobbed>,
        profiles: BTreeMap<TargetId, TargetDeviceProfile>,
        mode: ReplayMode,
    ) -> Result<FrozenCoveragePlan, Vec<String>> {
        let pso = PipelineRecord { shaders: vec![(role_catalog_idx(first), vs_hash()), (1, ps_hash())], ..ps::color_pso(&[28]) };
        let mut sample = ps::draw_sample(Vec::new(), kind, args);
        sample.stages[0].stage = role_proto(first) as i32;
        sample.stages[0].shader_hash_id = 2;
        sample.stages[1].shader_hash_id = 3;
        let mut bindings = vec![bare(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32))];
        bindings.extend(extra);
        let cap = loaded(vec![header(&[])], vec![(sample, bindings)]);
        let pipelines = pipeline_catalog(&[pso]);
        let stage1 = stage1_filter_captures_for_mode(&[("cap0", &cap)], &shader_catalog(), &pipelines, mode);
        let mut reqs = gfx_reqs(vec![ps::semantic("SV_Target", 0, IO_KIND_TARGET, 0)]);
        reqs[0] = requirements(first, vs_hash());
        let translated = stage1
            .candidates
            .iter()
            .flat_map(|c| REQUIRED_TARGETS.map(|t| ((c.case_id.clone(), t), ok_set(reqs.clone()))))
            .collect();
        stage2_finalize_coverage_for_mode(&stage1, &[("cap0", &cap)], &pipelines, &translated, &profiles, mode)
    }

    fn single(plan: Result<FrozenCoveragePlan, Vec<String>>) -> Result<SampleDisposition, Vec<String>> {
        let plan = plan?;
        assert_eq!(plan.total_samples, 1);
        Ok(plan.dispositions.into_values().next().unwrap())
    }

    #[test]
    fn diff_admits_draw_indirect_with_and_without_count() {
        let run = |args: Vec<u32>, extra: Vec<Blobbed>, mode| {
            gfx_indirect_plan(StageRole::Vertex, DispatchKind::DrawIndirect, args, extra, profiles(), mode)
        };
        let one = || indirect_words(&[&[3, 1, 0, 0]], 16);
        assert_eq!(
            admitted_dispatch(run(vec![0, 16, 1, 0, 0], vec![one()], ReplayMode::Diff)),
            ValidatedDispatch::DrawIndirect { stride: 16, max_count: 1, has_count: false, effective_count: 1 }
        );
        assert_eq!(single(run(vec![0, 16, 1, 0, 0], vec![one()], ReplayMode::Acceptance)), excluded(ExclusionReason::IndirectBudgetDependent));
        let two = || indirect_words(&[&[3, 1, 0, 0], &[6, 1, 0, 0]], 16);
        assert_eq!(
            admitted_dispatch(run(vec![0, 16, 2, 1, 0], vec![two(), indirect_count(5u32.to_le_bytes().to_vec())], ReplayMode::Diff)),
            ValidatedDispatch::DrawIndirect { stride: 16, max_count: 2, has_count: true, effective_count: 2 },
            "count clamps to max_count"
        );
        assert_eq!(
            admitted_dispatch(run(vec![0, 16, 2, 1, 0], vec![two(), indirect_count(1u32.to_le_bytes().to_vec())], ReplayMode::Diff)),
            ValidatedDispatch::DrawIndirect { stride: 16, max_count: 2, has_count: true, effective_count: 1 }
        );
        assert_eq!(
            single(run(vec![0, 16, 2, 1, 0], vec![two(), indirect_count(1u32.to_le_bytes().to_vec())], ReplayMode::Acceptance)),
            excluded(ExclusionReason::IndirectBudgetDependent)
        );
        assert_eq!(single(run(vec![1, 16, 1, 0, 0], vec![one()], ReplayMode::Diff)), excluded(ExclusionReason::UnsupportedIndirectArgs), "kind word");
        assert_eq!(single(run(vec![0, 12, 1, 0, 0], vec![one()], ReplayMode::Diff)), excluded(ExclusionReason::UnsupportedIndirectArgs), "stride below 16");
        assert_eq!(single(run(vec![0, 16, 2, 0, 0], vec![one()], ReplayMode::Diff)), excluded(ExclusionReason::UnsupportedIndirectArgs), "span past blob");
        assert_eq!(single(run(vec![0, 16, 1, 0, 2], vec![one()], ReplayMode::Diff)), excluded(ExclusionReason::UnsupportedIndirectArgs));
    }

    #[test]
    fn diff_rejects_bad_indirect_counts() {
        let run = |args: Vec<u32>, extra: Vec<Blobbed>| {
            single(gfx_indirect_plan(StageRole::Vertex, DispatchKind::DrawIndirect, args, extra, profiles(), ReplayMode::Diff))
        };
        let one = || indirect_words(&[&[3, 1, 0, 0]], 16);
        let count = |data: Vec<u8>| indirect_count(data);
        let bad = excluded(ExclusionReason::UnsupportedIndirectCount);
        assert_eq!(run(vec![0, 16, 1, 1, 0], vec![one()]), bad, "count flag without a count buffer");
        assert_eq!(run(vec![0, 16, 1, 0, 0], vec![one(), count(vec![1, 0, 0, 0])]), bad, "count buffer without the flag");
        assert_eq!(run(vec![0, 16, 1, 1, 0], vec![one(), count(vec![1, 0])]), bad, "short count buffer");
        assert_eq!(run(vec![0, 16, 1, 1, 0], vec![one(), bare(buffer(ShaderStageKind::Vertex, BindingSourceKind::IndirectCount, 0, 0, 0x8000, 0, false))]), bad, "count blob missing");
        assert_eq!(run(vec![0, 16, 1, 1, 0], vec![one(), count(vec![1, 0, 0, 0]), count(vec![2, 0, 0, 0])]), bad, "two count buffers");
        assert_eq!(run(vec![0, 16, 1, 2, 0], vec![one()]), excluded(ExclusionReason::UnsupportedIndirectArgs));
    }

    #[test]
    fn diff_admits_draw_indexed_indirect_with_a_typed_index_buffer() {
        let run = |args: Vec<u32>, extra: Vec<Blobbed>, mode| {
            gfx_indirect_plan(StageRole::Vertex, DispatchKind::DrawIndexedIndirect, args, extra, profiles(), mode)
        };
        let rec = || indirect_words(&[&[3, 1, 0, 0, 0]], 20);
        assert_eq!(
            admitted_dispatch(run(vec![1, 20, 1, 0, 0], vec![rec(), index_buffer(&[0, 1, 2])], ReplayMode::Diff)),
            ValidatedDispatch::DrawIndexedIndirect { stride: 20, max_count: 1, has_count: false, effective_count: 1 }
        );
        assert_eq!(
            admitted_dispatch(run(vec![1, 20, 1, 1, 0], vec![rec(), index_buffer(&[0, 1, 2]), indirect_count(vec![0; 4])], ReplayMode::Diff)),
            ValidatedDispatch::DrawIndexedIndirect { stride: 20, max_count: 1, has_count: true, effective_count: 0 }
        );
        assert_eq!(
            single(run(vec![1, 20, 1, 0, 0], vec![rec(), index_buffer(&[0, 1, 2])], ReplayMode::Acceptance)),
            excluded(ExclusionReason::IndirectBudgetDependent)
        );
        assert_eq!(single(run(vec![1, 20, 1, 0, 0], vec![rec()], ReplayMode::Diff)), excluded(ExclusionReason::MissingRequiredBinding));
        let mut wide = index_buffer(&[0, 1, 2]);
        wide.binding.dxgi_format = 28;
        assert_eq!(single(run(vec![1, 20, 1, 0, 0], vec![rec(), wide], ReplayMode::Diff)), excluded(ExclusionReason::UnsupportedBindingKind));
        assert_eq!(
            single(run(vec![1, 16, 1, 0, 0], vec![indirect_words(&[&[3, 1, 0, 0]], 16), index_buffer(&[0])], ReplayMode::Diff)),
            excluded(ExclusionReason::UnsupportedIndirectArgs),
            "stride below 20"
        );
    }

    #[test]
    fn diff_admits_mesh_indirect_and_checks_every_executed_record() {
        let run = |args: Vec<u32>, extra: Vec<Blobbed>, profiles, mode| {
            single(gfx_indirect_plan(StageRole::Mesh, DispatchKind::DispatchMeshIndirect, args, extra, profiles, mode))
        };
        let groups = |records: &[&[u32]]| indirect_words(records, 12);
        let admitted = run(vec![10, 12, 1, 0, 0], vec![groups(&[&[2, 1, 1]])], profiles(), ReplayMode::Diff);
        assert_eq!(admitted, Ok(SampleDisposition::Admitted { stage_combo: StageCombo::MeshPixel, dispatch_kind: dispatch_kind_label(DispatchKind::DispatchMeshIndirect).into() }));
        assert_eq!(
            admitted_dispatch(gfx_indirect_plan(StageRole::Mesh, DispatchKind::DispatchMeshIndirect, vec![10, 12, 1, 0, 0], vec![groups(&[&[2, 1, 1]])], profiles(), ReplayMode::Diff)),
            ValidatedDispatch::MeshIndirect { stride: 12, max_count: 1, has_count: false, effective_count: 1 }
        );
        assert_eq!(
            run(vec![10, 12, 1, 0, 0], vec![groups(&[&[2, 1, 1]])], profiles(), ReplayMode::Acceptance),
            excluded(ExclusionReason::IndirectBudgetDependent)
        );
        assert_eq!(
            run(vec![8, 12, 1, 0, 0], vec![groups(&[&[2, 1, 1]])], profiles(), ReplayMode::Diff),
            excluded(ExclusionReason::UnsupportedIndirectArgs),
            "the mesh kind word is 10, not the proto enum value"
        );
        let wide = || groups(&[&[2, 1, 1], &[70_000, 1, 1]]);
        assert_eq!(run(vec![10, 12, 2, 0, 0], vec![wide()], profiles(), ReplayMode::Diff), excluded(ExclusionReason::ExceedsDeviceLimits));
        assert!(
            is_admitted(&run(vec![10, 12, 2, 1, 0], vec![wide(), indirect_count(1u32.to_le_bytes().to_vec())], profiles(), ReplayMode::Diff)),
            "the count buffer never reaches the oversized record"
        );
        let mut tight = profiles();
        tight.get_mut(&TargetId::RadvW32).unwrap().max_mesh_work_group_total_count = 1;
        assert_eq!(run(vec![10, 12, 1, 0, 0], vec![groups(&[&[2, 1, 1]])], tight, ReplayMode::Diff), excluded(ExclusionReason::ExceedsDeviceLimits));
        let mut few = profiles();
        few.get_mut(&TargetId::Rtx4090W32).unwrap().max_draw_indirect_count = 1;
        assert_eq!(run(vec![10, 12, 2, 0, 0], vec![groups(&[&[1, 1, 1], &[1, 1, 1]])], few, ReplayMode::Diff), excluded(ExclusionReason::ExceedsDeviceLimits));
    }

    #[test]
    fn captured_buffer_shift_is_trusted_only_on_diff_pass_state() {
        let srv = BindingSourceKind::TableSrv;
        let prove = |fmt, offset, len, stride, shifts, strides, shift| {
            prove_buffer_shift(srv, fmt, offset, len, 0, stride, shifts, strides, Some(shift))
        };
        let unproven = Err(ExclusionReason::UnprovenBufferShift);
        for shift in [0, 4, 8, 12] {
            assert_eq!(prove(DXGI_R32_TYPELESS, 0, 64, None, true, false, shift), Ok((shift, 1)), "raw shift {shift}");
        }
        for shift in [16, 17, u32::MAX] {
            assert_eq!(prove(DXGI_R32_TYPELESS, 0, 64, None, true, false, shift), unproven, "shift {shift} >= 16");
            assert_eq!(prove(42, 0, 64, None, true, false, shift), unproven, "typed shift {shift} >= 16");
        }
        assert_eq!(prove(DXGI_R32_TYPELESS, 0, 64, None, true, false, 6), unproven, "not dword aligned");
        assert_eq!(prove(DXGI_R32_TYPELESS, 8, 64, None, true, false, 4), unproven, "copy start not 16-aligned");
        assert_eq!(prove(DXGI_R32_TYPELESS, 0, 4, None, true, false, 4), unproven, "shift past the window");
        assert_eq!(prove(DXGI_R32_TYPELESS, 0, 0, None, true, false, 0), unproven, "empty window");
        assert_eq!(prove(0, 0, 36, Some(16), true, true, 4), Ok((4, 16)), "matches byte_len % 16");
        assert_eq!(prove(0, 0, 36, Some(16), true, true, 8), unproven, "disagrees with byte_len % 16");
        assert_eq!(prove(0, 0, 40, Some(12), true, true, 4), Ok((4, 12)), "unaligned stride proven by capture");
        assert_eq!(prove(0, 0, 40, Some(6), true, true, 4), Err(ExclusionReason::MissingBufferStride));
        assert_eq!(prove(0, 0, 40, None, true, true, 4), Err(ExclusionReason::MissingBufferStride));
        assert_eq!(prove(0, 0, 40, None, true, false, 4), Ok((4, 1)));
        assert_eq!(prove(42, 4, 36, None, true, true, 0), Ok((0, 4)), "typed views have no window");
        assert_eq!(prove(42, 0, 36, None, true, true, 4), unproven, "typed views never shift");
        assert_eq!(prove_buffer_shift(BindingSourceKind::TableCbv, 0, 4, 36, 0, None, true, true, Some(15)), Ok((0, 0)));

        let mut b = buffer(ShaderStageKind::Compute, srv, 1, 0, 0x4000, 64, false);
        b.buffer_shift = 8;
        let mut sample = cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], Vec::new());
        assert_eq!(captured_buffer_shift(&b, &sample, ReplayMode::Diff), None, "legacy sample");
        sample.pso_state_hash = 9;
        assert_eq!(captured_buffer_shift(&b, &sample, ReplayMode::Diff), Some(8));
        assert_eq!(captured_buffer_shift(&b, &sample, ReplayMode::Acceptance), None);
    }

    #[test]
    fn replay_texture_format_casts_only_same_texel_views_in_diff() {
        let tex = |resource: u32, view: u32| v1::BoundResourceInput {
            dxgi_format: resource,
            view_dxgi_format: view,
            ..Default::default()
        };
        let fmt = |dxgi, layout| Some(ReplayTextureFormat { dxgi, layout });
        let diff = |resource, view, storage| replay_texture_format(&tex(resource, view), storage, ReplayMode::Diff);
        for (resource, view) in [(28, 29), (28, 42), (40, 41), (44, 46), (45, 46), (45, 47), (28, 54)] {
            assert_eq!(
                replay_texture_format(&tex(resource, view), false, ReplayMode::Acceptance),
                None,
                "Acceptance fails closed on cast view {view}"
            );
        }
        assert_eq!(replay_texture_format(&tex(28, 0), false, ReplayMode::Acceptance), fmt(28, 28));
        assert_eq!(replay_texture_format(&tex(28, 28), false, ReplayMode::Acceptance), fmt(28, 28));
        assert_eq!(diff(28, 0, false), fmt(28, 28), "legacy view 0");
        assert_eq!(diff(28, 28, true), fmt(28, 28));
        assert_eq!(diff(28, 29, false), fmt(29, 29), "sRGB view of UNORM");
        assert_eq!(diff(27, 28, true), fmt(28, 28), "typed view of typeless");
        assert_eq!(diff(28, 42, true), fmt(42, 42), "R32_UINT bit cast");
        assert_eq!(diff(24, 41, false), fmt(41, 41), "R32_FLOAT bit cast of R10G10B10A2");
        assert_eq!(diff(39, 41, false), fmt(41, 41), "R32_FLOAT view of R32_TYPELESS");
        assert_eq!(diff(40, 41, false), fmt(40, 41), "D32 depth plane");
        assert_eq!(diff(20, 21, false), fmt(40, 41), "D32S8 depth plane");
        assert_eq!(diff(19, 21, false), fmt(40, 41));
        assert_eq!(diff(55, 56, false), fmt(55, 56), "D16 depth plane");
        assert_eq!(diff(40, 41, true), None, "depth planes are never storage");
        assert_eq!(diff(44, 46, false), fmt(40, 41), "D24 typeless depth plane unpacks to D32_SFLOAT in Diff mode");
        assert_eq!(diff(45, 46, false), fmt(40, 41), "D24S8 depth plane unpacks to D32_SFLOAT in Diff mode");
        assert_eq!(diff(45, 46, true), None, "D24 depth planes are never storage");
        assert!(is_d24_depth_plane_view(44, 46));
        assert!(is_d24_depth_plane_view(45, 46));
        assert!(!is_d24_depth_plane_view(45, 47));
        assert!(!is_d24_depth_plane_view(40, 41));
        assert_eq!(diff(45, 47, false), fmt(62, 62), "stencil plane replays as R8_UINT in Diff mode");
        assert_eq!(diff(20, 22, false), fmt(62, 62), "stencil plane replays as R8_UINT in Diff mode");
        assert_eq!(diff(19, 22, false), fmt(62, 62), "D32S8 typeless stencil plane replays as R8_UINT in Diff mode");
        assert_eq!(diff(20, 22, true), None, "stencil planes are never storage");
        for (view, stand_in) in [(86, 28), (115, 28), (67, 10)] {
            for storage in [false, true] {
                assert_eq!(diff(stand_in, view, storage), fmt(stand_in, stand_in), "{view} is hosted as {stand_in}, storage={storage}");
            }
            assert_eq!(replay_texture_format(&tex(stand_in, view), false, ReplayMode::Acceptance), None);
        }
        for (resource, view) in [(86, 28), (10, 28), (42, 86), (29, 86), (27, 86), (28, 85)] {
            assert_eq!(diff(resource, view, false), None, "{resource} never stands in for {view}");
        }
        assert_eq!(diff(28, 54, false), None, "texel size differs");
        assert_eq!(diff(28, 27, false), None, "typeless view");
        assert_eq!(diff(71, 72, false), fmt(72, 72), "BC non-storage cast allowed in Diff mode");
        assert_eq!(diff(71, 72, true), None, "BC formats are never storage");
        assert_eq!(replay_texture_vk_format(fmt(40, 41).unwrap(), false, ReplayMode::Diff), Some(vk::Format::D32_SFLOAT));
        assert_eq!(replay_texture_vk_format(fmt(55, 56).unwrap(), false, ReplayMode::Diff), Some(vk::Format::D16_UNORM));
        assert_eq!(replay_texture_vk_format(fmt(29, 29).unwrap(), false, ReplayMode::Diff), Some(vk::Format::R8G8B8A8_SRGB));
    }

    #[test]
    fn single_mip_texture_span_does_not_overcount_full_mip_chain() {
        let mut a = at_va(texture_sub(BindingSourceKind::TableUav, 1, 12, 0, 0, (4096, 3640), 1, 1), 0x1c63_dd0000);
        a.dxgi_format = 62;
        a.byte_len = 4096 * 3640;
        let mut b = at_va(texture_sub(BindingSourceKind::TableUav, 1, 13, 0, 0, (4096, 3640), 1, 1), 0x1c62_ed0000);
        b.dxgi_format = 62;
        b.byte_len = 4096 * 3640;
        assert_eq!(diff_alias(&[a, b]), Ok(()));
    }

    #[test]
    fn diff_only_heap_and_user_view_address_keep_acceptance_fail_closed() {
        use vesuvite_shader::emit::{USER_VIEW_ADDRESS, UserData};
        use vesuvite_shader::emit_spirv::BIND_SAMPLED_IMAGE;
        use vesuvite_shader::native_meta::FssmDynamicHeapAccess;
        use vesuvite_shader::v2::ir::{AccessRole, DescKind, ImageDim, ImageShape};
        use vesuvite_shader::{AccessProvenance, ProvenanceArm, VerifiedProvenance};

        let img2d = DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false });
        let ap = |kind, role, arms, storage, bounds_verified| AccessProvenance {
            offset: 0,
            kind,
            role,
            arms,
            bounds_verified,
            non_uniform: false,
            storage,
            texel: None,
            depth: false,
            title_limit: None,
        };
        let dh_img = FssmDynamicHeapAccess { known: true, read_image: true, ..FssmDynamicHeapAccess::NONE };
        let prov = VerifiedProvenance {
            compiler_verified: true,
            accesses: Some(vec![
                ap(img2d, AccessRole::Sample, vec![ProvenanceArm::HeapDynamic], false, true),
                ap(img2d, AccessRole::Sample, vec![ProvenanceArm::Table { slot: 0, entry: 2 }, ProvenanceArm::Table { slot: 0, entry: 3 }], false, true),
            ]),
            loop_caps: Vec::new(),
            loop_cap_guards: Some(Vec::new()),
            has_loop_back_edges: false,
            has_loop_report: false,
        };
        let compat = super::super::translate::compute_diff_heap_compat(&prov, &[], &[], &[], &BTreeSet::from([(0u8, 1u32)]), &[], &dh_img, false, false, false);
        assert!(compat.diff_only_allowed);
        assert_eq!(compat.null_clamped_heap_reads, 1);
        assert_eq!(compat.multi_table_selects, 1);
        assert_eq!(compat.multi_table_slots, BTreeSet::from([(0u8, 2u32), (0u8, 3u32)]));
        assert!(compat.readonly_table_slots.contains(&(0, 1)));

        let mut req = requirements(StageRole::Compute, 0x5cf0);
        req.dynamic_heap_unsafe = true;
        req.diff_heap_compat = compat;
        req.required_table_slots.insert((0, 1));
        req.proven_set0_slots = vec![(BIND_SAMPLED_IMAGE, ProvenSlot::DynamicOrUnknown)];
        assert_eq!(check_shader_features_for_mode(&req, ReplayMode::Acceptance), Err(ExclusionReason::DynamicOrDirectHeapAccess));
        assert_eq!(check_shader_features_for_mode(&req, ReplayMode::Diff), Ok(()));
        assert_eq!(check_proven_slots_for_mode(&req, ReplayMode::Acceptance), Err(ExclusionReason::DynamicOrDirectHeapAccess));
        assert_eq!(check_proven_slots_for_mode(&req, ReplayMode::Diff), Ok(()));

        let with = |touched: Option<u32>, clean_heap: bool| {
            let sample = v1::PipelineInputSample { touched_heap_slots: touched, ..Default::default() };
            check_shader_features_for_sample(StageRole::Compute, &req, Some(&sample), ReplayMode::Diff, clean_heap)
        };
        assert_eq!(with(None, false), Err(ExclusionReason::UnrecordedHeapRead), "nobody knows what it read, so no empty view stands in");
        assert_eq!(with(Some(1), false), Err(ExclusionReason::UnrecordedHeapRead));
        assert_eq!(with(Some(0), false), Ok(()), "the probe saw that it read nothing");
        assert_eq!(with(None, true), Ok(()), "the slots are in the capture");

        let empty_cap = loaded(Vec::new(), Vec::new());
        let empty_inputs = empty_cap.validated_inputs().unwrap();
        let clean_sample = v1::PipelineInputSample { ..Default::default() };
        assert_eq!(check_binding_coverage_for_mode(StageRole::Compute, &req, &clean_sample, &empty_inputs, ReplayMode::Acceptance), Err(ExclusionReason::MissingRequiredBinding));
        assert_eq!(check_binding_coverage_for_mode(StageRole::Compute, &req, &clean_sample, &empty_inputs, ReplayMode::Diff), Ok(()));

        let mut dirty_sample = clean_sample;
        dirty_sample.truncated_by_pass_cap = true;
        assert_eq!(check_binding_coverage_for_mode(StageRole::Compute, &req, &dirty_sample, &empty_inputs, ReplayMode::Diff), Err(ExclusionReason::MissingRequiredBinding));

        let sampler_prov = VerifiedProvenance {
            accesses: Some(vec![ap(DescKind::Sampler, AccessRole::Sample, vec![ProvenanceArm::HeapDynamic], false, true)]),
            ..prov
        };
        let sampler_compat = super::super::translate::compute_diff_heap_compat(&sampler_prov, &[], &[], &[], &BTreeSet::new(), &[], &dh_img, true, false, false);
        assert!(!sampler_compat.diff_only_allowed);

        let mut ud_req = requirements(StageRole::Compute, 0x5cf0);
        ud_req.user_data = vec![UserData { index: 0, slot: 0, root: RootType::Other(USER_VIEW_ADDRESS), dword: 0 }];
        ud_req.user_data_dwords = 1;
        let ud_sample = cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], vec![0]);
        assert_eq!(check_user_data_for_mode(StageRole::Compute, &ud_req, &ud_sample, ReplayMode::Acceptance), Err(ExclusionReason::UnsupportedShaderFeature));
        assert_eq!(check_user_data_for_mode(StageRole::Compute, &ud_req, &ud_sample, ReplayMode::Diff), Ok(()));
    }

    #[test]
    fn resource_heap_admission_covers_both_modes_and_rejects_dirty_or_nonzero_root_slot() {
        let mut req = requirements(StageRole::Compute, 0xfeed_cafe);
        req.dynamic_heap_unsafe = true;
        req.proven_set0_slots = vec![
            (BIND_STORAGE_BUFFER, ProvenSlot::DynamicOrUnknown),
            (BIND_STORAGE_BUFFER, ProvenSlot::ExactConst(7)),
        ];
        let heap_buf = |root_slot: u32, offset: u32| v1::BoundResourceInput {
            stage: ShaderStageKind::Compute as i32,
            source: BindingSourceKind::ResourceHeap as i32,
            root_slot,
            table_slot_offset: offset,
            resource_kind: ResourceKind::Buffer as i32,
            writable_uav: true,
            title_gpu_va: 0x10_0000,
            byte_len: 64,
            ..Default::default()
        };
        let mut clean = cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], vec![]);
        clean.bindings.push(heap_buf(0, 12));
        assert!(sample_has_clean_resource_heap(&clean, ReplayMode::Acceptance));
        assert!(sample_has_clean_resource_heap(&clean, ReplayMode::Diff));
        let layout = sample_heap_layout(&clean, ReplayMode::Acceptance).unwrap();
        assert_eq!(layout.title_limit, 13);
        assert_eq!(layout.loop_report_slot(), 15);
        assert_eq!(layout.first_live_slot(), 16);
        assert_eq!(check_shader_features_for_heap(&req, ReplayMode::Acceptance, true), Ok(()));
        assert_eq!(check_shader_features_for_heap(&req, ReplayMode::Diff, true), Ok(()));
        assert_eq!(check_proven_slots_for_heap(&req, ReplayMode::Acceptance, layout, true), Ok(()));
        assert_eq!(check_proven_slots_for_heap(&req, ReplayMode::Diff, layout, true), Ok(()));

        // Direct slot inside live table range stays rejected even with a clean ResourceHeap.
        let mut bad_slot_req = req.clone();
        bad_slot_req.proven_set0_slots = vec![(BIND_STORAGE_BUFFER, ProvenSlot::ExactConst(layout.first_live_slot()))];
        assert_eq!(
            check_proven_slots_for_heap(&bad_slot_req, ReplayMode::Acceptance, layout, true),
            Err(ExclusionReason::DynamicOrDirectHeapAccess)
        );

        let mut bad_root = clean.clone();
        bad_root.bindings[0].root_slot = 1;
        assert!(!sample_has_clean_resource_heap(&bad_root, ReplayMode::Acceptance));
        assert!(!sample_has_clean_resource_heap(&bad_root, ReplayMode::Diff));

        let mut unsup_heap = clean.clone();
        unsup_heap.unsupported_bindings.push(v1::UnsupportedBinding {
            stage: ShaderStageKind::Compute as i32,
            source: BindingSourceKind::ResourceHeap as i32,
            root_slot: 0,
            table_slot_offset: 13,
            reason: v1::UnsupportedBindingReason::UnresolvedBacking as i32,
            ..Default::default()
        });
        assert!(!sample_has_clean_resource_heap(&unsup_heap, ReplayMode::Acceptance));
        assert!(!sample_has_clean_resource_heap(&unsup_heap, ReplayMode::Diff));

        let mut set_heap = TranslatedStageSet {
            stages: vec![TranslatedStageModule {
                role: StageRole::Compute,
                shader_hash: 0xfeed_cafe,
                spirv_words: Vec::new(),
                required_subgroup_size: None,
                static_samplers: Vec::new(),
                requirements: req,
            }],
            rect_list_gs_words: None,
            stage_waves: BTreeMap::new(),
        };
        assert!(slot_is_required_for_diff(
            ShaderStageKind::Compute as i32,
            BindingSourceKind::ResourceHeap as i32,
            0,
            12,
            &clean,
            &[&set_heap],
            None,
        ));
        set_heap.stages[0].requirements.dynamic_heap_unsafe = false;
        assert!(!slot_is_required_for_diff(
            ShaderStageKind::Compute as i32,
            BindingSourceKind::ResourceHeap as i32,
            0,
            12,
            &clean,
            &[&set_heap],
            None,
        ));
    }

    #[test]
    fn diff_aliasing_resource_heap_rect_resource_mips_and_attachment_view_span() {
        let mut heap_uav = at_va(texture_sub(BindingSourceKind::ResourceHeap, 0, 5, 0, 0, (64, 32), 1, 1), 0x200_0000);
        heap_uav.writable_uav = true;
        let mut heap_srv = at_va(texture_sub(BindingSourceKind::ResourceHeap, 0, 6, 0, 1, (64, 32), 1, 1), 0x200_0000);
        heap_srv.writable_uav = false;
        assert_eq!(texture_subresource_rect(&heap_uav), (0..1, 0..1, PLANE_DEPTH));
        assert_eq!(diff_alias(&[heap_uav, heap_srv]), Ok(()));

        // Adjacent 64x32x4 (0x2000-byte) single-mip attachments with resource_mip_levels == 0 compare view_span.
        let rt0 = at_va(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32), 0x100_0000);
        let rt1 = at_va(ps::attachment(BindingSourceKind::RenderTarget, 1, 28, 64, 32), 0x100_2000);
        let dsv = at_va(ps::attachment(BindingSourceKind::DepthTarget, 0, 40, 64, 32), 0x100_4000);
        assert_eq!(diff_alias(&[rt0.clone(), rt1.clone(), dsv]), Ok(()));
        let rt_overlap = at_va(ps::attachment(BindingSourceKind::RenderTarget, 1, 28, 64, 32), 0x100_1000);
        assert_eq!(diff_alias(&[rt0.clone(), rt_overlap]), ALIAS);

        // Explicit resource_mip_levels == 1 narrows attachment span against an SRV too.
        let mut rt_single_mip = rt0;
        rt_single_mip.resource_mip_levels = 1;
        let srv_adj = at_va(texture_sub(BindingSourceKind::TableSrv, 0, 1, 0, 0, (8, 8), 1, 1), 0x100_2000);
        assert_eq!(diff_alias(&[rt_single_mip, srv_adj]), Ok(()));
    }

    #[test]
    fn diff_aliasing_shared_buffer_clusters_verify_alignment_and_bytes() {
        let mut post_w13 = cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], Vec::new());
        post_w13.pso_state_hash = 0x1234;
        let payload: Vec<u8> = (0u8..64).collect();
        let uav = with_data(buffer(ShaderStageKind::Compute, BindingSourceKind::RootUav, 0, 0, 0x10_0000, 64, true), payload.clone());
        let srv_same = with_data(buffer(ShaderStageKind::Compute, BindingSourceKind::RootSrv, 1, 0, 0x10_0000, 64, false), payload.clone());
        let srv_sub = with_data(buffer(ShaderStageKind::Compute, BindingSourceKind::TableSrv, 2, 0, 0x10_0010, 32, false), payload[16..48].to_vec());
        let cap_ok = loaded(vec![header(&[])], vec![(post_w13.clone(), vec![uav, srv_same, srv_sub])]);
        let blobs_ok = cap_ok.validated_inputs().unwrap();
        let b_ok = &cap_ok.read.capture.pipeline_inputs[0].bindings;
        assert_eq!(check_writable_aliasing_for_sample_with_blobs(b_ok, &post_w13, Some(&blobs_ok), ReplayMode::Diff), Ok(()));
        assert_eq!(check_writable_aliasing_for_sample_with_blobs(b_ok, &post_w13, Some(&blobs_ok), ReplayMode::Acceptance), ALIAS);

        // Misaligned relative offset (not a multiple of 16) fails closed.
        let uav2 = with_data(buffer(ShaderStageKind::Compute, BindingSourceKind::RootUav, 0, 0, 0x10_0000, 64, true), payload.clone());
        let srv_misaligned = with_data(buffer(ShaderStageKind::Compute, BindingSourceKind::RootSrv, 1, 0, 0x10_0004, 32, false), payload[4..36].to_vec());
        let cap_mis = loaded(vec![header(&[])], vec![(post_w13.clone(), vec![uav2, srv_misaligned])]);
        let blobs_mis = cap_mis.validated_inputs().unwrap();
        assert_eq!(
            check_writable_aliasing_for_sample_with_blobs(&cap_mis.read.capture.pipeline_inputs[0].bindings, &post_w13, Some(&blobs_mis), ReplayMode::Diff),
            ALIAS
        );

        // Conflicting overlapping bytes fail closed.
        let mut bad_slice = payload[16..48].to_vec();
        bad_slice[0] ^= 0xff;
        let uav3 = with_data(buffer(ShaderStageKind::Compute, BindingSourceKind::RootUav, 0, 0, 0x10_0000, 64, true), payload);
        let srv_bad = with_data(buffer(ShaderStageKind::Compute, BindingSourceKind::RootSrv, 1, 0, 0x10_0010, 32, false), bad_slice);
        let cap_bad = loaded(vec![header(&[])], vec![(post_w13.clone(), vec![uav3, srv_bad])]);
        let blobs_bad = cap_bad.validated_inputs().unwrap();
        assert_eq!(
            check_writable_aliasing_for_sample_with_blobs(&cap_bad.read.capture.pipeline_inputs[0].bindings, &post_w13, Some(&blobs_bad), ReplayMode::Diff),
            ALIAS
        );
    }

    #[test]
    fn diff_aliasing_shared_buffer_clusters_apply_captured_buffer_shift() {
        let mut post_w13 = cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], Vec::new());
        post_w13.pso_state_hash = 0x1234;
        let legacy = cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], Vec::new());
        let payload: Vec<u8> = (0..0x200usize).map(|i| (i & 0xff) as u8).collect();
        let uav = with_data(buffer(ShaderStageKind::Compute, BindingSourceKind::TableUav, 0, 185, 0x10_0000, 0x200, true), payload.clone());
        let mut srv_raw = buffer(ShaderStageKind::Compute, BindingSourceKind::TableSrv, 0, 25, 0x10_0108, 0x88, false);
        srv_raw.byte_offset = 0x100;
        srv_raw.buffer_shift = 8;
        assert_eq!(buffer_blob_base_va(&srv_raw, &post_w13, ReplayMode::Diff), Some(0x10_0100));
        assert_eq!(buffer_blob_base_va(&srv_raw, &post_w13, ReplayMode::Acceptance), Some(0x10_0108));
        assert_eq!(buffer_blob_base_va(&srv_raw, &legacy, ReplayMode::Diff), Some(0x10_0108));
        let mut underflow_buf = srv_raw.clone();
        underflow_buf.title_gpu_va = 4;
        assert_eq!(buffer_blob_base_va(&underflow_buf, &post_w13, ReplayMode::Diff), None);

        let srv_ok = with_data(srv_raw.clone(), payload[0x100..0x188].to_vec());
        let cap_ok = loaded(vec![header(&[])], vec![(post_w13.clone(), vec![uav, srv_ok])]);
        let blobs_ok = cap_ok.validated_inputs().unwrap();
        let b_ok = &cap_ok.read.capture.pipeline_inputs[0].bindings;
        assert_eq!(check_writable_aliasing_for_sample_with_blobs(b_ok, &post_w13, Some(&blobs_ok), ReplayMode::Diff), Ok(()));
        assert_eq!(check_writable_aliasing_for_sample_with_blobs(b_ok, &post_w13, Some(&blobs_ok), ReplayMode::Acceptance), ALIAS);

        let mut bad_bytes = payload[0x100..0x188].to_vec();
        bad_bytes[8] ^= 0xff;
        let uav2 = with_data(buffer(ShaderStageKind::Compute, BindingSourceKind::TableUav, 0, 185, 0x10_0000, 0x200, true), payload.clone());
        let cap_bad = loaded(vec![header(&[])], vec![(post_w13.clone(), vec![uav2, with_data(srv_raw.clone(), bad_bytes)])]);
        let blobs_bad = cap_bad.validated_inputs().unwrap();
        assert_eq!(
            check_writable_aliasing_for_sample_with_blobs(&cap_bad.read.capture.pipeline_inputs[0].bindings, &post_w13, Some(&blobs_bad), ReplayMode::Diff),
            ALIAS
        );

        let mut misaligned = srv_raw.clone();
        misaligned.title_gpu_va = 0x10_010c;
        let uav3 = with_data(buffer(ShaderStageKind::Compute, BindingSourceKind::TableUav, 0, 185, 0x10_0000, 0x200, true), payload.clone());
        let cap_mis = loaded(vec![header(&[])], vec![(post_w13.clone(), vec![uav3, with_data(misaligned, payload[0x104..0x18c].to_vec())])]);
        let blobs_mis = cap_mis.validated_inputs().unwrap();
        assert_eq!(
            check_writable_aliasing_for_sample_with_blobs(&cap_mis.read.capture.pipeline_inputs[0].bindings, &post_w13, Some(&blobs_mis), ReplayMode::Diff),
            ALIAS
        );

        let uav4 = with_data(buffer(ShaderStageKind::Compute, BindingSourceKind::TableUav, 0, 185, 0x10_0000, 0x200, true), payload.clone());
        let cap_uf = loaded(vec![header(&[])], vec![(post_w13.clone(), vec![uav4, with_data(underflow_buf, payload[0..0x88].to_vec())])]);
        let blobs_uf = cap_uf.validated_inputs().unwrap();
        assert_eq!(
            check_writable_aliasing_for_sample_with_blobs(&cap_uf.read.capture.pipeline_inputs[0].bindings, &post_w13, Some(&blobs_uf), ReplayMode::Diff),
            ALIAS
        );

        let mut rt = at_va(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32), 0x100_0000);
        rt.resource_mip_levels = 1;
        let mut adj_buf = buffer(ShaderStageKind::Compute, BindingSourceKind::TableSrv, 0, 1, 0x100_2004, 64, false);
        adj_buf.buffer_shift = 8;
        assert_eq!(check_writable_aliasing_for_sample(&[rt, adj_buf], &post_w13, ReplayMode::Diff), ALIAS);
    }

    #[test]
    fn diff_aliasing_shared_image_clusters_verify_bytes_dims_and_format_class() {
        const VA: u64 = 0x500_0000;
        let mut post_w13 = cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], Vec::new());
        post_w13.pso_state_hash = 0x5678;

        let uav = with_blob(at_va(texture_sub(BindingSourceKind::TableUav, 0, 0, 0, 0, (8, 4), 1, 1), VA), 0x42);
        let mut srgb_raw = at_va(texture_sub(BindingSourceKind::TableSrv, 0, 1, 0, 0, (8, 4), 1, 1), VA);
        srgb_raw.view_dxgi_format = 29;
        let srv_srgb = with_blob(srgb_raw, 0x42);
        let cap_ok = loaded(vec![header(&[])], vec![(post_w13.clone(), vec![uav, srv_srgb])]);
        let blobs_ok = cap_ok.validated_inputs().unwrap();
        let b_ok = &cap_ok.read.capture.pipeline_inputs[0].bindings;
        assert_eq!(check_writable_aliasing_for_sample_with_blobs(b_ok, &post_w13, Some(&blobs_ok), ReplayMode::Diff), Ok(()));
        assert_eq!(check_writable_aliasing_for_sample_with_blobs(b_ok, &post_w13, Some(&blobs_ok), ReplayMode::Acceptance), ALIAS);

        // Conflicting bytes fail closed.
        let uav_a = with_blob(at_va(texture_sub(BindingSourceKind::TableUav, 0, 0, 0, 0, (8, 4), 1, 1), VA), 0x42);
        let srv_b = with_blob(at_va(texture_sub(BindingSourceKind::TableSrv, 0, 1, 0, 0, (8, 4), 1, 1), VA), 0x99);
        let cap_bad_bytes = loaded(vec![header(&[])], vec![(post_w13.clone(), vec![uav_a, srv_b])]);
        let blobs_bad = cap_bad_bytes.validated_inputs().unwrap();
        assert_eq!(
            check_writable_aliasing_for_sample_with_blobs(&cap_bad_bytes.read.capture.pipeline_inputs[0].bindings, &post_w13, Some(&blobs_bad), ReplayMode::Diff),
            ALIAS
        );

        // Incompatible format class (4B vs 8B texels) fails closed.
        let uav_c = with_blob(at_va(texture_sub(BindingSourceKind::TableUav, 0, 0, 0, 0, (8, 4), 1, 1), VA), 0x42);
        let mut srv_8b = at_va(texture_sub(BindingSourceKind::TableSrv, 0, 1, 0, 0, (8, 4), 1, 1), VA);
        srv_8b.dxgi_format = 10;
        srv_8b.row_pitch = 8 * 8;
        srv_8b.byte_len = 8 * 8 * 4;
        let cap_bad_fmt = loaded(vec![header(&[])], vec![(post_w13.clone(), vec![uav_c, with_blob(srv_8b, 0x42)])]);
        let blobs_fmt = cap_bad_fmt.validated_inputs().unwrap();
        assert_eq!(
            check_writable_aliasing_for_sample_with_blobs(&cap_bad_fmt.read.capture.pipeline_inputs[0].bindings, &post_w13, Some(&blobs_fmt), ReplayMode::Diff),
            ALIAS
        );

        // Attachment overlapping captured-bytes SRV on same (mip, slice, plane) stays fail-closed.
        let rt = bare(at_va(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 8, 4), VA));
        let srv_ov = with_blob(at_va(texture_sub(BindingSourceKind::TableSrv, 0, 1, 0, 0, (8, 4), 1, 1), VA), 0x42);
        let cap_att = loaded(vec![header(&[])], vec![(post_w13.clone(), vec![rt, srv_ov])]);
        let blobs_att = cap_att.validated_inputs().unwrap();
        assert_eq!(
            check_writable_aliasing_for_sample_with_blobs(&cap_att.read.capture.pipeline_inputs[0].bindings, &post_w13, Some(&blobs_att), ReplayMode::Diff),
            ALIAS
        );
    }

    #[test]
    fn raw_buffer_stride_one_and_captured_buffer_stride_admit_cleanly() {
        let srv = BindingSourceKind::TableSrv;
        assert_eq!(prove_buffer_shift(srv, 0, 0, 64, 0, Some(1), false, true, None), Ok((0, 1)));
        assert_eq!(prove_buffer_shift(srv, 0, 0, 64, 0, Some(1), true, true, None), Err(ExclusionReason::UnprovenBufferShift));
        assert_eq!(prove_buffer_shift(srv, 0, 0, 64, 0, Some(1), true, true, Some(4)), Ok((4, 1)));
        assert_eq!(prove_buffer_shift(srv, 0, 0, 64, 0, Some(2), true, true, Some(4)), Err(ExclusionReason::MissingBufferStride));
        assert_eq!(prove_buffer_shift(srv, 0, 0, 64, 0, Some(0), false, false, None), Err(ExclusionReason::MissingBufferStride));

        let mut b = buffer(ShaderStageKind::Compute, srv, 1, 0, 0x4000, 64, false);
        b.buffer_shift = 4;
        let mut s = cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], Vec::new());
        s.pso_state_hash = 9;
        let raw_req = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.required_table_slots.insert((1, 0));
            r.raw_buffer_table_slots.insert((1, 0));
            r.uses_shifts_table = true;
            r.uses_strides_table = true;
        };
        assert!(is_admitted(&finalize_compute_mode(s.clone(), vec![uav_out(), with_blob(b.clone(), 1)], raw_req, ReplayMode::Diff)));

        b.buffer_stride = 16;
        let no_shader_stride = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.required_table_slots.insert((1, 0));
            r.uses_shifts_table = true;
            r.uses_strides_table = true;
        };
        b.buffer_shift = 0;
        assert!(is_admitted(&finalize_compute_mode(s, vec![uav_out(), with_blob(b, 1)], no_shader_stride, ReplayMode::Diff)));
    }

    #[test]
    fn diff_null_table_slot_and_table_slot_bound_null_keep_other_unsupported_fail_closed() {
        let strings = StringTable::from_entries(&[
            StringEntry { id: 10, value: "table_slot_bound_null".into() },
            StringEntry { id: 11, value: "resource_heap_slot_mutated_to_null".into() },
        ]);
        let mut null_u = unsupported(BindingSourceKind::TableUav, 2, v1::UnsupportedBindingReason::UnresolvedBacking);
        null_u.detail_id = 10;
        let mut heap_u = unsupported(BindingSourceKind::ResourceHeap, 0, v1::UnsupportedBindingReason::UnprovenBufferBacking);
        heap_u.detail_id = 11;
        assert!(is_known_null_table_unsupported(&null_u, Some(&strings)));
        assert!(!is_known_null_table_unsupported(&null_u, None));
        assert!(!is_known_null_table_unsupported(&heap_u, Some(&strings)));

        let mut req = requirements(StageRole::Compute, cs_hash());
        root_uav(&mut req);
        req.required_table_slots.insert((2, 0));
        let TranslationOutcome::Ok(set) = ok_set(vec![req.clone()]) else { unreachable!() };

        let mut sample_null = dispatch();
        sample_null.unsupported_bindings.push(null_u.clone());
        assert_eq!(check_diff_unsupported_and_truncation_with_strings(&sample_null, &[&set], None, Some(&strings)), Ok(()));
        assert_eq!(check_diff_unsupported_and_truncation(&sample_null, &[&set], None), Err(ExclusionReason::HasUnsupportedBindings));

        let cap = loaded(vec![header(&[])], vec![(dispatch(), vec![uav_out()])]);
        let blobs = cap.validated_inputs().unwrap();
        let mut cov_sample = sample_null.clone();
        cov_sample.bindings.push(uav_out().binding);
        // Writable required table slot (not in readonly_table_slots) substitutes REPLAY_TITLE_NULL in Diff only.
        assert!(table_slot_allows_null_substitution(&cov_sample, StageRole::Compute, 2, 0, ReplayMode::Diff, Some(&strings)));
        assert!(table_slot_allows_null_substitution(&cov_sample, StageRole::Compute, 2, 4, ReplayMode::Diff, Some(&strings)));
        assert!(!table_slot_allows_null_substitution(&cov_sample, StageRole::Compute, 2, 0, ReplayMode::Diff, None));
        assert!(!table_slot_allows_null_substitution(&cov_sample, StageRole::Compute, 2, 0, ReplayMode::Acceptance, Some(&strings)));
        assert_eq!(check_binding_coverage_for_mode_with_strings(StageRole::Compute, &req, &cov_sample, &blobs, Some(&strings), ReplayMode::Diff), Ok(()));
        assert_eq!(check_binding_coverage_for_mode_with_strings(StageRole::Compute, &req, &cov_sample, &blobs, Some(&strings), ReplayMode::Acceptance), Err(ExclusionReason::MissingRequiredBinding));

        // Blocking unsupported entry on the same slot or whole-sample Unspecified still fails closed.
        let mut blocked = cov_sample.clone();
        blocked.unsupported_bindings = vec![unsupported(BindingSourceKind::TableUav, 2, v1::UnsupportedBindingReason::UnsupportedImageFormat)];
        assert!(!table_slot_allows_null_substitution(&blocked, StageRole::Compute, 2, 0, ReplayMode::Diff, Some(&strings)));
        assert_eq!(check_binding_coverage_for_mode_with_strings(StageRole::Compute, &req, &blocked, &blobs, Some(&strings), ReplayMode::Diff), Err(ExclusionReason::MissingRequiredBinding));

        let mut whole_blocked = cov_sample;
        whole_blocked.unsupported_bindings = vec![unsupported(BindingSourceKind::Unspecified, 0, v1::UnsupportedBindingReason::UnresolvedBacking)];
        assert!(!table_slot_allows_null_substitution(&whole_blocked, StageRole::Compute, 2, 0, ReplayMode::Diff, Some(&strings)));
        assert_eq!(check_binding_coverage_for_mode_with_strings(StageRole::Compute, &req, &whole_blocked, &blobs, Some(&strings), ReplayMode::Diff), Err(ExclusionReason::MissingRequiredBinding));

        let mut heap_req = req;
        heap_req.dynamic_heap_unsafe = true;
        let TranslationOutcome::Ok(heap_set) = ok_set(vec![heap_req]) else { unreachable!() };
        // The host heap still held a view there, so a null view would not be what the draw used.
        let mut sample_heap_null = dispatch();
        sample_heap_null.unsupported_bindings.push(heap_u);
        assert_eq!(
            check_diff_unsupported_and_truncation_with_strings(&sample_heap_null, &[&heap_set], None, Some(&strings)),
            Err(ExclusionReason::HasUnsupportedBindings)
        );
    }

    #[test]
    fn diff_unused_native_layout_dwords_keep_acceptance_and_non_layout_fail_closed() {
        let mut r = requirements(StageRole::Compute, cs_hash());
        root_uav(&mut r);
        view_data(&mut r, RootType::Constants, 2, 0, 0);
        r.native_layout_indices.insert((NATIVE_LAYOUT_CONSTANTS, 2, 0), 0);
        r.user_data_dwords = 2;
        r.unused_native_layout_dwords.insert(1);
        let sample = cs_sample(DispatchKind::Dispatch, vec![1, 1, 1], vec![7, 0xdead_beef]);
        assert_eq!(check_user_data_for_mode(StageRole::Compute, &r, &sample, ReplayMode::Diff), Ok(()));
        assert_eq!(check_user_data_for_mode(StageRole::Compute, &r, &sample, ReplayMode::Acceptance), Err(ExclusionReason::UserDataProvenanceMismatch));

        r.unused_native_layout_dwords.clear();
        assert_eq!(check_user_data_for_mode(StageRole::Compute, &r, &sample, ReplayMode::Diff), Err(ExclusionReason::UserDataProvenanceMismatch));
    }

    #[test]
    fn resource_heap_base_needs_captured_heap_slots_and_a_zero_word() {
        let heap_base = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.dynamic_heap_unsafe = true;
            r.proven_set0_slots.push((BIND_STORAGE_BUFFER, ProvenSlot::DynamicOrUnknown));
            view_data(r, RootType::ResourceHeap, 0, 0, 0);
        };
        let heap_slot = || {
            let mut b = with_blob(buffer(ShaderStageKind::Compute, BindingSourceKind::ResourceHeap, 0, 12, 0x30_0000, 64, false), 3);
            b.binding.buffer_stride = 4;
            b
        };
        let sample = |base: u32| cs_sample(DispatchKind::Dispatch, vec![4, 1, 1], vec![base]);
        let run = |base, slots: Vec<Blobbed>, mode| finalize_compute_mode(sample(base), std::iter::once(uav_out()).chain(slots).collect(), heap_base, mode);
        let one = run(0, vec![heap_slot()], ReplayMode::Diff);
        assert!(is_admitted(&one), "{one:?}");
        assert_eq!(run(0, Vec::new(), ReplayMode::Diff), excluded(ExclusionReason::DynamicOrDirectHeapAccess), "no heap slot was captured");
        assert_eq!(run(32, vec![heap_slot()], ReplayMode::Diff), excluded(ExclusionReason::UserDataProvenanceMismatch), "the replay heap starts at slot 0");
        // The draw read a view the title had since cleared: a null view would not be what it used.
        let mut lost = sample(0);
        lost.unsupported_bindings.push(v1::UnsupportedBinding {
            source: BindingSourceKind::ResourceHeap as i32,
            reason: v1::UnsupportedBindingReason::UnprovenBufferBacking as i32,
            stage: ShaderStageKind::Compute as i32,
            table_slot_offset: 13,
            ..Default::default()
        });
        assert!(!is_admitted(&finalize_compute_mode(lost, vec![uav_out(), heap_slot()], heap_base, ReplayMode::Diff)), "a touched slot was lost");
        assert_eq!(run(0, vec![heap_slot()], ReplayMode::Acceptance), excluded(ExclusionReason::DynamicOrDirectHeapAccess));
    }

    #[test]
    fn dynamic_sampler_table_and_heap_admission_is_provenance_driven() {
        let table_sampler = |slot: u32, offset: u32, words: usize| {
            bare(v1::BoundResourceInput {
                stage: ShaderStageKind::Compute as i32,
                source: BindingSourceKind::TableSampler as i32,
                resource_kind: ResourceKind::Sampler as i32,
                root_slot: slot,
                table_slot_offset: offset,
                sampler_words: vec![0x11; words],
                ..Default::default()
            })
        };
        let heap_sampler = |root_slot: u32, offset: u32, words: usize| {
            bare(v1::BoundResourceInput {
                stage: ShaderStageKind::Compute as i32,
                source: BindingSourceKind::SamplerHeap as i32,
                resource_kind: ResourceKind::Sampler as i32,
                root_slot,
                table_slot_offset: offset,
                sampler_words: vec![0x22; words],
                ..Default::default()
            })
        };

        let table_req = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.uses_dynamic_sampler_heap = true;
            r.required_sampler_table_slots.insert((2, 5));
            r.proven_set0_slots.push((BIND_SAMPLER_HEAP, ProvenSlot::Table { root_slot: 2, table_slot: 5 }));
        };
        assert!(is_admitted(&finalize_compute_mode(dispatch(), vec![uav_out(), table_sampler(2, 5, 4)], table_req, ReplayMode::Diff)));
        assert!(is_admitted(&finalize_compute_mode(dispatch(), vec![uav_out(), table_sampler(2, 5, 13)], table_req, ReplayMode::Diff)));
        assert_eq!(
            finalize_compute_mode(dispatch(), vec![uav_out(), table_sampler(2, 5, 13)], table_req, ReplayMode::Acceptance),
            excluded(ExclusionReason::UnsupportedDynamicSampler)
        );
        assert_eq!(finalize_compute_mode(dispatch(), vec![uav_out()], table_req, ReplayMode::Diff), excluded(ExclusionReason::UnsupportedDynamicSampler));
        assert_eq!(
            finalize_compute_mode(dispatch(), vec![uav_out(), table_sampler(2, 5, 8)], table_req, ReplayMode::Diff),
            excluded(ExclusionReason::UnsupportedBindingKind)
        );
        assert_eq!(
            finalize_compute_mode(dispatch(), vec![uav_out(), table_sampler(2, REPLAY_SAMPLER_HEAP_LEN, 4)], table_req, ReplayMode::Acceptance),
            excluded(ExclusionReason::UnsupportedBindingKind)
        );
        let oob_table_req = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.uses_dynamic_sampler_heap = true;
            r.required_sampler_table_slots.insert((2, REPLAY_SAMPLER_HEAP_LEN));
        };
        assert_eq!(
            finalize_compute_mode(dispatch(), vec![uav_out(), table_sampler(2, REPLAY_SAMPLER_HEAP_LEN, 4)], oob_table_req, ReplayMode::Diff),
            excluded(ExclusionReason::UnsupportedBindingKind)
        );

        let const_heap_req = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.uses_dynamic_sampler_heap = true;
            r.sampler_heap_const_slots.insert(9);
            r.proven_set0_slots.push((BIND_SAMPLER_HEAP, ProvenSlot::ExactConst(9)));
            view_data(r, RootType::SamplerHeap, 0, 0, 0);
        };
        let s_ud = cs_sample(DispatchKind::Dispatch, vec![4, 1, 1], vec![0]);
        assert!(is_admitted(&finalize_compute_mode(s_ud.clone(), vec![uav_out(), heap_sampler(0, 9, 4)], const_heap_req, ReplayMode::Diff)));
        assert_eq!(finalize_compute_mode(s_ud.clone(), vec![uav_out(), heap_sampler(0, 8, 4)], const_heap_req, ReplayMode::Diff), excluded(ExclusionReason::UnsupportedDynamicSampler));
        let bad_heap_err = loaded(vec![header(&[])], vec![(s_ud.clone(), vec![uav_out(), heap_sampler(1, 9, 4)])])
            .validated_inputs()
            .unwrap_err()
            .to_string();
        assert!(bad_heap_err.contains("SamplerHeap") && bad_heap_err.contains("root_slot"), "{bad_heap_err}");
        assert_eq!(check_binding_kinds(&[heap_sampler(1, 9, 4).binding]), Err(ExclusionReason::UnsupportedBindingKind));

        // What the translator reports for `SamplerDescriptorHeap[9]`: the entry is listed, the slot itself reads as unknown.
        let listed_heap_req = |r: &mut TranslatedStageRequirements| {
            const_heap_req(r);
            r.proven_set0_slots.retain(|&(b, _)| b != BIND_SAMPLER_HEAP);
            r.proven_set0_slots.push((BIND_SAMPLER_HEAP, ProvenSlot::DynamicOrUnknown));
        };
        assert!(is_admitted(&finalize_compute_mode(s_ud.clone(), vec![uav_out(), heap_sampler(0, 9, 4)], listed_heap_req, ReplayMode::Diff)));
        assert_eq!(
            finalize_compute_mode(s_ud.clone(), vec![uav_out(), heap_sampler(0, 8, 4)], listed_heap_req, ReplayMode::Diff),
            excluded(ExclusionReason::UnsupportedDynamicSampler),
            "the listed sampler was not captured"
        );
        let unlisted_heap_req = |r: &mut TranslatedStageRequirements| {
            listed_heap_req(r);
            r.sampler_heap_dynamic = true;
        };
        assert_eq!(
            finalize_compute_mode(s_ud.clone(), vec![uav_out()], unlisted_heap_req, ReplayMode::Diff),
            excluded(ExclusionReason::UnsupportedDynamicSampler),
            "a run-time index needs the captured heap"
        );

        let dyn_heap_req = |r: &mut TranslatedStageRequirements| {
            root_uav(r);
            r.uses_dynamic_sampler_heap = true;
            r.sampler_heap_dynamic = true;
            r.proven_set0_slots.push((BIND_SAMPLER_HEAP, ProvenSlot::DynamicOrUnknown));
            view_data(r, RootType::SamplerHeap, 0, 0, 0);
        };
        assert!(is_admitted(&finalize_compute_mode(s_ud.clone(), vec![uav_out(), heap_sampler(0, 0, 13)], dyn_heap_req, ReplayMode::Diff)));
        assert_eq!(finalize_compute_mode(s_ud, vec![uav_out()], dyn_heap_req, ReplayMode::Diff), excluded(ExclusionReason::UnsupportedDynamicSampler));
    }

    #[test]
    fn device_limits_gate_depth_bounds_and_conservative_raster() {
        let rt = || bare(at_va(ps::attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32), 0x100_0000));
        let ds = || bare(at_va(ps::attachment(BindingSourceKind::DepthTarget, 0, 40, 64, 32), 0x200_0000));
        let ps_out = vec![ps::semantic("SV_Target", 0, IO_KIND_TARGET, 0)];

        let mut snap = ps::color_snapshot(&[28]);
        snap.depth_format = 40;
        snap.depth_stencil.as_mut().unwrap().depth_enable = true;
        snap.depth_stencil.as_mut().unwrap().depth_bounds_test_enable = true;
        snap.rasterizer.as_mut().unwrap().conservative_raster = 1;
        let mut sample = vs_ps_draw_sample();
        sample.pso_state_hash = 0xbeef;
        sample.depth_bounds = vec![0.1, 0.9];
        sample.graphics_state = Some(snap);

        let run_with = |profs: BTreeMap<TargetId, TargetDeviceProfile>| {
            let cap = loaded(vec![header(&[])], vec![(sample.clone(), vec![rt(), ds()])]);
            let pipelines = pipeline_catalog(&[]);
            let stage1 = stage1_filter_captures_for_mode(&[("cap0", &cap)], &shader_catalog(), &pipelines, ReplayMode::Diff);
            let translated = stage1
                .candidates
                .iter()
                .flat_map(|c| REQUIRED_TARGETS.map(|t| ((c.case_id.clone(), t), ok_set(gfx_reqs(ps_out.clone())))))
                .collect();
            stage2_finalize_coverage_for_mode(&stage1, &[("cap0", &cap)], &pipelines, &translated, &profs, ReplayMode::Diff).unwrap()
        };
        assert_eq!(run_with(profiles()).admitted.len(), 1);

        let mut no_db = profiles();
        no_db.get_mut(&TargetId::RadvW64).unwrap().depth_bounds_supported = false;
        assert_eq!(run_with(no_db).excluded_counts, BTreeMap::from([(ExclusionReason::ExceedsDeviceLimits, 1)]));

        let mut no_cr = profiles();
        no_cr.get_mut(&TargetId::Rtx4090W32).unwrap().conservative_raster_supported = false;
        assert_eq!(run_with(no_cr).excluded_counts, BTreeMap::from([(ExclusionReason::ExceedsDeviceLimits, 1)]));
    }
}
