use std::collections::{BTreeMap, HashMap};

use vesuvite_gpu_abi::{DxgiFormat, format_geometry};
use vesuvite_shader::emit_spirv::IoSemantic;
use vesuvite_perf_format::v1::{self, BindingSourceKind, DispatchKind, ShaderStageKind};

use super::catalog::{InputLayoutElement, PipelineRecord};
use super::types::*;

pub const SUBOBJECT_BLEND: u32 = 8;
pub const SUBOBJECT_SAMPLE_MASK: u32 = 9;
pub const SUBOBJECT_RASTERIZER: u32 = 10;
pub const SUBOBJECT_DEPTH_STENCIL: u32 = 11;
pub const SUBOBJECT_IB_STRIP_CUT: u32 = 13;
pub const SUBOBJECT_TOPOLOGY_TYPE: u32 = 14;
pub const SUBOBJECT_RT_FORMATS: u32 = 15;
pub const SUBOBJECT_DEPTH_FORMAT: u32 = 16;
pub const SUBOBJECT_SAMPLE_DESC: u32 = 17;
pub const SUBOBJECT_DEPTH_STENCIL1: u32 = 21;

pub const IO_KIND_TARGET: u8 = 16;
pub const IO_KIND_DEPTH: u8 = 17;
pub const IO_KIND_DEPTH_LESS_EQUAL: u8 = 18;
pub const IO_KIND_DEPTH_GREATER_EQUAL: u8 = 19;

pub const D3D_XBOX_TOPOLOGY_RECT_LIST: u32 = 17;
pub const D3D_TOPOLOGY_RECT_LIST: u32 = 19;
pub const D3D_TOPOLOGY_TYPE_RECT_LIST: u32 = 19;
pub const DXGI_R16_UINT: u32 = 57;
pub const DXGI_R32_UINT: u32 = 42;
pub const DXGI_R32_TYPELESS: u32 = 39;
pub const INDEX_STRIP_CUT_16: u32 = 1;
pub const INDEX_STRIP_CUT_32: u32 = 2;
pub const APPEND_ALIGNED_ELEMENT: u32 = u32::MAX;

const BLEND_DESC_BYTES: usize = size_of::<vesuvite_gpu_abi::BlendDesc>();
const RT_BLEND_DESC_BYTES: usize = size_of::<vesuvite_gpu_abi::RenderTargetBlendDesc>();
const RASTERIZER_DESC_BYTES: usize = size_of::<vesuvite_gpu_abi::RasterizerDesc>();
const DEPTH_STENCIL_DESC_BYTES: usize = size_of::<vesuvite_gpu_abi::DepthStencilDesc>();
const DEPTH_STENCIL_DESC1_BYTES: usize = size_of::<vesuvite_gpu_abi::DepthStencilDesc1>();
const RT_FORMAT_ARRAY_BYTES: usize = size_of::<vesuvite_gpu_abi::RtFormatArray>();
const SAMPLE_DESC_BYTES: usize = 8;

const BLEND_FACTOR_CONSTANTS: [u32; 4] = [14, 15, 20, 21];
const STENCIL_OP_REPLACE: u32 = 3;

pub fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

pub fn integer_format_raw(f: u32) -> bool {
    matches!(
        f,
        3 | 4 | 7 | 8 | 12 | 14 | 17 | 18 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 50 | 52 | 57 | 59 | 62 | 64
    )
}

pub fn dxgi_vertex_format_bytes(format: u32) -> u32 {
    match format {
        1..=4 => 16,
        5..=8 => 12,
        9..=22 => 8,
        23..=47 | 67..=69 | 87..=93 | 116..=117 | 189 | 191 => 4,
        48..=59 | 85..=86 | 115 => 2,
        60..=65 | 190 => 1,
        _ => 4,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthFamily {
    D32S8,
    D32,
    D24S8,
    D16,
}

pub fn depth_family(format: u32) -> Option<DepthFamily> {
    match pc_format(format) {
        19..=22 => Some(DepthFamily::D32S8),
        39..=43 => Some(DepthFamily::D32),
        44..=47 => Some(DepthFamily::D24S8),
        53..=59 => Some(DepthFamily::D16),
        _ => None,
    }
}

pub fn is_dsv_format(format: u32) -> bool {
    matches!(pc_format(format), 20 | 40 | 45 | 55)
}

fn is_depth_only_resource_format(format: u32) -> bool {
    matches!(pc_format(format), 19 | 20 | 40 | 44 | 45 | 55)
}

pub fn color_block(format: u32) -> Option<vesuvite_gpu_abi::Block> {
    if format == 0 || is_depth_only_resource_format(format) {
        return None;
    }
    format_geometry(DxgiFormat(pc_format(format))).element.filter(|b| b.dim == 1)
}

pub fn image_block(format: u32, storage: bool, mode: ReplayMode) -> Option<vesuvite_gpu_abi::Block> {
    if format == 0 || is_depth_only_resource_format(format) {
        return None;
    }
    format_geometry(DxgiFormat(pc_format(format)))
        .element
        .filter(|b| b.dim == 1 || (mode.is_diff() && !storage && b.dim == 4))
}

// One-way vesuvite-gpu resource::formats::target_format remap: a PSO format the host refuses to render, bound as its stand-in.
pub fn is_standin_for(pso_format: u32, captured_format: u32) -> bool {
    matches!((pso_format, captured_format), (86 | 115, 28) | (67, 10))
}

// The Vulkan mutable-format view family of vesuvite-gpu-vk resource::helpers::build_format_list.
fn view_family(format: u32) -> Option<u32> {
    let f = pc_format(format);
    let first = match f {
        1..=4 => 1,
        5..=8 => 5,
        9..=14 => 9,
        15..=18 => 15,
        23..=25 | 89 => 23,
        27..=32 => 27,
        33..=38 => 33,
        39..=43 => 39,
        48..=52 => 48,
        53..=59 => 53,
        60..=64 => 60,
        70..=72 => 70,
        73..=75 => 73,
        76..=78 => 76,
        79..=81 => 79,
        82..=84 => 82,
        87 | 88 | 90..=93 => 87,
        94..=96 => 94,
        97..=99 => 97,
        0 => return None,
        other => other,
    };
    Some(first)
}

pub fn dxgi_direct_view_compatible(captured_format: u32, pso_format: u32) -> bool {
    if color_block(pso_format).is_none() || color_block(captured_format).is_none() {
        return false;
    }
    let pso = view_family(pso_format);
    pso.is_some() && pso == view_family(captured_format)
}

// Every post-W13 graphics and compute capture site stamps a non-zero pso_state_hash beside its additive pass state.
pub fn sample_carries_pass_state(sample: &v1::PipelineInputSample, mode: ReplayMode) -> bool {
    mode.is_diff() && sample.pso_state_hash != 0
}

// Diff mode replays the captured RTV/DSV view format; legacy captures and Acceptance keep the resource format.
pub fn attachment_view_format(b: &v1::BoundResourceInput, mode: ReplayMode) -> Option<u32> {
    (mode.is_diff() && b.view_dxgi_format != 0).then(|| pc_format(b.view_dxgi_format))
}

fn render_target_matches(b: &v1::BoundResourceInput, pso: u32, mode: ReplayMode) -> bool {
    let family = dxgi_direct_view_compatible(b.dxgi_format, pso) || is_standin_for(pso, b.dxgi_format);
    match attachment_view_format(b, mode) {
        Some(view) => family && (view == pc_format(pso) || is_standin_for(pso, b.dxgi_format)),
        None => family,
    }
}

fn depth_target_matches(b: &v1::BoundResourceInput, pso: u32, mode: ReplayMode) -> bool {
    let family = is_dsv_format(pso) && depth_family(pso).is_some() && depth_family(pso) == depth_family(b.dxgi_format);
    family && attachment_view_format(b, mode).is_none_or(|view| view == pc_format(pso))
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CapturedDynamicState {
    pub stencil_ref: Option<u32>,
    pub blend_constants: Option<[f32; 4]>,
    pub depth_bounds: Option<(f32, f32)>,
}

pub fn captured_dynamic_state(
    sample: &v1::PipelineInputSample,
    mode: ReplayMode,
) -> Result<CapturedDynamicState, ExclusionReason> {
    let depth_bounds = match sample.depth_bounds.as_slice() {
        [] => None,
        &[min, max] if min.is_finite() && max.is_finite() => Some((min, max)),
        _ => return Err(ExclusionReason::MissingDynamicState(MissingDynamicStateKind::DepthBounds)),
    };
    if !mode.is_diff() {
        return Ok(CapturedDynamicState {
            depth_bounds,
            ..CapturedDynamicState::default()
        });
    }
    let blend_constants = match sample.blend_constants.as_slice() {
        [] => None,
        &[r, g, b, a] => Some([r, g, b, a]),
        _ => return Err(ExclusionReason::MissingDynamicState(MissingDynamicStateKind::BlendConstants)),
    };
    Ok(CapturedDynamicState {
        stencil_ref: sample_carries_pass_state(sample, mode).then_some(sample.stencil_ref),
        blend_constants,
        depth_bounds,
    })
}

pub fn is_rect_list_topology(topology: u32) -> bool {
    matches!(topology, D3D_XBOX_TOPOLOGY_RECT_LIST | D3D_TOPOLOGY_RECT_LIST)
}

pub fn topology_class(topology: u32) -> Option<u32> {
    match topology {
        1 => Some(1),
        2 | 3 | 10 | 11 => Some(2),
        4 | 5 | 12 | 13 | D3D_XBOX_TOPOLOGY_RECT_LIST | D3D_TOPOLOGY_RECT_LIST => Some(3),
        33..=64 => Some(4),
        _ => None,
    }
}

fn topology_compatible(sample_topology: u32, pso_topology_type: u32, allow_console_rect_list: bool) -> bool {
    if !allow_console_rect_list && sample_topology == D3D_XBOX_TOPOLOGY_RECT_LIST {
        return false;
    }
    if allow_console_rect_list && pso_topology_type == D3D_TOPOLOGY_TYPE_RECT_LIST {
        return is_rect_list_topology(sample_topology);
    }
    topology_class(sample_topology) == Some(pso_topology_type)
}

fn is_strip_topology(topology: u32) -> bool {
    matches!(topology, 3 | 5 | 11 | 13)
}

pub fn rect_list_gs_eligible(stage_combo: StageCombo, topology: u32) -> bool {
    matches!(stage_combo, StageCombo::VertexPixel | StageCombo::VertexOnly) && is_rect_list_topology(topology)
}

struct Bytes<'a> {
    kind: u32,
    data: &'a [u8],
}

impl Bytes<'_> {
    fn u32(&self, at: usize) -> Result<u32, String> {
        self.data
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or_else(|| format!("subobject {} truncated at byte {at}", self.kind))
    }

    fn i32(&self, at: usize) -> Result<i32, String> {
        self.u32(at).map(|v| v as i32)
    }

    fn f32(&self, at: usize) -> Result<f32, String> {
        self.u32(at).map(f32::from_bits)
    }

    fn u8(&self, at: usize) -> Result<u8, String> {
        self.data
            .get(at)
            .copied()
            .ok_or_else(|| format!("subobject {} truncated at byte {at}", self.kind))
    }
}

fn payload_bounds(kind: u32) -> Option<(usize, usize)> {
    match kind {
        SUBOBJECT_BLEND => Some((BLEND_DESC_BYTES, BLEND_DESC_BYTES + 4)),
        SUBOBJECT_SAMPLE_MASK | SUBOBJECT_IB_STRIP_CUT | SUBOBJECT_TOPOLOGY_TYPE | SUBOBJECT_DEPTH_FORMAT => {
            Some((4, 4))
        }
        SUBOBJECT_RASTERIZER => Some((RASTERIZER_DESC_BYTES, RASTERIZER_DESC_BYTES)),
        SUBOBJECT_DEPTH_STENCIL => Some((DEPTH_STENCIL_DESC_BYTES, DEPTH_STENCIL_DESC_BYTES)),
        SUBOBJECT_DEPTH_STENCIL1 => Some((DEPTH_STENCIL_DESC1_BYTES, DEPTH_STENCIL_DESC1_BYTES + 4)),
        SUBOBJECT_RT_FORMATS => Some((RT_FORMAT_ARRAY_BYTES, RT_FORMAT_ARRAY_BYTES)),
        SUBOBJECT_SAMPLE_DESC => Some((SAMPLE_DESC_BYTES, SAMPLE_DESC_BYTES + 4)),
        _ => None,
    }
}

fn default_blend_rt() -> DecodedBlendRt {
    DecodedBlendRt {
        blend_enable: false,
        logic_op_enable: false,
        src_blend: 2,
        dst_blend: 1,
        blend_op: 1,
        src_blend_alpha: 2,
        dst_blend_alpha: 1,
        blend_op_alpha: 1,
        logic_op: 4,
        write_mask: 0xf,
    }
}

fn keep_stencil_op() -> DecodedStencilOp {
    DecodedStencilOp {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: 8,
    }
}

pub fn default_graphics_state() -> DecodedGraphicsState {
    DecodedGraphicsState {
        blend: DecodedBlendState {
            alpha_to_coverage: false,
            independent_blend: false,
            targets: [default_blend_rt(); 8],
        },
        sample_mask: u32::MAX,
        rasterizer: DecodedRasterizerState {
            fill_mode: 3,
            cull_mode: 3,
            depth_clip_enable: true,
            ..DecodedRasterizerState::default()
        },
        depth_stencil: DecodedDepthStencilState {
            depth_enable: true,
            depth_write_mask: 1,
            depth_func: D3D12_COMPARISON_FUNC_LESS,
            stencil_enable: false,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            front: keep_stencil_op(),
            back: keep_stencil_op(),
            depth_bounds_test_enable: false,
        },
        input_layout: Vec::new(),
        resolved_vertex_attrs: Vec::new(),
        index_strip_cut: 0,
        topology_type: 0,
        captured_topology: 0,
        primitive_restart_enable: false,
        num_render_targets: 0,
        rt_formats: [0; 8],
        depth_format: 0,
        sample_count: 1,
        dual_src_blend: false,
    }
}

fn decode_stencil_op(b: &Bytes<'_>, at: usize) -> Result<DecodedStencilOp, String> {
    Ok(DecodedStencilOp {
        fail_op: b.u32(at)?,
        depth_fail_op: b.u32(at + 4)?,
        pass_op: b.u32(at + 8)?,
        func: b.u32(at + 12)?,
    })
}

fn decode_depth_stencil(b: &Bytes<'_>) -> Result<DecodedDepthStencilState, String> {
    Ok(DecodedDepthStencilState {
        depth_enable: b.i32(0)? != 0,
        depth_write_mask: b.u32(4)?,
        depth_func: b.u32(8)?,
        stencil_enable: b.i32(12)? != 0,
        stencil_read_mask: b.u8(16)?,
        stencil_write_mask: b.u8(17)?,
        front: decode_stencil_op(b, 20)?,
        back: decode_stencil_op(b, 36)?,
        depth_bounds_test_enable: false,
    })
}

fn decode_blend(b: &Bytes<'_>) -> Result<DecodedBlendState, String> {
    let mut targets = [DecodedBlendRt::default(); 8];
    for (i, t) in targets.iter_mut().enumerate() {
        let at = 8 + i * RT_BLEND_DESC_BYTES;
        *t = DecodedBlendRt {
            blend_enable: b.i32(at)? != 0,
            logic_op_enable: b.i32(at + 4)? != 0,
            src_blend: b.u32(at + 8)?,
            dst_blend: b.u32(at + 12)?,
            blend_op: b.u32(at + 16)?,
            src_blend_alpha: b.u32(at + 20)?,
            dst_blend_alpha: b.u32(at + 24)?,
            blend_op_alpha: b.u32(at + 28)?,
            logic_op: b.u32(at + 32)?,
            write_mask: b.u8(at + 36)?,
        };
    }
    Ok(DecodedBlendState {
        alpha_to_coverage: b.i32(0)? != 0,
        independent_blend: b.i32(4)? != 0,
        targets,
    })
}

fn decode_rasterizer(b: &Bytes<'_>) -> Result<DecodedRasterizerState, String> {
    let forced_sample_count = b.u32(36)?;
    if forced_sample_count != 0 {
        return Err(format!("rasterizer forced_sample_count {forced_sample_count} is not replayable"));
    }
    Ok(DecodedRasterizerState {
        fill_mode: b.u32(0)?,
        cull_mode: b.u32(4)?,
        front_ccw: b.i32(8)? != 0,
        depth_bias: b.i32(12)?,
        depth_bias_clamp: b.f32(16)?,
        slope_scaled_depth_bias: b.f32(20)?,
        depth_clip_enable: b.i32(24)? != 0,
        conservative_raster: b.u32(40)?,
    })
}

fn host_blend(blend: &DecodedBlendState, num_render_targets: u32, rt_formats: &[u32; 8]) -> DecodedBlendState {
    let count = (num_render_targets as usize).min(8);
    let per_target = blend.independent_blend;
    let blends = |i: usize| blend.targets[if per_target { i } else { 0 }].blend_enable;
    if !(0..count).any(|i| integer_format_raw(rt_formats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.independent_blend = true;
        host.targets = [blend.targets[0]; 8];
    }
    for i in 0..count {
        if integer_format_raw(rt_formats[i]) {
            host.targets[i].blend_enable = false;
        }
    }
    host
}

fn blend_factor_is_dual_src(f: u32) -> bool {
    (16..=19).contains(&f)
}

fn uses_dual_src(blend: &DecodedBlendState, num_render_targets: u32, rt_formats: &[u32; 8]) -> bool {
    if num_render_targets == 0 || integer_format_raw(rt_formats[0]) {
        return false;
    }
    let rt0 = &blend.targets[0];
    rt0.blend_enable
        && [rt0.src_blend, rt0.dst_blend, rt0.src_blend_alpha, rt0.dst_blend_alpha]
            .into_iter()
            .any(blend_factor_is_dual_src)
}

pub fn decode_pipeline_record(record: &PipelineRecord) -> Result<DecodedGraphicsState, String> {
    if !record.has_state {
        return Err("pipeline record carries no state stream".into());
    }
    let mut state = default_graphics_state();
    for (kind, data) in &record.raw_subobjects {
        let kind = *kind;
        let Some((min, max)) = payload_bounds(kind) else {
            return Err(format!("unexpected pipeline subobject kind {kind}"));
        };
        if data.len() < min || data.len() > max {
            return Err(format!(
                "subobject {kind} payload is {} bytes, expected {min}..={max}",
                data.len()
            ));
        }
        let b = Bytes { kind, data };
        match kind {
            SUBOBJECT_BLEND => state.blend = decode_blend(&b)?,
            SUBOBJECT_SAMPLE_MASK => state.sample_mask = b.u32(0)?,
            SUBOBJECT_RASTERIZER => state.rasterizer = decode_rasterizer(&b)?,
            SUBOBJECT_DEPTH_STENCIL => state.depth_stencil = decode_depth_stencil(&b)?,
            SUBOBJECT_DEPTH_STENCIL1 => {
                let mut ds = decode_depth_stencil(&b)?;
                ds.depth_bounds_test_enable = b.i32(DEPTH_STENCIL_DESC_BYTES)? != 0;
                state.depth_stencil = ds;
            }
            SUBOBJECT_IB_STRIP_CUT => {
                state.index_strip_cut = match b.u32(0)? {
                    v @ (1 | 2) => v,
                    _ => 0,
                }
            }
            SUBOBJECT_TOPOLOGY_TYPE => state.topology_type = b.u32(0)?,
            SUBOBJECT_RT_FORMATS => {
                let num = b.u32(32)?;
                if num > 8 {
                    return Err(format!("RtFormatArray num_render_targets {num} exceeds 8"));
                }
                for (i, f) in state.rt_formats.iter_mut().enumerate() {
                    *f = pc_format(b.u32(i * 4)?);
                }
                state.num_render_targets = num;
            }
            SUBOBJECT_DEPTH_FORMAT => state.depth_format = pc_format(b.u32(0)?),
            SUBOBJECT_SAMPLE_DESC => state.sample_count = b.u32(0)?,
            _ => unreachable!("payload_bounds admits only decoded kinds"),
        }
    }
    if let Some(layout) = &record.input_layout {
        state.input_layout = layout
            .iter()
            .map(|e| InputLayoutElement {
                dxgi_format: pc_format(e.dxgi_format),
                ..e.clone()
            })
            .collect();
    }
    state.blend = host_blend(&state.blend, state.num_render_targets, &state.rt_formats);
    state.dual_src_blend = uses_dual_src(&state.blend, state.num_render_targets, &state.rt_formats);
    Ok(state)
}

fn unused_element() -> InputLayoutElement {
    InputLayoutElement {
        semantic_name: String::new(),
        semantic_index: 0,
        dxgi_format: 0,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }
}

pub fn match_input_layout(inputs: &[InputLayoutElement], semantics: &[IoSemantic]) -> Vec<InputLayoutElement> {
    if inputs.is_empty() || semantics.is_empty() {
        return inputs.to_vec();
    }
    let mut running = HashMap::<u32, u32>::new();
    let resolved: Vec<InputLayoutElement> = inputs
        .iter()
        .map(|e| {
            let offset = if e.aligned_byte_offset == APPEND_ALIGNED_ELEMENT {
                *running.get(&e.input_slot).unwrap_or(&0)
            } else {
                e.aligned_byte_offset
            };
            running.insert(e.input_slot, offset.saturating_add(dxgi_vertex_format_bytes(e.dxgi_format)));
            InputLayoutElement {
                aligned_byte_offset: offset,
                ..e.clone()
            }
        })
        .collect();
    let Some(max_loc) = semantics.iter().filter(|s| !s.per_primitive).map(|s| s.location).max() else {
        return resolved;
    };
    let mut out = vec![unused_element(); (max_loc as usize) + 1];
    let mut matched = 0usize;
    for sem in semantics {
        if sem.per_primitive {
            continue;
        }
        let loc = sem.location as usize;
        if out[loc].dxgi_format != 0 {
            continue;
        }
        if let Some(elem) = resolved
            .iter()
            .find(|e| e.semantic_name.eq_ignore_ascii_case(&sem.name) && e.semantic_index == sem.index)
        {
            out[loc] = elem.clone();
            matched += 1;
        }
    }
    if matched == 0 { resolved } else { out }
}

pub fn consumed_vertex_attributes(
    layout: &[InputLayoutElement],
    vs_input_semantics: &[IoSemantic],
) -> Vec<InputLayoutElement> {
    match_input_layout(layout, vs_input_semantics)
        .into_iter()
        .filter(|e| e.dxgi_format != 0)
        .collect()
}

// Same location numbering as vesuvite_gpu_abi::normalize_input_layout over the matched layout: the slot index, holes kept.
pub fn resolve_vertex_attributes(
    layout: &[InputLayoutElement],
    vs_input_semantics: &[IoSemantic],
) -> Vec<ResolvedVertexAttribute> {
    match_input_layout(layout, vs_input_semantics)
        .into_iter()
        .enumerate()
        .filter(|(_, e)| e.dxgi_format != 0)
        .map(|(location, e)| ResolvedVertexAttribute {
            location: location as u32,
            input_slot: e.input_slot,
            dxgi_format: e.dxgi_format,
            aligned_byte_offset: e.aligned_byte_offset,
            input_slot_class: e.input_slot_class,
            instance_data_step_rate: if e.input_slot_class == 1 { e.instance_data_step_rate } else { 0 },
        })
        .collect()
}

pub fn ps_writes_depth(ps_output_semantics: &[IoSemantic]) -> bool {
    ps_output_semantics
        .iter()
        .any(|s| matches!(s.kind, IO_KIND_DEPTH | IO_KIND_DEPTH_LESS_EQUAL | IO_KIND_DEPTH_GREATER_EQUAL))
}

fn source_is(b: &v1::BoundResourceInput, kind: BindingSourceKind) -> bool {
    b.source == kind as i32
}

pub struct BoundAttachments<'a> {
    pub render_targets: BTreeMap<u32, &'a v1::BoundResourceInput>,
    pub depth: Option<&'a v1::BoundResourceInput>,
    pub extent: Option<[u32; 2]>,
}

pub fn bound_attachments(sample: &v1::PipelineInputSample) -> Result<BoundAttachments<'_>, ExclusionReason> {
    let attachments: Vec<&v1::BoundResourceInput> = sample
        .bindings
        .iter()
        .filter(|b| source_is(b, BindingSourceKind::RenderTarget) || source_is(b, BindingSourceKind::DepthTarget))
        .collect();
    if attachments.iter().any(|b| b.sample_count > 1) {
        return Err(ExclusionReason::MsaaTargetUnsupported);
    }
    let mut out = BoundAttachments {
        render_targets: BTreeMap::new(),
        depth: None,
        extent: None,
    };
    for b in attachments {
        if b.mip_level >= 32 || b.width == 0 || b.height == 0 {
            return Err(ExclusionReason::IncompatibleImageView);
        }
        let extent = [(b.width >> b.mip_level).max(1), (b.height >> b.mip_level).max(1)];
        if out.extent.is_some_and(|e| e != extent) {
            return Err(ExclusionReason::IncompatibleImageView);
        }
        out.extent = Some(extent);
        if source_is(b, BindingSourceKind::DepthTarget) {
            if out.depth.replace(b).is_some() {
                return Err(ExclusionReason::IncompatibleImageView);
            }
        } else if b.root_slot >= 8 || out.render_targets.insert(b.root_slot, b).is_some() {
            return Err(ExclusionReason::IncompatibleImageView);
        }
    }
    Ok(out)
}

fn sample_has_stage(sample: &v1::PipelineInputSample, kind: ShaderStageKind) -> bool {
    sample.stages.iter().any(|s| s.stage == kind as i32)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapturedInputAssembly {
    pub topology: u32,
    pub primitive_restart_enable: bool,
}

// D3D12 restarts only on strip topologies whose IBStripCutValue names the bound index width.
pub fn captured_input_assembly(
    state: &DecodedGraphicsState,
    sample: &v1::PipelineInputSample,
) -> Option<CapturedInputAssembly> {
    captured_input_assembly_with_console_rects(state, sample, true)
}

fn captured_input_assembly_with_console_rects(
    state: &DecodedGraphicsState,
    sample: &v1::PipelineInputSample,
    allow_console_rect_list: bool,
) -> Option<CapturedInputAssembly> {
    if sample_has_stage(sample, ShaderStageKind::Mesh) {
        return Some(CapturedInputAssembly { topology: 0, primitive_restart_enable: false });
    }
    if !topology_compatible(sample.topology, state.topology_type, allow_console_rect_list) {
        return None;
    }
    let mut index_buffers = sample.bindings.iter().filter(|b| source_is(b, BindingSourceKind::IndexBuffer));
    let index_format = match (index_buffers.next(), index_buffers.next()) {
        (Some(ib), None) => Some(ib.dxgi_format),
        (None, None) => None,
        _ => return None,
    };
    let cut_matches = matches!(
        (state.index_strip_cut, index_format),
        (INDEX_STRIP_CUT_16, Some(DXGI_R16_UINT)) | (INDEX_STRIP_CUT_32, Some(DXGI_R32_UINT))
    );
    Some(CapturedInputAssembly {
        topology: sample.topology,
        primitive_restart_enable: is_strip_topology(sample.topology) && cut_matches,
    })
}

fn candidate_compatible(
    state: &DecodedGraphicsState,
    sample: &v1::PipelineInputSample,
    attachments: &BoundAttachments<'_>,
    vs_input_semantics: Option<&[IoSemantic]>,
    ps_output_semantics: Option<&[IoSemantic]>,
    ps_writes_depth: bool,
    mode: ReplayMode,
) -> bool {
    if state.sample_count.max(1) != 1 {
        return false;
    }
    for (&slot, b) in &attachments.render_targets {
        let pso = state.rt_formats[slot as usize];
        if slot >= state.num_render_targets || pso == 0 || !render_target_matches(b, pso, mode) {
            return false;
        }
    }
    for slot in 0..state.num_render_targets.min(8) {
        if attachments.render_targets.contains_key(&slot) {
            continue;
        }
        if state.rt_formats[slot as usize] != 0 {
            return false;
        }
        if let Some(ps) = ps_output_semantics
            && ps.iter().any(|s| s.kind == IO_KIND_TARGET && s.index == slot)
        {
            return false;
        }
    }
    match attachments.depth {
        Some(b) => {
            if !depth_target_matches(b, state.depth_format, mode) {
                return false;
            }
        }
        None => {
            if state.depth_format != 0 || state.depth_stencil.stencil_enable || ps_writes_depth {
                return false;
            }
        }
    }
    if let Some(vs) = vs_input_semantics {
        for attr in consumed_vertex_attributes(&state.input_layout, vs) {
            let bound = sample
                .bindings
                .iter()
                .any(|b| source_is(b, BindingSourceKind::VertexBuffer) && b.root_slot == attr.input_slot);
            if !bound {
                return false;
            }
        }
    }
    true
}

fn rt_active(state: &DecodedGraphicsState, slot: usize) -> bool {
    slot < state.num_render_targets as usize && state.rt_formats[slot] != 0
}

pub fn canonicalize_inactive_state(
    state: &DecodedGraphicsState,
    vs_input_semantics: Option<&[IoSemantic]>,
) -> DecodedGraphicsState {
    let mut out = state.clone();
    let last_active = (0..8).rev().find(|&i| rt_active(state, i));
    out.num_render_targets = last_active.map_or(0, |i| i as u32 + 1);
    for i in 0..8 {
        let effective = state.blend.targets[if state.blend.independent_blend { i } else { 0 }];
        out.blend.targets[i] = if rt_active(state, i) {
            let mut t = effective;
            if !t.blend_enable {
                let d = default_blend_rt();
                t.src_blend = d.src_blend;
                t.dst_blend = d.dst_blend;
                t.blend_op = d.blend_op;
                t.src_blend_alpha = d.src_blend_alpha;
                t.dst_blend_alpha = d.dst_blend_alpha;
                t.blend_op_alpha = d.blend_op_alpha;
            }
            if !t.logic_op_enable {
                t.logic_op = default_blend_rt().logic_op;
            }
            t
        } else {
            out.rt_formats[i] = 0;
            DecodedBlendRt::default()
        };
    }
    out.blend.independent_blend = true;
    out.sample_count = 1;
    out.sample_mask &= 1;
    if out.depth_format == 0 {
        out.depth_stencil = DecodedDepthStencilState::default();
    } else {
        let ds = &mut out.depth_stencil;
        if !ds.depth_enable {
            ds.depth_write_mask = 0;
        }
        if !ds.stencil_enable {
            ds.stencil_read_mask = 0;
            ds.stencil_write_mask = 0;
            ds.front = DecodedStencilOp::default();
            ds.back = DecodedStencilOp::default();
        }
    }
    if let Some(vs) = vs_input_semantics {
        out.resolved_vertex_attrs = resolve_vertex_attributes(&state.input_layout, vs);
        out.input_layout = consumed_vertex_attributes(&state.input_layout, vs);
    }
    out.resolved_vertex_attrs.sort_by_key(|a| a.location);
    if !out.primitive_restart_enable {
        out.index_strip_cut = 0;
    }
    out
}

pub fn check_dynamic_state(state: &DecodedGraphicsState, captured: &CapturedDynamicState) -> Result<(), ExclusionReason> {
    let needs_blend_constants = (0..8).any(|i| {
        let t = &state.blend.targets[if state.blend.independent_blend { i } else { 0 }];
        rt_active(state, i)
            && t.blend_enable
            && [t.src_blend, t.dst_blend, t.src_blend_alpha, t.dst_blend_alpha]
                .iter()
                .any(|f| BLEND_FACTOR_CONSTANTS.contains(f))
    });
    if needs_blend_constants && captured.blend_constants.is_none() {
        return Err(ExclusionReason::MissingDynamicState(MissingDynamicStateKind::BlendConstants));
    }
    let ds = &state.depth_stencil;
    let face_needs_ref = |f: &DecodedStencilOp| {
        (2..=7).contains(&f.func)
            || [f.fail_op, f.depth_fail_op, f.pass_op].contains(&STENCIL_OP_REPLACE)
    };
    if ds.stencil_enable && (face_needs_ref(&ds.front) || face_needs_ref(&ds.back)) && captured.stencil_ref.is_none() {
        return Err(ExclusionReason::MissingDynamicState(MissingDynamicStateKind::StencilRef));
    }
    if ds.depth_bounds_test_enable && captured.depth_bounds.is_none() {
        return Err(ExclusionReason::MissingDynamicState(MissingDynamicStateKind::DepthBounds));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_and_finalize_graphics_state<I>(
    candidates: I,
    sample: &v1::PipelineInputSample,
    vs_input_semantics: Option<&[IoSemantic]>,
    ps_output_semantics: Option<&[IoSemantic]>,
    ps_writes_depth: bool,
    mode: ReplayMode,
    allow_console_rect_list: bool,
) -> Result<(DecodedGraphicsState, Option<[u32; 2]>), ExclusionReason>
where
    I: IntoIterator<Item = Result<DecodedGraphicsState, ()>>,
{
    let captured = captured_dynamic_state(sample, mode)?;
    let attachments = bound_attachments(sample)?;
    // A draw without targets writes through views, and the recorded viewport says where.
    let of_viewport = || super::raster_area::RasterArea::of(sample).and_then(super::raster_area::RasterArea::end);
    let Some(extent) = attachments.extent.or_else(of_viewport) else {
        return Err(ExclusionReason::MissingDynamicState(
            MissingDynamicStateKind::NoAttachmentExtentForViewport,
        ));
    };
    let mut survivors: Vec<DecodedGraphicsState> = Vec::new();
    let mut undecodable = 0usize;
    for candidate in candidates {
        let Ok(mut state) = candidate else {
            undecodable += 1;
            continue;
        };
        let Some(ia) = captured_input_assembly_with_console_rects(&state, sample, allow_console_rect_list) else {
            continue;
        };
        state.captured_topology = ia.topology;
        state.primitive_restart_enable = ia.primitive_restart_enable;
        if !candidate_compatible(
            &state,
            sample,
            &attachments,
            vs_input_semantics,
            ps_output_semantics,
            ps_writes_depth,
            mode,
        ) {
            continue;
        }
        let canonical = canonicalize_inactive_state(&state, vs_input_semantics);
        if !survivors.contains(&canonical) {
            survivors.push(canonical);
        }
    }
    let state = match (survivors.len(), undecodable) {
        (0, _) => return Err(ExclusionReason::NoMatchingPipelineState),
        (1, 0) => survivors.pop().expect("one survivor"),
        (1, _) if mode.is_diff() => survivors.pop().expect("one survivor"),
        _ => return Err(ExclusionReason::AmbiguousPipelineState),
    };
    // The capture never records the stand-in remap, so replay must not create the PSO format for that attachment.
    if attachments
        .render_targets
        .iter()
        .any(|(&slot, b)| !dxgi_direct_view_compatible(b.dxgi_format, state.rt_formats[slot as usize]))
    {
        return Err(ExclusionReason::IncompatibleImageView);
    }
    check_dynamic_state(&state, &captured)?;
    Ok((state, Some(extent)))
}

fn decode_graphics_snapshot(snap: &v1::GraphicsPipelineStateSnapshot) -> Result<DecodedGraphicsState, ExclusionReason> {
    let blend_snap = snap.blend.as_ref().ok_or(ExclusionReason::NoMatchingPipelineState)?;
    let rast_snap = snap.rasterizer.as_ref().ok_or(ExclusionReason::NoMatchingPipelineState)?;
    let ds_snap = snap.depth_stencil.as_ref().ok_or(ExclusionReason::NoMatchingPipelineState)?;
    if rast_snap.forced_sample_count != 0
        || blend_snap.targets.len() > 8
        || snap.num_render_targets > 8
        || snap.rt_formats.len() > 8
    {
        return Err(ExclusionReason::NoMatchingPipelineState);
    }
    let mut targets = [default_blend_rt(); 8];
    for (slot, t) in targets.iter_mut().zip(&blend_snap.targets) {
        *slot = DecodedBlendRt {
            blend_enable: t.blend_enable,
            logic_op_enable: t.logic_op_enable,
            src_blend: t.src_blend,
            dst_blend: t.dst_blend,
            blend_op: t.blend_op,
            src_blend_alpha: t.src_blend_alpha,
            dst_blend_alpha: t.dst_blend_alpha,
            blend_op_alpha: t.blend_op_alpha,
            logic_op: t.logic_op,
            write_mask: u8::try_from(t.write_mask).map_err(|_| ExclusionReason::NoMatchingPipelineState)?,
        };
    }
    let raw_blend = DecodedBlendState {
        alpha_to_coverage: blend_snap.alpha_to_coverage,
        independent_blend: blend_snap.independent_blend,
        targets,
    };
    let rasterizer = DecodedRasterizerState {
        fill_mode: rast_snap.fill_mode,
        cull_mode: rast_snap.cull_mode,
        front_ccw: rast_snap.front_ccw,
        depth_bias: rast_snap.depth_bias,
        depth_bias_clamp: rast_snap.depth_bias_clamp,
        slope_scaled_depth_bias: rast_snap.slope_scaled_depth_bias,
        depth_clip_enable: rast_snap.depth_clip_enable,
        conservative_raster: rast_snap.conservative_raster,
    };
    let decode_stencil = |op: Option<&v1::StencilOpSnapshot>| -> Result<DecodedStencilOp, ExclusionReason> {
        match op {
            Some(s) => Ok(DecodedStencilOp {
                fail_op: s.fail_op,
                depth_fail_op: s.depth_fail_op,
                pass_op: s.pass_op,
                func: s.func,
            }),
            None if ds_snap.stencil_enable => Err(ExclusionReason::NoMatchingPipelineState),
            None => Ok(DecodedStencilOp::default()),
        }
    };
    let depth_stencil = DecodedDepthStencilState {
        depth_enable: ds_snap.depth_enable,
        depth_write_mask: ds_snap.depth_write_mask,
        depth_func: ds_snap.depth_func,
        stencil_enable: ds_snap.stencil_enable,
        stencil_read_mask: u8::try_from(ds_snap.stencil_read_mask)
            .map_err(|_| ExclusionReason::NoMatchingPipelineState)?,
        stencil_write_mask: u8::try_from(ds_snap.stencil_write_mask)
            .map_err(|_| ExclusionReason::NoMatchingPipelineState)?,
        front: decode_stencil(ds_snap.front.as_ref())?,
        back: decode_stencil(ds_snap.back.as_ref())?,
        depth_bounds_test_enable: ds_snap.depth_bounds_test_enable,
    };
    let input_layout = snap
        .input_layout
        .iter()
        .map(|e| InputLayoutElement {
            semantic_name: e.semantic_name.clone(),
            semantic_index: e.semantic_index,
            dxgi_format: pc_format(e.dxgi_format),
            input_slot: e.input_slot,
            aligned_byte_offset: e.aligned_byte_offset,
            input_slot_class: e.input_slot_class,
            instance_data_step_rate: e.instance_data_step_rate,
        })
        .collect();
    let index_strip_cut = match snap.index_strip_cut {
        v @ (INDEX_STRIP_CUT_16 | INDEX_STRIP_CUT_32) => v,
        _ => 0,
    };
    let mut rt_formats = [0u32; 8];
    for (dst, &fmt) in rt_formats.iter_mut().zip(&snap.rt_formats) {
        *dst = pc_format(fmt);
    }
    let num_render_targets = snap.num_render_targets;
    let blend = host_blend(&raw_blend, num_render_targets, &rt_formats);
    let dual_src_blend = uses_dual_src(&blend, num_render_targets, &rt_formats);
    Ok(DecodedGraphicsState {
        blend,
        sample_mask: snap.sample_mask,
        rasterizer,
        depth_stencil,
        input_layout,
        resolved_vertex_attrs: Vec::new(),
        index_strip_cut,
        topology_type: snap.topology_type,
        captured_topology: 0,
        primitive_restart_enable: false,
        num_render_targets,
        rt_formats,
        depth_format: pc_format(snap.depth_format),
        sample_count: snap.sample_count.max(1),
        dual_src_blend,
    })
}

pub fn decode_embedded_graphics_state_for_mode(
    snap: &v1::GraphicsPipelineStateSnapshot,
    sample: &v1::PipelineInputSample,
    vs_input_semantics: Option<&[IoSemantic]>,
    ps_output_semantics: Option<&[IoSemantic]>,
    ps_writes_depth: bool,
    mode: ReplayMode,
) -> Result<(DecodedGraphicsState, Option<[u32; 2]>), ExclusionReason> {
    validate_and_finalize_graphics_state(
        [decode_graphics_snapshot(snap).map_err(|_| ())],
        sample,
        vs_input_semantics,
        ps_output_semantics,
        ps_writes_depth,
        mode,
        true,
    )
}

pub fn disambiguate_graphics_state(
    records: &[PipelineRecord],
    sample: &v1::PipelineInputSample,
    vs_input_semantics: Option<&[IoSemantic]>,
    ps_output_semantics: Option<&[IoSemantic]>,
    ps_writes_depth: bool,
) -> Result<(DecodedGraphicsState, Option<[u32; 2]>), ExclusionReason> {
    disambiguate_graphics_state_for_mode(
        records,
        sample,
        vs_input_semantics,
        ps_output_semantics,
        ps_writes_depth,
        ReplayMode::Acceptance,
    )
}

// Diff mode lets a single decodable survivor stand even when other catalog records failed to decode.
pub fn disambiguate_graphics_state_for_mode(
    records: &[PipelineRecord],
    sample: &v1::PipelineInputSample,
    vs_input_semantics: Option<&[IoSemantic]>,
    ps_output_semantics: Option<&[IoSemantic]>,
    ps_writes_depth: bool,
    mode: ReplayMode,
) -> Result<(DecodedGraphicsState, Option<[u32; 2]>), ExclusionReason> {
    validate_and_finalize_graphics_state(
        records.iter().map(|r| decode_pipeline_record(r).map_err(|_| ())),
        sample,
        vs_input_semantics,
        ps_output_semantics,
        ps_writes_depth,
        mode,
        mode.is_diff(),
    )
}

// The vertex indices an indexed draw fetches, restart indices dropped; None when the index bytes are not all captured.
fn fetched_indices(
    state: &DecodedGraphicsState,
    sample: &v1::PipelineInputSample,
    index_count: u32,
    first_index: u32,
    index_data: Option<&[u8]>,
) -> Option<Vec<u32>> {
    if index_count == 0 {
        return Some(Vec::new());
    }
    let ib = sample.bindings.iter().find(|b| source_is(b, BindingSourceKind::IndexBuffer))?;
    let index_bytes = match ib.dxgi_format {
        DXGI_R16_UINT => 2usize,
        DXGI_R32_UINT => 4usize,
        _ => return None,
    };
    let data = index_data?;
    let start = first_index as usize * index_bytes;
    let end = start.checked_add(index_count as usize * index_bytes)?;
    let indices = data.get(start..end)?;
    let restart = state
        .primitive_restart_enable
        .then_some(if index_bytes == 2 { 0xFFFF } else { 0xFFFF_FFFF });
    Some(
        indices
            .chunks_exact(index_bytes)
            .map(|c| {
                if index_bytes == 2 {
                    u32::from(u16::from_le_bytes([c[0], c[1]]))
                } else {
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                }
            })
            .filter(|&idx| Some(idx) != restart)
            .collect(),
    )
}

fn indexed_fetches_only_element_zero(
    state: &DecodedGraphicsState,
    sample: &v1::PipelineInputSample,
    index_count: u32,
    first_index: u32,
    base_vertex: i32,
    index_data: Option<&[u8]>,
) -> bool {
    fetched_indices(state, sample, index_count, first_index, index_data)
        .is_some_and(|v| v.iter().all(|&idx| i64::from(idx) + i64::from(base_vertex) == 0))
}

pub const DRAW_INDIRECT_RECORD_BYTES: u32 = 16;
pub const DRAW_INDEXED_INDIRECT_RECORD_BYTES: u32 = 20;
pub const MESH_INDIRECT_RECORD_BYTES: u32 = 12;

pub fn indirect_record_words<const N: usize>(blob: &[u8], stride: u32, i: u32) -> Option<[u32; N]> {
    let at = usize::try_from(u64::from(stride) * u64::from(i)).ok()?;
    let mut out = [0u32; N];
    for (k, w) in out.iter_mut().enumerate() {
        let start = at.checked_add(k * 4)?;
        *w = u32::from_le_bytes(blob.get(start..start.checked_add(4)?)?.try_into().expect("4 bytes"));
    }
    Some(out)
}

// The draw count the GPU executes: the IndirectCount value clamped to max_count, or max_count without a count buffer.
pub fn indirect_effective_count(max_count: u32, has_count: bool, count_data: Option<&[u8]>) -> Option<u32> {
    if !has_count {
        return Some(max_count);
    }
    let bytes = count_data?.get(0..4)?;
    Some(u32::from_le_bytes(bytes.try_into().expect("4 bytes")).min(max_count))
}

fn attr_fetches_element_zero(
    attr: &InputLayoutElement,
    instance_count: u32,
    first_instance: u32,
    per_vertex_ok: bool,
) -> bool {
    match attr.input_slot_class {
        0 => per_vertex_ok,
        1 => {
            first_instance == 0
                && (instance_count == 0
                    || attr.instance_data_step_rate == 0
                    || instance_count <= attr.instance_data_step_rate)
        }
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrawVertices {
    Direct { first: u32, count: u32 },
    Indexed { first: u32, count: u32, base: i32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DrawRecord {
    vertices: DrawVertices,
    instance_count: u32,
    first_instance: u32,
}

// The records the GPU executes for a captured indirect draw; None when the argument blob cannot prove them.
fn indirect_draw_records(
    sample: &v1::PipelineInputSample,
    indexed: bool,
    indirect_args_data: Option<&[u8]>,
    indirect_count_data: Option<&[u8]>,
) -> Option<Vec<DrawRecord>> {
    let a = &sample.dispatch_args;
    if a.len() != 5 {
        return None;
    }
    let (stride, max_count, has_count) = (a[1], a[2], a[3] == 1);
    let min_stride = if indexed { DRAW_INDEXED_INDIRECT_RECORD_BYTES } else { DRAW_INDIRECT_RECORD_BYTES };
    let args = indirect_args_data?;
    if stride < min_stride || !stride.is_multiple_of(4) || u64::from(max_count) * u64::from(stride) > args.len() as u64 {
        return None;
    }
    let effective_count = indirect_effective_count(max_count, has_count, indirect_count_data)?;
    (0..effective_count)
        .map(|i| {
            Some(if indexed {
                let [count, instance_count, first, base, first_instance] = indirect_record_words::<5>(args, stride, i)?;
                DrawRecord { vertices: DrawVertices::Indexed { first, count, base: base as i32 }, instance_count, first_instance }
            } else {
                let [count, instance_count, first, first_instance] = indirect_record_words::<4>(args, stride, i)?;
                DrawRecord { vertices: DrawVertices::Direct { first, count }, instance_count, first_instance }
            })
        })
        .collect()
}

fn draw_records(
    sample: &v1::PipelineInputSample,
    mode: ReplayMode,
    indirect_args_data: Option<&[u8]>,
    indirect_count_data: Option<&[u8]>,
) -> Option<Vec<DrawRecord>> {
    let a = &sample.dispatch_args;
    match DispatchKind::try_from(sample.dispatch_kind) {
        Ok(DispatchKind::Draw) if a.len() == 4 => Some(vec![DrawRecord {
            vertices: DrawVertices::Direct { first: a[2], count: a[0] },
            instance_count: a[1],
            first_instance: a[3],
        }]),
        Ok(DispatchKind::DrawIndexed) if a.len() == 5 => Some(vec![DrawRecord {
            vertices: DrawVertices::Indexed { first: a[2], count: a[0], base: a[3] as i32 },
            instance_count: a[1],
            first_instance: a[4],
        }]),
        Ok(kind @ (DispatchKind::DrawIndirect | DispatchKind::DrawIndexedIndirect)) if mode.is_diff() => {
            indirect_draw_records(sample, kind == DispatchKind::DrawIndexedIndirect, indirect_args_data, indirect_count_data)
        }
        _ => None,
    }
}

fn indirect_draws_fetch_element_zero(
    state: &DecodedGraphicsState,
    consumed: &[InputLayoutElement],
    sample: &v1::PipelineInputSample,
    indexed: bool,
    index_data: Option<&[u8]>,
    indirect_args_data: Option<&[u8]>,
    indirect_count_data: Option<&[u8]>,
) -> bool {
    let Some(records) = indirect_draw_records(sample, indexed, indirect_args_data, indirect_count_data) else {
        return false;
    };
    let needs_vertex = consumed.iter().any(|attr| attr.input_slot_class == 0);
    records.iter().all(|r| {
        let per_vertex_ok = match r.vertices {
            DrawVertices::Direct { first, count } => count == 0 || (first == 0 && count <= 1),
            DrawVertices::Indexed { first, count, base } => {
                !needs_vertex || indexed_fetches_only_element_zero(state, sample, count, first, base, index_data)
            }
        };
        consumed
            .iter()
            .all(|attr| attr_fetches_element_zero(attr, r.instance_count, r.first_instance, per_vertex_ok))
    })
}

pub const MAX_VERTEX_BUFFER_STRIDE: u32 = 2048;

// Diff samples with captured pass state bind each vertex buffer at its D3D stride; every other replay binds stride 0.
pub fn vertex_binding_stride(vb: &v1::BoundResourceInput, sample: &v1::PipelineInputSample, mode: ReplayMode) -> u32 {
    if sample_carries_pass_state(sample, mode) { vb.vb_stride } else { 0 }
}

// The last vertex a record fetches, Ok(None) when it fetches none and Err when a fetched index is unproven or negative.
fn last_fetched_vertex(
    state: &DecodedGraphicsState,
    sample: &v1::PipelineInputSample,
    r: &DrawRecord,
    index_data: Option<&[u8]>,
) -> Result<Option<u64>, ()> {
    if r.instance_count == 0 {
        return Ok(None);
    }
    match r.vertices {
        DrawVertices::Direct { first, count } => Ok((count > 0).then(|| u64::from(first) + u64::from(count) - 1)),
        DrawVertices::Indexed { first, count, base } => {
            let mut last = None;
            for idx in fetched_indices(state, sample, count, first, index_data).ok_or(())? {
                let v = u64::try_from(i64::from(idx) + i64::from(base)).map_err(|_| ())?;
                last = last.max(Some(v));
            }
            Ok(last)
        }
    }
}

fn last_fetched_instance(attr: &InputLayoutElement, r: &DrawRecord) -> Option<u64> {
    if r.instance_count == 0 {
        return None;
    }
    let steps = match attr.instance_data_step_rate {
        0 => 0,
        rate => (r.instance_count - 1) / rate,
    };
    Some(u64::from(r.first_instance) + u64::from(steps))
}

// Every element any record fetches lies inside the captured vertex buffer at its captured stride.
fn strided_fetches_in_bounds(
    state: &DecodedGraphicsState,
    consumed: &[InputLayoutElement],
    sample: &v1::PipelineInputSample,
    mode: ReplayMode,
    index_data: Option<&[u8]>,
    indirect_args_data: Option<&[u8]>,
    indirect_count_data: Option<&[u8]>,
) -> bool {
    let Some(records) = draw_records(sample, mode, indirect_args_data, indirect_count_data) else {
        return false;
    };
    let needs_vertex = consumed.iter().any(|attr| attr.input_slot_class == 0);
    let mut last_vertex = Vec::with_capacity(records.len());
    for r in &records {
        match if needs_vertex { last_fetched_vertex(state, sample, r, index_data) } else { Ok(None) } {
            Ok(v) => last_vertex.push(v),
            Err(()) => return false,
        }
    }
    consumed.iter().all(|attr| {
        let vb = sample
            .bindings
            .iter()
            .find(|b| source_is(b, BindingSourceKind::VertexBuffer) && b.root_slot == attr.input_slot);
        let Some(vb) = vb else { return false };
        let stride = vertex_binding_stride(vb, sample, mode);
        if attr.aligned_byte_offset == APPEND_ALIGNED_ELEMENT || stride > MAX_VERTEX_BUFFER_STRIDE || vb.blob_sha256.is_empty() {
            return false;
        }
        let size = u64::from(attr.aligned_byte_offset) + u64::from(dxgi_vertex_format_bytes(attr.dxgi_format));
        records.iter().zip(&last_vertex).all(|(r, &vertex)| {
            let element = match attr.input_slot_class {
                0 => vertex,
                1 => last_fetched_instance(attr, r),
                _ => return false,
            };
            element.is_none_or(|e| {
                e.checked_mul(u64::from(stride)).and_then(|at| at.checked_add(size)).is_some_and(|end| end <= vb.byte_len)
            })
        })
    })
}

pub fn verify_vb_stride_proof(
    state: &DecodedGraphicsState,
    vs_input_semantics: &[IoSemantic],
    sample: &v1::PipelineInputSample,
    index_data: Option<&[u8]>,
) -> Result<(), ExclusionReason> {
    verify_vb_stride_proof_for_mode(state, vs_input_semantics, sample, index_data, None, None, ReplayMode::Acceptance)
}

pub fn verify_vb_stride_proof_for_mode(
    state: &DecodedGraphicsState,
    vs_input_semantics: &[IoSemantic],
    sample: &v1::PipelineInputSample,
    index_data: Option<&[u8]>,
    indirect_args_data: Option<&[u8]>,
    indirect_count_data: Option<&[u8]>,
    mode: ReplayMode,
) -> Result<(), ExclusionReason> {
    let fail = Err(ExclusionReason::MissingDynamicState(MissingDynamicStateKind::VertexBufferStride));
    let consumed = consumed_vertex_attributes(&state.input_layout, vs_input_semantics);
    if consumed.is_empty() {
        return Ok(());
    }
    if sample_carries_pass_state(sample, mode) {
        let proven = strided_fetches_in_bounds(
            state,
            &consumed,
            sample,
            mode,
            index_data,
            indirect_args_data,
            indirect_count_data,
        );
        return if proven { Ok(()) } else { fail };
    }
    let a = &sample.dispatch_args;
    let direct = |instance_count: u32, first_instance: u32, per_vertex_ok: bool| {
        consumed
            .iter()
            .all(|attr| attr_fetches_element_zero(attr, instance_count, first_instance, per_vertex_ok))
    };
    let element_zero = match DispatchKind::try_from(sample.dispatch_kind) {
        Ok(DispatchKind::Draw) if a.len() == 4 => direct(a[1], a[3], a[2] == 0 && a[0] <= 1),
        Ok(DispatchKind::DrawIndexed) if a.len() == 5 => direct(
            a[1],
            a[4],
            indexed_fetches_only_element_zero(state, sample, a[0], a[2], a[3] as i32, index_data),
        ),
        Ok(kind @ (DispatchKind::DrawIndirect | DispatchKind::DrawIndexedIndirect)) if mode.is_diff() => {
            indirect_draws_fetch_element_zero(
                state,
                &consumed,
                sample,
                kind == DispatchKind::DrawIndexedIndirect,
                index_data,
                indirect_args_data,
                indirect_count_data,
            )
        }
        _ => false,
    };
    if !element_zero {
        return fail;
    }
    let mut max_end: BTreeMap<u32, u64> = BTreeMap::new();
    for attr in &consumed {
        if attr.aligned_byte_offset == APPEND_ALIGNED_ELEMENT {
            return fail;
        }
        let end = u64::from(attr.aligned_byte_offset) + u64::from(dxgi_vertex_format_bytes(attr.dxgi_format));
        let slot_end = max_end.entry(attr.input_slot).or_insert(0);
        *slot_end = (*slot_end).max(end);
    }
    for (slot, end) in max_end {
        let vb = sample
            .bindings
            .iter()
            .find(|b| source_is(b, BindingSourceKind::VertexBuffer) && b.root_slot == slot);
        if vb.is_none_or(|vb| vb.byte_len < end || vb.blob_sha256.is_empty()) {
            return fail;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn rt_formats_payload(formats: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for i in 0..8 {
            out.extend_from_slice(&formats.get(i).copied().unwrap_or(0).to_le_bytes());
        }
        out.extend_from_slice(&(formats.len() as u32).to_le_bytes());
        out
    }

    pub fn blend_payload(independent: bool, targets: &[(bool, u32, u32)]) -> Vec<u8> {
        let mut out = vec![0u8; BLEND_DESC_BYTES];
        out[4..8].copy_from_slice(&u32::from(independent).to_le_bytes());
        for i in 0..8 {
            let (enable, src, dst) = targets.get(i).copied().unwrap_or((false, 2, 1));
            let at = 8 + i * RT_BLEND_DESC_BYTES;
            let words = [u32::from(enable), 0, src, dst, 1, 2, 1, 1, 4];
            for (w, v) in words.iter().enumerate() {
                out[at + w * 4..at + w * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            out[at + 36] = 0xf;
        }
        out
    }

    pub fn depth_payload(depth_enable: bool, func: u32, stencil_enable: bool, front_func: u32, pass_op: u32) -> Vec<u8> {
        let mut out = vec![0u8; DEPTH_STENCIL_DESC_BYTES];
        let put = |out: &mut Vec<u8>, at: usize, v: u32| out[at..at + 4].copy_from_slice(&v.to_le_bytes());
        put(&mut out, 0, u32::from(depth_enable));
        put(&mut out, 4, u32::from(depth_enable));
        put(&mut out, 8, func);
        put(&mut out, 12, u32::from(stencil_enable));
        out[16] = 0xff;
        out[17] = 0xff;
        for face in [20usize, 36] {
            put(&mut out, face, 1);
            put(&mut out, face + 4, 1);
            put(&mut out, face + 8, pass_op);
            put(&mut out, face + 12, front_func);
        }
        out
    }

    pub fn u32_payload(v: u32) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }

    pub fn record(subobjects: Vec<(u32, Vec<u8>)>, input_layout: Option<Vec<InputLayoutElement>>) -> PipelineRecord {
        PipelineRecord {
            shaders: vec![(0, 0xaa), (1, 0xbb)],
            has_state: true,
            input_layout,
            raw_subobjects: subobjects,
        }
    }

    pub fn color_pso(rt_formats: &[u32]) -> PipelineRecord {
        record(
            vec![
                (SUBOBJECT_TOPOLOGY_TYPE, u32_payload(3)),
                (SUBOBJECT_RT_FORMATS, rt_formats_payload(rt_formats)),
                (SUBOBJECT_DEPTH_STENCIL, depth_payload(false, 2, false, 8, 1)),
                (SUBOBJECT_DEPTH_FORMAT, u32_payload(0)),
            ],
            None,
        )
    }

    pub fn color_snapshot(rt_formats: &[u32]) -> v1::GraphicsPipelineStateSnapshot {
        let default_rt = default_blend_rt();
        let rt_blend = v1::RenderTargetBlendSnapshot {
            blend_enable: default_rt.blend_enable,
            logic_op_enable: default_rt.logic_op_enable,
            src_blend: default_rt.src_blend,
            dst_blend: default_rt.dst_blend,
            blend_op: default_rt.blend_op,
            src_blend_alpha: default_rt.src_blend_alpha,
            dst_blend_alpha: default_rt.dst_blend_alpha,
            blend_op_alpha: default_rt.blend_op_alpha,
            logic_op: default_rt.logic_op,
            write_mask: u32::from(default_rt.write_mask),
        };
        let keep = keep_stencil_op();
        let stencil = || v1::StencilOpSnapshot {
            fail_op: keep.fail_op,
            depth_fail_op: keep.depth_fail_op,
            pass_op: keep.pass_op,
            func: keep.func,
        };
        v1::GraphicsPipelineStateSnapshot {
            blend: Some(v1::BlendStateSnapshot {
                alpha_to_coverage: false,
                independent_blend: false,
                targets: vec![rt_blend; 8],
            }),
            sample_mask: u32::MAX,
            rasterizer: Some(v1::RasterizerStateSnapshot {
                fill_mode: 3,
                cull_mode: 3,
                front_ccw: false,
                depth_bias: 0,
                depth_bias_clamp: 0.0,
                slope_scaled_depth_bias: 0.0,
                depth_clip_enable: true,
                forced_sample_count: 0,
                conservative_raster: 0,
            }),
            depth_stencil: Some(v1::DepthStencilStateSnapshot {
                depth_enable: false,
                depth_write_mask: 0,
                depth_func: D3D12_COMPARISON_FUNC_LESS,
                stencil_enable: false,
                stencil_read_mask: 0xff,
                stencil_write_mask: 0xff,
                front: Some(stencil()),
                back: Some(stencil()),
                depth_bounds_test_enable: false,
            }),
            input_layout: Vec::new(),
            index_strip_cut: 0,
            topology_type: 3,
            num_render_targets: rt_formats.len() as u32,
            rt_formats: rt_formats.to_vec(),
            depth_format: 0,
            sample_count: 1,
            sample_quality: 0,
        }
    }

    pub fn attachment(source: BindingSourceKind, slot: u32, format: u32, w: u32, h: u32) -> v1::BoundResourceInput {
        v1::BoundResourceInput {
            stage: ShaderStageKind::Pixel as i32,
            source: source as i32,
            resource_kind: v1::ResourceKind::Texture2d as i32,
            root_slot: slot,
            title_gpu_va: 0x1000 + u64::from(slot),
            dxgi_format: format,
            width: w,
            height: h,
            depth_or_layers: 1,
            sample_count: 1,
            view_mip_count: 1,
            view_layer_count: 1,
            ..Default::default()
        }
    }

    pub fn draw_sample(bindings: Vec<v1::BoundResourceInput>, kind: DispatchKind, args: Vec<u32>) -> v1::PipelineInputSample {
        v1::PipelineInputSample {
            pipeline_id: 1,
            dispatch_kind: kind as i32,
            dispatch_args: args,
            topology: 4,
            quad_bits: 0xf,
            stages: vec![
                v1::StageInputSnapshot { stage: ShaderStageKind::Vertex as i32, shader_hash_id: 1, ..Default::default() },
                v1::StageInputSnapshot { stage: ShaderStageKind::Pixel as i32, shader_hash_id: 2, ..Default::default() },
            ],
            bindings,
            ..Default::default()
        }
    }

    pub fn semantic(name: &str, index: u32, kind: u8, location: u32) -> IoSemantic {
        IoSemantic {
            name: name.into(),
            index,
            kind,
            comp: 0,
            row: location,
            col: 0,
            cols: 4,
            location,
            component: 0,
            per_primitive: false,
            var_id: 0,
        }
    }

    fn element(name: &str, format: u32, slot: u32, offset: u32, class: u32, step: u32) -> InputLayoutElement {
        InputLayoutElement {
            semantic_name: name.into(),
            semantic_index: 0,
            dxgi_format: format,
            input_slot: slot,
            aligned_byte_offset: offset,
            input_slot_class: class,
            instance_data_step_rate: step,
        }
    }

    #[test]
    fn decodes_every_vicpsos1_subobject_and_applies_pc_format() {
        let mut ds1 = depth_payload(true, D3D12_COMPARISON_FUNC_GREATER_EQUAL, true, 3, 3);
        ds1.extend_from_slice(&1u32.to_le_bytes());
        ds1.extend_from_slice(&[0; 4]);
        let mut raster = vec![0u8; RASTERIZER_DESC_BYTES];
        raster[0..4].copy_from_slice(&2u32.to_le_bytes());
        raster[4..8].copy_from_slice(&1u32.to_le_bytes());
        raster[8..12].copy_from_slice(&1u32.to_le_bytes());
        raster[12..16].copy_from_slice(&(-7i32).to_le_bytes());
        raster[16..20].copy_from_slice(&0.5f32.to_le_bytes());
        raster[24..28].copy_from_slice(&1u32.to_le_bytes());
        raster[40..44].copy_from_slice(&1u32.to_le_bytes());
        let mut blend = blend_payload(false, &[(true, 16, 1)]);
        blend.extend_from_slice(&[0; 4]);
        let mut sample_desc = [1u32.to_le_bytes(), 0u32.to_le_bytes()].concat();
        sample_desc.extend_from_slice(&[0; 4]);
        let layout = vec![element("POSITION", 6, 0, 0, 0, 0), element("COLOR", 118, 1, 0, 1, 1)];
        let r = record(
            vec![
                (SUBOBJECT_BLEND, blend),
                (SUBOBJECT_SAMPLE_MASK, u32_payload(0xffff_fffe)),
                (SUBOBJECT_RASTERIZER, raster),
                (SUBOBJECT_DEPTH_STENCIL1, ds1),
                (SUBOBJECT_IB_STRIP_CUT, u32_payload(2)),
                (SUBOBJECT_TOPOLOGY_TYPE, u32_payload(3)),
                (SUBOBJECT_RT_FORMATS, rt_formats_payload(&[28, 0, 10])),
                (SUBOBJECT_DEPTH_FORMAT, u32_payload(119)),
                (SUBOBJECT_SAMPLE_DESC, sample_desc),
            ],
            Some(layout),
        );
        let s = decode_pipeline_record(&r).unwrap();
        assert_eq!(s.sample_mask, 0xffff_fffe);
        assert_eq!((s.rasterizer.fill_mode, s.rasterizer.cull_mode, s.rasterizer.front_ccw), (2, 1, true));
        assert_eq!((s.rasterizer.depth_bias, s.rasterizer.depth_bias_clamp), (-7, 0.5));
        assert!(s.rasterizer.depth_clip_enable);
        assert_eq!(s.rasterizer.conservative_raster, 1);
        assert!(s.depth_stencil.depth_enable && s.depth_stencil.stencil_enable);
        assert!(s.depth_stencil.depth_bounds_test_enable);
        assert_eq!(s.depth_stencil.depth_func, D3D12_COMPARISON_FUNC_GREATER_EQUAL);
        assert_eq!(s.depth_stencil.front, DecodedStencilOp { fail_op: 1, depth_fail_op: 1, pass_op: 3, func: 3 });
        assert_eq!((s.index_strip_cut, s.topology_type, s.num_render_targets), (2, 3, 3));
        assert_eq!(s.rt_formats, [28, 0, 10, 0, 0, 0, 0, 0]);
        assert_eq!(s.depth_format, 46);
        assert_eq!(s.input_layout[1].dxgi_format, 45);
        assert_eq!(s.sample_count, 1);
        assert!(s.blend.targets[0].blend_enable && s.dual_src_blend);
        assert_eq!(s.blend.targets[0].write_mask, 0xf);

        let mut bounds_off = r.clone();
        bounds_off.raw_subobjects.push((SUBOBJECT_DEPTH_STENCIL, depth_payload(true, 2, false, 8, 1)));
        assert!(!decode_pipeline_record(&bounds_off).unwrap().depth_stencil.depth_bounds_test_enable);
    }

    #[test]
    fn decode_defaults_and_rejects_malformed_streams() {
        let s = decode_pipeline_record(&record(Vec::new(), None)).unwrap();
        assert_eq!(s, default_graphics_state());
        assert!(decode_pipeline_record(&PipelineRecord { has_state: false, ..record(Vec::new(), None) }).is_err());
        assert!(decode_pipeline_record(&record(vec![(SUBOBJECT_RT_FORMATS, vec![0; 35])], None)).is_err());
        assert!(decode_pipeline_record(&record(vec![(SUBOBJECT_BLEND, vec![0; 333])], None)).is_err());
        assert!(decode_pipeline_record(&record(vec![(SUBOBJECT_SAMPLE_MASK, vec![0; 8])], None)).is_err());
        assert!(decode_pipeline_record(&record(vec![(99, vec![0; 4])], None)).is_err());
        let mut too_many = rt_formats_payload(&[28]);
        too_many[32..36].copy_from_slice(&9u32.to_le_bytes());
        assert!(decode_pipeline_record(&record(vec![(SUBOBJECT_RT_FORMATS, too_many)], None)).is_err());
        let mut forced = vec![0u8; RASTERIZER_DESC_BYTES];
        forced[36..40].copy_from_slice(&4u32.to_le_bytes());
        assert!(decode_pipeline_record(&record(vec![(SUBOBJECT_RASTERIZER, forced)], None)).is_err());
    }

    #[test]
    fn host_blend_disables_integer_targets_and_expands_shared_blend() {
        let r = record(
            vec![
                (SUBOBJECT_BLEND, blend_payload(false, &[(true, 16, 1)])),
                (SUBOBJECT_RT_FORMATS, rt_formats_payload(&[30, 28])),
            ],
            None,
        );
        let s = decode_pipeline_record(&r).unwrap();
        assert!(s.blend.independent_blend);
        assert!(!s.blend.targets[0].blend_enable);
        assert!(s.blend.targets[1].blend_enable);
        assert!(!s.dual_src_blend, "rt0 integer never dual-source");

        let float = record(
            vec![
                (SUBOBJECT_BLEND, blend_payload(false, &[(true, 2, 1)])),
                (SUBOBJECT_RT_FORMATS, rt_formats_payload(&[28, 10])),
            ],
            None,
        );
        let s = decode_pipeline_record(&float).unwrap();
        assert!(!s.blend.independent_blend, "no integer target leaves blend untouched");
        assert!(!s.dual_src_blend);
    }

    #[test]
    fn clear_depth_follows_reverse_and_standard_z() {
        let reverse = record(vec![(SUBOBJECT_DEPTH_STENCIL, depth_payload(true, D3D12_COMPARISON_FUNC_GREATER, false, 8, 1))], None);
        let standard = record(vec![(SUBOBJECT_DEPTH_STENCIL, depth_payload(true, D3D12_COMPARISON_FUNC_LESS_EQUAL, false, 8, 1))], None);
        assert_eq!(decode_pipeline_record(&reverse).unwrap().clear_depth_value(), 0.0);
        assert_eq!(decode_pipeline_record(&standard).unwrap().clear_depth_value(), 1.0);
    }

    #[test]
    fn unorm_target_with_unorm_and_srgb_psos_is_ambiguous() {
        let sample = draw_sample(vec![attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        let err = disambiguate_graphics_state(&[color_pso(&[28]), color_pso(&[29])], &sample, None, None, false).unwrap_err();
        assert_eq!(err, ExclusionReason::AmbiguousPipelineState);
    }

    #[test]
    fn unorm_target_with_single_srgb_pso_resolves_to_srgb() {
        let sample = draw_sample(vec![attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        let (state, extent) = disambiguate_graphics_state(&[color_pso(&[29])], &sample, None, None, false).unwrap();
        assert_eq!(state.rt_formats[0], 29);
        assert_eq!(extent, Some([64, 32]));
        let typeless = draw_sample(vec![attachment(BindingSourceKind::RenderTarget, 0, 27, 64, 32)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(disambiguate_graphics_state(&[color_pso(&[29])], &typeless, None, None, false).unwrap().0.rt_formats[0], 29);
    }

    #[test]
    fn rtv_match_uses_view_families_not_byte_width() {
        let sample = draw_sample(vec![attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(
            disambiguate_graphics_state(&[color_pso(&[41])], &sample, None, None, false).unwrap_err(),
            ExclusionReason::NoMatchingPipelineState,
            "R32_FLOAT never views R8G8B8A8_UNORM"
        );
        for (pso, bound) in [(28, 28), (29, 27), (30, 28), (87, 91), (88, 87), (93, 90), (24, 89), (89, 23), (86, 86), (115, 115), (67, 67)] {
            assert!(dxgi_direct_view_compatible(bound, pso), "{pso} vs {bound}");
        }
        for (pso, bound) in [(41, 28), (28, 87), (24, 28), (10, 2), (42, 28), (40, 41), (0, 28), (86, 28), (28, 86), (86, 115), (115, 86), (67, 10)] {
            assert!(!dxgi_direct_view_compatible(bound, pso), "{pso} vs {bound}");
        }
        for (pso, captured) in [(86, 28), (115, 28), (67, 10)] {
            assert!(is_standin_for(pso, captured), "{pso} stands in as {captured}");
        }
        for (pso, captured) in [(28, 86), (28, 115), (10, 67), (86, 115), (115, 86), (86, 86), (28, 28), (67, 28)] {
            assert!(!is_standin_for(pso, captured), "{pso} never stands in as {captured}");
        }
    }

    #[test]
    fn standin_and_direct_candidates_for_captured_unorm_are_ambiguous() {
        let sample = draw_sample(vec![attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(
            disambiguate_graphics_state(&[color_pso(&[28]), color_pso(&[86])], &sample, None, None, false).unwrap_err(),
            ExclusionReason::AmbiguousPipelineState
        );
    }

    #[test]
    fn sole_standin_pso_for_captured_unorm_fails_closed() {
        let sample = draw_sample(vec![attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        for pso in [86, 115] {
            assert_eq!(
                disambiguate_graphics_state(&[color_pso(&[pso])], &sample, None, None, false).unwrap_err(),
                ExclusionReason::IncompatibleImageView,
                "replay never creates format {pso} for a captured R8G8B8A8_UNORM attachment"
            );
        }
        let float = draw_sample(vec![attachment(BindingSourceKind::RenderTarget, 0, 10, 64, 32)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(
            disambiguate_graphics_state(&[color_pso(&[67])], &float, None, None, false).unwrap_err(),
            ExclusionReason::IncompatibleImageView
        );
    }

    #[test]
    fn standin_source_formats_are_not_interchangeable() {
        let sample = draw_sample(vec![attachment(BindingSourceKind::RenderTarget, 0, 86, 64, 32)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        let (state, _) = disambiguate_graphics_state(&[color_pso(&[86]), color_pso(&[115])], &sample, None, None, false).unwrap();
        assert_eq!(state.rt_formats[0], 86);
        assert_eq!(
            disambiguate_graphics_state(&[color_pso(&[28])], &sample, None, None, false).unwrap_err(),
            ExclusionReason::NoMatchingPipelineState,
            "a captured stand-in source never matches its stand-in PSO"
        );
    }

    #[test]
    fn direct_family_matches_survive_standin_split() {
        let sample = draw_sample(vec![attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(disambiguate_graphics_state(&[color_pso(&[29])], &sample, None, None, false).unwrap().0.rt_formats[0], 29);
        assert_eq!(
            disambiguate_graphics_state(&[color_pso(&[41])], &sample, None, None, false).unwrap_err(),
            ExclusionReason::NoMatchingPipelineState
        );
    }

    #[test]
    fn sparse_vertex_locations_survive_disambiguation_and_canonicalization() {
        let layout = vec![
            element("POSITION", 6, 0, 0, 0, 0),
            element("NORMAL", 6, 0, 12, 0, 0),
            element("TEXCOORD", 16, 1, 0, 1, 2),
        ];
        let vs = [semantic("POSITION", 0, 0, 0), semantic("TEXCOORD", 0, 0, 2)];
        let mut pso = color_pso(&[28]);
        pso.input_layout = Some(layout.clone());
        let sample = draw_sample(
            vec![attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32), vb(0, 24), vb(1, 8)],
            DispatchKind::Draw,
            vec![1, 1, 0, 0],
        );
        let (state, _) = disambiguate_graphics_state(std::slice::from_ref(&pso), &sample, Some(&vs), None, false).unwrap();
        let want = vec![
            ResolvedVertexAttribute { location: 0, input_slot: 0, dxgi_format: 6, aligned_byte_offset: 0, input_slot_class: 0, instance_data_step_rate: 0 },
            ResolvedVertexAttribute { location: 2, input_slot: 1, dxgi_format: 16, aligned_byte_offset: 0, input_slot_class: 1, instance_data_step_rate: 2 },
        ];
        assert_eq!(state.resolved_vertex_attrs, want);
        assert_eq!(canonicalize_inactive_state(&state, Some(&vs)).resolved_vertex_attrs, want, "canonicalization is idempotent");

        let mut moved = layout;
        moved[2].aligned_byte_offset = 4;
        let mut other = pso.clone();
        other.input_layout = Some(moved);
        assert_eq!(
            disambiguate_graphics_state(&[pso, other], &sample, Some(&vs), None, false).unwrap_err(),
            ExclusionReason::AmbiguousPipelineState,
            "PSOs differing in a consumed attribute offset stay distinct"
        );
    }

    #[test]
    fn candidate_filter_drops_only_proven_incompatibility() {
        let sample = draw_sample(vec![attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        let wrong_width = color_pso(&[10]);
        let depth_rt = color_pso(&[40]);
        let (state, _) = disambiguate_graphics_state(&[wrong_width, depth_rt, color_pso(&[28])], &sample, None, None, false).unwrap();
        assert_eq!(state.rt_formats[0], 28);
        let mut msaa = color_pso(&[28]);
        msaa.raw_subobjects.push((SUBOBJECT_SAMPLE_DESC, [4u32.to_le_bytes(), 0u32.to_le_bytes()].concat()));
        assert_eq!(disambiguate_graphics_state(&[msaa], &sample, None, None, false).unwrap_err(), ExclusionReason::NoMatchingPipelineState);
        let mut lines = color_pso(&[28]);
        lines.raw_subobjects.push((SUBOBJECT_TOPOLOGY_TYPE, u32_payload(2)));
        assert_eq!(disambiguate_graphics_state(&[lines], &sample, None, None, false).unwrap_err(), ExclusionReason::NoMatchingPipelineState);
        let undecodable = PipelineRecord { has_state: false, ..color_pso(&[28]) };
        assert_eq!(
            disambiguate_graphics_state(&[color_pso(&[28]), undecodable], &sample, None, None, false).unwrap_err(),
            ExclusionReason::AmbiguousPipelineState
        );
    }

    #[test]
    fn sparse_render_target_holes_require_zero_format_and_no_ps_write() {
        let sample = draw_sample(
            vec![
                attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32),
                attachment(BindingSourceKind::RenderTarget, 2, 10, 64, 32),
            ],
            DispatchKind::Draw,
            vec![3, 1, 0, 0],
        );
        let holey = color_pso(&[28, 0, 10]);
        let filled_hole = color_pso(&[28, 28, 10]);
        let (state, _) = disambiguate_graphics_state(&[holey.clone(), filled_hole], &sample, None, None, false).unwrap();
        assert_eq!(state.rt_formats, [28, 0, 10, 0, 0, 0, 0, 0]);
        let ps_writes_hole = [semantic("SV_Target", 0, IO_KIND_TARGET, 0), semantic("SV_Target", 1, IO_KIND_TARGET, 1)];
        assert_eq!(
            disambiguate_graphics_state(std::slice::from_ref(&holey), &sample, None, Some(&ps_writes_hole), false).unwrap_err(),
            ExclusionReason::NoMatchingPipelineState
        );
        let ps_ok = [semantic("SV_Target", 0, IO_KIND_TARGET, 0), semantic("SV_Target", 2, IO_KIND_TARGET, 2)];
        assert!(disambiguate_graphics_state(std::slice::from_ref(&holey), &sample, None, Some(&ps_ok), false).is_ok());
        let past_count = draw_sample(vec![attachment(BindingSourceKind::RenderTarget, 3, 28, 64, 32)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(disambiguate_graphics_state(&[holey], &past_count, None, None, false).unwrap_err(), ExclusionReason::NoMatchingPipelineState);
    }

    #[test]
    fn attachment_extents_msaa_and_depth_presence() {
        let mut rt = attachment(BindingSourceKind::RenderTarget, 0, 28, 128, 64);
        rt.mip_level = 1;
        let ds = attachment(BindingSourceKind::DepthTarget, 0, 40, 64, 32);
        let mut pso = color_pso(&[28]);
        pso.raw_subobjects.push((SUBOBJECT_DEPTH_STENCIL, depth_payload(true, 2, false, 8, 1)));
        pso.raw_subobjects.push((SUBOBJECT_DEPTH_FORMAT, u32_payload(40)));
        let sample = draw_sample(vec![rt.clone(), ds.clone()], DispatchKind::Draw, vec![3, 1, 0, 0]);
        let (state, extent) = disambiguate_graphics_state(std::slice::from_ref(&pso), &sample, None, None, false).unwrap();
        assert_eq!((extent, state.depth_format), (Some([64, 32]), 40));

        let mut big = ds.clone();
        big.width = 128;
        let mismatch = draw_sample(vec![rt.clone(), big], DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(disambiguate_graphics_state(std::slice::from_ref(&pso), &mismatch, None, None, false).unwrap_err(), ExclusionReason::IncompatibleImageView);
        let mut bad_mip = rt.clone();
        bad_mip.mip_level = 32;
        let bad = draw_sample(vec![bad_mip], DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(disambiguate_graphics_state(std::slice::from_ref(&pso), &bad, None, None, false).unwrap_err(), ExclusionReason::IncompatibleImageView);
        let mut msaa = rt.clone();
        msaa.sample_count = 4;
        let msaa = draw_sample(vec![msaa], DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(disambiguate_graphics_state(std::slice::from_ref(&pso), &msaa, None, None, false).unwrap_err(), ExclusionReason::MsaaTargetUnsupported);

        let color_only = draw_sample(vec![attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(disambiguate_graphics_state(std::slice::from_ref(&pso), &color_only, None, None, false).unwrap_err(), ExclusionReason::NoMatchingPipelineState);
        assert!(disambiguate_graphics_state(&[color_pso(&[28])], &color_only, None, None, false).is_ok());
        assert_eq!(disambiguate_graphics_state(&[color_pso(&[28])], &color_only, None, None, true).unwrap_err(), ExclusionReason::NoMatchingPipelineState);
        let mut d24 = ds;
        d24.dxgi_format = 44;
        let wrong_family = draw_sample(vec![rt, d24], DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(disambiguate_graphics_state(&[pso], &wrong_family, None, None, false).unwrap_err(), ExclusionReason::NoMatchingPipelineState);
    }

    #[test]
    fn every_missing_dynamic_state_kind_is_reported() {
        let rt = attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32);
        let ds = attachment(BindingSourceKind::DepthTarget, 0, 45, 64, 32);
        let sample = draw_sample(vec![rt.clone(), ds.clone()], DispatchKind::Draw, vec![3, 1, 0, 0]);
        let with_depth = |ds_payload: (u32, Vec<u8>), extra: Vec<(u32, Vec<u8>)>| {
            let mut r = color_pso(&[28]);
            r.raw_subobjects.push(ds_payload);
            r.raw_subobjects.push((SUBOBJECT_DEPTH_FORMAT, u32_payload(45)));
            r.raw_subobjects.extend(extra);
            r
        };
        let miss = |k| Err(ExclusionReason::MissingDynamicState(k));

        let blend = with_depth((SUBOBJECT_DEPTH_STENCIL, depth_payload(true, 2, false, 8, 1)), vec![(SUBOBJECT_BLEND, blend_payload(false, &[(true, 14, 1)]))]);
        assert_eq!(disambiguate_graphics_state(&[blend], &sample, None, None, false).map(|_| ()), miss(MissingDynamicStateKind::BlendConstants));
        let alpha_factor = with_depth((SUBOBJECT_DEPTH_STENCIL, depth_payload(true, 2, false, 8, 1)), vec![(SUBOBJECT_BLEND, blend_payload(false, &[(true, 2, 21)]))]);
        assert_eq!(disambiguate_graphics_state(&[alpha_factor], &sample, None, None, false).map(|_| ()), miss(MissingDynamicStateKind::BlendConstants));
        let disabled = with_depth((SUBOBJECT_DEPTH_STENCIL, depth_payload(true, 2, false, 8, 1)), vec![(SUBOBJECT_BLEND, blend_payload(false, &[(false, 14, 1)]))]);
        assert!(disambiguate_graphics_state(&[disabled], &sample, None, None, false).is_ok());

        let stencil_func = with_depth((SUBOBJECT_DEPTH_STENCIL, depth_payload(true, 2, true, 3, 1)), Vec::new());
        assert_eq!(disambiguate_graphics_state(&[stencil_func], &sample, None, None, false).map(|_| ()), miss(MissingDynamicStateKind::StencilRef));
        let stencil_replace = with_depth((SUBOBJECT_DEPTH_STENCIL, depth_payload(true, 2, true, 8, 3)), Vec::new());
        assert_eq!(disambiguate_graphics_state(&[stencil_replace], &sample, None, None, false).map(|_| ()), miss(MissingDynamicStateKind::StencilRef));
        let stencil_always = with_depth((SUBOBJECT_DEPTH_STENCIL, depth_payload(true, 2, true, 8, 1)), Vec::new());
        assert!(disambiguate_graphics_state(&[stencil_always], &sample, None, None, false).is_ok());

        let mut ds1 = depth_payload(true, 2, false, 8, 1);
        ds1.extend_from_slice(&1u32.to_le_bytes());
        let bounds = with_depth((SUBOBJECT_DEPTH_STENCIL1, ds1), Vec::new());
        assert_eq!(disambiguate_graphics_state(&[bounds], &sample, None, None, false).map(|_| ()), miss(MissingDynamicStateKind::DepthBounds));

        let no_attachments = draw_sample(Vec::new(), DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(
            disambiguate_graphics_state(&[color_pso(&[28])], &no_attachments, None, None, false).map(|_| ()),
            miss(MissingDynamicStateKind::NoAttachmentExtentForViewport)
        );

        let layout = vec![element("POSITION", 6, 0, 0, 0, 0)];
        let state = DecodedGraphicsState { input_layout: layout, ..default_graphics_state() };
        let vs = [semantic("POSITION", 0, 0, 0)];
        let far = draw_sample(vec![vb(0, 64)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(verify_vb_stride_proof(&state, &vs, &far, None), miss(MissingDynamicStateKind::VertexBufferStride));
    }

    fn vb(slot: u32, byte_len: u64) -> v1::BoundResourceInput {
        v1::BoundResourceInput {
            stage: ShaderStageKind::Vertex as i32,
            source: BindingSourceKind::VertexBuffer as i32,
            resource_kind: v1::ResourceKind::Buffer as i32,
            root_slot: slot,
            title_gpu_va: 0x10_000 + u64::from(slot) * 0x1000,
            byte_len,
            blob_sha256: vec![1; 32],
            ..Default::default()
        }
    }

    fn ib(format: u32) -> v1::BoundResourceInput {
        v1::BoundResourceInput {
            stage: ShaderStageKind::Vertex as i32,
            source: BindingSourceKind::IndexBuffer as i32,
            resource_kind: v1::ResourceKind::Buffer as i32,
            title_gpu_va: 0x40_000,
            byte_len: 64,
            blob_sha256: vec![2; 32],
            dxgi_format: format,
            ..Default::default()
        }
    }

    fn u16_indices(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|i| i.to_le_bytes()).collect()
    }

    #[test]
    fn vb_element_zero_proof_direct_draws() {
        let state = DecodedGraphicsState {
            input_layout: vec![element("POSITION", 6, 0, 0, 0, 0), element("UNUSED", 2, 1, 0, 0, 0)],
            ..default_graphics_state()
        };
        let vs = [semantic("POSITION", 0, 0, 0)];
        let ok = |args: Vec<u32>, len| verify_vb_stride_proof(&state, &vs, &draw_sample(vec![vb(0, len)], DispatchKind::Draw, args), None);
        assert!(ok(vec![1, 1, 0, 0], 12).is_ok());
        assert!(ok(vec![0, 5, 0, 0], 12).is_ok());
        assert!(ok(vec![1, 1, 0, 0], 11).is_err(), "VB shorter than attribute end");
        assert!(ok(vec![1, 1, 1, 0], 12).is_err(), "first_vertex != 0");
        assert!(ok(vec![2, 1, 0, 0], 12).is_err(), "second vertex needs stride");
        assert!(verify_vb_stride_proof(&state, &vs, &draw_sample(Vec::new(), DispatchKind::Draw, vec![1, 1, 0, 0]), None).is_err());
        let no_consumers = DecodedGraphicsState { input_layout: Vec::new(), ..default_graphics_state() };
        assert!(verify_vb_stride_proof(&no_consumers, &vs, &draw_sample(Vec::new(), DispatchKind::Draw, vec![300, 1, 7, 0]), None).is_ok());
    }

    fn with_input_assembly(cut: u32, sample: &v1::PipelineInputSample) -> DecodedGraphicsState {
        let mut state = DecodedGraphicsState {
            input_layout: vec![element("POSITION", 6, 0, 0, 0, 0)],
            index_strip_cut: cut,
            topology_type: 3,
            ..default_graphics_state()
        };
        let ia = captured_input_assembly(&state, sample).expect("triangle topology");
        state.captured_topology = ia.topology;
        state.primitive_restart_enable = ia.primitive_restart_enable;
        state
    }

    #[test]
    fn vb_element_zero_proof_indexed_signed_base_vertex_and_strip_cut() {
        let vs = [semantic("POSITION", 0, 0, 0)];
        let indexed = |args: Vec<u32>| draw_sample(vec![vb(0, 12), ib(DXGI_R16_UINT)], DispatchKind::DrawIndexed, args);
        let data = u16_indices(&[5, 5, 5, 0xFFFF, 5, 9]);
        let base_minus5 = (-5i32) as u32;
        let check = |cut: u32, sample: &v1::PipelineInputSample| {
            verify_vb_stride_proof(&with_input_assembly(cut, sample), &vs, sample, Some(&data))
        };
        assert!(check(0, &indexed(vec![3, 1, 0, base_minus5, 0])).is_ok());
        assert!(check(0, &indexed(vec![3, 1, 0, 0, 0])).is_err());
        assert!(check(0, &indexed(vec![6, 1, 0, base_minus5, 0])).is_err());
        let empty = indexed(vec![0, 1, 0, 0, 0]);
        assert!(verify_vb_stride_proof(&with_input_assembly(0, &empty), &vs, &empty, None).is_ok());
        assert!(check(0, &indexed(vec![3, 1, 4, base_minus5, 0])).is_err(), "reads past captured indices");

        let mut strip = indexed(vec![5, 1, 0, base_minus5, 0]);
        strip.topology = 5;
        assert!(check(0, &strip).is_err(), "strip cut disabled");
        assert!(check(INDEX_STRIP_CUT_16, &strip).is_ok());
        let mut list = indexed(vec![5, 1, 0, base_minus5, 0]);
        list.topology = 4;
        assert!(check(INDEX_STRIP_CUT_16, &list).is_err(), "list topologies fetch the cut value");
        assert!(check(INDEX_STRIP_CUT_32, &strip).is_err(), "32-bit cut never matches 16-bit indices");
    }

    #[test]
    fn captured_topology_and_restart_follow_strip_and_index_width() {
        let ia = |cut: u32, topology: u32, ib_format: Option<u32>| {
            let mut bindings = vec![vb(0, 12)];
            bindings.extend(ib_format.map(ib));
            let mut sample = draw_sample(bindings, DispatchKind::DrawIndexed, vec![3, 1, 0, 0, 0]);
            sample.topology = topology;
            let state = DecodedGraphicsState { index_strip_cut: cut, topology_type: 3, ..default_graphics_state() };
            captured_input_assembly(&state, &sample)
        };
        let restart = |topology, on| Some(CapturedInputAssembly { topology, primitive_restart_enable: on });
        assert_eq!(ia(0, 5, Some(DXGI_R16_UINT)), restart(5, false), "strip with restart disabled stays strip without restart");
        assert_eq!(ia(INDEX_STRIP_CUT_16, 5, Some(DXGI_R16_UINT)), restart(5, true));
        assert_eq!(ia(INDEX_STRIP_CUT_32, 13, Some(DXGI_R32_UINT)), restart(13, true));
        assert_eq!(ia(INDEX_STRIP_CUT_32, 5, Some(DXGI_R16_UINT)), restart(5, false), "32-bit cut on 16-bit indices");
        assert_eq!(ia(INDEX_STRIP_CUT_16, 5, Some(DXGI_R32_UINT)), restart(5, false), "16-bit cut on 32-bit indices");
        assert_eq!(ia(INDEX_STRIP_CUT_16, 5, None), restart(5, false), "no index buffer");
        assert_eq!(ia(INDEX_STRIP_CUT_16, 4, Some(DXGI_R16_UINT)), restart(4, false), "list topology never restarts");
        assert_eq!(ia(INDEX_STRIP_CUT_16, 3, Some(DXGI_R16_UINT)), None, "line strip against a triangle PSO");
        assert_eq!(ia(0, 0, None), None, "undefined topology");
        assert_eq!(ia(0, 99, None), None, "unknown topology");

        let mut strip_pso = color_pso(&[28]);
        strip_pso.raw_subobjects.push((SUBOBJECT_IB_STRIP_CUT, u32_payload(INDEX_STRIP_CUT_32)));
        let mut sample = draw_sample(
            vec![attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32), ib(DXGI_R16_UINT)],
            DispatchKind::DrawIndexed,
            vec![3, 1, 0, 0, 0],
        );
        sample.topology = 5;
        let (state, _) = disambiguate_graphics_state(&[strip_pso.clone(), color_pso(&[28])], &sample, None, None, false).unwrap();
        assert_eq!((state.captured_topology, state.primitive_restart_enable, state.index_strip_cut), (5, false, 0), "inactive cut values collapse");
        sample.bindings[1].dxgi_format = DXGI_R32_UINT;
        assert_eq!(
            disambiguate_graphics_state(&[strip_pso.clone(), color_pso(&[28])], &sample, None, None, false).unwrap_err(),
            ExclusionReason::AmbiguousPipelineState,
            "an active cut value distinguishes the PSOs"
        );
        let (state, _) = disambiguate_graphics_state(&[strip_pso], &sample, None, None, false).unwrap();
        assert_eq!((state.captured_topology, state.primitive_restart_enable, state.index_strip_cut), (5, true, INDEX_STRIP_CUT_32));
    }

    #[test]
    fn vb_element_zero_proof_per_instance_step_rate() {
        let state = DecodedGraphicsState {
            input_layout: vec![element("INST", 2, 1, 16, 1, 4)],
            ..default_graphics_state()
        };
        let vs = [semantic("INST", 0, 0, 0)];
        let run = |args: Vec<u32>| verify_vb_stride_proof(&state, &vs, &draw_sample(vec![vb(1, 32)], DispatchKind::Draw, args), None);
        assert!(run(vec![100, 4, 9, 0]).is_ok(), "per-instance ignores vertex range");
        assert!(run(vec![100, 5, 9, 0]).is_err());
        assert!(run(vec![100, 1, 0, 1]).is_err(), "first_instance != 0");
        let zero_step = DecodedGraphicsState { input_layout: vec![element("INST", 2, 1, 16, 1, 0)], ..default_graphics_state() };
        assert!(verify_vb_stride_proof(&zero_step, &vs, &draw_sample(vec![vb(1, 32)], DispatchKind::Draw, vec![3, 1000, 0, 0]), None).is_ok());
    }

    #[test]
    fn diff_mode_tolerates_undecodable_records_beside_one_survivor() {
        let sample = draw_sample(vec![attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32)], DispatchKind::Draw, vec![3, 1, 0, 0]);
        let undecodable = || PipelineRecord { has_state: false, ..color_pso(&[28]) };
        let run = |records: &[PipelineRecord], mode| {
            disambiguate_graphics_state_for_mode(records, &sample, None, None, false, mode).map(|(s, _)| s.rt_formats[0])
        };
        assert_eq!(run(&[color_pso(&[28]), undecodable()], ReplayMode::Diff), Ok(28));
        assert_eq!(run(&[color_pso(&[28]), undecodable()], ReplayMode::Acceptance), Err(ExclusionReason::AmbiguousPipelineState));
        assert_eq!(
            disambiguate_graphics_state(&[color_pso(&[28]), undecodable()], &sample, None, None, false).unwrap_err(),
            ExclusionReason::AmbiguousPipelineState,
            "the legacy entry point stays acceptance-strict"
        );
        assert_eq!(
            run(&[color_pso(&[28]), color_pso(&[29]), undecodable()], ReplayMode::Diff),
            Err(ExclusionReason::AmbiguousPipelineState)
        );
        assert_eq!(run(&[undecodable()], ReplayMode::Diff), Err(ExclusionReason::NoMatchingPipelineState));
    }

    fn indirect_blob(records: &[&[u32]], stride: u32) -> Vec<u8> {
        let mut out = Vec::new();
        for r in records {
            let mut rec = vec![0u8; stride as usize];
            for (i, v) in r.iter().enumerate() {
                rec[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&rec);
        }
        out
    }

    #[test]
    fn diff_vb_element_zero_proof_draw_indirect_records_and_count_clamp() {
        let state = DecodedGraphicsState { input_layout: vec![element("POSITION", 6, 0, 0, 0, 0)], ..default_graphics_state() };
        let vs = [semantic("POSITION", 0, 0, 0)];
        let sample = |stride: u32, max: u32, has_count: u32| {
            draw_sample(vec![vb(0, 12)], DispatchKind::DrawIndirect, vec![0, stride, max, has_count, 0])
        };
        let run = |s: &v1::PipelineInputSample, args: &[u8], count: Option<&[u8]>, mode| {
            verify_vb_stride_proof_for_mode(&state, &vs, s, None, Some(args), count, mode)
        };
        let one = indirect_blob(&[&[1, 1, 0, 0]], 16);
        assert_eq!(run(&sample(16, 1, 0), &one, None, ReplayMode::Diff), Ok(()));
        assert!(run(&sample(16, 1, 0), &one, None, ReplayMode::Acceptance).is_err(), "acceptance never proves indirect draws");
        assert!(verify_vb_stride_proof(&state, &vs, &sample(16, 1, 0), None).is_err());
        assert!(run(&sample(16, 1, 0), &indirect_blob(&[&[3, 1, 0, 0]], 16), None, ReplayMode::Diff).is_err(), "multi-vertex record");
        assert!(run(&sample(16, 1, 0), &indirect_blob(&[&[1, 1, 2, 0]], 16), None, ReplayMode::Diff).is_err(), "first_vertex != 0");
        assert_eq!(run(&sample(16, 1, 0), &indirect_blob(&[&[0, 1, 9, 0]], 16), None, ReplayMode::Diff), Ok(()), "empty record");
        assert!(run(&sample(12, 1, 0), &indirect_blob(&[&[1, 1, 0]], 12), None, ReplayMode::Diff).is_err(), "stride below record");
        assert!(run(&sample(16, 2, 0), &one, None, ReplayMode::Diff).is_err(), "args blob shorter than max_count records");

        let two = indirect_blob(&[&[1, 1, 0, 0], &[3, 1, 0, 0]], 16);
        let count = |n: u32| n.to_le_bytes();
        assert!(run(&sample(16, 2, 0), &two, None, ReplayMode::Diff).is_err(), "no count buffer runs both records");
        assert_eq!(run(&sample(16, 2, 1), &two, Some(&count(1)[..]), ReplayMode::Diff), Ok(()), "count clamps to the element-zero record");
        assert_eq!(run(&sample(16, 2, 1), &two, Some(&count(0)[..]), ReplayMode::Diff), Ok(()), "zero count draws nothing");
        assert!(run(&sample(16, 2, 1), &two, Some(&count(2)[..]), ReplayMode::Diff).is_err());
        assert!(run(&sample(16, 2, 1), &two, Some(&count(99)[..]), ReplayMode::Diff).is_err(), "count clamps to max_count, not past it");
        assert!(run(&sample(16, 2, 1), &two, None, ReplayMode::Diff).is_err(), "missing count data");
        assert!(run(&sample(16, 2, 1), &two, Some(&[1u8, 0, 0][..]), ReplayMode::Diff).is_err(), "short count data");
        assert_eq!(indirect_effective_count(2, true, Some(&count(99)[..])), Some(2));
        assert_eq!(indirect_effective_count(7, false, None), Some(7));
    }

    #[test]
    fn diff_vb_element_zero_proof_draw_indexed_indirect_records() {
        let state = DecodedGraphicsState { input_layout: vec![element("POSITION", 6, 0, 0, 0, 0)], ..default_graphics_state() };
        let vs = [semantic("POSITION", 0, 0, 0)];
        let data = u16_indices(&[5, 5, 5, 9]);
        let base_minus5 = (-5i32) as u32;
        let sample = |max: u32, has_count: u32| {
            draw_sample(vec![vb(0, 12), ib(DXGI_R16_UINT)], DispatchKind::DrawIndexedIndirect, vec![1, 20, max, has_count, 0])
        };
        let run = |s: &v1::PipelineInputSample, args: &[u8], count: Option<&[u8]>, mode| {
            verify_vb_stride_proof_for_mode(&state, &vs, s, Some(&data), Some(args), count, mode)
        };
        let good: &[u32] = &[3, 1, 0, base_minus5, 0];
        let reads_nine: &[u32] = &[4, 1, 0, base_minus5, 0];
        assert_eq!(run(&sample(1, 0), &indirect_blob(&[good], 20), None, ReplayMode::Diff), Ok(()));
        assert!(run(&sample(1, 0), &indirect_blob(&[good], 20), None, ReplayMode::Acceptance).is_err());
        assert!(run(&sample(1, 0), &indirect_blob(&[reads_nine], 20), None, ReplayMode::Diff).is_err(), "index 9 fetches element 4");
        assert!(run(&sample(1, 0), &indirect_blob(&[&[3, 1, 0, 0, 0]], 20), None, ReplayMode::Diff).is_err(), "base_vertex 0");
        let mut short_stride = sample(1, 0);
        short_stride.dispatch_args[1] = 16;
        assert!(run(&short_stride, &indirect_blob(&[good], 20), None, ReplayMode::Diff).is_err(), "stride below 20");
        let no_ib = draw_sample(vec![vb(0, 12)], DispatchKind::DrawIndexedIndirect, vec![1, 20, 1, 0, 0]);
        assert!(run(&no_ib, &indirect_blob(&[good], 20), None, ReplayMode::Diff).is_err(), "no index buffer");

        let both = indirect_blob(&[good, reads_nine], 20);
        assert!(run(&sample(2, 0), &both, None, ReplayMode::Diff).is_err());
        assert_eq!(run(&sample(2, 1), &both, Some(&1u32.to_le_bytes()[..]), ReplayMode::Diff), Ok(()));
        assert_eq!(run(&sample(2, 1), &both, Some(&0u32.to_le_bytes()[..]), ReplayMode::Diff), Ok(()));
        assert!(run(&sample(2, 1), &both, Some(&2u32.to_le_bytes()[..]), ReplayMode::Diff).is_err());
    }

    #[test]
    fn diff_vb_indirect_per_instance_attrs_use_each_record() {
        let state = DecodedGraphicsState { input_layout: vec![element("INST", 2, 1, 16, 1, 4)], ..default_graphics_state() };
        let vs = [semantic("INST", 0, 0, 0)];
        let s = draw_sample(vec![vb(1, 32)], DispatchKind::DrawIndirect, vec![0, 16, 1, 0, 0]);
        let run = |rec: &[u32]| verify_vb_stride_proof_for_mode(&state, &vs, &s, None, Some(&indirect_blob(&[rec], 16)), None, ReplayMode::Diff);
        assert_eq!(run(&[100, 4, 9, 0]), Ok(()), "per-instance ignores the vertex range");
        assert!(run(&[100, 5, 9, 0]).is_err());
        assert!(run(&[100, 1, 0, 1]).is_err(), "first_instance != 0");
    }

    #[test]
    fn vb_presence_is_a_candidate_filter_when_vs_inputs_are_known() {
        let mut pso = color_pso(&[28]);
        pso.input_layout = Some(vec![element("POSITION", 6, 2, 0, 0, 0)]);
        let rt = attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32);
        let missing_vb = draw_sample(vec![rt.clone()], DispatchKind::Draw, vec![1, 1, 0, 0]);
        let vs = [semantic("POSITION", 0, 0, 0)];
        assert!(disambiguate_graphics_state(std::slice::from_ref(&pso), &missing_vb, None, None, false).is_ok());
        assert_eq!(
            disambiguate_graphics_state(std::slice::from_ref(&pso), &missing_vb, Some(&vs), None, false).unwrap_err(),
            ExclusionReason::NoMatchingPipelineState
        );
        let with_vb = draw_sample(vec![rt, vb(2, 12)], DispatchKind::Draw, vec![1, 1, 0, 0]);
        assert!(disambiguate_graphics_state(&[pso], &with_vb, Some(&vs), None, false).is_ok());
    }

    #[test]
    fn match_input_layout_resolves_append_aligned_offsets() {
        let layout = vec![
            element("POSITION", 6, 0, APPEND_ALIGNED_ELEMENT, 0, 0),
            element("NORMAL", 6, 0, APPEND_ALIGNED_ELEMENT, 0, 0),
            element("UV", 16, 0, APPEND_ALIGNED_ELEMENT, 0, 0),
        ];
        let out = match_input_layout(&layout, &[semantic("uv", 0, 0, 1), semantic("POSITION", 0, 0, 0)]);
        assert_eq!(out.len(), 2);
        assert_eq!((out[0].semantic_name.as_str(), out[0].aligned_byte_offset), ("POSITION", 0));
        assert_eq!((out[1].semantic_name.as_str(), out[1].aligned_byte_offset), ("UV", 24));
        assert_eq!(match_input_layout(&layout, &[semantic("NOPE", 0, 0, 0)]).len(), 3, "no match keeps every element");
    }

    #[test]
    fn rect_list_gs_only_for_non_mesh_vertex_rect_lists() {
        for topo in [D3D_XBOX_TOPOLOGY_RECT_LIST, D3D_TOPOLOGY_RECT_LIST] {
            assert!(rect_list_gs_eligible(StageCombo::VertexPixel, topo), "topo {topo}");
            assert!(rect_list_gs_eligible(StageCombo::VertexOnly, topo), "topo {topo}");
            assert!(!rect_list_gs_eligible(StageCombo::MeshPixel, topo), "topo {topo}");
            assert!(!rect_list_gs_eligible(StageCombo::Compute, topo), "topo {topo}");
        }
        assert!(!rect_list_gs_eligible(StageCombo::VertexPixel, 4));
    }

    fn with_depth_state(ds_payload: Vec<u8>, depth_format: u32, extra: Vec<(u32, Vec<u8>)>) -> PipelineRecord {
        let mut r = color_pso(&[28]);
        r.raw_subobjects.push((SUBOBJECT_DEPTH_STENCIL, ds_payload));
        r.raw_subobjects.push((SUBOBJECT_DEPTH_FORMAT, u32_payload(depth_format)));
        r.raw_subobjects.extend(extra);
        r
    }

    fn resolve(records: &[PipelineRecord], sample: &v1::PipelineInputSample, mode: ReplayMode) -> Result<DecodedGraphicsState, ExclusionReason> {
        disambiguate_graphics_state_for_mode(records, sample, None, None, false, mode).map(|(state, _)| state)
    }

    #[test]
    fn diff_rtv_and_dsv_view_formats_pin_the_pipeline_record() {
        let psos = [color_pso(&[28]), color_pso(&[29])];
        let args = vec![3, 1, 0, 0];
        let mut rt = attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32);
        let legacy = draw_sample(vec![rt.clone()], DispatchKind::Draw, args.clone());
        assert_eq!(resolve(&psos, &legacy, ReplayMode::Diff), Err(ExclusionReason::AmbiguousPipelineState), "legacy view 0");
        for view in [28, 29] {
            rt.view_dxgi_format = view;
            let sample = draw_sample(vec![rt.clone()], DispatchKind::Draw, args.clone());
            assert_eq!(resolve(&psos, &sample, ReplayMode::Diff).unwrap().rt_formats[0], view);
            assert_eq!(resolve(&psos, &sample, ReplayMode::Acceptance), Err(ExclusionReason::AmbiguousPipelineState));
        }
        rt.view_dxgi_format = 29;
        let srgb = draw_sample(vec![rt.clone()], DispatchKind::Draw, args.clone());
        assert_eq!(resolve(&[color_pso(&[28])], &srgb, ReplayMode::Diff), Err(ExclusionReason::NoMatchingPipelineState));

        let pso = with_depth_state(depth_payload(true, 2, false, 8, 1), 45, Vec::new());
        rt.view_dxgi_format = 0;
        let mut ds = attachment(BindingSourceKind::DepthTarget, 0, 44, 64, 32);
        for (view, ok) in [(0, true), (45, true), (46, false), (118, true)] {
            ds.view_dxgi_format = view;
            let sample = draw_sample(vec![rt.clone(), ds.clone()], DispatchKind::Draw, args.clone());
            assert_eq!(resolve(std::slice::from_ref(&pso), &sample, ReplayMode::Diff).is_ok(), ok, "DSV view {view}");
            assert!(resolve(std::slice::from_ref(&pso), &sample, ReplayMode::Acceptance).is_ok(), "Acceptance ignores DSV view {view}");
        }
    }

    #[test]
    fn diff_captured_stencil_ref_and_blend_constants_satisfy_dynamic_state() {
        let rt = attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32);
        let ds = attachment(BindingSourceKind::DepthTarget, 0, 45, 64, 32);
        let blend = with_depth_state(depth_payload(true, 2, false, 8, 1), 45, vec![(SUBOBJECT_BLEND, blend_payload(false, &[(true, 14, 1)]))]);
        let stencil = with_depth_state(depth_payload(true, 2, true, 3, 3), 45, Vec::new());
        let miss = |k| Err(ExclusionReason::MissingDynamicState(k));
        let mut sample = draw_sample(vec![rt, ds], DispatchKind::Draw, vec![3, 1, 0, 0]);
        let run = |r: &PipelineRecord, s: &v1::PipelineInputSample, mode| resolve(std::slice::from_ref(r), s, mode).map(|_| ());
        assert_eq!(run(&blend, &sample, ReplayMode::Diff), miss(MissingDynamicStateKind::BlendConstants));
        assert_eq!(run(&stencil, &sample, ReplayMode::Diff), miss(MissingDynamicStateKind::StencilRef));

        sample.blend_constants = vec![0.5, 0.25, 1.0, 0.0];
        assert_eq!(run(&blend, &sample, ReplayMode::Diff), Ok(()));
        assert_eq!(run(&blend, &sample, ReplayMode::Acceptance), miss(MissingDynamicStateKind::BlendConstants));
        assert_eq!(run(&stencil, &sample, ReplayMode::Diff), miss(MissingDynamicStateKind::StencilRef), "legacy stencil_ref 0 is unknown");

        sample.pso_state_hash = 0x51;
        assert_eq!(run(&stencil, &sample, ReplayMode::Diff), Ok(()), "pass state proves stencil_ref 0");
        assert_eq!(run(&stencil, &sample, ReplayMode::Acceptance), miss(MissingDynamicStateKind::StencilRef));
        sample.stencil_ref = 0x80;
        assert_eq!(
            captured_dynamic_state(&sample, ReplayMode::Diff),
            Ok(CapturedDynamicState {
                stencil_ref: Some(0x80),
                blend_constants: Some([0.5, 0.25, 1.0, 0.0]),
                depth_bounds: None,
            })
        );
        assert_eq!(captured_dynamic_state(&sample, ReplayMode::Acceptance), Ok(CapturedDynamicState::default()));

        for len in [1, 3, 5] {
            sample.blend_constants = vec![1.0; len];
            assert_eq!(run(&stencil, &sample, ReplayMode::Diff), miss(MissingDynamicStateKind::BlendConstants), "{len} floats");
            assert_eq!(run(&stencil, &sample, ReplayMode::Acceptance), miss(MissingDynamicStateKind::StencilRef));
        }
    }

    #[test]
    fn diff_vb_stride_proof_bounds_every_strided_fetch() {
        let state = DecodedGraphicsState {
            input_layout: vec![element("POSITION", 6, 0, 4, 0, 0), element("COLOR", 6, 1, 0, 1, 2)],
            ..default_graphics_state()
        };
        let vs = [semantic("POSITION", 0, 0, 0), semantic("COLOR", 0, 0, 1)];
        let sample = |kind, args: Vec<u32>, stride: u32, lens: [u64; 2], hash: u64| {
            let mut b0 = vb(0, lens[0]);
            b0.vb_stride = stride;
            let mut b1 = vb(1, lens[1]);
            b1.vb_stride = 12;
            let mut s = draw_sample(vec![b0, b1, ib(DXGI_R16_UINT)], kind, args);
            s.pso_state_hash = hash;
            s
        };
        let proof = |s: &v1::PipelineInputSample, index: Option<&[u8]>, mode| {
            verify_vb_stride_proof_for_mode(&state, &vs, s, index, None, None, mode).is_ok()
        };
        let draw = |stride, lens, hash| sample(DispatchKind::Draw, vec![3, 5, 2, 1], stride, lens, hash);
        // vertices 2..=4 end at 4*20+4+12; instances 1 + 4/2 end at 3*12+12.
        assert!(proof(&draw(20, [96, 48], 7), None, ReplayMode::Diff));
        assert!(!proof(&draw(20, [95, 48], 7), None, ReplayMode::Diff), "last vertex past the buffer");
        assert!(!proof(&draw(20, [96, 47], 7), None, ReplayMode::Diff), "last instance past the buffer");
        assert!(!proof(&draw(20, [96, 48], 7), None, ReplayMode::Acceptance), "Acceptance keeps the element-zero proof");
        assert!(!proof(&draw(20, [96, 48], 0), None, ReplayMode::Diff), "legacy samples keep the element-zero proof");
        assert!(proof(&draw(0, [16, 48], 7), None, ReplayMode::Diff), "D3D stride 0 refetches element 0");
        assert!(!proof(&draw(MAX_VERTEX_BUFFER_STRIDE + 4, [1 << 20, 48], 7), None, ReplayMode::Diff));
        assert!(proof(&sample(DispatchKind::Draw, vec![3, 0, 2, 1], 20, [4, 4], 7), None, ReplayMode::Diff), "no instances fetch nothing");

        let indices = u16_indices(&[9, 0, 7, 3]);
        let indexed = |base: i32, len| sample(DispatchKind::DrawIndexed, vec![3, 1, 1, base as u32, 0], 20, [len, 12], 7);
        assert!(proof(&indexed(2, 9 * 20 + 16), Some(&indices), ReplayMode::Diff), "index 7 + base 2");
        assert!(!proof(&indexed(2, 9 * 20 + 15), Some(&indices), ReplayMode::Diff));
        assert!(!proof(&indexed(-1, 1 << 20), Some(&indices), ReplayMode::Diff), "index 0 + base -1 is negative");
        assert!(!proof(&indexed(2, 1 << 20), None, ReplayMode::Diff), "uncaptured indices");
        assert_eq!(vertex_binding_stride(&draw(20, [96, 48], 7).bindings[0], &draw(20, [96, 48], 7), ReplayMode::Diff), 20);
        assert_eq!(vertex_binding_stride(&draw(20, [96, 48], 7).bindings[0], &draw(20, [96, 48], 7), ReplayMode::Acceptance), 0);
    }

    #[test]
    fn embedded_graphics_state_missing_required_submessage_fails_closed() {
        let sample = draw_sample(
            vec![attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32)],
            DispatchKind::Draw,
            vec![3, 1, 0, 0],
        );
        let run = |snap: &v1::GraphicsPipelineStateSnapshot| {
            decode_embedded_graphics_state_for_mode(snap, &sample, None, None, false, ReplayMode::Diff)
        };

        let mut no_blend = color_snapshot(&[28]);
        no_blend.blend = None;
        assert_eq!(run(&no_blend), Err(ExclusionReason::NoMatchingPipelineState));

        let mut no_rast = color_snapshot(&[28]);
        no_rast.rasterizer = None;
        assert_eq!(run(&no_rast), Err(ExclusionReason::NoMatchingPipelineState));

        let mut no_ds = color_snapshot(&[28]);
        no_ds.depth_stencil = None;
        assert_eq!(run(&no_ds), Err(ExclusionReason::NoMatchingPipelineState));

        let mut forced = color_snapshot(&[28]);
        forced.rasterizer.as_mut().unwrap().forced_sample_count = 4;
        assert_eq!(run(&forced), Err(ExclusionReason::NoMatchingPipelineState));

        let mut missing_stencil_face = color_snapshot(&[28]);
        let ds = missing_stencil_face.depth_stencil.as_mut().unwrap();
        ds.stencil_enable = true;
        ds.front = None;
        assert_eq!(run(&missing_stencil_face), Err(ExclusionReason::NoMatchingPipelineState));

        let mut too_many_blend = color_snapshot(&[28]);
        too_many_blend
            .blend
            .as_mut()
            .unwrap()
            .targets
            .push(v1::RenderTargetBlendSnapshot::default());
        assert_eq!(run(&too_many_blend), Err(ExclusionReason::NoMatchingPipelineState));

        let mut zero_samples = color_snapshot(&[28]);
        zero_samples.sample_count = 0;
        let (state, extent) = run(&zero_samples).unwrap();
        assert_eq!((state.sample_count, extent), (1, Some([64, 32])));

        let mut msaa = color_snapshot(&[28]);
        msaa.sample_count = 4;
        assert_eq!(run(&msaa), Err(ExclusionReason::NoMatchingPipelineState));
    }

    #[test]
    fn embedded_graphics_state_rect_list_and_legacy_modes() {
        let rt = attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32);
        let mut snap = color_snapshot(&[28]);
        snap.topology_type = D3D_TOPOLOGY_TYPE_RECT_LIST;

        let mut rect_xbox = draw_sample(vec![rt.clone()], DispatchKind::Draw, vec![3, 1, 0, 0]);
        rect_xbox.topology = D3D_XBOX_TOPOLOGY_RECT_LIST;
        for mode in [ReplayMode::Acceptance, ReplayMode::Diff] {
            let (state, extent) =
                decode_embedded_graphics_state_for_mode(&snap, &rect_xbox, None, None, false, mode).unwrap();
            assert_eq!((state.topology_type, state.captured_topology, state.primitive_restart_enable), (19, 17, false));
            assert_eq!(extent, Some([64, 32]));
        }

        let mut rect_legacy = draw_sample(vec![rt.clone()], DispatchKind::Draw, vec![3, 1, 0, 0]);
        rect_legacy.topology = D3D_TOPOLOGY_RECT_LIST;
        let (state, _) =
            decode_embedded_graphics_state_for_mode(&snap, &rect_legacy, None, None, false, ReplayMode::Diff).unwrap();
        assert_eq!((state.topology_type, state.captured_topology), (19, 19));

        let tri_sample = draw_sample(vec![rt], DispatchKind::Draw, vec![3, 1, 0, 0]);
        assert_eq!(
            decode_embedded_graphics_state_for_mode(&snap, &tri_sample, None, None, false, ReplayMode::Diff),
            Err(ExclusionReason::NoMatchingPipelineState),
            "rect-list PSO rejects triangle-list draws"
        );

        let mut rect_pso = color_pso(&[28]);
        rect_pso.raw_subobjects.push((SUBOBJECT_TOPOLOGY_TYPE, u32_payload(D3D_TOPOLOGY_TYPE_RECT_LIST)));
        assert_eq!(
            disambiguate_graphics_state_for_mode(std::slice::from_ref(&rect_pso), &rect_xbox, None, None, false, ReplayMode::Diff)
                .unwrap()
                .0
                .captured_topology,
            D3D_XBOX_TOPOLOGY_RECT_LIST
        );
        assert_eq!(
            disambiguate_graphics_state_for_mode(&[rect_pso], &rect_xbox, None, None, false, ReplayMode::Acceptance),
            Err(ExclusionReason::NoMatchingPipelineState),
            "legacy Acceptance keeps golden_manifest behavior"
        );
    }

    #[test]
    fn unbound_dsv_allows_depth_enable_when_dsv_format_is_unknown() {
        let rt = attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32);
        let sample = draw_sample(vec![rt], DispatchKind::Draw, vec![3, 1, 0, 0]);

        let mut pso_depth_on = color_pso(&[28]);
        pso_depth_on.raw_subobjects.push((SUBOBJECT_DEPTH_STENCIL, depth_payload(true, 2, false, 8, 1)));
        let (state, _) = disambiguate_graphics_state(std::slice::from_ref(&pso_depth_on), &sample, None, None, false).unwrap();
        assert_eq!(state.depth_format, 0);
        assert!(!state.depth_stencil.depth_enable);

        assert_eq!(
            disambiguate_graphics_state(std::slice::from_ref(&pso_depth_on), &sample, None, None, true).unwrap_err(),
            ExclusionReason::NoMatchingPipelineState
        );

        let mut pso_stencil_on = color_pso(&[28]);
        pso_stencil_on.raw_subobjects.push((SUBOBJECT_DEPTH_STENCIL, depth_payload(true, 2, true, 8, 1)));
        assert_eq!(
            disambiguate_graphics_state(&[pso_stencil_on], &sample, None, None, false).unwrap_err(),
            ExclusionReason::NoMatchingPipelineState
        );

        let mut pso_with_dsv_fmt = pso_depth_on;
        pso_with_dsv_fmt.raw_subobjects.push((SUBOBJECT_DEPTH_FORMAT, u32_payload(40)));
        assert_eq!(
            disambiguate_graphics_state(&[pso_with_dsv_fmt], &sample, None, None, false).unwrap_err(),
            ExclusionReason::NoMatchingPipelineState
        );
    }

    #[test]
    fn captured_depth_bounds_satisfies_dynamic_state_and_rejects_malformed() {
        let rt = attachment(BindingSourceKind::RenderTarget, 0, 28, 64, 32);
        let ds = attachment(BindingSourceKind::DepthTarget, 0, 45, 64, 32);
        let mut ds1 = depth_payload(true, 2, false, 8, 1);
        ds1.extend_from_slice(&1u32.to_le_bytes());
        let mut pso = color_pso(&[28]);
        pso.raw_subobjects.push((SUBOBJECT_DEPTH_STENCIL1, ds1));
        pso.raw_subobjects.push((SUBOBJECT_DEPTH_FORMAT, u32_payload(45)));

        let miss = Err(ExclusionReason::MissingDynamicState(MissingDynamicStateKind::DepthBounds));
        let mut sample = draw_sample(vec![rt, ds], DispatchKind::Draw, vec![3, 1, 0, 0]);
        for mode in [ReplayMode::Acceptance, ReplayMode::Diff] {
            assert_eq!(resolve(std::slice::from_ref(&pso), &sample, mode).map(|_| ()), miss);
        }

        sample.depth_bounds = vec![0.1, 0.9];
        for mode in [ReplayMode::Acceptance, ReplayMode::Diff] {
            assert_eq!(
                captured_dynamic_state(&sample, mode).unwrap().depth_bounds,
                Some((0.1, 0.9))
            );
            assert!(resolve(std::slice::from_ref(&pso), &sample, mode).is_ok());
        }

        for bad in [vec![0.1], vec![0.1, 0.5, 0.9], vec![f32::NAN, 0.9], vec![0.1, f32::INFINITY]] {
            sample.depth_bounds = bad;
            for mode in [ReplayMode::Acceptance, ReplayMode::Diff] {
                assert_eq!(captured_dynamic_state(&sample, mode).map(|_| ()), miss);
                assert_eq!(resolve(std::slice::from_ref(&pso), &sample, mode).map(|_| ()), miss);
            }
        }
    }
}
