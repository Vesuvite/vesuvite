use std::collections::HashMap;

use crate::desc::{DeviceCapabilities, ShaderTarget};
use crate::format::DxgiFormat;
use crate::interface::ShaderInterface;
use crate::records_layout::RecordsLayout;
use crate::pipeline::{
    BlendDesc, ComputePipelineDesc, GraphicsPipelineDesc, InputElement, RasterizerDesc,
    RenderTargetBlendDesc, ShaderBytecode, ShaderStage,
};
use crate::view::StaticSamplerDesc;

const SPIRV_MAGIC: u32 = 0x0723_0203;

#[cfg(test)]
#[path = "identity_interface_tests.rs"]
mod interface_tests;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct IdentityCaps {
    pub eds3_polygon_mode: bool,
    pub eds3_depth_clip: bool,
    pub conservative_tier: u32,
    pub dual_src_attachments: u32,
    pub depth_bounds: bool,
}

impl IdentityCaps {
    pub fn of(c: &DeviceCapabilities) -> Self {
        Self {
            eds3_polygon_mode: c.eds3_polygon_mode,
            eds3_depth_clip: c.eds3_depth_clip,
            conservative_tier: c.conservative_raster_tier,
            dual_src_attachments: c.dual_src_attachments,
            depth_bounds: c.depth_bounds,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct StageId(pub [u8; 16]);

impl StageId {
    pub fn from_parts(
        target: ShaderTarget,
        stage: ShaderStage,
        bytes: &[u8],
        required_subgroup_size: Option<u32>,
    ) -> Self {
        let mut w = DigestWriter::new();
        w.write_raw(b"vesuvite-stage-v1");
        w.write_u8(shader_target_tag(target));
        w.write_u8(shader_stage_tag(stage));
        w.write_raw(b"main");
        w.write_bytes(bytes);
        w.write_option(required_subgroup_size.filter(|&s| s > 0).as_ref(), |w, &s| {
            w.write_u32(s);
        });
        let full = w.finish();
        let mut id = [0u8; 16];
        id.copy_from_slice(&full[..16]);
        Self(id)
    }

    pub fn of(bc: &ShaderBytecode) -> Self {
        bc.content()
    }
}

fn shader_target_tag(target: ShaderTarget) -> u8 {
    match target {
        ShaderTarget::Dxil => 0,
        ShaderTarget::Spirv => 1,
    }
}

fn shader_stage_tag(stage: ShaderStage) -> u8 {
    match stage {
        ShaderStage::Vertex => 0,
        ShaderStage::Pixel => 1,
        ShaderStage::Geometry => 2,
        ShaderStage::Compute => 3,
        ShaderStage::Mesh => 4,
        ShaderStage::Amplification => 5,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct SamplerSetId(pub [u8; 16]);

impl SamplerSetId {
    pub fn of(samplers: &[StaticSamplerDesc]) -> Self {
        let mut w = DigestWriter::new();
        w.write_raw(b"vesuvite-samplers-v1");
        w.write_slice(samplers, |w, s| {
            for word in [
                s.filter,
                s.address_u,
                s.address_v,
                s.address_w,
                s.mip_lod_bias.to_bits(),
                s.max_anisotropy,
                s.comparison_func,
                s.border_color,
                s.min_lod.to_bits(),
                s.max_lod.to_bits(),
                s.shader_register,
                s.register_space,
                s.shader_visibility,
            ] {
                w.write_u32(word);
            }
        });
        let full = w.finish();
        let mut id = [0u8; 16];
        id.copy_from_slice(&full[..16]);
        Self(id)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum Fill {
    Dynamic = 0,
    Line = 1,
    Solid = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum DepthClip {
    Dynamic = 0,
    On = 1,
    Off = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RasterId {
    pub fill: Fill,
    pub depth_clip: DepthClip,
    pub conservative: bool,
}

impl RasterId {
    pub fn of(r: &RasterizerDesc, caps: &IdentityCaps) -> Self {
        let fill = if caps.eds3_polygon_mode {
            Fill::Dynamic
        } else if r.fill_mode == 2 {
            Fill::Line
        } else {
            Fill::Solid
        };
        let depth_clip = if caps.eds3_depth_clip {
            DepthClip::Dynamic
        } else if r.depth_clip_enable != 0 {
            DepthClip::On
        } else {
            DepthClip::Off
        };
        let conservative = r.conservative_raster != 0 && caps.conservative_tier > 0;
        Self {
            fill,
            depth_clip,
            conservative,
        }
    }
}

pub fn normalize_sample_mask(sample_mask: u32, samples: u32) -> u32 {
    let mask_bits = if samples >= 32 {
        u32::MAX
    } else {
        (1u32 << samples) - 1
    };
    sample_mask & mask_bits
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MsId {
    pub samples: u32,
    pub mask: u32,
    pub alpha_to_coverage: bool,
}

impl MsId {
    pub fn of(desc: &GraphicsPipelineDesc) -> Self {
        let samples = desc.sample_desc.count.max(1);
        Self {
            samples,
            mask: normalize_sample_mask(desc.sample_mask, samples),
            alpha_to_coverage: desc.blend.alpha_to_coverage_enable != 0,
        }
    }
}

pub fn blend_factor_is_dual_src(factor: u32) -> bool {
    (16..=19).contains(&factor)
}

pub fn rt_blend_uses_dual_src(rt: &RenderTargetBlendDesc) -> bool {
    rt.blend_enable != 0
        && (blend_factor_is_dual_src(rt.src_blend)
            || blend_factor_is_dual_src(rt.dest_blend)
            || blend_factor_is_dual_src(rt.src_blend_alpha)
            || blend_factor_is_dual_src(rt.dest_blend_alpha))
}

pub fn blend_uses_dual_src(blend: &BlendDesc, num_rts: u32) -> bool {
    num_rts > 0 && rt_blend_uses_dual_src(&blend.render_target[0])
}

pub fn effective_num_rts(blend: &BlendDesc, num_rts: u32, caps: &IdentityCaps) -> u32 {
    let n = num_rts.min(8);
    let limit = caps.dual_src_attachments.min(1);
    if limit > 0 && blend_uses_dual_src(blend, n) {
        n.min(limit)
    } else {
        n
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct RtBlendId {
    pub enable: bool,
    pub src: u32,
    pub dst: u32,
    pub op: u32,
    pub src_a: u32,
    pub dst_a: u32,
    pub op_a: u32,
    pub write_mask: u8,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BlendId {
    pub rts: [RtBlendId; 8],
    pub count: u32,
    pub dual_source: bool,
    pub logic_op: Option<u32>,
}

impl BlendId {
    pub fn of(blend: &BlendDesc, num_render_targets: u32, caps: &IdentityCaps) -> Self {
        let limit = caps.dual_src_attachments.min(1);
        let count = effective_num_rts(blend, num_render_targets, caps);
        let dual_source = limit > 0 && blend_uses_dual_src(blend, count);
        let mut rts = [RtBlendId::default(); 8];
        for i in 0..count as usize {
            let src = if blend.independent_blend_enable != 0 {
                &blend.render_target[i]
            } else {
                &blend.render_target[0]
            };
            let dual_ok = (i as u32) < limit;
            let allow_blend = src.blend_enable != 0 && (dual_ok || !rt_blend_uses_dual_src(src));
            let write_mask = src.render_target_write_mask & 0xF;
            rts[i] = if allow_blend {
                RtBlendId {
                    enable: true,
                    src: src.src_blend,
                    dst: src.dest_blend,
                    op: src.blend_op,
                    src_a: src.src_blend_alpha,
                    dst_a: src.dest_blend_alpha,
                    op_a: src.blend_op_alpha,
                    write_mask,
                }
            } else {
                RtBlendId {
                    write_mask,
                    ..RtBlendId::default()
                }
            };
        }
        let logic_op = (count > 0 && blend.render_target[0].logic_op_enable != 0)
            .then_some(blend.render_target[0].logic_op);
        Self {
            rts,
            count,
            dual_source,
            logic_op,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct InputElementId {
    pub location: u32,
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    pub per_instance: bool,
    pub step_rate: u32,
}

fn dxgi_format_bytes(fmt: DxgiFormat) -> u32 {
    match fmt.0 {
        1..=4 => 16,
        5..=8 => 12,
        9..=22 => 8,
        23..=47 => 4,
        48..=59 => 2,
        60..=65 => 1,
        67..=69 => 4,
        85..=86 => 2,
        87..=93 => 4,
        115 => 2,
        116..=117 => 4,
        189 => 4,
        190 => 1,
        191 => 4,
        _ => 4,
    }
}

pub fn normalize_input_layout(elements: &[InputElement]) -> Vec<InputElementId> {
    let mut running_offsets: HashMap<u32, u32> = HashMap::new();
    let mut out = Vec::with_capacity(elements.len());
    for (idx, elem) in elements.iter().enumerate() {
        if elem.format == DxgiFormat::UNKNOWN {
            continue;
        }
        let fmt_bytes = dxgi_format_bytes(elem.format);
        let offset = if elem.aligned_byte_offset == u32::MAX {
            *running_offsets.get(&elem.input_slot).unwrap_or(&0)
        } else {
            elem.aligned_byte_offset
        };
        running_offsets.insert(elem.input_slot, offset.saturating_add(fmt_bytes));
        let per_instance = elem.input_slot_class == 1;
        let step_rate = if per_instance {
            elem.instance_data_step_rate
        } else {
            0
        };
        out.push(InputElementId {
            location: idx as u32,
            format: elem.format.0,
            slot: elem.input_slot,
            offset,
            per_instance,
            step_rate,
        });
    }
    out
}

pub fn is_depth_dxgi(fmt: DxgiFormat) -> bool {
    matches!(fmt.0, 19..=22 | 40 | 44..=47 | 55 | 118..=120 | 191)
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct BakedState {
    pub depth_bias_enabled: bool,
    pub input: Vec<InputElementId>,
    pub strip_cut: u32,
    pub topology: u32,
    pub sample_quality: u32,
    pub quad_mask: Option<u8>,
}

impl BakedState {
    pub fn of(desc: &GraphicsPipelineDesc) -> Self {
        let r = &desc.rasterizer;
        Self {
            depth_bias_enabled: r.depth_bias != 0 || r.slope_scaled_depth_bias != 0.0,
            input: normalize_input_layout(&desc.input_layout),
            strip_cut: desc.strip_cut as u32,
            topology: desc.topology_type as u32,
            sample_quality: desc.sample_desc.quality,
            quad_mask: desc.quad_mask,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PreRastId {
    pub stage0: StageId,
    pub is_mesh: bool,
    pub gs: Option<StageId>,
    pub raster: RasterId,
    pub samplers: SamplerSetId,
    pub interface: Option<ShaderInterface>,
}

impl PreRastId {
    pub fn of(d: &GraphicsPipelineDesc, c: &IdentityCaps) -> Self {
        let is_mesh = d.ms.is_some();
        let stage0 = if is_mesh { d.ms.as_ref() } else { d.vs.as_ref() }
            .map(StageId::of)
            .unwrap_or_default();
        Self {
            stage0,
            is_mesh,
            gs: d.gs.as_ref().map(StageId::of),
            raster: RasterId::of(&d.rasterizer, c),
            samplers: SamplerSetId::of(&d.stage0_schema.static_samplers),
            interface: d.stage0_schema.interface,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FragId {
    pub ps: Option<StageId>,
    pub ms: Option<MsId>,
    pub samplers: SamplerSetId,
    pub interface: Option<ShaderInterface>,
}

impl FragId {
    pub fn of(d: &GraphicsPipelineDesc) -> Self {
        let ps = d.ps.as_ref().map(StageId::of);
        let ms = d
            .ps
            .as_ref()
            .is_some_and(|s| spirv_requires_sample_shading(s.bytes()))
            .then(|| MsId::of(d));
        Self {
            ps,
            ms,
            samplers: SamplerSetId::of(&d.ps_schema.static_samplers),
            interface: d.ps_schema.interface,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FragOutId {
    pub color: [DxgiFormat; 8],
    pub dsv: DxgiFormat,
    pub blend: BlendId,
    pub ms: MsId,
}

impl FragOutId {
    pub fn of(d: &GraphicsPipelineDesc, c: &IdentityCaps) -> Self {
        let blend = BlendId::of(&d.blend, d.rt_formats.num_render_targets, c);
        let mut color = [DxgiFormat::UNKNOWN; 8];
        let n = blend.count as usize;
        color[..n].copy_from_slice(&d.rt_formats.rt_formats[..n]);
        let dsv = if is_depth_dxgi(d.dsv_format) {
            d.dsv_format
        } else {
            DxgiFormat::UNKNOWN
        };
        Self {
            color,
            dsv,
            blend,
            ms: MsId::of(d),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ComputeId {
    pub cs: StageId,
    pub samplers: SamplerSetId,
    pub interface: Option<ShaderInterface>,
}

impl ComputeId {
    pub fn of(d: &ComputePipelineDesc) -> Self {
        Self {
            cs: StageId::of(&d.cs),
            samplers: SamplerSetId::of(&d.schema.static_samplers),
            interface: d.schema.interface,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct GraphicsId {
    pub pre: PreRastId,
    pub frag: FragId,
    pub out: FragOutId,
    pub baked: BakedState,
}

impl GraphicsId {
    pub fn of(d: &GraphicsPipelineDesc, c: &IdentityCaps) -> Self {
        Self {
            pre: PreRastId::of(d, c),
            frag: FragId::of(d),
            out: FragOutId::of(d, c),
            baked: BakedState::of(d),
        }
    }
}

fn spirv_word(bytes: &[u8], i: usize) -> Option<u32> {
    let b = bytes.get(i * 4..i * 4 + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

pub fn spirv_requires_sample_shading(bytes: &[u8]) -> bool {
    const OP_CAPABILITY: u32 = 17;
    const OP_FUNCTION: u32 = 54;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const CAP_SAMPLE_RATE_SHADING: u32 = 35;
    const DECORATION_BUILTIN: u32 = 11;
    const DECORATION_SAMPLE: u32 = 17;
    const BUILTIN_SAMPLE_ID: u32 = 40;
    const BUILTIN_SAMPLE_POSITION: u32 = 41;
    if bytes.len() < 20 || (bytes.len() & 3) != 0 || spirv_word(bytes, 0) != Some(SPIRV_MAGIC) {
        return false;
    }
    let total = bytes.len() / 4;
    let is_sample_builtin =
        |w: Option<u32>| matches!(w, Some(BUILTIN_SAMPLE_ID | BUILTIN_SAMPLE_POSITION));
    let mut i = 5;
    while i < total {
        let Some(head) = spirv_word(bytes, i) else {
            return false;
        };
        let op = head & 0xFFFF;
        let wc = (head >> 16) as usize;
        if op == OP_FUNCTION || wc == 0 || i + wc > total {
            return false;
        }
        let w = |k: usize| spirv_word(bytes, i + k);
        let hit = match op {
            OP_CAPABILITY => wc >= 2 && w(1) == Some(CAP_SAMPLE_RATE_SHADING),
            OP_DECORATE => {
                (wc >= 3 && w(2) == Some(DECORATION_SAMPLE))
                    || (wc >= 4 && w(2) == Some(DECORATION_BUILTIN) && is_sample_builtin(w(3)))
            }
            OP_MEMBER_DECORATE => {
                (wc >= 4 && w(3) == Some(DECORATION_SAMPLE))
                    || (wc >= 5 && w(3) == Some(DECORATION_BUILTIN) && is_sample_builtin(w(4)))
            }
            _ => false,
        };
        if hit {
            return true;
        }
        i += wc;
    }
    false
}

fn spirv_literal_eq(bytes: &[u8], start: usize, end: usize, target: &[u8]) -> bool {
    let mut idx = 0usize;
    for w_idx in start..end {
        let Some(w) = spirv_word(bytes, w_idx) else {
            return false;
        };
        for b in w.to_le_bytes() {
            if b == 0 {
                return idx == target.len();
            }
            if idx >= target.len() || b != target[idx] {
                return false;
            }
            idx += 1;
        }
    }
    false
}

fn resolve_spirv_u32_consts(bytes: &[u8], total: usize, ids: [u32; 3]) -> Option<[u32; 3]> {
    const OP_CONSTANT: u32 = 43;
    const OP_FUNCTION: u32 = 54;
    let [x_id, y_id, z_id] = ids;
    let (mut x, mut y, mut z) = (None, None, None);
    let mut i = 5;
    while i < total {
        let head = spirv_word(bytes, i)?;
        let op = head & 0xFFFF;
        let wc = (head >> 16) as usize;
        if op == OP_FUNCTION {
            break;
        }
        if wc == 0 || i + wc > total {
            return None;
        }
        if op == OP_CONSTANT && wc == 4 {
            let id = spirv_word(bytes, i + 2)?;
            let val = spirv_word(bytes, i + 3)?;
            if id == x_id {
                x = Some(val);
            }
            if id == y_id {
                y = Some(val);
            }
            if id == z_id {
                z = Some(val);
            }
            if x.is_some() && y.is_some() && z.is_some() {
                break;
            }
        }
        i += wc;
    }
    Some([x?, y?, z?])
}

pub fn spirv_workgroup_size(bytes: &[u8], stage: ShaderStage) -> Option<[u32; 3]> {
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    const EXEC_MODEL_TASK_EXT: u32 = 5364;
    const EXEC_MODEL_MESH_EXT: u32 = 5365;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_CONSTANT_COMPOSITE: u32 = 44;
    const OP_FUNCTION: u32 = 54;
    const OP_DECORATE: u32 = 71;
    const OP_EXECUTION_MODE_ID: u32 = 331;
    const MODE_LOCAL_SIZE: u32 = 17;
    const MODE_LOCAL_SIZE_ID: u32 = 38;
    const DECORATION_BUILTIN: u32 = 11;
    const BUILTIN_WORKGROUP_SIZE: u32 = 25;

    let exec_model = match stage {
        ShaderStage::Compute => EXEC_MODEL_GL_COMPUTE,
        ShaderStage::Amplification => EXEC_MODEL_TASK_EXT,
        ShaderStage::Mesh => EXEC_MODEL_MESH_EXT,
        ShaderStage::Vertex | ShaderStage::Pixel | ShaderStage::Geometry => return None,
    };
    if bytes.len() < 20 || (bytes.len() & 3) != 0 || spirv_word(bytes, 0) != Some(SPIRV_MAGIC) {
        return None;
    }
    let total = bytes.len() / 4;
    let mut entry_id: Option<u32> = None;
    let mut wg_builtin_id: Option<u32> = None;
    let mut i = 5;
    while i < total {
        let head = spirv_word(bytes, i)?;
        let op = head & 0xFFFF;
        let wc = (head >> 16) as usize;
        if op == OP_FUNCTION {
            break;
        }
        if wc == 0 || i + wc > total {
            return None;
        }
        if op == OP_ENTRY_POINT
            && wc >= 5
            && entry_id.is_none()
            && spirv_word(bytes, i + 1) == Some(exec_model)
            && spirv_literal_eq(bytes, i + 3, i + wc, b"main")
        {
            entry_id = Some(spirv_word(bytes, i + 2)?);
        } else if op == OP_DECORATE
            && wc >= 4
            && spirv_word(bytes, i + 2) == Some(DECORATION_BUILTIN)
            && spirv_word(bytes, i + 3) == Some(BUILTIN_WORKGROUP_SIZE)
        {
            wg_builtin_id = Some(spirv_word(bytes, i + 1)?);
        }
        i += wc;
    }
    let entry_id = entry_id?;
    if let Some(wg_id) = wg_builtin_id {
        let mut comp_ids: Option<[u32; 3]> = None;
        let mut j = 5;
        while j < total {
            let head = spirv_word(bytes, j)?;
            let op = head & 0xFFFF;
            let wc = (head >> 16) as usize;
            if op == OP_FUNCTION {
                break;
            }
            if wc == 0 || j + wc > total {
                return None;
            }
            if op == OP_CONSTANT_COMPOSITE && wc == 6 && spirv_word(bytes, j + 2) == Some(wg_id) {
                comp_ids = Some([
                    spirv_word(bytes, j + 3)?,
                    spirv_word(bytes, j + 4)?,
                    spirv_word(bytes, j + 5)?,
                ]);
                break;
            }
            j += wc;
        }
        return resolve_spirv_u32_consts(bytes, total, comp_ids?);
    }
    let mut local_size: Option<[u32; 3]> = None;
    let mut local_size_ids: Option<[u32; 3]> = None;
    let mut j = 5;
    while j < total {
        let head = spirv_word(bytes, j)?;
        let op = head & 0xFFFF;
        let wc = (head >> 16) as usize;
        if op == OP_FUNCTION {
            break;
        }
        if wc == 0 || j + wc > total {
            return None;
        }
        if op == OP_EXECUTION_MODE
            && wc >= 6
            && spirv_word(bytes, j + 1) == Some(entry_id)
            && spirv_word(bytes, j + 2) == Some(MODE_LOCAL_SIZE)
        {
            local_size = Some([
                spirv_word(bytes, j + 3)?,
                spirv_word(bytes, j + 4)?,
                spirv_word(bytes, j + 5)?,
            ]);
        } else if op == OP_EXECUTION_MODE_ID
            && wc >= 6
            && spirv_word(bytes, j + 1) == Some(entry_id)
            && spirv_word(bytes, j + 2) == Some(MODE_LOCAL_SIZE_ID)
        {
            local_size_ids = Some([
                spirv_word(bytes, j + 3)?,
                spirv_word(bytes, j + 4)?,
                spirv_word(bytes, j + 5)?,
            ]);
        }
        j += wc;
    }
    if let Some(ids) = local_size_ids {
        return resolve_spirv_u32_consts(bytes, total, ids);
    }
    local_size
}

pub fn full_subgroups(bc: &ShaderBytecode) -> bool {
    bc.required_subgroup_size()
        .filter(|&s| s > 0)
        .is_some_and(|s| {
            spirv_workgroup_size(bc.bytes(), bc.stage())
                .is_some_and(|[lx, _, _]| lx > 0 && lx % s == 0)
        })
}

pub struct DigestWriter {
    hasher: blake3::Hasher,
    /// What the layouts of records pipelines are made of.
    layout: &'static RecordsLayout,
}

impl Default for DigestWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl DigestWriter {
    pub fn new() -> Self {
        Self {
            hasher: blake3::Hasher::new(),
            layout: &RecordsLayout::OURS,
        }
    }

    pub fn write_raw(&mut self, bytes: &[u8]) {
        self.hasher.update(bytes);
    }

    pub fn write_u8(&mut self, v: u8) {
        self.hasher.update(&[v]);
    }

    pub fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    pub fn write_u16(&mut self, v: u16) {
        self.hasher.update(&v.to_le_bytes());
    }

    pub fn write_u32(&mut self, v: u32) {
        self.hasher.update(&v.to_le_bytes());
    }

    pub fn write_i32(&mut self, v: i32) {
        self.hasher.update(&v.to_le_bytes());
    }

    pub fn write_u64(&mut self, v: u64) {
        self.hasher.update(&v.to_le_bytes());
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        self.write_raw(bytes);
    }

    pub fn write_option<T>(&mut self, opt: Option<&T>, f: impl FnOnce(&mut Self, &T)) {
        match opt {
            Some(v) => {
                self.write_u8(1);
                f(self, v);
            }
            None => self.write_u8(0),
        }
    }

    pub fn write_slice<T>(&mut self, items: &[T], mut f: impl FnMut(&mut Self, &T)) {
        self.write_u64(items.len() as u64);
        for item in items {
            f(self, item);
        }
    }

    pub fn finish(self) -> [u8; 32] {
        *self.hasher.finalize().as_bytes()
    }
}

pub trait IdentityDigest {
    const DOMAIN: &'static str;
    fn write(&self, w: &mut DigestWriter);
    /// How its set 0 is bound; `None` where it binds nothing or names none.
    fn interface(&self) -> Option<ShaderInterface>;
}

pub fn digest<T: IdentityDigest>(id: &T, mode: CacheModeSet) -> [u8; 32] {
    let mut w = DigestWriter { layout: mode.records_layout(), ..DigestWriter::new() };
    w.write_raw(T::DOMAIN.as_bytes());
    let mode = id.interface().map_or(mode.with_plain_records(false), |interface| mode.under(interface));
    w.write_u16(mode.bits());
    id.write(&mut w);
    w.finish()
}

/// What a driver binary holds of the records interface beside its code.
fn write_interface(w: &mut DigestWriter, interface: Option<ShaderInterface>) {
    if let Some(ShaderInterface::Records { k_high }) = interface {
        w.write_raw(b"vesuvite-records");
        w.write_raw(&w.layout.digest(k_high));
    }
}

fn write_ms(w: &mut DigestWriter, ms: &MsId) {
    w.write_u32(ms.samples);
    w.write_u32(ms.mask);
    w.write_bool(ms.alpha_to_coverage);
}

fn write_raster(w: &mut DigestWriter, r: &RasterId) {
    w.write_u8(r.fill as u8);
    w.write_u8(r.depth_clip as u8);
    w.write_bool(r.conservative);
}

fn write_rt_blend(w: &mut DigestWriter, rt: &RtBlendId) {
    w.write_bool(rt.enable);
    w.write_u32(rt.src);
    w.write_u32(rt.dst);
    w.write_u32(rt.op);
    w.write_u32(rt.src_a);
    w.write_u32(rt.dst_a);
    w.write_u32(rt.op_a);
    w.write_u8(rt.write_mask);
}

fn write_blend(w: &mut DigestWriter, b: &BlendId) {
    for rt in &b.rts {
        write_rt_blend(w, rt);
    }
    w.write_u32(b.count);
    w.write_bool(b.dual_source);
    w.write_option(b.logic_op.as_ref(), |w, &op| w.write_u32(op));
}

fn write_input_element(w: &mut DigestWriter, e: &InputElementId) {
    w.write_u32(e.location);
    w.write_u32(e.format);
    w.write_u32(e.slot);
    w.write_u32(e.offset);
    w.write_bool(e.per_instance);
    w.write_u32(e.step_rate);
}

fn write_baked_state(w: &mut DigestWriter, b: &BakedState) {
    w.write_bool(b.depth_bias_enabled);
    w.write_slice(&b.input, write_input_element);
    w.write_u32(b.strip_cut);
    w.write_u32(b.topology);
    w.write_u32(b.sample_quality);
    w.write_option(b.quad_mask.as_ref(), |w, &m| w.write_u8(m));
}

impl IdentityDigest for PreRastId {
    const DOMAIN: &'static str = "vesuvite-id-pre-v1";

    fn interface(&self) -> Option<ShaderInterface> {
        self.interface
    }

    fn write(&self, w: &mut DigestWriter) {
        w.write_raw(&self.stage0.0);
        w.write_bool(self.is_mesh);
        w.write_option(self.gs.as_ref(), |w, s| w.write_raw(&s.0));
        write_raster(w, &self.raster);
        w.write_raw(&self.samplers.0);
        write_interface(w, self.interface);
    }
}

impl IdentityDigest for FragId {
    const DOMAIN: &'static str = "vesuvite-id-frag-v1";

    fn interface(&self) -> Option<ShaderInterface> {
        self.interface
    }

    fn write(&self, w: &mut DigestWriter) {
        w.write_option(self.ps.as_ref(), |w, s| w.write_raw(&s.0));
        w.write_option(self.ms.as_ref(), write_ms);
        w.write_raw(&self.samplers.0);
        write_interface(w, self.interface);
    }
}

impl IdentityDigest for FragOutId {
    const DOMAIN: &'static str = "vesuvite-id-out-v1";

    fn interface(&self) -> Option<ShaderInterface> {
        None
    }

    fn write(&self, w: &mut DigestWriter) {
        for f in &self.color {
            w.write_u32(f.0);
        }
        w.write_u32(self.dsv.0);
        write_blend(w, &self.blend);
        write_ms(w, &self.ms);
    }
}

impl IdentityDigest for ComputeId {
    const DOMAIN: &'static str = "vesuvite-id-compute-v1";

    fn interface(&self) -> Option<ShaderInterface> {
        self.interface
    }

    fn write(&self, w: &mut DigestWriter) {
        w.write_raw(&self.cs.0);
        w.write_raw(&self.samplers.0);
        write_interface(w, self.interface);
    }
}

impl IdentityDigest for GraphicsId {
    const DOMAIN: &'static str = "vesuvite-id-graphics-v2";

    fn interface(&self) -> Option<ShaderInterface> {
        self.pre.interface
    }

    fn write(&self, w: &mut DigestWriter) {
        self.pre.write(w);
        self.frag.write(w);
        self.out.write(w);
        write_baked_state(w, &self.baked);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum CacheModeBit {
    Maint8 = 0,
    Descbuf = 1,
    Eds3DepthClip = 2,
    Eds3PolygonMode = 3,
    Lto = 4,
    DepthBiasControl = 5,
    DepthClampZeroOne = 6,
    Rba = 7,
    Rba2 = 8,
    Ria2 = 9,
    PipelineBinary = 10,
    DriverCache = 11,
    Prba2Ssbo = 12,
}

impl CacheModeBit {
    pub const fn suffix(self) -> &'static str {
        CACHE_MODE_TABLE[self as usize].1
    }

    pub const fn pbin_bit(self) -> Option<u8> {
        CACHE_MODE_TABLE[self as usize].2
    }
}

pub const CACHE_MODE_TABLE: [(CacheModeBit, &str, Option<u8>); 13] = [
    (CacheModeBit::Maint8, "-maint8", Some(0)),
    (CacheModeBit::Descbuf, "-descbuf", Some(1)),
    (CacheModeBit::Eds3DepthClip, "-eds3dc", Some(2)),
    (CacheModeBit::Eds3PolygonMode, "-eds3pm", Some(3)),
    (CacheModeBit::Lto, "-lto", Some(4)),
    (CacheModeBit::DepthBiasControl, "-dbc", Some(5)),
    (CacheModeBit::DepthClampZeroOne, "-dczo", Some(6)),
    (CacheModeBit::Rba, "-rba", Some(7)),
    (CacheModeBit::Rba2, "-rba2", Some(8)),
    (CacheModeBit::Ria2, "-ria2", Some(9)),
    (CacheModeBit::PipelineBinary, "-pbin", None),
    (CacheModeBit::DriverCache, "-drv", None),
    (CacheModeBit::Prba2Ssbo, "-prba2ssbo", Some(10)),
];

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(u8)]
pub enum CacheTail {
    #[default]
    None = 0,
    Pbin = 1,
    Drv = 2,
}

impl CacheTail {
    pub const fn suffix(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Pbin => Some(CacheModeBit::PipelineBinary.suffix()),
            Self::Drv => Some(CacheModeBit::DriverCache.suffix()),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CacheModeSet(u16, CacheTail);

impl CacheModeSet {
    pub const MODE_BITS_MASK: u16 = (1 << 11) - 1;
    pub const EMPTY: Self = Self(0, CacheTail::None);
    /// Records pipelines bind a plain set although the device has descriptor buffers. In no key by itself: [`Self::under`] turns it into the mode of each interface.
    const PLAIN_RECORDS: u16 = 1 << 15;

    pub const fn new(bits: u16, tail: CacheTail) -> Self {
        Self(bits & Self::MODE_BITS_MASK, tail)
    }

    pub const fn from_flags(flags: [bool; 11], has_pipeline_binary: bool, in_memory_cache: bool) -> Self {
        let mut bits = 0u16;
        let mut i = 0;
        while i < 11 {
            if flags[i] {
                bits |= 1u16 << i;
            }
            i += 1;
        }
        let tail = if has_pipeline_binary {
            CacheTail::Pbin
        } else if !in_memory_cache {
            CacheTail::Drv
        } else {
            CacheTail::None
        };
        Self(bits, tail)
    }

    pub const fn with_bit(self, bit: CacheModeBit, on: bool) -> Self {
        match bit.pbin_bit() {
            Some(shift) => {
                let mask = 1u16 << shift;
                let bits = if on { self.0 | mask } else { self.0 & !mask };
                Self(bits, self.1)
            }
            None => match (bit, on) {
                (CacheModeBit::PipelineBinary, true) => Self(self.0, CacheTail::Pbin),
                (CacheModeBit::PipelineBinary, false) => {
                    if matches!(self.1, CacheTail::Pbin) {
                        Self(self.0, CacheTail::None)
                    } else {
                        self
                    }
                }
                (CacheModeBit::DriverCache, true) => Self(self.0, CacheTail::Drv),
                (CacheModeBit::DriverCache, false) => {
                    if matches!(self.1, CacheTail::Drv) {
                        Self(self.0, CacheTail::None)
                    } else {
                        self
                    }
                }
                _ => self,
            },
        }
    }

    pub const fn with_plain_records(self, on: bool) -> Self {
        Self(if on { self.0 | Self::PLAIN_RECORDS } else { self.0 & !Self::PLAIN_RECORDS }, self.1)
    }

    /// The mode a pipeline of `interface` is made and kept under.
    pub const fn under(self, interface: ShaderInterface) -> Self {
        let mode = self.with_plain_records(false);
        match interface {
            ShaderInterface::Records { .. } if self.0 & Self::PLAIN_RECORDS != 0 => mode.with_bit(CacheModeBit::Descbuf, false),
            _ => mode,
        }
    }

    /// What the pipeline layouts of records are made of under this mode, whose sets lie in descriptor buffers or are plain ones.
    pub const fn records_layout(self) -> &'static RecordsLayout {
        RecordsLayout::ours(!self.under(ShaderInterface::Records { k_high: 0 }).has(CacheModeBit::Descbuf))
    }

    pub const fn with_tail(self, tail: CacheTail) -> Self {
        Self(self.0, tail)
    }

    pub const fn has(self, bit: CacheModeBit) -> bool {
        match bit.pbin_bit() {
            Some(shift) => (self.0 & (1u16 << shift)) != 0,
            None => matches!(
                (bit, self.1),
                (CacheModeBit::PipelineBinary, CacheTail::Pbin)
                    | (CacheModeBit::DriverCache, CacheTail::Drv)
            ),
        }
    }

    pub const fn bits(&self) -> u16 {
        self.0 & Self::MODE_BITS_MASK
    }

    pub const fn tail(&self) -> CacheTail {
        self.1
    }

    pub const fn is_legacy(&self) -> bool {
        self.bits() == 0 && matches!(self.1, CacheTail::None)
    }

    pub fn cache_key(&self, uuid_hex: &str) -> String {
        let mut out = String::with_capacity(uuid_hex.len() + 64);
        out.push_str(uuid_hex);
        for &(_, suffix, pbin_bit) in &CACHE_MODE_TABLE {
            if let Some(shift) = pbin_bit
                && (self.0 & (1u16 << shift)) != 0
            {
                out.push_str(suffix);
            }
        }
        out
    }

    pub fn key(&self, uuid_hex: &str) -> String {
        let mut out = self.cache_key(uuid_hex);
        if let Some(tail) = self.1.suffix() {
            out.push_str(tail);
        }
        out
    }
}

pub fn strip_vk_cache_mode_suffixes(mut u: &str) -> &str {
    while let Some(stripped) = CACHE_MODE_TABLE
        .iter()
        .find_map(|&(_, suffix, _)| u.strip_suffix(suffix))
    {
        u = stripped;
    }
    u
}

pub fn parse_vk_cache_uuid(u: &str) -> Option<[u8; 16]> {
    let base = strip_vk_cache_mode_suffixes(u);
    if base.len() != 32 || !base.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let mut uuid = [0u8; 16];
    for (i, byte) in uuid.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&base[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(uuid)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::format::SampleDesc;
    use crate::pipeline::{DepthStencilDesc1, DepthStencilOpDesc};
    use crate::pipeline::{IndexStripCut, PrimitiveTopologyType, RtFormatArray, StageBindingSchema};

    fn spirv_stream(insts: &[&[u32]]) -> Arc<[u8]> {
        let mut words = vec![SPIRV_MAGIC, 0x0001_0600, 0, 64, 0];
        for inst in insts {
            let head = ((inst.len() as u32) << 16) | (inst[0] & 0xFFFF);
            words.push(head);
            words.extend_from_slice(&inst[1..]);
        }
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        Arc::from(bytes)
    }

    fn bc(stage: ShaderStage, bytes: Arc<[u8]>, subgroup: Option<u32>) -> ShaderBytecode {
        ShaderBytecode::new(ShaderTarget::Spirv, stage, bytes, 0x1234_5678, subgroup)
    }

    fn rt_blend(src: u32, dst: u32, src_a: u32, dst_a: u32, mask: u8) -> RenderTargetBlendDesc {
        RenderTargetBlendDesc {
            blend_enable: 1,
            logic_op_enable: 0,
            src_blend: src,
            dest_blend: dst,
            blend_op: 1,
            src_blend_alpha: src_a,
            dest_blend_alpha: dst_a,
            blend_op_alpha: 1,
            logic_op: 0,
            render_target_write_mask: mask,
        }
    }

    fn sample_gfx_desc() -> GraphicsPipelineDesc {
        let vs_bytes = spirv_stream(&[&[17, 1]]);
        let ps_bytes = spirv_stream(&[&[17, 1], &[17, 35]]);
        let mut blend = BlendDesc {
            alpha_to_coverage_enable: 1,
            independent_blend_enable: 0,
            ..Default::default()
        };
        blend.render_target[0] = rt_blend(5, 6, 2, 1, 0x1F);
        let mut rt_formats = [DxgiFormat::UNKNOWN; 8];
        rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;
        rt_formats[1] = DxgiFormat::R16G16B16A16_FLOAT;
        let sampler = StaticSamplerDesc {
            filter: 21,
            address_u: 1,
            address_v: 1,
            address_w: 3,
            mip_lod_bias: -0.5,
            max_anisotropy: 8,
            comparison_func: 1,
            border_color: 0,
            min_lod: 0.0,
            max_lod: 12.0,
            shader_register: 0,
            register_space: 0,
            shader_visibility: 5,
        };
        let mut ps_schema = StageBindingSchema::default();
        ps_schema.static_samplers.push(sampler);
        GraphicsPipelineDesc {
            vs: Some(bc(ShaderStage::Vertex, vs_bytes, None)),
            ms: None,
            ps: Some(bc(ShaderStage::Pixel, ps_bytes, Some(32))),
            gs: None,
            stage0_schema: StageBindingSchema::default(),
            ps_schema,
            blend,
            sample_mask: 0xFFFF_FFFA,
            rasterizer: RasterizerDesc {
                fill_mode: 2,
                cull_mode: 3,
                front_counter_clockwise: 1,
                depth_bias: -4,
                depth_bias_clamp: 0.01,
                slope_scaled_depth_bias: 1.5,
                depth_clip_enable: 1,
                multisample_enable: 1,
                antialiased_line_enable: 1,
                forced_sample_count: 4,
                conservative_raster: 1,
            },
            depth_stencil: DepthStencilDesc1 {
                base: crate::pipeline::DepthStencilDesc {
                    depth_enable: 1,
                    depth_write_mask: 1,
                    depth_func: 4,
                    stencil_enable: 1,
                    stencil_read_mask: 0xFF,
                    stencil_write_mask: 0x0F,
                    front_face: DepthStencilOpDesc {
                        stencil_fail_op: 1,
                        stencil_depth_fail_op: 2,
                        stencil_pass_op: 3,
                        stencil_func: 8,
                    },
                    back_face: DepthStencilOpDesc {
                        stencil_fail_op: 1,
                        stencil_depth_fail_op: 1,
                        stencil_pass_op: 1,
                        stencil_func: 8,
                    },
                },
                depth_bounds_test_enable: 1,
            },
            input_layout: vec![
                InputElement {
                    semantic_name: "POSITION".into(),
                    semantic_index: 0,
                    format: DxgiFormat::R32G32B32_FLOAT,
                    input_slot: 0,
                    aligned_byte_offset: u32::MAX,
                    input_slot_class: 0,
                    instance_data_step_rate: 7,
                },
                InputElement {
                    semantic_name: "TEXCOORD".into(),
                    semantic_index: 0,
                    format: DxgiFormat::R32G32_FLOAT,
                    input_slot: 0,
                    aligned_byte_offset: u32::MAX,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
                InputElement {
                    semantic_name: "INST".into(),
                    semantic_index: 0,
                    format: DxgiFormat::R32G32B32A32_FLOAT,
                    input_slot: 1,
                    aligned_byte_offset: 16,
                    input_slot_class: 1,
                    instance_data_step_rate: 2,
                },
            ],
            strip_cut: IndexStripCut::Ffff,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats: RtFormatArray {
                rt_formats,
                num_render_targets: 2,
            },
            dsv_format: DxgiFormat::D32_FLOAT,
            sample_desc: SampleDesc {
                count: 4,
                quality: 0,
            },
            quad_mask: Some(0x3),
            cache_key: 0xDEAD_BEEF,
        }
    }

    #[test]
    fn identity_caps_maps_device_capabilities() {
        let caps = DeviceCapabilities {
            eds3_polygon_mode: true,
            eds3_depth_clip: true,
            conservative_raster_tier: 3,
            dual_src_attachments: 1,
            depth_bounds: true,
            ..Default::default()
        };
        assert_eq!(
            IdentityCaps::of(&caps),
            IdentityCaps {
                eds3_polygon_mode: true,
                eds3_depth_clip: true,
                conservative_tier: 3,
                dual_src_attachments: 1,
                depth_bounds: true,
            }
        );
    }

    #[test]
    fn shader_bytecode_with_bytes_updates_content_and_preserves_metadata() {
        let orig_bytes = spirv_stream(&[&[17, 1]]);
        let patched_bytes = spirv_stream(&[&[17, 1], &[17, 35]]);
        let orig = ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Pixel,
            Arc::clone(&orig_bytes),
            0xABCD_EF01,
            Some(32),
        );
        assert_eq!(
            orig.content(),
            StageId::from_parts(ShaderTarget::Spirv, ShaderStage::Pixel, &orig_bytes, Some(32))
        );
        assert_eq!(StageId::of(&orig), orig.content());

        let patched = orig.with_bytes(Arc::clone(&patched_bytes));
        assert_ne!(patched.content(), orig.content());
        assert_eq!(
            patched.content(),
            StageId::from_parts(ShaderTarget::Spirv, ShaderStage::Pixel, &patched_bytes, Some(32))
        );
        assert_eq!(StageId::of(&patched), patched.content());
        assert_eq!(patched.bytes().as_ref(), patched_bytes.as_ref());
        assert_eq!(patched.title_hash(), orig.title_hash());
        assert_eq!(patched.stage(), orig.stage());
        assert_eq!(patched.target(), orig.target());
        assert_eq!(patched.required_subgroup_size(), orig.required_subgroup_size());
    }

    #[test]
    fn shader_bytecode_replace_patched_same_title_hash_has_distinct_content() {
        let unpatched = ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Compute,
            spirv_stream(&[&[17, 1], &[43, 2, 10, 999_999]]),
            0x51A4_BEEF,
            Some(32),
        );
        let replaced = ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Compute,
            spirv_stream(&[&[17, 1], &[43, 2, 10, 65_536]]),
            0x51A4_BEEF,
            Some(32),
        );
        assert_eq!(unpatched.title_hash(), replaced.title_hash());
        assert_ne!(unpatched.content(), replaced.content());
        assert_ne!(StageId::of(&unpatched), StageId::of(&replaced));
    }

    #[test]
    fn blend_normalization_rules() {
        let caps_dual = IdentityCaps {
            dual_src_attachments: 1,
            ..Default::default()
        };
        let caps_no_dual = IdentityCaps::default();

        let mut disabled = BlendDesc::default();
        disabled.render_target[0] = RenderTargetBlendDesc {
            blend_enable: 0,
            src_blend: 16,
            dest_blend: 17,
            blend_op: 3,
            src_blend_alpha: 18,
            dest_blend_alpha: 19,
            blend_op_alpha: 2,
            render_target_write_mask: 0xF5,
            ..Default::default()
        };
        let b = BlendId::of(&disabled, 2, &caps_dual);
        assert_eq!(b.count, 2);
        assert!(!b.dual_source);
        assert_eq!(
            b.rts[0],
            RtBlendId {
                write_mask: 0x5,
                ..Default::default()
            }
        );
        assert_eq!(b.rts[1], b.rts[0]);
        assert_eq!(b.rts[2], RtBlendId::default());

        let mut dual = BlendDesc::default();
        dual.render_target[0] = rt_blend(2, 17, 2, 19, 0xF);
        let b_dual = BlendId::of(&dual, 4, &caps_dual);
        assert_eq!(b_dual.count, 1);
        assert!(b_dual.dual_source);
        assert!(b_dual.rts[0].enable);
        assert_eq!(b_dual.rts[0].dst, 17);
        assert_eq!(b_dual.rts[1], RtBlendId::default());

        let b_no_dual = BlendId::of(&dual, 2, &caps_no_dual);
        assert_eq!(b_no_dual.count, 2);
        assert!(!b_no_dual.dual_source);
        assert!(!b_no_dual.rts[0].enable);
        assert_eq!(b_no_dual.rts[0].dst, 0);
        assert_eq!(b_no_dual.rts[0].write_mask, 0xF);
        assert!(!b_no_dual.rts[1].enable);
        assert_eq!(b_no_dual.rts[1].write_mask, 0xF);

        let mut indep = BlendDesc {
            independent_blend_enable: 1,
            ..Default::default()
        };
        indep.render_target[0] = rt_blend(5, 6, 2, 1, 0xF);
        indep.render_target[0].logic_op_enable = 1;
        indep.render_target[0].logic_op = 7;
        indep.render_target[1] = rt_blend(16, 17, 18, 19, 0x3);
        indep.render_target[1].logic_op_enable = 1;
        indep.render_target[1].logic_op = 9;
        let b_indep = BlendId::of(&indep, 2, &caps_dual);
        assert_eq!(b_indep.count, 2);
        assert!(!b_indep.dual_source);
        assert!(b_indep.rts[0].enable);
        assert!(!b_indep.rts[1].enable);
        assert_eq!(b_indep.rts[1].write_mask, 0x3);
        assert_eq!(b_indep.logic_op, Some(7));

        let b_zero_rts = BlendId::of(&indep, 0, &caps_dual);
        assert_eq!(b_zero_rts.count, 0);
        assert_eq!(b_zero_rts.logic_op, None);
    }

    #[test]
    fn raster_ms_frag_and_baked_normalization() {
        let mut d = sample_gfx_desc();
        let caps_static = IdentityCaps {
            eds3_polygon_mode: false,
            eds3_depth_clip: false,
            conservative_tier: 2,
            dual_src_attachments: 1,
            depth_bounds: true,
        };
        let caps_eds3 = IdentityCaps {
            eds3_polygon_mode: true,
            eds3_depth_clip: true,
            conservative_tier: 0,
            dual_src_attachments: 1,
            depth_bounds: false,
        };

        assert_eq!(
            RasterId::of(&d.rasterizer, &caps_static),
            RasterId {
                fill: Fill::Line,
                depth_clip: DepthClip::On,
                conservative: true,
            }
        );
        assert_eq!(
            RasterId::of(&d.rasterizer, &caps_eds3),
            RasterId {
                fill: Fill::Dynamic,
                depth_clip: DepthClip::Dynamic,
                conservative: false,
            }
        );

        let ms = MsId::of(&d);
        assert_eq!(
            ms,
            MsId {
                samples: 4,
                mask: 0xA,
                alpha_to_coverage: true,
            }
        );
        assert_eq!(normalize_sample_mask(0xFFFF_FFFF, 32), 0xFFFF_FFFF);

        let frag_ss = FragId::of(&d);
        assert_eq!(frag_ss.ms, Some(ms));
        d.ps = Some(bc(ShaderStage::Pixel, spirv_stream(&[&[17, 1]]), None));
        assert_eq!(FragId::of(&d).ms, None);

        let g1 = GraphicsId::of(&d, &caps_static);
        let mut d2 = d.clone();
        d2.rasterizer.forced_sample_count = 16;
        d2.rasterizer.multisample_enable = 0;
        d2.rasterizer.antialiased_line_enable = 0;
        d2.cache_key = 0;
        assert_eq!(GraphicsId::of(&d2, &caps_static), g1);

        assert!(g1.baked.depth_bias_enabled);
        assert_eq!(g1.baked.input.len(), 3);
        assert_eq!(g1.baked.input[0].offset, 0);
        assert_eq!(g1.baked.input[0].step_rate, 0);
        assert_eq!(g1.baked.input[1].offset, 12);
        assert_eq!(g1.baked.input[2].offset, 16);
        assert!(g1.baked.input[2].per_instance);
        assert_eq!(g1.baked.input[2].step_rate, 2);
    }

    #[test]
    fn dynamic_draw_state_does_not_split_graphics_id() {
        let base = sample_gfx_desc();
        for caps in [
            IdentityCaps { depth_bounds: true, ..Default::default() },
            IdentityCaps { depth_bounds: false, ..Default::default() },
        ] {
            let base_id = GraphicsId::of(&base, &caps);
            let base_digest = digest(&base_id, CacheModeSet::EMPTY);
            let same: [(&str, fn(&mut GraphicsPipelineDesc)); 8] = [
                ("cull_mode", |d| d.rasterizer.cull_mode = 2),
                ("front_ccw", |d| d.rasterizer.front_counter_clockwise = 0),
                ("depth_bias_value", |d| d.rasterizer.depth_bias = 9),
                ("depth_bias_clamp", |d| d.rasterizer.depth_bias_clamp = 0.5),
                ("slope_bias_value", |d| d.rasterizer.slope_scaled_depth_bias = -2.0),
                ("depth_test", |d| {
                    d.depth_stencil.base.depth_enable = 0;
                    d.depth_stencil.base.depth_write_mask = 0;
                    d.depth_stencil.base.depth_func = 2;
                }),
                ("stencil", |d| {
                    d.depth_stencil.base.stencil_enable = 0;
                    d.depth_stencil.base.stencil_read_mask = 0x0F;
                    d.depth_stencil.base.stencil_write_mask = 0xF0;
                    d.depth_stencil.base.front_face.stencil_func = 3;
                    d.depth_stencil.base.back_face.stencil_pass_op = 4;
                }),
                ("depth_bounds", |d| d.depth_stencil.depth_bounds_test_enable = 0),
            ];
            for (name, mutate) in same {
                let mut d = base.clone();
                mutate(&mut d);
                let id = GraphicsId::of(&d, &caps);
                assert_eq!(id, base_id, "{name} must not split GraphicsId under {caps:?}");
                assert_eq!(digest(&id, CacheModeSet::EMPTY), base_digest, "{name} digest");
            }

            let distinct: [(&str, fn(&mut GraphicsPipelineDesc)); 8] = [
                ("depth_bias_enabled", |d| {
                    d.rasterizer.depth_bias = 0;
                    d.rasterizer.slope_scaled_depth_bias = 0.0;
                }),
                ("input_layout", |d| d.input_layout[0].aligned_byte_offset = 4),
                ("strip_cut", |d| d.strip_cut = IndexStripCut::Disabled),
                ("topology_type", |d| d.topology_type = PrimitiveTopologyType::Line),
                ("quad_mask", |d| d.quad_mask = Some(0xC)),
                ("blend", |d| d.blend.render_target[0].dest_blend = 9),
                ("rt_formats", |d| d.rt_formats.rt_formats[0] = DxgiFormat::R16G16B16A16_FLOAT),
                ("sample_quality", |d| d.sample_desc.quality = 1),
            ];
            for (name, mutate) in distinct {
                let mut d = base.clone();
                mutate(&mut d);
                let id = GraphicsId::of(&d, &caps);
                assert_ne!(id, base_id, "{name} must split GraphicsId under {caps:?}");
                assert_ne!(digest(&id, CacheModeSet::EMPTY), base_digest, "{name} digest");
            }
        }
    }

    #[test]
    fn full_subgroups_matches_compute_and_mesh_workgroup_size() {
        const OP_ENTRY_POINT: u32 = 15;
        const OP_EXECUTION_MODE: u32 = 16;
        const OP_CONSTANT: u32 = 43;
        const OP_CONSTANT_COMPOSITE: u32 = 44;
        const OP_DECORATE: u32 = 71;
        const OP_EXECUTION_MODE_ID: u32 = 331;
        const EXEC_MODEL_GL_COMPUTE: u32 = 5;
        const EXEC_MODEL_TASK_EXT: u32 = 5364;
        const EXEC_MODEL_MESH_EXT: u32 = 5365;
        const MODE_LOCAL_SIZE: u32 = 17;
        const MODE_LOCAL_SIZE_ID: u32 = 38;
        const DECORATION_BUILTIN: u32 = 11;
        const BUILTIN_WORKGROUP_SIZE: u32 = 25;
        let main_w0 = u32::from_le_bytes(*b"main");

        let cs_bytes = spirv_stream(&[
            &[OP_ENTRY_POINT, EXEC_MODEL_GL_COMPUTE, 1, main_w0, 0],
            &[OP_EXECUTION_MODE, 1, MODE_LOCAL_SIZE, 64, 1, 1],
        ]);
        let ms_bytes = spirv_stream(&[
            &[OP_ENTRY_POINT, EXEC_MODEL_MESH_EXT, 1, main_w0, 0],
            &[OP_EXECUTION_MODE, 1, MODE_LOCAL_SIZE, 64, 1, 1],
        ]);
        let task_id_bytes = spirv_stream(&[
            &[OP_ENTRY_POINT, EXEC_MODEL_TASK_EXT, 1, main_w0, 0],
            &[OP_EXECUTION_MODE_ID, 1, MODE_LOCAL_SIZE_ID, 10, 11, 12],
            &[OP_CONSTANT, 2, 10, 32],
            &[OP_CONSTANT, 2, 11, 2],
            &[OP_CONSTANT, 2, 12, 1],
        ]);
        let builtin_wg_bytes = spirv_stream(&[
            &[OP_ENTRY_POINT, EXEC_MODEL_GL_COMPUTE, 1, main_w0, 0],
            &[OP_DECORATE, 20, DECORATION_BUILTIN, BUILTIN_WORKGROUP_SIZE],
            &[OP_CONSTANT, 2, 10, 96],
            &[OP_CONSTANT, 2, 11, 1],
            &[OP_CONSTANT, 2, 12, 1],
            &[OP_CONSTANT_COMPOSITE, 3, 20, 10, 11, 12],
        ]);

        assert_eq!(spirv_workgroup_size(&task_id_bytes, ShaderStage::Amplification), Some([32, 2, 1]));
        assert_eq!(spirv_workgroup_size(&builtin_wg_bytes, ShaderStage::Compute), Some([96, 1, 1]));
        assert!(full_subgroups(&bc(ShaderStage::Compute, cs_bytes.clone(), Some(32))));
        assert!(full_subgroups(&bc(ShaderStage::Mesh, ms_bytes, Some(32))));
        assert!(full_subgroups(&bc(ShaderStage::Amplification, task_id_bytes, Some(32))));
        assert!(full_subgroups(&bc(ShaderStage::Compute, builtin_wg_bytes, Some(32))));
        assert!(full_subgroups(&bc(ShaderStage::Compute, cs_bytes.clone(), Some(64))));
        assert!(!full_subgroups(&bc(ShaderStage::Compute, cs_bytes.clone(), Some(48))));
        assert!(!full_subgroups(&bc(ShaderStage::Compute, cs_bytes.clone(), Some(0))));
        assert!(!full_subgroups(&bc(ShaderStage::Compute, cs_bytes.clone(), None)));
        assert!(!full_subgroups(&bc(ShaderStage::Pixel, cs_bytes, Some(32))));
    }

    #[test]
    fn sample_shading_detection_covers_capability_and_decorations() {
        const OP_CAPABILITY: u32 = 17;
        const OP_DECORATE: u32 = 71;
        const OP_MEMBER_DECORATE: u32 = 72;
        assert!(!spirv_requires_sample_shading(&[]));
        assert!(!spirv_requires_sample_shading(&spirv_stream(&[&[OP_CAPABILITY, 1]])));
        assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_CAPABILITY, 35]])));
        assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_DECORATE, 5, 17]])));
        assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_DECORATE, 5, 11, 40]])));
        assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_DECORATE, 5, 11, 41]])));
        assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_MEMBER_DECORATE, 5, 0, 17]])));
        assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_MEMBER_DECORATE, 5, 0, 11, 40]])));
    }

    #[test]
    fn cache_mode_set_exhaustive_bits_and_keys() {
        let uuid = [0x01u8, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10];
        let hex = "0123456789abcdeffedcba9876543210";
        let suffixes = [
            "-maint8", "-descbuf", "-eds3dc", "-eds3pm", "-lto", "-dbc", "-dczo", "-rba", "-rba2",
            "-ria2", "-prba2ssbo",
        ];

        for mask in 0u16..(1 << 11) {
            let mut flags = [false; 11];
            let mut expected_base = String::from(hex);
            for (bit, flag) in flags.iter_mut().enumerate() {
                let on = (mask & (1 << bit)) != 0;
                *flag = on;
                if on {
                    expected_base.push_str(suffixes[bit]);
                }
            }

            let m_none = CacheModeSet::from_flags(flags, false, true);
            let m_drv = CacheModeSet::from_flags(flags, false, false);
            let m_pbin_a = CacheModeSet::from_flags(flags, true, true);
            let m_pbin_b = CacheModeSet::from_flags(flags, true, false);
            assert_eq!(m_pbin_a, m_pbin_b);

            assert_eq!(m_none.bits(), mask);
            assert_eq!(m_drv.bits(), mask);
            assert_eq!(m_pbin_a.bits(), mask);
            assert_eq!(m_none.cache_key(hex), expected_base);
            assert_eq!(m_none.key(hex), expected_base);
            assert_eq!(m_drv.key(hex), format!("{expected_base}-drv"));
            assert_eq!(m_pbin_a.key(hex), format!("{expected_base}-pbin"));

            assert_eq!(parse_vk_cache_uuid(&m_none.key(hex)), Some(uuid));
            assert_eq!(parse_vk_cache_uuid(&m_drv.key(hex)), Some(uuid));
            assert_eq!(parse_vk_cache_uuid(&m_pbin_a.key(hex)), Some(uuid));
        }

        for &(_, s1, _) in &CACHE_MODE_TABLE {
            assert_eq!(strip_vk_cache_mode_suffixes(&format!("{hex}{s1}")), hex);
            assert_eq!(parse_vk_cache_uuid(&format!("{hex}{s1}")), Some(uuid));
            for &(_, s2, _) in &CACHE_MODE_TABLE {
                let stacked = format!("{hex}{s1}{s2}");
                assert_eq!(strip_vk_cache_mode_suffixes(&stacked), hex);
                assert_eq!(parse_vk_cache_uuid(&stacked), Some(uuid));
            }
        }
        assert_eq!(parse_vk_cache_uuid(&format!("{hex}-unknown")), None);
        assert_eq!(parse_vk_cache_uuid(&hex.to_ascii_uppercase()), None);
    }

    #[test]
    fn prba2ssbo_bit_is_distinct_from_device_wide_robustness() {
        let hex = "0123456789abcdeffedcba9876543210";
        let d3 = CacheModeSet::EMPTY.with_bit(CacheModeBit::Prba2Ssbo, true);
        assert_eq!(CacheModeBit::Prba2Ssbo.suffix(), "-prba2ssbo");
        assert_eq!(CacheModeBit::Prba2Ssbo.pbin_bit(), Some(10));
        assert_eq!(CACHE_MODE_TABLE[CacheModeBit::Prba2Ssbo as usize].0, CacheModeBit::Prba2Ssbo);
        assert_eq!(d3.bits(), 1 << 10);
        assert!(d3.has(CacheModeBit::Prba2Ssbo));
        for other in [CacheModeBit::Rba, CacheModeBit::Rba2, CacheModeBit::Ria2] {
            let wide = CacheModeSet::EMPTY.with_bit(other, true);
            assert!(!d3.has(other) && !wide.has(CacheModeBit::Prba2Ssbo));
            assert_ne!(d3.bits(), wide.bits());
            assert_ne!(d3.key(hex), wide.key(hex));
        }
        for (i, &(bit, s, pb)) in CACHE_MODE_TABLE.iter().enumerate() {
            assert_eq!(bit as usize, i);
            for &(other, t, opb) in &CACHE_MODE_TABLE {
                if bit != other {
                    assert!(!s.ends_with(t), "{s} ends with {t}");
                    assert!(pb.is_none() || pb != opb, "{s}/{t} share a pbin bit");
                }
            }
            assert!(!s[1..].contains('-'), "{s} has an inner dash");
        }
        let all = CacheModeSet::new(CacheModeSet::MODE_BITS_MASK, CacheTail::Drv);
        assert_eq!(all.bits(), (1 << 11) - 1);
        let key = all.key(hex);
        assert!(key.ends_with("-rba-rba2-ria2-prba2ssbo-drv"), "{key}");
        assert_eq!(strip_vk_cache_mode_suffixes(&key), hex);
        let pbin = d3.with_bit(CacheModeBit::PipelineBinary, true);
        assert_eq!(pbin.key(hex), format!("{hex}-prba2ssbo-pbin"));
        assert_eq!(d3.with_bit(CacheModeBit::Prba2Ssbo, false), CacheModeSet::EMPTY);
        assert_ne!(digest(&FragId::of(&sample_gfx_desc()), d3), digest(&FragId::of(&sample_gfx_desc()), CacheModeSet::EMPTY));
        assert_eq!(CacheModeSet::new(1 << 11, CacheTail::None).bits(), 0);
    }

    #[test]
    fn golden_digests() {
        let caps = IdentityCaps {
            eds3_polygon_mode: false,
            eds3_depth_clip: true,
            conservative_tier: 2,
            dual_src_attachments: 1,
            depth_bounds: true,
        };
        let mode = CacheModeSet::new(0b00_0001_1011, CacheTail::Pbin);
        let gfx_desc = sample_gfx_desc();
        let cs_desc = ComputePipelineDesc {
            cs: bc(ShaderStage::Compute, spirv_stream(&[&[17, 1]]), Some(32)),
            schema: gfx_desc.ps_schema.clone(),
            cache_key: 0,
        };

        let pre = PreRastId::of(&gfx_desc, &caps);
        let frag = FragId::of(&gfx_desc);
        let out = FragOutId::of(&gfx_desc, &caps);
        let comp = ComputeId::of(&cs_desc);
        let gfx = GraphicsId::of(&gfx_desc, &caps);

        let d_pre = digest(&pre, mode);
        let d_frag = digest(&frag, mode);
        let d_out = digest(&out, mode);
        let d_comp = digest(&comp, mode);
        let d_gfx = digest(&gfx, mode);

        assert_eq!(
            d_pre,
            [
                0x63, 0x82, 0x0b, 0xe6, 0xe3, 0x52, 0x0c, 0x1a, 0x67, 0x30, 0x75, 0x96, 0x51,
                0x57, 0x78, 0x38, 0x0b, 0x11, 0x47, 0xa4, 0xde, 0x1d, 0x72, 0x6f, 0x8d, 0x2b,
                0x01, 0xb1, 0xeb, 0xb2, 0xd0, 0x32,
            ]
        );
        assert_eq!(
            d_frag,
            [
                0x89, 0xd6, 0x29, 0x78, 0x5a, 0x2d, 0xf7, 0x98, 0xdd, 0xb6, 0xfe, 0x2e, 0x93,
                0x16, 0x0c, 0x2a, 0xba, 0xb3, 0x4e, 0x92, 0x5a, 0xde, 0x6d, 0xa2, 0x39, 0x24,
                0x56, 0x1b, 0xc4, 0x02, 0x67, 0xd3,
            ]
        );
        assert_eq!(
            d_out,
            [
                0x09, 0x4d, 0x8e, 0x5d, 0x64, 0x88, 0xe8, 0x5c, 0xcf, 0xd9, 0x96, 0x63, 0xf7,
                0xb6, 0xd5, 0x59, 0xc7, 0xea, 0x85, 0xcc, 0x1b, 0xab, 0x12, 0x30, 0x24, 0x5a,
                0x1d, 0x34, 0x8a, 0xf4, 0x16, 0x99,
            ]
        );
        assert_eq!(
            d_comp,
            [
                0x8e, 0xa6, 0x65, 0x96, 0xeb, 0xa5, 0x4e, 0x6a, 0x51, 0x54, 0x92, 0x03, 0xd9,
                0x0d, 0x80, 0xd3, 0x3b, 0x80, 0x71, 0x64, 0xb7, 0xba, 0x85, 0x31, 0xf2, 0x67,
                0x0c, 0xc1, 0x7d, 0x99, 0xea, 0xb0,
            ]
        );
        assert_eq!(
            d_gfx,
            [
                0x3b, 0xd3, 0x66, 0xa2, 0xfc, 0xcf, 0x09, 0xc7, 0x71, 0x4e, 0xe2, 0x87, 0x32,
                0xe2, 0x22, 0x7d, 0xf5, 0x60, 0x8a, 0xa7, 0x4f, 0x40, 0x85, 0xe3, 0xba, 0x29,
                0xc1, 0xef, 0xbd, 0x55, 0xd0, 0xfd,
            ]
        );
        assert_ne!(digest(&pre, CacheModeSet::EMPTY), d_pre);
        assert_eq!(digest(&pre, mode.with_tail(CacheTail::Drv)), d_pre);
    }
}
