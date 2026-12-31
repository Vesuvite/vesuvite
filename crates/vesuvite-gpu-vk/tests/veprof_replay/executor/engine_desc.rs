//! A recorded case as the engine takes a pipeline (`ComputePipelineDesc`, `GraphicsPipelineDesc`), and the program the engine makes of it. What a recording lacks is refused or said, never filled in silently.

use std::sync::Arc;

use vesuvite_gpu_abi::interface::ShaderInterface;
use vesuvite_gpu_abi::{
    BlendDesc, ComputePipelineDesc, DepthStencilDesc, DepthStencilDesc1, DepthStencilOpDesc, GraphicsPipelineDesc, IndexStripCut, InputElement, PipelineId, PrimitiveTopologyType, RasterizerDesc, RenderTargetBlendDesc,
    RtFormatArray, SampleDesc, ShaderBytecode, ShaderStage, ShaderTarget, StageBindingSchema, StaticSamplerDesc,
};
use vesuvite_gpu_vk::Program;
use vesuvite_gpu_vk::descriptors::SamplerSetBind;
use vesuvite_gpu_vk::pipeline::PipelineBindingInfo;

use super::engine_draw::DrawState;
use super::*;

/// What the engine's description of a draw asks for and no recording holds, with what stands in for it. None of it is part of a program's name in the store, so none can change its code.
pub const NOT_RECORDED: &str = "not in a recording, taken as 0: sample quality, multisample and line antialiasing switches, forced sample count";

fn code(stage: ShaderStage, hash: u64, words: &[u32], lanes: Option<u32>) -> ShaderBytecode {
    let bytes: Arc<[u8]> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ShaderBytecode::new(ShaderTarget::Spirv, stage, bytes, hash, lanes)
}

/// The engine's schema of a stage. What else is in it serves the lists' own bindings.
fn schema(samplers: &[StaticSampler], visibility: u32, interface: Option<ShaderInterface>) -> StageBindingSchema {
    let sampler = |(n, s): (u32, &StaticSampler)| StaticSamplerDesc {
        filter: s.filter,
        address_u: s.address[0],
        address_v: s.address[1],
        address_w: s.address[2],
        mip_lod_bias: s.mip_lod_bias,
        max_anisotropy: s.max_anisotropy,
        comparison_func: s.comparison,
        border_color: s.border,
        min_lod: s.min_lod,
        max_lod: s.max_lod,
        shader_register: n,
        register_space: 0,
        shader_visibility: visibility,
    };
    StageBindingSchema { interface, static_samplers: (0..).zip(samplers).map(sampler).collect(), ..Default::default() }
}

/// `None` for a case on lists, which the engine refuses.
fn interface(plan: &ReplayPlan) -> Option<ShaderInterface> {
    plan.records.is_some().then_some(ShaderInterface::Records { k_high: 0 })
}

/// Has the engine make a draw on lists for its store alone: under the same name as the game's it holds the same module, and its code can be compared.
pub fn store_on_lists(dev: &TargetDevice, plan: &ReplayPlan) -> Result<(), String> {
    let game = dev.game.as_ref().ok_or("the store belongs to the game's form")?;
    if plan.records.is_some() {
        return Err("a draw on records is made by the game's form itself".into());
    }
    let id = game.pipelines.create_graphics_pipeline(&graphics(plan)?).map_err(|e| format!("the engine refuses the draw on lists: {e:?}"))?;
    game.count(game.pipelines.last_pipeline_from_binary());
    game.pipelines.destroy_pipeline(id);
    Ok(())
}

fn compute(plan: &ReplayPlan) -> Result<ComputePipelineDesc, String> {
    let [stage] = &plan.stages[..] else { return Err(format!("a compute program with {} stages", plan.stages.len())) };
    Ok(ComputePipelineDesc { cs: code(ShaderStage::Compute, stage.shader_hash, &stage.spirv_words, stage.required_subgroup_size), schema: schema(&plan.static_samplers_stage0, 0, interface(plan)), cache_key: 0 })
}

fn blend(gs: &DecodedGraphicsState) -> BlendDesc {
    let b = &gs.blend;
    let target = |t: &DecodedBlendRt| RenderTargetBlendDesc {
        blend_enable: t.blend_enable.into(),
        logic_op_enable: t.logic_op_enable.into(),
        src_blend: t.src_blend,
        dest_blend: t.dst_blend,
        blend_op: t.blend_op,
        src_blend_alpha: t.src_blend_alpha,
        dest_blend_alpha: t.dst_blend_alpha,
        blend_op_alpha: t.blend_op_alpha,
        logic_op: t.logic_op,
        render_target_write_mask: t.write_mask,
    };
    BlendDesc { alpha_to_coverage_enable: b.alpha_to_coverage.into(), independent_blend_enable: b.independent_blend.into(), render_target: std::array::from_fn(|i| target(&b.targets[i])) }
}

fn depth_stencil(ds: &DecodedDepthStencilState) -> DepthStencilDesc1 {
    let op = |o: &DecodedStencilOp| DepthStencilOpDesc { stencil_fail_op: o.fail_op, stencil_depth_fail_op: o.depth_fail_op, stencil_pass_op: o.pass_op, stencil_func: o.func };
    DepthStencilDesc1 {
        base: DepthStencilDesc {
            depth_enable: ds.depth_enable.into(),
            depth_write_mask: ds.depth_write_mask,
            depth_func: ds.depth_func,
            stencil_enable: ds.stencil_enable.into(),
            stencil_read_mask: ds.stencil_read_mask,
            stencil_write_mask: ds.stencil_write_mask,
            front_face: op(&ds.front),
            back_face: op(&ds.back),
        },
        depth_bounds_test_enable: ds.depth_bounds_test_enable.into(),
    }
}

/// The engine names an attribute's location by its place in the list; an element without a format is a hole.
fn input_layout(attrs: &[ResolvedVertexAttribute]) -> Result<Vec<InputElement>, String> {
    let mut out = vec![InputElement::default(); attrs.iter().map(|a| a.location as usize + 1).max().unwrap_or(0)];
    for a in attrs {
        if a.aligned_byte_offset == u32::MAX {
            return Err(format!("the recording does not say where vertex attribute {} starts", a.location));
        }
        let element = &mut out[a.location as usize];
        if element.format != DxgiFormat::UNKNOWN {
            return Err(format!("two vertex attributes at location {}", a.location));
        }
        *element = InputElement {
            format: DxgiFormat(a.dxgi_format),
            input_slot: a.input_slot,
            aligned_byte_offset: a.aligned_byte_offset,
            input_slot_class: a.input_slot_class,
            instance_data_step_rate: a.instance_data_step_rate,
            ..Default::default()
        };
    }
    Ok(out)
}

/// The targets a draw is replayed into must have the formats its pipeline is made for.
fn targets_fit(plan: &ReplayPlan, gs: &DecodedGraphicsState) -> Result<(), String> {
    for (i, a) in plan.color_attachments.iter().enumerate() {
        let Some(a) = a else { continue };
        let wants = dxgi_to_vk_format(DxgiFormat(*gs.rt_formats.get(i).ok_or("more than 8 color targets")?), false);
        if a.slot as usize != i || a.is_depth || i >= gs.num_render_targets as usize || wants != attachment_format(a) {
            return Err(format!("color target {i} is replayed as {:?} in slot {}, the pipeline has {} targets and {wants:?} there", attachment_format(a), a.slot, gs.num_render_targets));
        }
    }
    if let Some(a) = &plan.depth_attachment {
        let wants = dxgi_to_vk_format(DxgiFormat(gs.depth_format), true);
        if !a.is_depth || wants != attachment_format(a) {
            return Err(format!("the depth target is replayed as {:?}, the pipeline wants {wants:?}", attachment_format(a)));
        }
    }
    Ok(())
}

fn graphics(plan: &ReplayPlan) -> Result<GraphicsPipelineDesc, String> {
    let gs = plan.graphics_state.as_ref().ok_or("the recording holds no graphics state")?;
    targets_fit(plan, gs)?;
    let stage = |role: StageRole, kind: ShaderStage| plan.stages.iter().find(|s| s.role == role).map(|s| code(kind, s.shader_hash, &s.spirv_words, s.required_subgroup_size));
    let (vs, ms) = (stage(StageRole::Vertex, ShaderStage::Vertex), stage(StageRole::Mesh, ShaderStage::Mesh));
    if vs.is_some() == ms.is_some() {
        return Err("a draw needs a mesh stage or a vertex stage, and not both".into());
    }
    if gs.sample_count != 1 {
        return Err(format!("{} samples a pixel are not replayed", gs.sample_count));
    }
    let r = &gs.rasterizer;
    Ok(GraphicsPipelineDesc {
        vs,
        ms,
        ps: stage(StageRole::Pixel, ShaderStage::Pixel),
        gs: plan.rect_list_gs_words.as_deref().map(|words| code(ShaderStage::Geometry, 0, words, None)),
        stage0_schema: schema(&plan.static_samplers_stage0, 1, interface(plan)),
        ps_schema: schema(&plan.static_samplers_ps, 5, interface(plan)),
        blend: blend(gs),
        sample_mask: gs.sample_mask,
        rasterizer: RasterizerDesc {
            fill_mode: r.fill_mode,
            cull_mode: r.cull_mode,
            front_counter_clockwise: r.front_ccw.into(),
            depth_bias: r.depth_bias,
            depth_bias_clamp: r.depth_bias_clamp,
            slope_scaled_depth_bias: r.slope_scaled_depth_bias,
            depth_clip_enable: r.depth_clip_enable.into(),
            conservative_raster: r.conservative_raster,
            ..Default::default()
        },
        depth_stencil: depth_stencil(&gs.depth_stencil),
        input_layout: input_layout(&gs.resolved_vertex_attrs)?,
        strip_cut: match gs.index_strip_cut {
            0 => IndexStripCut::Disabled,
            1 => IndexStripCut::Ffff,
            2 => IndexStripCut::Ffffffff,
            other => return Err(format!("index strip cut {other}")),
        },
        topology_type: match gs.topology_type {
            1 => PrimitiveTopologyType::Point,
            2 => PrimitiveTopologyType::Line,
            3 | 19 | 32 => PrimitiveTopologyType::Triangle,
            4 => PrimitiveTopologyType::Patch,
            _ => PrimitiveTopologyType::Undefined,
        },
        rt_formats: RtFormatArray { rt_formats: gs.rt_formats.map(DxgiFormat), num_render_targets: gs.num_render_targets },
        dsv_format: DxgiFormat(gs.depth_format),
        sample_desc: SampleDesc { count: gs.sample_count, quality: 0 },
        quad_mask: None,
        cache_key: 0,
    })
}

/// A program of the engine's, given back when it goes.
pub(super) struct Made<'d> {
    dev: &'d TargetDevice,
    id: PipelineId,
    pub(super) info: PipelineBindingInfo,
    /// `None` of a compute program.
    pub(super) draw: Option<DrawState>,
}

impl Drop for Made<'_> {
    fn drop(&mut self) {
        if let Some(game) = &self.dev.game {
            game.pipelines.destroy_pipeline(self.id);
        }
    }
}

/// The program of `plan` as the game has it.
pub(super) fn build<'d>(dev: &'d TargetDevice, plan: &ReplayPlan) -> Result<Box<PipelineBundle<'d>>, String> {
    dev.usable()?;
    let game = dev.game.as_ref().ok_or("the game's form needs the engine's device")?;
    if plan.records.is_none() {
        return Err("a program on lists has no place in the game's form: the game holds only a few there, and those keep the old form".into());
    }
    if !combo_dispatch_ok(plan.stage_combo, &plan.dispatch) {
        return Err(format!("{} plan cannot issue {:?}", plan.stage_combo.as_str(), plan.dispatch));
    }
    validate_stage_wave_roles(plan)?;
    let is_compute = plan.stage_combo == StageCombo::Compute;
    let said = |e: vesuvite_gpu_abi::BackendError| format!("{}: the engine refuses the {} program: {e:?}", dev.label(), plan.stage_combo.as_str());
    let (id, draw) = if is_compute {
        (game.pipelines.create_compute_pipeline(&compute(plan)?).map_err(said)?, None)
    } else {
        let (desc, state) = (graphics(plan)?, DrawState::of(dev, plan)?);
        (game.pipelines.create_graphics_pipeline(&desc).map_err(said)?, Some(state))
    };
    game.count(game.pipelines.last_pipeline_from_binary());
    let info = game.pipelines.get_pipeline(id).ok_or("the engine forgot the program it made")?;
    let made = Made { dev, id, info, draw };
    let is_object = matches!(info.pipeline, Program::Object(_));
    // Vulkan takes both from descriptor sets or both from descriptor buffers.
    if [info.set1, info.set2].into_iter().flatten().any(|s| (s == SamplerSetBind::Embedded) == game.form().plain_set) {
        return Err(format!("static samplers of the other form than the final set (plain: {})", game.form().plain_set));
    }
    if is_compute && is_object != game.form().compute_objects {
        return Err(format!("{:?}: not what the engine's form says", info.pipeline));
    }
    Ok(Box::new(PipelineBundle {
        made: Some(made),
        _scope: Scope::new(dev),
        pipeline: match info.pipeline {
            Program::Pipeline(p) => p,
            Program::Object(_) => vk::Pipeline::null(),
        },
        layout: info.layout,
        set_layouts: [vk::DescriptorSetLayout::null(); 3],
        stage0_samplers: Vec::new(),
        ps_samplers: Vec::new(),
        bind_point: info.bind_point,
        binding: Binding::Engine,
        dynamic: None,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_location_is_a_place_in_the_list_and_a_gap_is_a_hole() {
        let at = |location, offset| ResolvedVertexAttribute { location, input_slot: 3, dxgi_format: 6, aligned_byte_offset: offset, input_slot_class: 1, instance_data_step_rate: 2 };
        let list = input_layout(&[at(2, 12), at(0, 4)]).unwrap();
        assert_eq!(list.iter().map(|e| (e.format.0, e.aligned_byte_offset)).collect::<Vec<_>>(), [(6, 4), (0, 0), (6, 12)]);
        assert_eq!((list[2].input_slot, list[2].input_slot_class, list[2].instance_data_step_rate), (3, 1, 2));
        assert!(input_layout(&[at(0, u32::MAX)]).is_err() && input_layout(&[at(1, 0), at(1, 4)]).is_err());
        assert_eq!(input_layout(&[]), Ok(Vec::new()));
    }

    #[test]
    fn a_target_of_another_format_than_the_pipelines_is_refused() {
        let mut plan = super::super::super::records::hand_made::pair().records();
        assert_eq!(graphics(&plan).map(|desc| desc.rt_formats.rt_formats[0]), Ok(DxgiFormat::R32G32B32A32_FLOAT));
        for other in [0, 28] {
            plan.graphics_state.as_mut().unwrap().rt_formats[0] = other;
            assert!(graphics(&plan).err().unwrap().contains("color target 0 is replayed as R32G32B32A32_SFLOAT"));
        }
    }

    #[test]
    fn every_part_of_the_recorded_state_reaches_the_engine() {
        let op = |n| DecodedStencilOp { fail_op: n, depth_fail_op: n + 1, pass_op: n + 2, func: n + 3 };
        let ds = depth_stencil(&DecodedDepthStencilState { depth_enable: true, depth_write_mask: 1, depth_func: 7, stencil_enable: true, stencil_read_mask: 0xf, stencil_write_mask: 0xe, front: op(1), back: op(4), depth_bounds_test_enable: true });
        assert_eq!((ds.base.depth_enable, ds.base.depth_write_mask, ds.base.depth_func, ds.base.stencil_enable), (1, 1, 7, 1));
        assert_eq!((ds.base.stencil_read_mask, ds.base.stencil_write_mask, ds.depth_bounds_test_enable), (0xf, 0xe, 1));
        assert_eq!(ds.base.front_face, DepthStencilOpDesc { stencil_fail_op: 1, stencil_depth_fail_op: 2, stencil_pass_op: 3, stencil_func: 4 });
        assert_eq!(ds.base.back_face.stencil_func, 7);
        let mut gs = super::super::super::pipeline_state::default_graphics_state();
        gs.blend.independent_blend = true;
        gs.blend.targets[1] = DecodedBlendRt { blend_enable: true, logic_op_enable: false, src_blend: 2, dst_blend: 3, blend_op: 4, src_blend_alpha: 5, dst_blend_alpha: 6, blend_op_alpha: 1, logic_op: 8, write_mask: 9 };
        let b = blend(&gs);
        let want = RenderTargetBlendDesc { blend_enable: 1, logic_op_enable: 0, src_blend: 2, dest_blend: 3, blend_op: 4, src_blend_alpha: 5, dest_blend_alpha: 6, blend_op_alpha: 1, logic_op: 8, render_target_write_mask: 9 };
        assert_eq!((b.independent_blend_enable, b.render_target[1]), (1, want));
    }

    #[test]
    fn a_stage_says_records_and_its_samplers_in_order() {
        let sampler = |filter| StaticSampler { filter, address: [1, 2, 3], mip_lod_bias: 0.5, max_anisotropy: 4, comparison: 5, border: 1, min_lod: 0.0, max_lod: 9.0 };
        let s = schema(&[sampler(0), sampler(21)], 5, Some(ShaderInterface::Records { k_high: 0 }));
        assert_eq!(s.interface, Some(ShaderInterface::Records { k_high: 0 }));
        assert_eq!(s.static_samplers.iter().map(|s| (s.filter, s.shader_register, s.address_w, s.shader_visibility)).collect::<Vec<_>>(), [(0, 0, 3, 5), (21, 1, 3, 5)]);
    }
}
