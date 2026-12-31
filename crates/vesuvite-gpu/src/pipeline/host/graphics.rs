#[allow(unused_imports)]
use super::*;
use std::ffi::CStr;

#[derive(Clone)]
pub(crate) struct GraphicsState {
    pub(crate) blend: vesuvite_gpu_abi::BlendDesc,
    pub(crate) sample_mask: u32,
    pub(crate) rasterizer: vesuvite_gpu_abi::RasterizerDesc,
    pub(super) depth: vesuvite_gpu_abi::DepthStencilDesc,
    pub(super) depth_bounds: bool,
    pub(super) inputs: Vec<vesuvite_gpu_abi::InputElement>,
    pub(super) strip_cut: vesuvite_gpu_abi::IndexStripCut,
    pub(crate) topology: u32,
    pub(crate) targets: vesuvite_gpu_abi::RtFormatArray,
    pub(crate) depth_format: vesuvite_gpu_abi::DxgiFormat,
    pub(crate) samples: vesuvite_gpu_abi::SampleDesc,
}

impl GraphicsState {
    pub(crate) fn depth_stencil(&self) -> &vesuvite_gpu_abi::DepthStencilDesc {
        &self.depth
    }
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = vesuvite_gpu_abi::RenderTargetBlendDesc {
            src_blend: 2,
            dest_blend: 1,
            blend_op: 1,
            src_blend_alpha: 2,
            dest_blend_alpha: 1,
            blend_op_alpha: 1,
            logic_op: 4,
            render_target_write_mask: 0xf,
            ..Default::default()
        };
        let keep = vesuvite_gpu_abi::DepthStencilOpDesc {
            stencil_fail_op: 1,
            stencil_depth_fail_op: 1,
            stencil_pass_op: 1,
            stencil_func: 8,
        };
        GraphicsState {
            blend: vesuvite_gpu_abi::BlendDesc {
                render_target: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: vesuvite_gpu_abi::RasterizerDesc {
                fill_mode: 3,
                cull_mode: 3,
                depth_clip_enable: 1,
                ..Default::default()
            },
            depth: vesuvite_gpu_abi::DepthStencilDesc {
                depth_enable: 1,
                depth_write_mask: 1,
                depth_func: 2,
                stencil_read_mask: 0xff,
                stencil_write_mask: 0xff,
                front_face: keep,
                back_face: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            strip_cut: vesuvite_gpu_abi::IndexStripCut::Disabled,
            topology: 0,
            targets: vesuvite_gpu_abi::RtFormatArray::default(),
            depth_format: vesuvite_gpu_abi::DxgiFormat(0),
            samples: vesuvite_gpu_abi::SampleDesc { count: 1, quality: 0 },
        }
    }
}

pub(super) fn integer_format_raw(f: u32) -> bool {
    matches!(f, 3 | 4 | 7 | 8 | 12 | 14 | 17 | 18 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 50 | 52 | 57 | 59 | 62 | 64)
}

pub(super) fn dxgi_input_format_bytes(fmt: vesuvite_gpu_abi::DxgiFormat) -> u32 {
    match fmt.0 {
        1..=4 => 16,
        5..=8 => 12,
        9..=22 => 8,
        23..=47 | 67..=69 | 87..=93 | 116..=117 | 189 | 191 => 4,
        48..=59 | 85..=86 | 115 => 2,
        60..=65 | 190 => 1,
        _ => 4,
    }
}

fn is_system_semantic(name: &str) -> bool {
    name.get(..3).is_some_and(|prefix| prefix.eq_ignore_ascii_case("SV_"))
}

pub(super) fn match_input_layout(
    inputs: &[vesuvite_gpu_abi::InputElement],
    semantics: &[vesuvite_shader::emit_spirv::IoSemantic],
) -> Result<Vec<vesuvite_gpu_abi::InputElement>, String> {
    if semantics.is_empty() {
        return Ok(inputs.to_vec());
    }
    let required: Vec<&vesuvite_shader::emit_spirv::IoSemantic> = semantics
        .iter()
        .filter(|s| !s.per_primitive && !is_system_semantic(&s.name))
        .collect();
    if required.is_empty() {
        return Ok(Vec::new());
    }
    if inputs.is_empty() {
        let first = required[0];
        return Err(format!(
            "vertex shader requires semantic {}{} at location {} but input layout is empty",
            first.name, first.index, first.location
        ));
    }
    let mut running = std::collections::HashMap::<u32, u32>::new();
    let resolved: Vec<vesuvite_gpu_abi::InputElement> = inputs
        .iter()
        .map(|e| {
            let offset = if e.aligned_byte_offset == u32::MAX {
                *running.get(&e.input_slot).unwrap_or(&0)
            } else {
                e.aligned_byte_offset
            };
            running.insert(e.input_slot, offset.saturating_add(dxgi_input_format_bytes(e.format)));
            let mut copy = e.clone();
            copy.aligned_byte_offset = offset;
            copy
        })
        .collect();
    let max_loc = required.iter().map(|s| s.location).max().expect("checked non-empty");
    let mut out = vec![vesuvite_gpu_abi::InputElement::default(); (max_loc as usize) + 1];
    for sem in &required {
        let loc = sem.location as usize;
        let Some(elem) = resolved
            .iter()
            .find(|e| e.semantic_name.eq_ignore_ascii_case(&sem.name) && e.semantic_index == sem.index)
        else {
            return Err(format!(
                "vertex shader semantic {}{} (location {}) has no matching input layout element",
                sem.name, sem.index, sem.location
            ));
        };
        if elem.format == vesuvite_gpu_abi::DxgiFormat::UNKNOWN {
            return Err(format!(
                "vertex shader semantic {}{} (location {}) matched an UNKNOWN format input element",
                sem.name, sem.index, sem.location
            ));
        }
        if out[loc].format == vesuvite_gpu_abi::DxgiFormat::UNKNOWN {
            out[loc] = elem.clone();
        }
    }
    Ok(out)
}

fn blend_factor_is_dual_src(f: u32) -> bool {
    (16..=19).contains(&f)
}

pub(crate) fn ps_uses_dual_src(
    blend: &vesuvite_gpu_abi::BlendDesc,
    targets: &vesuvite_gpu_abi::RtFormatArray,
) -> bool {
    if targets.num_render_targets == 0 || integer_format_raw(targets.rt_formats[0].0) {
        return false;
    }
    let rt0 = &blend.render_target[0];
    rt0.blend_enable != 0
        && (blend_factor_is_dual_src(rt0.src_blend)
            || blend_factor_is_dual_src(rt0.dest_blend)
            || blend_factor_is_dual_src(rt0.src_blend_alpha)
            || blend_factor_is_dual_src(rt0.dest_blend_alpha))
}

pub(super) fn host_rt_formats_abi(
    _blend: &vesuvite_gpu_abi::BlendDesc,
    targets: &vesuvite_gpu_abi::RtFormatArray,
) -> vesuvite_gpu_abi::RtFormatArray {
    *targets
}

pub(super) fn host_blend_abi(
    blend: &vesuvite_gpu_abi::BlendDesc,
    targets: &vesuvite_gpu_abi::RtFormatArray,
) -> vesuvite_gpu_abi::BlendDesc {
    let count = (targets.num_render_targets as usize).min(8);
    let per_target = blend.independent_blend_enable != 0;
    let blends = |i: usize| blend.render_target[if per_target { i } else { 0 }].blend_enable != 0;
    if !(0..count).any(|i| integer_format_raw(targets.rt_formats[i].0) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.independent_blend_enable = 1;
        host.render_target = [blend.render_target[0]; 8];
    }
    for i in 0..count {
        if integer_format_raw(targets.rt_formats[i].0) {
            host.render_target[i].blend_enable = 0;
        }
    }
    host
}

pub(super) fn blend_to_veprof_snapshot(
    blend: &vesuvite_gpu_abi::BlendDesc,
) -> vesuvite_perf_format::v1::BlendStateSnapshot {
    use vesuvite_perf_format::v1;
    v1::BlendStateSnapshot {
        alpha_to_coverage: blend.alpha_to_coverage_enable != 0,
        independent_blend: blend.independent_blend_enable != 0,
        targets: blend
            .render_target
            .iter()
            .map(|rt| v1::RenderTargetBlendSnapshot {
                blend_enable: rt.blend_enable != 0,
                logic_op_enable: rt.logic_op_enable != 0,
                src_blend: rt.src_blend,
                dst_blend: rt.dest_blend,
                blend_op: rt.blend_op,
                src_blend_alpha: rt.src_blend_alpha,
                dst_blend_alpha: rt.dest_blend_alpha,
                blend_op_alpha: rt.blend_op_alpha,
                logic_op: rt.logic_op,
                write_mask: u32::from(rt.render_target_write_mask),
            })
            .collect(),
    }
}

impl GraphicsState {
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        #[repr(C)]
        struct InputLayoutDesc {
            elements: *const vesuvite_gpu_abi::InputElementDesc,
            num_elements: u32,
        }
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<vesuvite_gpu_abi::BlendDesc>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<vesuvite_gpu_abi::RasterizerDesc>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<vesuvite_gpu_abi::DepthStencilDesc>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<vesuvite_gpu_abi::DepthStencilDesc1>().read_unaligned();
                    self.depth_bounds = d.depth_bounds_test_enable != 0;
                    self.depth = d.base;
                }
                12 => {
                    let layout = at.add(8).cast::<InputLayoutDesc>().read_unaligned();
                    if layout.elements.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(layout.elements, layout.num_elements as usize);
                    self.inputs = elements
                        .iter()
                        .map(|e| vesuvite_gpu_abi::InputElement {
                            semantic_name: CStr::from_ptr(e.semantic_name.cast()).to_string_lossy().into_owned(),
                            semantic_index: e.semantic_index,
                            format: vesuvite_gpu_abi::DxgiFormat(crate::resource::pc_format(e.format.0)),
                            input_slot: e.input_slot,
                            aligned_byte_offset: e.aligned_byte_offset,
                            input_slot_class: e.input_slot_class,
                            instance_data_step_rate: e.instance_data_step_rate,
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut = match data.cast::<u32>().read_unaligned() {
                        1 => vesuvite_gpu_abi::IndexStripCut::Ffff,
                        2 => vesuvite_gpu_abi::IndexStripCut::Ffffffff,
                        _ => vesuvite_gpu_abi::IndexStripCut::Disabled,
                    };
                }
                14 => self.topology = data.cast::<u32>().read_unaligned(),
                15 => {
                    self.targets = data.cast::<vesuvite_gpu_abi::RtFormatArray>().read_unaligned();
                    for f in &mut self.targets.rt_formats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(f.0));
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = vesuvite_gpu_abi::DxgiFormat(crate::resource::pc_format(f));
                }
                17 => self.samples = data.cast::<vesuvite_gpu_abi::SampleDesc>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .map(|e| {
                format!(
                    "{:?} {} {} {} {} {} {}",
                    e.semantic_name,
                    e.semantic_index,
                    e.format.0,
                    e.input_slot,
                    e.aligned_byte_offset,
                    e.input_slot_class,
                    e.instance_data_step_rate
                )
            })
            .collect();
        let bounds = if self.depth_bounds { " depth-bounds" } else { "" };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut as u32,
            self.topology,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    #[cfg(test)]
    pub(crate) fn conservative_raster(&self) -> bool {
        let caps = vesuvite_gpu_abi::identity::IdentityCaps {
            conservative_tier: 1,
            ..Default::default()
        };
        vesuvite_gpu_abi::identity::RasterId::of(&self.rasterizer, &caps).conservative
    }

    pub(crate) fn with_conservative_raster_flipped(&self) -> Self {
        let mut copy = self.clone();
        copy.rasterizer.conservative_raster = u32::from(copy.rasterizer.conservative_raster == 0);
        copy
    }

    #[cfg(test)]
    pub(crate) fn test_stencil(depth: vesuvite_gpu_abi::DepthStencilDesc) -> Self {
        Self { depth, ..Self::default() }
    }

    /// Whether a draw's outcome depends on the stencil, and whether it writes it.
    pub(crate) fn stencil_use(&self) -> (bool, bool) {
        const KEEP: u32 = 1;
        const ALWAYS: u32 = 8;
        let d = &self.depth;
        if d.stencil_enable == 0 {
            return (false, false);
        }
        let faces = [&d.front_face, &d.back_face];
        let tests = d.stencil_read_mask != 0 && faces.iter().any(|f| f.stencil_func != ALWAYS);
        let writes = d.stencil_write_mask != 0
            && faces.iter().any(|f| [f.stencil_fail_op, f.stencil_depth_fail_op, f.stencil_pass_op] != [KEEP; 3]);
        (tests, writes)
    }

    #[allow(dead_code)]
    pub(crate) fn to_veprof_snapshot(&self) -> vesuvite_perf_format::v1::GraphicsPipelineStateSnapshot {
        use vesuvite_perf_format::v1;
        let stencil_op = |op: &vesuvite_gpu_abi::DepthStencilOpDesc| v1::StencilOpSnapshot {
            fail_op: op.stencil_fail_op,
            depth_fail_op: op.stencil_depth_fail_op,
            pass_op: op.stencil_pass_op,
            func: op.stencil_func,
        };
        v1::GraphicsPipelineStateSnapshot {
            blend: Some(blend_to_veprof_snapshot(&self.blend)),
            sample_mask: self.sample_mask,
            rasterizer: Some(v1::RasterizerStateSnapshot {
                fill_mode: self.rasterizer.fill_mode,
                cull_mode: self.rasterizer.cull_mode,
                front_ccw: self.rasterizer.front_counter_clockwise != 0,
                depth_bias: self.rasterizer.depth_bias,
                depth_bias_clamp: self.rasterizer.depth_bias_clamp,
                slope_scaled_depth_bias: self.rasterizer.slope_scaled_depth_bias,
                depth_clip_enable: self.rasterizer.depth_clip_enable != 0,
                forced_sample_count: self.rasterizer.forced_sample_count,
                conservative_raster: self.rasterizer.conservative_raster,
            }),
            depth_stencil: Some(v1::DepthStencilStateSnapshot {
                depth_enable: self.depth.depth_enable != 0,
                depth_write_mask: self.depth.depth_write_mask,
                depth_func: self.depth.depth_func,
                stencil_enable: self.depth.stencil_enable != 0,
                stencil_read_mask: u32::from(self.depth.stencil_read_mask),
                stencil_write_mask: u32::from(self.depth.stencil_write_mask),
                front: Some(stencil_op(&self.depth.front_face)),
                back: Some(stencil_op(&self.depth.back_face)),
                depth_bounds_test_enable: self.depth_bounds,
            }),
            input_layout: self
                .inputs
                .iter()
                .map(|el| v1::InputLayoutElementSnapshot {
                    semantic_name: el.semantic_name.clone(),
                    semantic_index: el.semantic_index,
                    dxgi_format: el.format.0,
                    input_slot: el.input_slot,
                    aligned_byte_offset: el.aligned_byte_offset,
                    input_slot_class: el.input_slot_class,
                    instance_data_step_rate: el.instance_data_step_rate,
                })
                .collect(),
            index_strip_cut: self.strip_cut as u32,
            topology_type: self.topology,
            num_render_targets: self.targets.num_render_targets,
            rt_formats: self.targets.rt_formats.iter().map(|f| f.0).collect(),
            depth_format: self.depth_format.0,
            sample_count: self.samples.count,
            sample_quality: self.samples.quality,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn state_hash(&self) -> u64 {
        const PRIME: u64 = 0x0100_0000_01b3;
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |bytes: &[u8]| {
            for &b in bytes {
                h = (h ^ u64::from(b)).wrapping_mul(PRIME);
            }
        };
        let norm_f32 = |v: f32| if v == 0.0 { 0u32 } else { v.to_bits() };
        eat(&[
            u8::from(self.blend.alpha_to_coverage_enable != 0),
            u8::from(self.blend.independent_blend_enable != 0),
        ]);
        for rt in &self.blend.render_target {
            eat(&[
                u8::from(rt.blend_enable != 0),
                u8::from(rt.logic_op_enable != 0),
                rt.render_target_write_mask,
            ]);
            eat(&rt.src_blend.to_le_bytes());
            eat(&rt.dest_blend.to_le_bytes());
            eat(&rt.blend_op.to_le_bytes());
            eat(&rt.src_blend_alpha.to_le_bytes());
            eat(&rt.dest_blend_alpha.to_le_bytes());
            eat(&rt.blend_op_alpha.to_le_bytes());
            eat(&rt.logic_op.to_le_bytes());
        }
        eat(&self.sample_mask.to_le_bytes());
        eat(&self.rasterizer.fill_mode.to_le_bytes());
        eat(&self.rasterizer.cull_mode.to_le_bytes());
        eat(&[
            u8::from(self.rasterizer.front_counter_clockwise != 0),
            u8::from(self.rasterizer.depth_clip_enable != 0),
            u8::from(self.rasterizer.multisample_enable != 0),
            u8::from(self.rasterizer.antialiased_line_enable != 0),
        ]);
        eat(&self.rasterizer.depth_bias.to_le_bytes());
        eat(&norm_f32(self.rasterizer.depth_bias_clamp).to_le_bytes());
        eat(&norm_f32(self.rasterizer.slope_scaled_depth_bias).to_le_bytes());
        eat(&self.rasterizer.forced_sample_count.to_le_bytes());
        eat(&self.rasterizer.conservative_raster.to_le_bytes());
        eat(&[
            u8::from(self.depth.depth_enable != 0),
            u8::from(self.depth.stencil_enable != 0),
            self.depth.stencil_read_mask,
            self.depth.stencil_write_mask,
            u8::from(self.depth_bounds),
        ]);
        eat(&self.depth.depth_write_mask.to_le_bytes());
        eat(&self.depth.depth_func.to_le_bytes());
        for op in [&self.depth.front_face, &self.depth.back_face] {
            eat(&op.stencil_fail_op.to_le_bytes());
            eat(&op.stencil_depth_fail_op.to_le_bytes());
            eat(&op.stencil_pass_op.to_le_bytes());
            eat(&op.stencil_func.to_le_bytes());
        }
        eat(&(self.inputs.len() as u32).to_le_bytes());
        for el in &self.inputs {
            eat(&(el.semantic_name.len() as u32).to_le_bytes());
            eat(el.semantic_name.as_bytes());
            eat(&el.semantic_index.to_le_bytes());
            eat(&el.format.0.to_le_bytes());
            eat(&el.input_slot.to_le_bytes());
            eat(&el.aligned_byte_offset.to_le_bytes());
            eat(&el.input_slot_class.to_le_bytes());
            eat(&el.instance_data_step_rate.to_le_bytes());
        }
        eat(&(self.strip_cut as u32).to_le_bytes());
        eat(&self.topology.to_le_bytes());
        eat(&self.targets.num_render_targets.to_le_bytes());
        for f in &self.targets.rt_formats {
            eat(&f.0.to_le_bytes());
        }
        eat(&self.depth_format.0.to_le_bytes());
        eat(&self.samples.count.to_le_bytes());
        eat(&self.samples.quality.to_le_bytes());
        if h == 0 { 1 } else { h }
    }

    pub(crate) fn target_set(&self) -> String {
        format!("{:?} {}", self.targets, self.depth_format.0)
    }

    pub(super) fn depth1(&self, enable_bounds: bool) -> vesuvite_gpu_abi::DepthStencilDesc1 {
        vesuvite_gpu_abi::DepthStencilDesc1 {
            base: self.depth,
            depth_bounds_test_enable: i32::from(enable_bounds),
        }
    }

    pub(super) fn slots(&self) -> u32 {
        self.inputs.iter().fold(0, |m, e| m | 1 << e.input_slot.min(31))
    }

    pub(super) fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.input_slot.min(31) as usize;
                let format = e.format.0;
                let offset = if e.aligned_byte_offset == u32::MAX {
                    next[slot]
                } else {
                    e.aligned_byte_offset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                next[slot] = offset + bytes;
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.input_slot_class == 1,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod snapshot_tests {
    use super::GraphicsState;

    #[test]
    fn a_state_uses_the_stencil_only_where_it_can_matter() {
        let face = |func, pass| vesuvite_gpu_abi::DepthStencilOpDesc { stencil_fail_op: 1, stencil_depth_fail_op: 1, stencil_pass_op: pass, stencil_func: func };
        let of = |enable, read, write, func, pass| {
            GraphicsState::test_stencil(vesuvite_gpu_abi::DepthStencilDesc {
                stencil_enable: enable,
                stencil_read_mask: read,
                stencil_write_mask: write,
                front_face: face(func, pass),
                back_face: face(8, 1),
                ..Default::default()
            })
            .stencil_use()
        };
        assert_eq!(of(0, 0xff, 0xff, 3, 3), (false, false), "off, as the title's tiled lighting has it");
        assert_eq!(of(1, 0xff, 0, 3, 3), (true, false), "a test alone");
        assert_eq!(of(1, 0xff, 0xff, 8, 3), (false, true), "a write alone");
        assert_eq!(of(1, 0x20, 0x08, 6, 3), (true, true));
        assert_eq!(of(1, 0, 0xff, 3, 1), (false, false), "nothing compared, nothing written");
    }

    #[test]
    fn to_veprof_snapshot_maps_all_fields_and_state_hash_is_sensitive() {
        let mut g = GraphicsState::default();
        g.blend.alpha_to_coverage_enable = 1;
        g.blend.independent_blend_enable = 1;
        g.blend.render_target[0].blend_enable = 1;
        g.blend.render_target[0].src_blend = 5;
        g.blend.render_target[0].dest_blend = 6;
        g.blend.render_target[0].render_target_write_mask = 0x7;
        g.sample_mask = 0x0f0f_0f0f;
        g.rasterizer.fill_mode = 2;
        g.rasterizer.cull_mode = 1;
        g.rasterizer.front_counter_clockwise = 1;
        g.rasterizer.depth_bias = -3;
        g.rasterizer.depth_bias_clamp = 0.25;
        g.rasterizer.slope_scaled_depth_bias = 1.5;
        g.rasterizer.depth_clip_enable = 0;
        g.rasterizer.forced_sample_count = 4;
        g.rasterizer.conservative_raster = 1;
        g.depth.depth_enable = 1;
        g.depth.depth_write_mask = 0;
        g.depth.depth_func = 4;
        g.depth.stencil_enable = 1;
        g.depth.stencil_read_mask = 0xaa;
        g.depth.stencil_write_mask = 0x55;
        g.depth.front_face.stencil_pass_op = 3;
        g.depth.back_face.stencil_func = 5;
        g.depth_bounds = true;
        g.inputs.push(vesuvite_gpu_abi::InputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 1,
            format: vesuvite_gpu_abi::DxgiFormat(6),
            input_slot: 2,
            aligned_byte_offset: 16,
            input_slot_class: 1,
            instance_data_step_rate: 4,
        });
        g.strip_cut = vesuvite_gpu_abi::IndexStripCut::Ffffffff;
        g.topology = 3;
        g.targets.num_render_targets = 2;
        g.targets.rt_formats[0] = vesuvite_gpu_abi::DxgiFormat(28);
        g.targets.rt_formats[1] = vesuvite_gpu_abi::DxgiFormat(0);
        g.depth_format = vesuvite_gpu_abi::DxgiFormat(40);
        g.samples = vesuvite_gpu_abi::SampleDesc { count: 4, quality: 2 };

        let snap = g.to_veprof_snapshot();
        let blend = snap.blend.expect("blend");
        assert!(blend.alpha_to_coverage);
        assert!(blend.independent_blend);
        assert_eq!(blend.targets.len(), 8);
        assert!(blend.targets[0].blend_enable);
        assert_eq!(blend.targets[0].src_blend, 5);
        assert_eq!(blend.targets[0].dst_blend, 6);
        assert_eq!(blend.targets[0].write_mask, 0x7);
        assert_eq!(snap.sample_mask, 0x0f0f_0f0f);
        let rast = snap.rasterizer.expect("rasterizer");
        assert_eq!((rast.fill_mode, rast.cull_mode, rast.front_ccw), (2, 1, true));
        assert_eq!((rast.depth_bias, rast.depth_bias_clamp, rast.slope_scaled_depth_bias), (-3, 0.25, 1.5));
        assert_eq!((rast.depth_clip_enable, rast.forced_sample_count, rast.conservative_raster), (false, 4, 1));
        let ds = snap.depth_stencil.expect("depth_stencil");
        assert_eq!((ds.depth_enable, ds.depth_write_mask, ds.depth_func), (true, 0, 4));
        assert_eq!((ds.stencil_enable, ds.stencil_read_mask, ds.stencil_write_mask, ds.depth_bounds_test_enable), (true, 0xaa, 0x55, true));
        assert_eq!(ds.front.expect("front").pass_op, 3);
        assert_eq!(ds.back.expect("back").func, 5);
        assert_eq!(snap.input_layout.len(), 1);
        assert_eq!(snap.input_layout[0].semantic_name, "POSITION");
        assert_eq!(snap.input_layout[0].dxgi_format, 6);
        assert_eq!((snap.index_strip_cut, snap.topology_type, snap.num_render_targets), (2, 3, 2));
        assert_eq!(snap.rt_formats, vec![28, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!((snap.depth_format, snap.sample_count, snap.sample_quality), (40, 4, 2));

        let h1 = g.state_hash();
        assert_eq!(h1, g.state_hash());
        assert_ne!(h1, 0);
        let mut g2 = g.clone();
        g2.depth_bounds = false;
        assert_ne!(h1, g2.state_hash());
        let mut g3 = g.clone();
        g3.blend.render_target[0].render_target_write_mask = 0xf;
        assert_ne!(h1, g3.state_hash());
    }
}
