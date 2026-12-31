//! Cases put together by hand, as a capture's plan under the lists would hold them.

use std::collections::BTreeMap;

use ash::vk;
use vesuvite_gpu_abi::push_plan::{RootKind, Side, StagePlan, Wanted, What, place_roots};
use vesuvite_shader::RootType;
use vesuvite_shader::emit::UserData;
use vesuvite_perf_format::v1::BindingSourceKind;

use super::super::abi::TablePlace;
use super::super::abi::tests::{module, requirements};
use super::super::executor::tests::plan;
use super::super::types::{
    BUF_USAGE_BDA, BUF_USAGE_STORAGE, BUF_USAGE_UNIFORM_TEXEL, BufferSlice, BufferUploadPlan, ImageViewPlan, Loops, NullViewEvidence, ReplayDispatch, ReplayPlan,
    Set0SlotBinding, StageCombo, StageRole, StageWaveEvidence, TargetId, TexelViewSpec, TextureSubresourceUpload, TextureUploadPlan,
};
use super::plan::{RecordsSet, RecordsStage};

pub const HASH: u64 = 0x1234;

pub struct Case(pub ReplayPlan);

impl Case {
    pub fn new(combo: StageCombo, dispatch: ReplayDispatch) -> Self {
        let mut plan = plan(combo, dispatch, Vec::new());
        plan.target = TargetId::Rtx4090W32;
        for &role in combo.roles() {
            plan.stages.push(module(role, requirements(role, Vec::new()), Vec::new()));
        }
        Self(plan)
    }

    pub fn compute() -> Self {
        Self::new(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [1; 3] })
    }

    pub fn buffer(&mut self, title_gpu_va: u64, bytes: Vec<u8>) -> usize {
        self.0.buffers.push(BufferUploadPlan {
            key: format!("buf{}", self.0.buffers.len()),
            bytes,
            writable: false,
            usage_flags: BUF_USAGE_BDA | BUF_USAGE_STORAGE,
            title_gpu_va,
        });
        self.0.buffers.len() - 1
    }

    fn slot(&mut self, binding: Set0SlotBinding, shift: u32, stride: u32) -> u32 {
        let slot = self.0.heap_layout.first_live_slot() + self.0.set0_slots.len() as u32;
        self.0.set0_slots.push(Set0SlotBinding { slot, ..binding });
        (self.0.shifts[slot as usize], self.0.strides[slot as usize]) = (shift, stride);
        slot
    }

    pub fn at(&mut self, role: StageRole, source: BindingSourceKind, root_slot: u8, offset: u32, slot: u32) {
        self.0.guest.views.insert(TablePlace { role, source, root_slot, offset }, slot);
    }

    /// A slot of the lists that shows `len` bytes from byte `at` of a buffer; the view itself begins `shift` bytes in.
    pub fn bytes(&mut self, idx: usize, at: u64, len: u64, shift: u32, stride: u32) -> u32 {
        self.slot(Set0SlotBinding { storage_buf_idx: Some(idx), storage_buf_offset: at, storage_buf_len: len, ..Default::default() }, shift, stride)
    }

    pub fn typed(&mut self, idx: usize, format: vk::Format, stride: u32) -> u32 {
        let byte_len = self.0.buffers[idx].bytes.len() as u64;
        self.0.buffers[idx].usage_flags |= BUF_USAGE_UNIFORM_TEXEL;
        let view = TexelViewSpec { buf_idx: idx, vk_format_raw: format.as_raw(), byte_offset: 0, byte_len };
        self.slot(Set0SlotBinding { storage_buf_idx: Some(idx), storage_buf_len: byte_len, uniform_texel_view: Some(view), ..Default::default() }, 0, stride)
    }

    /// A 2D image of 32-bit floats, four to a texel.
    pub fn image(&mut self, width: u32, height: u32, texels: &[[f32; 4]]) -> u32 {
        let bytes: Vec<u8> = texels.iter().flatten().flat_map(|c| c.to_le_bytes()).collect();
        let (format, view_type) = (vk::Format::R32G32B32A32_SFLOAT.as_raw(), vk::ImageViewType::TYPE_2D.as_raw());
        let tex_idx = self.0.textures.len();
        self.0.textures.push(TextureUploadPlan {
            key: format!("tex{tex_idx}"),
            vk_format_raw: format,
            image_type_dim: vk::ImageType::TYPE_2D.as_raw() as u32,
            view_type_raw: view_type,
            base_width: width,
            base_height: height,
            base_depth: 1,
            mip_levels: 1,
            array_layers: 1,
            cube_compatible: false,
            writable_uav: false,
            sampled_twin: false,
            mutable_view_formats: Vec::new(),
            d24_unorm_to_f32: false,
            subresources: vec![TextureSubresourceUpload { mip_level: 0, array_slice: 0, width, height, depth: 1, bytes }],
        });
        self.0.image_views.push(ImageViewPlan {
            tex_idx,
            view_type_raw: view_type,
            vk_format_raw: format,
            aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
            swizzle: [0; 4],
        });
        let view = self.0.image_views.len() - 1;
        self.slot(Set0SlotBinding { sampled_tex_idx: Some(tex_idx), sampled_view_idx: Some(view), ..Default::default() }, 0, 0)
    }

    pub fn null(&mut self, role: StageRole, root_slot: u8, entry: u32) {
        self.0.guest.null_views.insert((role, root_slot, entry), NullViewEvidence::Unrecorded);
    }

    pub fn root_view(&mut self, role: StageRole, root_slot: u8, idx: usize, at: u64, shift: u32) {
        let slice = BufferSlice { buf_idx: idx, byte_offset: at, byte_len: self.0.buffers[idx].bytes.len() as u64 - at };
        self.0.guest.root_descs.insert((role, BindingSourceKind::RootSrv, u32::from(root_slot)), (slice, shift));
    }

    /// User data of a stage under the lists, all in its push data.
    pub fn user_data(&mut self, role: StageRole, words: &[(u8, RootType, u32, u32)]) {
        let stage = self.0.stages.iter_mut().find(|s| s.role == role).expect("a stage of the case");
        let mut push = Vec::new();
        for &(slot, root, dword, value) in words {
            stage.requirements.user_data.push(UserData { index: push.len() as u32, slot, root, dword });
            push.push(value);
        }
        super::super::abi::write_inline_user_data(&mut self.0.base_push_constants, role, &push);
    }
}

/// The plan of a stage whose roots are: table 0, table 1, a view at 2, two constants at 3.
pub fn stage_plan(side: Side, persistent: Option<u8>, wanted: &[(u8, u16, What)]) -> StagePlan {
    let roots = place_roots([(0, RootKind::Table), (1, RootKind::Table), (2, RootKind::View), (3, RootKind::Constants(2))]).expect("roots");
    let wanted = wanted.iter().map(|&(slot, entry, what)| Wanted { slot, entry, what }).collect();
    StagePlan::seal(side, roots, wanted, persistent, 0).expect("a plan")
}

pub fn stage(role: StageRole, plan: StagePlan, spirv_words: Vec<u32>) -> RecordsStage {
    RecordsStage { role, shader_hash: HASH, spirv_words, plan, static_samplers: Vec::new(), required_subgroup_size: None, loops: Loops::default() }
}

pub fn set(stages: Vec<RecordsStage>) -> RecordsSet {
    let stage_waves: BTreeMap<_, _> = stages.iter().map(|s| (s.role, StageWaveEvidence::FixedHardware { wave: 32 })).collect();
    RecordsSet { stages, rect_list_gs_words: None, stage_waves, first_outputs: Vec::new(), k_high: 0 }
}

/// The part of a module that loads these words of push data, and nothing else.
pub fn reads(words: &[u32]) -> Vec<u32> {
    let op = |code: u32, operands: &[u32]| [vec![(operands.len() as u32 + 1) << 16 | code], operands.to_vec()].concat();
    let (int, ptr, var, zero) = (1, 2, 3, 4);
    let mut out = vec![0x0723_0203, 0x0001_0600, 0, 1000, 0];
    out.extend(op(21, &[int, 32, 0]));
    out.extend(op(59, &[ptr, var, 9]));
    out.extend(op(43, &[int, zero, 0]));
    for (i, &word) in words.iter().enumerate() {
        let id = 10 + 2 * i as u32;
        out.extend(op(43, &[int, id, word]));
        out.extend(op(65, &[ptr, id + 1, var, zero, id]));
    }
    out
}
