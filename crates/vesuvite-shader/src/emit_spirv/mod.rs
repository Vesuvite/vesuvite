mod lower_io;
mod quad_mask;
pub(crate) mod spv_emit;
pub mod types;
pub mod validate;
mod wave_contract;

pub use self::lower_io::{link_stage_io, rect_list_gs_for_spirv, rect_list_gs_for_spirv_words, rect_list_gs_spirv};
pub use self::quad_mask::quad_mask_ps_under;
pub use self::types::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE,
    BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL, BDA_BUFFER_SIZE, BdaBuffer,
    GLOBAL_BUFFERS_SIZE, GLOBAL_OFF_FAULTS, GLOBAL_OFF_MEMORY, GLOBAL_OFF_POOL,
    GLOBAL_OFF_RT_COUNTS, GLOBAL_OFF_SHIFTS, GLOBAL_OFF_SINK_VA, GLOBAL_OFF_STRIDES,
    GLOBAL_OFF_TABLES, GLOBAL_OFF_ZERO_VA, GlobalBuffers, HeapImageDims, INLINE_USER_DATA_CS,
    INLINE_USER_DATA_GFX, PC_OFF_CS_UD, PC_OFF_GLOBALS_BDA, PC_OFF_PS_ROOT_BDA, PC_OFF_PS_UD,
    PC_OFF_STAGE0_ROOT_BDA, PC_OFF_STAGE0_UD, PUSH_CONSTANTS_SIZE, PushConstantsCompute,
    PushConstantsGraphics, RAW_OFFSET_CLAMP, ROOT_OFF_DESCS, ROOT_OFF_INSTANCES,
    ROOT_OFF_RTAS_SLOTS, ROOT_OFF_USER_DATA, RootIndexedView, SAMPLER_HEAP_CLAMP, SET_BINDLESS,
    SET_SAMPLERS_PS, SET_SAMPLERS_STAGE0, ScalarTy, SpirvCapabilities, SpvId,
    StageRootTableHeader, TYPED_ELEM_CLAMP,
};
pub use self::validate::{remap_dxc_spirv, validate_spirv};
pub use self::wave_contract::SubgroupPinStages;
pub use crate::v2::contracts::FloatContract;

use crate::ShaderError;
use crate::emit::{StaticSampler, UserData};
use crate::native::HwStage;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RootDescKind {
    Cbv = 0,
    Srv = 1,
    Uav = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RootBinding {
    pub kind: RootDescKind,
    pub slot: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpirvMeshInfo {
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub topology: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoSemantic {
    pub name: String,
    pub index: u32,
    pub kind: u8,
    pub comp: u8,
    pub row: u32,
    pub col: u8,
    pub cols: u8,
    pub location: u32,
    pub component: u8,
    pub per_primitive: bool,
    pub var_id: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpirvOptions {
    /// Skip optional SPIR-V passes for differential testing without changing global settings.
    pub disable_opt: bool,
    pub quad_mask: bool,
    pub subgroup_uniform_cf: bool,
    pub compute_derivative_group_quads: bool,
    pub compute_derivative_group_linear: bool,
    pub maximal_reconvergence: bool,
    pub quad_control: bool,
    pub pair_lanes: bool,
    pub dual_src_blend: bool,
    pub heap_image_dims: bool,
    pub pinnable_subgroup_stages: Option<SubgroupPinStages>,
    pub compiler: crate::CompilerProvenance,
    /// Host default subgroup width for v2; `None` makes v2 refuse rather than read a global.
    pub host_wave: Option<crate::v2::ir::Width>,
    pub native_half: bool,
    pub ftz32: bool,
    pub preserve32: bool,
    /// Stages that may pin 32-lane subgroups; `None` falls back to `pinnable_subgroup_stages` only on a Wave32 host.
    pub pin32_stages: Option<SubgroupPinStages>,
    /// Stages that may pin 64-lane subgroups; `None` falls back to `pinnable_subgroup_stages` only on a Wave64 host.
    pub pin64_stages: Option<SubgroupPinStages>,
    pub float_contract: FloatContract,
    /// What the device's own compiler was seen to do; the default was asked nothing.
    pub driver_floats: vesuvite_gpu_abi::driver_floats::DriverFloats,
    /// The host binds set-0 SSBOs under `robustBufferAccess2` with ranges capped and floored per D3.
    pub robust_ssbo_loads: bool,
    /// The device's full-subgroup and shared-memory facts; the default knows none.
    pub compute: crate::v2::contracts::ComputeLimits,
    pub zero_init_workgroup_memory: bool,
    pub host_isa_rdna2_aco: bool,
    pub float_controls_32_only: bool,
    /// [`crate::ShaderInterface::Records`]; `None`, the default, is refused.
    pub interface: Option<crate::ShaderInterface>,
    /// Count picks behind the title's view pool in the buffer of the loop reports ([`vesuvite_gpu_abi::pick_report`]).
    pub check_picks: bool,
    /// See [`crate::v2::contracts::PassValues`].
    pub pass_values: crate::v2::contracts::PassValues,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvShader {
    pub stage: HwStage,
    pub spirv: Vec<u32>,
    pub entry_point: &'static str,
    pub workgroup_size: Option<[u32; 3]>,
    pub required_subgroup_size: Option<u32>,
    pub mesh_info: Option<SpirvMeshInfo>,
    pub capabilities: SpirvCapabilities,
    pub user_data: Vec<UserData>,
    pub samplers: Vec<[u32; 4]>,
    pub static_samplers: Vec<StaticSampler>,
    pub root_bindings: Vec<RootBinding>,
    pub half_views: Vec<(u8, u32)>,
    pub half_accesses: u32,
    pub lds_meetings: [u32; 2],
    pub constant_reads: Vec<(u8, u32, u32, u32)>,
    pub input_semantics: Vec<IoSemantic>,
    pub output_semantics: Vec<IoSemantic>,
    pub prim_output_semantics: Vec<IoSemantic>,
    /// What the host pushes for this stage; set in every translated shader.
    pub push_plan: Option<vesuvite_gpu_abi::push_plan::StagePlan>,
}

impl SpirvShader {
    pub fn to_host_shader(&self) -> crate::emit::HostShader {
        crate::emit::HostShader {
            stage: self.stage,
            user_data: self.user_data.clone(),
            samplers: self.samplers.clone(),
            static_samplers: self.static_samplers.clone(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: self.half_views.clone(),
            half_accesses: self.half_accesses,
            lds_meetings: self.lds_meetings,
            constant_reads: self.constant_reads.clone(),
            slot_views: Vec::new(),
        }
    }

    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }

    pub fn spirv_bytes(&self) -> &[u8] {
        let len = self.spirv.len() * 4;
        unsafe { std::slice::from_raw_parts(self.spirv.as_ptr().cast::<u8>(), len) }
    }
}

/// The program form the translation was emitted from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormBase {
    Plain,
    WithoutEarlyOuts,
    WithoutSkips,
    WithoutSkipsDeep,
    Widened,
    UnifiedEarlyOuts,
}

/// Whether a wave64 compute program runs as two proven-local wave32 halves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalWaves {
    Off,
    Proven,
}

/// The form that produced a [`SpirvShader`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpirvForm {
    pub base: FormBase,
    pub local: LocalWaves,
    pub lane_pairs: bool,
    pub wave_wide: bool,
    pub console_branches: bool,
    pub stall_guard_off: bool,
}

/// How a pixel program's killed lanes were translated.
#[derive(Debug, PartialEq, Eq)]
pub enum PsQuads {
    NotPixel,
    Live,
    FellBack(ShaderError),
}

/// Whether the ray-query site substitution was translated in place of the program.
#[derive(Debug, PartialEq, Eq)]
pub enum Substitution {
    None,
    Used,
    Failed(ShaderError),
}

/// A translation with the record of which form produced it.
#[derive(Debug)]
pub struct TranslatedSpirv {
    pub shader: SpirvShader,
    pub form: SpirvForm,
    pub ps_quads: PsQuads,
    pub substitution: Substitution,
}
