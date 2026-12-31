use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::Instant;

use ash::vk;
#[cfg(test)]
use ash::vk::Handle as _;
use vesuvite_gpu_abi::identity::{
    BlendId, CacheModeBit, CacheModeSet, ComputeId, DepthClip, Fill, FragId, FragOutId, GraphicsId, IdentityCaps, InputElementId, MsId, PreRastId, RasterId,
    StageId, full_subgroups, normalize_input_layout, spirv_workgroup_size,
};
use vesuvite_gpu_abi::{
    BackendError, BackendResult, CmdSigHandle, ComputePipelineDesc, DepthStencilOpDesc, DxgiFormat,
    GraphicsPipelineDesc, GraphicsPrecompileStage, IndexStripCut, IndirectKind, PipelineId,
    PrecompileOutcome, PrecompileResult, PrimitiveTopologyType, ShaderBytecode,
};

use super::descriptors::{DescriptorManager, SamplerSetBind};
use super::device::VkDevice;
use super::program::Program;
use super::handles::HandleTable;
use super::resource::{dxgi_to_vk_format, is_depth_dxgi, vk_format_aspect};

mod alias;
mod api;
mod binary_store;
mod compile;
pub(crate) mod compute_objects;
pub(crate) mod faults;
mod helpers;
mod load;
mod lto;
mod naming;
mod precompile_flight;
mod private_cache;
pub(crate) mod probe;
mod restore_log;
mod smi;
pub mod touched_places;
pub mod touched_slots;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod touched_slots_tests;

use binary_store::{ContentKey, PipelineBinaryStore, StoredKind};
pub use api::{
    PipelineBinaryStoreIdentity, VerifiedBinaryStoreReader, open_verified_binary_store_reader,
};
pub use binary_store::ShardMergeStats;
pub(crate) use helpers::device_identity_caps;
use helpers::*;
use vesuvite_gpu_abi::pipeline::CompileScope;
use load::{CacheLoadLatch, LoadGuard, LoadJob, MappedCacheFile};
pub(crate) use private_cache::{current_compile_scope, set_compile_scope};
use private_cache::{CacheLease, PrivateCachePool, VkCacheOps};

pub(super) const LTO_INELIGIBLE: u8 = 0;
pub(super) const LTO_PENDING: u8 = 1;
pub(super) const LTO_QUEUED: u8 = 2;
pub(super) const LTO_DONE: u8 = 3;
pub(super) const LTO_FAILED: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ShutPhase {
    Running = 0,
    Flushing = 1,
    Flushed = 2,
    FlushFailed = 3,
    Destroying = 4,
    Destroyed = 5,
    DestroyFailed = 6,
}

struct ShutState {
    phase: ShutPhase,
    owner: Option<std::thread::ThreadId>,
}

pub(super) struct ShutdownCoordinator {
    state: Mutex<ShutState>,
    cv: Condvar,
}

struct Settle<'a> {
    coord: &'a ShutdownCoordinator,
    to: ShutPhase,
}

impl Drop for Settle<'_> {
    fn drop(&mut self) {
        let mut s = self.coord.lock();
        s.phase = self.to;
        s.owner = None;
        self.coord.cv.notify_all();
    }
}

impl ShutdownCoordinator {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(ShutState {
                phase: ShutPhase::Running,
                owner: None,
            }),
            cv: Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ShutState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn run_flush(&self, f: impl FnOnce()) -> bool {
        let me = std::thread::current().id();
        let mut s = self.lock();
        loop {
            match s.phase {
                ShutPhase::Running => {
                    s.phase = ShutPhase::Flushing;
                    s.owner = Some(me);
                    break;
                }
                ShutPhase::Flushing if s.owner == Some(me) => {
                    vesuvite_core::invariant_failed!(
                        "vk.pipeline",
                        "flush_reentered",
                        "pipeline worker flush re-entered on its own flushing thread {me:?}; returning instead of waiting on itself"
                    );
                    return false;
                }
                ShutPhase::Flushing => {
                    s = self.cv.wait(s).unwrap_or_else(|e| e.into_inner());
                }
                ShutPhase::FlushFailed => return false,
                ShutPhase::Flushed | ShutPhase::Destroying | ShutPhase::Destroyed | ShutPhase::DestroyFailed => {
                    return true;
                }
            }
        }
        drop(s);
        let mut settle = Settle {
            coord: self,
            to: ShutPhase::FlushFailed,
        };
        f();
        settle.to = ShutPhase::Flushed;
        true
    }

    pub(super) fn run_destroy(&self, f: impl FnOnce()) -> bool {
        let me = std::thread::current().id();
        let mut s = self.lock();
        loop {
            match s.phase {
                ShutPhase::Flushing | ShutPhase::Destroying if s.owner == Some(me) => {
                    vesuvite_core::invariant_failed!(
                        "vk.pipeline",
                        "destroy_reentered",
                        "pipeline destroy re-entered on thread {me:?} while it owns the {:?} phase; returning instead of waiting on itself",
                        s.phase
                    );
                    return false;
                }
                ShutPhase::Running | ShutPhase::Flushing | ShutPhase::Destroying => {
                    s = self.cv.wait(s).unwrap_or_else(|e| e.into_inner());
                }
                ShutPhase::Flushed => {
                    s.phase = ShutPhase::Destroying;
                    s.owner = Some(me);
                    break;
                }
                ShutPhase::Destroyed => return true,
                ShutPhase::FlushFailed | ShutPhase::DestroyFailed => return false,
            }
        }
        drop(s);
        let mut settle = Settle {
            coord: self,
            to: ShutPhase::DestroyFailed,
        };
        f();
        settle.to = ShutPhase::Destroyed;
        true
    }
}

pub(super) struct ShutdownGate {
    state: Mutex<(bool, usize)>,
    cv: Condvar,
}

pub(super) struct OpGuard<'a>(&'a ShutdownGate);

impl ShutdownGate {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new((false, 0)),
            cv: Condvar::new(),
        }
    }

    pub(super) fn try_enter(&self) -> Option<OpGuard<'_>> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.0 {
            return None;
        }
        s.1 += 1;
        Some(OpGuard(self))
    }

    pub(super) fn stop_and_drain(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.0 = true;
        while s.1 > 0 {
            s = self.cv.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for OpGuard<'_> {
    fn drop(&mut self) {
        let mut s = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        s.1 -= 1;
        if s.0 && s.1 == 0 {
            self.0.cv.notify_all();
        }
    }
}

type VkCacheLease<'a> = CacheLease<'a, VkCacheOps, Arc<OwnedPipelineCache>>;

#[derive(Default)]
struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().expect("8 bytes"));
            self.add(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().expect("4 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes(bytes[..2].try_into().expect("2 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.add(i as u32 as u64);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

// Reserve PipelineId::index() == 0 as the profiler's "no pipeline bound" sentinel.
#[inline]
fn make_pipeline_id(slot: u32, generation: u32) -> PipelineId {
    let index = slot.checked_add(1).expect("pipeline handle overflow");
    PipelineId::from_parts(index, generation)
}

#[inline]
fn pipeline_id_parts(id: PipelineId) -> (u32, u32) {
    match id.index().checked_sub(1) {
        Some(slot) => (slot, id.generation()),
        None => (u32::MAX, 0),
    }
}

#[inline]
fn cmd_sig_parts(sig: CmdSigHandle) -> (u32, u32) {
    (sig.index(), sig.generation())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicStencilOp {
    pub fail_op: vk::StencilOp,
    pub pass_op: vk::StencilOp,
    pub depth_fail_op: vk::StencilOp,
    pub compare_op: vk::CompareOp,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicGraphicsState {
    pub cull_mode: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub depth_bias_enable: bool,
    pub depth_bias_constant: f32,
    pub depth_bias_clamp: f32,
    pub depth_bias_slope: f32,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: vk::CompareOp,
    pub depth_bounds_test_enable: bool,
    pub stencil_test_enable: bool,
    pub stencil_front: DynamicStencilOp,
    pub stencil_back: DynamicStencilOp,
    pub stencil_compare_mask: u32,
    pub stencil_write_mask: u32,
    pub depth_clip_enable: bool,
    pub polygon_mode: vk::PolygonMode,
}

impl Default for DynamicGraphicsState {
    fn default() -> Self {
        let keep = DynamicStencilOp {
            fail_op: vk::StencilOp::KEEP,
            pass_op: vk::StencilOp::KEEP,
            depth_fail_op: vk::StencilOp::KEEP,
            compare_op: vk::CompareOp::ALWAYS,
        };
        Self {
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::CLOCKWISE,
            depth_bias_enable: false,
            depth_bias_constant: 0.0,
            depth_bias_clamp: 0.0,
            depth_bias_slope: 0.0,
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: vk::CompareOp::ALWAYS,
            depth_bounds_test_enable: false,
            stencil_test_enable: false,
            stencil_front: keep,
            stencil_back: keep,
            stencil_compare_mask: 0xFF,
            stencil_write_mask: 0xFF,
            depth_clip_enable: true,
            polygon_mode: vk::PolygonMode::FILL,
        }
    }
}

impl DynamicGraphicsState {
    fn from_desc(
        desc: &GraphicsPipelineDesc,
        device_depth_bounds: bool,
        eds3: crate::device::Eds3Caps,
    ) -> Self {
        let r = &desc.rasterizer;
        let ds = &desc.depth_stencil;
        let base = &ds.base;
        let cull_mode = match r.cull_mode {
            2 => vk::CullModeFlags::FRONT,
            3 => vk::CullModeFlags::BACK,
            _ => vk::CullModeFlags::NONE,
        };
        let front_face = if r.front_counter_clockwise != 0 {
            vk::FrontFace::COUNTER_CLOCKWISE
        } else {
            vk::FrontFace::CLOCKWISE
        };
        let depth_bias_enable = r.depth_bias != 0 || r.slope_scaled_depth_bias != 0.0;
        let map_stencil = |op: &DepthStencilOpDesc| DynamicStencilOp {
            fail_op: d3d12_stencil_op(op.stencil_fail_op),
            pass_op: d3d12_stencil_op(op.stencil_pass_op),
            depth_fail_op: d3d12_stencil_op(op.stencil_depth_fail_op),
            compare_op: d3d12_compare_op(op.stencil_func),
        };
        Self {
            cull_mode,
            front_face,
            depth_bias_enable,
            depth_bias_constant: r.depth_bias as f32,
            depth_bias_clamp: r.depth_bias_clamp,
            depth_bias_slope: r.slope_scaled_depth_bias,
            depth_test_enable: base.depth_enable != 0,
            depth_write_enable: base.depth_write_mask != 0,
            depth_compare_op: d3d12_compare_op(base.depth_func),
            depth_bounds_test_enable: ds.depth_bounds_test_enable != 0 && device_depth_bounds,
            stencil_test_enable: base.stencil_enable != 0,
            stencil_front: map_stencil(&base.front_face),
            stencil_back: map_stencil(&base.back_face),
            stencil_compare_mask: u32::from(base.stencil_read_mask),
            stencil_write_mask: u32::from(base.stencil_write_mask),
            depth_clip_enable: !eds3.depth_clip || r.depth_clip_enable != 0,
            polygon_mode: if eds3.polygon_mode {
                polygon_mode_from_fill(RasterId::of(r, &IdentityCaps::default()).fill)
            } else {
                vk::PolygonMode::FILL
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PipelineBindingInfo {
    pub pipeline: Program,
    pub layout: vk::PipelineLayout,
    pub bind_point: vk::PipelineBindPoint,
    pub set1: Option<SamplerSetBind>,
    pub set2: Option<SamplerSetBind>,
    pub is_mesh: bool,
    pub(crate) dual_src_blend: bool,
    pub(crate) color_attachment_limit: u32,
    pub strip_cut: IndexStripCut,
    pub dyn_state: Option<DynamicGraphicsState>,
}

enum PipelineOwner {
    Vk(Arc<VkDevice>),
    #[cfg(test)]
    Test(Arc<dyn Fn(vk::Pipeline) + Send + Sync>),
}

pub struct OwnedPipeline {
    owner: PipelineOwner,
    raw: Program,
    gpl_libs: Vec<Arc<GplLib>>,
}

impl OwnedPipeline {
    pub(super) fn new(device: Arc<VkDevice>, raw: impl Into<Program>) -> Self {
        Self::with_gpl_libs(device, raw, Vec::new())
    }

    pub(super) fn with_gpl_libs(
        device: Arc<VkDevice>,
        raw: impl Into<Program>,
        gpl_libs: Vec<Arc<GplLib>>,
    ) -> Self {
        Self {
            owner: PipelineOwner::Vk(device),
            raw: raw.into(),
            gpl_libs,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        raw: vk::Pipeline,
        on_destroy: impl Fn(vk::Pipeline) + Send + Sync + 'static,
    ) -> Self {
        Self::for_test_with_libs(raw, Vec::new(), on_destroy)
    }

    #[cfg(test)]
    pub(super) fn for_test_with_libs(
        raw: vk::Pipeline,
        gpl_libs: Vec<Arc<GplLib>>,
        on_destroy: impl Fn(vk::Pipeline) + Send + Sync + 'static,
    ) -> Self {
        Self {
            owner: PipelineOwner::Test(Arc::new(on_destroy)),
            raw: raw.into(),
            gpl_libs,
        }
    }

    pub(crate) fn raw(&self) -> Program {
        self.raw
    }
}

impl std::fmt::Debug for OwnedPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OwnedPipeline")
            .field("raw", &self.raw)
            .field("gpl_libs", &self.gpl_libs.len())
            .finish()
    }
}

impl Drop for OwnedPipeline {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            match &self.owner {
                PipelineOwner::Vk(device) => {
                    if let Some(_alive) = device.try_live_read() {
                        unsafe {
                            device.destroy_program(self.raw);
                        }
                    }
                }
                #[cfg(test)]
                PipelineOwner::Test(cb) => cb(self.raw.pipeline()),
            }
        }
        self.gpl_libs.clear();
    }
}

pub(super) enum PipelineHandle {
    Graphics(Arc<OwnedPipeline>),
    Compute(Arc<GplLib>),
}

impl PipelineHandle {
    pub(super) fn raw(&self) -> Program {
        self.owned().raw()
    }

    pub(super) fn owned(&self) -> &Arc<OwnedPipeline> {
        match self {
            Self::Graphics(p) => p,
            Self::Compute(lib) => &lib.owned,
        }
    }
}

/// A pipeline as a bind reads it, under its entry's lock ([`PipelineManager::with_bound`]): all recorders bind the same few, so none copies a shared count it does not keep.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoundPipeline<'a> {
    pub(crate) info: PipelineBindingInfo,
    pub(crate) keep_alive: &'a Arc<OwnedPipeline>,
    pub(crate) parity: Option<&'a Arc<ObservedPipelineParity>>,
}

/// [`BoundPipeline`] kept past its entry's lock.
#[cfg(test)]
pub(crate) struct KeptPipeline {
    pub(crate) info: PipelineBindingInfo,
    pub(crate) keep_alive: Arc<OwnedPipeline>,
    pub(crate) parity: Option<Arc<ObservedPipelineParity>>,
}

#[derive(Clone, Copy, Debug)]
pub struct CmdSigInfo {
    pub kind: IndirectKind,
    pub byte_stride: u32,
}

pub(super) struct MonoSource {
    pub desc: GraphicsPipelineDesc,
    pub key: ContentKey,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ObservedBlendAttachment {
    pub(crate) blend_enable: bool,
    pub(crate) src_color_blend_factor: vk::BlendFactor,
    pub(crate) dst_color_blend_factor: vk::BlendFactor,
    pub(crate) color_blend_op: vk::BlendOp,
    pub(crate) src_alpha_blend_factor: vk::BlendFactor,
    pub(crate) dst_alpha_blend_factor: vk::BlendFactor,
    pub(crate) alpha_blend_op: vk::BlendOp,
    pub(crate) color_write_mask: vk::ColorComponentFlags,
}

#[allow(dead_code)]
impl ObservedBlendAttachment {
    pub(crate) fn from_vk(att: &vk::PipelineColorBlendAttachmentState) -> Self {
        Self {
            blend_enable: att.blend_enable != vk::FALSE,
            src_color_blend_factor: att.src_color_blend_factor,
            dst_color_blend_factor: att.dst_color_blend_factor,
            color_blend_op: att.color_blend_op,
            src_alpha_blend_factor: att.src_alpha_blend_factor,
            dst_alpha_blend_factor: att.dst_alpha_blend_factor,
            alpha_blend_op: att.alpha_blend_op,
            color_write_mask: att.color_write_mask,
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ObservedFragmentOutput {
    pub(crate) attachments: Vec<ObservedBlendAttachment>,
    pub(crate) logic_op_enable: bool,
    pub(crate) logic_op: vk::LogicOp,
    pub(crate) blend_constants: [f32; 4],
    pub(crate) rasterization_samples: vk::SampleCountFlags,
    pub(crate) alpha_to_coverage_enable: bool,
    pub(crate) alpha_to_one_enable: bool,
    pub(crate) sample_shading_enable: bool,
    pub(crate) min_sample_shading: f32,
}

#[allow(dead_code)]
impl ObservedFragmentOutput {
    pub(crate) fn from_vk_states(
        blend: &vk::PipelineColorBlendStateCreateInfo<'_>,
        attachments: &[vk::PipelineColorBlendAttachmentState],
        ms: &vk::PipelineMultisampleStateCreateInfo<'_>,
    ) -> Self {
        Self {
            attachments: attachments
                .iter()
                .map(ObservedBlendAttachment::from_vk)
                .collect(),
            logic_op_enable: blend.logic_op_enable != vk::FALSE,
            logic_op: blend.logic_op,
            blend_constants: blend.blend_constants,
            rasterization_samples: ms.rasterization_samples,
            alpha_to_coverage_enable: ms.alpha_to_coverage_enable != vk::FALSE,
            alpha_to_one_enable: ms.alpha_to_one_enable != vk::FALSE,
            sample_shading_enable: ms.sample_shading_enable != vk::FALSE,
            min_sample_shading: ms.min_sample_shading,
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ObservedGraphicsState {
    pub(crate) fragment_output: Option<Arc<ObservedFragmentOutput>>,
    pub(crate) depth_test_enable: bool,
    pub(crate) depth_write_enable: bool,
    pub(crate) depth_compare_op: vk::CompareOp,
    pub(crate) depth_bounds_test_enable: bool,
    pub(crate) stencil_test_enable: bool,
    pub(crate) stencil_front: DynamicStencilOp,
    pub(crate) stencil_back: DynamicStencilOp,
    pub(crate) stencil_compare_mask: u32,
    pub(crate) stencil_write_mask: u32,
    pub(crate) cull_mode: vk::CullModeFlags,
    pub(crate) front_face: vk::FrontFace,
    pub(crate) depth_bias_enable: bool,
    pub(crate) depth_clip_enable: bool,
    pub(crate) polygon_mode: vk::PolygonMode,
    pub(crate) topology_type: PrimitiveTopologyType,
    pub(crate) dynamic_state_present: bool,
}

#[allow(dead_code)]
impl ObservedGraphicsState {
    pub(crate) fn from_dynamic(
        fragment_output: Option<Arc<ObservedFragmentOutput>>,
        dyn_state: Option<&DynamicGraphicsState>,
        topology_type: PrimitiveTopologyType,
    ) -> Self {
        let d = dyn_state.copied().unwrap_or_default();
        Self {
            fragment_output,
            depth_test_enable: d.depth_test_enable,
            depth_write_enable: d.depth_write_enable,
            depth_compare_op: d.depth_compare_op,
            depth_bounds_test_enable: d.depth_bounds_test_enable,
            stencil_test_enable: d.stencil_test_enable,
            stencil_front: d.stencil_front,
            stencil_back: d.stencil_back,
            stencil_compare_mask: d.stencil_compare_mask,
            stencil_write_mask: d.stencil_write_mask,
            cull_mode: d.cull_mode,
            front_face: d.front_face,
            depth_bias_enable: d.depth_bias_enable,
            depth_clip_enable: d.depth_clip_enable,
            polygon_mode: d.polygon_mode,
            topology_type,
            dynamic_state_present: dyn_state.is_some(),
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ObservedSamplerInfo {
    pub(crate) mag_filter: vk::Filter,
    pub(crate) min_filter: vk::Filter,
    pub(crate) mipmap_mode: vk::SamplerMipmapMode,
    pub(crate) address_u: vk::SamplerAddressMode,
    pub(crate) address_v: vk::SamplerAddressMode,
    pub(crate) address_w: vk::SamplerAddressMode,
    pub(crate) mip_lod_bias: f32,
    pub(crate) anisotropy_enable: bool,
    pub(crate) max_anisotropy: f32,
    pub(crate) compare_enable: bool,
    pub(crate) compare_op: vk::CompareOp,
    pub(crate) min_lod: f32,
    pub(crate) max_lod: f32,
    pub(crate) border_color: vk::BorderColor,
    pub(crate) unnormalized_coordinates: bool,
}

#[allow(dead_code)]
impl ObservedSamplerInfo {
    pub(crate) fn from_vk(info: &vk::SamplerCreateInfo<'_>) -> Self {
        Self {
            mag_filter: info.mag_filter,
            min_filter: info.min_filter,
            mipmap_mode: info.mipmap_mode,
            address_u: info.address_mode_u,
            address_v: info.address_mode_v,
            address_w: info.address_mode_w,
            mip_lod_bias: info.mip_lod_bias,
            anisotropy_enable: info.anisotropy_enable != vk::FALSE,
            max_anisotropy: info.max_anisotropy,
            compare_enable: info.compare_enable != vk::FALSE,
            compare_op: info.compare_op,
            min_lod: info.min_lod,
            max_lod: info.max_lod,
            border_color: info.border_color,
            unnormalized_coordinates: info.unnormalized_coordinates != vk::FALSE,
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ObservedPipelineParity {
    pub(crate) creation_path: vesuvite_gpu_abi::parity::CreationPath,
    pub(crate) stages: Vec<(u32, Arc<vesuvite_gpu_abi::parity::ProgramInterface>)>,
    pub(crate) observed_graphics: Option<ObservedGraphicsState>,
    pub(crate) static_samplers: Vec<(u32, u32, ObservedSamplerInfo)>,
}

#[allow(dead_code)]
impl ObservedPipelineParity {
    pub(crate) fn stage(
        &self,
        execution_model: u32,
    ) -> Option<&Arc<vesuvite_gpu_abi::parity::ProgramInterface>> {
        self.stages
            .iter()
            .find(|(model, _)| *model == execution_model)
            .map(|(_, iface)| iface)
    }

    pub(crate) fn static_sampler(&self, set: u32, binding: u32) -> Option<&ObservedSamplerInfo> {
        self.static_samplers
            .iter()
            .find(|(s, b, _)| *s == set && *b == binding)
            .map(|(_, _, info)| info)
    }
}

pub(super) struct PipelineEntry {
    pub(super) handle: PipelineHandle,
    pub(super) layout: vk::PipelineLayout,
    pub(super) bind_point: vk::PipelineBindPoint,
    pub(super) set1: Option<SamplerSetBind>,
    pub(super) set2: Option<SamplerSetBind>,
    pub(super) is_mesh: bool,
    pub(crate) dual_src_blend: bool,
    pub(crate) color_attachment_limit: u32,
    pub(super) strip_cut: IndexStripCut,
    pub(super) dyn_state: Option<DynamicGraphicsState>,
    pub(super) stored: Mutex<Vec<ContentKey>>,
    pub(super) mono: Option<Arc<MonoSource>>,
    pub(super) lto: AtomicU8,
    pub(super) binds: AtomicU32,
    pub(crate) parity: Option<Arc<ObservedPipelineParity>>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct VertexInputId {
    pub(super) elements: Vec<InputElementId>,
    pub(super) topology: u32,
    pub(super) strip_cut: u32,
}

impl VertexInputId {
    pub(super) fn of(desc: &GraphicsPipelineDesc) -> Self {
        Self {
            elements: normalize_input_layout(&desc.input_layout),
            topology: desc.topology_type as u32,
            strip_cut: desc.strip_cut as u32,
        }
    }
}

#[derive(Default)]
pub(super) struct PipelineStats {
    pub(super) gfx_fast_linked: AtomicU64,
    pub(super) gfx_mono_restored: AtomicU64,
    pub(super) gfx_mono_built: AtomicU64,
    pub(super) pbin_restored_gpl_lib: AtomicU64,
    pub(super) pbin_restored_compute: AtomicU64,
    /// Fast-linked pipelines no bind has claimed for an upgrade yet; never-bound ones stay here, so it is no job backlog.
    pub(super) lto_pending: AtomicU64,
    pub(super) lto_attached: AtomicU64,
    pub(super) lto_queued: AtomicU64,
    pub(super) lto_swapped: AtomicU64,
    pub(super) lto_failed: AtomicU64,
    pub(super) lto_live: AtomicU64,
    pub(super) lto_dropped_full: AtomicU64,
    pub(super) smi_probe_hits: AtomicU64,
    pub(super) smi_probe_misses: AtomicU64,
    pub(super) fast_link_us: AtomicU64,
    pub(super) restore_compute_us: AtomicU64,
    pub(super) restore_pre_rast_us: AtomicU64,
    pub(super) restore_frag_us: AtomicU64,
    pub(super) restore_mono_us: AtomicU64,
}

impl PipelineStats {
    pub(super) fn lto_pending_enter(&self) {
        self.lto_pending.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn lto_pending_leave(&self) {
        let _ = self
            .lto_pending
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    }

    pub(super) fn lto_live_enter(&self) {
        self.lto_live.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn lto_live_leave(&self, waiters: usize) {
        let _ = self
            .lto_live
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| Some(n.saturating_sub(waiters as u64)));
    }

    /// Waiters registered on an upgrade flight that has not yet finished, been cancelled, or been dropped.
    pub(super) fn lto_in_flight(&self) -> u64 {
        self.lto_live.load(Ordering::Relaxed)
    }

    pub(super) fn lto_left_state(&self, prior: u8) {
        if prior == LTO_PENDING {
            self.lto_pending_leave();
        }
    }

    pub(super) fn note_mono_pipeline(&self, from_binary: bool) {
        let counter = if from_binary {
            &self.gfx_mono_restored
        } else {
            &self.gfx_mono_built
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

struct ComputeCompileGuard {
    gate: Option<Arc<(Mutex<usize>, Condvar)>>,
}

impl Drop for ComputeCompileGuard {
    fn drop(&mut self) {
        let Some(gate) = &self.gate else {
            return;
        };
        let mut active = gate.0.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        gate.1.notify_one();
    }
}

fn bypass_compile_gate() -> bool {
    current_compile_scope() == CompileScope::Foreground
}

fn acquire_compute_compile_slot() -> ComputeCompileGuard {
    if bypass_compile_gate() {
        return ComputeCompileGuard { gate: None };
    }
    static GATE: OnceLock<(Arc<(Mutex<usize>, Condvar)>, usize)> = OnceLock::new();
    let (gate, limit) = GATE.get_or_init(|| {
        let cpus = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4);
        let limit = compile_limit(std::env::var("VSV_VK_COMPUTE_COMPILE_LIMIT").ok().as_deref(), cpus);
        (Arc::new((Mutex::new(0), Condvar::new())), limit)
    });
    let mut active = gate.0.lock().unwrap_or_else(|e| e.into_inner());
    while *active >= *limit {
        active = gate.1.wait(active).unwrap_or_else(|e| e.into_inner());
    }
    *active += 1;
    ComputeCompileGuard { gate: Some(Arc::clone(gate)) }
}

fn acquire_gfx_compile_slot() -> ComputeCompileGuard {
    if bypass_compile_gate() {
        return ComputeCompileGuard { gate: None };
    }
    static GATE: OnceLock<(Arc<(Mutex<usize>, Condvar)>, usize)> = OnceLock::new();
    let (gate, limit) = GATE.get_or_init(|| {
        let cpus = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4);
        let limit = compile_limit(std::env::var("VSV_VK_GFX_COMPILE_LIMIT").ok().as_deref(), cpus);
        (Arc::new((Mutex::new(0), Condvar::new())), limit)
    });
    let mut active = gate.0.lock().unwrap_or_else(|e| e.into_inner());
    while *active >= *limit {
        active = gate.1.wait(active).unwrap_or_else(|e| e.into_inner());
    }
    *active += 1;
    ComputeCompileGuard { gate: Some(Arc::clone(gate)) }
}

struct OwnedPipelineCache {
    device: Arc<VkDevice>,
    raw: vk::PipelineCache,
}

impl Drop for OwnedPipelineCache {
    fn drop(&mut self) {
        if self.raw != vk::PipelineCache::null()
            && let Some(_alive) = self.device.try_live_read()
        {
            unsafe {
                self.device.raw.destroy_pipeline_cache(self.raw, None);
            }
        }
    }
}

enum InFlightState<V> {
    Building,
    Ready(V),
    Failed,
}

type InFlightEntry<V> = Arc<(Mutex<InFlightState<V>>, Condvar)>;

type FxHashSet<K> = std::collections::HashSet<K, BuildHasherDefault<FxHasher>>;

struct Slot<V> {
    value: V,
    used: AtomicU64,
}

struct Bound<V> {
    limit: usize,
    evictable: fn(&V) -> bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Residency {
    pub(super) live: usize,
    pub(super) pinned: usize,
    pub(super) idle: usize,
}

struct SingleFlightCache<K, V> {
    ready: RwLock<FxHashMap<K, Slot<V>>>,
    inflight: Mutex<FxHashMap<K, InFlightEntry<V>>>,
    clock: AtomicU64,
    bound: Option<Bound<V>>,
    since_sweep: AtomicUsize,
    evicted_keys: Mutex<FxHashSet<u64>>,
    evicted: AtomicU64,
    rebuilt: AtomicU64,
}

fn key_hash<K: std::hash::Hash>(key: &K) -> u64 {
    let mut h = FxHasher::default();
    std::hash::Hash::hash(key, &mut h);
    h.finish()
}

impl<K: Eq + std::hash::Hash + Clone, V: Clone> SingleFlightCache<K, V> {
    #[cfg(test)]
    fn new() -> Self {
        Self::with_bound(None)
    }

    fn with_bound(bound: Option<Bound<V>>) -> Self {
        Self {
            ready: RwLock::new(FxHashMap::default()),
            inflight: Mutex::new(FxHashMap::default()),
            clock: AtomicU64::new(0),
            bound,
            since_sweep: AtomicUsize::new(0),
            evicted_keys: Mutex::new(FxHashSet::default()),
            evicted: AtomicU64::new(0),
            rebuilt: AtomicU64::new(0),
        }
    }

    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    fn hit(&self, key: &K) -> Option<V> {
        let ready = self.ready.read().unwrap_or_else(|e| e.into_inner());
        let slot = ready.get(key)?;
        slot.used.store(self.tick(), Ordering::Relaxed);
        Some(slot.value.clone())
    }

    fn get_or_try_init<E>(&self, key: K, build: impl FnOnce() -> Result<V, E>) -> Result<V, E> {
        if let Some(v) = self.hit(&key) {
            return Ok(v);
        }

        let entry = loop {
            let existing = {
                let mut inflight = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(v) = self.hit(&key) {
                    return Ok(v);
                }
                if let Some(e) = inflight.get(&key) {
                    Some(Arc::clone(e))
                } else {
                    let e = Arc::new((Mutex::new(InFlightState::Building), Condvar::new()));
                    inflight.insert(key.clone(), Arc::clone(&e));
                    break e;
                }
            };
            if let Some(waiter) = existing {
                let mut state = waiter.0.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    match &*state {
                        InFlightState::Building => {
                            state = waiter.1.wait(state).unwrap_or_else(|e| e.into_inner());
                        }
                        InFlightState::Ready(v) => return Ok(v.clone()),
                        InFlightState::Failed => break,
                    }
                }
            }
        };

        struct Cleanup<'a, K: Eq + std::hash::Hash, V> {
            cache: &'a SingleFlightCache<K, V>,
            key: Option<K>,
            entry: InFlightEntry<V>,
        }
        impl<K: Eq + std::hash::Hash, V> Drop for Cleanup<'_, K, V> {
            fn drop(&mut self) {
                if let Some(k) = self.key.take() {
                    let mut inflight = self.cache.inflight.lock().unwrap_or_else(|e| e.into_inner());
                    inflight.remove(&k);
                    let mut state = self.entry.0.lock().unwrap_or_else(|e| e.into_inner());
                    *state = InFlightState::Failed;
                    self.entry.1.notify_all();
                }
            }
        }

        let mut cleanup = Cleanup {
            cache: self,
            key: Some(key.clone()),
            entry: Arc::clone(&entry),
        };
        let value = build()?;
        let evicted = {
            let mut inflight = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
            let mut ready = self.ready.write().unwrap_or_else(|e| e.into_inner());
            if self.bound.is_some() && self.forget_evicted(&key) {
                self.rebuilt.fetch_add(1, Ordering::Relaxed);
            }
            let slot = Slot { value: value.clone(), used: AtomicU64::new(self.tick()) };
            ready.insert(key.clone(), slot);
            let evicted = self.sweep_if_due(&mut ready);
            drop(ready);
            inflight.remove(&key);
            let mut state = entry.0.lock().unwrap_or_else(|e| e.into_inner());
            *state = InFlightState::Ready(value.clone());
            entry.1.notify_all();
            evicted
        };
        cleanup.key = None;
        drop(evicted);
        Ok(value)
    }

    fn forget_evicted(&self, key: &K) -> bool {
        self.evicted_keys
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key_hash(key))
    }

    fn sweep_if_due(&self, ready: &mut FxHashMap<K, Slot<V>>) -> Vec<V> {
        let Some(bound) = &self.bound else {
            return Vec::new();
        };
        let every = (bound.limit / 4).max(1);
        if self.since_sweep.fetch_add(1, Ordering::Relaxed) + 1 < every {
            return Vec::new();
        }
        self.since_sweep.store(0, Ordering::Relaxed);
        let mut stamps: Vec<u64> = ready
            .values()
            .filter(|s| (bound.evictable)(&s.value))
            .map(|s| s.used.load(Ordering::Relaxed))
            .collect();
        if stamps.len() <= bound.limit {
            return Vec::new();
        }
        let excess = stamps.len() - bound.limit;
        let (_, &mut cutoff, _) = stamps.select_nth_unstable(excess - 1);
        self.evict_where(ready, |s| s.used.load(Ordering::Relaxed) <= cutoff && (bound.evictable)(&s.value))
    }

    fn evict_where(&self, ready: &mut FxHashMap<K, Slot<V>>, evict: impl Fn(&Slot<V>) -> bool) -> Vec<V> {
        let mut evicted = Vec::new();
        let mut keys = self.evicted_keys.lock().unwrap_or_else(|e| e.into_inner());
        ready.retain(|k, s| {
            if evict(s) {
                keys.insert(key_hash(k));
                evicted.push(s.value.clone());
                false
            } else {
                true
            }
        });
        self.evicted.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        evicted
    }

    fn len(&self) -> usize {
        self.ready.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    fn evicted(&self) -> u64 {
        self.evicted.load(Ordering::Relaxed)
    }

    fn rebuilt(&self) -> u64 {
        self.rebuilt.load(Ordering::Relaxed)
    }

    fn clear_shared(&self) {
        self.inflight.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let drained: Vec<_> = {
            let mut ready = self.ready.write().unwrap_or_else(|e| e.into_inner());
            ready.drain().collect()
        };
        drop(drained);
    }
}

pub(super) trait Pinnable {
    fn is_pinned(&self) -> bool;
}

fn unpinned_idle<T: Pinnable>(v: &Arc<T>) -> bool {
    !v.is_pinned() && Arc::strong_count(v) == 1
}

/// Unpinned libraries no pipeline holds that each library cache keeps by recency while pipelines are made.
pub(super) const IDLE_LIB_LIMIT: usize = 2048;

pub(super) const IDLE_LIB_LIMIT_BINARY: usize = 256;

pub(super) fn idle_lib_limit_from(store_on: bool, env_val: Option<&str>) -> usize {
    if let Some(limit) = env_val.and_then(|v| v.trim().parse::<usize>().ok()) {
        return limit;
    }
    if store_on { IDLE_LIB_LIMIT_BINARY } else { IDLE_LIB_LIMIT }
}

pub(super) fn idle_lib_limit(store_on: bool) -> usize {
    let env = std::env::var("VSV_VK_IDLE_LIB_LIMIT").ok();
    idle_lib_limit_from(store_on, env.as_deref())
}

impl<K: Eq + std::hash::Hash + Clone, T: Pinnable> SingleFlightCache<K, Arc<T>> {
    fn bounded(limit: usize) -> Self {
        Self::with_bound(Some(Bound { limit, evictable: unpinned_idle::<T> }))
    }

    pub(super) fn retain_shared_or_pinned(&self) -> (usize, usize) {
        let mut ready = self.ready.write().unwrap_or_else(|e| e.into_inner());
        let evicted = self.evict_where(&mut ready, |s| unpinned_idle(&s.value));
        let remaining = ready.len();
        drop(ready);
        let n = evicted.len();
        drop(evicted);
        (n, remaining)
    }

    pub(super) fn residency(&self) -> Residency {
        let ready = self.ready.read().unwrap_or_else(|e| e.into_inner());
        let mut r = Residency { live: ready.len(), ..Residency::default() };
        for s in ready.values() {
            if s.value.is_pinned() {
                r.pinned += 1;
            } else if Arc::strong_count(&s.value) == 1 {
                r.idle += 1;
            }
        }
        r
    }
}

pub(super) struct GplLib {
    pub(super) owned: Arc<OwnedPipeline>,
    pub(super) pinned: AtomicBool,
    pub(super) from_binary: bool,
    pub(crate) observed_output: Option<Arc<ObservedFragmentOutput>>,
}

impl GplLib {
    pub(super) fn new(
        device: Arc<VkDevice>,
        pipeline: impl Into<Program>,
        pinned: bool,
        from_binary: bool,
    ) -> Self {
        Self {
            owned: Arc::new(OwnedPipeline::new(device, pipeline)),
            pinned: AtomicBool::new(pinned),
            from_binary,
            observed_output: None,
        }
    }

    #[cfg(test)]
    pub(super) fn for_test(
        pipeline: vk::Pipeline,
        pinned: bool,
        on_destroy: impl Fn(vk::Pipeline) + Send + Sync + 'static,
    ) -> Self {
        Self {
            owned: Arc::new(OwnedPipeline::for_test(pipeline, on_destroy)),
            pinned: AtomicBool::new(pinned),
            from_binary: false,
            observed_output: None,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn with_observed_output(
        mut self,
        observed: Option<Arc<ObservedFragmentOutput>>,
    ) -> Self {
        self.observed_output = observed;
        self
    }

    /// The handle to link a graphics library with.
    pub(super) fn pipeline(&self) -> vk::Pipeline {
        self.owned.raw().pipeline()
    }

    pub(super) fn pin(&self) {
        self.pinned.store(true, Ordering::Release);
    }

    pub(super) fn is_pinned(&self) -> bool {
        self.pinned.load(Ordering::Acquire)
    }
}

impl Pinnable for GplLib {
    fn is_pinned(&self) -> bool {
        GplLib::is_pinned(self)
    }
}

thread_local! {
    static LAST_PIPELINE_FROM_BINARY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn set_last_pipeline_from_binary(from_binary: bool) {
    LAST_PIPELINE_FROM_BINARY.with(|c| c.set(from_binary));
}

pub(super) fn get_last_pipeline_from_binary() -> bool {
    LAST_PIPELINE_FROM_BINARY.with(std::cell::Cell::get)
}

pub struct PipelineManager {
    device: Arc<VkDevice>,
    descriptors: Arc<DescriptorManager>,
    in_memory_cache: bool,
    cache: Arc<RwLock<Option<Arc<OwnedPipelineCache>>>>,
    private: PrivateCachePool<VkCacheOps>,
    cache_path: Mutex<Option<PathBuf>>,
    cache_load: Arc<CacheLoadLatch>,
    loaded_cache_bytes: Arc<AtomicU64>,
    cache_dirty: AtomicBool,
    flush_lock: Mutex<()>,
    flush_seq: AtomicU64,
    pipelines: Arc<HandleTable<PipelineEntry>>,
    stats: Arc<PipelineStats>,
    lto: lto::LtoWorker,
    smi: smi::SmiCache,
    precompile_flight: precompile_flight::PrecompileFlight,
    binary_store: Arc<OnceLock<PipelineBinaryStore>>,
    debug_names: RwLock<FxHashMap<u32, String>>,
    cmd_sigs: HandleTable<CmdSigInfo>,
    compute_libs: SingleFlightCache<ComputeId, Arc<GplLib>>,
    /// These and `frag_out_libs` also by whether they are linked into pipelines whose sets lie in descriptor buffers: a flag all libraries of a pipeline share.
    vi_libs: SingleFlightCache<(VertexInputId, bool), Arc<GplLib>>,
    pre_rast_libs: SingleFlightCache<PreRastId, Arc<GplLib>>,
    frag_libs: SingleFlightCache<FragId, Arc<GplLib>>,
    frag_out_libs: SingleFlightCache<(FragOutId, bool), Arc<GplLib>>,
    born: Instant,
    residency_line_ms: AtomicU64,
    shut: ShutdownCoordinator,
    ops_gate: ShutdownGate,
}

fn mesa_cache_disabled(val: Option<&str>) -> bool {
    val.map(str::trim)
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

// Skip VkPipelineCache when the driver's own disk cache is active: NVIDIA GLCache (lobomfz/PengVIn#1210, Smimo) or Mesa RADV.
pub(super) fn in_memory_cache_policy(
    vesuvite_env: Option<&str>,
    driver_id: vk::DriverId,
    gl_disk_cache: Option<&str>,
    mesa_cache_disable: Option<&str>,
) -> bool {
    match vesuvite_env.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => {
            let nvidia_glcache = driver_id == vk::DriverId::NVIDIA_PROPRIETARY
                && gl_disk_cache.map(str::trim) != Some("0");
            let radv_disk_cache =
                driver_id == vk::DriverId::MESA_RADV && !mesa_cache_disabled(mesa_cache_disable);
            !(nvidia_glcache || radv_disk_cache)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ProbeState {
    Off,
    Active,
    Missed,
}

thread_local! {
    static PROBE: std::cell::Cell<ProbeState> = const { std::cell::Cell::new(ProbeState::Off) };
}

pub(super) fn probe_active() -> bool {
    PROBE.with(|p| p.get() != ProbeState::Off)
}

pub(super) fn probe_missed() -> bool {
    PROBE.with(|p| p.get() == ProbeState::Missed)
}

pub(super) fn note_probe_error(err: &BackendError) {
    if probe_active() && err.is_compile_required() {
        PROBE.with(|p| p.set(ProbeState::Missed));
    }
}

fn apply_probe_flag(f: vk::PipelineCreateFlags, probe: bool) -> vk::PipelineCreateFlags {
    if probe {
        f | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
    } else {
        f
    }
}

#[cfg(test)]
pub(super) fn create_flags_for(descbuf: bool, probe: bool) -> vk::PipelineCreateFlags {
    apply_probe_flag(desc_create_flags_for(descbuf), probe)
}

pub(super) fn should_mark_dirty(in_memory: bool, scope: CompileScope, probing: bool) -> bool {
    in_memory && scope != CompileScope::Prewarm && !probing
}

impl PipelineManager {
    pub fn set_compile_probe(&self, on: bool) -> Option<bool> {
        self.device.instance.pipeline_creation_cache_control.then(|| {
            let next = if on { ProbeState::Active } else { ProbeState::Off };
            PROBE.with(|p| p.replace(next) != ProbeState::Off)
        })
    }

    pub(super) fn create_flags(&self) -> vk::PipelineCreateFlags {
        apply_probe_flag(desc_create_flags(&self.device), probe_active())
    }

    pub(super) fn lib_create_flags(&self, buffers: bool) -> vk::PipelineCreateFlags {
        gpl_lib_flags(buffers, probe_active(), false)
    }

    pub(super) fn precompile_with_flight(
        &self,
        ck: ContentKey,
        aliases: &[(&[u8; 32], &[u8])],
        compile: impl FnOnce() -> BackendResult<bool>,
    ) -> BackendResult<PrecompileResult> {
        let outcome = self.precompile_flight.run(
            ck,
            || self.store_contains(&ck),
            || {
                let compiled = compile()?;
                Ok(precompile_flight::FlightBuild {
                    compiled,
                    stored: self.store_contains(&ck),
                })
            },
        )?;
        let (outcome, stored) = match outcome {
            precompile_flight::FlightOutcome::Compiled { stored } => {
                (PrecompileOutcome::Compiled, stored)
            }
            precompile_flight::FlightOutcome::AlreadyStored { stored } => {
                (PrecompileOutcome::AlreadyStored, stored)
            }
        };
        let alias_bound = stored && self.bind_single_key_aliases(ck, aliases);
        Ok(PrecompileResult {
            outcome,
            binary_key: stored.then_some(ck.0),
            alias_bound,
        })
    }

    pub(super) fn log_pipeline_stats(&self, reason: &'static str) {
        let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
        tracing::info!(
            reason,
            vi_libs = self.vi_libs.len(),
            pre_raster_libs = self.pre_rast_libs.len(),
            ps_libs = self.frag_libs.len(),
            frag_out_libs = self.frag_out_libs.len(),
            compute_pipelines = self.compute_libs.len(),
            gfx_fast_linked = n(&self.stats.gfx_fast_linked),
            gfx_mono_restored = n(&self.stats.gfx_mono_restored),
            gfx_mono_built = n(&self.stats.gfx_mono_built),
            pbin_restored_gpl_lib = n(&self.stats.pbin_restored_gpl_lib),
            pbin_restored_compute = n(&self.stats.pbin_restored_compute),
            gfx_fast_linked_unbound = n(&self.stats.lto_pending),
            lto_in_flight = self.stats.lto_in_flight(),
            lto_attached = n(&self.stats.lto_attached),
            lto_queued = n(&self.stats.lto_queued),
            lto_swapped = n(&self.stats.lto_swapped),
            lto_failed = n(&self.stats.lto_failed),
            lto_dropped_full = n(&self.stats.lto_dropped_full),
            compute_objects = self.device.makes_compute_objects(),
            compute_objects_made = compute_objects::MADE.get(),
            compute_objects_restored = compute_objects::RESTORED.get(),
            stray_compute_pipeline_binds = ?self.device.stray_pipeline_binds(),
            smi_probe_hits = n(&self.stats.smi_probe_hits),
            smi_probe_misses = n(&self.stats.smi_probe_misses),
            fast_link_us = n(&self.stats.fast_link_us),
            restore_compute_us = n(&self.stats.restore_compute_us),
            restore_pre_rast_us = n(&self.stats.restore_pre_rast_us),
            restore_frag_us = n(&self.stats.restore_frag_us),
            restore_mono_us = n(&self.stats.restore_mono_us),
            smi_ids = self.smi.len(),
            eds3_enabled = self.device.eds3.any(),
            eds3_depth_clip = self.device.eds3.depth_clip,
            eds3_polygon_mode = self.device.eds3.polygon_mode,
            smi_enabled = self.device.ext_smi.is_some(),
            fast_linking = self.device.gpl_fast_linking,
            gpl_lto = self.device.gpl_lto,
            gpl_lto_live = self.device.gpl_lto_live,
            "Vulkan pipeline stats"
        );
        restore_log::flush(reason);
        if let Some(store) = self.binary_store.get() {
            let s = store.stats();
            tracing::info!(
                reason,
                hits = s.hits,
                misses = s.misses,
                stores = s.stores,
                corrupt = s.corrupt,
                fallbacks = s.fallbacks,
                bytes = s.bytes,
                dir = %store.root().display(),
                "Vulkan pipeline binary store stats"
            );
        }
    }

    pub fn flush_and_stop_workers(&self) -> bool {
        self.shut.run_flush(|| {
            self.ops_gate.stop_and_drain();
            self.lto.shutdown();
            self.log_pipeline_stats("shutdown");
            self.cache_load.join();
            self.pipeline_cache_flush();
            if let Some(store) = self.binary_store.get() {
                let _ = store.sync();
                store.close();
            }
        })
    }

    pub fn destroy_pipelines(&self) -> bool {
        if !self.flush_and_stop_workers() {
            return false;
        }
        self.shut.run_destroy(|| {
            self.private.destroy_all();
            for entry in self.pipelines.drain_all() {
                self.destroy_pipeline_entry(entry);
            }
            self.compute_libs.clear_shared();
            self.vi_libs.clear_shared();
            self.pre_rast_libs.clear_shared();
            self.frag_libs.clear_shared();
            self.frag_out_libs.clear_shared();
            let _ = self.cache.write().unwrap_or_else(|e| e.into_inner()).take();
        })
    }

    pub fn shutdown(&self) {
        if self.flush_and_stop_workers() {
            self.destroy_pipelines();
        }
    }

    #[cfg(test)]
    pub(crate) fn shutdown_coordinator(&self) -> &ShutdownCoordinator {
        &self.shut
    }

    #[allow(dead_code)]
    pub(crate) fn pipeline_parity_info(
        &self,
        id: PipelineId,
    ) -> Option<Arc<ObservedPipelineParity>> {
        self.pipelines
            .with(id, pipeline_id_parts, |e| e.parity.clone())
            .flatten()
    }

    pub(super) fn mark_dirty(&self) {
        if should_mark_dirty(self.in_memory_cache, current_compile_scope(), probe_active()) {
            self.cache_dirty.store(true, Ordering::Release);
        }
    }
}

impl Drop for PipelineManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod shutdown_coordinator_tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    fn on_watchdog_thread(test: impl FnOnce() + Send + 'static) {
        let (done_tx, done_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            test();
            done_tx.send(()).unwrap();
        });
        done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("a re-entered shutdown phase deadlocked on its own thread");
        worker.join().unwrap();
    }

    #[test]
    fn run_flush_reentered_on_the_flushing_thread_returns_instead_of_waiting() {
        on_watchdog_thread(|| {
            let coord = ShutdownCoordinator::new();
            let nested_ran = AtomicBool::new(false);
            let mut nested = None;
            assert!(coord.run_flush(|| {
                nested = Some(coord.run_flush(|| nested_ran.store(true, Ordering::Release)));
            }));
            assert_eq!(nested, Some(false), "the nested flush must refuse, not report a finished flush");
            assert!(!nested_ran.load(Ordering::Acquire), "the nested flush must not run its closure");
            assert!(coord.run_flush(|| panic!("a completed flush must not rerun")));
            let destroyed = AtomicBool::new(false);
            assert!(coord.run_destroy(|| destroyed.store(true, Ordering::Release)), "a clean destroy reports true");
            assert!(destroyed.load(Ordering::Acquire), "the outer flush must leave the coordinator Flushed");
        });
    }

    #[test]
    fn run_destroy_reentered_on_the_owning_thread_returns_instead_of_waiting() {
        on_watchdog_thread(|| {
            let coord = ShutdownCoordinator::new();
            let nested_ran = AtomicBool::new(false);
            let mut in_flush = None;
            assert!(coord.run_flush(|| {
                in_flush = Some(coord.run_destroy(|| nested_ran.store(true, Ordering::Release)));
            }));
            assert_eq!(in_flush, Some(false), "a destroy re-entered inside the flush must report failure");
            assert!(!nested_ran.load(Ordering::Acquire), "destroy must not run inside the flush");
            let mut nested = None;
            assert!(coord.run_destroy(|| {
                nested = Some(coord.run_destroy(|| nested_ran.store(true, Ordering::Release)));
            }), "the outer destroy completes cleanly");
            assert_eq!(nested, Some(false), "a nested destroy must report failure, not a finished destroy");
            assert!(!nested_ran.load(Ordering::Acquire), "a nested destroy must not run its closure");
            assert!(coord.run_destroy(|| panic!("a completed destroy must not rerun")), "an already Destroyed phase reports true");
            assert!(coord.run_flush(|| panic!("a destroyed coordinator reports flushed without rerunning")));
        });
    }

    #[test]
    fn a_waiting_thread_is_not_mistaken_for_the_flush_owner() {
        let coord = Arc::new(ShutdownCoordinator::new());
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let owner = {
            let coord = Arc::clone(&coord);
            std::thread::spawn(move || {
                coord.run_flush(|| {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                })
            })
        };
        entered_rx.recv().unwrap();
        let (waited_tx, waited_rx) = mpsc::channel::<bool>();
        let waiter = {
            let coord = Arc::clone(&coord);
            std::thread::spawn(move || waited_tx.send(coord.run_flush(|| panic!("concurrent flush must not rerun"))).unwrap())
        };
        assert!(waited_rx.recv_timeout(Duration::from_millis(50)).is_err(), "another thread must wait on the owner");
        release_tx.send(()).unwrap();
        assert!(waited_rx.recv_timeout(Duration::from_secs(5)).unwrap(), "the waiter sees the owner's finished flush");
        assert!(owner.join().unwrap());
        waiter.join().unwrap();
    }

    #[test]
    fn run_destroy_panic_records_destroy_failed_and_wakes_waiters() {
        let coord = Arc::new(ShutdownCoordinator::new());
        assert!(coord.run_flush(|| {}));
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let owner = {
            let coord = Arc::clone(&coord);
            std::thread::spawn(move || {
                coord.run_destroy(|| {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    panic!("destroy closure unwinds");
                })
            })
        };
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let (waited_tx, waited_rx) = mpsc::channel::<bool>();
        let waiter_ran = Arc::new(AtomicBool::new(false));
        let waiter = {
            let coord = Arc::clone(&coord);
            let waiter_ran = Arc::clone(&waiter_ran);
            std::thread::spawn(move || {
                waited_tx.send(coord.run_destroy(|| waiter_ran.store(true, Ordering::Release))).unwrap();
            })
        };
        assert!(waited_rx.recv_timeout(Duration::from_millis(50)).is_err(), "the waiter must block on the destroying owner");
        release_tx.send(()).unwrap();
        let waited = waited_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("a panicking destroy must wake its waiters");
        assert!(!waited, "a waiter woken by a failed destroy must report failure");
        assert!(owner.join().is_err(), "the owner's destroy closure panicked");
        waiter.join().unwrap();
        assert!(!waiter_ran.load(Ordering::Acquire), "a failed destroy must not be rerun by a waiter");
        {
            let s = coord.lock();
            assert_eq!(s.phase, ShutPhase::DestroyFailed, "an unwound destroy must not be recorded as Destroyed");
            assert_eq!(s.owner, None, "an unwound destroy must clear its owner");
        }
        let (done_tx, done_rx) = mpsc::channel::<(bool, bool)>();
        let late = {
            let coord = Arc::clone(&coord);
            std::thread::spawn(move || {
                let destroyed = coord.run_destroy(|| panic!("a failed destroy must not rerun"));
                done_tx.send((destroyed, coord.run_flush(|| panic!("a failed destroy must not rerun the flush")))).unwrap();
            })
        };
        let (destroyed, flushed) = done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(!destroyed, "a later destroy after DestroyFailed must keep reporting failure");
        assert!(flushed, "after DestroyFailed the flush stays reported as done");
        late.join().unwrap();
    }
}

#[cfg(test)]
mod parity_pipeline_evidence_tests {
    use super::*;
    use vesuvite_gpu_abi::parity::{CreationPath, PrimitiveIdWriteStatus, ProgramInterface, spv};

    fn sample_output() -> ObservedFragmentOutput {
        let blend_atts = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend_ci = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(false)
            .logic_op(vk::LogicOp::COPY)
            .attachments(&blend_atts)
            .blend_constants([0.25, 0.5, 0.75, 1.0]);
        let ms_ci = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_4)
            .alpha_to_coverage_enable(true)
            .alpha_to_one_enable(false)
            .sample_shading_enable(true)
            .min_sample_shading(0.5);
        ObservedFragmentOutput::from_vk_states(&blend_ci, &blend_atts, &ms_ci)
    }

    #[test]
    fn parity_observed_pipeline_and_gpl_evidence_defaults_and_accessors() {
        let out = Arc::new(sample_output());
        assert_eq!(out.attachments.len(), 1);
        assert!(out.attachments[0].blend_enable);
        assert_eq!(out.attachments[0].src_color_blend_factor, vk::BlendFactor::SRC_ALPHA);
        assert_eq!(out.rasterization_samples, vk::SampleCountFlags::TYPE_4);
        assert!(out.alpha_to_coverage_enable);
        assert!(out.sample_shading_enable);
        assert_eq!(out.min_sample_shading, 0.5);

        let default_lib = GplLib::for_test(vk::Pipeline::from_raw(0x10), false, |_| {});
        assert!(default_lib.observed_output.is_none());
        let observed_lib = default_lib.with_observed_output(Some(Arc::clone(&out)));
        assert_eq!(observed_lib.observed_output.as_ref(), Some(&out));

        let sampler_ci = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::MIRRORED_REPEAT)
            .mip_lod_bias(-0.5)
            .anisotropy_enable(true)
            .max_anisotropy(8.0)
            .compare_enable(true)
            .compare_op(vk::CompareOp::LESS_OR_EQUAL)
            .min_lod(0.0)
            .max_lod(12.0)
            .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
            .unnormalized_coordinates(false);
        let sampler = ObservedSamplerInfo::from_vk(&sampler_ci);
        assert_eq!(sampler.mag_filter, vk::Filter::LINEAR);
        assert_eq!(sampler.min_filter, vk::Filter::NEAREST);
        assert!(sampler.anisotropy_enable);
        assert!(sampler.compare_enable);
        assert!(!sampler.unnormalized_coordinates);

        let dyn_state = DynamicGraphicsState {
            depth_test_enable: true,
            depth_write_enable: true,
            depth_compare_op: vk::CompareOp::GREATER_OR_EQUAL,
            cull_mode: vk::CullModeFlags::BACK,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            ..DynamicGraphicsState::default()
        };
        let gfx = ObservedGraphicsState::from_dynamic(
            Some(Arc::clone(&out)),
            Some(&dyn_state),
            PrimitiveTopologyType::Triangle,
        );
        assert!(gfx.dynamic_state_present);
        assert!(gfx.depth_test_enable);
        assert_eq!(gfx.cull_mode, vk::CullModeFlags::BACK);

        let iface = Arc::new(ProgramInterface {
            version: 0x0001_0500,
            execution_model: spv::exec_model::FRAGMENT,
            entry_function_id: 1,
            entry_name: "main".to_owned(),
            entry_interface_ids: Vec::new(),
            capabilities: Vec::new(),
            execution_modes: Vec::new(),
            reachable_functions: vec![1],
            variables: Vec::new(),
            push_constants: Vec::new(),
            image_decls: Vec::new(),
            image_uses: Vec::new(),
            primitive_id_write: PrimitiveIdWriteStatus::NotRequired,
        });
        let parity = Arc::new(ObservedPipelineParity {
            creation_path: CreationPath::GraphicsLibraries,
            stages: vec![(spv::exec_model::FRAGMENT, Arc::clone(&iface))],
            observed_graphics: Some(gfx),
            static_samplers: vec![(1, 3, sampler)],
        });
        assert_eq!(parity.stage(spv::exec_model::FRAGMENT), Some(&iface));
        assert!(parity.stage(spv::exec_model::VERTEX).is_none());
        assert_eq!(parity.static_sampler(1, 3), Some(&sampler));
        assert!(parity.static_sampler(1, 4).is_none());
        assert!(parity.static_sampler(2, 3).is_none());

        let table = HandleTable::<PipelineEntry>::new();
        let entry = PipelineEntry {
            handle: PipelineHandle::Graphics(Arc::new(OwnedPipeline::for_test(
                vk::Pipeline::from_raw(0x20),
                |_| {},
            ))),
            layout: vk::PipelineLayout::null(),
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            set1: None,
            set2: None,
            is_mesh: false,
            dual_src_blend: false,
            color_attachment_limit: 8,
            strip_cut: IndexStripCut::Disabled,
            dyn_state: Some(dyn_state),
            stored: Mutex::new(Vec::new()),
            mono: None,
            lto: AtomicU8::new(LTO_INELIGIBLE),
            binds: AtomicU32::new(0),
            parity: Some(Arc::clone(&parity)),
        };
        let id = table.insert(make_pipeline_id, entry);
        let fetched = table
            .with(id, pipeline_id_parts, |e| e.parity.clone())
            .flatten()
            .expect("parity arc present");
        assert!(Arc::ptr_eq(&fetched, &parity));
        let stale = PipelineId::from_parts(id.index(), id.generation() + 1);
        assert!(table.with(stale, pipeline_id_parts, |e| e.parity.clone()).is_none());
    }
}
