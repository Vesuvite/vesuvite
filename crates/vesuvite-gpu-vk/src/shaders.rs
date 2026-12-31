use std::collections::{HashMap, HashSet};
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk::{self, Handle as _};
use vesuvite_gpu_abi::{
    BackendError, BackendResult, CardComparePassDesc, CardFetchPassDesc, DetilePassDesc, DxgiFormat,
    FenceHandle, ImageId, IndirectClampParams, RetilePassDesc, RtInstancesPassDesc,
    RtTrianglesPassDesc,
};

use super::device::{StageSubgroupPlan, VkDevice};
use super::pipeline::compute_objects::{ObjectInterface, make_unstored};
use super::program::Program;
use super::resource::{ResourceStore, dxgi_to_vk_format, is_depth_dxgi, vk_format_aspect};

mod depth_extract;
mod dispatch;
mod draw;
pub mod fsr3;
mod init;
mod pipelines;

pub use depth_extract::{depth_extract_dispatches, staged_depth_extract_fallbacks};
pub(crate) use depth_extract::{
    DepthExtractRegion, depth_extract_eligible, inc_staged_depth_extract_fallbacks,
    is_depth_extract_pair,
};

const SPV_INDIRECT_CLAMP: &[u8] = include_bytes!("shaders/indirect_clamp.comp.spv");
const SPV_CARD_COMPARE: &[u8] = include_bytes!("shaders/card_compare.comp.spv");
const SPV_CARD_FETCH: &[u8] = include_bytes!("shaders/card_fetch.comp.spv");
const SPV_DEPTH_PLANE_VERT: &[u8] = include_bytes!("shaders/depth_plane.vert.spv");
const SPV_DEPTH_PLANE_STEPS: &[u8] = include_bytes!("shaders/depth_plane_steps.frag.spv");
const SPV_DEPTH_PLANE_FLOATS: &[u8] = include_bytes!("shaders/depth_plane_floats.frag.spv");
const SPV_DEPTH_EXTRACT_FRAG: &[u8] = include_bytes!("shaders/depth_extract.frag.spv");
const SPV_PRESENT_PLANE_VERT: &[u8] = include_bytes!("shaders/present_plane.vert.spv");
const SPV_PRESENT_PLANE_FRAG: &[u8] = include_bytes!("shaders/present_plane.frag.spv");
const SPV_NIS_SDR: &[u8] = include_bytes!("shaders/nis_sharpen_sdr.comp.spv");
const SPV_NIS_HDR: &[u8] = include_bytes!("shaders/nis_sharpen_hdr.comp.spv");
const SPV_RT_DECODE_INDICES: &[u8] = include_bytes!("shaders/rt_decode_indices.comp.spv");
const SPV_RT_DECODE_POSITIONS: &[u8] = include_bytes!("shaders/rt_decode_positions.comp.spv");
const SPV_RT_BUILD_INSTANCES: &[u8] = include_bytes!("shaders/rt_build_instances.comp.spv");
const SPV_RT_COPY_TRIANGLES: &[u8] = include_bytes!("shaders/rt_copy_triangles.comp.spv");
const SPV_RT_COPY_POOL: &[u8] = include_bytes!("shaders/rt_copy_pool.comp.spv");
pub(super) const SPV_RETILE: &[u8] = include_bytes!("shaders/retile.comp.spv");
pub(super) const SPV_DETILE: &[u8] = include_bytes!("shaders/detile.comp.spv");
const SPV_QUERY_SUM: &[u8] = include_bytes!("shaders/query_sum.comp.spv");

const ENTRY_MAIN: &CStr = c"main";
const RING_SETS: u32 = 4096;
const NIS_BLOCK: u32 = 32;
const RT_MAX_GROUPS: u32 = 65_535;

#[repr(C)]
#[derive(Clone, Copy)]
struct IndirectClampPush {
    src_args_va: u64,
    count_va: u64,
    dst_args_va: u64,
    budget_va: u64,
    kind: u32,
    stride: u32,
    records: u32,
    args_offset: u32,
    has_count: u32,
    count_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CardComparePush {
    now_va: u64,
    hashes_va: u64,
    differs_va: u64,
    first: u32,
    skew: u32,
    size: u32,
    pieces: u32,
    out_at: u32,
    compare: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CardFetchPush {
    now_va: u64,
    differs_va: u64,
    table_va: u64,
    fetched_va: u64,
    first: u32,
    skew: u32,
    size: u32,
    pieces: u32,
    out_at: u32,
    landed: u32,
    slots: u32,
    groups: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PresentPlanePush {
    exposure_mul: f32,
    paper_white_nits: f32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtDecodeIndicesPush {
    src_va: u64,
    dst_va: u64,
    triangles: u32,
    swap: u32,
    bias: u32,
    unused: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtDecodePositionsPush {
    header_va: u64,
    src_va: u64,
    dst_va: u64,
    vertices: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtBuildInstancesPush {
    src_va: u64,
    table_va: u64,
    copies_va: u64,
    out_va: u64,
    misses_va: u64,
    array_va: u64,
    count: u32,
    entries: u32,
    bias: u32,
    unused: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtCopyTrianglesPush {
    vb_va: u64,
    ib_va: u64,
    tf_va: u64,
    out_va: u64,
    triangles: u32,
    first: u32,
    geometry: u32,
    geometries: u32,
    format: u32,
    stride: u32,
    vertices: u32,
    vbias: u32,
    index_size: u32,
    ibias: u32,
    transform: u32,
    tbias: u32,
    threads: u32,
    unused: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtCopyPoolPush {
    pool_va: u64,
    dst_offset: u32,
    src_offset: u32,
    dwords: u32,
    threads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RetilePush {
    src_va: u64,
    dst_va: u64,
    lut_va: u64,
    element_bytes: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
    depth_pitch: u32,
    base: u32,
    slab_bytes: u32,
    pitch_blocks: u32,
    align_log2: u32,
    bl0: u32,
    bl1: u32,
    bl2: u32,
    tail0: u32,
    tail1: u32,
    tail2: u32,
    thick: u32,
    linear: u32,
}

const _: () = assert!(std::mem::size_of::<RetilePush>() == 96);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DetilePush {
    pub(super) src_va: u64,
    pub(super) dst_va: u64,
    pub(super) lut_va: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: u32,
    pub(super) row_pitch: u32,
    pub(super) depth_pitch: u32,
    pub(super) base: u32,
    pub(super) slab_bytes: u32,
    pub(super) pitch_blocks: u32,
    pub(super) units_x: u32,
    pub(super) groups_x: u32,
    pub(super) shape: u32,
    pub(super) tail0: u32,
    pub(super) tail1: u32,
    pub(super) tail2: u32,
}

const _: () = assert!(std::mem::size_of::<DetilePush>() == 80);

#[repr(C)]
#[derive(Clone, Copy)]
struct QuerySumPush {
    dst_va: u64,
    add_va: u64,
    count: u32,
    unused: u32,
}

const _: () = assert!(std::mem::size_of::<QuerySumPush>() == 24);

pub(crate) struct ComputePass {
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) program: Program,
}

type Signal = (FenceHandle, u64);

#[derive(Clone, Copy, Default)]
struct RingSlot {
    owner: u64,
    done_at: Option<Signal>,
}

/// Which ring slots each recording command buffer holds, and the submit each slot was last read by.
#[derive(Default)]
struct RingLeases {
    slots: Vec<RingSlot>,
    cursor: usize,
    by_cb: HashMap<u64, Vec<u32>>,
}

impl RingLeases {
    fn new(len: usize) -> Self {
        Self { slots: vec![RingSlot::default(); len], ..Self::default() }
    }

    fn scan(&self, n: usize, mut fits: impl FnMut(&RingSlot) -> bool) -> Vec<u32> {
        let len = self.slots.len();
        (0..len)
            .map(|i| (self.cursor + i) % len)
            .filter(|&i| fits(&self.slots[i]))
            .take(n)
            .map(|i| i as u32)
            .collect()
    }

    /// Hands `n` slots to `owner`: free ones whose last reader is done, else those of finished recordings, which are revoked.
    fn take(&mut self, owner: u64, n: usize, done: &mut dyn FnMut(Signal) -> bool, revoked: &mut Vec<u64>) -> Option<Vec<u32>> {
        if n == 0 || n > self.slots.len() {
            return None;
        }
        let mut free = |s: &RingSlot| s.owner == 0 && s.done_at.is_none_or(&mut *done);
        let mut got = self.scan(n, &mut free);
        if got.len() < n {
            let finished: Vec<u64> = self
                .slots
                .iter()
                .filter(|s| s.owner != 0 && s.owner != owner && s.done_at.is_some_and(&mut *done))
                .map(|s| s.owner)
                .collect();
            for old in finished {
                if let Some(idxs) = self.by_cb.remove(&old) {
                    idxs.iter().for_each(|&i| self.slots[i as usize].owner = 0);
                    revoked.push(old);
                }
            }
            got = self.scan(n, |s| s.owner == 0 && s.done_at.is_none_or(&mut *done));
        }
        if got.len() < n {
            return None;
        }
        for &i in &got {
            self.slots[i as usize] = RingSlot { owner, done_at: None };
        }
        self.cursor = (*got.last()? as usize + 1) % self.slots.len();
        self.by_cb.entry(owner).or_default().extend_from_slice(&got);
        Some(got)
    }

    /// Hands one slot to `owner`, and never one of another recording, finished or not: that one may just have been admitted to run again, with its new submit not noted here yet.
    fn take_released(&mut self, owner: u64, done: &mut dyn FnMut(Signal) -> bool) -> Option<u32> {
        let slot = self.scan(1, |s| s.owner == 0 && s.done_at.is_none_or(&mut *done)).pop()?;
        self.slots[slot as usize] = RingSlot { owner, done_at: None };
        self.cursor = (slot as usize + 1) % self.slots.len();
        self.by_cb.entry(owner).or_default().push(slot);
        Some(slot)
    }

    /// `owner` recorded nothing that reads `slots`: they are free at once. Its other slots stay.
    fn give_back(&mut self, owner: u64, slots: &[u32]) {
        let Some(held) = self.by_cb.get_mut(&owner) else { return };
        held.retain(|slot| !slots.contains(slot));
        if held.is_empty() {
            self.by_cb.remove(&owner);
        }
        for &i in slots {
            let slot = &mut self.slots[i as usize];
            if slot.owner == owner {
                *slot = RingSlot::default();
            }
        }
    }

    /// The submits still reading free slots, latest value per fence: waiting for them frees the ring.
    fn unowned_pending(&self) -> Vec<Signal> {
        let mut out: Vec<Signal> = Vec::new();
        for (f, v) in self.slots.iter().filter(|s| s.owner == 0).filter_map(|s| s.done_at) {
            match out.iter_mut().find(|(of, _)| *of == f) {
                Some(e) => e.1 = e.1.max(v),
                None => out.push((f, v)),
            }
        }
        out
    }

    fn submitted(&mut self, owner: u64, sig: Signal) {
        if let Some(idxs) = self.by_cb.get(&owner) {
            idxs.iter().for_each(|&i| self.slots[i as usize].done_at = Some(sig));
        }
    }

    fn released(&mut self, owner: u64) {
        if let Some(idxs) = self.by_cb.remove(&owner) {
            idxs.iter().for_each(|&i| self.slots[i as usize].owner = 0);
        }
    }
}

struct DescriptorRing {
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    sets: Vec<vk::DescriptorSet>,
    leases: Mutex<RingLeases>,
}

pub struct InternalShaders {
    device: Arc<VkDevice>,
    linear_sampler: vk::Sampler,
    indirect_clamp: ComputePass,
    card_compare: ComputePass,
    card_fetch: ComputePass,
    rt_decode_indices: ComputePass,
    rt_decode_positions: ComputePass,
    rt_build_instances: ComputePass,
    rt_copy_triangles: ComputePass,
    rt_copy_pool: ComputePass,
    retile: ComputePass,
    detile: ComputePass,
    query_sum: ComputePass,
    nis_ring: DescriptorRing,
    nis_layout: vk::PipelineLayout,
    nis_sdr: Program,
    nis_hdr: Program,
    present_ring: DescriptorRing,
    present_layout: vk::PipelineLayout,
    present_vert: vk::ShaderModule,
    present_frag: vk::ShaderModule,
    present_pipelines: Mutex<HashMap<(vk::Format, bool), vk::Pipeline>>,
    depth_ring: DescriptorRing,
    depth_layout: vk::PipelineLayout,
    depth_vert: vk::ShaderModule,
    depth_steps_frag: vk::ShaderModule,
    depth_floats_frag: vk::ShaderModule,
    depth_pipelines: Mutex<HashMap<(vk::Format, bool), vk::Pipeline>>,
    extract_ring: DescriptorRing,
    extract_layout: vk::PipelineLayout,
    extract_frag: vk::ShaderModule,
    extract_d32: Option<vk::Pipeline>,
    extract_d32s8: Option<vk::Pipeline>,
    fsr3: OnceLock<BackendResult<fsr3::Fsr3Programs>>,
    revoked: Mutex<HashSet<u64>>,
    torn_down: AtomicBool,
}

unsafe impl Send for InternalShaders {}
unsafe impl Sync for InternalShaders {}

fn vk_err(context: &str, err: vk::Result) -> BackendError {
    BackendError::Driver {
        code: i64::from(err.as_raw()),
        message: format!("{context}: {err:?}"),
    }
}

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub(crate) fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), size_of::<T>()) }
}

fn create_shader_module(raw: &ash::Device, bytes: &[u8]) -> BackendResult<vk::ShaderModule> {
    let words = spv_words(bytes);
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    unsafe { raw.create_shader_module(&info, None) }.map_err(|e| vk_err("create_shader_module", e))
}

pub(crate) fn create_bda_compute_pass(
    device: &VkDevice,
    spv: &[u8],
    push_size: u32,
) -> BackendResult<ComputePass> {
    let raw = &device.raw;
    let range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_size);
    let layout_info =
        vk::PipelineLayoutCreateInfo::default().push_constant_ranges(std::slice::from_ref(&range));
    let layout = unsafe { raw.create_pipeline_layout(&layout_info, None) }
        .map_err(|e| vk_err("create_pipeline_layout", e))?;
    let made = create_compute_with_layout(device, "a pass by address", spv, layout, ObjectInterface { sets: &[], push: range }, true);
    match made {
        Ok(program) => Ok(ComputePass { layout, program }),
        Err(e) => {
            unsafe { raw.destroy_pipeline_layout(layout, None) };
            Err(e)
        }
    }
}

/// One of our own compute programs. `beside_buffers`: descriptor buffer offsets may be bound while it runs.
fn create_compute_with_layout(
    device: &VkDevice,
    name: &str,
    spv: &[u8],
    layout: vk::PipelineLayout,
    interface: ObjectInterface<'_>,
    beside_buffers: bool,
) -> BackendResult<Program> {
    if let Some(made) = make_unstored(device, name, &spv_words(spv), interface, StageSubgroupPlan::default()) {
        return made;
    }
    device.allow_compute_pipeline(name)?;
    let raw = &device.raw;
    let module = create_shader_module(raw, spv)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(ENTRY_MAIN);
    // No set layouts, yet descriptor-buffer offsets stay bound at set 0 during dispatch; flag satisfies VUID-vkCmdDispatch-None-08117.
    let desc_flags = if beside_buffers && device.binds_buffers() {
        vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
    } else {
        vk::PipelineCreateFlags::empty()
    };
    let pipe_info = vk::ComputePipelineCreateInfo::default()
        .flags(desc_flags)
        .stage(stage)
        .layout(layout);
    let result = unsafe {
        raw.create_compute_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&pipe_info),
            None,
        )
    };
    unsafe { raw.destroy_shader_module(module, None) };
    result.map(|p| p[0].into()).map_err(|(_, e)| vk_err("create_compute_pipelines", e))
}

fn create_descriptor_ring(
    device: &VkDevice,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
    pool_sizes: &[vk::DescriptorPoolSize],
) -> BackendResult<DescriptorRing> {
    let raw = &device.raw;
    let mut bind_flag = vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
    if device.has_update_unused_while_pending {
        bind_flag |= vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
    }
    let binding_flags = vec![bind_flag; bindings.len()];
    let mut flags_info =
        vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
    let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
        .bindings(bindings)
        .push_next(&mut flags_info);
    let set_layout = unsafe { raw.create_descriptor_set_layout(&layout_info, None) }
        .map_err(|e| vk_err("create_descriptor_set_layout", e))?;
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
        .max_sets(RING_SETS)
        .pool_sizes(pool_sizes);
    let pool = unsafe { raw.create_descriptor_pool(&pool_info, None) }
        .map_err(|e| vk_err("create_descriptor_pool", e))?;
    let layouts = vec![set_layout; RING_SETS as usize];
    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    let sets = unsafe { raw.allocate_descriptor_sets(&alloc_info) }
        .map_err(|e| vk_err("allocate_descriptor_sets", e))?;
    Ok(DescriptorRing {
        pool,
        set_layout,
        leases: Mutex::new(RingLeases::new(sets.len())),
        sets,
    })
}

const RING_WAIT_NS: u64 = 5_000_000_000;

impl InternalShaders {
    fn rings(&self) -> impl Iterator<Item = &DescriptorRing> {
        let ours = [&self.nis_ring, &self.present_ring, &self.depth_ring, &self.extract_ring];
        ours.into_iter().chain(self.fsr3_if_made().into_iter().flat_map(fsr3::Fsr3Programs::rings))
    }

    fn signal_done(&self, (fence, value): Signal) -> bool {
        self.device.diag.is_device_lost()
            || crate::vk_backend::fence_progress(&self.device, fence).is_some_and(|reached| reached >= value)
    }

    /// `n` sets of `ring` for recording into `cmd`, none of them still read by a submit in flight.
    fn lease_sets(&self, ring: &DescriptorRing, cmd: vk::CommandBuffer, n: usize) -> Option<Vec<vk::DescriptorSet>> {
        let owner = cmd.as_raw();
        let mut revoked = Vec::new();
        let mut leases = ring.leases.lock().unwrap_or_else(|e| e.into_inner());
        let mut got = leases.take(owner, n, &mut |sig| self.signal_done(sig), &mut revoked);
        if got.is_none() {
            for (fence, value) in leases.unowned_pending() {
                if !matches!(self.device.fence_wait_cpu(fence, value, RING_WAIT_NS), Ok(true)) {
                    break;
                }
            }
            got = leases.take(owner, n, &mut |sig| self.signal_done(sig), &mut revoked);
        }
        drop(leases);
        if !revoked.is_empty() {
            self.revoked.lock().unwrap_or_else(|e| e.into_inner()).extend(revoked);
        }
        Some(got?.into_iter().map(|i| ring.sets[i as usize]).collect())
    }

    fn lease_set(&self, ring: &DescriptorRing, cmd: vk::CommandBuffer, pass: &str) -> Option<vk::DescriptorSet> {
        let set = self.lease_sets(ring, cmd, 1).map(|v| v[0]);
        if set.is_none() {
            tracing::warn!(target: "vesuvite_gpu_vk::shaders", pass, "internal descriptor ring: every set is held by a recording or a submit in flight; pass skipped");
        }
        set
    }

    /// `cmd` was submitted and signals `sig` when done: its ring sets stay unreused until then.
    pub(crate) fn ring_submitted(&self, cmd: vk::CommandBuffer, sig: Signal) {
        for ring in self.rings() {
            ring.leases.lock().unwrap_or_else(|e| e.into_inner()).submitted(cmd.as_raw(), sig);
        }
    }

    /// `cmd` is reset or destroyed: its ring sets free once their last submit is done.
    pub(crate) fn ring_released(&self, cmd: vk::CommandBuffer) {
        for ring in self.rings() {
            ring.leases.lock().unwrap_or_else(|e| e.into_inner()).released(cmd.as_raw());
        }
        self.revoked.lock().unwrap_or_else(|e| e.into_inner()).remove(&cmd.as_raw());
    }

    /// Whether `cmd`'s ring sets were handed to another recording after its submit finished, so it cannot run again.
    pub(crate) fn ring_revoked(&self, cmd: vk::CommandBuffer) -> bool {
        self.revoked.lock().unwrap_or_else(|e| e.into_inner()).contains(&cmd.as_raw())
    }
}

impl Drop for InternalShaders {
    fn drop(&mut self) {
        self.device.wait_idle();
        self.destroy_vk_children();
    }
}

impl InternalShaders {
    // Idempotent (`torn_down` guards the plain handles); the device must be idle and alive, so it runs before vkDestroyDevice and from Drop.
    pub(crate) fn destroy_vk_children(&self) {
        let Some(_alive) = self.device.try_live_read() else {
            return;
        };
        if self.torn_down.swap(true, Ordering::AcqRel) {
            return;
        }
        let raw = &self.device.raw;
        unsafe {
            for pass in [
                &self.indirect_clamp,
                &self.card_compare,
                &self.card_fetch,
                &self.rt_decode_indices,
                &self.rt_decode_positions,
                &self.rt_build_instances,
                &self.rt_copy_triangles,
                &self.rt_copy_pool,
                &self.retile,
                &self.detile,
                &self.query_sum,
            ] {
                self.device.destroy_program(pass.program);
                raw.destroy_pipeline_layout(pass.layout, None);
            }
            self.device.destroy_program(self.nis_sdr);
            self.device.destroy_program(self.nis_hdr);
            raw.destroy_pipeline_layout(self.nis_layout, None);
            raw.destroy_descriptor_pool(self.nis_ring.pool, None);
            raw.destroy_descriptor_set_layout(self.nis_ring.set_layout, None);
            if let Ok(mut map) = self.present_pipelines.lock() {
                for (_, pipe) in map.drain() {
                    raw.destroy_pipeline(pipe, None);
                }
            }
            raw.destroy_shader_module(self.present_vert, None);
            raw.destroy_shader_module(self.present_frag, None);
            raw.destroy_pipeline_layout(self.present_layout, None);
            raw.destroy_descriptor_pool(self.present_ring.pool, None);
            raw.destroy_descriptor_set_layout(self.present_ring.set_layout, None);
            if let Ok(mut map) = self.depth_pipelines.lock() {
                for (_, pipe) in map.drain() {
                    raw.destroy_pipeline(pipe, None);
                }
            }
            raw.destroy_shader_module(self.depth_vert, None);
            raw.destroy_shader_module(self.depth_steps_frag, None);
            raw.destroy_shader_module(self.depth_floats_frag, None);
            raw.destroy_pipeline_layout(self.depth_layout, None);
            raw.destroy_descriptor_pool(self.depth_ring.pool, None);
            raw.destroy_descriptor_set_layout(self.depth_ring.set_layout, None);
            for pipe in [self.extract_d32, self.extract_d32s8].into_iter().flatten() {
                raw.destroy_pipeline(pipe, None);
            }
            raw.destroy_shader_module(self.extract_frag, None);
            raw.destroy_pipeline_layout(self.extract_layout, None);
            raw.destroy_descriptor_pool(self.extract_ring.pool, None);
            raw.destroy_descriptor_set_layout(self.extract_ring.set_layout, None);
            self.destroy_fsr3();
            raw.destroy_sampler(self.linear_sampler, None);
        }
    }
}

#[cfg(test)]
mod ring_lease_tests {
    use super::{RingLeases, Signal};
    use vesuvite_gpu_abi::FenceHandle;

    fn sig(v: u64) -> Signal {
        (FenceHandle::from_parts(1, 1), v)
    }

    #[test]
    fn slots_read_by_a_pending_submit_are_not_reused() {
        let mut r = RingLeases::new(4);
        let mut revoked = Vec::new();
        let a = r.take(10, 4, &mut |_| true, &mut revoked).unwrap();
        r.submitted(10, sig(5));
        r.released(10);
        assert!(r.take(11, 1, &mut |s| s.1 <= 4, &mut revoked).is_none());
        assert_eq!(r.unowned_pending(), vec![sig(5)]);
        let b = r.take(11, 2, &mut |s| s.1 <= 5, &mut revoked).unwrap();
        assert_eq!(b, a[..2].to_vec());
        assert!(revoked.is_empty());
    }

    #[test]
    fn a_recording_keeps_its_slots_until_released() {
        let mut r = RingLeases::new(2);
        let mut revoked = Vec::new();
        r.take(10, 2, &mut |_| true, &mut revoked).unwrap();
        assert!(r.take(11, 1, &mut |_| true, &mut revoked).is_none(), "unsubmitted recording is never revoked");
        r.submitted(10, sig(3));
        assert!(r.take(11, 1, &mut |s| s.1 < 3, &mut revoked).is_none(), "pending submit is never revoked");
        r.released(10);
        assert_eq!(r.take(11, 2, &mut |_| true, &mut revoked).unwrap().len(), 2);
        assert!(revoked.is_empty());
    }

    #[test]
    fn a_finished_unreset_recording_is_revoked_under_pressure() {
        let mut r = RingLeases::new(2);
        let mut revoked = Vec::new();
        r.take(10, 2, &mut |_| true, &mut revoked).unwrap();
        r.submitted(10, sig(3));
        assert_eq!(r.take(11, 2, &mut |_| true, &mut revoked).unwrap().len(), 2);
        assert_eq!(revoked, vec![10]);
        r.submitted(10, sig(9));
        assert!(r.slots.iter().all(|s| s.owner == 11 && s.done_at.is_none()), "a revoked recording no longer stamps slots");
    }

    #[test]
    fn oversize_or_empty_requests_take_nothing() {
        let mut r = RingLeases::new(2);
        let mut revoked = Vec::new();
        assert!(r.take(10, 0, &mut |_| true, &mut revoked).is_none());
        assert!(r.take(10, 3, &mut |_| true, &mut revoked).is_none());
    }
}
