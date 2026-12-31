use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::{CStr, CString};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use ash::vk::{self, Handle as _};
use vesuvite_gpu_abi::{
    BackendError, BackendResult, DeviceCapabilities, FenceHandle, MAX_VIEW_SLOTS_PORTABLE,
    MAX_VIEW_SLOTS_UNCAPPED, QueueKind, ReservationBook, ShaderTarget, SubmitReservation,
};

use super::diag::{BreadcrumbTracker, GpuBusyTracker};
use super::handles::HandleTable;
use super::instance::VkInstance;
use super::resource::TexelStarts;

mod accessors;
mod compute_form;
mod fence_read;
pub(crate) use fence_read::{FenceRead, tell_failed_query};
mod final_form;
mod forms;
pub(crate) use compute_form::{ComputeObjects, PlainRobustness};
mod creation;
mod driver_floats;
pub use driver_floats::keep_driver_answers_in;
mod first_card;
mod taken;
mod hang_bound;
mod hang_dump;
mod hang_fault;
mod hang_submits;
mod helpers;
pub(crate) mod pipeline_binary;
pub(crate) mod submit_clock;
pub(crate) mod submit_counts;
pub(crate) mod submit_parts;
#[cfg(test)]
mod tests;

pub use first_card::FirstCard;
use helpers::*;
use pipeline_binary::{
    DevicePipelineBinaryInternalCacheControlKHR, KHR_PIPELINE_BINARY_NAME,
    PhysicalDevicePipelineBinaryFeaturesKHR, PhysicalDevicePipelineBinaryPropertiesKHR,
    PipelineBinaryCaps, PipelineBinaryDevice,
};

const KHR_MAINTENANCE8_NAME: &CStr = c"VK_KHR_maintenance8";
const STYPE_MAINTENANCE8_FEATURES_KHR: vk::StructureType = vk::StructureType::from_raw(1000574000);
const KHR_MAINTENANCE11_NAME: &CStr = c"VK_KHR_maintenance11";
const STYPE_MAINTENANCE11_FEATURES_KHR: vk::StructureType = vk::StructureType::from_raw(1000657000);

#[allow(dead_code)]
#[repr(C)]
struct PhysicalDeviceMaintenance8FeaturesKHR {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    maintenance8: vk::Bool32,
}

impl Default for PhysicalDeviceMaintenance8FeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: STYPE_MAINTENANCE8_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            maintenance8: vk::FALSE,
        }
    }
}

unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceMaintenance8FeaturesKHR {}
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceMaintenance8FeaturesKHR {}

#[allow(dead_code)]
#[repr(C)]
struct PhysicalDeviceMaintenance11FeaturesKHR {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    maintenance11: vk::Bool32,
}

impl Default for PhysicalDeviceMaintenance11FeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: STYPE_MAINTENANCE11_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            maintenance11: vk::FALSE,
        }
    }
}

unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceMaintenance11FeaturesKHR {}
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceMaintenance11FeaturesKHR {}

#[allow(unused_imports)]
pub(crate) use accessors::{
    QfotBarrier, QfotRange, QfotResourceId, QfotSubmission, QfotSubmitId, QfotSubmitMode,
    QfotTimelineOp, QfotTracker, SparseBridgeWaitCache, extract_sparse_timeline_waits,
    qfot_mode_for_nested_init,
};
pub(crate) use helpers::depth_bias_representation_info;
pub use helpers::parse_desc_buffer_env;
#[doc(hidden)]
pub use helpers::{CapabilityFacts, detect_host_isa_rdna2_aco, publish_capability_facts};
#[doc(hidden)]
pub use pipeline_binary::{DeviceIdentity, GlobalPipelineKey, identity_from_vk};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DescSizes {
    pub sampler: usize,
    pub sampled_image: usize,
    pub storage_image: usize,
    pub uniform_texel: usize,
    pub storage_texel: usize,
    pub storage_buffer: usize,
    pub uniform_buffer: usize,
    pub accel: usize,
}

// Descriptor byte sizes; the robust_* variants apply when robustBufferAccess is enabled.
pub fn desc_sizes_from_props(
    props: &vk::PhysicalDeviceDescriptorBufferPropertiesEXT,
    robust: bool,
) -> DescSizes {
    let pick = |plain: usize, robust_size: usize| if robust { robust_size } else { plain };
    DescSizes {
        sampler: props.sampler_descriptor_size,
        sampled_image: props.sampled_image_descriptor_size,
        storage_image: props.storage_image_descriptor_size,
        uniform_texel: pick(
            props.uniform_texel_buffer_descriptor_size,
            props.robust_uniform_texel_buffer_descriptor_size,
        ),
        storage_texel: pick(
            props.storage_texel_buffer_descriptor_size,
            props.robust_storage_texel_buffer_descriptor_size,
        ),
        storage_buffer: pick(
            props.storage_buffer_descriptor_size,
            props.robust_storage_buffer_descriptor_size,
        ),
        uniform_buffer: pick(
            props.uniform_buffer_descriptor_size,
            props.robust_uniform_buffer_descriptor_size,
        ),
        accel: props.acceleration_structure_descriptor_size,
    }
}

// Smallest non-zero value of `base` and `limits`; zero means "not reported", and 0 comes back when nothing is reported.
pub(crate) fn min_nonzero_limit(base: u32, limits: &[u32]) -> u32 {
    std::iter::once(base)
        .chain(limits.iter().copied())
        .filter(|&l| l > 0)
        .min()
        .unwrap_or(0)
}

pub(crate) fn desc_buffer_status(
    want: bool,
    has_extension: bool,
    has_feature: bool,
) -> &'static str {
    match (want, has_extension, has_feature) {
        (false, ..) => "off(VSV_VK_DESC_BUFFER=0)",
        (true, false, _) => "off(VK_EXT_descriptor_buffer missing)",
        (true, true, false) => "off(descriptorBuffer feature unsupported)",
        (true, true, true) => "on",
    }
}

pub struct DescBufferCaps {
    pub ext: ash::ext::descriptor_buffer::Device,
    pub offset_alignment: u64,
    pub max_resource_range: u64,
    pub max_sampler_range: u64,
    pub resource_space: u64,
    pub sampler_space: u64,
    pub combined_space: u64,
    pub max_bindings: u32,
    pub max_embedded_sampler_bindings: u32,
    pub max_embedded_samplers: u32,
    pub sizes: DescSizes,
}

impl DescBufferCaps {
    pub(crate) fn from_props(
        ext: ash::ext::descriptor_buffer::Device,
        props: &vk::PhysicalDeviceDescriptorBufferPropertiesEXT,
        robust: bool,
    ) -> Self {
        Self {
            ext,
            offset_alignment: props.descriptor_buffer_offset_alignment,
            max_resource_range: props.max_resource_descriptor_buffer_range,
            max_sampler_range: props.max_sampler_descriptor_buffer_range,
            resource_space: props.resource_descriptor_buffer_address_space_size,
            sampler_space: props.sampler_descriptor_buffer_address_space_size,
            combined_space: props.descriptor_buffer_address_space_size,
            max_bindings: props.max_descriptor_buffer_bindings,
            max_embedded_sampler_bindings: props.max_embedded_immutable_sampler_bindings,
            max_embedded_samplers: props.max_embedded_immutable_samplers,
            sizes: desc_sizes_from_props(props, robust),
        }
    }
}

// Non-UAB [sampled-image/2, storage-image/2, storage-buffer] caps; 0 means unreported.
pub(crate) fn non_uab_view_limits(limits: &vk::PhysicalDeviceLimits) -> [u32; 3] {
    [
        limits
            .max_per_stage_descriptor_sampled_images
            .min(limits.max_descriptor_set_sampled_images)
            / 2,
        limits
            .max_per_stage_descriptor_storage_images
            .min(limits.max_descriptor_set_storage_images)
            / 2,
        limits
            .max_per_stage_descriptor_storage_buffers
            .min(limits.max_descriptor_set_storage_buffers),
    ]
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Eds3Caps {
    pub depth_clip: bool,
    pub polygon_mode: bool,
}

impl Eds3Caps {
    pub const fn any(self) -> bool {
        self.depth_clip || self.polygon_mode
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DepthBiasControlCaps {
    pub depth_bias_control: bool,
    pub force_unorm: bool,
    pub float_representation: bool,
    pub exact: bool,
}

impl DepthBiasControlCaps {
    pub const fn active(self) -> bool {
        self.depth_bias_control && (self.exact || self.force_unorm)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BorderColorSwizzleCaps {
    pub border_color_swizzle: bool,
    pub from_image: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SubgroupSizeControlCaps {
    pub subgroup_size_control: bool,
    pub compute_full_subgroups: bool,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_compute_workgroup_subgroups: u32,
    pub required_subgroup_size_stages: vk::ShaderStageFlags,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageSubgroupPlan {
    pub required_subgroup_size: Option<u32>,
    pub require_full_subgroups: bool,
}

/// Which combined depth-stencil formats the device can render to; RADV has no D24S8 and NVIDIA no D16S8.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DepthStencilFormats {
    pub d24s8: bool,
    pub d16s8: bool,
    pub d32s8: bool,
}

impl DepthStencilFormats {
    pub(crate) fn from_features(
        d24s8: vk::FormatFeatureFlags,
        d16s8: vk::FormatFeatureFlags,
        d32s8: vk::FormatFeatureFlags,
    ) -> Self {
        let attachable = |f: vk::FormatFeatureFlags| f.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT);
        Self { d24s8: attachable(d24s8), d16s8: attachable(d16s8), d32s8: attachable(d32s8) }
    }

    pub(crate) fn query(instance: &VkInstance) -> Self {
        let optimal = |format| unsafe {
            instance
                .instance
                .get_physical_device_format_properties(instance.physical_device, format)
                .optimal_tiling_features
        };
        Self::from_features(
            optimal(vk::Format::D24_UNORM_S8_UINT),
            optimal(vk::Format::D16_UNORM_S8_UINT),
            optimal(vk::Format::D32_SFLOAT_S8_UINT),
        )
    }

    pub const fn any(self) -> bool {
        self.d24s8 || self.d16s8 || self.d32s8
    }
}

pub struct QueueSlot {
    pub family: u32,
    pub index: u32,
    queue: Mutex<vk::Queue>,
}

/// A destroyed fence's last counter value by fence index: (generation, value).
#[derive(Default)]
struct Tombs(HashMap<u32, (u32, u64)>);

impl Tombs {
    fn bury(&mut self, fence: FenceHandle, value: u64) {
        self.0.insert(fence.index(), (fence.generation(), value));
    }

    fn value(&self, fence: FenceHandle) -> Option<u64> {
        let &(generation, value) = self.0.get(&fence.index())?;
        match generation.wrapping_sub(fence.generation()) as i32 {
            0 => Some(value),
            // A later generation was destroyed after this one, whose batches had all finished (VUID-vkDestroySemaphore-semaphore-05149).
            1.. => Some(u64::MAX),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BatchState {
    Pending,
    Submitted(Option<(FenceHandle, u64)>),
    Reached,
}

/// One batch on a host queue: its serial, the contiguous returned serial before it began, and its state.
struct Batch {
    serial: u64,
    begun_after: u64,
    state: BatchState,
}

/// A host queue's batches numbered in the order their tickets were reserved ([`vesuvite_gpu_abi::HostBackend::submitted_values`]).
#[derive(Default)]
struct QueueLine {
    submitted: u64,
    returned: u64,
    completed: u64,
    /// Every batch at or below it finished: a reached signal covers what returned before its submit began.
    covered: u64,
    batches: VecDeque<Batch>,
}

impl QueueLine {
    fn reserve(&mut self) -> u64 {
        let begun_after = self.returned;
        self.submitted += 1;
        let serial = self.submitted;
        self.batches.push_back(Batch { serial, begun_after, state: BatchState::Pending });
        serial
    }

    fn batch_mut(&mut self, serial: u64) -> Option<&mut Batch> {
        let idx = usize::try_from(serial.checked_sub(self.completed + 1)?).ok()?;
        let batch = self.batches.get_mut(idx)?;
        debug_assert_eq!(batch.serial, serial);
        Some(batch)
    }

    fn advance_returned(&mut self) {
        let mut next = self.returned + 1;
        while next <= self.submitted {
            if next > self.completed {
                let Some(batch) = self.batch_mut(next) else {
                    break;
                };
                if matches!(batch.state, BatchState::Pending) {
                    break;
                }
            }
            self.returned = next;
            next += 1;
        }
    }

    fn commit(&mut self, serial: u64, signal: Option<(FenceHandle, u64)>) {
        if let Some(batch) = self.batch_mut(serial) {
            batch.state = BatchState::Submitted(signal);
        }
        self.advance_returned();
    }

    fn cancel(&mut self, serial: u64) {
        if let Some(batch) = self.batch_mut(serial) {
            batch.state = BatchState::Reached;
        }
        self.advance_returned();
        self.pop_completed();
    }

    fn pop_completed(&mut self) {
        while let Some(front) = self.batches.front()
            && (matches!(front.state, BatchState::Reached)
                || (!matches!(front.state, BatchState::Pending) && front.serial <= self.covered))
        {
            self.completed = front.serial;
            self.batches.pop_front();
        }
    }

    /// The serial up to which every batch finished; a signal whose fence `progress` does not know is in flight.
    fn advance(&mut self, progress: &mut impl FnMut(FenceHandle) -> Option<u64>) -> u64 {
        for batch in self.batches.iter_mut() {
            if let BatchState::Submitted(Some((fence, value))) = batch.state
                && progress(fence).is_some_and(|reached| reached >= value)
            {
                batch.state = BatchState::Reached;
                self.covered = self.covered.max(batch.begun_after);
            }
        }
        self.pop_completed();
        self.completed
    }

    /// The device is lost: nothing more will finish, and nothing may wait for it.
    fn lose(&mut self) -> u64 {
        self.batches.clear();
        self.completed = self.submitted;
        self.covered = self.submitted;
        self.returned = self.submitted;
        self.completed
    }
}

/// Per `QueueKind` slot `[gfx, compute, copy]`, the first slot on the same `VkQueue` as it.
fn queue_owner(queues: [(u32, u32); 3]) -> [usize; 3] {
    std::array::from_fn(|slot| queues.iter().position(|q| *q == queues[slot]).unwrap_or(slot))
}

static NEXT_FENCE_BOOK_ID: AtomicU64 = AtomicU64::new(1);

/// A device's destroyed fences and its host queues' batch lines, by slot `[gfx, compute, copy]`.
struct FenceBook {
    id: u64,
    tombs: Mutex<Tombs>,
    /// The first slot on the same `VkQueue` as each slot: its line is that slot's.
    owner: [usize; 3],
    lines: [Mutex<QueueLine>; 3],
}

impl FenceBook {
    fn new(owner: [usize; 3]) -> Self {
        Self {
            id: NEXT_FENCE_BOOK_ID.fetch_add(1, Ordering::Relaxed),
            tombs: Mutex::default(),
            owner,
            lines: Default::default(),
        }
    }

    fn for_queues(queues: [&QueueSlot; 3]) -> Arc<Self> {
        Arc::new(Self::new(queue_owner(queues.map(|q| (q.family, q.index)))))
    }

    fn reserve_token(self: &Arc<Self>, queue: QueueKind) -> SubmitReservation {
        let line = self.owner[queue as usize];
        let serial = self.lines[line].lock().unwrap_or_else(|e| e.into_inner()).reserve();
        let book: Arc<dyn ReservationBook> = Arc::clone(self) as Arc<dyn ReservationBook>;
        SubmitReservation::new(book, queue, line as u8, serial)
    }

    fn line(&self, queue: QueueKind) -> MutexGuard<'_, QueueLine> {
        self.lines[self.owner[queue as usize]].lock().unwrap_or_else(|e| e.into_inner())
    }

    fn values(&self, mut read: impl FnMut(&mut QueueLine) -> u64) -> [u64; 3] {
        let mut by_line = [None; 3];
        std::array::from_fn(|slot| {
            let owner = self.owner[slot];
            *by_line[owner]
                .get_or_insert_with(|| read(&mut self.lines[owner].lock().unwrap_or_else(|e| e.into_inner())))
        })
    }

    fn tombs(&self) -> MutexGuard<'_, Tombs> {
        self.tombs.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn reserve(&self, queue: QueueKind) -> BatchTicket<'_> {
        let serial = self.line(queue).reserve();
        BatchTicket { book: self, queue, serial, armed: true }
    }
}

impl ReservationBook for FenceBook {
    fn book_id(&self) -> u64 {
        self.id
    }

    fn commit(&self, line: u8, serials: &[u64], tracked: Option<(FenceHandle, u64)>) {
        let Some(slot) = self.lines.get(line as usize) else {
            debug_assert!(false, "ReservationBook::commit line {line} out of range");
            return;
        };
        let mut qline = slot.lock().unwrap_or_else(|e| e.into_inner());
        for &serial in serials {
            qline.commit(serial, tracked);
        }
    }

    fn cancel(&self, line: u8, serial: u64) {
        let Some(slot) = self.lines.get(line as usize) else {
            debug_assert!(false, "ReservationBook::cancel line {line} out of range");
            return;
        };
        slot.lock().unwrap_or_else(|e| e.into_inner()).cancel(serial);
    }
}

pub(crate) fn settle_then_accept<E>(
    ticket: SubmitTicket<'_>,
    tracked: Option<(FenceHandle, u64)>,
    submit_res: Result<(), E>,
    on_accepted: impl FnOnce(),
) -> Result<(), E> {
    match submit_res {
        Ok(()) => {
            ticket.settle(true, tracked);
            on_accepted();
            Ok(())
        }
        Err(e) => {
            ticket.settle(false, tracked);
            Err(e)
        }
    }
}

/// Either a locally reserved `BatchTicket` or validated host-owned `SubmitReservation` tokens for one submit.
pub(crate) enum SubmitTicket<'a> {
    Local(BatchTicket<'a>),
    Reserved { queue: QueueKind, line: u8, tokens: Vec<SubmitReservation> },
}

impl SubmitTicket<'_> {
    pub(crate) fn queue(&self) -> QueueKind {
        match self {
            Self::Local(t) => t.queue(),
            Self::Reserved { queue, .. } => *queue,
        }
    }

    /// Since the sending thread handed the first submission of this call over; none for a call it makes itself.
    pub(crate) fn handover(&self) -> std::time::Duration {
        match self {
            Self::Local(_) => std::time::Duration::ZERO,
            Self::Reserved { tokens, .. } => tokens.first().map(SubmitReservation::age).unwrap_or_default(),
        }
    }

    pub(crate) fn settle(self, ok: bool, tracked: Option<(FenceHandle, u64)>) {
        match self {
            Self::Local(t) => t.settle(ok, tracked),
            Self::Reserved { line, tokens, .. } => {
                if !ok {
                    drop(tokens);
                    return;
                }
                let mut book: Option<Arc<dyn ReservationBook>> = None;
                let mut serials = Vec::with_capacity(tokens.len());
                for token in tokens {
                    let (b, tok_line, serial) = token.into_commit_parts();
                    debug_assert_eq!(tok_line, line);
                    if book.is_none() {
                        book = Some(b);
                    }
                    serials.push(serial);
                }
                serials.sort_unstable();
                if let Some(book) = book {
                    book.commit(line, &serials, tracked);
                }
            }
        }
    }
}

pub(crate) fn validate_reserved_tokens(
    expected_book_id: u64,
    owners: [usize; 3],
    reserved: Vec<SubmitReservation>,
) -> BackendResult<Option<SubmitTicket<'static>>> {
    let Some(first) = reserved.first() else {
        return Ok(None);
    };
    let queue = first.queue();
    let expected_line = owners[queue as usize] as u8;
    for token in &reserved {
        let token_owner = owners[token.queue() as usize] as u8;
        if token.book_id() != expected_book_id
            || token.line() != token_owner
            || token.line() != expected_line
        {
            drop(reserved);
            return Err(BackendError::InvalidHandle("foreign reservation"));
        }
    }
    Ok(Some(SubmitTicket::Reserved { queue, line: expected_line, tokens: reserved }))
}

/// One `vkQueueSubmit2` batch: timeline `(fence, value)` waits and signals plus binary semaphores.
#[derive(Clone, Copy, Default)]
pub struct Submit2<'a> {
    pub cmd_bufs: &'a [vk::CommandBuffer],
    pub waits: &'a [(FenceHandle, u64)],
    pub signals: &'a [(FenceHandle, u64)],
    pub bin_waits: &'a [(vk::Semaphore, vk::PipelineStageFlags2)],
    pub bin_signals: &'a [vk::Semaphore],
}

/// A batch's serial on its host queue's line, reserved before its submit: consuming it commits on success and cancels on failure, and dropping it unsubmitted cancels.
#[must_use = "a dropped ticket cancels its batch serial"]
pub struct BatchTicket<'a> {
    book: &'a FenceBook,
    queue: QueueKind,
    serial: u64,
    armed: bool,
}

impl BatchTicket<'_> {
    pub fn queue(&self) -> QueueKind {
        self.queue
    }

    /// Settles the serial once `submit` returned; `tracked` is the signal whose value marks the batch finished.
    pub(crate) fn submit_with(
        self,
        tracked: Option<(FenceHandle, u64)>,
        submit: impl FnOnce() -> BackendResult<()>,
    ) -> BackendResult<()> {
        let res = submit();
        self.settle(res.is_ok(), tracked);
        res
    }

    fn settle(mut self, ok: bool, tracked: Option<(FenceHandle, u64)>) {
        self.armed = false;
        let mut line = self.book.line(self.queue);
        if ok {
            line.commit(self.serial, tracked);
        } else {
            line.cancel(self.serial);
        }
    }
}

impl Drop for BatchTicket<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.book.line(self.queue).cancel(self.serial);
        }
    }
}

const LIFETIME_SHARDS: usize = 16;

static NEXT_LIFETIME_SHARD: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static LIVE_READ_DEPTHS: RefCell<Vec<(usize, u32)>> = const { RefCell::new(Vec::new()) };
    static LIFETIME_SHARD: Cell<u8> = const { Cell::new(u8::MAX) };
}

#[inline]
fn thread_lifetime_shard() -> usize {
    LIFETIME_SHARD.with(|slot| {
        let idx = slot.get();
        if idx != u8::MAX {
            idx as usize
        } else {
            let assigned = (NEXT_LIFETIME_SHARD.fetch_add(1, Ordering::Relaxed) % LIFETIME_SHARDS) as u8;
            slot.set(assigned);
            assigned as usize
        }
    })
}

// 128-byte alignment isolates shards across adjacent-line prefetch pairs.
#[repr(align(128))]
struct LifetimeShard(RwLock<bool>);

pub(crate) struct DeviceLifetime {
    shards: [LifetimeShard; LIFETIME_SHARDS],
}

pub(crate) struct DeviceLiveGuard<'a> {
    addr: usize,
    _guard: Option<RwLockReadGuard<'a, bool>>,
}

impl Drop for DeviceLiveGuard<'_> {
    fn drop(&mut self) {
        let addr = self.addr;
        LIVE_READ_DEPTHS.with(|cell| {
            let mut depths = cell.borrow_mut();
            if let Some(pos) = depths.iter().position(|(a, _)| *a == addr) {
                if depths[pos].1 <= 1 {
                    depths.swap_remove(pos);
                } else {
                    depths[pos].1 -= 1;
                }
            }
        });
    }
}

pub(crate) struct DeviceWriteGuard<'a> {
    alive: bool,
    guards: [RwLockWriteGuard<'a, bool>; LIFETIME_SHARDS],
}

impl Deref for DeviceWriteGuard<'_> {
    type Target = bool;

    fn deref(&self) -> &Self::Target {
        &self.alive
    }
}

impl DerefMut for DeviceWriteGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.alive
    }
}

impl Drop for DeviceWriteGuard<'_> {
    fn drop(&mut self) {
        for guard in &mut self.guards {
            **guard = self.alive;
        }
    }
}

impl DeviceLifetime {
    pub(crate) fn new() -> Self {
        Self { shards: std::array::from_fn(|_| LifetimeShard(RwLock::new(true))) }
    }

    pub(crate) fn try_read(&self) -> Option<DeviceLiveGuard<'_>> {
        let addr = (self as *const Self) as usize;
        let nested = LIVE_READ_DEPTHS.with(|cell| {
            let mut depths = cell.borrow_mut();
            if let Some(entry) = depths.iter_mut().find(|(a, _)| *a == addr) {
                entry.1 += 1;
                true
            } else {
                false
            }
        });
        if nested {
            return Some(DeviceLiveGuard { addr, _guard: None });
        }
        let guard = match self.shards[thread_lifetime_shard()].0.try_read() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        if !*guard {
            return None;
        }
        LIVE_READ_DEPTHS.with(|cell| cell.borrow_mut().push((addr, 1)));
        Some(DeviceLiveGuard { addr, _guard: Some(guard) })
    }

    pub(crate) fn write(&self) -> DeviceWriteGuard<'_> {
        let guards = std::array::from_fn(|i| {
            self.shards[i].0.write().unwrap_or_else(|e| e.into_inner())
        });
        let alive = *guards[0];
        DeviceWriteGuard { alive, guards }
    }

    pub(crate) fn enter_writer_nested(&self) -> DeviceLiveGuard<'_> {
        let addr = (self as *const Self) as usize;
        LIVE_READ_DEPTHS.with(|cell| {
            let mut depths = cell.borrow_mut();
            if let Some(entry) = depths.iter_mut().find(|(a, _)| *a == addr) {
                entry.1 += 1;
            } else {
                depths.push((addr, 1));
            }
        });
        DeviceLiveGuard { addr, _guard: None }
    }
}

/// Exclusive use of one `VkQueue` (external synchronization): values that must be signalled in submission order are picked while it is held.
pub struct QueueTurn<'a> {
    device: &'a VkDevice,
    queue: QueueKind,
    slot: &'a Mutex<vk::Queue>,
    raw: Option<MutexGuard<'a, vk::Queue>>,
    _alive: Option<DeviceLiveGuard<'a>>,
    sparse_bridge: SparseBridgeWaitCache,
}

impl QueueTurn<'_> {
    /// Submits `batch` under `ticket`, which must be for this turn's `VkQueue`; `tracked` must be one of `batch.signals`.
    pub fn submit2(
        &mut self,
        ticket: BatchTicket<'_>,
        batch: &Submit2<'_>,
        tracked: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        self.submit2_with_accept(ticket, batch, tracked, || {})
    }

    pub(crate) fn submit2_with_accept(
        &mut self,
        ticket: BatchTicket<'_>,
        batch: &Submit2<'_>,
        tracked: Option<(FenceHandle, u64)>,
        on_accepted: impl FnOnce(),
    ) -> BackendResult<()> {
        self.submit2_ticket_with_accept(SubmitTicket::Local(ticket), batch, tracked, on_accepted)
    }

    pub(crate) fn submit2_ticket_with_accept(
        &mut self,
        ticket: SubmitTicket<'_>,
        batch: &Submit2<'_>,
        tracked: Option<(FenceHandle, u64)>,
        on_accepted: impl FnOnce(),
    ) -> BackendResult<()> {
        self.submit2_ticket_with_qfot_accept(
            ticket,
            batch,
            tracked,
            accessors::QfotSubmitMode::Auto,
            |_| on_accepted(),
        )
    }

    pub(crate) fn submit2_ticket_with_qfot_accept(
        &mut self,
        ticket: SubmitTicket<'_>,
        batch: &Submit2<'_>,
        tracked: Option<(FenceHandle, u64)>,
        qfot: accessors::QfotSubmitMode,
        on_accepted: impl FnOnce(Option<u64>),
    ) -> BackendResult<()> {
        if self._alive.is_none() || self.raw.is_none() {
            ticket.settle(false, tracked);
            return Err(BackendError::DeviceLost("vkQueueSubmit2: device shut down".into()));
        }
        let owner = self.device.book.owner;
        if owner[ticket.queue() as usize] != owner[self.queue as usize] {
            return Err(BackendError::InvalidArgument(format!(
                "{:?} batch ticket submitted on the {:?} VkQueue",
                ticket.queue(), self.queue
            )));
        }
        debug_assert!(tracked.is_none_or(|s| batch.signals.contains(&s)));
        self.device
            .submit2_on_with_accept(ticket, tracked, batch, self, qfot, on_accepted)
    }

    /// Binds sparse memory on this turn's `VkQueue`; `waits` and `info`'s signal count are what the submit record shows.
    pub(crate) fn bind_sparse(
        &mut self,
        info: &vk::BindSparseInfo<'_>,
        waits: &[(FenceHandle, u64)],
    ) -> BackendResult<()> {
        if self._alive.is_none() || self.raw.is_none() {
            return Err(BackendError::DeviceLost("vkQueueBindSparse: device shut down".into()));
        }
        let device = self.device;
        let sparse_capture = if info.signal_semaphore_count > 0
            && !info.p_signal_semaphores.is_null()
            && crate::pipeline::PipelineManager::parity_enabled()
        {
            match crate::pipeline::PipelineManager::parity_try_lease() {
                Some(lease) => {
                    let mut pins = Vec::new();
                    let parsed = unsafe { extract_sparse_timeline_waits(info, waits) }.map(
                        |mut timeline_waits| {
                            device.begin_qfot_wait_capture(&mut timeline_waits, &mut pins);
                            (timeline_waits, pins)
                        },
                    );
                    Some(Some((lease, parsed)))
                }
                None => Some(None),
            }
        } else {
            None
        };
        let already_lost = device.diag.is_device_lost();
        let res = unsafe { device.raw.queue_bind_sparse(self.vk_queue(), std::slice::from_ref(info), vk::Fence::null()) };
        if !(already_lost && res == Err(vk::Result::ERROR_DEVICE_LOST)) {
            let rec = device.submit_record(self.queue, &[], waits, &[], 0, info.signal_semaphore_count as usize, res);
            device.busy_tracker.record_ring_and_submit(Some(rec), None);
        }
        match res {
            Ok(()) => {
                if let Some(captured) = sparse_capture {
                    let sig_sems = unsafe {
                        std::slice::from_raw_parts(
                            info.p_signal_semaphores,
                            info.signal_semaphore_count as usize,
                        )
                    };
                    match captured {
                        Some((lease, Ok((timeline_waits, pins)))) => {
                            let shared_lease = std::rc::Rc::new(lease);
                            let mut pins_slot = Some(pins);
                            for &sig_sem in sig_sems {
                                let entry_pins = pins_slot.take().unwrap_or_default();
                                self.sparse_bridge.record_admitted(
                                    sig_sem.as_raw(),
                                    timeline_waits.clone(),
                                    entry_pins,
                                    std::rc::Rc::clone(&shared_lease),
                                );
                            }
                        }
                        Some((_lease, Err(reason))) => {
                            crate::pipeline::PipelineManager::parity_sink().record_incomplete(
                                vesuvite_gpu_abi::parity::Validator::War,
                                vesuvite_gpu_abi::parity::IncompleteReason::UnresolvedDependency,
                                &reason,
                            );
                            for &sig_sem in sig_sems {
                                self.sparse_bridge.record_denied(sig_sem.as_raw());
                            }
                        }
                        None => {
                            for &sig_sem in sig_sems {
                                self.sparse_bridge.record_denied(sig_sem.as_raw());
                            }
                        }
                    }
                }
                Ok(())
            }
            Err(e) => {
                if let Some(Some((_, Ok((_, pins))))) = sparse_capture {
                    device.release_qfot_wait_pins(&pins);
                }
                if e == vk::Result::ERROR_DEVICE_LOST {
                    self.dump_device_lost();
                }
                Err(vk_err("vkQueueBindSparse", e))
            }
        }
    }

    /// Presents on this turn's `VkQueue`.
    pub fn present(&mut self, info: &vk::PresentInfoKHR<'_>) -> Result<bool, vk::Result> {
        if self._alive.is_none() || self.raw.is_none() {
            return Err(vk::Result::ERROR_DEVICE_LOST);
        }
        unsafe { self.device.ext_swapchain.queue_present(self.vk_queue(), info) }
    }

    fn vk_queue(&self) -> vk::Queue {
        **self.raw.as_ref().expect("a queue turn holds its queue outside a hang dump")
    }

    /// Dumps a lost device with the turn let go, so the dump can read the queue's checkpoints.
    fn dump_device_lost(&mut self) {
        drop(self.raw.take());
        self.device.dump_gpu_hang_diagnostics_for(vesuvite_gpu_abi::HangReason::DeviceLost);
        self.raw = Some(self.slot.lock().unwrap_or_else(|e| e.into_inner()));
    }
}

impl Drop for QueueTurn<'_> {
    fn drop(&mut self) {
        if !self.sparse_bridge.is_empty() {
            let pins = self.sparse_bridge.drain_all_pins();
            self.device.release_qfot_wait_pins(&pins);
        }
    }
}

pub struct VkDevice {
    pub instance: Arc<VkInstance>,
    pub raw: ash::Device,
    pub graphics_queue: QueueSlot,
    pub compute_queue: QueueSlot,
    pub copy_queue: QueueSlot,
    pub optical_flow_queue: Option<QueueSlot>,
    pub caps: DeviceCapabilities,
    /// See [`driver_floats`]; `caps` is made before the device can run anything.
    pub(crate) driver_floats: std::sync::OnceLock<vesuvite_gpu_abi::DriverFloats>,
    pub ext_mesh_shader: Option<ash::ext::mesh_shader::Device>,
    pub ext_accel_struct: Option<ash::khr::acceleration_structure::Device>,
    pub ext_swapchain: ash::khr::swapchain::Device,
    pub ext_debug_utils: Option<ash::ext::debug_utils::Device>,
    pub ext_calibrated_ts: Option<ash::ext::calibrated_timestamps::Device>,
    pub ext_calibrated_ts_khr: Option<ash::khr::calibrated_timestamps::Device>,
    pub ext_diag_checkpoints: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    pub ext_device_fault: Option<ash::ext::device_fault::Device>,
    pub(crate) ext_external_memory_host: Option<ash::ext::external_memory_host::Device>,
    pub(crate) has_external_memory_host: bool,
    pub(crate) min_imported_host_pointer_alignment: u64,
    pub ext_eds3: Option<ash::ext::extended_dynamic_state3::Device>,
    pub eds3: Eds3Caps,
    pub ext_depth_bias_control: Option<ash::ext::depth_bias_control::Device>,
    pub depth_bias_control: DepthBiasControlCaps,
    pub subgroup_size_control: SubgroupSizeControlCaps,
    pub ext_smi: Option<ash::ext::shader_module_identifier::Device>,
    /// There when compute programs are made as shader objects.
    pub(crate) compute_objects: Option<ComputeObjects>,
    /// The records' final set 0 is a plain set.
    pub(crate) plain_final_set: bool,
    pub gpl_fast_linking: bool,
    pub gpl_independent_interpolation: bool,
    pub gpl_lto: bool,
    // Separate from gpl_lto (CacheModeBit::Lto) so disabling live LTO under pbin keeps StoreFingerprint/ContentKey unchanged.
    pub gpl_lto_live: bool,
    pub has_gpl: bool,
    pub has_ray_query: bool,
    pub has_memory_budget: bool,
    /// VK_EXT_memory_priority is enabled, so allocations may carry a priority.
    pub has_memory_priority: bool,
    /// The device supports VK_EXT_pageable_device_local_memory; query only, never enabled.
    pub has_pageable_device_local_memory: bool,
    pub(crate) submit_counts: submit_counts::SubmitCounters,
    pub(crate) submit_parts: submit_parts::SubmitParts,
    /// The device supports VK_EXT_map_memory_placed whole-allocation mapping ([`Self::ext_map_memory2`] says whether it is enabled).
    pub has_map_memory_placed: bool,
    /// VK_KHR_map_memory2 with VK_EXT_map_memory_placed enabled, placed mapping and reserve-keeping unmapping both: the arenas and the fixed memory of `memory::placed`.
    pub(crate) ext_map_memory2: Option<ash::khr::map_memory2::Device>,
    /// VK_KHR_maintenance5, for index buffers bound with a size.
    pub(crate) maintenance5: Option<ash::khr::maintenance5::Device>,
    /// `minPlacedMemoryMapAlignment` of the enabled extension; 0 when it is not.
    pub(crate) placed_map_alignment: u64,
    /// Every `vkAllocateMemory` goes through it.
    pub first_card: FirstCard,
    /// `bufferDeviceAddressCaptureReplay` is enabled: a buffer's card address may be asked for.
    pub(crate) has_capture_replay: bool,
    pub depth_stencil_formats: DepthStencilFormats,
    pub has_robustness2: bool,
    pub has_robust_buffer_access: bool,
    pub has_robust_buffer_access2: bool,
    /// Per-pipeline storage-buffer `ROBUST_BUFFER_ACCESS_2` admitted; independent of `VSV_VK_ROBUST_ACCESS`.
    pub(crate) has_pipeline_robustness_ssbo2: bool,
    pub has_robust_image_access2: bool,
    pub has_depth_clip: bool,
    pub has_depth_clamp: bool,
    pub has_depth_clamp_zero_one: bool,
    pub has_image_view_min_lod: bool,
    pub has_non_seamless_cube_map: bool,
    pub border_color_swizzle: BorderColorSwizzleCaps,
    pub maintenance4: bool,
    pub has_maintenance5: bool,
    pub has_maintenance8: bool,
    pub has_maintenance11: bool,
    pub has_custom_border: bool,
    pub has_sampler_anisotropy: bool,
    pub has_sampler_filter_minmax: bool,
    pub has_host_query_reset: bool,
    pub has_swapchain_maint1: bool,
    pub has_vertex_attr_divisor: bool,
    pub has_update_unused_while_pending: bool,
    pub has_low_latency2: bool,
    pub has_optical_flow: bool,
    pub has_present_id: bool,
    pub has_present_wait: bool,
    pub has_barycentric: bool,
    pub has_interlock: bool,
    pub has_image_int64: bool,
    pub has_image_sliced_view_3d: bool,
    pub has_buffer_device_address: bool,
    pub has_shader_int64: bool,
    pub has_vulkan_memory_model: bool,
    pub has_vulkan_memory_model_device_scope: bool,
    pub has_vertex_pipeline_stores_and_atomics: bool,
    pub has_fragment_stores_and_atomics: bool,
    pub has_sparse_buffer: bool,
    pub copy_queue_supports_sparse: bool,
    pub(crate) has_dual_src_blend: bool,
    pub(crate) max_fragment_dual_src_attachments: u32,
    pub max_sampler_lod_bias: f32,
    pub min_storage_buffer_offset_alignment: u64,
    /// Where a typed buffer view may start.
    pub texel_starts: TexelStarts,
    pub max_texel_buffer_elements: u32,
    pub max_storage_buffer_range: u64,
    pub max_accel_descriptors: u32,
    pub max_sampler_descriptors: u32,
    pub max_update_after_bind_descriptors_in_all_pools: u32,
    pub desc_buffer: Option<DescBufferCaps>,
    pub(crate) pipeline_binary: Option<PipelineBinaryDevice>,
    pub fences: HandleTable<vk::Semaphore>,
    book: Arc<FenceBook>,
    pub diag: BreadcrumbTracker,
    pub busy_tracker: GpuBusyTracker,
    pub va_tombs: crate::diag::VaTombstones,
    pub(crate) live_va: std::sync::OnceLock<std::sync::Weak<crate::resource::ResourceStore>>,
    pub(crate) live_descriptors: std::sync::OnceLock<std::sync::Weak<crate::descriptors::DescriptorManager>>,
    pub(crate) device_alive: DeviceLifetime,
    pub(crate) destroyed: AtomicBool,
    #[allow(dead_code)]
    pub(super) parity_format_cache: Mutex<HashMap<(vk::Format, bool), (bool, bool)>>,
    #[allow(dead_code)]
    pub(super) qfot_tracker: Mutex<QfotTracker>,
    #[allow(dead_code)]
    pub(super) submit_ordinal: AtomicU64,
}

/// What an end of the device reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Teardown {
    /// The device answered that it is idle; a lost device did not.
    pub idle: bool,
    pub destroyed: bool,
}

pub(crate) fn idle_wait_allows_teardown(res: Result<(), vk::Result>) -> bool {
    matches!(res, Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST))
}

impl VkDevice {
    pub fn uses_descriptor_buffer(&self) -> bool {
        self.desc_buffer.is_some()
    }

    pub(crate) fn try_live_read(&self) -> Option<DeviceLiveGuard<'_>> {
        self.device_alive.try_read()
    }

    #[allow(dead_code)]
    pub(crate) fn is_destroyed(&self) -> bool {
        self.destroyed.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn destroy_now(&self) {
        let mut alive = self.device_alive.write();
        if !*alive || self.destroyed.load(std::sync::atomic::Ordering::Acquire) {
            *alive = false;
            return;
        }
        let _g = self.graphics_queue.queue.lock().unwrap_or_else(|e| e.into_inner());
        let _c = self.compute_queue.queue.lock().unwrap_or_else(|e| e.into_inner());
        let _cp = self.copy_queue.queue.lock().unwrap_or_else(|e| e.into_inner());
        let _of = self
            .optical_flow_queue
            .as_ref()
            .map(|q| q.queue.lock().unwrap_or_else(|e| e.into_inner()));
        let wait_res = unsafe { self.raw.device_wait_idle() };
        if !idle_wait_allows_teardown(wait_res) {
            tracing::warn!(?wait_res, "device_wait_idle failed during device drop; skipping device teardown");
            return;
        }
        if !self.destroyed.swap(true, std::sync::atomic::Ordering::AcqRel) {
            *alive = false;
            self.diag.destroy(&self.raw, &self.first_card);
            self.first_card.ends();
            for sem in self.fences.drain_all() {
                unsafe { self.raw.destroy_semaphore(sem, None) };
            }
            unsafe { self.raw.destroy_device(None) };
        }
    }

    /// The end of a device that no backend owns, whose objects the caller destroyed.
    pub fn destroy_checked(&self) -> Teardown {
        self.shutdown_quiesced(true, || true)
    }

    pub(crate) fn shutdown_quiesced(
        &self,
        destroy_device: bool,
        destroy_children: impl FnOnce() -> bool,
    ) -> Teardown {
        let mut alive = self.device_alive.write();
        if !*alive || self.destroyed.load(std::sync::atomic::Ordering::Acquire) {
            return Teardown { idle: false, destroyed: self.destroyed.load(std::sync::atomic::Ordering::Acquire) };
        }
        let _g = self.graphics_queue.queue.lock().unwrap_or_else(|e| e.into_inner());
        let _c = self.compute_queue.queue.lock().unwrap_or_else(|e| e.into_inner());
        let _cp = self.copy_queue.queue.lock().unwrap_or_else(|e| e.into_inner());
        let _of = self
            .optical_flow_queue
            .as_ref()
            .map(|q| q.queue.lock().unwrap_or_else(|e| e.into_inner()));
        let wait_res = unsafe { self.raw.device_wait_idle() };
        if !idle_wait_allows_teardown(wait_res) {
            tracing::warn!(?wait_res, "device_wait_idle failed during shutdown; skipping child and device teardown");
            return Teardown { idle: false, destroyed: false };
        }
        let children_ok = {
            let _nested = self.device_alive.enter_writer_nested();
            destroy_children()
        };
        let destroyed = destroy_device && children_ok && !self.destroyed.swap(true, std::sync::atomic::Ordering::AcqRel);
        if destroyed {
            *alive = false;
            self.diag.destroy(&self.raw, &self.first_card);
            self.first_card.ends();
            for sem in self.fences.drain_all() {
                unsafe { self.raw.destroy_semaphore(sem, None) };
            }
            unsafe { self.raw.destroy_device(None) };
        }
        Teardown { idle: wait_res.is_ok(), destroyed }
    }
}

impl Drop for VkDevice {
    fn drop(&mut self) {
        self.destroy_now();
    }
}

#[cfg(test)]
mod depth_stencil_format_tests {
    use super::DepthStencilFormats;
    use ash::vk::FormatFeatureFlags as F;

    #[test]
    fn nothing_is_supported_by_default() {
        let none = DepthStencilFormats::default();
        assert_eq!(none, DepthStencilFormats { d24s8: false, d16s8: false, d32s8: false });
        assert!(!none.any());
    }

    #[test]
    fn a_format_counts_only_with_the_depth_stencil_attachment_feature() {
        let attach = F::DEPTH_STENCIL_ATTACHMENT | F::SAMPLED_IMAGE;
        let sample_only = F::SAMPLED_IMAGE | F::TRANSFER_SRC;
        assert_eq!(
            DepthStencilFormats::from_features(F::empty(), sample_only, attach),
            DepthStencilFormats { d24s8: false, d16s8: false, d32s8: true }
        );
    }

    #[test]
    fn radv_and_nvidia_shapes_are_told_apart() {
        let attach = F::DEPTH_STENCIL_ATTACHMENT;
        let radv = DepthStencilFormats::from_features(F::empty(), attach, attach);
        let nvidia = DepthStencilFormats::from_features(attach, F::empty(), attach);
        assert!(!radv.d24s8 && radv.d16s8 && radv.d32s8);
        assert!(nvidia.d24s8 && !nvidia.d16s8 && nvidia.d32s8);
        assert!(radv.any() && nvidia.any());
    }
}

#[cfg(test)]
mod fence_book_tests {
    use super::{FenceBook, QueueLine, Tombs, queue_owner};
    use vesuvite_gpu_abi::{BackendError, FenceHandle, QueueKind};

    fn fence(index: u32, generation: u32) -> FenceHandle {
        FenceHandle::from_parts(index, generation)
    }

    fn boom() -> BackendError {
        BackendError::InvalidArgument("boom".into())
    }

    fn book_split() -> FenceBook {
        FenceBook::new(queue_owner([(0, 0), (0, 1), (1, 0)]))
    }

    fn unlocked(book: &FenceBook) -> bool {
        book.lines.iter().all(|line| line.try_lock().is_ok()) && book.tombs.try_lock().is_ok()
    }

    #[test]
    fn tombstone_answers_its_generation_and_older_ones_only() {
        let mut tombs = Tombs::default();
        assert_eq!(tombs.value(fence(2, 1)), None);
        tombs.bury(fence(2, 3), 40);
        assert_eq!(tombs.value(fence(2, 3)), Some(40));
        assert_eq!(tombs.value(fence(2, 2)), Some(u64::MAX));
        assert_eq!(tombs.value(fence(2, 4)), None);
        assert_eq!(tombs.value(fence(5, 3)), None);
        tombs.bury(fence(2, 4), 7);
        assert_eq!(tombs.value(fence(2, 4)), Some(7));
        assert_eq!(tombs.value(fence(2, 3)), Some(u64::MAX));
    }

    #[test]
    fn line_completes_in_order_as_signals_are_reached() {
        let f = fence(1, 1);
        let mut line = QueueLine::default();
        for value in 1..=3 {
            let serial = line.reserve();
            line.commit(serial, Some((f, value)));
        }
        assert_eq!(line.advance(&mut |_| Some(0)), 0);
        assert_eq!(line.advance(&mut |_| Some(2)), 2);
        assert_eq!(line.advance(&mut |_| Some(3)), 3);
        assert!(line.batches.is_empty());
    }

    #[test]
    fn unsignaled_batch_waits_for_a_later_signal() {
        let f = fence(1, 1);
        let mut line = QueueLine::default();
        let s1 = line.reserve();
        line.commit(s1, None);
        assert_eq!(line.advance(&mut |_| Some(u64::MAX)), 0);
        let s2 = line.reserve();
        line.commit(s2, Some((f, 9)));
        assert_eq!(line.advance(&mut |_| Some(8)), 0);
        assert_eq!(line.advance(&mut |_| Some(9)), 2);
        assert!(line.batches.is_empty());
    }

    #[test]
    fn unknown_fence_never_completes_its_batch() {
        let (known, unknown) = (fence(1, 1), fence(2, 1));
        let mut line = QueueLine::default();
        let s1 = line.reserve();
        let s2 = line.reserve();
        line.commit(s1, Some((unknown, 1)));
        line.commit(s2, Some((known, 1)));
        let mut progress = |f: FenceHandle| if f == known { Some(1) } else { None };
        for _ in 0..3 {
            assert_eq!(line.advance(&mut progress), 0);
        }
        assert_eq!(line.batches.len(), 2);
        let s3 = line.reserve();
        line.commit(s3, Some((known, 2)));
        assert_eq!(line.advance(&mut |f| if f == known { Some(2) } else { None }), 3);
    }

    #[test]
    fn racing_submits_cover_only_what_returned_before_they_began() {
        let (a, b) = (fence(1, 1), fence(2, 1));
        let mut line = QueueLine::default();
        let sb = line.reserve();
        let sa = line.reserve();
        line.commit(sb, Some((b, 1)));
        line.commit(sa, Some((a, 1)));
        assert_eq!(line.advance(&mut |f| Some(u64::from(f == a))), 0);
        assert_eq!(line.advance(&mut |_| Some(1)), 2);
    }

    #[test]
    fn device_loss_completes_everything_submitted() {
        let mut line = QueueLine::default();
        let s1 = line.reserve();
        line.commit(s1, Some((fence(1, 1), 5)));
        let s2 = line.reserve();
        line.commit(s2, None);
        let _pending = line.reserve();
        assert_eq!(line.lose(), 3);
        assert!(line.batches.is_empty());
    }

    #[test]
    fn slots_on_one_vk_queue_share_a_line() {
        assert_eq!(queue_owner([(0, 0), (0, 1), (1, 0)]), [0, 1, 2]);
        assert_eq!(queue_owner([(0, 0), (0, 0), (1, 0)]), [0, 0, 2]);
        assert_eq!(queue_owner([(0, 0), (0, 0), (0, 0)]), [0, 0, 0]);
        let book = FenceBook::new(queue_owner([(0, 0), (0, 0), (1, 0)]));
        let f = fence(1, 1);
        book.reserve(QueueKind::Graphics).submit_with(Some((f, 1)), || Ok(())).unwrap();
        book.reserve(QueueKind::Compute).submit_with(Some((f, 2)), || Ok(())).unwrap();
        book.reserve(QueueKind::Copy).submit_with(Some((f, 1)), || Ok(())).unwrap();
        assert_eq!(book.values(|line| line.submitted), [2, 2, 1]);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(2))), [2, 2, 1]);
    }

    #[test]
    fn ticket_reserve_visible_before_submit_completes() {
        let book = book_split();
        let f = fence(1, 1);
        let f_concurrent = fence(2, 1);
        book.reserve(QueueKind::Graphics)
            .submit_with(Some((f, 1)), || {
                assert_eq!(book.values(|line| line.submitted), [1, 0, 0]);
                assert_eq!(book.values(|line| line.advance(&mut |_| Some(u64::MAX))), [0, 0, 0]);
                book.reserve(QueueKind::Graphics).submit_with(Some((f_concurrent, 1)), || Ok(()))?;
                assert_eq!(book.values(|line| line.submitted), [2, 0, 0]);
                assert_eq!(book.values(|line| line.advance(&mut |_| Some(u64::MAX))), [0, 0, 0]);
                Ok(())
            })
            .unwrap();
        assert_eq!(book.values(|line| line.submitted), [2, 0, 0]);
        assert_eq!(
            book.values(|line| line.advance(&mut |h| Some(u64::from(h == f_concurrent)))),
            [0, 0, 0]
        );
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(1))), [2, 0, 0]);
    }

    #[test]
    fn failed_submit_cancels_without_overtaking_pending_batches() {
        let book = book_split();
        let f = fence(1, 1);
        book.reserve(QueueKind::Graphics).submit_with(Some((f, 1)), || Ok(())).unwrap();
        let err = book.reserve(QueueKind::Graphics).submit_with(Some((f, 99)), || {
            assert_eq!(book.values(|line| line.advance(&mut |_| Some(u64::MAX))), [1, 0, 0]);
            Err(boom())
        });
        assert!(err.is_err());
        assert_eq!(book.values(|line| line.submitted), [2, 0, 0]);
        book.reserve(QueueKind::Graphics).submit_with(Some((f, 2)), || Ok(())).unwrap();
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(1))), [2, 0, 0]);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(2))), [3, 0, 0]);
        let line = book.line(QueueKind::Graphics);
        assert!(line.batches.is_empty());
        assert_eq!((line.returned, line.covered), (3, 2));
    }

    #[test]
    fn failed_submit_behind_a_pending_batch_completes_with_it() {
        let book = book_split();
        let f = fence(1, 1);
        let pending = book.reserve(QueueKind::Graphics);
        assert!(book.reserve(QueueKind::Graphics).submit_with(Some((f, 5)), || Err(boom())).is_err());
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(u64::MAX))), [0, 0, 0]);
        assert_eq!(book.line(QueueKind::Graphics).returned, 0);
        pending.submit_with(Some((f, 1)), || Ok(())).unwrap();
        assert_eq!(book.line(QueueKind::Graphics).returned, 2);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(1))), [2, 0, 0]);
    }

    #[test]
    fn every_ticket_settles_exactly_one_serial() {
        let book = book_split();
        let f = fence(1, 1);
        book.reserve(QueueKind::Compute).submit_with(Some((f, 1)), || Ok(())).unwrap();
        assert!(book.reserve(QueueKind::Compute).submit_with(Some((f, 2)), || Err(boom())).is_err());
        drop(book.reserve(QueueKind::Compute));
        book.reserve(QueueKind::Compute).submit_with(None, || Ok(())).unwrap();
        let line = book.line(QueueKind::Compute);
        assert_eq!((line.submitted, line.returned), (4, 4));
        assert_eq!(line.batches.len(), 4);
        assert!(line.batches.iter().all(|b| b.state != super::BatchState::Pending));
        drop(line);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(1))), [0, 3, 0]);
        assert_eq!(book.values(|line| line.submitted), [0, 4, 0]);
    }

    #[test]
    fn sparse_bind_with_a_bridge_settles_one_serial_on_the_bridge_signal() {
        let book = book_split();
        let f = fence(1, 1);
        let ticket = book.reserve(QueueKind::Graphics);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(u64::MAX))), [0, 0, 0]);
        ticket.submit_with(Some((f, 4)), || Ok(())).unwrap();
        assert_eq!(book.values(|line| line.submitted), [1, 0, 0]);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(3))), [0, 0, 0]);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(4))), [1, 0, 0]);
    }

    #[test]
    fn sparse_bind_without_a_signal_commits_and_a_failed_bind_cancels() {
        let book = book_split();
        book.reserve(QueueKind::Graphics).submit_with(None, || Ok(())).unwrap();
        let failed = book.reserve(QueueKind::Graphics);
        drop(failed);
        let line = book.line(QueueKind::Graphics);
        assert_eq!((line.submitted, line.returned), (2, 2));
        assert!(line.batches.iter().all(|b| b.state != super::BatchState::Pending));
    }

    #[test]
    fn dropped_ticket_cancels_its_serial() {
        let book = book_split();
        let ticket = book.reserve(QueueKind::Copy);
        assert_eq!(book.values(|line| line.submitted), [0, 0, 1]);
        assert_eq!(book.values(|line| line.advance(&mut |_| None)), [0, 0, 0]);
        drop(ticket);
        assert_eq!(book.values(|line| line.advance(&mut |_| None)), [0, 0, 1]);
        assert!(book.line(QueueKind::Copy).batches.is_empty());
    }

    #[test]
    fn no_book_lock_is_held_across_submit() {
        let book = book_split();
        let f = fence(1, 1);
        book.reserve(QueueKind::Graphics)
            .submit_with(Some((f, 1)), || {
                assert!(unlocked(&book));
                Ok(())
            })
            .unwrap();
        assert!(book.reserve(QueueKind::Copy)
            .submit_with(Some((f, 2)), || {
                assert!(unlocked(&book));
                Err(boom())
            })
            .is_err());
        assert!(unlocked(&book));
    }

    #[test]
    fn fence_book_assigns_unique_book_ids() {
        let a = book_split();
        let b = book_split();
        assert_ne!(a.id, b.id);
    }

    #[test]
    fn reservation_token_visibility_coalesce_untracked_and_cancel() {
        use super::{SubmitTicket, validate_reserved_tokens};
        use std::sync::Arc;

        let book = Arc::new(book_split());
        let f = fence(1, 1);

        let r1 = book.reserve_token(QueueKind::Graphics);
        let r2 = book.reserve_token(QueueKind::Graphics);
        assert_eq!(r1.book_id(), book.id);
        assert_eq!((r1.line(), r1.serial()), (0, 1));
        assert_eq!((r2.line(), r2.serial()), (0, 2));
        assert_eq!(book.values(|line| line.submitted), [2, 0, 0]);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(u64::MAX))), [0, 0, 0]);

        let ticket = validate_reserved_tokens(book.id, book.owner, vec![r2, r1])
            .unwrap()
            .expect("non-empty reservation batch");
        assert_eq!(ticket.queue(), QueueKind::Graphics);
        ticket.settle(true, Some((f, 10)));
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(9))), [0, 0, 0]);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(10))), [2, 0, 0]);

        let r3 = book.reserve_token(QueueKind::Graphics);
        let t3 = validate_reserved_tokens(book.id, book.owner, vec![r3]).unwrap().unwrap();
        t3.settle(true, None);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(u64::MAX))), [2, 0, 0]);

        let r4 = book.reserve_token(QueueKind::Graphics);
        let t4 = validate_reserved_tokens(book.id, book.owner, vec![r4]).unwrap().unwrap();
        t4.settle(false, Some((f, 11)));
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(10))), [2, 0, 0]);

        let r5 = book.reserve_token(QueueKind::Graphics);
        let t5: SubmitTicket<'static> = validate_reserved_tokens(book.id, book.owner, vec![r5]).unwrap().unwrap();
        t5.settle(true, Some((f, 12)));
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(12))), [5, 0, 0]);
        assert!(book.line(QueueKind::Graphics).batches.is_empty());
    }

    #[test]
    fn reservation_token_on_aliased_compute_uses_graphics_line() {
        use super::validate_reserved_tokens;
        use std::sync::Arc;

        let book = Arc::new(FenceBook::new(queue_owner([(0, 0), (0, 0), (1, 0)])));
        let f = fence(1, 1);
        let r_gfx = book.reserve_token(QueueKind::Graphics);
        let r_cmp = book.reserve_token(QueueKind::Compute);
        assert_eq!((r_gfx.line(), r_gfx.serial()), (0, 1));
        assert_eq!((r_cmp.line(), r_cmp.serial()), (0, 2));
        assert_eq!(book.values(|line| line.submitted), [2, 2, 0]);

        let ticket = validate_reserved_tokens(book.id, book.owner, vec![r_gfx, r_cmp]).unwrap().unwrap();
        ticket.settle(true, Some((f, 7)));
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(6))), [0, 0, 0]);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(7))), [2, 2, 0]);
    }

    #[test]
    fn validate_reserved_tokens_rejects_foreign_or_mismatched_and_cancels_all() {
        use super::validate_reserved_tokens;
        use vesuvite_gpu_abi::{ReservationBook, SubmitReservation};
        use std::sync::Arc;

        let book_a = Arc::new(book_split());
        let book_b = Arc::new(book_split());

        let ra = book_a.reserve_token(QueueKind::Graphics);
        let rb = book_b.reserve_token(QueueKind::Graphics);
        let err = validate_reserved_tokens(book_a.id, book_a.owner, vec![ra, rb]).err().unwrap();
        assert_eq!(err, BackendError::InvalidHandle("foreign reservation"));
        assert_eq!(book_a.values(|line| line.advance(&mut |_| None)), [1, 0, 0]);
        assert_eq!(book_b.values(|line| line.advance(&mut |_| None)), [1, 0, 0]);

        let r_gfx = book_a.reserve_token(QueueKind::Graphics);
        let r_cmp = book_a.reserve_token(QueueKind::Compute);
        let err = validate_reserved_tokens(book_a.id, book_a.owner, vec![r_gfx, r_cmp]).err().unwrap();
        assert_eq!(err, BackendError::InvalidHandle("foreign reservation"));
        assert_eq!(book_a.values(|line| line.advance(&mut |_| None)), [2, 1, 0]);

        let forged = SubmitReservation::new(
            Arc::clone(&book_a) as Arc<dyn ReservationBook>,
            QueueKind::Graphics,
            2,
            book_a.line(QueueKind::Copy).reserve(),
        );
        let err = validate_reserved_tokens(book_a.id, book_a.owner, vec![forged]).err().unwrap();
        assert_eq!(err, BackendError::InvalidHandle("foreign reservation"));
        assert_eq!(book_a.values(|line| line.advance(&mut |_| None)), [2, 1, 1]);
    }

    #[test]
    fn accepted_submit_ticket_stays_committed_when_on_accept_panics() {
        use super::{SubmitTicket, settle_then_accept, validate_reserved_tokens};
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::sync::Arc;

        let book = Arc::new(book_split());
        let f = fence(1, 1);

        let local = book.reserve(QueueKind::Graphics);
        let panicked_local = catch_unwind(AssertUnwindSafe(|| {
            let _ = settle_then_accept::<()>(SubmitTicket::Local(local), Some((f, 10)), Ok(()), || {
                panic!("on_accept panic for local ticket");
            });
        }));
        assert!(panicked_local.is_err());
        assert_eq!(book.values(|line| line.submitted), [1, 0, 0]);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(9))), [0, 0, 0]);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(10))), [1, 0, 0]);

        let reserved = book.reserve_token(QueueKind::Graphics);
        let ticket = validate_reserved_tokens(book.id, book.owner, vec![reserved]).unwrap().unwrap();
        let panicked_reserved = catch_unwind(AssertUnwindSafe(|| {
            let _ = settle_then_accept::<()>(ticket, Some((f, 20)), Ok(()), || {
                panic!("on_accept panic for reserved ticket");
            });
        }));
        assert!(panicked_reserved.is_err());
        assert_eq!(book.values(|line| line.submitted), [2, 0, 0]);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(19))), [1, 0, 0]);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(20))), [2, 0, 0]);

        let err_tok = book.reserve_token(QueueKind::Graphics);
        let err_ticket = validate_reserved_tokens(book.id, book.owner, vec![err_tok]).unwrap().unwrap();
        let mut called = false;
        let res = settle_then_accept(err_ticket, Some((f, 30)), Err(boom()), || {
            called = true;
        });
        assert!(res.is_err());
        assert!(!called);
        assert_eq!(book.values(|line| line.advance(&mut |_| Some(20))), [3, 0, 0]);
    }
}

#[cfg(test)]
mod device_lifetime_tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Barrier};

    use super::DeviceLifetime;

    #[test]
    fn nested_reader_does_not_deadlock_against_queued_shutdown_and_post_shutdown_returns_none() {
        let life = Arc::new(DeviceLifetime::new());
        let entered_read = Arc::new(Barrier::new(2));
        let writer_started = Arc::new(AtomicBool::new(false));
        let writer_finished = Arc::new(AtomicBool::new(false));

        let life_w = Arc::clone(&life);
        let entered_w = Arc::clone(&entered_read);
        let started_w = Arc::clone(&writer_started);
        let finished_w = Arc::clone(&writer_finished);
        let writer = std::thread::spawn(move || {
            entered_w.wait();
            started_w.store(true, Ordering::Release);
            let mut alive = life_w.write();
            *alive = false;
            finished_w.store(true, Ordering::Release);
        });

        let outer = life.try_read().expect("device alive before shutdown");
        entered_read.wait();
        while !writer_started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert!(!writer_finished.load(Ordering::Acquire), "writer must wait for live reader");
        let nested = life.try_read().expect("nested read on holder thread must not deadlock");
        drop(nested);
        assert!(!writer_finished.load(Ordering::Acquire), "writer must wait until outer guard drops");
        drop(outer);

        writer.join().expect("writer thread panicked");
        assert!(writer_finished.load(Ordering::Acquire));
        assert!(life.try_read().is_none(), "post-shutdown reader must observe destroyed");
    }

    #[test]
    fn fresh_reader_returns_none_without_blocking_while_shutdown_holds_write_lock() {
        let life = Arc::new(DeviceLifetime::new());
        let write_guard = life.write();
        let life_r = Arc::clone(&life);
        let reader = std::thread::spawn(move || life_r.try_read().is_none());
        assert!(reader.join().expect("reader thread panicked"));
        drop(write_guard);
        assert!(life.try_read().is_some(), "read succeeds once write lock drops without marking dead");
    }

    #[test]
    fn shutdown_allows_owner_teardown_then_skips_manager_drops_without_touching_device() {
        use std::sync::atomic::AtomicUsize;

        struct GuardedManager {
            life: Arc<DeviceLifetime>,
            device_calls: Arc<AtomicUsize>,
            cpu_cleanups: Arc<AtomicUsize>,
            fail_if_touched_after_shutdown: Arc<AtomicBool>,
        }

        impl Drop for GuardedManager {
            fn drop(&mut self) {
                self.cpu_cleanups.fetch_add(1, Ordering::AcqRel);
                let Some(_alive) = self.life.try_read() else {
                    return;
                };
                assert!(
                    !self.fail_if_touched_after_shutdown.load(Ordering::Acquire),
                    "manager Drop touched VkDevice after shutdown destroyed it"
                );
                self.device_calls.fetch_add(1, Ordering::AcqRel);
            }
        }

        let life = Arc::new(DeviceLifetime::new());
        let device_calls = Arc::new(AtomicUsize::new(0));
        let cpu_cleanups = Arc::new(AtomicUsize::new(0));
        let destroyed = Arc::new(AtomicBool::new(false));

        let pre_shutdown_mgr = GuardedManager {
            life: Arc::clone(&life),
            device_calls: Arc::clone(&device_calls),
            cpu_cleanups: Arc::clone(&cpu_cleanups),
            fail_if_touched_after_shutdown: Arc::clone(&destroyed),
        };
        let post_shutdown_mgrs: Vec<GuardedManager> = (0..11)
            .map(|_| GuardedManager {
                life: Arc::clone(&life),
                device_calls: Arc::clone(&device_calls),
                cpu_cleanups: Arc::clone(&cpu_cleanups),
                fail_if_touched_after_shutdown: Arc::clone(&destroyed),
            })
            .collect();

        {
            let mut alive = life.write();
            {
                let _nested = life.enter_writer_nested();
                assert!(life.try_read().is_some(), "owner thread must destroy pipelines during shutdown_quiesced");
                let life_bg = Arc::clone(&life);
                let blocked_other = std::thread::spawn(move || life_bg.try_read().is_none())
                    .join()
                    .expect("bg thread");
                assert!(blocked_other, "other threads must not touch device during shutdown_quiesced");
                drop(pre_shutdown_mgr);
            }
            *alive = false;
            destroyed.store(true, Ordering::Release);
        }

        assert_eq!(device_calls.load(Ordering::Acquire), 1);
        assert_eq!(cpu_cleanups.load(Ordering::Acquire), 1);
        drop(post_shutdown_mgrs);
        assert_eq!(device_calls.load(Ordering::Acquire), 1, "no manager Drop may touch destroyed VkDevice");
        assert_eq!(cpu_cleanups.load(Ordering::Acquire), 12, "CPU cleanups still run on drop");
    }

    #[test]
    fn idle_wait_allows_teardown_only_on_ok_or_device_lost() {
        use ash::vk;
        use super::idle_wait_allows_teardown;

        assert!(idle_wait_allows_teardown(Ok(())));
        assert!(idle_wait_allows_teardown(Err(vk::Result::ERROR_DEVICE_LOST)));
        assert!(!idle_wait_allows_teardown(Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)));
        assert!(!idle_wait_allows_teardown(Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)));
    }

    #[test]
    fn lifetime_shards_are_cache_padded_and_stable_per_thread() {
        use super::{LIFETIME_SHARDS, LifetimeShard, thread_lifetime_shard};

        assert_eq!(LIFETIME_SHARDS, 16);
        assert!(std::mem::align_of::<LifetimeShard>() >= 64);
        assert!(std::mem::size_of::<LifetimeShard>() >= 64);

        let mut seen = [false; LIFETIME_SHARDS];
        let handles: Vec<_> = (0..LIFETIME_SHARDS)
            .map(|_| {
                std::thread::spawn(|| {
                    let first = thread_lifetime_shard();
                    let second = thread_lifetime_shard();
                    assert!(first < LIFETIME_SHARDS);
                    assert_eq!(first, second, "shard index must be stable per thread");
                    first
                })
            })
            .collect();
        for h in handles {
            seen[h.join().expect("shard probe thread panicked")] = true;
        }
        assert!(seen.iter().filter(|&&hit| hit).count() >= 2);
    }

    #[test]
    fn eight_readers_vs_teardown_stress_no_post_teardown_live_reads() {
        use std::sync::atomic::AtomicUsize;

        const READERS: usize = 8;
        const ROUNDS: usize = 16;

        for _ in 0..ROUNDS {
            let life = Arc::new(DeviceLifetime::new());
            let start = Arc::new(Barrier::new(READERS + 1));
            let readers_ready = Arc::new(AtomicUsize::new(0));
            let active_readers = Arc::new(AtomicUsize::new(0));
            let teardown_active = Arc::new(AtomicBool::new(false));
            let teardown_done = Arc::new(AtomicBool::new(false));

            let mut handles = Vec::with_capacity(READERS);
            for _ in 0..READERS {
                let life_r = Arc::clone(&life);
                let start_r = Arc::clone(&start);
                let ready_r = Arc::clone(&readers_ready);
                let active_r = Arc::clone(&active_readers);
                let td_active_r = Arc::clone(&teardown_active);
                let td_done_r = Arc::clone(&teardown_done);
                handles.push(std::thread::spawn(move || {
                    let mut signaled_ready = false;
                    start_r.wait();
                    for iter in 0..200_000usize {
                        if let Some(guard) = life_r.try_read() {
                            assert!(
                                !td_active_r.load(Ordering::Acquire),
                                "reader entered during exclusive teardown"
                            );
                            assert!(
                                !td_done_r.load(Ordering::Acquire),
                                "reader observed live after teardown completed"
                            );
                            active_r.fetch_add(1, Ordering::AcqRel);
                            if !signaled_ready {
                                signaled_ready = true;
                                ready_r.fetch_add(1, Ordering::Release);
                            }
                            if iter % 8 == 0 {
                                let nested = life_r
                                    .try_read()
                                    .expect("nested read on live holder must succeed");
                                drop(nested);
                            }
                            active_r.fetch_sub(1, Ordering::AcqRel);
                            drop(guard);
                        } else if td_done_r.load(Ordering::Acquire) {
                            for _ in 0..16 {
                                assert!(
                                    life_r.try_read().is_none(),
                                    "post-teardown read must return None"
                                );
                            }
                            break;
                        } else {
                            std::thread::yield_now();
                        }
                    }
                }));
            }

            start.wait();
            for _ in 0..50_000 {
                if readers_ready.load(Ordering::Acquire) > 0 {
                    break;
                }
                std::thread::yield_now();
            }

            {
                let mut alive = life.write();
                assert_eq!(
                    active_readers.load(Ordering::Acquire),
                    0,
                    "teardown must exclude all active readers across all shards"
                );
                teardown_active.store(true, Ordering::Release);
                std::thread::yield_now();
                assert_eq!(
                    active_readers.load(Ordering::Acquire),
                    0,
                    "no new reader may enter while teardown holds write locks"
                );
                *alive = false;
            }
            teardown_done.store(true, Ordering::Release);

            for h in handles {
                h.join().expect("reader thread panicked");
            }
            assert!(
                life.shards.iter().all(|s| !*s.0.read().unwrap_or_else(|e| e.into_inner())),
                "all 16 shards must observe alive == false after teardown"
            );
            assert!(life.try_read().is_none(), "post-teardown read must return None");
        }
    }
}
