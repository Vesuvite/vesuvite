use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use ash::vk;
use vesuvite_gpu_abi::{
    BackendError, BackendResult, BarrierLayout, BufferId, ClearValue, DxgiFormat, FenceHandle, HeapId, ImageId,
    MemoryKind, MemoryPool, PlacedSubresourceFootprint, QueueKind, ResourceDesc, SampleDesc,
    SparseBindOp, StreamedAllocInfo, SubresourceFootprint,
};

use super::device::VkDevice;
use super::handles::HandleTable;
use super::memory::{AllocToken, MemoryManager, align_up, vk_err};

#[cfg(test)]
mod bench;
mod addresses;
mod helpers;
pub(crate) mod kept;
mod looked;
#[cfg(test)]
mod listed;
mod store;
mod store_vk;
#[cfg(test)]
mod tests;
mod texel_range;
mod title_buffers;
#[cfg(test)]
mod texel_range_tests;
mod view_cache;

use helpers::*;
pub use helpers::{build_format_list, vk_format_texel_block_size};
pub(crate) use addresses::Naming;
pub(crate) use looked::ViewOn;
#[cfg(test)]
pub(crate) use addresses::{counts as address_counts, range_among};
#[cfg(test)]
pub(crate) use looked::lives_among;
pub use texel_range::{KindStart, TexelRange, TexelRangeFault, TexelStarts, texel_view_range};
use view_cache::ViewCache;

const DIM_BUFFER: u32 = 1;
const DIM_TEXTURE1D: u32 = 2;
const DIM_TEXTURE2D: u32 = 3;
const DIM_TEXTURE3D: u32 = 4;

const FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
const FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x2;
const FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;
const FLAG_DENY_SHADER_RESOURCE: u32 = 0x8;

const ROW_PITCH_ALIGNMENT: u64 = 256;
const SUBRESOURCE_PLACEMENT_ALIGNMENT: u64 = 512;
const DUMMY_ZERO_BUFFER_SIZE: u64 = 64 << 10;
const RT_POOL_MAX_BUFFER_BYTES: u64 = 32 << 20;
const RT_POOL_MAX_TOTAL_BYTES: u64 = 64 << 20;
const RT_POOL_MAX_COUNT: usize = 64;

pub fn is_depth_dxgi(fmt: DxgiFormat) -> bool {
    matches!(
        vesuvite_gpu_abi::host_aspects(fmt, false),
        vesuvite_gpu_abi::HostAspects::Depth | vesuvite_gpu_abi::HostAspects::DepthStencil
    )
}

static D24S8_SUPPORTED: AtomicBool = AtomicBool::new(true);
static D24_FALLBACK_DEPTH_COPIES: AtomicU64 = AtomicU64::new(0);

pub fn publish_d24s8_support(supported: bool) {
    D24S8_SUPPORTED.store(supported, Ordering::Relaxed);
}

pub fn d24s8_supported() -> bool {
    D24S8_SUPPORTED.load(Ordering::Relaxed)
}

pub fn d24_fallback_depth_copies() -> u64 {
    D24_FALLBACK_DEPTH_COPIES.load(Ordering::Relaxed)
}

pub(crate) fn is_d24s8_dxgi(fmt: DxgiFormat) -> bool {
    matches!(fmt.0, 44..=47 | 118..=120 | 191)
}

/// True when a D24S8-declared image is backed by D32S8, so its depth aspect holds float bits, not 24-bit unorm.
pub(crate) fn is_d24_fallback_backed(desc_format: DxgiFormat, vk_format: vk::Format) -> bool {
    is_d24s8_dxgi(desc_format) && vk_format == vk::Format::D32_SFLOAT_S8_UINT
}

pub(crate) fn note_d24_fallback_depth_copy(site: &'static str, src: vk::Format, dst: vk::Format) {
    let n = D24_FALLBACK_DEPTH_COPIES.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        tracing::warn!(
            n,
            site,
            ?src,
            ?dst,
            "depth bits of a D24S8 image backed by D32_SFLOAT_S8_UINT are float, not 24-bit unorm; copy is not converted"
        );
    }
}

pub fn dxgi_to_vk_format(fmt: DxgiFormat, is_depth: bool) -> vk::Format {
    dxgi_to_vk_format_with(fmt, is_depth, d24s8_supported())
}

pub(crate) fn dxgi_to_vk_format_with(fmt: DxgiFormat, is_depth: bool, d24s8: bool) -> vk::Format {
    let d24s8_format = if d24s8 {
        vk::Format::D24_UNORM_S8_UINT
    } else {
        vk::Format::D32_SFLOAT_S8_UINT
    };
    match fmt.0 {
        0 => vk::Format::UNDEFINED,
        1 | 2 => vk::Format::R32G32B32A32_SFLOAT,
        3 => vk::Format::R32G32B32A32_UINT,
        4 => vk::Format::R32G32B32A32_SINT,
        5 | 6 => vk::Format::R32G32B32_SFLOAT,
        7 => vk::Format::R32G32B32_UINT,
        8 => vk::Format::R32G32B32_SINT,
        9 | 10 => vk::Format::R16G16B16A16_SFLOAT,
        11 => vk::Format::R16G16B16A16_UNORM,
        12 => vk::Format::R16G16B16A16_UINT,
        13 => vk::Format::R16G16B16A16_SNORM,
        14 => vk::Format::R16G16B16A16_SINT,
        15 | 16 => vk::Format::R32G32_SFLOAT,
        17 => vk::Format::R32G32_UINT,
        18 => vk::Format::R32G32_SINT,
        19..=22 => vk::Format::D32_SFLOAT_S8_UINT,
        23 | 24 => vk::Format::A2B10G10R10_UNORM_PACK32,
        25 => vk::Format::A2B10G10R10_UINT_PACK32,
        26 => vk::Format::B10G11R11_UFLOAT_PACK32,
        27 | 28 => vk::Format::R8G8B8A8_UNORM,
        29 => vk::Format::R8G8B8A8_SRGB,
        30 => vk::Format::R8G8B8A8_UINT,
        31 => vk::Format::R8G8B8A8_SNORM,
        32 => vk::Format::R8G8B8A8_SINT,
        33 | 34 => vk::Format::R16G16_SFLOAT,
        35 => vk::Format::R16G16_UNORM,
        36 => vk::Format::R16G16_UINT,
        37 => vk::Format::R16G16_SNORM,
        38 => vk::Format::R16G16_SINT,
        39 => {
            if is_depth {
                vk::Format::D32_SFLOAT
            } else {
                vk::Format::R32_UINT
            }
        }
        40 => vk::Format::D32_SFLOAT,
        41 => vk::Format::R32_SFLOAT,
        42 => vk::Format::R32_UINT,
        43 => vk::Format::R32_SINT,
        44..=47 => d24s8_format,
        48 | 49 => vk::Format::R8G8_UNORM,
        50 => vk::Format::R8G8_UINT,
        51 => vk::Format::R8G8_SNORM,
        52 => vk::Format::R8G8_SINT,
        53 => {
            if is_depth {
                vk::Format::D16_UNORM
            } else {
                vk::Format::R16_UNORM
            }
        }
        54 => vk::Format::R16_SFLOAT,
        55 => vk::Format::D16_UNORM,
        56 => vk::Format::R16_UNORM,
        57 => vk::Format::R16_UINT,
        58 => vk::Format::R16_SNORM,
        59 => vk::Format::R16_SINT,
        60 | 61 => vk::Format::R8_UNORM,
        62 => vk::Format::R8_UINT,
        63 => vk::Format::R8_SNORM,
        64 => vk::Format::R8_SINT,
        65 => vk::Format::A8_UNORM_KHR,
        67 => vk::Format::E5B9G9R9_UFLOAT_PACK32,
        68 => vk::Format::G8B8G8R8_422_UNORM,
        69 => vk::Format::B8G8R8G8_422_UNORM,
        70 | 71 => vk::Format::BC1_RGBA_UNORM_BLOCK,
        72 => vk::Format::BC1_RGBA_SRGB_BLOCK,
        73 | 74 => vk::Format::BC2_UNORM_BLOCK,
        75 => vk::Format::BC2_SRGB_BLOCK,
        76 | 77 => vk::Format::BC3_UNORM_BLOCK,
        78 => vk::Format::BC3_SRGB_BLOCK,
        79 | 80 => vk::Format::BC4_UNORM_BLOCK,
        81 => vk::Format::BC4_SNORM_BLOCK,
        82 | 83 => vk::Format::BC5_UNORM_BLOCK,
        84 => vk::Format::BC5_SNORM_BLOCK,
        85 => vk::Format::R5G6B5_UNORM_PACK16,
        86 => vk::Format::A1R5G5B5_UNORM_PACK16,
        87 | 88 | 90 | 92 => vk::Format::B8G8R8A8_UNORM,
        89 => vk::Format::A2B10G10R10_UNORM_PACK32,
        91 | 93 => vk::Format::B8G8R8A8_SRGB,
        94 | 95 => vk::Format::BC6H_UFLOAT_BLOCK,
        96 => vk::Format::BC6H_SFLOAT_BLOCK,
        97 | 98 => vk::Format::BC7_UNORM_BLOCK,
        99 => vk::Format::BC7_SRGB_BLOCK,
        100 => vk::Format::R8G8B8A8_UNORM,
        101 => vk::Format::A2B10G10R10_UNORM_PACK32,
        102 => vk::Format::R16G16B16A16_UNORM,
        103 | 106 => vk::Format::G8_B8R8_2PLANE_420_UNORM,
        104 => vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
        105 => vk::Format::G16_B16R16_2PLANE_420_UNORM,
        107 => vk::Format::G8B8G8R8_422_UNORM,
        115 => vk::Format::A4R4G4B4_UNORM_PACK16,
        116 => vk::Format::B10G11R11_UFLOAT_PACK32,
        117 => vk::Format::A2B10G10R10_UNORM_PACK32,
        118..=120 => d24s8_format,
        189 => vk::Format::A2B10G10R10_SNORM_PACK32,
        190 => vk::Format::R4G4_UNORM_PACK8,
        191 => d24s8_format,
        _ => vk::Format::UNDEFINED,
    }
}

pub fn vk_format_aspect(fmt: vk::Format) -> vk::ImageAspectFlags {
    match fmt {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
        vk::Format::D16_UNORM_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

fn is_clearable_vk_format(fmt: vk::Format) -> bool {
    !matches!(
        fmt,
        vk::Format::UNDEFINED
            | vk::Format::BC1_RGBA_UNORM_BLOCK
            | vk::Format::BC1_RGBA_SRGB_BLOCK
            | vk::Format::BC2_UNORM_BLOCK
            | vk::Format::BC2_SRGB_BLOCK
            | vk::Format::BC3_UNORM_BLOCK
            | vk::Format::BC3_SRGB_BLOCK
            | vk::Format::BC4_UNORM_BLOCK
            | vk::Format::BC4_SNORM_BLOCK
            | vk::Format::BC5_UNORM_BLOCK
            | vk::Format::BC5_SNORM_BLOCK
            | vk::Format::BC6H_UFLOAT_BLOCK
            | vk::Format::BC6H_SFLOAT_BLOCK
            | vk::Format::BC7_UNORM_BLOCK
            | vk::Format::BC7_SRGB_BLOCK
            | vk::Format::G8B8G8R8_422_UNORM
            | vk::Format::B8G8R8G8_422_UNORM
            | vk::Format::G8_B8R8_2PLANE_420_UNORM
            | vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
            | vk::Format::G16_B16R16_2PLANE_420_UNORM
    )
}

#[derive(Clone, Copy, Debug)]
pub struct VkBufferEntry {
    pub buffer: vk::Buffer,
    pub alloc: Option<AllocToken>,
    pub gpu_va: u64,
    pub mapped: Option<*mut u8>,
    pub desc: ResourceDesc,
    pub vk_size: u64,
    pub pool: MemoryPool,
    pub sparse: bool,
}

unsafe impl Send for VkBufferEntry {}
unsafe impl Sync for VkBufferEntry {}

#[derive(Clone, Copy, Debug)]
pub struct VkImageEntry {
    pub image: vk::Image,
    pub alloc: Option<AllocToken>,
    pub desc: ResourceDesc,
    pub vk_format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub usage: vk::ImageUsageFlags,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub swapchain_owned: bool,
    pub can_clear: bool,
}

unsafe impl Send for VkImageEntry {}
unsafe impl Sync for VkImageEntry {}

impl VkImageEntry {
    pub(crate) fn shape(&self, split_ds_layouts: bool) -> vesuvite_gpu_abi::ImageShape {
        let has_depth = self.aspect.contains(vk::ImageAspectFlags::DEPTH);
        let has_stencil = self.aspect.contains(vk::ImageAspectFlags::STENCIL);
        let host_aspects = if has_depth && has_stencil {
            vesuvite_gpu_abi::HostAspects::DepthStencil
        } else if has_depth {
            vesuvite_gpu_abi::HostAspects::Depth
        } else {
            vesuvite_gpu_abi::HostAspects::Color
        };
        vesuvite_gpu_abi::ImageShape {
            mips: self.mip_levels.max(1),
            layers: self.array_layers.max(1),
            guest_planes: vesuvite_gpu_abi::format_geometry(self.desc.format).guest_planes as u32,
            host_aspects,
            split_ds_layouts,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ImageViewKey {
    view_type: i32,
    format: i32,
    aspect: u32,
    base_mip: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
    slice_offset: u32,
    slice_count: u32,
    swizzle: [i32; 4],
    usage: vk::ImageUsageFlags,
    min_lod_bits: u32,
}

impl std::hash::Hash for ImageViewKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let pack = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
        let [r, g, b, a] = self.swizzle.map(|c| c as u32);
        state.write_u64(pack(self.view_type as u32, self.format as u32));
        state.write_u64(pack(self.aspect, self.usage.as_raw()));
        state.write_u64(pack(self.base_mip, self.mip_count));
        state.write_u64(pack(self.base_layer, self.layer_count));
        state.write_u64(pack(self.slice_offset, self.slice_count));
        state.write_u64(pack(r, g));
        state.write_u64(pack(b, a));
        state.write_u32(self.min_lod_bits);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct BufferViewKey {
    format: i32,
    offset: u64,
    range: u64,
}

struct BufferRecord {
    entry: VkBufferEntry,
    views: ViewCache<BufferViewKey, vk::BufferView>,
}

impl BufferRecord {
    fn new(entry: VkBufferEntry) -> Self {
        Self {
            entry,
            views: ViewCache::new(),
        }
    }
}

/// Frees a retired image's views, `vk::Image` and memory when its last [`ImageRef`] drops.
struct ImageTeardown {
    device: Arc<VkDevice>,
    memory: Arc<MemoryManager>,
}

impl ImageTeardown {
    fn run(&self, record: &ImageRecord) {
        let Some(_alive) = self.device.try_live_read() else {
            return;
        };
        record.views.destroy_all(|view| unsafe {
            self.device.raw.destroy_image_view(view, None);
        });
        if !record.entry.swapchain_owned {
            unsafe {
                self.device.raw.destroy_image(record.entry.image, None);
            }
            if let Some(token) = record.entry.alloc {
                self.memory.free(token);
            }
        }
    }
}

/// Allocation and byte range `[offset, offset + size)` bound to an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ImageBacking {
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) offset: u64,
    pub(crate) size: std::num::NonZeroU64,
}

const _: () = assert!(size_of::<Option<ImageBacking>>() == 24);

impl ImageBacking {
    pub(crate) fn new(memory: vk::DeviceMemory, offset: u64, size: u64) -> Option<Self> {
        if memory == vk::DeviceMemory::null() {
            return None;
        }
        Some(Self { memory, offset, size: std::num::NonZeroU64::new(size)? })
    }

    pub(crate) fn size(self) -> u64 {
        self.size.get()
    }

    /// Whether two bound images share at least one byte of one Vulkan allocation.
    pub(crate) fn overlaps(self, other: Self) -> bool {
        self.memory == other.memory
            && if self.offset <= other.offset {
                other.offset - self.offset < self.size.get()
            } else {
                self.offset - other.offset < other.size.get()
            }
    }
}

/// Why an image has no recorded memory backing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnknownBacking {
    Swapchain,
    Unrecorded,
}

impl UnknownBacking {
    pub(crate) const COUNT: usize = 2;

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Swapchain => "swapchain",
            Self::Unrecorded => "unrecorded",
        }
    }
}

pub(crate) struct ImageRecord {
    entry: VkImageEntry,
    views: ViewCache<ImageViewKey, vk::ImageView>,
    aliased: bool,
    /// Bound range of a placed image (its `entry.alloc` stays `None` so teardown never frees its heap).
    placed: Option<ImageBacking>,
    /// Who the image's next barrier is tied to: nobody yet, the pending claim of an unsubmitted recording, or a committed first use.
    first_use: Mutex<FirstUseState>,
    destroyed: AtomicBool,
    teardown: OnceLock<ImageTeardown>,
}

impl Drop for ImageRecord {
    fn drop(&mut self) {
        if let Some(teardown) = self.teardown.take() {
            teardown.run(self);
        }
    }
}

impl ImageRecord {
    fn new(entry: VkImageEntry) -> Self {
        Self::with_alias(entry, false)
    }

    fn with_alias(entry: VkImageEntry, aliased: bool) -> Self {
        Self {
            first_use: Mutex::new(FirstUseState::new(!(entry.swapchain_owned || aliased))),
            aliased,
            placed: None,
            entry,
            views: ViewCache::new(),
            destroyed: AtomicBool::new(false),
            teardown: OnceLock::new(),
        }
    }

    pub(crate) fn entry(&self) -> VkImageEntry {
        self.entry
    }

    /// Memory allocation and byte range behind this image, or why none is recorded.
    pub(crate) fn backing(&self) -> Result<ImageBacking, UnknownBacking> {
        if let Some(placed) = self.placed {
            return Ok(placed);
        }
        if let Some(token) = self.entry.alloc
            && let Some(backing) = ImageBacking::new(token.memory, token.offset, token.size)
        {
            return Ok(backing);
        }
        Err(if self.entry.swapchain_owned { UnknownBacking::Swapchain } else { UnknownBacking::Unrecorded })
    }

    /// Set when the image leaves its table slot, so a held [`ImageRef`] starts no new use of it.
    pub(crate) fn mark_destroyed(&self) {
        self.destroyed.store(true, Ordering::Release);
    }

    pub(crate) fn is_destroyed(&self) -> bool {
        self.destroyed.load(Ordering::Acquire)
    }

    fn first_use_state(&self) -> std::sync::MutexGuard<'_, FirstUseState> {
        self.first_use.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[cfg(test)]
    pub(crate) fn hold_views(&self) -> impl Drop + '_ {
        self.views.alive.write().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[cfg(test)]
    pub(crate) fn has_views(&self) -> bool {
        !self.views.values().is_empty()
    }

    #[cfg(test)]
    pub(crate) fn hold_first_use(&self) -> impl Drop + '_ {
        self.first_use_state()
    }

    /// Revokes `claim`, taken by a recording that is never submitted, and drops it from the unsubmitted ops; the image's other pending ops and committed generation stay.
    pub(crate) fn restore_first_use(&self, claim: &FirstUseClaim) {
        let mut state = self.first_use_state();
        if claim.settle(FirstUseClaim::REVOKED) {
            state.drop_claim(claim);
        }
    }

    /// A submit of the recording holding `claim` was accepted: its first-use transition is on the GPU timeline and leaves the image's contents defined.
    pub(crate) fn commit_first_use(&self, claim: &FirstUseClaim) {
        let mut state = self.first_use_state();
        if claim.settle(FirstUseClaim::COMMITTED) {
            state.commit_claim(claim);
            state.base_committed = true;
        }
    }

    /// A placed image; one the title creates in a layout is taken there by the init pass, so its first barrier keeps that layout.
    fn placed(entry: VkImageEntry, initial_layout: u32) -> Self {
        let entry = VkImageEntry { can_clear: false, ..entry };
        let mut record = Self::with_alias(entry, true);
        record.first_use = Mutex::new(FirstUseState::new(placed_in_layout(initial_layout)));
        record
    }

    fn with_backing(mut self, memory: vk::DeviceMemory, offset: u64, size: u64) -> Self {
        self.placed = ImageBacking::new(memory, offset, size);
        self
    }

    /// Whether `take_use` would claim a first-use (`UNDEFINED -> GENERAL`) transition right now.
    pub(crate) fn awaits_first_use(&self) -> bool {
        self.first_use_state().awaits_first_use()
    }

    /// An aliasing barrier made this image the incoming one: its next barrier is a handover again, and every pending claim stays pending for the recordings relying on it. Returns the rearm, which its recording commits or restores.
    fn rearm(&self) -> Option<FirstUseRearm> {
        self.aliased.then(|| {
            let rearm = FirstUseRearm::new();
            self.first_use_state().pending.push(PendingFirstUse::Rearm(rearm.clone()));
            rearm
        })
    }

    /// A submit of the recording holding `rearm` was accepted: the handover is on the GPU timeline, so the image's contents are undefined until a later first use.
    pub(crate) fn commit_rearm(&self, rearm: &FirstUseRearm) {
        let mut state = self.first_use_state();
        if rearm.settle(FirstUseRearm::COMMITTED) {
            state.commit_rearm(rearm);
            state.base_committed = false;
        }
    }

    /// Undoes a [`Self::rearm`] by a recording that is never submitted; the image's other pending ops and committed generation stay.
    pub(crate) fn restore_rearm(&self, rearm: &FirstUseRearm) {
        let mut state = self.first_use_state();
        if rearm.settle(FirstUseRearm::REVOKED) {
            state.drop_rearm(rearm);
        }
    }

    /// The barrier's [`ImageUse`], and its tie to the image's first use: the claim it took, or the still-unsubmitted claim it relies on.
    pub(crate) fn take_use(&self) -> (ImageUse, Option<FirstUseTie>) {
        self.first_use_state().take_use(self.aliased)
    }
}

/// One image's first-use state claimed atomically by [`claim_first_uses`].
pub(crate) struct ClaimedImage {
    pub(crate) image: ImageRef,
    pub(crate) image_use: ImageUse,
    pub(crate) tie: Option<FirstUseTie>,
}

/// Locks each distinct image's `first_use` state in ascending pointer order, validates `check` against those states, and claims all of them under the same hold; on error nothing is claimed.
pub(crate) fn claim_first_uses<E>(
    images: &[ImageRef],
    check: impl FnOnce(&[bool]) -> Result<(), E>,
) -> Result<Vec<ClaimedImage>, E> {
    let mut order: Vec<usize> = Vec::with_capacity(images.len());
    for (idx, img) in images.iter().enumerate() {
        if !order.iter().any(|&seen| Arc::ptr_eq(&images[seen].0, &img.0)) {
            order.push(idx);
        }
    }
    order.sort_unstable_by_key(|&idx| Arc::as_ptr(&images[idx].0) as usize);

    let mut guards: Vec<(usize, std::sync::MutexGuard<'_, FirstUseState>)> = Vec::with_capacity(order.len());
    for idx in order {
        guards.push((idx, images[idx].first_use_state()));
    }

    let mut awaited = vec![false; images.len()];
    for (i, img) in images.iter().enumerate() {
        let &(_, ref guard) = guards.iter().find(|&&(idx, _)| Arc::ptr_eq(&images[idx].0, &img.0)).expect("deduplicated");
        awaited[i] = guard.awaits_first_use();
    }
    check(&awaited)?;

    let mut claimed = Vec::with_capacity(guards.len());
    for (idx, guard) in &mut guards {
        let image = images[*idx].clone();
        let (image_use, tie) = guard.take_use(image.aliased);
        claimed.push(ClaimedImage { image, image_use, tie });
    }
    drop(guards);
    Ok(claimed)
}

/// Where an image's next barrier stands against its first use: the generation submitted so far, and the claims and rearms of unsubmitted recordings in recording order, the last of which decides.
#[derive(Debug)]
struct FirstUseState {
    base_committed: bool,
    pending: Vec<PendingFirstUse>,
}

impl FirstUseState {
    fn new(base_committed: bool) -> Self {
        Self { base_committed, pending: Vec::new() }
    }

    fn awaits_first_use(&self) -> bool {
        match self.pending.last() {
            Some(PendingFirstUse::Claim(_)) => false,
            None if self.base_committed => false,
            Some(PendingFirstUse::Rearm(_)) | None => true,
        }
    }

    fn take_use(&mut self, aliased: bool) -> (ImageUse, Option<FirstUseTie>) {
        let tie = match self.pending.last() {
            Some(PendingFirstUse::Claim(claim)) => Some(FirstUseTie::Pending(claim.clone())),
            None if self.base_committed => None,
            before => {
                let claim = FirstUseClaim::new(match before {
                    Some(PendingFirstUse::Rearm(rearm)) => Some(rearm.clone()),
                    _ => None,
                });
                self.pending.push(PendingFirstUse::Claim(claim.clone()));
                Some(FirstUseTie::Claimed(claim))
            }
        };
        let first = matches!(tie, Some(FirstUseTie::Claimed(_)));
        (ImageUse { aliased, first }, tie)
    }

    fn drop_claim(&mut self, claim: &FirstUseClaim) {
        self.pending.retain(|op| !matches!(op, PendingFirstUse::Claim(c) if c == claim));
    }

    fn commit_claim(&mut self, claim: &FirstUseClaim) {
        if let Some(pos) = self.pending.iter().position(|op| matches!(op, PendingFirstUse::Claim(c) if c == claim)) {
            self.pending.drain(..=pos);
        }
    }

    fn drop_rearm(&mut self, rearm: &FirstUseRearm) {
        self.pending.retain(|op| match op {
            PendingFirstUse::Rearm(r) => r != rearm,
            PendingFirstUse::Claim(c) if c.after_rearm() == Some(rearm) => {
                c.settle(FirstUseClaim::REVOKED);
                false
            }
            PendingFirstUse::Claim(_) => true,
        });
    }

    fn commit_rearm(&mut self, rearm: &FirstUseRearm) {
        if let Some(pos) = self.pending.iter().position(|op| matches!(op, PendingFirstUse::Rearm(r) if r == rearm)) {
            self.pending.drain(..=pos);
        }
    }
}

#[derive(Debug)]
enum PendingFirstUse {
    Claim(FirstUseClaim),
    Rearm(FirstUseRearm),
}

/// One recording's aliasing rearm of an image; it settles once, committed or revoked, like a claim.
#[derive(Clone, Debug)]
pub(crate) struct FirstUseRearm(Arc<AtomicU8>);

impl FirstUseRearm {
    const PENDING: u8 = 0;
    const COMMITTED: u8 = 1;
    const REVOKED: u8 = 2;

    fn new() -> Self {
        Self(Arc::new(AtomicU8::new(Self::PENDING)))
    }

    fn settle(&self, state: u8) -> bool {
        self.0.compare_exchange(Self::PENDING, state, Ordering::AcqRel, Ordering::Acquire).is_ok()
    }

    pub(crate) fn is_committed(&self) -> bool {
        self.0.load(Ordering::Acquire) == Self::COMMITTED
    }

    pub(crate) fn is_revoked(&self) -> bool {
        self.0.load(Ordering::Acquire) == Self::REVOKED
    }
}

impl PartialEq for FirstUseRearm {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for FirstUseRearm {}

#[derive(Debug)]
struct FirstUseClaimInner {
    state: AtomicU8,
    after_rearm: Option<FirstUseRearm>,
}

/// One recording's claim on an image's first use; it settles once, committed or revoked, whatever the image's later claims.
#[derive(Clone, Debug)]
pub(crate) struct FirstUseClaim(Arc<FirstUseClaimInner>);

impl FirstUseClaim {
    const PENDING: u8 = 0;
    const COMMITTED: u8 = 1;
    const REVOKED: u8 = 2;

    fn new(after_rearm: Option<FirstUseRearm>) -> Self {
        Self(Arc::new(FirstUseClaimInner { state: AtomicU8::new(Self::PENDING), after_rearm }))
    }

    /// Moves a pending claim to `state`; whether it was still pending.
    fn settle(&self, state: u8) -> bool {
        self.0.state.compare_exchange(Self::PENDING, state, Ordering::AcqRel, Ordering::Acquire).is_ok()
    }

    pub(crate) fn is_committed(&self) -> bool {
        self.0.state.load(Ordering::Acquire) == Self::COMMITTED
    }

    pub(crate) fn is_revoked(&self) -> bool {
        self.0.state.load(Ordering::Acquire) == Self::REVOKED
            || self.0.after_rearm.as_ref().is_some_and(FirstUseRearm::is_revoked)
    }

    pub(crate) fn after_rearm(&self) -> Option<&FirstUseRearm> {
        self.0.after_rearm.as_ref()
    }
}

impl PartialEq for FirstUseClaim {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for FirstUseClaim {}

/// How a barrier is tied to its image's first use: it took the claim (and leaves UNDEFINED), or it relies on the claim of a recording not yet submitted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FirstUseTie {
    Claimed(FirstUseClaim),
    Pending(FirstUseClaim),
}

/// A strong hold on an image record that outlives its table slot and keeps its `vk::Image` and views alive; check `is_destroyed()` before starting a new use.
#[derive(Clone)]
pub(crate) struct ImageRef(pub(crate) Arc<ImageRecord>);

impl ImageRef {
    fn lookup(images: &HandleTable<Arc<ImageRecord>>, id: ImageId) -> Option<Self> {
        images.get(id, image_parts).map(Self)
    }

    #[cfg(test)]
    pub(crate) fn test_placed(entry: VkImageEntry, initial_layout: u32, memory: vk::DeviceMemory, offset: u64, size: u64) -> Self {
        Self(Arc::new(ImageRecord::placed(entry, initial_layout).with_backing(memory, offset, size)))
    }
}

impl std::ops::Deref for ImageRef {
    type Target = ImageRecord;

    fn deref(&self) -> &ImageRecord {
        &self.0
    }
}

/// Whether a placed image's title layout is a defined one, which the host takes it to at creation; UNDEFINED leaves it for its first barrier.
pub fn placed_in_layout(initial_layout: u32) -> bool {
    initial_layout != BarrierLayout::UNDEFINED.0
}

/// What a barrier on an image needs beyond its entry: whether it shares heap memory with other resources (placed with ALIAS), and whether this is its first barrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageUse {
    pub aliased: bool,
    pub first: bool,
}

/// An image resolved for a barrier; `first_use` holds the image with the barrier's tie to its first use.
pub(crate) struct BarrierImage {
    pub(crate) entry: VkImageEntry,
    pub(crate) image_use: ImageUse,
    pub(crate) first_use: Option<(ImageRef, FirstUseTie)>,
}

/// Every write an image takes by a stage-specific access; [`barrier_source`]'s caller masks it to the stages it names.
const IMAGE_WRITES: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()
        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::TRANSFER_WRITE.as_raw(),
);

/// The source half of an image barrier: an aliased image the title discards or activates from UNDEFINED, or one still in VK UNDEFINED (swapchain, placed without a layout) leaves UNDEFINED; a handover also waits on every earlier write to the shared memory. A discarded image with memory of its own that is already in GENERAL stays there: keeping its contents satisfies a discard, and without a layout transition the barrier merges like any other. Its source then covers the stages' earlier writes even where the title names none.
pub fn barrier_source(
    image_use: ImageUse,
    from_undefined: bool,
    discard: bool,
    mapped_old: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
) -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
    let handover = image_use.aliased && (image_use.first || from_undefined);
    if handover {
        return (
            vk::ImageLayout::UNDEFINED,
            src_stage | vk::PipelineStageFlags2::ALL_COMMANDS,
            src_access | vk::AccessFlags2::MEMORY_WRITE,
        );
    }
    let keeps_general = !image_use.aliased && mapped_old == vk::ImageLayout::GENERAL;
    if image_use.first || (discard && !keeps_general) {
        return (vk::ImageLayout::UNDEFINED, src_stage, src_access);
    }
    let src_access = if !discard || !src_access.is_empty() || src_stage.is_empty() {
        src_access
    } else if src_stage.contains(vk::PipelineStageFlags2::ALL_COMMANDS) {
        vk::AccessFlags2::MEMORY_WRITE
    } else {
        IMAGE_WRITES
    };
    (mapped_old, src_stage, src_access)
}

#[inline]
fn buffer_parts(id: BufferId) -> (u32, u32) {
    (id.index(), id.generation())
}

#[inline]
fn image_parts(id: ImageId) -> (u32, u32) {
    (id.index(), id.generation())
}

struct PooledRtBuffer {
    buffer: vk::Buffer,
    alloc: AllocToken,
    gpu_va: u64,
    vk_size: u64,
}

struct RtBufferPool {
    entries: Vec<PooledRtBuffer>,
    total_bytes: u64,
}

impl RtBufferPool {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            total_bytes: 0,
        }
    }

    fn try_pop(&mut self, min_size: u64) -> Option<PooledRtBuffer> {
        let max_size = min_size.saturating_mul(2).max(4096);
        let mut best_idx: Option<usize> = None;
        let mut best_size = u64::MAX;
        for (i, entry) in self.entries.iter().enumerate() {
            if entry.vk_size >= min_size && entry.vk_size <= max_size && entry.vk_size < best_size {
                best_size = entry.vk_size;
                best_idx = Some(i);
            }
        }
        let idx = best_idx?;
        let item = self.entries.swap_remove(idx);
        self.total_bytes = self.total_bytes.saturating_sub(item.vk_size);
        Some(item)
    }

    fn try_push(&mut self, item: PooledRtBuffer) -> Option<PooledRtBuffer> {
        if self.entries.len() < RT_POOL_MAX_COUNT
            && self.total_bytes.saturating_add(item.vk_size) <= RT_POOL_MAX_TOTAL_BYTES
        {
            self.total_bytes = self.total_bytes.saturating_add(item.vk_size);
            self.entries.push(item);
            None
        } else {
            Some(item)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BdaEntry {
    buffer: vk::Buffer,
    size: u64,
    mapped: Option<*mut u8>,
    /// Who had it made.
    pool: MemoryPool,
}

unsafe impl Send for BdaEntry {}
unsafe impl Sync for BdaEntry {}

/// Buffer device address ranges, which overlap where placed buffers alias one heap range: keyed by (base, buffer) so aliases never replace each other.
#[derive(Default)]
struct BdaIndex {
    by_base: BTreeMap<(u64, u64), BdaEntry>,
    sizes: BTreeMap<u64, u32>,
    /// The ranges made while [`ResourceStore::watch_new`] was asked for.
    fresh: Vec<(u64, BdaEntry)>,
}

impl BdaIndex {
    fn insert(&mut self, base: u64, entry: BdaEntry) {
        use ash::vk::Handle as _;
        if let Some(old) = self.by_base.insert((base, entry.buffer.as_raw()), entry) {
            self.forget_size(old.size);
        }
        *self.sizes.entry(entry.size).or_default() += 1;
    }

    fn remove(&mut self, base: u64, buffer: vk::Buffer) -> bool {
        use ash::vk::Handle as _;
        let Some(old) = self.by_base.remove(&(base, buffer.as_raw())) else {
            return false;
        };
        self.forget_size(old.size);
        true
    }

    fn forget_size(&mut self, size: u64) {
        if let Some(n) = self.sizes.get_mut(&size) {
            *n -= 1;
            if *n == 0 {
                self.sizes.remove(&size);
            }
        }
    }

    fn widest(&self) -> u64 {
        self.sizes.keys().next_back().copied().unwrap_or(0)
    }

    /// The live range holding `len` bytes from `va`, nearest base first, and whether one that holds `va` but ends before them was passed over: buffers over one memory
    /// share its addresses. One step where none do, else one for each that begins between the one found and `va`; where none holds them, one for each within the
    /// widest below `va`.
    #[inline]
    fn holding(&self, va: u64, len: u64) -> Option<(u64, &BdaEntry, bool)> {
        let (&(base, _), entry) = self.by_base.range(..=(va, u64::MAX)).next_back()?;
        let offset = va - base;
        if offset < entry.size && len <= entry.size - offset { Some((base, entry, false)) } else { self.holding_further_down(va, len) }
    }

    /// [`Self::holding`] where the nearest range does not.
    fn holding_further_down(&self, va: u64, len: u64) -> Option<(u64, &BdaEntry, bool)> {
        let widest = self.widest();
        let mut passed = false;
        for (&(base, _), entry) in self.by_base.range(..=(va, u64::MAX)).rev() {
            let offset = va - base;
            if offset < entry.size {
                if len <= entry.size - offset {
                    return Some((base, entry, passed));
                }
                passed = true;
            }
            if offset >= widest {
                break;
            }
        }
        None
    }

    /// The live range holding `va`, nearest base first.
    fn find(&self, va: u64) -> Option<(u64, BdaEntry)> {
        self.holding(va, 1).map(|(base, entry, _)| (base, *entry))
    }

    /// The live range with the most bytes from `va` on, for a view that none holds whole; of equal ones the nearest.
    fn longest(&self, va: u64) -> Option<(u64, BdaEntry)> {
        let widest = self.widest();
        let mut found: Option<(u64, BdaEntry)> = None;
        for (&(base, _), entry) in self.by_base.range(..=(va, u64::MAX)).rev() {
            let offset = va - base;
            if offset < entry.size && found.is_none_or(|(b, most)| entry.size - offset > most.size - (va - b)) {
                found = Some((base, *entry));
            }
            if offset >= widest {
                break;
            }
        }
        found
    }

    fn below(&self, va: u64) -> Option<(u64, BdaEntry)> {
        self.by_base
            .range(..=(va, u64::MAX))
            .next_back()
            .map(|(&(base, _), &entry)| (base, entry))
    }

    fn above(&self, va: u64) -> Option<(u64, BdaEntry)> {
        self.by_base
            .range((std::ops::Bound::Excluded((va, u64::MAX)), std::ops::Bound::Unbounded))
            .next()
            .map(|(&(base, _), &entry)| (base, entry))
    }
}

/// Images and buffers drained for one `init_buf` submission, tagged with their tracker batch token.
pub struct DrainedInits {
    pub token: u64,
    pub images: Vec<VkImageEntry>,
    pub buffers: Vec<VkBufferEntry>,
}

enum DeferredInitRecord {
    Buffer {
        record: Arc<BufferRecord>,
        kind_override: Option<crate::diag::VaKind>,
    },
    Image(Arc<ImageRecord>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InitBatchState {
    Recording,
    Submitted { fence: FenceHandle, seq: u64 },
}

struct InitBatch<R> {
    token: u64,
    images: HashSet<ImageId>,
    buffers: HashSet<BufferId>,
    state: InitBatchState,
    deferred: Vec<R>,
}

struct InitTracker<R> {
    pending_images: Vec<ImageId>,
    pending_buffers: Vec<BufferId>,
    next_token: u64,
    batches: VecDeque<InitBatch<R>>,
}

impl<R> Default for InitTracker<R> {
    fn default() -> Self {
        Self {
            pending_images: Vec::new(),
            pending_buffers: Vec::new(),
            next_token: 0,
            batches: VecDeque::new(),
        }
    }
}

impl<R> InitTracker<R> {
    fn push_image(&mut self, id: ImageId) {
        self.pending_images.push(id);
    }

    fn push_buffer(&mut self, id: BufferId) {
        self.pending_buffers.push(id);
    }

    fn has_pending(&self) -> bool {
        !self.pending_images.is_empty() || !self.pending_buffers.is_empty()
    }

    fn has_work(&self) -> bool {
        self.has_pending() || !self.batches.is_empty()
    }

    fn has_deferred(&self) -> bool {
        self.batches.iter().any(|b| !b.deferred.is_empty())
    }

    fn reap_completed(&mut self, mut is_done: impl FnMut(FenceHandle, u64) -> bool) -> Vec<R> {
        let mut reaped = Vec::new();
        self.batches.retain_mut(|batch| {
            let done = match batch.state {
                InitBatchState::Recording => false,
                InitBatchState::Submitted { fence, seq } => is_done(fence, seq),
            };
            if done {
                reaped.append(&mut batch.deferred);
                false
            } else {
                true
            }
        });
        reaped
    }

    fn drain_for_recording<Img, Buf>(
        &mut self,
        mut resolve_img: impl FnMut(ImageId) -> Option<Img>,
        mut resolve_buf: impl FnMut(BufferId) -> Option<Buf>,
    ) -> Option<(u64, Vec<Img>, Vec<Buf>)> {
        let raw_imgs = std::mem::take(&mut self.pending_images);
        let raw_bufs = std::mem::take(&mut self.pending_buffers);
        let mut img_set = HashSet::new();
        let mut imgs = Vec::with_capacity(raw_imgs.len());
        for id in raw_imgs {
            if let Some(entry) = resolve_img(id)
                && img_set.insert(id)
            {
                imgs.push(entry);
            }
        }
        let mut buf_set = HashSet::new();
        let mut bufs = Vec::with_capacity(raw_bufs.len());
        for id in raw_bufs {
            if let Some(entry) = resolve_buf(id)
                && buf_set.insert(id)
            {
                bufs.push(entry);
            }
        }
        if imgs.is_empty() && bufs.is_empty() {
            return None;
        }
        self.next_token += 1;
        let token = self.next_token;
        self.batches.push_back(InitBatch {
            token,
            images: img_set,
            buffers: buf_set,
            state: InitBatchState::Recording,
            deferred: Vec::new(),
        });
        Some((token, imgs, bufs))
    }

    fn mark_submitted(&mut self, token: u64, fence: FenceHandle, seq: u64) {
        if let Some(batch) = self.batches.iter_mut().find(|b| b.token == token) {
            batch.state = InitBatchState::Submitted { fence, seq };
        }
    }

    /// Ends a batch the GPU never ran: what it was to initialise and is still live waits for the next one. Returns the records destroyed meanwhile.
    fn cancel_batch(&mut self, token: u64) -> Vec<R> {
        let Some(idx) = self.batches.iter().position(|b| b.token == token) else {
            return Vec::new();
        };
        let Some(batch) = self.batches.remove(idx) else {
            return Vec::new();
        };
        self.pending_images.extend(batch.images);
        self.pending_buffers.extend(batch.buffers);
        batch.deferred
    }

    fn defer_or_take_image(
        &mut self,
        id: ImageId,
        record: R,
        is_done: impl FnMut(FenceHandle, u64) -> bool,
    ) -> (Option<R>, Vec<R>) {
        let reaped = self.reap_completed(is_done);
        let prev_len = self.pending_images.len();
        self.pending_images.retain(|&x| x != id);
        if self.pending_images.len() != prev_len {
            return (Some(record), reaped);
        }
        for batch in &mut self.batches {
            if batch.images.remove(&id) {
                batch.deferred.push(record);
                return (None, reaped);
            }
        }
        (Some(record), reaped)
    }

    fn defer_or_take_buffer(
        &mut self,
        id: BufferId,
        record: R,
        is_done: impl FnMut(FenceHandle, u64) -> bool,
    ) -> (Option<R>, Vec<R>) {
        let reaped = self.reap_completed(is_done);
        let prev_len = self.pending_buffers.len();
        self.pending_buffers.retain(|&x| x != id);
        if self.pending_buffers.len() != prev_len {
            return (Some(record), reaped);
        }
        for batch in &mut self.batches {
            if batch.buffers.remove(&id) {
                batch.deferred.push(record);
                return (None, reaped);
            }
        }
        (Some(record), reaped)
    }

    fn drain_all_deferred(&mut self) -> Vec<R> {
        self.pending_images.clear();
        self.pending_buffers.clear();
        let mut out = Vec::new();
        for mut batch in self.batches.drain(..) {
            out.append(&mut batch.deferred);
        }
        out
    }
}

pub struct ResourceStore {
    device: Arc<VkDevice>,
    memory: Arc<MemoryManager>,
    buffers: HandleTable<Arc<BufferRecord>>,
    images: HandleTable<Arc<ImageRecord>>,
    bda_index: RwLock<BdaIndex>,
    /// Whether somebody waits for a buffer at an address where none is.
    watched: AtomicBool,
    /// Only for a plain final set.
    title_buffers: Option<title_buffers::TitleBuffers>,
    dummy_zero: Option<(vk::Buffer, AllocToken, u64)>,
    has_pending_inits: AtomicBool,
    has_init_work: AtomicBool,
    has_deferred_init_destroys: AtomicBool,
    init_tracker: Mutex<InitTracker<DeferredInitRecord>>,
    rt_buffer_pool: Mutex<RtBufferPool>,
    torn_down: AtomicBool,
    /// The buffer(s) that end with the store and not before (`resource/kept.rs`).
    kept: std::sync::OnceLock<(BufferId, Option<BufferId>, vk::Buffer)>,
}

impl Drop for ResourceStore {
    fn drop(&mut self) {
        self.device.wait_idle();
        self.destroy_vk_children();
    }
}

impl ResourceStore {
    // Idempotent (`torn_down` guards the plain handle, every table is drained); the device must be idle and alive, so it runs before vkDestroyDevice and from Drop.
    pub(crate) fn destroy_vk_children(&self) {
        let Some(_alive) = self.device.try_live_read() else {
            return;
        };
        if self.torn_down.swap(true, Ordering::AcqRel) {
            return;
        }
        let deferred = self
            .init_tracker
            .lock()
            .map(|mut t| t.drain_all_deferred())
            .unwrap_or_default();
        for rec in deferred {
            self.destroy_deferred_record(rec);
        }
        if let Ok(mut rt_pool) = self.rt_buffer_pool.lock() {
            for item in rt_pool.entries.drain(..) {
                unsafe {
                    self.device.raw.destroy_buffer(item.buffer, None);
                }
                self.memory.free(item.alloc);
            }
            rt_pool.total_bytes = 0;
        }
        if let Some((buffer, token, _)) = self.dummy_zero {
            unsafe {
                self.device.raw.destroy_buffer(buffer, None);
            }
            self.memory.free(token);
        }
        for record in self.images.drain_all() {
            self.retire_image_record(record);
        }
        for record in self.buffers.drain_all() {
            self.destroy_buffer_views(&record);
            unsafe {
                self.device.raw.destroy_buffer(record.entry.buffer, None);
            }
            if let Some(token) = record.entry.alloc {
                self.memory.free(token);
            }
        }
    }
}

#[cfg(test)]
mod alias_tests {
    use super::*;
    use ash::vk::Handle as _;

    fn entry(raw: u64, size: u64) -> BdaEntry {
        BdaEntry {
            buffer: vk::Buffer::from_raw(raw),
            size,
            mapped: None,
            pool: MemoryPool::AliasPool,
        }
    }

    #[test]
    fn two_aliases_at_one_base_keep_distinct_entries() {
        let mut bda = BdaIndex::default();
        let base = 0x10_0000;
        bda.insert(base, entry(1, 0x1_0000));
        bda.insert(base, entry(2, 0x4_0000));
        assert_eq!(bda.by_base.len(), 2);
        assert_eq!(bda.find(base + 0x2_0000), Some((base, entry(2, 0x4_0000))));
        assert!(bda.find(base).is_some());
        assert!(bda.remove(base, vk::Buffer::from_raw(2)));
        assert_eq!(bda.find(base + 0x100), Some((base, entry(1, 0x1_0000))));
        assert_eq!(bda.find(base + 0x2_0000), None);
        assert!(bda.remove(base, vk::Buffer::from_raw(1)));
        assert_eq!(bda.find(base), None);
        assert_eq!(bda.widest(), 0);
    }

    #[test]
    fn a_small_alias_above_does_not_hide_a_large_one_below() {
        let mut bda = BdaIndex::default();
        bda.insert(0x10_0000, entry(1, 0x10_0000));
        bda.insert(0x14_0000, entry(2, 0x1_0000));
        assert_eq!(bda.find(0x14_0100), Some((0x14_0000, entry(2, 0x1_0000))));
        assert_eq!(bda.find(0x16_0000), Some((0x10_0000, entry(1, 0x10_0000))));
        assert_eq!(bda.find(0x20_0000), None);
        bda.remove(0x14_0000, vk::Buffer::from_raw(2));
        assert_eq!(bda.find(0x14_0100), Some((0x10_0000, entry(1, 0x10_0000))));
    }

    #[test]
    fn removing_one_alias_keeps_the_other_and_the_widest_bound() {
        let mut bda = BdaIndex::default();
        bda.insert(0x1000, entry(7, 0x100));
        bda.insert(0x1000, entry(7, 0x200));
        assert_eq!(bda.by_base.len(), 1);
        assert_eq!(bda.widest(), 0x200);
        assert!(!bda.remove(0x1000, vk::Buffer::from_raw(8)));
        assert!(bda.remove(0x1000, vk::Buffer::from_raw(7)));
        assert!(bda.sizes.is_empty());
    }

    fn heap(memory_type: u32, size: u64) -> crate::memory::HeapEntry {
        crate::memory::HeapEntry {
            memory: vk::DeviceMemory::null(),
            size,
            kind: MemoryKind::Card,
            pool: MemoryPool::AliasPool,
            mapped: None,
            memory_type,
        }
    }

    fn req(size: u64, alignment: u64, memory_type_bits: u32) -> vk::MemoryRequirements {
        vk::MemoryRequirements { size, alignment, memory_type_bits }
    }

    #[test]
    fn placement_refuses_a_heap_of_another_memory_type() {
        let pool = heap(3, 1 << 20);
        assert!(store::placement_fits(&req(0x1_0000, 0x1_0000, 1 << 3), &pool, 0).is_ok());
        let refused = store::placement_fits(&req(0x1_0000, 0x1_0000, 0b0111), &pool, 0).unwrap_err();
        assert!(refused.contains("memoryTypeBits"), "{refused}");
        assert!(store::placement_fits(&req(0x1_0000, 0x1_0000, u32::MAX), &heap(32, 1 << 20), 0).is_err());
    }

    #[test]
    fn placement_refuses_misaligned_offsets_and_ranges_past_the_heap() {
        let pool = heap(0, 1 << 20);
        let r = req(0x1_0000, 0x1_0000, 1);
        assert!(store::placement_fits(&r, &pool, 0x1000).unwrap_err().contains("alignment"));
        assert!(store::placement_fits(&r, &pool, (1 << 20) - 0x1_0000).is_ok());
        assert!(store::placement_fits(&r, &pool, 1 << 20).unwrap_err().contains("past"));
        assert!(store::placement_fits(&r, &pool, u64::MAX - 0xffff).is_err());
    }

    #[test]
    fn neighbours_bracket_a_gap() {
        let mut bda = BdaIndex::default();
        bda.insert(0x1000, entry(1, 0x100));
        bda.insert(0x3000, entry(2, 0x100));
        assert_eq!(bda.find(0x2000), None);
        assert_eq!(bda.below(0x2000).map(|b| b.0), Some(0x1000));
        assert_eq!(bda.above(0x2000).map(|b| b.0), Some(0x3000));
        assert_eq!(bda.above(0x1000).map(|b| b.0), Some(0x3000));
    }

    const UNDEFINED: bool = true;
    const COMMON: bool = false;

    #[test]
    fn aliased_handover_from_undefined_leaves_vk_undefined_and_waits_on_all_writes() {
        let aliased = ImageUse { aliased: true, first: false };
        let (old, ss, sa) = barrier_source(
            aliased,
            UNDEFINED,
            false,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::NONE,
            vk::AccessFlags2::NONE,
        );
        assert_eq!(old, vk::ImageLayout::UNDEFINED);
        assert!(ss.contains(vk::PipelineStageFlags2::ALL_COMMANDS));
        assert!(sa.contains(vk::AccessFlags2::MEMORY_WRITE));
    }

    #[test]
    fn aliased_first_use_is_a_handover_whatever_the_title_layout() {
        let first = ImageUse { aliased: true, first: true };
        let (old, ss, _) = barrier_source(
            first,
            COMMON,
            false,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ,
        );
        assert_eq!(old, vk::ImageLayout::UNDEFINED);
        assert!(ss.contains(vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::ALL_COMMANDS));
    }

    #[test]
    fn aliased_image_in_use_keeps_its_layout_and_scope() {
        let held = ImageUse { aliased: true, first: false };
        let src = (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE);
        assert_eq!(
            barrier_source(held, COMMON, false, vk::ImageLayout::GENERAL, src.0, src.1),
            (vk::ImageLayout::GENERAL, src.0, src.1)
        );
    }

    #[test]
    fn committed_images_from_undefined_keep_general_even_when_discarded() {
        let plain = ImageUse::default();
        let src = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        assert_eq!(
            barrier_source(plain, UNDEFINED, false, vk::ImageLayout::GENERAL, src.0, src.1),
            (vk::ImageLayout::GENERAL, src.0, src.1)
        );
        assert_eq!(
            barrier_source(plain, UNDEFINED, true, vk::ImageLayout::GENERAL, src.0, src.1),
            (vk::ImageLayout::GENERAL, src.0, src.1)
        );
        let swapchain_first = ImageUse { aliased: false, first: true };
        assert_eq!(
            barrier_source(swapchain_first, COMMON, false, vk::ImageLayout::PRESENT_SRC_KHR, src.0, src.1),
            (vk::ImageLayout::UNDEFINED, src.0, src.1)
        );
    }

    #[test]
    fn first_use_is_taken_once_and_only_for_aliased_or_swapchain_images() {
        let entry = VkImageEntry {
            image: vk::Image::null(),
            alloc: None,
            desc: ResourceDesc::default(),
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            usage: vk::ImageUsageFlags::SAMPLED,
            mip_levels: 1,
            array_layers: 1,
            swapchain_owned: false,
            can_clear: true,
        };
        let pooled = ImageRecord::with_alias(entry, true);
        assert_eq!(pooled.take_use().0, ImageUse { aliased: true, first: true });
        assert_eq!(pooled.take_use().0, ImageUse { aliased: true, first: false });
        let committed = ImageRecord::new(entry);
        assert_eq!(committed.take_use().0, ImageUse::default());
    }

    #[test]
    fn rearm_makes_an_aliased_image_a_handover_again_and_ignores_committed_ones() {
        let entry = VkImageEntry {
            image: vk::Image::null(),
            alloc: None,
            desc: ResourceDesc::default(),
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            usage: vk::ImageUsageFlags::SAMPLED,
            mip_levels: 1,
            array_layers: 1,
            swapchain_owned: false,
            can_clear: true,
        };
        let pooled = ImageRecord::with_alias(entry, true);
        assert_eq!(pooled.take_use().0, ImageUse { aliased: true, first: true });
        assert_eq!(pooled.take_use().0, ImageUse { aliased: true, first: false });
        assert!(pooled.rearm().is_some());
        assert_eq!(pooled.take_use().0, ImageUse { aliased: true, first: true });
        assert_eq!(pooled.take_use().0, ImageUse { aliased: true, first: false });
        let committed = ImageRecord::new(entry);
        assert!(committed.rearm().is_none());
        assert_eq!(committed.take_use().0, ImageUse::default());
    }

    #[test]
    fn restored_first_use_is_taken_again_by_the_next_barrier() {
        let record = ImageRecord::placed(placed_entry(), BarrierLayout::UNDEFINED.0);
        let (first, Some(FirstUseTie::Claimed(claim))) = record.take_use() else {
            panic!("an unclaimed image's first barrier takes a claim");
        };
        assert_eq!(first, ImageUse { aliased: true, first: true });
        assert_eq!(record.take_use(), (ImageUse { aliased: true, first: false }, Some(FirstUseTie::Pending(claim.clone()))));
        record.restore_first_use(&claim);
        let (again, Some(FirstUseTie::Claimed(next))) = record.take_use() else {
            panic!("a restored first use is claimed again");
        };
        assert_eq!(again, ImageUse { aliased: true, first: true });
        assert_ne!(next, claim, "every claim has its own id");
        assert_eq!(record.take_use().0, ImageUse { aliased: true, first: false });
    }

    #[test]
    fn first_use_claims_move_between_unclaimed_pending_and_committed() {
        let record = ImageRecord::placed(placed_entry(), BarrierLayout::UNDEFINED.0);
        let Some(FirstUseTie::Claimed(a)) = record.take_use().1 else {
            panic!("first barrier claims");
        };
        assert_eq!(record.take_use().1, Some(FirstUseTie::Pending(a.clone())), "a second recording relies on the pending claim");
        assert!(!a.is_revoked() && !a.is_committed());
        record.restore_first_use(&a);
        assert!(a.is_revoked(), "a given-back claim revokes what relied on it");
        let Some(FirstUseTie::Claimed(c)) = record.take_use().1 else {
            panic!("a restored first use is claimed again");
        };
        record.restore_first_use(&a);
        record.commit_first_use(&a);
        assert!(a.is_revoked(), "a revoked claim stays revoked");
        assert_eq!(record.take_use().1, Some(FirstUseTie::Pending(c.clone())), "a stale claim neither restores nor commits a newer one");
        record.commit_first_use(&c);
        assert!(c.is_committed() && !c.is_revoked());
        assert_eq!(record.take_use(), (ImageUse { aliased: true, first: false }, None));
        record.restore_first_use(&c);
        assert!(c.is_committed(), "a committed claim is never given back");
        assert_eq!(record.take_use().1, None, "a committed first use is never given back");
        assert!(record.rearm().is_some());
        assert!(matches!(record.take_use(), (ImageUse { first: true, .. }, Some(FirstUseTie::Claimed(_)))));
        let committed = ImageRecord::placed(placed_entry(), BarrierLayout::COMMON.0);
        assert_eq!(committed.take_use(), (ImageUse { aliased: true, first: false }, None));
    }

    #[test]
    fn rearm_hands_out_a_fresh_claim_and_leaves_the_pending_one_to_settle_on_its_own() {
        let record = ImageRecord::placed(placed_entry(), BarrierLayout::UNDEFINED.0);
        let Some(FirstUseTie::Claimed(a)) = record.take_use().1 else {
            panic!("first barrier claims");
        };
        assert_eq!(record.take_use().1, Some(FirstUseTie::Pending(a.clone())));
        assert!(record.rearm().is_some());
        assert!(!a.is_revoked() && !a.is_committed(), "an aliasing barrier recorded later never revokes a pending claim");
        let Some(FirstUseTie::Claimed(c)) = record.take_use().1 else {
            panic!("the rearmed image's next barrier is a handover with its own claim");
        };
        assert_ne!(a, c);
        record.commit_first_use(&a);
        assert!(a.is_committed());
        assert_eq!(record.take_use().1, Some(FirstUseTie::Pending(c.clone())), "committing the replaced claim leaves the newer one pending");
        record.restore_first_use(&c);
        assert!(c.is_revoked() && a.is_committed());
        assert!(matches!(record.take_use(), (ImageUse { first: true, .. }, Some(FirstUseTie::Claimed(_)))));
    }

    #[test]
    fn restored_rearm_puts_back_the_prior_generation_unless_it_settled_or_was_replaced() {
        let committed = ImageRecord::placed(placed_entry(), BarrierLayout::COMMON.0);
        let prior = committed.rearm().expect("placed images are aliased");
        let Some(FirstUseTie::Claimed(c)) = committed.take_use().1 else {
            panic!("the rearmed image's next barrier claims");
        };
        committed.restore_first_use(&c);
        committed.restore_rearm(&prior);
        assert_eq!(committed.take_use(), (ImageUse { aliased: true, first: false }, None), "a discarded handover keeps the committed contents");

        let record = ImageRecord::placed(placed_entry(), BarrierLayout::UNDEFINED.0);
        let Some(FirstUseTie::Claimed(a)) = record.take_use().1 else {
            panic!("first barrier claims");
        };
        let prior = record.rearm().expect("placed images are aliased");
        record.restore_rearm(&prior);
        assert_eq!(record.take_use().1, Some(FirstUseTie::Pending(a.clone())), "a live prior claim is put back");

        let prior = record.rearm().expect("placed images are aliased");
        record.commit_first_use(&a);
        record.restore_rearm(&prior);
        assert_eq!(record.take_use().1, None, "a prior claim committed since then restores as committed");

        let revoked = ImageRecord::placed(placed_entry(), BarrierLayout::UNDEFINED.0);
        let Some(FirstUseTie::Claimed(r)) = revoked.take_use().1 else {
            panic!("first barrier claims");
        };
        let prior = revoked.rearm().expect("placed images are aliased");
        revoked.restore_first_use(&r);
        revoked.restore_rearm(&prior);
        assert!(matches!(revoked.take_use().1, Some(FirstUseTie::Claimed(_))), "a revoked prior claim leaves the first use unclaimed");

        let dependent = ImageRecord::placed(placed_entry(), BarrierLayout::COMMON.0);
        let prior = dependent.rearm().expect("placed images are aliased");
        let Some(FirstUseTie::Claimed(c)) = dependent.take_use().1 else {
            panic!("the rearmed image's next barrier claims");
        };
        assert_eq!(c.after_rearm(), Some(&prior));
        dependent.restore_rearm(&prior);
        assert!(prior.is_revoked() && c.is_revoked(), "discarding a rearm revokes the claim that relied on it");
        assert_eq!(
            dependent.take_use(),
            (ImageUse { aliased: true, first: false }, None),
            "after discarding the rearm, the next barrier keeps the committed generation"
        );

        let newer = ImageRecord::placed(placed_entry(), BarrierLayout::COMMON.0);
        let prior = newer.rearm().expect("placed images are aliased");
        let second = newer.rearm().expect("a second handover rearms independently");
        let Some(FirstUseTie::Claimed(n)) = newer.take_use().1 else {
            panic!("the rearmed image's next barrier claims");
        };
        assert_eq!(n.after_rearm(), Some(&second));
        newer.restore_rearm(&prior);
        assert!(!n.is_revoked());
        assert_eq!(newer.take_use().1, Some(FirstUseTie::Pending(n)), "an unrelated newer handover's claim is not clobbered");
    }

    #[test]
    fn two_discarded_alias_handovers_keep_the_committed_generation_in_either_order() {
        for c_first in [true, false] {
            let record = ImageRecord::placed(placed_entry(), BarrierLayout::UNDEFINED.0);
            let Some(FirstUseTie::Claimed(a)) = record.take_use().1 else {
                panic!("A's barrier claims");
            };
            record.commit_first_use(&a);
            let handover = || {
                let rearm = record.rearm().expect("placed images are aliased");
                let Some(FirstUseTie::Claimed(claim)) = record.take_use().1 else {
                    panic!("a rearmed image's next barrier claims");
                };
                (rearm, claim)
            };
            let c = handover();
            let d = handover();
            let discard = |(rearm, claim): &(FirstUseRearm, FirstUseClaim)| {
                record.restore_first_use(claim);
                record.restore_rearm(rearm);
            };
            let (first, second) = if c_first { (&c, &d) } else { (&d, &c) };
            discard(first);
            assert!(
                matches!(record.take_use(), (ImageUse { first: false, .. }, Some(FirstUseTie::Pending(_)))),
                "c_first={c_first}: the surviving handover's claim still decides the next barrier"
            );
            discard(second);
            assert_eq!(
                record.take_use(),
                (ImageUse { aliased: true, first: false }, None),
                "c_first={c_first}: neither handover ran, so A's committed contents stay"
            );
        }

        let record = ImageRecord::placed(placed_entry(), BarrierLayout::COMMON.0);
        let r1 = record.rearm().expect("placed images are aliased");
        let Some(FirstUseTie::Claimed(c1)) = record.take_use().1 else {
            panic!("a rearmed image's next barrier claims");
        };
        let r2 = record.rearm().expect("placed images are aliased");
        record.commit_rearm(&r1);
        record.commit_first_use(&c1);
        record.commit_rearm(&r2);
        assert!(
            matches!(record.take_use(), (ImageUse { first: true, .. }, Some(FirstUseTie::Claimed(_)))),
            "a submitted rearm after the last first use leaves the contents undefined"
        );

        let sup = ImageRecord::placed(placed_entry(), BarrierLayout::COMMON.0);
        let rc = sup.rearm().expect("placed images are aliased");
        let Some(FirstUseTie::Claimed(cc)) = sup.take_use().1 else {
            panic!("C's barrier claims");
        };
        let rd = sup.rearm().expect("placed images are aliased");
        sup.commit_rearm(&rd);
        let Some(FirstUseTie::Claimed(ce)) = sup.take_use().1 else {
            panic!("E claims from UNDEFINED after D's accepted handover despite C remaining pending");
        };
        sup.commit_first_use(&ce);
        sup.restore_first_use(&cc);
        sup.restore_rearm(&rc);
        assert!(cc.is_revoked(), "superseded C claim still settles cleanly");
        assert_eq!(
            sup.take_use(),
            (ImageUse { aliased: true, first: false }, None),
            "discarding superseded C does not disturb E's committed generation"
        );
    }

    fn placed_entry() -> VkImageEntry {
        VkImageEntry {
            image: vk::Image::null(),
            alloc: None,
            desc: ResourceDesc::default(),
            vk_format: vk::Format::D32_SFLOAT_S8_UINT,
            aspect: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            mip_levels: 1,
            array_layers: 1,
            swapchain_owned: false,
            can_clear: true,
        }
    }

    #[test]
    fn only_the_undefined_title_layout_leaves_a_placed_image_to_its_first_barrier() {
        assert!(!placed_in_layout(BarrierLayout::UNDEFINED.0));
        assert!(placed_in_layout(BarrierLayout::COMMON.0));
        assert!(placed_in_layout(BarrierLayout::DEPTH_STENCIL_WRITE.0));
    }

    #[test]
    fn placed_image_in_a_title_layout_is_never_cleared_and_keeps_its_contents_at_the_first_barrier() {
        let record = ImageRecord::placed(placed_entry(), BarrierLayout::DEPTH_STENCIL_WRITE.0);
        assert!(!record.entry.can_clear);
        let held = record.take_use().0;
        assert_eq!(held, ImageUse { aliased: true, first: false });
        let src = (vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE);
        assert_eq!(
            barrier_source(held, COMMON, false, vk::ImageLayout::GENERAL, src.0, src.1),
            (vk::ImageLayout::GENERAL, src.0, src.1)
        );
    }

    #[test]
    fn placed_image_in_a_title_layout_still_leaves_undefined_on_discard_activation_and_rearm() {
        let record = ImageRecord::placed(placed_entry(), BarrierLayout::COMMON.0);
        let src = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        let held = record.take_use().0;
        assert_eq!(barrier_source(held, COMMON, true, vk::ImageLayout::GENERAL, src.0, src.1).0, vk::ImageLayout::UNDEFINED);
        let (old, ss, sa) = barrier_source(held, UNDEFINED, false, vk::ImageLayout::GENERAL, src.0, src.1);
        assert_eq!(old, vk::ImageLayout::UNDEFINED);
        assert!(ss.contains(vk::PipelineStageFlags2::ALL_COMMANDS) && sa.contains(vk::AccessFlags2::MEMORY_WRITE));
        assert!(record.rearm().is_some());
        let rearmed = record.take_use().0;
        assert_eq!(rearmed, ImageUse { aliased: true, first: true });
        assert_eq!(barrier_source(rearmed, COMMON, false, vk::ImageLayout::GENERAL, src.0, src.1).0, vk::ImageLayout::UNDEFINED);
        assert_eq!(record.take_use().0, ImageUse { aliased: true, first: false });
    }

    #[test]
    fn placed_image_without_a_title_layout_is_a_handover_at_its_first_barrier() {
        let record = ImageRecord::placed(placed_entry(), BarrierLayout::UNDEFINED.0);
        assert!(!record.entry.can_clear);
        let first = record.take_use().0;
        assert_eq!(first, ImageUse { aliased: true, first: true });
        let src = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        assert_eq!(barrier_source(first, COMMON, false, vk::ImageLayout::GENERAL, src.0, src.1).0, vk::ImageLayout::UNDEFINED);
        assert_eq!(record.take_use().0, ImageUse { aliased: true, first: false });
    }

    #[test]
    fn pending_init_removed_on_destroy_and_inflight_init_defers_destroy() {
        let fence = FenceHandle::from_parts(7, 1);
        let img1 = ImageId::from_parts(1, 1);
        let img2 = ImageId::from_parts(2, 1);
        let img3 = ImageId::from_parts(3, 1);
        let buf1 = BufferId::from_parts(10, 1);
        let buf2 = BufferId::from_parts(11, 1);
        let buf3 = BufferId::from_parts(12, 1);
        let mut tracker: InitTracker<&'static str> = InitTracker::default();
        tracker.push_image(img1);
        tracker.push_buffer(buf1);
        assert!(tracker.has_pending());
        let (imm_img, reaped) = tracker.defer_or_take_image(img1, "img1", |_, _| false);
        assert_eq!(imm_img, Some("img1"));
        assert!(reaped.is_empty());
        let (imm_buf, reaped) = tracker.defer_or_take_buffer(buf1, "buf1", |_, _| false);
        assert_eq!(imm_buf, Some("buf1"));
        assert!(reaped.is_empty());
        assert!(!tracker.has_pending());
        assert!(tracker.drain_for_recording(|id| Some(id), |id| Some(id)).is_none());
        tracker.push_image(img2);
        tracker.push_buffer(buf2);
        let (token, imgs, bufs) = tracker
            .drain_for_recording(|id| Some(id), |id| Some(id))
            .expect("batch");
        assert_eq!(imgs, vec![img2]);
        assert_eq!(bufs, vec![buf2]);
        assert!(!tracker.has_pending());
        assert!(tracker.has_work());
        let (imm, reaped) = tracker.defer_or_take_image(img2, "img2_rec", |_, _| true);
        assert_eq!(imm, None);
        assert!(reaped.is_empty());
        assert!(tracker.has_deferred());
        tracker.mark_submitted(token, fence, 5);
        let (imm, reaped) = tracker.defer_or_take_buffer(buf2, "buf2_sub", |_, _| false);
        assert_eq!(imm, None);
        assert!(reaped.is_empty());
        assert!(tracker.reap_completed(|f, seq| f == fence && 4 >= seq).is_empty());
        let reaped = tracker.reap_completed(|f, seq| f == fence && 5 >= seq);
        assert_eq!(reaped, vec!["img2_rec", "buf2_sub"]);
        assert!(!tracker.has_work());
        assert!(!tracker.has_deferred());
        tracker.push_image(img3);
        tracker.push_buffer(buf3);
        let (cancel_tok, _, _) = tracker
            .drain_for_recording(|id| Some(id), |id| Some(id))
            .expect("cancel batch");
        let (imm, _) = tracker.defer_or_take_image(img3, "img3_cancel", |_, _| false);
        assert_eq!(imm, None);
        let cancelled = tracker.cancel_batch(cancel_tok);
        assert_eq!(cancelled, vec!["img3_cancel"]);
        let (_, imgs, bufs) = tracker
            .drain_for_recording(|id| Some(id), |id| Some(id))
            .expect("a refused batch's live resources are initialised by the next one");
        assert_eq!((imgs, bufs), (vec![], vec![buf3]), "the image destroyed meanwhile is not");
        let _ = tracker.cancel_batch(cancel_tok + 1);
        assert!(tracker.has_pending());
        let (imm_after_cancel, _) = tracker.defer_or_take_buffer(buf3, "buf3_after", |_, _| false);
        assert_eq!(imm_after_cancel, Some("buf3_after"), "nothing on the GPU holds it");
        assert!(!tracker.has_work());

        tracker.push_image(img1);
        let (refused, ..) = tracker.drain_for_recording(|id| Some(id), |id| Some(id)).expect("refused batch");
        assert!(tracker.cancel_batch(refused).is_empty());
        let (_, imgs, _) = tracker.drain_for_recording(|id| Some(id), |id| Some(id)).expect("retried batch");
        assert_eq!(imgs, vec![img1], "an image whose init was refused still leaves UNDEFINED before its first use");
    }
}

#[cfg(test)]
mod d24s8_format_tests {
    use super::*;

    const D24S8_DXGI: [u32; 8] = [44, 45, 46, 47, 118, 119, 120, 191];

    #[test]
    fn d24s8_supported_maps_every_d24_dxgi_format_to_d24() {
        for dxgi in D24S8_DXGI {
            assert!(is_d24s8_dxgi(DxgiFormat(dxgi)));
            for is_depth in [false, true] {
                assert_eq!(
                    dxgi_to_vk_format_with(DxgiFormat(dxgi), is_depth, true),
                    vk::Format::D24_UNORM_S8_UINT,
                    "dxgi {dxgi}"
                );
            }
        }
    }

    #[test]
    fn d24s8_unsupported_maps_every_d24_dxgi_format_to_d32s8() {
        for dxgi in D24S8_DXGI {
            for is_depth in [false, true] {
                assert_eq!(
                    dxgi_to_vk_format_with(DxgiFormat(dxgi), is_depth, false),
                    vk::Format::D32_SFLOAT_S8_UINT,
                    "dxgi {dxgi}"
                );
            }
        }
    }

    #[test]
    fn the_capability_leaves_other_depth_formats_alone() {
        for d24s8 in [true, false] {
            assert_eq!(dxgi_to_vk_format_with(DxgiFormat(40), true, d24s8), vk::Format::D32_SFLOAT);
            assert_eq!(dxgi_to_vk_format_with(DxgiFormat(55), true, d24s8), vk::Format::D16_UNORM);
            assert_eq!(dxgi_to_vk_format_with(DxgiFormat(20), true, d24s8), vk::Format::D32_SFLOAT_S8_UINT);
            assert_eq!(dxgi_to_vk_format_with(DxgiFormat(28), false, d24s8), vk::Format::R8G8B8A8_UNORM);
        }
        assert!(!is_d24s8_dxgi(DxgiFormat(20)));
    }

    #[test]
    fn published_flag_defaults_to_supported_and_feeds_dxgi_to_vk_format() {
        publish_d24s8_support(true);
        assert!(d24s8_supported());
        assert_eq!(dxgi_to_vk_format(DxgiFormat(45), true), vk::Format::D24_UNORM_S8_UINT);
    }

    #[test]
    fn fallback_backing_is_detected_only_for_d24_declared_images() {
        assert!(is_d24_fallback_backed(DxgiFormat(45), vk::Format::D32_SFLOAT_S8_UINT));
        assert!(!is_d24_fallback_backed(DxgiFormat(45), vk::Format::D24_UNORM_S8_UINT));
        assert!(!is_d24_fallback_backed(DxgiFormat(20), vk::Format::D32_SFLOAT_S8_UINT));
    }
}
