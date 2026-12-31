use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use ash::vk;
use ash::vk::Handle as _;
use vesuvite_gpu_abi::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE,
    BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL, BackendError, BackendResult, BufferId,
    BufferSrvDesc, BufferUavDesc, CbvDesc, ComponentMapping, DescHeapHandle, DescHeapInfo,
    DescHeapKind, DxgiFormat, ImageId, ImageSrvDesc, ImageUavDesc, MAX_SAMPLER_SLOTS,
    MAX_VIEW_SLOTS_PORTABLE, MemoryKind, MemoryPool, ResourceDesc,
    SampleDesc, SamplerDesc, StaticSamplerDesc,
};

use super::device::VkDevice;
use super::pipeline::{ObservedSamplerInfo, PipelineManager};
use super::resource::{ResourceStore, dxgi_to_vk_format, is_depth_dxgi, vk_format_aspect};

mod encode;
mod final_set;
mod geometry;
mod helpers;
mod layouts;
mod nulls;
mod object_interface;
mod parity;
mod raw;
mod records_layout;
mod setup;
mod static_sampler_sets;
mod writes;
#[cfg(test)]
mod encode_tests;
#[cfg(test)]
mod geometry_tests;
#[cfg(test)]
mod layout_tests;
#[cfg(test)]
mod nulls_tests;
#[cfg(test)]
mod tests;

pub(crate) use final_set::block as final_set_block;
pub(crate) use parity::note_unobserved_uses;
pub(crate) use records_layout::{BUFFERS as RECORDS_BUFFERS, device_refusal as records_refusal};

use helpers::*;
pub use helpers::{OffVec4, resolve_cbv_range, srv_component_mapping};
use nulls::NullSources;
use raw::{Set0Src, Set0Write};

#[derive(Clone, Copy, Debug)]
pub struct StaticSamplerSet {
    pub layout: vk::DescriptorSetLayout,
    pub set: vk::DescriptorSet,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CachedSampler {
    pub(crate) handle: vk::Sampler,
    pub(crate) observed: Option<ObservedSamplerInfo>,
}

#[derive(Clone, Debug)]
pub(crate) struct CachedStaticSamplerSet {
    pub(crate) set: StaticSamplerSet,
    pub(crate) observed: Option<Arc<[(u32, ObservedSamplerInfo)]>>,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct EffectiveImageViewInfo {
    pub(crate) vk_format: vk::Format,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) swizzle: vk::ComponentMapping,
    pub(crate) view_type: vk::ImageViewType,
    pub(crate) base_mip: u32,
    pub(crate) level_count: u32,
    pub(crate) base_layer: u32,
    pub(crate) layer_count: u32,
    pub(crate) min_lod: f32,
    pub(crate) is_storage: bool,
    pub(crate) requested_dxgi: Option<DxgiFormat>,
    pub(crate) requested_swizzle: Option<vk::ComponentMapping>,
    pub(crate) requested_srgb: bool,
    pub(crate) requested_mip_range: Option<(u32, u32)>,
}

fn component_mapping_eq(a: vk::ComponentMapping, b: vk::ComponentMapping) -> bool {
    a.r == b.r && a.g == b.g && a.b == b.b && a.a == b.a
}

impl PartialEq for EffectiveImageViewInfo {
    fn eq(&self, other: &Self) -> bool {
        self.vk_format == other.vk_format
            && self.aspect == other.aspect
            && component_mapping_eq(self.swizzle, other.swizzle)
            && self.view_type == other.view_type
            && self.base_mip == other.base_mip
            && self.level_count == other.level_count
            && self.base_layer == other.base_layer
            && self.layer_count == other.layer_count
            && self.min_lod == other.min_lod
            && self.is_storage == other.is_storage
            && self.requested_dxgi == other.requested_dxgi
            && match (self.requested_swizzle, other.requested_swizzle) {
                (Some(a), Some(b)) => component_mapping_eq(a, b),
                (None, None) => true,
                _ => false,
            }
            && self.requested_srgb == other.requested_srgb
            && self.requested_mip_range == other.requested_mip_range
    }
}

#[allow(dead_code)]
impl EffectiveImageViewInfo {
    pub(crate) fn with_requested(
        mut self,
        requested_dxgi: Option<DxgiFormat>,
        requested_swizzle: Option<vk::ComponentMapping>,
        requested_srgb: bool,
        requested_mip_range: Option<(u32, u32)>,
    ) -> Self {
        self.requested_dxgi = requested_dxgi;
        self.requested_swizzle = requested_swizzle;
        self.requested_srgb = requested_srgb;
        self.requested_mip_range = requested_mip_range;
        self
    }
}

#[allow(dead_code)]
pub(crate) const fn is_srgb_dxgi(fmt: DxgiFormat) -> bool {
    matches!(fmt.0, 29 | 72 | 75 | 78 | 91 | 93 | 99)
}

#[allow(dead_code)]
pub(crate) const fn is_srgb_vk_format(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::R8_SRGB
            | vk::Format::R8G8_SRGB
            | vk::Format::R8G8B8_SRGB
            | vk::Format::B8G8R8_SRGB
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A8B8G8R8_SRGB_PACK32
            | vk::Format::BC1_RGB_SRGB_BLOCK
            | vk::Format::BC1_RGBA_SRGB_BLOCK
            | vk::Format::BC2_SRGB_BLOCK
            | vk::Format::BC3_SRGB_BLOCK
            | vk::Format::BC7_SRGB_BLOCK
            | vk::Format::ETC2_R8G8B8_SRGB_BLOCK
            | vk::Format::ETC2_R8G8B8A1_SRGB_BLOCK
            | vk::Format::ETC2_R8G8B8A8_SRGB_BLOCK
            | vk::Format::ASTC_4X4_SRGB_BLOCK
            | vk::Format::ASTC_5X4_SRGB_BLOCK
            | vk::Format::ASTC_5X5_SRGB_BLOCK
            | vk::Format::ASTC_6X5_SRGB_BLOCK
            | vk::Format::ASTC_6X6_SRGB_BLOCK
            | vk::Format::ASTC_8X5_SRGB_BLOCK
            | vk::Format::ASTC_8X6_SRGB_BLOCK
            | vk::Format::ASTC_8X8_SRGB_BLOCK
            | vk::Format::ASTC_10X5_SRGB_BLOCK
            | vk::Format::ASTC_10X6_SRGB_BLOCK
            | vk::Format::ASTC_10X8_SRGB_BLOCK
            | vk::Format::ASTC_10X10_SRGB_BLOCK
            | vk::Format::ASTC_12X10_SRGB_BLOCK
            | vk::Format::ASTC_12X12_SRGB_BLOCK
    )
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Set0Bind {
    #[default]
    Unbound,
    Set(vk::DescriptorSet),
    /// The final set 0, of the records interface.
    Final,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SamplerSetBind {
    Set(vk::DescriptorSet),
    Embedded,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DescBufferBinding {
    pub address: vk::DeviceAddress,
    pub usage: vk::BufferUsageFlags,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct SamplerKey {
    filter: u32,
    address_u: u32,
    address_v: u32,
    address_w: u32,
    mip_lod_bias: u32,
    max_anisotropy: u32,
    comparison_func: u32,
    border_color: [u32; 4],
    min_lod: u32,
    max_lod: u32,
}

impl SamplerKey {
    fn from_desc(desc: &SamplerDesc) -> Self {
        let canon = |f: f32| if f == 0.0 { 0u32 } else { f.to_bits() };
        Self {
            filter: desc.filter,
            address_u: desc.address_u,
            address_v: desc.address_v,
            address_w: desc.address_w,
            mip_lod_bias: canon(desc.mip_lod_bias),
            max_anisotropy: desc.max_anisotropy,
            comparison_func: desc.comparison_func,
            border_color: [
                canon(desc.border_color[0]),
                canon(desc.border_color[1]),
                canon(desc.border_color[2]),
                canon(desc.border_color[3]),
            ],
            min_lod: canon(desc.min_lod),
            max_lod: canon(desc.max_lod),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct SlotMask(u8);

impl SlotMask {
    const EMPTY: Self = Self(0);
    const SAMPLED_IMAGE: Self = Self(1 << 0);
    const STORAGE_IMAGE: Self = Self(1 << 1);
    const STORAGE_BUFFER: Self = Self(1 << 2);
    const UNIFORM_TEXEL: Self = Self(1 << 3);
    const STORAGE_TEXEL: Self = Self(1 << 4);
    const TLAS: Self = Self(1 << 5);
    const SAMPLER: Self = Self(1 << 6);
    const SEEDED: Self = Self(1 << 7);

    const fn is_empty(self) -> bool {
        self.0 == 0
    }

    const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    // The tracked view bit of a set0 binding; samplers carry no null state.
    const fn of_view_binding(binding: u32) -> Self {
        match binding {
            BIND_SAMPLED_IMAGE => Self::SAMPLED_IMAGE,
            BIND_STORAGE_IMAGE => Self::STORAGE_IMAGE,
            BIND_STORAGE_BUFFER => Self::STORAGE_BUFFER,
            BIND_UNIFORM_TEXEL => Self::UNIFORM_TEXEL,
            BIND_STORAGE_TEXEL => Self::STORAGE_TEXEL,
            BIND_TLAS => Self::TLAS,
            _ => Self::EMPTY,
        }
    }
}

impl std::ops::BitOr for SlotMask {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for SlotMask {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

struct SlotMasks(Box<[AtomicU8]>);

impl SlotMasks {
    fn new(len: usize) -> Self {
        let slots: Vec<AtomicU8> = (0..len)
            .map(|_| AtomicU8::new(SlotMask::EMPTY.0))
            .collect();
        Self(slots.into_boxed_slice())
    }

    #[inline]
    fn load(&self, index: usize) -> SlotMask {
        self.0
            .get(index)
            .map_or(SlotMask::EMPTY, |cell| SlotMask(cell.load(Ordering::Acquire)))
    }

    #[inline]
    fn store(&self, index: usize, mask: SlotMask) {
        if let Some(cell) = self.0.get(index) {
            cell.store(mask.0, Ordering::Release);
        }
    }
}

const NULL_BUFFER_SIZE: u64 = 256;
const SET0_BINDING_COUNT: usize = geometry::SET0_BINDINGS;

struct NullResources {
    buffer_id: BufferId,
    buffer: vk::Buffer,
    buffer_va: u64,
    buffer_view: vk::BufferView,
    image_id: ImageId,
    image_view: vk::ImageView,
}

pub struct DescriptorManager {
    device: Arc<VkDevice>,
    resources: Arc<ResourceStore>,
    null_res: NullSources,
    compile_only: bool,
    host_frames: u32,
    empty_set_layout: vk::DescriptorSetLayout,
    view_slots: u32,
    tlas_slots: u32,
    sampler_slots: u32,
    samplers: RwLock<HashMap<SamplerKey, CachedSampler>>,
    static_sampler_sets: RwLock<HashMap<(u32, bool, Vec<(u32, SamplerKey)>), CachedStaticSamplerSet>>,
    static_sampler_pools: Mutex<Vec<vk::DescriptorPool>>,
    next_heap_id: AtomicU32,
    tlas_by_va: RwLock<HashMap<u64, (vk::AccelerationStructureKHR, u64)>>,
    torn_down: AtomicBool,
    final_set: OnceLock<final_set::FinalSet>,
    records: records_layout::RecordsLayouts,
}

impl DescriptorManager {
    /// Whether shaders of the slot lists are translated for heap tables behind the descriptors; a part of every shader cache's name.
    pub fn keeps_heap_tables(&self) -> bool {
        self.uses_descriptor_buffer()
    }

    pub fn uses_descriptor_buffer(&self) -> bool {
        self.device.uses_descriptor_buffer()
    }

    /// Built only to create pipelines: it never gets a final set.
    pub fn is_compile_only(&self) -> bool {
        self.compile_only
    }

    fn tlas_lookup(&self, va: u64) -> Option<(vk::AccelerationStructureKHR, u64)> {
        self.tlas_by_va.read().unwrap().get(&va).copied()
    }

    pub(crate) fn live_va_hit(&self, va: u64) -> Option<crate::diag::LiveHit> {
        if let Some(hit) = self.final_set.get().and_then(|set| set.live_hit(va)) {
            return Some(hit);
        }
        let map = self.tlas_by_va.try_read().ok()?;
        map.iter().find_map(|(&gpu_va, &(accel, addr))| {
            let base = if gpu_va == va {
                gpu_va
            } else if addr != 0 && addr == va {
                addr
            } else {
                return None;
            };
            Some(crate::diag::LiveHit {
                kind: crate::diag::VaKind::Tlas,
                handle: accel.as_raw(),
                base,
                size: 1,
                label: "tlas",
            })
        })
    }
}

impl DescriptorManager {
    // Idempotent; the device must be idle and not yet destroyed, so it runs before vkDestroyDevice (VUID-vkDestroyDevice-device-05137) and from Drop.
    pub(crate) fn destroy_vk_children(&self) {
        let Some(_alive) = self.device.try_live_read() else {
            return;
        };
        if self.torn_down.swap(true, Ordering::AcqRel) {
            return;
        }
        let raw = &self.device.raw;
        let sets = std::mem::take(&mut *self.static_sampler_sets.write().unwrap_or_else(|e| e.into_inner()));
        let pools = std::mem::take(&mut *self.static_sampler_pools.lock().unwrap_or_else(|e| e.into_inner()));
        let samplers = std::mem::take(&mut *self.samplers.write().unwrap_or_else(|e| e.into_inner()));
        unsafe {
            self.records.destroy(raw);
            for ss in sets.into_values() {
                raw.destroy_descriptor_set_layout(ss.set.layout, None);
            }
            for pool in pools {
                raw.destroy_descriptor_pool(pool, None);
            }
            for sampler in samplers.into_values() {
                raw.destroy_sampler(sampler.handle, None);
            }
            raw.destroy_descriptor_set_layout(self.empty_set_layout, None);
            if let Some(set) = self.final_set.get() {
                set.destroy(&self.device);
            }
        }
        self.null_res.destroy(&self.resources);
    }

    #[cfg(test)]
    pub(crate) fn is_torn_down(&self) -> bool {
        self.torn_down.load(Ordering::Acquire)
    }
}

impl Drop for DescriptorManager {
    fn drop(&mut self) {
        if self.torn_down.load(Ordering::Acquire) {
            return;
        }
        self.device.wait_idle();
        self.destroy_vk_children();
    }
}
