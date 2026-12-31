use crate::driver_floats::DriverFloats;
use crate::format::{DxgiFormat, SampleDesc};
use crate::handles::{BufferId, ImageId};

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ResourceDesc {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: DxgiFormat,
    pub sample_desc: SampleDesc,
    pub layout: u32,
    pub flags: u32,
}
const _: () = assert!(size_of::<ResourceDesc>() == 56);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct HeapProperties {
    pub heap_type: u32,
    pub cpu_page_property: u32,
    pub memory_pool_preference: u32,
    pub creation_node_mask: u32,
    pub visible_node_mask: u32,
}
const _: () = assert!(size_of::<HeapProperties>() == 20);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct HeapDesc {
    pub size_in_bytes: u64,
    pub properties: HeapProperties,
    pub alignment: u64,
    pub flags: u32,
}
const _: () = assert!(size_of::<HeapDesc>() == 48);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Viewport {
    pub top_left_x: f32,
    pub top_left_y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}
const _: () = assert!(size_of::<Viewport>() == 24);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}
const _: () = assert!(size_of::<Rect>() == 16);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Box3d {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}
const _: () = assert!(size_of::<Box3d>() == 24);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct SubresourceFootprint {
    pub format: DxgiFormat,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}
const _: () = assert!(size_of::<SubresourceFootprint>() == 20);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct PlacedSubresourceFootprint {
    pub offset: u64,
    pub footprint: SubresourceFootprint,
}
const _: () = assert!(size_of::<PlacedSubresourceFootprint>() == 32);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TextureCopyLocation {
    SubresourceIndex {
        image: ImageId,
        subresource: u32,
    },
    PlacedFootprint {
        buffer: BufferId,
        footprint: PlacedSubresourceFootprint,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TextureCopyRegion {
    pub dst: TextureCopyLocation,
    pub dst_xyz: [u32; 3],
    pub src: TextureCopyLocation,
    pub src_box: Option<Box3d>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ClearValue {
    Color {
        format: DxgiFormat,
        rgba: [f32; 4],
    },
    DepthStencil {
        format: DxgiFormat,
        depth: f32,
        stencil: u8,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(usize)]
pub enum MemoryPool {
    Streamed = 0,
    Textures = 1,
    Copies = 2,
    FedHeap = 3,
    Geometry = 4,
    RayTracing = 5,
    Bind = 6,
    FrameGen = 7,
    Sharpen = 8,
    Upload = 9,
    ReadBack = 10,
    Diagnostics = 11,
    AliasPool = 12,
    /// The table shaders look raw title addresses up in.
    Directory = 13,
    /// The set of final view slots (`vesuvite-gpu` `descriptor`).
    Set0 = 14,
}

impl MemoryPool {
    pub const COUNT: usize = 15;
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum MemoryKind {
    Card = 0,
    Upload = 1,
    ReadBack = 2,
    Shared = 3,
    CardMapped = 4,
    /// Host-visible device-local ReBAR upload memory; falls back to `Upload` when unavailable or < 1 GiB.
    UploadCard = 5,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(usize)]
pub enum QueueKind {
    Graphics = 0,
    Compute = 1,
    Copy = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum QueryKind {
    Occlusion,
    BinaryOcclusion,
    Timestamp,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DescHeapKind {
    View,
    Sampler,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DescHeapInfo {
    pub gpu_base: u64,
    pub descriptor_stride: u32,
    pub count: u32,
    pub kind: DescHeapKind,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct VideoMemoryInfo {
    pub local_budget: u64,
    pub local_usage: u64,
    /// All the card's own memory, whatever is free of it.
    pub local_avail_res: u64,
    pub local_cur_res: u64,
    pub non_local_budget: u64,
    pub non_local_usage: u64,
    pub non_local_avail_res: u64,
    pub non_local_cur_res: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ShaderTarget {
    #[default]
    Dxil,
    Spirv,
}

#[derive(Clone, Copy, Debug)]
pub struct DeviceCapabilities {
    pub shader_target: ShaderTarget,
    pub mesh_shaders: bool,
    pub depth_bounds: bool,
    pub raytracing_tier: u32,
    /// Enabled `rayTracingPositionFetch` (`VK_KHR_ray_tracing_position_fetch`).
    pub rt_position_fetch: bool,
    pub tiled_resources_tier: u32,
    pub conservative_raster_tier: u32,
    pub dual_src_attachments: u32,
    pub eds3_depth_clip: bool,
    pub eds3_polygon_mode: bool,
    pub graphics_pipeline_library: bool,
    pub relaxed_format_casting: bool,
    pub byte_offset_views: bool,
    pub max_wave_size: u32,
    pub view_heap_limit: u32,
    pub is_amd: bool,
    pub is_nvidia: bool,
    pub is_lavapipe: bool,
    pub timestamp_period_ns: f32,
    pub supports_descriptor_buffer: bool,
    pub supports_hdr10: bool,
    pub supports_dlss: bool,
    pub supports_dlss_fg: bool,
    pub supports_low_latency: bool,
    pub max_compute_work_group_count: [u32; 3],
    pub separate_depth_stencil_layouts: bool,
    pub shader_maximal_reconvergence: bool,
    pub shader_quad_control: bool,
    pub storage_image_read_without_format: bool,
    pub storage_image_write_without_format: bool,
    /// Enabled `shaderStorageImageExtendedFormats`.
    pub storage_image_extended_formats: bool,
    pub shader_float64: bool,
    /// Enabled `fragmentShaderBarycentric` (`VK_KHR_fragment_shader_barycentric`).
    pub fragment_shader_barycentric: bool,
    pub compute_derivative_group_quads: bool,
    pub compute_derivative_group_linear: bool,
    /// Enabled Vulkan 1.2 `shaderFloat16`.
    pub shader_float16: bool,
    /// Enabled Vulkan 1.2 `shaderInt8`.
    pub shader_int8: bool,
    /// f32 denorm flush-to-zero and RTE are both selectable independently of the other widths.
    pub ftz32: bool,
    /// f32 denorm preserve is selectable independently of the other widths.
    pub preserve32: bool,
    /// f16 denorm preserve, RTE and signed-zero/inf/NaN preserve are all supported and selectable independently of f32.
    pub float16_controls: bool,
    /// Raw `VkShaderFloatControlsIndependence` for denorm behavior (0 = 32-bit only, 1 = all, 2 = none).
    pub denorm_behavior_independence: u8,
    /// Raw `VkShaderFloatControlsIndependence` for rounding modes.
    pub rounding_mode_independence: u8,
    /// `HwStage` bits (`SubgroupPinStages`) that can be pinned to a 32-wide subgroup.
    pub pin32_stages: u32,
    /// `HwStage` bits (`SubgroupPinStages`) that can be pinned to a 64-wide subgroup.
    pub pin64_stages: u32,
    /// Enabled Vulkan 1.3 `computeFullSubgroups`: compute pipelines honour `REQUIRE_FULL_SUBGROUPS`.
    pub compute_full_subgroups: bool,
    /// `VkPhysicalDeviceLimits::maxComputeSharedMemorySize`; 0 when unknown.
    pub max_compute_shared_memory_size: u32,
    /// `VkPhysicalDeviceLimits::maxComputeWorkGroupSize`; 0 when unknown.
    pub max_compute_work_group_size: [u32; 3],
    /// `VkPhysicalDeviceLimits::maxComputeWorkGroupInvocations`; 0 when unknown.
    pub max_compute_work_group_invocations: u32,
    /// Mesh pipelines honour `REQUIRE_FULL_SUBGROUPS` (`computeFullSubgroups` + `MESH_EXT` in `requiredSubgroupSizeStages`).
    pub mesh_full_subgroups: bool,
    /// `VkPhysicalDeviceMeshShaderPropertiesEXT::maxMeshSharedMemorySize`; 0 when unknown.
    pub max_mesh_shared_memory_size: u32,
    /// `VkPhysicalDeviceMeshShaderPropertiesEXT::maxMeshWorkGroupSize`; 0 when unknown.
    pub max_mesh_work_group_size: [u32; 3],
    /// `VkPhysicalDeviceMeshShaderPropertiesEXT::maxMeshWorkGroupInvocations`; 0 when unknown.
    pub max_mesh_work_group_invocations: u32,
    /// Enabled `VkPhysicalDeviceRobustness2FeaturesEXT::nullDescriptor`.
    pub null_descriptor: bool,
    /// Per-pipeline `VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2` on storage buffers is admitted (independent of device-wide robust access).
    pub pipeline_robustness_ssbo2: bool,
    /// Enabled `VK_KHR_shader_subgroup_uniform_control_flow`; false while the device never enables it.
    pub subgroup_uniform_cf: bool,
    /// Enabled `VK_KHR_maintenance8`.
    pub has_maintenance8: bool,
    /// Enabled Vulkan 1.3 core `shaderZeroInitializeWorkgroupMemory`.
    pub zero_init_workgroup_memory: bool,
    /// Fail-closed RADV ACO RDNA2+ (`gfx10.3+`, Mesa >= 26.3, `!RADV_DEBUG=llvm`) host ISA identity.
    pub host_isa_rdna2_aco: bool,
    /// Float controls independence is `32_BIT_ONLY` with matching f16/f64 preserve+RTE support.
    pub float_controls_32_only: bool,
    /// What the driver's own compiler was seen to do on this device at start.
    pub driver_floats: DriverFloats,
    pub vendor_id: u32,
    /// Raw `VkDriverId`; 0 when unknown.
    pub driver_id: u32,
    pub driver_version: u32,
    pub device_uuid: [u8; 16],
    pub pipeline_cache_uuid: [u8; 16],
}

impl Default for DeviceCapabilities {
    fn default() -> Self {
        Self {
            shader_target: ShaderTarget::Dxil,
            mesh_shaders: false,
            depth_bounds: false,
            raytracing_tier: 0,
            rt_position_fetch: false,
            tiled_resources_tier: 0,
            conservative_raster_tier: 0,
            dual_src_attachments: 0,
            eds3_depth_clip: false,
            eds3_polygon_mode: false,
            graphics_pipeline_library: false,
            relaxed_format_casting: false,
            byte_offset_views: false,
            max_wave_size: 0,
            view_heap_limit: 0,
            is_amd: false,
            is_nvidia: false,
            is_lavapipe: false,
            timestamp_period_ns: 0.0,
            supports_descriptor_buffer: false,
            supports_hdr10: false,
            supports_dlss: false,
            supports_dlss_fg: false,
            supports_low_latency: false,
            max_compute_work_group_count: [65535, 65535, 65535],
            separate_depth_stencil_layouts: false,
            shader_maximal_reconvergence: false,
            shader_quad_control: false,
            storage_image_read_without_format: false,
            storage_image_write_without_format: false,
            storage_image_extended_formats: false,
            shader_float64: false,
            fragment_shader_barycentric: false,
            compute_derivative_group_quads: false,
            compute_derivative_group_linear: false,
            shader_float16: false,
            shader_int8: false,
            ftz32: false,
            preserve32: false,
            float16_controls: false,
            denorm_behavior_independence: 0,
            rounding_mode_independence: 0,
            pin32_stages: 0,
            pin64_stages: 0,
            compute_full_subgroups: false,
            max_compute_shared_memory_size: 0,
            max_compute_work_group_size: [0; 3],
            max_compute_work_group_invocations: 0,
            mesh_full_subgroups: false,
            max_mesh_shared_memory_size: 0,
            max_mesh_work_group_size: [0; 3],
            max_mesh_work_group_invocations: 0,
            null_descriptor: false,
            pipeline_robustness_ssbo2: false,
            subgroup_uniform_cf: false,
            has_maintenance8: false,
            zero_init_workgroup_memory: false,
            host_isa_rdna2_aco: false,
            float_controls_32_only: false,
            driver_floats: DriverFloats::NONE,
            vendor_id: 0,
            driver_id: 0,
            driver_version: 0,
            device_uuid: [0; 16],
            pipeline_cache_uuid: [0; 16],
        }
    }
}

/// D3D12 conservative rasterization tier from VK_EXT_conservative_rasterization properties; 0 when the extension is absent.
pub fn conservative_raster_tier(
    overestimate_size: f32,
    degenerate_triangles_rasterized: bool,
    fully_covered_input: bool,
) -> u32 {
    const TIER2_UNCERTAINTY: f32 = 1.0 / 256.0;
    const TIER1_UNCERTAINTY: f32 = 0.5;
    if overestimate_size > TIER1_UNCERTAINTY {
        0
    } else if overestimate_size > TIER2_UNCERTAINTY || !degenerate_triangles_rasterized {
        1
    } else if fully_covered_input {
        3
    } else {
        2
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct StreamedAllocInfo {
    pub bytes: u64,
    pub how: u32,
    pub saved: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct StreamedStats {
    pub heaps_bytes: u64,
    pub taken_bytes: u64,
    pub block_count: u64,
    pub pooled_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct VertexBufferView {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub stride_in_bytes: u32,
}
const _: () = assert!(size_of::<VertexBufferView>() == 16);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct IndexBufferView {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub format: DxgiFormat,
}
const _: () = assert!(size_of::<IndexBufferView>() == 16);

/// Decoded FSSM dynamic-heap and dynamic-table access summary; defaults fail-closed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DynamicHeapAccess {
    pub known: bool,
    pub uav_any: bool,
    pub uav_image: bool,
    pub read_buffer: bool,
    pub read_image: bool,
    pub dynamic_table_mask: u64,
    pub dynamic_table_read: bool,
    pub dynamic_table_uav: bool,
}

impl DynamicHeapAccess {
    pub const BIT_KNOWN: u32 = 1 << 0;
    pub const BIT_UAV_ANY: u32 = 1 << 1;
    pub const BIT_UAV_IMAGE: u32 = 1 << 2;
    pub const BIT_READ_BUFFER: u32 = 1 << 3;
    pub const BIT_READ_IMAGE: u32 = 1 << 4;
    pub const BIT_DYNAMIC_TABLE_UAV: u32 = 1 << 5;
    pub const BIT_DYNAMIC_TABLE_READ: u32 = 1 << 6;

    pub const FAIL_CLOSED: Self = Self {
        known: false,
        uav_any: true,
        uav_image: true,
        read_buffer: true,
        read_image: true,
        dynamic_table_mask: u64::MAX,
        dynamic_table_read: true,
        dynamic_table_uav: true,
    };

    pub const NONE: Self = Self {
        known: true,
        uav_any: false,
        uav_image: false,
        read_buffer: false,
        read_image: false,
        dynamic_table_mask: 0,
        dynamic_table_read: false,
        dynamic_table_uav: false,
    };

    pub const fn to_flags(self) -> u32 {
        let mut bits = 0u32;
        if self.known {
            bits |= Self::BIT_KNOWN;
        }
        if self.uav_any {
            bits |= Self::BIT_UAV_ANY;
        }
        if self.uav_image {
            bits |= Self::BIT_UAV_IMAGE;
        }
        if self.read_buffer {
            bits |= Self::BIT_READ_BUFFER;
        }
        if self.read_image {
            bits |= Self::BIT_READ_IMAGE;
        }
        if self.dynamic_table_uav {
            bits |= Self::BIT_DYNAMIC_TABLE_UAV;
        }
        if self.dynamic_table_read {
            bits |= Self::BIT_DYNAMIC_TABLE_READ;
        }
        bits
    }

    pub const fn from_parts(flags: u32, dynamic_table_mask: u64) -> Self {
        if (flags & Self::BIT_KNOWN) == 0 {
            return Self::FAIL_CLOSED;
        }
        Self {
            known: true,
            uav_any: (flags & Self::BIT_UAV_ANY) != 0,
            uav_image: (flags & Self::BIT_UAV_IMAGE) != 0,
            read_buffer: (flags & Self::BIT_READ_BUFFER) != 0,
            read_image: (flags & Self::BIT_READ_IMAGE) != 0,
            dynamic_table_mask,
            dynamic_table_read: (flags & Self::BIT_DYNAMIC_TABLE_READ) != 0,
            dynamic_table_uav: (flags & Self::BIT_DYNAMIC_TABLE_UAV) != 0,
        }
    }

    pub const fn reads_heap_buffers(self) -> bool {
        !self.known || self.read_buffer || self.uav_any
    }

    pub const fn writes_heap_buffers(self) -> bool {
        !self.known || self.uav_any
    }

    pub const fn reads_heap_images(self) -> bool {
        !self.known || self.read_image || self.uav_image || self.uav_any
    }

    pub const fn writes_heap_images(self) -> bool {
        !self.known || self.uav_image
    }

    pub const fn table_is_dynamic(self, param: u8) -> bool {
        !self.known || param >= 64 || (self.dynamic_table_mask & (1u64 << param)) != 0
    }
}

impl Default for DynamicHeapAccess {
    fn default() -> Self {
        Self::FAIL_CLOSED
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_capabilities_default_workgroup_count() {
        let caps = DeviceCapabilities::default();
        assert_eq!(caps.max_compute_work_group_count, [65535, 65535, 65535]);
        assert_eq!(caps.shader_target, ShaderTarget::Dxil);
        assert_eq!(MemoryKind::UploadCard as u8, 5);
        assert_eq!(caps.conservative_raster_tier, 0);
        assert!(!caps.rt_position_fetch);
        assert_eq!(caps.dual_src_attachments, 0);
        assert!(!caps.separate_depth_stencil_layouts);
        assert!(!caps.shader_maximal_reconvergence);
        assert!(!caps.shader_quad_control);
        assert!(!caps.storage_image_read_without_format);
        assert!(!caps.storage_image_write_without_format);
        assert!(!caps.storage_image_extended_formats);
        assert!(!caps.shader_float64);
        assert!(!caps.compute_derivative_group_quads);
        assert!(!caps.compute_derivative_group_linear);
        assert!(!caps.shader_float16 && !caps.shader_int8);
        assert!(!caps.ftz32 && !caps.preserve32 && !caps.float16_controls);
        assert_eq!((caps.pin32_stages, caps.pin64_stages), (0, 0));
        assert_eq!((caps.compute_full_subgroups, caps.max_compute_shared_memory_size), (false, 0));
        assert_eq!((caps.max_compute_work_group_size, caps.max_compute_work_group_invocations), ([0; 3], 0));
        assert_eq!(
            (caps.mesh_full_subgroups, caps.max_mesh_shared_memory_size, caps.max_mesh_work_group_size, caps.max_mesh_work_group_invocations),
            (false, 0, [0; 3], 0)
        );
        assert!(!caps.null_descriptor && !caps.subgroup_uniform_cf);
        assert!(!caps.pipeline_robustness_ssbo2);
        assert!(!caps.has_maintenance8 && !caps.zero_init_workgroup_memory);
        assert!(!caps.host_isa_rdna2_aco && !caps.float_controls_32_only);
        assert_eq!((caps.vendor_id, caps.driver_id, caps.driver_version), (0, 0, 0));
        assert_eq!((caps.device_uuid, caps.pipeline_cache_uuid), ([0; 16], [0; 16]));
    }

    #[test]
    fn conservative_raster_tier_follows_vulkan_properties() {
        assert_eq!(conservative_raster_tier(1.0 / 512.0, true, true), 3);
        assert_eq!(conservative_raster_tier(1.0 / 512.0, true, false), 2);
        assert_eq!(conservative_raster_tier(1.0 / 512.0, false, true), 1);
        assert_eq!(conservative_raster_tier(0.25, true, true), 1);
        assert_eq!(conservative_raster_tier(0.75, true, true), 0);
    }

    #[test]
    fn dynamic_heap_access_defaults_fail_closed_and_round_trips() {
        let def = DynamicHeapAccess::default();
        assert_eq!(def, DynamicHeapAccess::FAIL_CLOSED);
        assert!(!def.known);
        assert!(def.reads_heap_buffers());
        assert!(def.writes_heap_buffers());
        assert!(def.reads_heap_images());
        assert!(def.writes_heap_images());
        assert!(def.table_is_dynamic(0));
        assert_eq!(DynamicHeapAccess::from_parts(0, 0), DynamicHeapAccess::FAIL_CLOSED);

        let none = DynamicHeapAccess::NONE;
        assert!(none.known);
        assert!(!none.reads_heap_buffers());
        assert!(!none.writes_heap_buffers());
        assert!(!none.reads_heap_images());
        assert!(!none.writes_heap_images());
        assert!(!none.table_is_dynamic(0));
        assert!(none.table_is_dynamic(64));

        let custom = DynamicHeapAccess {
            known: true,
            uav_any: false,
            uav_image: false,
            read_buffer: true,
            read_image: false,
            dynamic_table_mask: (1u64 << 3) | (1u64 << 42),
            dynamic_table_read: true,
            dynamic_table_uav: false,
        };
        let rt = DynamicHeapAccess::from_parts(custom.to_flags(), custom.dynamic_table_mask);
        assert_eq!(rt, custom);
        assert!(rt.reads_heap_buffers());
        assert!(!rt.writes_heap_buffers());
        assert!(!rt.reads_heap_images());
        assert!(rt.table_is_dynamic(3));
        assert!(rt.table_is_dynamic(42));
        assert!(!rt.table_is_dynamic(4));
    }
}
