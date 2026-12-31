use std::sync::atomic::AtomicU64;

use super::*;
#[allow(unused_imports)]
pub(crate) use crate::descriptors::EffectiveImageViewInfo;
use crate::pipeline::PipelineManager;

#[derive(Clone, Copy)]
struct ImageViewSpec {
    view_type: vk::ImageViewType,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    base_mip: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
    swizzle: vk::ComponentMapping,
    usage: vk::ImageUsageFlags,
    slice_3d: Option<(u32, u32)>,
    min_lod: f32,
}

#[allow(dead_code)]
pub(crate) const fn remap_view_format(format: vk::Format, has_maintenance5: bool) -> vk::Format {
    if format.as_raw() == vk::Format::A8_UNORM_KHR.as_raw() && !has_maintenance5 {
        vk::Format::R8_UNORM
    } else {
        format
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_effective_image_view_info(
    view_type: vk::ImageViewType,
    vk_format: vk::Format,
    aspect: vk::ImageAspectFlags,
    swizzle: vk::ComponentMapping,
    base_mip: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
    image_mip_levels: u32,
    image_array_layers: u32,
    effective_usage: vk::ImageUsageFlags,
    final_min_lod: Option<f32>,
) -> EffectiveImageViewInfo {
    let level_count = if mip_count == vk::REMAINING_MIP_LEVELS {
        image_mip_levels.saturating_sub(base_mip)
    } else {
        mip_count
    };
    let resolved_layers = if view_type == vk::ImageViewType::TYPE_3D {
        1
    } else if layer_count == vk::REMAINING_ARRAY_LAYERS {
        image_array_layers.saturating_sub(base_layer)
    } else {
        layer_count
    };
    EffectiveImageViewInfo {
        vk_format,
        aspect,
        swizzle,
        view_type,
        base_mip,
        level_count,
        base_layer,
        layer_count: resolved_layers,
        min_lod: final_min_lod.unwrap_or(0.0),
        is_storage: effective_usage.contains(vk::ImageUsageFlags::STORAGE),
        requested_dxgi: None,
        requested_swizzle: None,
        requested_srgb: false,
        requested_mip_range: None,
    }
}

impl ResourceStore {
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_create_image_view(
        &self,
        id: ImageId,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: vk::ComponentMapping,
    ) -> BackendResult<vk::ImageView> {
        self.get_or_create_image_view_with_usage(
            id,
            view_type,
            format,
            aspect,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            vk::ImageUsageFlags::empty(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_or_create_image_view_with_usage(
        &self,
        id: ImageId,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: vk::ComponentMapping,
        usage: vk::ImageUsageFlags,
    ) -> BackendResult<vk::ImageView> {
        self.get_or_create_image_view_with_slice(
            id,
            view_type,
            format,
            aspect,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            usage,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_or_create_image_view_with_slice(
        &self,
        id: ImageId,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: vk::ComponentMapping,
        usage: vk::ImageUsageFlags,
        slice_3d: Option<(u32, u32)>,
    ) -> BackendResult<vk::ImageView> {
        self.get_or_create_image_view_full(
            id,
            view_type,
            format,
            aspect,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            usage,
            slice_3d,
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_or_create_image_view_with_min_lod(
        &self,
        id: ImageId,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: vk::ComponentMapping,
        usage: vk::ImageUsageFlags,
        min_lod: f32,
    ) -> BackendResult<vk::ImageView> {
        self.get_or_create_image_view_full(
            id,
            view_type,
            format,
            aspect,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            usage,
            None,
            min_lod,
        )
    }




    /// A view of a held image; one the store has retired is refused, never created.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn held_image_view(
        &self,
        image: &ImageRef,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: vk::ComponentMapping,
    ) -> BackendResult<vk::ImageView> {
        Ok(self
            .held_image_view_observed(
                image,
                view_type,
                format,
                aspect,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                swizzle,
            )?
            .0)
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn held_image_view_observed(
        &self,
        image: &ImageRef,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: vk::ComponentMapping,
    ) -> BackendResult<(vk::ImageView, Option<EffectiveImageViewInfo>)> {
        if image.is_destroyed() {
            return Err(BackendError::InvalidHandle("image"));
        }
        let spec = ImageViewSpec {
            view_type,
            format: self.view_format(format),
            aspect,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            usage: vk::ImageUsageFlags::empty(),
            slice_3d: None,
            min_lod: 0.0,
        };
        let (key, resolved_min_lod) = self.image_view_key(image, &spec);
        let capture = PipelineManager::parity_enabled();
        if let Some(view) = image.views.get_cached(&key) {
            let info = capture.then(|| self.effective_view_info(image, &spec, resolved_min_lod));
            return Ok((view, info));
        }
        let view = self.create_image_view_on(image, &spec, key, resolved_min_lod)?;
        let info = capture.then(|| self.effective_view_info(image, &spec, resolved_min_lod));
        Ok((view, info))
    }

    fn view_format(&self, format: vk::Format) -> vk::Format {
        remap_view_format(format, self.device.has_maintenance5)
    }

    fn resolve_view_usage_and_min_lod(
        &self,
        record: &ImageRecord,
        spec: &ImageViewSpec,
        resolved_min_lod: Option<f32>,
    ) -> (vk::ImageUsageFlags, Option<f32>) {
        let usage = if spec.usage.is_empty() {
            view_usage_for_format(
                record.entry.usage,
                self.format_features(spec.format).optimal_tiling_features,
            )
        } else {
            spec.usage
        };
        let final_min_lod = resolved_min_lod.and_then(|lod| {
            resolve_image_view_min_lod(
                self.device.has_image_view_min_lod,
                usage,
                record.entry.mip_levels,
                spec.base_mip,
                spec.mip_count,
                lod,
            )
        });
        (usage, final_min_lod)
    }

    fn effective_view_info(
        &self,
        record: &ImageRecord,
        spec: &ImageViewSpec,
        resolved_min_lod: Option<f32>,
    ) -> EffectiveImageViewInfo {
        let (usage, final_min_lod) =
            self.resolve_view_usage_and_min_lod(record, spec, resolved_min_lod);
        build_effective_image_view_info(
            spec.view_type,
            spec.format,
            spec.aspect,
            spec.swizzle,
            spec.base_mip,
            spec.mip_count,
            spec.base_layer,
            spec.layer_count,
            record.entry.mip_levels,
            record.entry.array_layers,
            usage,
            final_min_lod,
        )
    }

    fn image_view_key(&self, record: &ImageRecord, spec: &ImageViewSpec) -> (ImageViewKey, Option<f32>) {
        let eff_usage = if spec.usage.is_empty() {
            record.entry.usage
        } else {
            spec.usage
        };
        let resolved_min_lod = resolve_image_view_min_lod(
            self.device.has_image_view_min_lod,
            eff_usage,
            record.entry.mip_levels,
            spec.base_mip,
            spec.mip_count,
            spec.min_lod,
        );
        let (slice_offset, slice_count) = spec.slice_3d.unwrap_or((0, 0));
        let key = ImageViewKey {
            view_type: spec.view_type.as_raw(),
            format: spec.format.as_raw(),
            aspect: spec.aspect.as_raw(),
            base_mip: spec.base_mip,
            mip_count: spec.mip_count,
            base_layer: spec.base_layer,
            layer_count: spec.layer_count,
            slice_offset,
            slice_count,
            swizzle: [
                spec.swizzle.r.as_raw(),
                spec.swizzle.g.as_raw(),
                spec.swizzle.b.as_raw(),
                spec.swizzle.a.as_raw(),
            ],
            usage: spec.usage,
            min_lod_bits: resolved_min_lod.map_or(0, f32::to_bits),
        };
        (key, resolved_min_lod)
    }

    #[allow(clippy::too_many_arguments)]
    fn get_or_create_image_view_full(
        &self,
        id: ImageId,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: vk::ComponentMapping,
        usage: vk::ImageUsageFlags,
        slice_3d: Option<(u32, u32)>,
        min_lod: f32,
    ) -> BackendResult<vk::ImageView> {
        Ok(self
            .get_or_create_image_view_full_observed(
                id,
                view_type,
                format,
                aspect,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                swizzle,
                usage,
                slice_3d,
                min_lod,
                false,
            )?
            .0)
    }

    #[allow(clippy::too_many_arguments)]
    fn get_or_create_image_view_full_observed(
        &self,
        id: ImageId,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: vk::ComponentMapping,
        usage: vk::ImageUsageFlags,
        slice_3d: Option<(u32, u32)>,
        min_lod: f32,
        capture: bool,
    ) -> BackendResult<(vk::ImageView, Option<EffectiveImageViewInfo>)> {
        let spec = ImageViewSpec {
            view_type,
            format: self.view_format(format),
            aspect,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            usage,
            slice_3d,
            min_lod,
        };
        enum ViewLookup {
            Hit(vk::ImageView, Option<EffectiveImageViewInfo>),
            HitResolveUsage(vk::ImageView, Arc<ImageRecord>, Option<f32>),
            Miss(Arc<ImageRecord>, ImageViewKey, Option<f32>),
        }
        let (record, key, resolved_min_lod) = match self
            .images
            .with(id, image_parts, |record| {
                let (key, resolved_min_lod) = self.image_view_key(record, &spec);
                if let Some(view) = record.views.get_cached(&key) {
                    if !capture {
                        ViewLookup::Hit(view, None)
                    } else if spec.usage.is_empty() {
                        ViewLookup::HitResolveUsage(view, Arc::clone(record), resolved_min_lod)
                    } else {
                        ViewLookup::Hit(
                            view,
                            Some(self.effective_view_info(record, &spec, resolved_min_lod)),
                        )
                    }
                } else {
                    ViewLookup::Miss(Arc::clone(record), key, resolved_min_lod)
                }
            })
            .ok_or(BackendError::InvalidHandle("image"))?
        {
            ViewLookup::Hit(view, info) => return Ok((view, info)),
            ViewLookup::HitResolveUsage(view, record, resolved_min_lod) => {
                let info = self.effective_view_info(&record, &spec, resolved_min_lod);
                return Ok((view, Some(info)));
            }
            ViewLookup::Miss(record, key, resolved_min_lod) => (record, key, resolved_min_lod),
        };
        let view = self.create_image_view_on(&record, &spec, key, resolved_min_lod)?;
        let info = capture.then(|| self.effective_view_info(&record, &spec, resolved_min_lod));
        Ok((view, info))
    }

    /// Creates and caches a view; the destroyed check runs under the cache's alive lock, which the deferred teardown takes before destroying every cached view.
    fn create_image_view_on(
        &self,
        record: &ImageRecord,
        spec: &ImageViewSpec,
        key: ImageViewKey,
        resolved_min_lod: Option<f32>,
    ) -> BackendResult<vk::ImageView> {
        let ImageViewSpec {
            view_type,
            format,
            aspect,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            usage: _,
            slice_3d,
            min_lod: _,
        } = *spec;
        let (slice_offset, slice_count) = slice_3d.unwrap_or((0, 0));
        record.views.get_or_create(
            key,
            "image",
            || {
                if record.is_destroyed() {
                    return Err(BackendError::InvalidHandle("image"));
                }
                let (usage, final_min_lod) =
                    self.resolve_view_usage_and_min_lod(record, spec, resolved_min_lod);
                let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(usage);
                let mut sliced_info = vk::ImageViewSlicedCreateInfoEXT::default()
                    .slice_offset(slice_offset)
                    .slice_count(slice_count);
                let mut min_lod_info = vk::ImageViewMinLodCreateInfoEXT::default();
                let mut info = vk::ImageViewCreateInfo::default()
                    .image(record.entry.image)
                    .view_type(view_type)
                    .format(format)
                    .components(swizzle)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: base_mip,
                        level_count: mip_count,
                        base_array_layer: base_layer,
                        layer_count,
                    });
                if usage != record.entry.usage {
                    info = info.push_next(&mut usage_info);
                }
                if slice_3d.is_some() {
                    info = info.push_next(&mut sliced_info);
                }
                info = with_image_view_min_lod(info, &mut min_lod_info, final_min_lod);
                unsafe {
                    self.device
                        .raw
                        .create_image_view(&info, None)
                        .map_err(|e| vk_err(e, "vkCreateImageView"))
                }
            },
            |view| unsafe {
                self.device.raw.destroy_image_view(view, None);
            },
        )
    }

    pub fn get_or_create_buffer_view(
        &self,
        id: BufferId,
        format: vk::Format,
        offset: u64,
        range: u64,
    ) -> BackendResult<vk::BufferView> {
        let format = if format == vk::Format::A8_UNORM_KHR && !self.device.has_maintenance5 {
            vk::Format::R8_UNORM
        } else {
            format
        };
        enum BufferViewLookup {
            Hit(vk::BufferView),
            Miss(Arc<BufferRecord>, BufferViewKey),
            Refused(TexelRangeFault),
        }
        let (record, key) = match self
            .buffers
            .with(id, buffer_parts, |record| {
                let at = match self.device.texel_view_range(format, offset, range, record.entry.vk_size) {
                    Ok(at) => at,
                    Err(fault) => return BufferViewLookup::Refused(fault),
                };
                let key = BufferViewKey {
                    format: format.as_raw(),
                    offset: at.offset,
                    range: at.range,
                };
                if let Some(view) = record.views.get_cached(&key) {
                    BufferViewLookup::Hit(view)
                } else {
                    BufferViewLookup::Miss(Arc::clone(record), key)
                }
            })
            .ok_or(BackendError::InvalidHandle("buffer"))?
        {
            BufferViewLookup::Hit(view) => return Ok(view),
            BufferViewLookup::Miss(record, key) => (record, key),
            BufferViewLookup::Refused(fault) => return Err(BackendError::InvalidArgument(format!("{format:?}: {fault}"))),
        };
        record.views.get_or_create(
            key,
            "buffer",
            || self.make_buffer_view(record.entry.buffer, format, key.offset, key.range),
            |view| unsafe {
                self.device.raw.destroy_buffer_view(view, None);
            },
        )
    }

    /// A view of its own, which its maker destroys.
    pub(crate) fn make_buffer_view(&self, buffer: vk::Buffer, format: vk::Format, offset: u64, range: u64) -> BackendResult<vk::BufferView> {
        let usage = texel_view_usage(self.format_features(format).buffer_features);
        if usage.is_empty() {
            return Err(BackendError::Unsupported(format!("{format:?} supports neither uniform nor storage texel buffers")));
        }
        let mut usage_info = vk::BufferUsageFlags2CreateInfoKHR::default()
            .usage(vk::BufferUsageFlags2KHR::from_raw(u64::from(usage.as_raw())));
        let mut info = vk::BufferViewCreateInfo::default()
            .buffer(buffer)
            .format(format)
            .offset(offset)
            .range(range);
        if self.device.has_maintenance5 {
            info = info.push_next(&mut usage_info);
        } else if usage != TEXEL_BUFFER_USAGE {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(?format, ?usage, "texel buffer view inherits both texel usages without maintenance5; VUID-VkBufferViewCreateInfo-format-08778/08779 cannot be met");
            });
        }
        unsafe {
            self.device
                .raw
                .create_buffer_view(&info, None)
                .map_err(|e| vk_err(e, "vkCreateBufferView"))
        }
    }

    fn format_features(&self, format: vk::Format) -> vk::FormatProperties {
        unsafe {
            self.device
                .instance
                .instance
                .get_physical_device_format_properties(self.device.instance.physical_device, format)
        }
    }

    pub fn resource_allocation_info(&self, desc: &ResourceDesc) -> (u64, u64) {
        if desc.dimension == DIM_BUFFER {
            let align = desc.alignment.max(64 << 10);
            let size = align_up(desc.width.max(1), 64 << 10);
            return (size, align);
        }
        if let Ok((image, _, _, _, _)) = self.create_vk_image(desc, &[], false) {
            let req = unsafe { self.device.raw.get_image_memory_requirements(image) };
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return (req.size, req.alignment.max(4096));
        }
        let align = if desc.sample_desc.count > 1 {
            4 << 20
        } else {
            64 << 10
        };
        let total = host_storage_bytes(desc);
        (align_up(total.max(1), align), desc.alignment.max(align))
    }

    /// The memory requirements of `desc` placed in a heap, from a probe made as `create_placed_buffer` / `create_placed_image` make it.
    pub fn alias_requirements(
        &self,
        desc: &ResourceDesc,
        castable_formats: &[DxgiFormat],
    ) -> Option<vk::MemoryRequirements> {
        if desc.dimension == DIM_BUFFER {
            let buffer = self
                .create_vk_buffer(
                    desc.width.max(1),
                    self.buffer_usage(false),
                    vk::BufferCreateFlags::empty(),
                    "vkCreateBuffer(alias probe)",
                )
                .ok()?;
            let req = unsafe { self.device.raw.get_buffer_memory_requirements(buffer) };
            unsafe { self.device.raw.destroy_buffer(buffer, None) };
            return Some(req);
        }
        let (image, ..) = self.create_vk_image(desc, castable_formats, true).ok()?;
        let req = unsafe { self.device.raw.get_image_memory_requirements(image) };
        unsafe { self.device.raw.destroy_image(image, None) };
        Some(req)
    }

    pub fn copyable_footprints(
        &self,
        desc: &ResourceDesc,
        first_sub: u32,
        num_subs: u32,
        base_offset: u64,
        out: &mut [PlacedSubresourceFootprint],
    ) -> u64 {
        let is_depth = is_depth_dxgi(desc.format) || (desc.flags & FLAG_ALLOW_DEPTH_STENCIL) != 0;
        let vk_format = dxgi_to_vk_format(desc.format, is_depth);
        copyable_footprints_for_vk_format(desc, vk_format, first_sub, num_subs, base_offset, out)
    }

    #[cfg(test)]
    pub(crate) fn copyable_footprints_for_vk_format(
        desc: &ResourceDesc,
        vk_format: vk::Format,
        first_sub: u32,
        num_subs: u32,
        base_offset: u64,
        out: &mut [PlacedSubresourceFootprint],
    ) -> u64 {
        copyable_footprints_for_vk_format(desc, vk_format, first_sub, num_subs, base_offset, out)
    }

    pub(crate) fn bind_sparse(
        &self,
        queue: QueueKind,
        ops: &[SparseBindOp],
        wait_fence: Option<(FenceHandle, u64)>,
        signal_fence: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        let mut vk_ops = Vec::with_capacity(ops.len());
        for op in ops {
            let buf = self
                .get_buffer(op.buffer)
                .ok_or(BackendError::InvalidHandle("buffer"))?;
            let heap_bind = match op.heap {
                Some((heap_id, heap_tile)) => {
                    let heap = self
                        .memory
                        .get_heap(heap_id)
                        .ok_or(BackendError::InvalidHandle("heap"))?;
                    Some((heap.memory, heap_tile))
                }
                None => None,
            };
            vk_ops.push((buf.buffer, op.tile_offset, op.tile_count, heap_bind));
        }
        self.memory
            .queue_bind_sparse(queue, &vk_ops, wait_fence, signal_fence)
    }

    pub(super) fn create_vk_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        flags: vk::BufferCreateFlags,
        context: &'static str,
    ) -> BackendResult<vk::Buffer> {
        let sharing_families = self.device.buffer_sharing_families();
        let mut create_info = vk::BufferCreateInfo::default()
            .flags(flags)
            .size(size)
            .usage(usage);
        if let Some(ref families) = sharing_families {
            create_info = create_info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families);
        } else {
            create_info = create_info.sharing_mode(vk::SharingMode::EXCLUSIVE);
        }
        unsafe {
            self.device
                .raw
                .create_buffer(&create_info, None)
                .map_err(|e| vk_err(e, context))
        }
    }

    pub(super) fn buffer_usage(&self, accel_struct: bool) -> vk::BufferUsageFlags {
        let mut usage = vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
        if accel_struct || self.device.caps.raytracing_tier > 0 {
            usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
        usage
    }

    pub(super) fn query_buffer_bda(&self, buffer: vk::Buffer) -> u64 {
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        unsafe { self.device.raw.get_buffer_device_address(&info) }
    }

    pub(super) fn create_vk_image(
        &self,
        desc: &ResourceDesc,
        castable_formats: &[DxgiFormat],
        alias: bool,
    ) -> BackendResult<(
        vk::Image,
        vk::Format,
        vk::ImageAspectFlags,
        vk::ImageUsageFlags,
        bool,
    )> {
        let is_depth = is_depth_dxgi(desc.format) || (desc.flags & FLAG_ALLOW_DEPTH_STENCIL) != 0;
        let mut vk_format = dxgi_to_vk_format(desc.format, is_depth);
        if vk_format == vk::Format::A8_UNORM_KHR && !self.device.has_maintenance5 {
            vk_format = vk::Format::R8_UNORM;
        }
        if vk_format == vk::Format::UNDEFINED {
            return Err(BackendError::InvalidArgument(format!(
                "unsupported DXGI format {}",
                desc.format.0
            )));
        }
        let aspect = vk_format_aspect(vk_format);
        let image_type = match desc.dimension {
            DIM_TEXTURE1D => vk::ImageType::TYPE_1D,
            DIM_TEXTURE2D => vk::ImageType::TYPE_2D,
            DIM_TEXTURE3D => vk::ImageType::TYPE_3D,
            other => {
                return Err(BackendError::InvalidArgument(format!(
                    "invalid image dimension {other}"
                )));
            }
        };
        let mip_levels = vesuvite_gpu_abi::effective_mip_levels(desc);
        let (depth, array_layers) = if image_type == vk::ImageType::TYPE_3D {
            (u32::from(desc.depth_or_array_size).max(1), 1)
        } else {
            (1, u32::from(desc.depth_or_array_size).max(1))
        };
        let samples = sample_count_flags(desc.sample_desc.count);

        let mut flags = vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        if alias {
            flags |= vk::ImageCreateFlags::ALIAS;
        }
        if image_type == vk::ImageType::TYPE_2D
            && array_layers >= 6
            && desc.width == u64::from(desc.height)
            && samples == vk::SampleCountFlags::TYPE_1
        {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if image_type == vk::ImageType::TYPE_3D {
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }

        let fmt_props = unsafe {
            self.device
                .instance
                .instance
                .get_physical_device_format_properties(
                    self.device.instance.physical_device,
                    vk_format,
                )
        };
        let supports_transfer_dst = fmt_props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::TRANSFER_DST);
        let can_clear = supports_transfer_dst && is_clearable_vk_format(vk_format);

        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC;
        if supports_transfer_dst {
            usage |= vk::ImageUsageFlags::TRANSFER_DST;
        }
        if (desc.flags & FLAG_DENY_SHADER_RESOURCE) == 0 {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        if is_depth {
            // No STORAGE, even where a driver offers it (D16, D32): NVIDIA tests depth by stale coarse depth behind a shader write (vk_smoke `depth_storage`), so shaders write a colour twin.
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else {
            if (desc.flags & FLAG_ALLOW_RENDER_TARGET) != 0 {
                usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
            }
            if (desc.flags & FLAG_ALLOW_UNORDERED_ACCESS) != 0 {
                usage |= vk::ImageUsageFlags::STORAGE;
            }
        }

        let format_list = build_format_list(
            desc,
            vk_format,
            is_depth,
            castable_formats,
            self.device.has_maintenance5,
        );
        let mut format_list_info =
            vk::ImageFormatListCreateInfo::default().view_formats(&format_list);

        let mut create_info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(image_type)
            .format(vk_format)
            .extent(vk::Extent3D {
                width: (desc.width as u32).max(1),
                height: desc.height.max(1),
                depth,
            })
            .mip_levels(mip_levels)
            .array_layers(array_layers)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if !format_list.is_empty() {
            create_info = create_info.push_next(&mut format_list_info);
        }

        let image = unsafe {
            self.device
                .raw
                .create_image(&create_info, None)
                .map_err(|e| vk_err(e, "vkCreateImage"))?
        };
        IMAGE_CENSUS.record(vk_format, samples);
        Ok((image, vk_format, aspect, usage, can_clear))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DepthClass {
    D24S8,
    D16S8,
    D32S8,
    D32,
    D16,
    Other,
}

impl DepthClass {
    const ALL: [Self; 6] = [Self::D24S8, Self::D16S8, Self::D32S8, Self::D32, Self::D16, Self::Other];

    fn label(self) -> &'static str {
        match self {
            Self::D24S8 => "d24s8",
            Self::D16S8 => "d16s8",
            Self::D32S8 => "d32s8",
            Self::D32 => "d32",
            Self::D16 => "d16",
            Self::Other => "other_depth",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MsaaClass {
    X2,
    X4,
    X8Plus,
}

impl MsaaClass {
    const ALL: [Self; 3] = [Self::X2, Self::X4, Self::X8Plus];

    fn label(self) -> &'static str {
        match self {
            Self::X2 => "2x",
            Self::X4 => "4x",
            Self::X8Plus => "8x+",
        }
    }
}

pub(super) fn depth_class(format: vk::Format) -> Option<DepthClass> {
    match format {
        vk::Format::D24_UNORM_S8_UINT => Some(DepthClass::D24S8),
        vk::Format::D16_UNORM_S8_UINT => Some(DepthClass::D16S8),
        vk::Format::D32_SFLOAT_S8_UINT => Some(DepthClass::D32S8),
        vk::Format::D32_SFLOAT => Some(DepthClass::D32),
        vk::Format::D16_UNORM => Some(DepthClass::D16),
        vk::Format::X8_D24_UNORM_PACK32 | vk::Format::S8_UINT => Some(DepthClass::Other),
        _ => None,
    }
}

pub(super) fn msaa_class(samples: vk::SampleCountFlags) -> Option<MsaaClass> {
    if samples == vk::SampleCountFlags::TYPE_2 {
        Some(MsaaClass::X2)
    } else if samples == vk::SampleCountFlags::TYPE_4 {
        Some(MsaaClass::X4)
    } else if samples.as_raw() > vk::SampleCountFlags::TYPE_4.as_raw() {
        Some(MsaaClass::X8Plus)
    } else {
        None
    }
}

const CENSUS_LOG_FLOOR: u64 = 256;

/// Process-wide relaxed counters of every vkCreateImage the store issues, summarized at power-of-two totals.
pub(super) struct ImageCensus {
    total: AtomicU64,
    depth: [AtomicU64; DepthClass::ALL.len()],
    msaa: [AtomicU64; MsaaClass::ALL.len()],
}

pub(super) static IMAGE_CENSUS: ImageCensus = ImageCensus::new();

impl ImageCensus {
    pub(super) const fn new() -> Self {
        Self {
            total: AtomicU64::new(0),
            depth: [const { AtomicU64::new(0) }; DepthClass::ALL.len()],
            msaa: [const { AtomicU64::new(0) }; MsaaClass::ALL.len()],
        }
    }

    pub(super) fn record(&self, format: vk::Format, samples: vk::SampleCountFlags) {
        if let Some(class) = depth_class(format) {
            self.depth[class as usize].fetch_add(1, Ordering::Relaxed);
        }
        if let Some(class) = msaa_class(samples) {
            self.msaa[class as usize].fetch_add(1, Ordering::Relaxed);
        }
        let total = self.total.fetch_add(1, Ordering::Relaxed) + 1;
        if total >= CENSUS_LOG_FLOOR && total.is_power_of_two() {
            tracing::info!("{}", self.summary());
        }
    }

    pub(super) fn summary(&self) -> String {
        let mut out = format!("image census: created={}", self.total.load(Ordering::Relaxed));
        for class in DepthClass::ALL {
            out.push_str(&format!(" {}={}", class.label(), self.depth[class as usize].load(Ordering::Relaxed)));
        }
        for class in MsaaClass::ALL {
            out.push_str(&format!(" msaa{}={}", class.label(), self.msaa[class as usize].load(Ordering::Relaxed)));
        }
        out
    }
}

#[cfg(test)]
mod image_census_tests {
    use super::*;

    #[test]
    fn depth_formats_classify_by_layout() {
        assert_eq!(depth_class(vk::Format::D24_UNORM_S8_UINT), Some(DepthClass::D24S8));
        assert_eq!(depth_class(vk::Format::D16_UNORM_S8_UINT), Some(DepthClass::D16S8));
        assert_eq!(depth_class(vk::Format::D32_SFLOAT_S8_UINT), Some(DepthClass::D32S8));
        assert_eq!(depth_class(vk::Format::D32_SFLOAT), Some(DepthClass::D32));
        assert_eq!(depth_class(vk::Format::D16_UNORM), Some(DepthClass::D16));
        assert_eq!(depth_class(vk::Format::X8_D24_UNORM_PACK32), Some(DepthClass::Other));
        assert_eq!(depth_class(vk::Format::R8G8B8A8_UNORM), None);
    }

    #[test]
    fn msaa_counts_classify_and_single_sample_is_ignored() {
        assert_eq!(msaa_class(vk::SampleCountFlags::TYPE_1), None);
        assert_eq!(msaa_class(vk::SampleCountFlags::TYPE_2), Some(MsaaClass::X2));
        assert_eq!(msaa_class(vk::SampleCountFlags::TYPE_4), Some(MsaaClass::X4));
        assert_eq!(msaa_class(vk::SampleCountFlags::TYPE_8), Some(MsaaClass::X8Plus));
        assert_eq!(msaa_class(vk::SampleCountFlags::TYPE_16), Some(MsaaClass::X8Plus));
    }

    #[test]
    fn record_counts_each_image_once_per_matching_class() {
        let census = ImageCensus::new();
        census.record(vk::Format::D24_UNORM_S8_UINT, vk::SampleCountFlags::TYPE_4);
        census.record(vk::Format::D24_UNORM_S8_UINT, vk::SampleCountFlags::TYPE_1);
        census.record(vk::Format::D32_SFLOAT, vk::SampleCountFlags::TYPE_8);
        census.record(vk::Format::R8G8B8A8_UNORM, vk::SampleCountFlags::TYPE_2);
        assert_eq!(
            census.summary(),
            "image census: created=4 d24s8=2 d16s8=0 d32s8=0 d32=1 d16=0 other_depth=0 msaa2x=1 msaa4x=1 msaa8x+=1"
        );
    }
}

const TEXEL_BUFFER_USAGE: vk::BufferUsageFlags =
    vk::BufferUsageFlags::from_raw(vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER.as_raw() | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER.as_raw());

/// The texel usages a buffer view of a format may carry: every store buffer has both, the format decides which survive (VUID 08778/08779).
pub(crate) fn texel_view_usage(buffer_features: vk::FormatFeatureFlags) -> vk::BufferUsageFlags {
    let mut usage = vk::BufferUsageFlags::empty();
    if buffer_features.contains(vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER) {
        usage |= vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER;
    }
    if buffer_features.contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER) {
        usage |= vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
    }
    usage
}

// Clamps absolute view min-LOD to [base_mip, base_mip + levels - 1] for sampled views (VUID 06455/06456/06450).
pub(crate) fn resolve_image_view_min_lod(
    supported: bool,
    usage: vk::ImageUsageFlags,
    image_mip_levels: u32,
    base_mip: u32,
    mip_count: u32,
    requested: f32,
) -> Option<f32> {
    if !supported
        || !requested.is_finite()
        || requested <= base_mip as f32
        || !usage.contains(vk::ImageUsageFlags::SAMPLED)
        || usage.contains(vk::ImageUsageFlags::INPUT_ATTACHMENT)
    {
        return None;
    }
    let remaining = image_mip_levels.saturating_sub(base_mip);
    let effective_levels = if mip_count == vk::REMAINING_MIP_LEVELS {
        remaining
    } else {
        mip_count.min(remaining)
    };
    if effective_levels <= 1 {
        return None;
    }
    let max_min_lod = base_mip.saturating_add(effective_levels).saturating_sub(1) as f32;
    let clamped = requested.min(max_min_lod);
    (clamped > base_mip as f32).then_some(clamped)
}

pub(crate) fn with_image_view_min_lod<'a>(
    info: vk::ImageViewCreateInfo<'a>,
    min_lod_info: &'a mut vk::ImageViewMinLodCreateInfoEXT<'static>,
    min_lod: Option<f32>,
) -> vk::ImageViewCreateInfo<'a> {
    if let Some(lod) = min_lod {
        *min_lod_info = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(lod);
        info.push_next(min_lod_info)
    } else {
        info
    }
}

/// The image's usages that a view in a cast format can carry, per the view format's optimal-tiling features (VUID 02274..02277).
pub(crate) fn view_usage_for_format(image_usage: vk::ImageUsageFlags, features: vk::FormatFeatureFlags) -> vk::ImageUsageFlags {
    let gated = [
        (vk::ImageUsageFlags::SAMPLED, vk::FormatFeatureFlags::SAMPLED_IMAGE),
        (vk::ImageUsageFlags::STORAGE, vk::FormatFeatureFlags::STORAGE_IMAGE),
        (vk::ImageUsageFlags::COLOR_ATTACHMENT, vk::FormatFeatureFlags::COLOR_ATTACHMENT),
        (vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT),
    ];
    gated
        .into_iter()
        .filter(|&(_, feature)| !features.contains(feature))
        .fold(image_usage, |usage, (dropped, _)| usage & !dropped)
}

fn host_copy_format(encoding: vesuvite_gpu_abi::PlaneEncoding, fallback: DxgiFormat) -> DxgiFormat {
    match encoding {
        vesuvite_gpu_abi::PlaneEncoding::Same => fallback,
        vesuvite_gpu_abi::PlaneEncoding::Depth32Float | vesuvite_gpu_abi::PlaneEncoding::Depth24Unorm => {
            DxgiFormat::R32_TYPELESS
        }
        vesuvite_gpu_abi::PlaneEncoding::Depth16Unorm => DxgiFormat::R16_TYPELESS,
        vesuvite_gpu_abi::PlaneEncoding::Stencil8 => DxgiFormat::R8_TYPELESS,
    }
}

fn host_plane_aspect(vk_format: vk::Format, plane: u32) -> crate::copy_geometry::CopyAspect {
    let aspect = vk_format_aspect(vk_format);
    if aspect == (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        if plane == 0 {
            crate::copy_geometry::CopyAspect::Depth
        } else {
            crate::copy_geometry::CopyAspect::Stencil
        }
    } else if aspect == vk::ImageAspectFlags::DEPTH {
        crate::copy_geometry::CopyAspect::Depth
    } else if aspect == vk::ImageAspectFlags::STENCIL {
        crate::copy_geometry::CopyAspect::Stencil
    } else {
        crate::copy_geometry::CopyAspect::Color
    }
}

fn host_aspects_for_vk_format(vk_format: vk::Format) -> [Option<crate::copy_geometry::CopyAspect>; 2] {
    let aspect = vk_format_aspect(vk_format);
    if aspect == (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        [
            Some(crate::copy_geometry::CopyAspect::Depth),
            Some(crate::copy_geometry::CopyAspect::Stencil),
        ]
    } else if aspect == vk::ImageAspectFlags::DEPTH {
        [Some(crate::copy_geometry::CopyAspect::Depth), None]
    } else if aspect == vk::ImageAspectFlags::STENCIL {
        [Some(crate::copy_geometry::CopyAspect::Stencil), None]
    } else {
        [Some(crate::copy_geometry::CopyAspect::Color), None]
    }
}

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const fn lcm_u64(a: u64, b: u64) -> u64 {
    let a = if a == 0 { 1 } else { a };
    let b = if b == 0 { 1 } else { b };
    (a / gcd_u64(a, b)) * b
}

pub(super) fn copyable_footprints_for_vk_format(
    desc: &ResourceDesc,
    vk_format: vk::Format,
    first_sub: u32,
    num_subs: u32,
    base_offset: u64,
    out: &mut [PlacedSubresourceFootprint],
) -> u64 {
    if num_subs == 0 {
        return 0;
    }
    if desc.dimension == DIM_BUFFER {
        if first_sub == 0 {
            if let Some(dst) = out.first_mut() {
                *dst = PlacedSubresourceFootprint {
                    offset: base_offset,
                    footprint: SubresourceFootprint {
                        format: DxgiFormat::UNKNOWN,
                        width: desc.width as u32,
                        height: 1,
                        depth: 1,
                        row_pitch: desc.width as u32,
                    },
                };
            }
            return desc.width;
        }
        return 0;
    }

    let shape = vesuvite_gpu_abi::ImageShape::of(desc, false);
    let mips = shape.mips;
    let array_layers = shape.layers;
    let depth0 = if desc.dimension == DIM_TEXTURE3D {
        u32::from(desc.depth_or_array_size).max(1)
    } else {
        1
    };
    let subs_per_plane = mips.saturating_mul(array_layers).max(1);

    let mut cursor = base_offset;
    for i in 0..num_subs {
        let sub = first_sub + i;
        let plane = sub / subs_per_plane;
        let mip = (sub % subs_per_plane) % mips;
        let aspect = host_plane_aspect(vk_format, plane);
        let (bpe, block, sub_fmt) =
            match crate::copy_geometry::host_copy_block(vk_format, aspect) {
                Some((blk, enc)) => (
                    u64::from(blk.bytes),
                    blk.dim,
                    host_copy_format(enc, desc.format),
                ),
                None => {
                    let blk = vesuvite_gpu_abi::format_geometry(desc.format)
                        .element
                        .unwrap_or(vesuvite_gpu_abi::Block { bytes: 4, dim: 1 });
                    (u64::from(blk.bytes), blk.dim, desc.format)
                }
            };
        let w = ((desc.width as u32) >> mip).max(1);
        let h = (desc.height >> mip).max(1);
        let d = (depth0 >> mip).max(1);
        let blocks_x = w.div_ceil(block);
        let blocks_y = h.div_ceil(block);
        let bpe = bpe.max(1);
        let pitch_align = lcm_u64(ROW_PITCH_ALIGNMENT, bpe);
        let offset_align = lcm_u64(SUBRESOURCE_PLACEMENT_ALIGNMENT, bpe);
        let row_bytes = u64::from(blocks_x) * bpe;
        let row_pitch = align_up(row_bytes, pitch_align);
        let vk_offset_align = match aspect {
            crate::copy_geometry::CopyAspect::Depth | crate::copy_geometry::CopyAspect::Stencil => {
                bpe.max(4)
            }
            crate::copy_geometry::CopyAspect::Color => bpe,
        };
        let sub_offset = if i == 0 && cursor % vk_offset_align == 0 {
            cursor
        } else {
            align_up(cursor, offset_align)
        };
        if let Some(dst) = out.get_mut(i as usize) {
            *dst = PlacedSubresourceFootprint {
                offset: sub_offset,
                footprint: SubresourceFootprint {
                    format: sub_fmt,
                    width: w,
                    height: h,
                    depth: d,
                    row_pitch: row_pitch as u32,
                },
            };
        }
        cursor = sub_offset + row_pitch * u64::from(blocks_y) * u64::from(d);
    }
    cursor.saturating_sub(base_offset)
}

pub(super) fn host_storage_bytes_for_vk_format(desc: &ResourceDesc, vk_format: vk::Format) -> u64 {
    if desc.dimension == DIM_BUFFER {
        return desc.width;
    }
    let shape = vesuvite_gpu_abi::ImageShape::of(desc, false);
    let mips = shape.mips;
    let layers = u64::from(shape.layers);
    let depth0 = if desc.dimension == DIM_TEXTURE3D {
        u32::from(desc.depth_or_array_size).max(1)
    } else {
        1
    };
    let samples = u64::from(desc.sample_desc.count.max(1));
    let mut total = 0u64;
    for aspect in host_aspects_for_vk_format(vk_format).into_iter().flatten() {
        let blk = crate::copy_geometry::host_copy_block(vk_format, aspect)
            .map(|(b, _)| b)
            .or_else(|| vesuvite_gpu_abi::format_geometry(desc.format).element)
            .unwrap_or(vesuvite_gpu_abi::Block { bytes: 4, dim: 1 });
        for mip in 0..mips {
            let w = ((desc.width as u32) >> mip).max(1);
            let h = (desc.height >> mip).max(1);
            let d = (depth0 >> mip).max(1);
            let blocks_x = u64::from(w.div_ceil(blk.dim));
            let blocks_y = u64::from(h.div_ceil(blk.dim));
            let mip_bytes = blocks_x
                .saturating_mul(blocks_y)
                .saturating_mul(u64::from(d))
                .saturating_mul(layers)
                .saturating_mul(u64::from(blk.bytes))
                .saturating_mul(samples);
            total = total.saturating_add(mip_bytes);
        }
    }
    total
}

pub(crate) fn host_storage_bytes(desc: &ResourceDesc) -> u64 {
    if desc.dimension == DIM_BUFFER {
        return desc.width;
    }
    let is_depth = is_depth_dxgi(desc.format) || (desc.flags & FLAG_ALLOW_DEPTH_STENCIL) != 0;
    let vk_format = dxgi_to_vk_format(desc.format, is_depth);
    host_storage_bytes_for_vk_format(desc, vk_format)
}

#[cfg(test)]
mod view_usage_tests {
    use super::*;

    const UAV_IMAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
        vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
            | vk::ImageUsageFlags::TRANSFER_DST.as_raw()
            | vk::ImageUsageFlags::SAMPLED.as_raw()
            | vk::ImageUsageFlags::STORAGE.as_raw()
            | vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw(),
    );

    #[test]
    fn srgb_view_of_a_uav_image_drops_storage_only() {
        let srgb = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_DST;
        let usage = view_usage_for_format(UAV_IMAGE, srgb);
        assert!(!usage.contains(vk::ImageUsageFlags::STORAGE));
        assert_eq!(usage, UAV_IMAGE & !vk::ImageUsageFlags::STORAGE);
    }

    #[test]
    fn a_fully_capable_format_keeps_the_image_usage() {
        let all = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::STORAGE_IMAGE
            | vk::FormatFeatureFlags::COLOR_ATTACHMENT
            | vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
        assert_eq!(view_usage_for_format(UAV_IMAGE, all), UAV_IMAGE);
    }

    #[test]
    fn view_usage_never_gains_bits_the_image_lacks() {
        let sampled_only = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC;
        assert_eq!(view_usage_for_format(sampled_only, vk::FormatFeatureFlags::from_raw(!0)), sampled_only);
    }

    #[test]
    fn rgb32_float_texel_views_are_uniform_only() {
        assert_eq!(
            texel_view_usage(vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER | vk::FormatFeatureFlags::VERTEX_BUFFER),
            vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
        );
        assert_eq!(texel_view_usage(vk::FormatFeatureFlags::empty()), vk::BufferUsageFlags::empty());
        let both = vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER | vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER;
        assert_eq!(texel_view_usage(both), TEXEL_BUFFER_USAGE);
    }

    #[test]
    fn parity_view_effective_image_view_info_separates_storage_and_sampled_twins() {
        let storage = build_effective_image_view_info(
            vk::ImageViewType::TYPE_2D_ARRAY,
            vk::Format::R32G32_SFLOAT,
            vk::ImageAspectFlags::COLOR,
            vk::ComponentMapping::default(),
            1,
            vk::REMAINING_MIP_LEVELS,
            2,
            vk::REMAINING_ARRAY_LAYERS,
            5,
            6,
            vk::ImageUsageFlags::STORAGE,
            None,
        );
        let sampled_twin = build_effective_image_view_info(
            vk::ImageViewType::TYPE_2D_ARRAY,
            vk::Format::R32G32_SFLOAT,
            vk::ImageAspectFlags::COLOR,
            vk::ComponentMapping::default(),
            1,
            vk::REMAINING_MIP_LEVELS,
            2,
            vk::REMAINING_ARRAY_LAYERS,
            5,
            6,
            vk::ImageUsageFlags::SAMPLED,
            Some(2.5),
        );
        assert!(storage.is_storage);
        assert!(!sampled_twin.is_storage);
        assert_eq!((storage.base_mip, storage.level_count), (1, 4));
        assert_eq!((storage.base_layer, storage.layer_count), (2, 4));
        assert_eq!(storage.min_lod, 0.0);
        assert_eq!(sampled_twin.min_lod, 2.5);
        assert_eq!(remap_view_format(vk::Format::A8_UNORM_KHR, false), vk::Format::R8_UNORM);
        assert_eq!(remap_view_format(vk::Format::A8_UNORM_KHR, true), vk::Format::A8_UNORM_KHR);
        let view_3d = build_effective_image_view_info(
            vk::ImageViewType::TYPE_3D,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageAspectFlags::COLOR,
            vk::ComponentMapping::default(),
            0,
            1,
            0,
            vk::REMAINING_ARRAY_LAYERS,
            1,
            8,
            vk::ImageUsageFlags::STORAGE,
            None,
        );
        assert_eq!(view_3d.layer_count, 1);
    }
}
