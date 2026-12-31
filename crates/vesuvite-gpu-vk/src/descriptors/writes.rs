use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::{ViewFault, ViewWrite};

use super::layouts::fallback_sampler_desc;
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DescFault {
    SlotOverflow,
    HeapClamped,
    CbvUnresolved,
    CbvOffVec4,
    BufferMissing,
    ImageMissing,
    BufferViewFailed,
    ImageViewFailed,
    SamplerFailed,
    TlasUnresolved,
    TlasSlotOverflow,
    TexelStartRefused,
}

impl DescFault {
    pub(super) const ALL: [DescFault; 12] = [
        DescFault::SlotOverflow,
        DescFault::HeapClamped,
        DescFault::CbvUnresolved,
        DescFault::CbvOffVec4,
        DescFault::BufferMissing,
        DescFault::ImageMissing,
        DescFault::BufferViewFailed,
        DescFault::ImageViewFailed,
        DescFault::SamplerFailed,
        DescFault::TlasUnresolved,
        DescFault::TlasSlotOverflow,
        DescFault::TexelStartRefused,
    ];

    pub(super) const fn name(self) -> &'static str {
        match self {
            DescFault::SlotOverflow => "slot_overflow",
            DescFault::HeapClamped => "heap_clamped",
            DescFault::CbvUnresolved => "cbv_unresolved",
            DescFault::CbvOffVec4 => "cbv_off_vec4",
            DescFault::BufferMissing => "buffer_missing",
            DescFault::ImageMissing => "image_missing",
            DescFault::BufferViewFailed => "buffer_view_failed",
            DescFault::ImageViewFailed => "image_view_failed",
            DescFault::SamplerFailed => "sampler_failed",
            DescFault::TlasUnresolved => "tlas_unresolved",
            DescFault::TlasSlotOverflow => "tlas_slot_overflow",
            DescFault::TexelStartRefused => "texel_start_refused",
        }
    }

    pub(super) const fn kind(self) -> FaultKind {
        match self {
            DescFault::HeapClamped => FaultKind::Count,
            _ => FaultKind::Fault,
        }
    }

    pub(super) const fn to_view_fault(self) -> ViewFault {
        match self {
            DescFault::SlotOverflow | DescFault::HeapClamped | DescFault::TlasSlotOverflow => {
                ViewFault::SlotOutOfRange
            }
            DescFault::CbvUnresolved | DescFault::CbvOffVec4 => ViewFault::CbvUnresolved,
            DescFault::BufferMissing => ViewFault::BufferMissing,
            DescFault::ImageMissing => ViewFault::ImageMissing,
            DescFault::BufferViewFailed | DescFault::ImageViewFailed | DescFault::TexelStartRefused => ViewFault::ViewCreateFailed,
            DescFault::SamplerFailed => ViewFault::SamplerFailed,
            DescFault::TlasUnresolved => ViewFault::TlasUnresolved,
        }
    }

    /// The status of a checked write that counted this fault.
    pub(super) const fn failed(self) -> ViewWrite {
        ViewWrite::Failed(self.to_view_fault())
    }

    pub(super) const fn what(self) -> &'static str {
        match self {
            DescFault::SlotOverflow => "descriptor write past the heap's slot count was dropped",
            DescFault::HeapClamped => "descriptor heap created larger than the set0 slot budget was clamped",
            DescFault::CbvUnresolved => "constant buffer view whose address resolves to no buffer became a typed null",
            DescFault::CbvOffVec4 => "constant buffer view that starts or ends inside 16 bytes was refused and became a typed null",
            DescFault::BufferMissing => "buffer view of a buffer that is gone became a typed null",
            DescFault::ImageMissing => "image view of an image that is gone became a typed null",
            DescFault::BufferViewFailed => "buffer view creation failed and the slot became a typed null",
            DescFault::ImageViewFailed => "image view creation failed and the slot became a typed null",
            DescFault::SamplerFailed => "sampler creation failed and the slot took the fallback sampler",
            DescFault::TlasUnresolved => "acceleration-structure view of an unregistered TLAS became a typed null",
            DescFault::TlasSlotOverflow => "acceleration-structure view past tlas_slots cleared its structure mark",
            DescFault::TexelStartRefused => "typed buffer view that starts where the card cannot start one was refused; the slot became a typed null and its reads give 0",
        }
    }
}

pub(super) struct DescFaults([FaultCounter; DescFault::ALL.len()]);

const fn desc_counter(subsystem: &'static str, why: DescFault) -> FaultCounter {
    FaultCounter::new(why.kind(), subsystem, why.name()).what(why.what())
}

impl DescFaults {
    pub(super) const fn new(subsystem: &'static str) -> Self {
        let all = DescFault::ALL;
        Self([
            desc_counter(subsystem, all[0]),
            desc_counter(subsystem, all[1]),
            desc_counter(subsystem, all[2]),
            desc_counter(subsystem, all[3]),
            desc_counter(subsystem, all[4]),
            desc_counter(subsystem, all[5]),
            desc_counter(subsystem, all[6]),
            desc_counter(subsystem, all[7]),
            desc_counter(subsystem, all[8]),
            desc_counter(subsystem, all[9]),
            desc_counter(subsystem, all[10]),
            desc_counter(subsystem, all[11]),
        ])
    }

    pub(super) fn note(&'static self, why: DescFault) -> u64 {
        self.0[why as usize].hit()
    }

    pub(super) fn snapshot(&self) -> [u64; DescFault::ALL.len()] {
        std::array::from_fn(|i| self.0[i].get())
    }
}

static FAULTS: DescFaults = DescFaults::new("vk.desc");

// How an acceleration-structure write resolves: only Live may leave a structure behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AccelPlan {
    Unsupported,
    Overflow,
    Unresolved,
    Live,
}

pub(super) fn plan_accel_write(
    has_ray_query: bool,
    slot: u32,
    tlas_slots: u32,
    resolved: impl FnOnce() -> bool,
) -> AccelPlan {
    if !has_ray_query {
        AccelPlan::Unsupported
    } else if slot >= tlas_slots {
        AccelPlan::Overflow
    } else if resolved() {
        AccelPlan::Live
    } else {
        AccelPlan::Unresolved
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CbvPlan<T> {
    Overflow,
    Null,
    Unresolved,
    OffVec4,
    Live(T),
}

impl<T> CbvPlan<T> {
    pub(super) const fn status(&self) -> ViewWrite {
        match self {
            CbvPlan::Overflow => DescFault::SlotOverflow.failed(),
            CbvPlan::Null => ViewWrite::Null,
            CbvPlan::Unresolved => DescFault::CbvUnresolved.failed(),
            CbvPlan::OffVec4 => DescFault::CbvOffVec4.failed(),
            CbvPlan::Live(_) => ViewWrite::Written,
        }
    }
}

impl<T> CbvPlan<Result<Option<T>, OffVec4>> {
    // A resolved view of no bytes is a null view, in bookkeeping and status alike.
    pub(super) fn floored(self) -> CbvPlan<T> {
        match self {
            CbvPlan::Overflow => CbvPlan::Overflow,
            CbvPlan::Null | CbvPlan::Live(Ok(None)) => CbvPlan::Null,
            CbvPlan::Unresolved => CbvPlan::Unresolved,
            CbvPlan::OffVec4 | CbvPlan::Live(Err(OffVec4)) => CbvPlan::OffVec4,
            CbvPlan::Live(Ok(Some(t))) => CbvPlan::Live(t),
        }
    }
}

pub(super) fn plan_cbv_write<T>(
    slot: u32,
    view_slots: u32,
    desc: &CbvDesc,
    resolve: impl FnOnce() -> Option<T>,
) -> CbvPlan<T> {
    if slot >= view_slots {
        CbvPlan::Overflow
    } else if desc.buffer_location == 0 || desc.size_in_bytes == 0 {
        CbvPlan::Null
    } else {
        resolve().map_or(CbvPlan::Unresolved, CbvPlan::Live)
    }
}

// A failed sampler still installs the fallback when it can, but reports Failed so the caller retries the slot.
pub(super) fn pick_sampler<S, E>(
    make: impl FnOnce() -> Result<S, E>,
    fallback: impl FnOnce() -> Result<S, E>,
    on_fail: impl FnOnce(E),
) -> (Option<S>, ViewWrite) {
    match make() {
        Ok(sampler) => (Some(sampler), ViewWrite::Written),
        Err(e) => {
            on_fail(e);
            (fallback().ok(), DescFault::SamplerFailed.failed())
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UavImageViewFailure<E> {
    Storage(E),
    SampledTwin(E),
}

// `update` takes the descriptors of both arrays; a failed view of either leaves the slot to `on_failure`.
pub(super) fn apply_uav_image_views<E>(
    slot: u32,
    image: ImageId,
    sampled_usage: bool,
    make_storage: impl FnOnce() -> Result<vk::ImageView, E>,
    make_sampled: impl FnOnce() -> Result<vk::ImageView, E>,
    update: impl FnOnce(&[Set0Write]) -> ViewWrite,
    on_failure: impl FnOnce(UavImageViewFailure<E>) -> ViewWrite,
) -> ViewWrite {
    let made = make_storage().map_err(UavImageViewFailure::Storage).and_then(|storage| {
        let sampled = sampled_usage.then(make_sampled).transpose().map_err(UavImageViewFailure::SampledTwin)?;
        Ok((storage, sampled))
    });
    let (storage, sampled) = match made {
        Ok(views) => views,
        Err(failure) => return on_failure(failure),
    };
    let at = |binding, view| Set0Write { binding, elem: slot, src: Set0Src::Image { view, image_id: Some(image) } };
    let storage = at(BIND_STORAGE_IMAGE, storage);
    match sampled {
        Some(sampled) => update(&[storage, at(BIND_SAMPLED_IMAGE, sampled)]),
        None => update(&[storage]),
    }
}

// Texel arrays plus the storage buffer beside them, null when floored away; `texel` first, once for each kind of access.
pub(super) fn typed_view_writes(slot: u32, texel: Set0Src, is_storage: bool, ssbo: Set0Src) -> ([Set0Write; 3], usize) {
    let at = |binding, src| Set0Write { binding, elem: slot, src };
    let [uniform, storage, buffer] = [at(BIND_UNIFORM_TEXEL, texel), at(BIND_STORAGE_TEXEL, texel), at(BIND_STORAGE_BUFFER, ssbo)];
    if is_storage { ([storage, uniform, buffer], 3) } else { ([uniform, buffer, buffer], 2) }
}

impl DescriptorManager {
    /// Descriptor writes that failed or were dropped since the start, by reason, each answered with a typed null where the slot exists.
    pub fn desc_write_faults() -> [(&'static str, u64); DescFault::ALL.len()] {
        let counts = FAULTS.snapshot();
        std::array::from_fn(|i| (DescFault::ALL[i].what(), counts[i]))
    }

    pub(super) fn note_desc_fault(&self, why: DescFault, detail: impl std::fmt::Display) {
        let n = FAULTS.note(why);
        if should_warn_pow2(n) {
            tracing::warn!(target: "vesuvite_gpu_vk::descriptors", count = n, reason = ?why, "{}: {detail}", why.what());
        }
    }

    fn write_typed_view(&self, heap: DescHeapHandle, slot: u32, texel: Set0Src, is_storage: bool, ssbo: Set0Src) -> ViewWrite {
        let (writes, len) = typed_view_writes(slot, texel, is_storage, ssbo);
        self.final_set_shows(heap, slot, &writes[..len])
    }

    /// `slot` is null in place of a view that `failed`.
    fn null_for(&self, heap: DescHeapHandle, slot: u32, failed: ViewWrite) -> ViewWrite {
        match self.final_set_clears(heap, slot) {
            ViewWrite::Null => failed,
            lost => lost,
        }
    }

    fn write_ssbo_view(&self, heap: DescHeapHandle, slot: u32, src: Set0Src) -> ViewWrite {
        self.final_set_shows(heap, slot, &[Set0Write { binding: BIND_STORAGE_BUFFER, elem: slot, src }])
    }

    fn storage_range(&self, width: u64, offset: u64, num_elements: u32, elem_size: u64) -> (u64, Option<u64>) {
        storage_view_range(
            width,
            offset,
            num_elements,
            elem_size,
            self.device.min_storage_buffer_offset_alignment,
            self.device.max_storage_buffer_range,
        )
    }

    pub fn write_cbv(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc) {
        let _ = self.write_cbv_checked(heap, slot, desc);
    }

    /// An unresolved address still leaves a typed null, but reports Failed so the caller retries the slot.
    pub fn write_cbv_checked(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc) -> ViewWrite {
        let plan = plan_cbv_write(slot, self.view_slots, desc, || {
            self.resources
                .resolve_buffer_range(desc.buffer_location, u64::from(desc.size_in_bytes))
                .map(|(buffer, offset, max_range)| {
                    cbv_ssbo_range(
                        offset,
                        max_range,
                        desc.size_in_bytes,
                        self.device.min_storage_buffer_offset_alignment,
                        self.device.max_storage_buffer_range,
                    )
                    .map(|view| {
                        view.map(|(offset, range)| (buffer, desc.buffer_location - offset, offset + max_range, offset, range))
                    })
                })
        })
        .floored();
        let status = plan.status();
        match plan {
            CbvPlan::Overflow => {
                self.note_desc_fault(
                    DescFault::SlotOverflow,
                    format_args!("write_cbv slot {slot} >= view_slots {}", self.view_slots),
                );
                status
            }
            CbvPlan::Null => self.final_set_clears(heap, slot),
            CbvPlan::Unresolved => {
                self.note_desc_fault(
                    DescFault::CbvUnresolved,
                    format_args!("write_cbv slot={slot} va={:#x}", desc.buffer_location),
                );
                self.null_for(heap, slot, status)
            }
            CbvPlan::OffVec4 => {
                self.note_desc_fault(
                    DescFault::CbvOffVec4,
                    format_args!("write_cbv slot={slot} va={:#x} size={}", desc.buffer_location, desc.size_in_bytes),
                );
                self.null_for(heap, slot, status)
            }
            CbvPlan::Live((buffer, base_va, extent, offset, range)) => {
                self.write_ssbo_view(heap, slot, self.buffer_src(buffer, base_va, extent, offset, range))
            }
        }
    }

    pub fn write_srv_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferSrvDesc,
    ) -> ViewWrite {
        if slot >= self.view_slots {
            self.note_desc_fault(
                DescFault::SlotOverflow,
                format_args!("write_srv_buffer slot {slot} >= view_slots {}", self.view_slots),
            );
            return DescFault::SlotOverflow.failed();
        }

        let Some(entry) = self.resources.get_buffer(buffer) else {
            self.note_desc_fault(
                DescFault::BufferMissing,
                format_args!("write_srv_buffer slot={slot} buffer={buffer:?}"),
            );
            return self.null_for(heap, slot, DescFault::BufferMissing.failed());
        };

        let is_raw = (desc.flags & 1) != 0;
        let is_typed =
            !is_raw && desc.structure_byte_stride == 0 && desc.format != DxgiFormat::UNKNOWN;
        if is_typed {
            let vk_fmt = dxgi_to_vk_format(desc.format, false);
            let bpe = dxgi_format_bytes(desc.format).max(1) as u64;
            let offset = if desc.byte_offset != 0 {
                desc.byte_offset
            } else {
                desc.first_element.saturating_mul(bpe)
            };
            if offset >= entry.desc.width {
                return self.final_set_clears(heap, slot);
            }
            let avail = entry.desc.width.saturating_sub(offset);
            // The title's own end: the memory behind it may be longer.
            let range = if desc.num_elements == 0 {
                avail
            } else {
                (desc.num_elements as u64).saturating_mul(bpe).min(avail)
            };
            if range == 0 {
                return self.final_set_clears(heap, slot);
            }
            return match self.texel_src(buffer, entry.gpu_va, entry.vk_size, vk_fmt, offset, range) {
                Ok(texel) => {
                    let (aligned_offset, buf_range) =
                        self.storage_range(entry.desc.width, offset, desc.num_elements, bpe);
                    let ssbo = self.buffer_src(
                        entry.buffer,
                        entry.gpu_va,
                        entry.vk_size,
                        aligned_offset,
                        buf_range.unwrap_or(0),
                    );
                    self.write_typed_view(heap, slot, texel, false, ssbo)
                }
                Err(e) => {
                    self.note_desc_fault(e.why(), format_args!("write_srv_buffer slot={slot} {e}"));
                    self.null_for(heap, slot, e.why().failed())
                }
            };
        }

        let elem_size = if desc.structure_byte_stride > 0 {
            desc.structure_byte_stride as u64
        } else if is_raw {
            4
        } else {
            dxgi_format_bytes(desc.format).max(4) as u64
        };
        let offset = if desc.byte_offset != 0 {
            desc.byte_offset
        } else {
            desc.first_element.saturating_mul(elem_size)
        };
        let clamped_offset = offset.min(entry.desc.width);
        let (aligned_offset, Some(range)) = self.storage_range(
            entry.desc.width,
            clamped_offset,
            desc.num_elements,
            elem_size,
        ) else {
            return self.final_set_clears(heap, slot);
        };
        let ssbo = self.buffer_src(entry.buffer, entry.gpu_va, entry.vk_size, aligned_offset, range);
        self.write_ssbo_view(heap, slot, ssbo)
    }

    pub fn write_srv_image(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageSrvDesc,
    ) -> ViewWrite {
        if slot >= self.view_slots {
            self.note_desc_fault(
                DescFault::SlotOverflow,
                format_args!("write_srv_image slot {slot} >= view_slots {}", self.view_slots),
            );
            return DescFault::SlotOverflow.failed();
        }
        let Some(entry) = self.resources.get_image(image) else {
            self.note_desc_fault(
                DescFault::ImageMissing,
                format_args!("write_srv_image slot={slot} image={image:?}"),
            );
            return self.null_for(heap, slot, DescFault::ImageMissing.failed());
        };

        let Some(view_type) = srv_dimension_to_vk(desc.dimension) else {
            self.note_desc_fault(
                DescFault::ImageViewFailed,
                format_args!("write_srv_image slot={slot} unsupported dimension={}", desc.dimension),
            );
            return self.null_for(heap, slot, DescFault::ImageViewFailed.failed());
        };
        let is_depth_img = entry
            .aspect
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
        let eff_dxgi = if desc.format == DxgiFormat::UNKNOWN {
            entry.desc.format
        } else {
            desc.format
        };
        let vk_fmt = if desc.format == DxgiFormat::UNKNOWN || is_depth_img {
            entry.vk_format
        } else {
            dxgi_to_vk_format(desc.format, false)
        };
        let aspect = resolve_image_aspect(entry.aspect, vk_fmt, desc.format, desc.plane_slice);
        let mip_count = if desc.mip_levels == 0 || desc.mip_levels == u32::MAX {
            vk::REMAINING_MIP_LEVELS
        } else {
            desc.mip_levels
        };
        let base_layer = if view_type == vk::ImageViewType::TYPE_3D {
            0
        } else {
            desc.first_array_slice
        };
        let layer_count = resolve_srv_layer_count(
            view_type,
            base_layer,
            desc.array_size,
            entry.desc.depth_or_array_size as u32,
        );
        let swizzle = decode_component_mapping(desc.component_mapping, aspect);
        let (vk_fmt, swizzle) = resolve_srv_format_and_swizzle(
            vk_fmt,
            eff_dxgi,
            self.device.has_maintenance5,
            swizzle,
        );

        match self.resources.get_or_create_image_view_with_min_lod(
            image,
            view_type,
            vk_fmt,
            aspect,
            desc.most_detailed_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            vk::ImageUsageFlags::SAMPLED,
            desc.resource_min_lod_clamp,
        ) {
            Ok(view) => {
                let src = Set0Src::Image { view, image_id: Some(image) };
                self.final_set_shows(heap, slot, &[Set0Write { binding: BIND_SAMPLED_IMAGE, elem: slot, src }])
            }
            Err(e) => {
                self.note_desc_fault(
                    DescFault::ImageViewFailed,
                    format_args!("write_srv_image slot={slot} fmt={vk_fmt:?} view_type={view_type:?}: {e}"),
                );
                self.null_for(heap, slot, DescFault::ImageViewFailed.failed())
            }
        }
    }

    /// True only when the slot now holds a live acceleration structure; without ray queries it stays as it is.
    pub fn write_srv_accel_struct(&self, heap: DescHeapHandle, slot: u32, tlas_gpu_va: u64) -> bool {
        let mut src = None;
        let plan = plan_accel_write(self.device.has_ray_query, slot, self.tlas_slots, || {
            src = self.accel_src(tlas_gpu_va);
            src.is_some()
        });
        let written = match plan {
            AccelPlan::Unsupported => return false,
            AccelPlan::Overflow => {
                self.note_desc_fault(
                    DescFault::TlasSlotOverflow,
                    format_args!("write_srv_accel_struct slot {slot} >= tlas_slots {}", self.tlas_slots),
                );
                self.null_for(heap, slot, DescFault::TlasSlotOverflow.failed())
            }
            AccelPlan::Unresolved => {
                self.note_desc_fault(
                    DescFault::TlasUnresolved,
                    format_args!("write_srv_accel_struct slot={slot} va={tlas_gpu_va:#x}"),
                );
                self.null_for(heap, slot, DescFault::TlasUnresolved.failed())
            }
            AccelPlan::Live => {
                let src = src.expect("a live plan resolved its source");
                self.final_set_shows(heap, slot, &[Set0Write { binding: BIND_TLAS, elem: slot, src }])
            }
        };
        written == ViewWrite::Written
    }

    pub fn write_uav_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferUavDesc,
    ) -> ViewWrite {
        if slot >= self.view_slots {
            self.note_desc_fault(
                DescFault::SlotOverflow,
                format_args!("write_uav_buffer slot {slot} >= view_slots {}", self.view_slots),
            );
            return DescFault::SlotOverflow.failed();
        }

        let Some(entry) = self.resources.get_buffer(buffer) else {
            self.note_desc_fault(
                DescFault::BufferMissing,
                format_args!("write_uav_buffer slot={slot} buffer={buffer:?}"),
            );
            return self.null_for(heap, slot, DescFault::BufferMissing.failed());
        };

        let is_raw = (desc.flags & 1) != 0;
        let is_typed =
            !is_raw && desc.structure_byte_stride == 0 && desc.format != DxgiFormat::UNKNOWN;
        if is_typed {
            let vk_fmt = dxgi_to_vk_format(desc.format, false);
            let bpe = dxgi_format_bytes(desc.format).max(1) as u64;
            let offset = desc.first_element.saturating_mul(bpe);
            if offset >= entry.desc.width {
                return self.final_set_clears(heap, slot);
            }
            let avail = entry.desc.width.saturating_sub(offset);
            // The title's own end: the memory behind it may be longer.
            let range = if desc.num_elements == 0 {
                avail
            } else {
                (desc.num_elements as u64).saturating_mul(bpe).min(avail)
            };
            if range == 0 {
                return self.final_set_clears(heap, slot);
            }
            return match self.texel_src(buffer, entry.gpu_va, entry.vk_size, vk_fmt, offset, range) {
                Ok(texel) => {
                    let (aligned_offset, buf_range) =
                        self.storage_range(entry.desc.width, offset, desc.num_elements, bpe);
                    let ssbo = self.buffer_src(
                        entry.buffer,
                        entry.gpu_va,
                        entry.vk_size,
                        aligned_offset,
                        buf_range.unwrap_or(0),
                    );
                    self.write_typed_view(heap, slot, texel, true, ssbo)
                }
                Err(e) => {
                    self.note_desc_fault(e.why(), format_args!("write_uav_buffer slot={slot} {e}"));
                    self.null_for(heap, slot, e.why().failed())
                }
            };
        }

        let elem_size = if desc.structure_byte_stride > 0 {
            desc.structure_byte_stride as u64
        } else if is_raw {
            4
        } else {
            dxgi_format_bytes(desc.format).max(4) as u64
        };
        let clamped_offset = desc
            .first_element
            .saturating_mul(elem_size)
            .min(entry.desc.width);
        let (aligned_offset, Some(range)) = self.storage_range(
            entry.desc.width,
            clamped_offset,
            desc.num_elements,
            elem_size,
        ) else {
            return self.final_set_clears(heap, slot);
        };
        let ssbo = self.buffer_src(entry.buffer, entry.gpu_va, entry.vk_size, aligned_offset, range);
        self.write_ssbo_view(heap, slot, ssbo)
    }

    pub fn write_uav_image(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageUavDesc,
    ) -> ViewWrite {
        if slot >= self.view_slots {
            self.note_desc_fault(
                DescFault::SlotOverflow,
                format_args!("write_uav_image slot {slot} >= view_slots {}", self.view_slots),
            );
            return DescFault::SlotOverflow.failed();
        }
        let Some(entry) = self.resources.get_image(image) else {
            self.note_desc_fault(
                DescFault::ImageMissing,
                format_args!("write_uav_image slot={slot} image={image:?}"),
            );
            return self.null_for(heap, slot, DescFault::ImageMissing.failed());
        };

        let Some(vk_view_type) = uav_dimension_to_vk(desc.dimension) else {
            self.note_desc_fault(
                DescFault::ImageViewFailed,
                format_args!("write_uav_image slot={slot} unsupported dimension={}", desc.dimension),
            );
            return self.null_for(heap, slot, DescFault::ImageViewFailed.failed());
        };
        let vk_fmt = if desc.format == DxgiFormat::UNKNOWN {
            entry.vk_format
        } else {
            dxgi_to_vk_format(
                desc.format,
                entry.aspect.contains(vk::ImageAspectFlags::DEPTH),
            )
        };
        let (view_type, base_layer, layer_count) = resolve_uav_view_layers(
            vk_view_type,
            desc.first_array_slice,
            desc.array_size,
        );
        let mip_depth = (u32::from(entry.desc.depth_or_array_size) >> desc.mip_slice.min(31)).max(1);
        let slice_3d = match resolve_uav_3d_slices(
            view_type,
            desc.first_array_slice,
            desc.array_size,
            mip_depth,
            self.device.has_image_sliced_view_3d,
        ) {
            Ok(slice_3d) => slice_3d,
            Err(why) => {
                self.note_desc_fault(
                    DescFault::ImageViewFailed,
                    format_args!(
                        "write_uav_image slot={slot} first_w={} w_size={} mip_depth={mip_depth}: {why}",
                        desc.first_array_slice, desc.array_size,
                    ),
                );
                return self.null_for(heap, slot, DescFault::ImageViewFailed.failed());
            }
        };
        let aspect = resolve_image_aspect(entry.aspect, vk_fmt, desc.format, desc.plane_slice);

        apply_uav_image_views(
            slot,
            image,
            entry.usage.contains(vk::ImageUsageFlags::SAMPLED),
            || {
                self.resources.get_or_create_image_view_with_slice(
                    image,
                    view_type,
                    vk_fmt,
                    aspect,
                    desc.mip_slice,
                    1,
                    base_layer,
                    layer_count,
                    vk::ComponentMapping::default(),
                    vk::ImageUsageFlags::STORAGE,
                    slice_3d,
                )
            },
            || {
                self.resources.get_or_create_image_view_with_usage(
                    image,
                    view_type,
                    vk_fmt,
                    aspect,
                    desc.mip_slice,
                    1,
                    base_layer,
                    layer_count,
                    vk::ComponentMapping::default(),
                    vk::ImageUsageFlags::SAMPLED,
                )
            },
            |writes| self.final_set_shows(heap, slot, writes),
            |failure| {
                match failure {
                    UavImageViewFailure::Storage(e) => self.note_desc_fault(
                        DescFault::ImageViewFailed,
                        format_args!("write_uav_image slot={slot} fmt={vk_fmt:?} view_type={view_type:?}: {e}"),
                    ),
                    UavImageViewFailure::SampledTwin(e) => self.note_desc_fault(
                        DescFault::ImageViewFailed,
                        format_args!("write_uav_image sampled twin slot={slot} fmt={vk_fmt:?}: {e}"),
                    ),
                }
                self.null_for(heap, slot, DescFault::ImageViewFailed.failed())
            },
        )
    }

    pub fn write_null_srv(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) {
        let _ = self.write_null_srv_checked(heap, slot, dimension, format);
    }

    pub fn write_null_srv_checked(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        _dimension: u32,
        _format: DxgiFormat,
    ) -> ViewWrite {
        if slot >= self.view_slots {
            self.note_desc_fault(
                DescFault::SlotOverflow,
                format_args!("write_null_srv slot {slot} >= view_slots {}", self.view_slots),
            );
            return DescFault::SlotOverflow.failed();
        }
        self.final_set_clears(heap, slot)
    }

    pub fn write_null_uav(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) {
        let _ = self.write_null_uav_checked(heap, slot, dimension, format);
    }

    pub fn write_null_uav_checked(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        _dimension: u32,
        _format: DxgiFormat,
    ) -> ViewWrite {
        if slot >= self.view_slots {
            self.note_desc_fault(
                DescFault::SlotOverflow,
                format_args!("write_null_uav slot {slot} >= view_slots {}", self.view_slots),
            );
            return DescFault::SlotOverflow.failed();
        }
        self.final_set_clears(heap, slot)
    }

    pub fn write_sampler(&self, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc) {
        let _ = self.write_sampler_checked(heap, slot, desc);
    }

    pub fn write_sampler_checked(&self, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc) -> ViewWrite {
        if slot >= self.sampler_slots {
            self.note_desc_fault(
                DescFault::SlotOverflow,
                format_args!("write_sampler slot {slot} >= sampler_slots {}", self.sampler_slots),
            );
            return DescFault::SlotOverflow.failed();
        }
        let (sampler, status) = pick_sampler(
            || self.get_or_create_sampler(desc),
            || self.get_or_create_sampler(&fallback_sampler_desc()),
            |e| {
                self.note_desc_fault(
                    DescFault::SamplerFailed,
                    format_args!("write_sampler slot={slot}: {e}"),
                )
            },
        );
        let Some(sampler) = sampler else { return status };
        let src = Set0Src::Sampler(sampler);
        match self.final_set_shows(heap, slot, &[Set0Write { binding: BIND_SAMPLER_HEAP, elem: slot, src }]) {
            ViewWrite::Written => status,
            failed => failed,
        }
    }
}

#[cfg(test)]
mod fault_tests {
    use super::*;

    #[test]
    fn every_fault_has_a_distinct_slot_and_text() {
        for (i, why) in DescFault::ALL.iter().enumerate() {
            assert_eq!(*why as usize, i);
            assert!(!why.what().is_empty());
        }
        let mut texts: Vec<_> = DescFault::ALL.iter().map(|w| w.what()).collect();
        texts.sort_unstable();
        texts.dedup();
        assert_eq!(texts.len(), DescFault::ALL.len());
    }

    #[test]
    fn faults_count_per_reason_and_warn_on_powers_of_two() {
        static FAULTS_UNDER_TEST: DescFaults = DescFaults::new("test.vk.desc");
        let faults = &FAULTS_UNDER_TEST;
        let mut warned = Vec::new();
        for _ in 0..9 {
            let n = faults.note(DescFault::ImageViewFailed);
            if should_warn_pow2(n) {
                warned.push(n);
            }
        }
        assert_eq!(faults.note(DescFault::CbvUnresolved), 1);
        assert_eq!(warned, [1, 2, 4, 8]);
        let counts = faults.snapshot();
        assert_eq!(counts[DescFault::ImageViewFailed as usize], 9);
        assert_eq!(counts[DescFault::CbvUnresolved as usize], 1);
        assert_eq!(counts.iter().sum::<u64>(), 10);
    }

    #[test]
    fn desc_faults_register_under_vk_desc_with_their_kind() {
        static REGISTERED: DescFaults = DescFaults::new("test.vk.desc.registry");
        for why in DescFault::ALL {
            REGISTERED.note(why);
        }
        let rows: Vec<_> = vesuvite_core::faults::snapshot()
            .into_iter()
            .filter(|r| r.subsystem == "test.vk.desc.registry")
            .collect();
        assert_eq!(rows.len(), DescFault::ALL.len());
        for why in DescFault::ALL {
            let row = rows.iter().find(|r| r.name == why.name()).expect("every reason is registered");
            assert_eq!((row.kind, row.what, row.count), (why.kind(), why.what(), 1));
        }
        assert_eq!(DescFault::HeapClamped.kind(), FaultKind::Count);
        assert_eq!(FAULTS.0[0].subsystem(), "vk.desc");
    }

    #[test]
    fn every_desc_fault_maps_to_one_view_fault() {
        let want = [
            (DescFault::SlotOverflow, ViewFault::SlotOutOfRange),
            (DescFault::HeapClamped, ViewFault::SlotOutOfRange),
            (DescFault::CbvUnresolved, ViewFault::CbvUnresolved),
            (DescFault::CbvOffVec4, ViewFault::CbvUnresolved),
            (DescFault::BufferMissing, ViewFault::BufferMissing),
            (DescFault::ImageMissing, ViewFault::ImageMissing),
            (DescFault::BufferViewFailed, ViewFault::ViewCreateFailed),
            (DescFault::ImageViewFailed, ViewFault::ViewCreateFailed),
            (DescFault::SamplerFailed, ViewFault::SamplerFailed),
            (DescFault::TlasUnresolved, ViewFault::TlasUnresolved),
            (DescFault::TlasSlotOverflow, ViewFault::SlotOutOfRange),
            (DescFault::TexelStartRefused, ViewFault::ViewCreateFailed),
        ];
        assert_eq!(want.map(|(why, _)| why), DescFault::ALL);
        for (why, fault) in want {
            assert_eq!(why.to_view_fault(), fault, "{why:?}");
            assert_eq!(why.failed(), ViewWrite::Failed(fault), "{why:?}");
        }
        let reached: std::collections::HashSet<ViewFault> = DescFault::ALL.iter().map(|w| w.to_view_fault()).collect();
        assert_eq!(reached.len(), 7, "every ViewFault is reachable from some DescFault");
    }

    #[test]
    fn checked_cbv_reports_cbv_unresolved_for_an_unmapped_address() {
        let unmapped = CbvDesc { buffer_location: 0xdead_0000, size_in_bytes: 256 };
        let plan = plan_cbv_write(3, 8, &unmapped, || None::<()>);
        assert_eq!(plan, CbvPlan::Unresolved);
        assert_eq!(plan.status(), ViewWrite::Failed(ViewFault::CbvUnresolved));

        let mapped = plan_cbv_write(3, 8, &unmapped, || Some(7u32));
        assert_eq!((mapped, mapped.status()), (CbvPlan::Live(7), ViewWrite::Written));

        let overflow = plan_cbv_write(8, 8, &unmapped, || -> Option<()> { panic!("an overflowing slot is never resolved") });
        assert_eq!(overflow.status(), ViewWrite::Failed(ViewFault::SlotOutOfRange));

        for empty in [CbvDesc { buffer_location: 0, size_in_bytes: 256 }, CbvDesc { buffer_location: 0x1000, size_in_bytes: 0 }] {
            let plan = plan_cbv_write(3, 8, &empty, || -> Option<()> { panic!("an empty view is never resolved") });
            assert_eq!(plan.status(), ViewWrite::Null);
        }
    }

    #[test]
    fn checked_sampler_reports_sampler_failed() {
        let mut noted = None;
        let (sampler, status) = pick_sampler(|| Err("bad desc"), || Ok(9u32), |e| noted = Some(e));
        assert_eq!((sampler, status), (Some(9), ViewWrite::Failed(ViewFault::SamplerFailed)));
        assert_eq!(noted, Some("bad desc"));

        let (sampler, status) = pick_sampler(|| Err("bad desc"), || Err("no fallback"), |_| {});
        assert_eq!((sampler, status), (None::<u32>, ViewWrite::Failed(ViewFault::SamplerFailed)));

        let (sampler, status) = pick_sampler::<u32, &str>(
            || Ok(4),
            || panic!("the fallback is only made after a failure"),
            |_| panic!("a made sampler notes no fault"),
        );
        assert_eq!((sampler, status), (Some(4), ViewWrite::Written));
    }

    #[test]
    fn public_snapshot_names_every_reason() {
        let snap = DescriptorManager::desc_write_faults();
        assert_eq!(snap.len(), DescFault::ALL.len());
        for ((text, _), why) in snap.iter().zip(DescFault::ALL) {
            assert_eq!(*text, why.what());
        }
    }

    #[test]
    fn only_a_structure_found_for_a_slot_there_is_becomes_live() {
        assert_eq!(plan_accel_write(true, 8, 8, || panic!("an overflowing slot is never looked up")), AccelPlan::Overflow);
        assert_eq!(plan_accel_write(true, u32::MAX, 8, || true), AccelPlan::Overflow);
        assert_eq!(plan_accel_write(true, 3, 8, || false), AccelPlan::Unresolved);
        assert_eq!(plan_accel_write(true, 7, 8, || true), AccelPlan::Live);
        assert_eq!(plan_accel_write(false, 0, 8, || true), AccelPlan::Unsupported);
    }

    #[test]
    fn null_accel_source_is_a_null_handle() {
        match Set0Src::null_accel() {
            Set0Src::Accel { handle, addr } => {
                assert_eq!(handle, vk::AccelerationStructureKHR::null());
                assert_eq!(addr, 0);
            }
            other => panic!("not an accel source: {other:?}"),
        }
    }
}
