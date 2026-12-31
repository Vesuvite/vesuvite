#[allow(unused_imports)]
use super::*;
use super::drawstat::WriteKind;

#[cfg(test)]
thread_local! {
    static TEST_BACKEND: std::cell::Cell<Option<&'static dyn vesuvite_gpu_abi::HostBackend>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(in crate::descriptor) struct TestBackendGuard(Option<&'static dyn vesuvite_gpu_abi::HostBackend>);

#[cfg(test)]
impl Drop for TestBackendGuard {
    fn drop(&mut self) {
        TEST_BACKEND.set(self.0);
    }
}

#[cfg(test)]
pub(in crate::descriptor) fn with_test_backend(backend: &'static dyn vesuvite_gpu_abi::HostBackend) -> TestBackendGuard {
    let prev = TEST_BACKEND.replace(Some(backend));
    TestBackendGuard(prev)
}

#[inline]
pub(in crate::descriptor) fn view_backend() -> Option<&'static dyn vesuvite_gpu_abi::HostBackend> {
    #[cfg(test)]
    if let Some(b) = TEST_BACKEND.get() {
        return Some(b);
    }
    crate::backend::backend()
}

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::{ResourceDesc, ViewFault, ViewWrite};
use vesuvite_shader::emit_spirv::HeapImageDims;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::descriptor) enum SlotMeta {
    Buffer { shift: u32, stride: u32, atomic: bool },
    Structure { atomic: bool },
    Image { words: [u32; 2], atomic: bool },
    Null { atomic: bool },
    Sampler,
}

impl SlotMeta {
    /// Of a constant view, which begins on its descriptor's first byte.
    pub(in crate::descriptor) const CONSTANTS: Self = Self::Buffer { shift: 0, stride: vesuvite_gpu_abi::CONSTANT_STRIDE, atomic: true };

    #[inline]
    pub(in crate::descriptor) const fn words(self) -> [u32; 2] {
        match self {
            Self::Buffer { shift, stride, .. } => [shift, stride],
            Self::Structure { .. } => [vesuvite_shader::emit::SHIFT_STRUCTURE, 0],
            Self::Image { words, .. } => words,
            Self::Null { .. } | Self::Sampler => HeapImageDims::NULL_WORDS,
        }
    }

    #[inline]
    pub(in crate::descriptor) const fn legacy_shift(self) -> u32 {
        match self {
            Self::Buffer { shift, .. } => shift,
            Self::Structure { .. } => vesuvite_shader::emit::SHIFT_STRUCTURE,
            Self::Image { .. } | Self::Null { .. } | Self::Sampler => 0,
        }
    }

    #[inline]
    pub(in crate::descriptor) const fn backend_written(self) -> bool {
        match self {
            Self::Buffer { atomic, .. } | Self::Structure { atomic } | Self::Image { atomic, .. } | Self::Null { atomic } => atomic,
            Self::Sampler => false,
        }
    }
}

/// The stride the slot lists' shaders find for `view`, of memory.
pub(crate) fn stride_today(view: &View) -> u32 {
    match view {
        View::Constant(..) => SlotMeta::CONSTANTS.words()[1],
        _ => view_stride(view).unwrap_or(0),
    }
}

#[derive(Clone)]
pub(in crate::descriptor) struct MadeView {
    pub(in crate::descriptor) kept: Kept,
    pub(in crate::descriptor) meta: SlotMeta,
}

fn clamped_span(first: u32, count: u32, total: u32) -> Option<u32> {
    if first >= total {
        return None;
    }
    let remaining = total - first;
    let span = if count == 0 || count == u32::MAX { remaining } else { count.min(remaining) };
    (span > 0).then_some(span)
}

fn mip_extent(size: u32, mip: u32) -> u32 {
    (size >> mip.min(31)).max(1)
}

/// RDNA2 `SQ_IMG_RSRC_WORD3.LAST_LEVEL` of a 2D_MSAA(_ARRAY) image holds `log2(samples)` with `BASE_LEVEL = 0`.
fn msaa_last_level(base: &ResourceDesc) -> Option<u32> {
    let samples = base.sample_desc.count;
    (samples.is_power_of_two() && samples <= 16).then(|| samples.trailing_zeros())
}

pub(in crate::descriptor) fn pack_srv_image_dims(base: &ResourceDesc, desc: &ImageSrvDesc) -> Option<[u32; 2]> {
    let img_w = u32::try_from(base.width).ok().filter(|&w| w > 0)?;
    let img_layers = u32::from(base.depth_or_array_size);
    if img_layers == 0 {
        return None;
    }
    let img_mips = vesuvite_gpu_abi::effective_mip_levels(base);
    let mip_range = |mip: u32, count: u32| -> Option<(u32, u32)> {
        let levels = clamped_span(mip, count, img_mips)?;
        Some((mip, mip.checked_add(levels - 1)?))
    };
    let (width, height, depth, base_level, last_level, hw_type) = match desc.dimension {
        2 => {
            let (base_level, last_level) = mip_range(desc.most_detailed_mip, desc.mip_levels)?;
            (img_w, 1, 1, base_level, last_level, HeapImageDims::HW_TYPE_1D)
        }
        3 => {
            // RDNA2 SQ_RSRC_IMG_1D_ARRAY encodes last slice in DEPTH with height = 1 (ISA Table 45).
            let (base_level, last_level) = mip_range(desc.most_detailed_mip, desc.mip_levels)?;
            let layers = clamped_span(desc.first_array_slice, desc.array_size, img_layers)?;
            (img_w, 1, layers, base_level, last_level, HeapImageDims::HW_TYPE_1D_ARRAY)
        }
        4 => {
            let img_h = (base.height > 0).then_some(base.height)?;
            let (base_level, last_level) = mip_range(desc.most_detailed_mip, desc.mip_levels)?;
            (img_w, img_h, 1, base_level, last_level, HeapImageDims::HW_TYPE_2D)
        }
        5 => {
            let img_h = (base.height > 0).then_some(base.height)?;
            let (base_level, last_level) = mip_range(desc.most_detailed_mip, desc.mip_levels)?;
            let layers = clamped_span(desc.first_array_slice, desc.array_size, img_layers)?;
            (img_w, img_h, layers, base_level, last_level, HeapImageDims::HW_TYPE_2D_ARRAY)
        }
        6 => {
            let img_h = (base.height > 0).then_some(base.height)?;
            (img_w, img_h, 1, 0, msaa_last_level(base)?, HeapImageDims::HW_TYPE_2D_MSAA)
        }
        7 => {
            let img_h = (base.height > 0).then_some(base.height)?;
            let layers = clamped_span(desc.first_array_slice, desc.array_size, img_layers)?;
            (img_w, img_h, layers, 0, msaa_last_level(base)?, HeapImageDims::HW_TYPE_2D_MSAA_ARRAY)
        }
        8 => {
            let img_h = (base.height > 0).then_some(base.height)?;
            let (base_level, last_level) = mip_range(desc.most_detailed_mip, desc.mip_levels)?;
            (img_w, img_h, img_layers, base_level, last_level, HeapImageDims::HW_TYPE_3D)
        }
        9 => {
            // RDNA2 SQ_RSRC_IMG_CUBE encodes total 2D cube faces in DEPTH (`depth = 6` for single cube).
            let img_h = (base.height > 0).then_some(base.height)?;
            let (base_level, last_level) = mip_range(desc.most_detailed_mip, desc.mip_levels)?;
            if img_layers < 6 {
                return None;
            }
            (img_w, img_h, 6, base_level, last_level, HeapImageDims::HW_TYPE_CUBE)
        }
        10 => {
            let img_h = (base.height > 0).then_some(base.height)?;
            let (base_level, last_level) = mip_range(desc.most_detailed_mip, desc.mip_levels)?;
            if desc.first_array_slice >= img_layers {
                return None;
            }
            let remaining = img_layers - desc.first_array_slice;
            let faces = if desc.array_size == 0 || desc.array_size == u32::MAX {
                remaining
            } else if let Some(n) = desc.array_size.checked_mul(6).filter(|&n| n <= remaining) {
                n
            } else {
                desc.array_size.min(remaining)
            };
            if faces < 6 {
                return None;
            }
            (img_w, img_h, faces, base_level, last_level, HeapImageDims::HW_TYPE_CUBE)
        }
        _ => return None,
    };
    HeapImageDims::pack_raw(width, height, depth, base_level, last_level, hw_type).ok()
}

pub(in crate::descriptor) fn pack_uav_image_dims(base: &ResourceDesc, desc: &ImageUavDesc) -> Option<[u32; 2]> {
    let img_w = u32::try_from(base.width).ok().filter(|&w| w > 0)?;
    let img_layers = u32::from(base.depth_or_array_size);
    if img_layers == 0 {
        return None;
    }
    let img_mips = vesuvite_gpu_abi::effective_mip_levels(base);
    let (width, height, depth, base_level, last_level, hw_type) = match desc.dimension {
        2 => {
            if desc.mip_slice >= img_mips {
                return None;
            }
            (img_w, 1, 1, desc.mip_slice, desc.mip_slice, HeapImageDims::HW_TYPE_1D)
        }
        3 => {
            if desc.mip_slice >= img_mips {
                return None;
            }
            let layers = clamped_span(desc.first_array_slice, desc.array_size, img_layers)?;
            (img_w, 1, layers, desc.mip_slice, desc.mip_slice, HeapImageDims::HW_TYPE_1D_ARRAY)
        }
        4 => {
            let img_h = (base.height > 0).then_some(base.height)?;
            if desc.mip_slice >= img_mips {
                return None;
            }
            (img_w, img_h, 1, desc.mip_slice, desc.mip_slice, HeapImageDims::HW_TYPE_2D)
        }
        5 => {
            let img_h = (base.height > 0).then_some(base.height)?;
            if desc.mip_slice >= img_mips {
                return None;
            }
            let layers = clamped_span(desc.first_array_slice, desc.array_size, img_layers)?;
            (img_w, img_h, layers, desc.mip_slice, desc.mip_slice, HeapImageDims::HW_TYPE_2D_ARRAY)
        }
        6 => {
            let img_h = (base.height > 0).then_some(base.height)?;
            (img_w, img_h, 1, 0, msaa_last_level(base)?, HeapImageDims::HW_TYPE_2D_MSAA)
        }
        7 => {
            let img_h = (base.height > 0).then_some(base.height)?;
            let layers = clamped_span(desc.first_array_slice, desc.array_size, img_layers)?;
            (img_w, img_h, layers, 0, msaa_last_level(base)?, HeapImageDims::HW_TYPE_2D_MSAA_ARRAY)
        }
        8 => {
            let img_h = (base.height > 0).then_some(base.height)?;
            if desc.mip_slice >= img_mips {
                return None;
            }
            let mip_depth = mip_extent(img_layers, desc.mip_slice);
            let slices = clamped_span(desc.first_array_slice, desc.array_size, mip_depth)?;
            (img_w, img_h, slices, desc.mip_slice, desc.mip_slice, HeapImageDims::HW_TYPE_3D)
        }
        _ => return None,
    };
    HeapImageDims::pack_raw(width, height, depth, base_level, last_level, hw_type).ok()
}

static VIEW_WRITE_REJECTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static VIEW_WRITE_WARNED: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);

static FAULT_SLOT_OUT_OF_RANGE: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.desc", "slot_out_of_range").what("Descriptor view write refused: slot outside the heap");
static FAULT_BUFFER_MISSING: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.desc", "buffer_missing").what("Descriptor view write refused: buffer no longer exists");
static FAULT_IMAGE_MISSING: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.desc", "image_missing").what("Descriptor view write refused: image no longer exists");
static FAULT_VIEW_CREATE_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.desc", "view_create_failed").what("Descriptor view write refused: the view could not be created");
static FAULT_SAMPLER_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.desc", "sampler_failed").what("Descriptor view write refused: the sampler could not be created");
static FAULT_CBV_UNRESOLVED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.desc", "cbv_unresolved").what("Descriptor view write refused: constant buffer address did not resolve");
static FAULT_TLAS_UNRESOLVED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.desc", "tlas_unresolved").what("Descriptor view write refused: acceleration structure did not resolve");

pub(super) fn view_fault_counter(fault: ViewFault) -> &'static FaultCounter {
    match fault {
        ViewFault::SlotOutOfRange => &FAULT_SLOT_OUT_OF_RANGE,
        ViewFault::BufferMissing => &FAULT_BUFFER_MISSING,
        ViewFault::ImageMissing => &FAULT_IMAGE_MISSING,
        ViewFault::ViewCreateFailed => &FAULT_VIEW_CREATE_FAILED,
        ViewFault::SamplerFailed => &FAULT_SAMPLER_FAILED,
        ViewFault::CbvUnresolved => &FAULT_CBV_UNRESOLVED,
        ViewFault::TlasUnresolved => &FAULT_TLAS_UNRESOLVED,
    }
}

#[cfg(test)]
pub(super) fn view_write_rejected_count() -> u64 {
    VIEW_WRITE_REJECTED.load(Relaxed)
}

fn write_kind_bit(kind: WriteKind) -> u16 {
    1u16 << (kind as u8)
}

/// Whether a backend may leave this kind's write `Unchecked`: only kinds whose `*_checked` default wraps the unchecked call.
fn unchecked_is_accepted(kind: WriteKind) -> bool {
    matches!(kind, WriteKind::Cbv | WriteKind::NullSrv | WriteKind::NullUav | WriteKind::NullSlot | WriteKind::Sampler)
}

pub(super) fn view_write_accepted(kind: WriteKind, status: ViewWrite) -> bool {
    match status {
        ViewWrite::Written | ViewWrite::Null => {
            super::drawstat::note_kind(kind);
            return true;
        }
        ViewWrite::Unchecked if unchecked_is_accepted(kind) => {
            super::drawstat::note_kind(kind);
            return true;
        }
        ViewWrite::Failed(fault) => {
            // Backend-only total: the layer's own refusals never reach here.
            REFUSED_VIEWS.hit();
            view_fault_counter(fault).hit();
        }
        ViewWrite::Unchecked => {}
    }
    VIEW_WRITE_REJECTED.fetch_add(1, Relaxed);
    let bit = write_kind_bit(kind);
    if (VIEW_WRITE_WARNED.fetch_or(bit, Relaxed) & bit) == 0 {
        tracing::warn!(kind = kind.name(), ?status, "descriptor view write rejected, leaving slot dirty for retry (said once per kind)");
    }
    false
}

pub(super) fn write_cbv_accepted(b: &dyn vesuvite_gpu_abi::HostBackend, heap: DescHeapHandle, slot: u32, desc: &CbvDesc) -> bool {
    view_write_accepted(WriteKind::Cbv, b.write_cbv_checked(heap, slot, desc))
}

fn write_sampler_accepted(b: &dyn vesuvite_gpu_abi::HostBackend, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc) -> bool {
    view_write_accepted(WriteKind::Sampler, b.write_sampler_checked(heap, slot, desc))
}

#[inline]
fn srv_image_fits(image: ImageId, desc: &mut ImageSrvDesc, casts: &[u32]) -> bool {
    fits(image, &mut desc.format, false, casts) && in_texture_srv(image, desc)
}

#[inline]
fn uav_image_fits(image: ImageId, desc: &mut ImageUavDesc) -> bool {
    fits(image, &mut desc.format, true, &[]) && in_texture_uav(image, desc)
}

fn reject_image_dims(kind: WriteKind, slot: u32, image: ImageId, base: &ResourceDesc, dimension: u32) {
    let fault = if base.width == 0 || base.depth_or_array_size == 0 {
        ViewFault::ImageMissing
    } else {
        ViewFault::ViewCreateFailed
    };
    let count = view_fault_counter(fault).hit();
    VIEW_WRITE_REJECTED.fetch_add(1, Relaxed);
    if should_warn_pow2(count) {
        tracing::warn!(
            kind = kind.name(),
            slot,
            ?image,
            ?fault,
            dimension,
            width = base.width,
            height = base.height,
            depth_or_array_size = base.depth_or_array_size,
            mip_levels = base.mip_levels,
            samples = base.sample_desc.count,
            count,
            "descriptor image view rejected before commit: unrepresentable view shape or missing image metadata",
        );
    }
}

pub(super) fn resolve_srv_image(
    kind: WriteKind,
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    slot: u32,
    image: ImageId,
    words: Option<&[u32; 10]>,
    casts: &[u32],
) -> Option<(ImageSrvDesc, [u32; 2])> {
    let base = backend.image_desc(image);
    let mut desc = image_srv_desc_for(&base, words);
    let Some(meta) = pack_srv_image_dims(&base, &desc) else {
        reject_image_dims(kind, slot, image, &base, desc.dimension);
        return None;
    };
    if !srv_image_fits(image, &mut desc, casts) {
        return None;
    }
    debug_assert!(HeapImageDims::is_image(meta));
    Some((desc, meta))
}

pub(super) fn resolve_uav_image(
    slot: u32,
    image: ImageId,
    base: &ResourceDesc,
    mut desc: ImageUavDesc,
) -> Option<(ImageUavDesc, [u32; 2])> {
    let Some(meta) = pack_uav_image_dims(base, &desc) else {
        reject_image_dims(WriteKind::UavImage, slot, image, base, desc.dimension);
        return None;
    };
    if !uav_image_fits(image, &mut desc) {
        return None;
    }
    debug_assert!(HeapImageDims::is_image(meta));
    Some((desc, meta))
}

pub(in crate::descriptor) fn write_event_srv_image_meta(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    heap: DescHeapHandle,
    slot: u32,
    image: ImageId,
    words: &[u32; 10],
) -> Option<[u32; 2]> {
    let (desc, meta) = resolve_srv_image(WriteKind::EventSrvImage, backend, slot, image, Some(words), &[])?;
    if !view_write_accepted(
        WriteKind::EventSrvImage,
        backend.write_srv_image_with_meta(heap, slot, image, &desc, meta),
    ) {
        return None;
    }
    crate::shows::wrote_image(slot as usize, Some(image), "placed");
    Some(meta)
}

pub(super) fn make_event_meta(
    view: &View,
    heap: DescHeapHandle,
    slot: u32,
) -> Option<(MadeView, Arc<crate::texevents::Hosted>)> {
    make_event_found_meta(heap, slot, crate::texevents::lookup(view))
}

pub(super) fn make_event_found_meta(
    heap: DescHeapHandle,
    slot: u32,
    found: Result<(Arc<crate::texevents::Hosted>, [u32; 10]), crate::texevents::Miss>,
) -> Option<(MadeView, Arc<crate::texevents::Hosted>)> {
    let backend = view_backend()?;
    let (hosted, words) = found.ok()?;
    let image = *hosted.texture(crate::texevents::Maker::Slot)?;
    let packed = write_event_srv_image_meta(backend, heap, slot, image, &words)?;
    let made = MadeView {
        kept: Some(KeptResource::Event(image, hosted.clone())),
        meta: SlotMeta::Image { words: packed, atomic: true },
    };
    Some((made, hosted))
}

pub(in crate::descriptor) fn make_meta(view: &View, heap: DescHeapHandle, slot: u32) -> Option<MadeView> {
    make_inner_meta(view, heap, slot)
}

pub(in crate::descriptor) fn make_placed_meta(
    resolved: PlacedView,
    heap: DescHeapHandle,
    slot: u32,
) -> Option<MadeView> {
    let mut made = make_inner_meta(resolved.view(), heap, slot)?;
    if let Some(KeptResource::Texture(_, ref mut guard)) = made.kept {
        *guard = resolved.guard().cloned();
    }
    Some(made)
}

pub(super) fn make_inner_meta(
    view: &View,
    heap: DescHeapHandle,
    slot: u32,
) -> Option<MadeView> {
    let backend = view_backend()?;
    match view {
        View::Constant(addr, size) => {
            let bytes = constant_bytes(*size);
            if let Some(shadow) = crate::shadow::find(*addr, u64::from(*size)) {
                if let Some(gpu) = constant_place(&shadow, *addr, *size) {
                    if !write_cbv_accepted(backend, heap, slot, &CbvDesc { buffer_location: gpu, size_in_bytes: bytes }) {
                        return None;
                    }
                    return Some(MadeView {
                        kept: Some(KeptResource::Buffer(KeptBuffer::new(shadow.buffer))),
                        meta: SlotMeta::CONSTANTS,
                    });
                }
            }
            let raw = backend
                .create_buffer(vesuvite_gpu_abi::MemoryKind::Upload, MemoryPool::Upload, u64::from(bytes), false, false)
                .ok()?;
            let Some(ptr) = backend.buffer_mapped_ptr(raw) else {
                backend.destroy_buffer(raw);
                return None;
            };
            let copy_len = constants_read(*size);
            let ok = unsafe {
                std::ptr::write_bytes(ptr, 0, bytes as usize);
                let dst = std::slice::from_raw_parts_mut(ptr, copy_len);
                copy_constants(*addr, *size, dst)
            };
            if !ok {
                backend.destroy_buffer(raw);
                return None;
            }
            crate::packets::check::constants_copied(*addr, copy_len);
            let gpu = backend.buffer_gpu_address(raw);
            if !write_cbv_accepted(backend, heap, slot, &CbvDesc { buffer_location: gpu, size_in_bytes: bytes }) {
                backend.destroy_buffer(raw);
                return None;
            }
            Some(MadeView {
                kept: Some(KeptResource::Owned(crate::host::OwnedBuffer::new(raw))),
                meta: SlotMeta::CONSTANTS,
            })
        }
        View::Sampler(words) => {
            let desc = SamplerDesc {
                filter: words[0],
                address_u: words[1],
                address_v: words[2],
                address_w: words[3],
                mip_lod_bias: f32::from_bits(words[4]),
                max_anisotropy: words[5],
                comparison_func: words[6],
                border_color: [
                    f32::from_bits(words[7]),
                    f32::from_bits(words[8]),
                    f32::from_bits(words[9]),
                    f32::from_bits(words[10]),
                ],
                min_lod: f32::from_bits(words[11]),
                max_lod: f32::from_bits(words[12]),
            };
            write_sampler_accepted(backend, heap, slot, &desc).then_some(MadeView { kept: None, meta: SlotMeta::Sampler })
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            write_sampler_accepted(backend, heap, slot, &desc).then_some(MadeView { kept: None, meta: SlotMeta::Sampler })
        }
        View::Shader(r, desc_words) => {
            if let Some(va) = crate::descriptor::structure_address(view) {
                return crate::descriptor::host::structure_kept(
                    crate::rt::show(va, heap, slot).map(|b| KeptResource::Buffer(KeptBuffer::new(b))),
                )
                .map(|(kept, _)| MadeView { kept, meta: SlotMeta::Structure { atomic: true } });
            }
            let resource = *r as crate::object::This;
            let side = TextureSide::of(view, false);
            if side.copy.is_some() {
                srv_side_on(backend, &side, desc_words.as_ref(), heap, slot)
            } else if let (Some((data, len)), Some(_)) = (crate::resource::buffer_bytes(resource), desc_words) {
                buffer_view_meta(view, data as u64, len, heap, slot)
            } else {
                None
            }
        }
        View::Unordered(r, _, desc_words) => {
            let resource = *r as crate::object::This;
            let Some((texture, twins)) = crate::resource::host_side(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc_words) {
                    (Some((data, len)), Some(_)) => buffer_view_meta(view, data as u64, len, heap, slot),
                    _ => None,
                };
            };
            uav_texture_on(backend, &texture, twins.as_deref(), desc_words.as_ref(), heap, slot)
        }
        View::Placed(unordered, resource, desc) => {
            if crate::texevents::takes(view) {
                return make_event_meta(view, heap, slot).map(|(made, _)| made);
            }
            if let Some(resolved) = placed_texture_with(view, true) {
                return make_placed_meta(resolved, heap, slot);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                if *unordered {
                    let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                    let words: Option<[u32; 10]> = desc[..10].try_into().ok();
                    let (tex, guard) = match crate::resource::target_at(address) {
                        Some(tex) => (tex, None),
                        None => {
                            let guard = crate::resource::texture_at(address, resource)?;
                            (guard.this(), Some(guard))
                        }
                    };
                    let resolved = PlacedView { view: View::Unordered(tex as usize, 0, words), guard };
                    return make_placed_meta(resolved, heap, slot);
                }
                return None;
            }
            let (address, len) = buffer_extent(view)?;
            buffer_view_meta(view, address, len, heap, slot)
        }
    }
}

/// The shader view `words` of a title texture on the host image that has what it names.
fn srv_side_on(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    side: &TextureSide,
    words: Option<&[u32; 10]>,
    heap: DescHeapHandle,
    slot: u32,
) -> Option<MadeView> {
    let shown = Arc::clone(side.shown()?);
    srv_texture_on(backend, shown, side.words_on_shown(words).as_ref(), heap, slot)
}

pub(in crate::descriptor) fn srv_texture_on(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    copy: Arc<crate::resource::HostTexture>,
    words: Option<&[u32; 10]>,
    heap: DescHeapHandle,
    slot: u32,
) -> Option<MadeView> {
    let image = copy.image;
    let (img_desc, meta) = resolve_srv_image(WriteKind::SrvImage, backend, slot, image, words, copy.casts())?;
    if !view_write_accepted(
        WriteKind::SrvImage,
        backend.write_srv_image_with_meta(heap, slot, image, &img_desc, meta),
    ) {
        return None;
    }
    crate::shows::wrote_image(slot as usize, Some(image), "srv");
    Some(MadeView {
        kept: Some(KeptResource::Texture(copy, None)),
        meta: SlotMeta::Image { words: meta, atomic: true },
    })
}

/// The image a writable view writes, of those a title texture has on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WrittenOf {
    Texture,
    ColourTwin,
    PlaneTwin,
}

/// The image that a writable view `words` of `texture` writes, and the view on it: the colour twin if the view fits it, else the depth plane's, else the texture itself. Reads only: today's making marks the twin afterwards ([`uav_texture_on`]).
pub(in crate::descriptor) fn written_image(
    texture: &Arc<crate::resource::HostTexture>,
    twin: Option<&crate::resource::Twin>,
    words: Option<&[u32; 10]>,
) -> (WrittenOf, Arc<crate::resource::HostTexture>, ImageUavDesc) {
    let twins = twin.map(|t| [(WrittenOf::ColourTwin, Some(&t.colour)), (WrittenOf::PlaneTwin, t.plane.as_ref())]);
    twins
        .into_iter()
        .flatten()
        .find_map(|(of, image)| Some((of, Arc::clone(image?), twin_uav(image?.image, words)?)))
        .unwrap_or_else(|| (WrittenOf::Texture, Arc::clone(texture), image_uav_desc(texture.image, words)))
}

fn uav_texture_on(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    texture: &Arc<crate::resource::HostTexture>,
    twins: Option<&crate::resource::Twin>,
    words: Option<&[u32; 10]>,
    heap: DescHeapHandle,
    slot: u32,
) -> Option<MadeView> {
    let (_, image, desc) = written_image(texture, twins, words);
    if let Some(twins) = twins {
        twins.note_written_by_views(image.image);
    }
    uav_image_on(backend, image, desc, heap, slot)
}

/// The writable view `desc` of the host image `owner`, which the slot holds.
pub(in crate::descriptor) fn uav_image_on(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    owner: Arc<crate::resource::HostTexture>,
    desc: ImageUavDesc,
    heap: DescHeapHandle,
    slot: u32,
) -> Option<MadeView> {
    let base = backend.image_desc(owner.image);
    let image = owner.image;
    let (img_desc, meta) = resolve_uav_image(slot, image, &base, desc)?;
    if !view_write_accepted(
        WriteKind::UavImage,
        backend.write_uav_image_with_meta(heap, slot, image, &img_desc, meta),
    ) {
        return None;
    }
    crate::shows::wrote_image(slot as usize, Some(image), "uav");
    Some(MadeView {
        kept: Some(KeptResource::Texture(owner, None)),
        meta: SlotMeta::Image { words: meta, atomic: true },
    })
}

/// The component mapping of a sampled view the title's `words` describe.
pub(crate) fn view_component_mapping(words: Option<&[u32; 10]>) -> ComponentMapping {
    words.map(|w| w[2]).filter(|&m| m != 0).map_or(ComponentMapping::DEFAULT, ComponentMapping)
}

fn image_srv_desc_for(base: &ResourceDesc, words: Option<&[u32; 10]>) -> ImageSrvDesc {
    if let Some(w) = words {
        let format = DxgiFormat(crate::resource::pc_format(w[0]));
        let dimension = w[1];
        let component_mapping = view_component_mapping(words);
        // D3D12_SHADER_RESOURCE_VIEW_DESC union starts at w[4] after 4-byte padding at w[3].
        let (most_detailed_mip, mip_levels, first_array_slice, array_size, plane_slice, min_lod) = match dimension {
            2 | 8 => (w[4], w[5], 0, 1, 0, f32::from_bits(w[6])),
            9 => (w[4], w[5], 0, 6, 0, f32::from_bits(w[6])),
            3 | 10 => (w[4], w[5], w[6], w[7], 0, f32::from_bits(w[8])),
            4 => (w[4], w[5], 0, 1, w[6], f32::from_bits(w[7])),
            5 => (w[4], w[5], w[6], w[7], w[8], f32::from_bits(w[9])),
            6 => (0, 1, 0, 1, 0, 0.0),
            7 => (0, 1, w[4], w[5], 0, 0.0),
            _ => (w[4], w[5], w[6], w[7], w[8], f32::from_bits(w[9])),
        };
        ImageSrvDesc {
            format,
            dimension,
            component_mapping,
            most_detailed_mip,
            mip_levels,
            first_array_slice,
            array_size: if array_size == u32::MAX { u32::MAX } else { array_size.max(1) },
            plane_slice,
            resource_min_lod_clamp: min_lod,
        }
    } else {
        let dimension = match base.dimension {
            2 => if base.depth_or_array_size > 1 { 3 } else { 2 },
            3 => if base.sample_desc.count > 1 {
                if base.depth_or_array_size > 1 { 7 } else { 6 }
            } else if base.depth_or_array_size > 1 {
                5
            } else {
                4
            },
            4 => 8,
            _ => 0,
        };
        ImageSrvDesc {
            format: base.format,
            dimension,
            component_mapping: ComponentMapping::DEFAULT,
            most_detailed_mip: 0,
            mip_levels: u32::from(base.mip_levels).max(1),
            first_array_slice: 0,
            array_size: u32::from(base.depth_or_array_size).max(1),
            plane_slice: 0,
            resource_min_lod_clamp: 0.0,
        }
    }
}

pub(super) fn image_uav_desc_for(base: &ResourceDesc, words: Option<&[u32; 10]>) -> ImageUavDesc {
    if let Some(w) = words {
        let format = DxgiFormat(crate::resource::pc_format(w[0]));
        let dimension = w[1];
        // D3D12_UNORDERED_ACCESS_VIEW_DESC union starts at w[2].
        let (mip_slice, first_array_slice, array_size, plane_slice) = match dimension {
            2 => (w[2], 0, 1, 0),
            3 | 8 => (w[2], w[3], w[4], 0),
            4 => (w[2], 0, 1, w[3]),
            5 => (w[2], w[3], w[4], w[5]),
            6 => (0, 0, 1, 0),
            7 => (0, w[2], w[3], 0),
            _ => (w[2], w[3], w[4], w[5]),
        };
        ImageUavDesc {
            format,
            dimension,
            mip_slice,
            first_array_slice,
            array_size: if array_size == u32::MAX { u32::MAX } else { array_size.max(1) },
            plane_slice,
        }
    } else {
        let dimension = match base.dimension {
            2 => if base.depth_or_array_size > 1 { 3 } else { 2 },
            3 => if base.sample_desc.count > 1 {
                if base.depth_or_array_size > 1 { 7 } else { 6 }
            } else if base.depth_or_array_size > 1 {
                5
            } else {
                4
            },
            4 => 8,
            _ => 0,
        };
        ImageUavDesc {
            format: base.format,
            dimension,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: u32::from(base.depth_or_array_size).max(1),
            plane_slice: 0,
        }
    }
}

pub(super) fn image_uav_desc(image: ImageId, words: Option<&[u32; 10]>) -> ImageUavDesc {
    let base = view_backend().map(|b| b.image_desc(image)).unwrap_or_default();
    image_uav_desc_for(&base, words)
}

#[cfg(test)]
mod heap_image_dims_tests;
