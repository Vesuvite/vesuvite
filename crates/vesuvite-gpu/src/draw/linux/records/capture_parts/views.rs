//! The buffer or image a view shows, noted for a recording for replay: its bytes, or its mips and layers; or why it cannot be kept.

use vesuvite_gpu_abi::BufferId;

use super::{CaptureSourceMode, push_mc_unsupported};
use crate::host::HostList;

/// Notes the image of `side` that a view with `words` shows, whole as the title made it. `default_format`: of the title's texture, for a view without a format of its own.
#[allow(clippy::too_many_arguments)]
pub(in crate::draw::linux) fn mc_record_image(
    mut image_desc: impl FnMut(vesuvite_gpu_abi::ImageId) -> vesuvite_gpu_abi::ResourceDesc,
    list: &HostList,
    side: &crate::descriptor::host::TextureSide,
    guard: Option<&crate::resource::PlacedRef>,
    words: Option<&[u32; 10]>,
    is_uav: bool,
    title_va: u64,
    default_format: impl FnOnce() -> Option<u32>,
    source: vesuvite_perf_format::v1::BindingSourceKind,
    bump_uav_gen: bool,
    stage_kind: vesuvite_perf_format::v1::ShaderStageKind,
    root_slot: u32,
    k: u32,
    plan: &mut crate::host::micro_capture::ObservedBindPlan,
) {
    use crate::host::micro_capture::{CapturedTexture, ObservedTextureBinding};
    use vesuvite_perf_format::v1::UnsupportedBindingReason;

    let Some(copy) = side.copy.clone() else {
        push_mc_unsupported(
            plan,
            stage_kind,
            source,
            root_slot,
            k,
            UnsupportedBindingReason::UnresolvedBacking,
            title_va,
            0,
            0,
            0,
            "missing_image_copy",
        );
        return;
    };
    if is_uav && bump_uav_gen {
        copy.bump_mutation_gen();
    }
    let (capture_copy, base, range_result, force_plane_zero) = if is_uav
        && let Some(twin) = side.twin.as_deref()
    {
        match mc_select_twin_uav(twin, words, &mut image_desc) {
            Ok((twin_copy, twin_base, twin_words, effective_fmt)) => {
                if bump_uav_gen {
                    twin_copy.bump_mutation_gen();
                }
                let range = mc_image_subresource_range(
                    &twin_base,
                    true,
                    twin_words.as_ref(),
                    twin_copy.casts(),
                    Some(effective_fmt),
                );
                (twin_copy, twin_base, range, true)
            }
            Err(err) => {
                let base = image_desc(copy.image);
                (copy, base, Err(err), false)
            }
        }
    } else {
        let base = image_desc(copy.image);
        let default_view_fmt = if words.is_none_or(|w| crate::resource::pc_format(w[0]) == 0) && crate::resource::is_typeless(base.format.0) { default_format() } else { None };
        let range = mc_image_subresource_range(&base, is_uav, words, copy.casts(), default_view_fmt);
        (copy, base, range, false)
    };
    match range_result {
        Ok((first_mip, mip_count, first_slice, slice_count, plane, view_dxgi_format)) => {
            list.retain_arc(&capture_copy);
            if let Some(guard) = guard {
                list.retain_arc(guard.as_arc());
            }
            plan.textures.push(ObservedTextureBinding {
                stage: stage_kind,
                source,
                root_slot,
                table_slot_offset: k,
                writable_uav: is_uav,
                title_gpu_va: title_va,
                texture: CapturedTexture::Host(capture_copy),
                first_mip,
                mip_count,
                first_slice,
                slice_count,
                plane: if force_plane_zero { 0 } else { plane },
                metadata_only: false,
                view_dxgi_format,
                component_mapping: if is_uav { 0 } else { crate::descriptor::host::view_component_mapping(words).0 },
            });
        }
        Err((reason, detail)) => {
            let reported_fmt = words
                .map(|w| crate::resource::pc_format(w[0]))
                .filter(|&f| f != 0)
                .unwrap_or(base.format.0);
            push_mc_unsupported(
                plan,
                stage_kind,
                source,
                root_slot,
                k,
                reason,
                title_va,
                0,
                reported_fmt,
                base.sample_desc.count,
                detail,
            );
        }
    }
}

/// A texture-event registry texture shown by a table slot: captured only when already made and drained, never made here.
#[allow(clippy::too_many_arguments)]
pub(in crate::draw::linux) fn mc_record_texevent_binding(
    image_desc: impl FnOnce(vesuvite_gpu_abi::ImageId) -> vesuvite_gpu_abi::ResourceDesc,
    list: &HostList,
    found: Option<(&std::sync::Arc<crate::texevents::Hosted>, &[u32; 10])>,
    title_va: u64,
    source_mode: CaptureSourceMode,
    stage_kind: vesuvite_perf_format::v1::ShaderStageKind,
    root_slot: u32,
    k: u32,
    plan: &mut crate::host::micro_capture::ObservedBindPlan,
) {
    use crate::host::micro_capture::{CapturedTexture, ObservedTextureBinding};
    use vesuvite_perf_format::v1::UnsupportedBindingReason;

    let source = source_mode.srv();
    let Some((hosted, words)) = found else {
        push_mc_unsupported(plan, stage_kind, source, root_slot, k, UnsupportedBindingReason::UnresolvedBacking, title_va, 0, 0, 0, "untracked_texevent");
        return;
    };
    let image = match hosted.made() {
        Some(&image) if hosted.ready() => image,
        _ => {
            push_mc_unsupported(plan, stage_kind, source, root_slot, k, UnsupportedBindingReason::UnresolvedBacking, title_va, 0, 0, 0, "texevent_not_ready");
            return;
        }
    };
    let base = image_desc(image);
    match mc_image_subresource_range(&base, false, Some(words), &[], None) {
        Ok((first_mip, mip_count, first_slice, slice_count, plane, view_dxgi_format)) => {
            list.retain_arc(hosted);
            plan.textures.push(ObservedTextureBinding {
                stage: stage_kind,
                source,
                root_slot,
                table_slot_offset: k,
                writable_uav: false,
                title_gpu_va: title_va,
                texture: CapturedTexture::Event { hosted: std::sync::Arc::clone(hosted), image },
                first_mip,
                mip_count,
                first_slice,
                slice_count,
                plane,
                metadata_only: false,
                view_dxgi_format,
                component_mapping: crate::descriptor::host::view_component_mapping(Some(words)).0,
            });
        }
        Err((reason, detail)) => {
            push_mc_unsupported(plan, stage_kind, source, root_slot, k, reason, title_va, 0, base.format.0, base.sample_desc.count, detail);
        }
    }
}

fn mc_raw_window(offset: u64, first: u64, count: u32, element: u32) -> Option<(u64, u32, u32)> {
    if element == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(element))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(element);
    if !start.is_multiple_of(4) || !bytes.is_multiple_of(4) {
        return None;
    }
    let shift = start % 16;
    let dwords = if bytes == 0 { 0 } else { u32::try_from((shift + bytes) / 4).ok()? };
    Some(((start - shift) / 4, dwords, shift as u32))
}

fn mc_typeless_as_float(format: u32) -> Option<u32> {
    Some(match format {
        1 => 2,
        5 => 6,
        15 => 16,
        39 => 41,
        _ => return None,
    })
}

fn mc_view_element(format: u32, stride: u32, raw: bool) -> Option<u64> {
    if raw {
        return (format == 39 && stride == 0).then_some(4);
    }
    if stride > 0 {
        return (format == 0 && stride <= 2048 && stride.is_multiple_of(4)).then_some(u64::from(stride));
    }
    let typeless = mc_format_is_typeless(format);
    match crate::resource::element(format) {
        Some((bytes, 1)) if format != 0 && !typeless && bytes > 0 => Some(bytes),
        _ => None,
    }
}

fn mc_decode_buffer_view(view: &crate::descriptor::View) -> Option<(bool, u32, u64, u32, u32, u32)> {
    use crate::descriptor::View;
    let (uav, words): (bool, [u32; 10]) = match view {
        View::Shader(_, Some(w)) => (false, *w),
        View::Unordered(_, _, Some(w)) => (true, *w),
        View::Placed(uav, resource, desc) if resource[0] == 1 => (*uav, desc[..10].try_into().ok()?),
        _ => return None,
    };
    if uav {
        let format = crate::resource::pc_format(words[0]);
        let first = u64::from(words[2]) | (u64::from(words[3]) << 32);
        Some((true, format, first, words[4], words[5], words[8]))
    } else {
        let mut format = crate::resource::pc_format(words[0]);
        let first = u64::from(words[4]) | (u64::from(words[5]) << 32);
        let count = words[6];
        let stride = words[7];
        let flags = words[8];
        if stride == 0
            && (flags & 1) == 0
            && let Some(float_fmt) = mc_typeless_as_float(format)
        {
            format = float_fmt;
        }
        Some((false, format, first, count, stride, flags))
    }
}

/// The buffer that has the bytes a view's elements are counted from.
pub(in crate::draw::linux) struct Behind<'a> {
    pub(in crate::draw::linux) buffer: BufferId,
    /// Of those bytes there.
    pub(in crate::draw::linux) offset: u64,
    /// Bytes of the buffer that are theirs, from its start.
    pub(in crate::draw::linux) end: u64,
    /// Shaders may write it through a slot.
    pub(in crate::draw::linux) writable: bool,
    /// The copy of the layer's it is; none of the title's own memory on the card, which stays.
    pub(in crate::draw::linux) copy: Option<&'a std::sync::Arc<crate::shadow::Shadow>>,
}

impl Behind<'_> {
    fn held_by(&self, list: &HostList) {
        if let Some(copy) = self.copy {
            list.hold_copy(copy);
        }
    }
}

/// Notes the buffer `view`, whose title buffer has `width` bytes from where `behind` begins. `on_element`: a buffer that has them on the grid of an element's size, where they are there and how much of it is theirs.
#[allow(clippy::too_many_arguments)]
pub(in crate::draw::linux) fn mc_record_buffer(
    list: &HostList,
    behind: &Behind<'_>,
    width: u64,
    at: u64,
    view: &crate::descriptor::View,
    source_mode: CaptureSourceMode,
    stage: vesuvite_perf_format::v1::ShaderStageKind,
    root_slot: u32,
    table_slot_offset: u32,
    plan: &mut crate::host::micro_capture::ObservedBindPlan,
    on_element: impl FnOnce(u64) -> Option<(BufferId, u64, u64)>,
) {
    use crate::host::micro_capture::ObservedBufferBinding;
    use vesuvite_perf_format::v1::UnsupportedBindingReason;

    let Some((uav, format, first, count, stride, flags)) = mc_decode_buffer_view(view) else {
        let source = source_mode.srv_or_uav(matches!(
            view,
            crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)
        ));
        push_mc_unsupported(
            plan,
            stage,
            source,
            root_slot,
            table_slot_offset,
            UnsupportedBindingReason::UnprovenBufferBacking,
            at,
            0,
            0,
            0,
            "non_decodable_buffer_view",
        );
        return;
    };
    let source = source_mode.srv_or_uav(uav);
    let raw = (flags & 1) != 0;
    let Some(element) = mc_view_element(format, stride, raw) else {
        push_mc_unsupported(
            plan,
            stage,
            source,
            root_slot,
            table_slot_offset,
            UnsupportedBindingReason::UnprovenBufferBacking,
            at,
            0,
            format,
            0,
            "invalid_buffer_view_element",
        );
        return;
    };
    if count == 0 {
        push_mc_unsupported(
            plan,
            stage,
            source,
            root_slot,
            table_slot_offset,
            UnsupportedBindingReason::UnprovenBufferBacking,
            at,
            0,
            format,
            0,
            "empty_buffer_view",
        );
        return;
    }
    let title_room = (width / element).saturating_sub(first);
    if title_room == 0 {
        push_mc_unsupported(
            plan,
            stage,
            source,
            root_slot,
            table_slot_offset,
            UnsupportedBindingReason::UnprovenBufferBacking,
            at,
            0,
            format,
            0,
            "buffer_view_past_title",
        );
        return;
    }
    let title_count = u32::try_from(title_room).map_or(count, |r| count.min(r));
    if uav && !behind.writable {
        push_mc_unsupported(
            plan,
            stage,
            source,
            root_slot,
            table_slot_offset,
            UnsupportedBindingReason::UnprovenBufferBacking,
            at,
            u64::from(title_count).saturating_mul(element),
            format,
            0,
            "uav_not_writable",
        );
        return;
    }
    let (offset, copy_bytes) = (behind.offset, behind.end);
    if offset >= copy_bytes {
        push_mc_unsupported(
            plan,
            stage,
            source,
            root_slot,
            table_slot_offset,
            UnsupportedBindingReason::UnprovenBufferBacking,
            at,
            u64::from(title_count).saturating_mul(element),
            format,
            0,
            "buffer_offset_past_copy",
        );
        return;
    }
    let effective_width = width.min(copy_bytes.saturating_sub(offset));
    let room = (effective_width / element).saturating_sub(first);
    if room == 0 {
        push_mc_unsupported(
            plan,
            stage,
            source,
            root_slot,
            table_slot_offset,
            UnsupportedBindingReason::UnprovenBufferBacking,
            at,
            0,
            format,
            0,
            "buffer_view_past_copy",
        );
        return;
    }
    let range_count = u32::try_from(room).map_or(count, |r| count.min(r));
    let buffer_stride = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        element as u32
    };
    let untyped = if raw { 4 } else { stride };
    if let Some((first_dw, dwords, shift)) = mc_raw_window(offset, first, range_count, untyped) {
        let src_off = first_dw.checked_mul(4);
        let byte_len = u64::from(dwords).checked_mul(4);
        if let (Some(off), Some(len)) = (src_off, byte_len)
            && off.checked_add(len).is_some_and(|end| end <= copy_bytes)
        {
            behind.held_by(list);
            plan.buffers.push(ObservedBufferBinding {
                stage,
                source,
                root_slot,
                table_slot_offset,
                writable_uav: uav,
                title_gpu_va: at,
                buffer: behind.buffer,
                byte_offset: off,
                byte_len: len,
                dxgi_format: if raw { 39 } else { format },
                alias_barrier_needed: false,
                vb_stride: 0,
                buffer_shift: shift,
                buffer_stride,
            });
            return;
        }
        push_mc_unsupported(
            plan,
            stage,
            source,
            root_slot,
            table_slot_offset,
            UnsupportedBindingReason::UnprovenBufferBacking,
            at,
            u64::from(dwords).saturating_mul(4),
            format,
            0,
            "raw_window_past_copy",
        );
        return;
    }
    if offset.is_multiple_of(element) {
        let host_first = first.checked_add(offset / element);
        if let Some(hf) = host_first
            && !(raw && !hf.is_multiple_of(4))
            && let (Some(off), Some(len)) = (hf.checked_mul(element), u64::from(range_count).checked_mul(element))
            && off.checked_add(len).is_some_and(|end| end <= copy_bytes)
        {
            behind.held_by(list);
            plan.buffers.push(ObservedBufferBinding {
                stage,
                source,
                root_slot,
                table_slot_offset,
                writable_uav: uav,
                title_gpu_va: at,
                buffer: behind.buffer,
                byte_offset: off,
                byte_len: len,
                dxgi_format: if raw { 39 } else { format },
                alias_barrier_needed: false,
                vb_stride: 0,
                buffer_shift: 0,
                buffer_stride,
            });
            return;
        }
        push_mc_unsupported(
            plan,
            stage,
            source,
            root_slot,
            table_slot_offset,
            UnsupportedBindingReason::UnprovenBufferBacking,
            at,
            u64::from(range_count).saturating_mul(element),
            format,
            0,
            "aligned_buffer_past_copy",
        );
        return;
    }
    if !uav
        && let Some((grid_buf, grid_at, grid_width)) = on_element(element)
    {
        let host_first = first.checked_add(grid_at / element);
        if let Some(hf) = host_first
            && !(raw && !hf.is_multiple_of(4))
            && let (Some(off), Some(len)) = (hf.checked_mul(element), u64::from(range_count).checked_mul(element))
            && off.checked_add(len).is_some_and(|end| end <= grid_width)
        {
            behind.held_by(list);
            plan.buffers.push(ObservedBufferBinding {
                stage,
                source,
                root_slot,
                table_slot_offset,
                writable_uav: false,
                title_gpu_va: at,
                buffer: grid_buf,
                byte_offset: off,
                byte_len: len,
                dxgi_format: if raw { 39 } else { format },
                alias_barrier_needed: true,
                vb_stride: 0,
                buffer_shift: 0,
                buffer_stride,
            });
            return;
        }
        push_mc_unsupported(
            plan,
            stage,
            source,
            root_slot,
            table_slot_offset,
            UnsupportedBindingReason::UnprovenBufferBacking,
            at,
            u64::from(range_count).saturating_mul(element),
            format,
            0,
            "off_grid_srv_bounds",
        );
        return;
    }
    push_mc_unsupported(
        plan,
        stage,
        source,
        root_slot,
        table_slot_offset,
        UnsupportedBindingReason::UnprovenBufferBacking,
        at,
        u64::from(range_count).saturating_mul(element),
        format,
        0,
        if uav { "off_grid_uav_unproven" } else { "off_grid_srv_unproven" },
    );
}

fn mc_clamped_span(start: u32, count: u32, total: u32) -> Option<u32> {
    if start >= total {
        return None;
    }
    let remaining = total - start;
    let span = if count == 0 || count == u32::MAX { remaining } else { count.min(remaining) };
    (span > 0).then_some(span)
}

fn mc_default_image_dim(base: &vesuvite_gpu_abi::ResourceDesc) -> u32 {
    match base.dimension {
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
    }
}

fn mc_format_is_typeless(format: u32) -> bool {
    crate::resource::is_typeless(format)
}

/// Whether a view in `view_fmt` reads the bytes of an image made in `own_fmt` as they lie: the same format, castable list, stand-in, family, or same-texel-size bit cast.
pub(in crate::draw::linux) fn mc_view_format_reads_image(view_fmt: u32, own_fmt: u32, casts: &[u32]) -> bool {
    if mc_format_is_typeless(view_fmt) {
        return false;
    }
    if view_fmt == own_fmt
        || casts.contains(&view_fmt)
        || crate::resource::target_format(view_fmt) == own_fmt
        || crate::resource::family(view_fmt) == crate::resource::family(own_fmt)
    {
        return true;
    }
    let view = vesuvite_gpu_abi::format_geometry(vesuvite_gpu_abi::DxgiFormat(view_fmt)).element;
    let own = vesuvite_gpu_abi::format_geometry(vesuvite_gpu_abi::DxgiFormat(own_fmt)).element;
    matches!((view, own), (Some(v), Some(o)) if v == o && v.dim == 1)
}

#[allow(clippy::type_complexity)]
fn mc_select_twin_uav(
    twin: &crate::resource::Twin,
    words: Option<&[u32; 10]>,
    image_desc: &mut impl FnMut(vesuvite_gpu_abi::ImageId) -> vesuvite_gpu_abi::ResourceDesc,
) -> Result<
    (std::sync::Arc<crate::resource::HostTexture>, vesuvite_gpu_abi::ResourceDesc, Option<[u32; 10]>, u32),
    (vesuvite_perf_format::v1::UnsupportedBindingReason, &'static str),
> {
    use vesuvite_perf_format::v1::UnsupportedBindingReason;
    let raw_fmt = words.map_or(0, |w| crate::resource::pc_format(w[0]));
    let is_stencil = crate::resource::stencil_home::uav_names_stencil(words);
    let chosen = if twin.has_stencil {
        if is_stencil {
            std::sync::Arc::clone(&twin.colour)
        } else {
            twin.plane
                .as_ref()
                .cloned()
                .ok_or((UnsupportedBindingReason::UnsupportedImageFormat, "twin_image_view"))?
        }
    } else {
        std::sync::Arc::clone(&twin.colour)
    };
    let base = image_desc(chosen.image);
    let effective_fmt = if base.format.0 == 60 {
        if !is_stencil {
            return Err((UnsupportedBindingReason::UnsupportedImageFormat, "twin_image_view"));
        }
        62
    } else {
        match (raw_fmt, base.format.0) {
            (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
            (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
            (other, _) => other,
        }
    };
    let adjusted_words = words.map(|w| {
        let mut tw = *w;
        tw[0] = effective_fmt;
        match tw[1] {
            4 => tw[3] = 0,
            5 => tw[5] = 0,
            _ => {}
        }
        tw
    });
    Ok((chosen, base, adjusted_words, effective_fmt))
}

pub(in crate::draw::linux) fn mc_image_subresource_range(
    base: &vesuvite_gpu_abi::ResourceDesc,
    is_uav: bool,
    words: Option<&[u32; 10]>,
    casts: &[u32],
    default_view_fmt: Option<u32>,
) -> Result<(u32, u32, u32, u32, u32, u32), (vesuvite_perf_format::v1::UnsupportedBindingReason, &'static str)> {
    use vesuvite_perf_format::v1::UnsupportedBindingReason;
    if base.sample_desc.count > 1 {
        return Err((UnsupportedBindingReason::MsaaImage, "msaa_image"));
    }
    let own_fmt = base.format.0;
    let own_typeless = mc_format_is_typeless(own_fmt);
    let mut view_fmt = words.map_or(0, |w| crate::resource::pc_format(w[0]));
    let explicit_fmt = view_fmt != 0;
    if !explicit_fmt
        && own_typeless
        && let Some(recovered) = default_view_fmt.map(crate::resource::pc_format)
    {
        view_fmt = recovered;
    }
    if is_uav
        && let Some(&(_, linear)) = crate::resource::SRGB.iter().find(|&&(s, _)| s == view_fmt)
    {
        view_fmt = linear;
    }
    if view_fmt == 0 {
        if own_typeless {
            return Err((UnsupportedBindingReason::UnsupportedImageFormat, "typeless_image_view"));
        }
    } else if crate::resource::is_typeless(view_fmt) {
        let detail = if !explicit_fmt && own_typeless {
            "typeless_image_view"
        } else {
            "view_format_override"
        };
        return Err((UnsupportedBindingReason::UnsupportedImageFormat, detail));
    } else if !mc_view_format_reads_image(view_fmt, own_fmt, casts) {
        return Err((UnsupportedBindingReason::UnsupportedImageFormat, "view_format_override"));
    }
    let img_layers = u32::from(base.depth_or_array_size);
    if img_layers == 0 {
        return Err((UnsupportedBindingReason::UnsupportedDimension, "zero_image_layers"));
    }
    let img_mips = vesuvite_gpu_abi::effective_mip_levels(base);
    if !is_uav {
        let (dimension, most_detailed_mip, mip_levels, first_array_slice, array_size, plane_slice) =
            if let Some(w) = words {
                let dim = w[1];
                let (m, ml, fas, arr, plane) = match dim {
                    2 | 8 => (w[4], w[5], 0, 1, 0),
                    9 => (w[4], w[5], 0, 6, 0),
                    3 | 10 => (w[4], w[5], w[6], w[7], 0),
                    4 => (w[4], w[5], 0, 1, w[6]),
                    5 => (w[4], w[5], w[6], w[7], w[8]),
                    6 => (0, 1, 0, 1, 0),
                    7 => (0, 1, w[4], w[5], 0),
                    _ => (w[4], w[5], w[6], w[7], w[8]),
                };
                (dim, m, ml, fas, if arr == u32::MAX { u32::MAX } else { arr.max(1) }, plane)
            } else {
                (
                    mc_default_image_dim(base),
                    0,
                    u32::from(base.mip_levels).max(1),
                    0,
                    u32::from(base.depth_or_array_size).max(1),
                    0,
                )
            };
        match dimension {
            6 | 7 => Err((UnsupportedBindingReason::MsaaImage, "msaa_srv_dimension")),
            2 | 4 | 8 => {
                let mips = mc_clamped_span(most_detailed_mip, mip_levels, img_mips)
                    .ok_or((UnsupportedBindingReason::UnsupportedDimension, "invalid_srv_mips"))?;
                Ok((most_detailed_mip, mips, 0, 1, plane_slice, view_fmt))
            }
            3 | 5 => {
                let mips = mc_clamped_span(most_detailed_mip, mip_levels, img_mips)
                    .ok_or((UnsupportedBindingReason::UnsupportedDimension, "invalid_srv_mips"))?;
                let slices = mc_clamped_span(first_array_slice, array_size, img_layers)
                    .ok_or((UnsupportedBindingReason::UnsupportedDimension, "invalid_srv_slices"))?;
                Ok((most_detailed_mip, mips, first_array_slice, slices, plane_slice, view_fmt))
            }
            9 => {
                let mips = mc_clamped_span(most_detailed_mip, mip_levels, img_mips)
                    .ok_or((UnsupportedBindingReason::UnsupportedDimension, "invalid_cube_mips"))?;
                if img_layers < 6 {
                    return Err((UnsupportedBindingReason::UnsupportedDimension, "cube_under_6_layers"));
                }
                Ok((most_detailed_mip, mips, 0, 6, plane_slice, view_fmt))
            }
            10 => {
                let mips = mc_clamped_span(most_detailed_mip, mip_levels, img_mips)
                    .ok_or((UnsupportedBindingReason::UnsupportedDimension, "invalid_cubearray_mips"))?;
                if first_array_slice >= img_layers {
                    return Err((UnsupportedBindingReason::UnsupportedDimension, "cubearray_slice_oob"));
                }
                let remaining = img_layers - first_array_slice;
                let faces = if array_size == 0 || array_size == u32::MAX {
                    remaining
                } else if let Some(n) = array_size.checked_mul(6).filter(|&n| n <= remaining) {
                    n
                } else {
                    array_size.min(remaining)
                };
                if faces < 6 {
                    return Err((UnsupportedBindingReason::UnsupportedDimension, "cubearray_under_6_faces"));
                }
                Ok((most_detailed_mip, mips, first_array_slice, faces, plane_slice, view_fmt))
            }
            _ => Err((UnsupportedBindingReason::UnsupportedDimension, "unknown_srv_dimension")),
        }
    } else {
        let (dimension, mip_slice, first_array_slice, array_size, plane_slice) = if let Some(w) = words {
            let dim = w[1];
            let (m, fas, arr, plane) = match dim {
                2 => (w[2], 0, 1, 0),
                3 | 8 => (w[2], w[3], w[4], 0),
                4 => (w[2], 0, 1, w[3]),
                5 => (w[2], w[3], w[4], w[5]),
                6 => (0, 0, 1, 0),
                7 => (0, w[2], w[3], 0),
                _ => (w[2], w[3], w[4], w[5]),
            };
            (dim, m, fas, if arr == u32::MAX { u32::MAX } else { arr.max(1) }, plane)
        } else {
            (mc_default_image_dim(base), 0, 0, u32::from(base.depth_or_array_size).max(1), 0)
        };
        match dimension {
            6 | 7 => Err((UnsupportedBindingReason::MsaaImage, "msaa_uav_dimension")),
            2 | 4 => {
                if mip_slice >= img_mips {
                    return Err((UnsupportedBindingReason::UnsupportedDimension, "invalid_uav_mip"));
                }
                Ok((mip_slice, 1, 0, 1, plane_slice, view_fmt))
            }
            3 | 5 => {
                if mip_slice >= img_mips {
                    return Err((UnsupportedBindingReason::UnsupportedDimension, "invalid_uav_mip"));
                }
                let slices = mc_clamped_span(first_array_slice, array_size, img_layers)
                    .ok_or((UnsupportedBindingReason::UnsupportedDimension, "invalid_uav_slices"))?;
                Ok((mip_slice, 1, first_array_slice, slices, plane_slice, view_fmt))
            }
            8 => {
                if mip_slice >= img_mips {
                    return Err((UnsupportedBindingReason::UnsupportedDimension, "invalid_uav_3d_mip"));
                }
                let mip_depth = (img_layers >> mip_slice.min(31)).max(1);
                let w_slices = mc_clamped_span(first_array_slice, array_size, mip_depth)
                    .ok_or((UnsupportedBindingReason::UnsupportedDimension, "invalid_uav_3d_slices"))?;
                if first_array_slice != 0 || w_slices != mip_depth {
                    return Err((UnsupportedBindingReason::UnsupportedDimension, "partial_uav_3d_slices"));
                }
                Ok((mip_slice, 1, 0, 1, 0, view_fmt))
            }
            _ => Err((UnsupportedBindingReason::UnsupportedDimension, "unknown_uav_dimension")),
        }
    }
}
