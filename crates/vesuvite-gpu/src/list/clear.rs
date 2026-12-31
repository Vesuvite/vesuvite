#[allow(unused_imports)]
use super::*;
use crate::descriptor::TargetRef;
use crate::packets::check::views::Use;
use crate::packets::kinds as packet;

pub(super) extern "win64" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    mark_host_written(dst, src, copy::Source::Texture);
    push(this, packet::Resolve { to: dst, to_sub: dst_sub, from: src, from_sub: src_sub, format });
}

pub(super) fn run_resolve(rec: &Recording, resolve: packet::Resolve) {
    let _zone = vesuvite_tracy::zone_fine!("list: resolve");
    let packet::Resolve { to: dst, to_sub: dst_sub, from: src, from_sub: src_sub, format } = resolve;
    let Some(list) = rec.recording_list() else { return };
    let (Some(to), Some(from)) = (crate::resource::host_resource(dst), crate::resource::host_resource(src)) else {
        list.fail(crate::host::RecordFault::MissingResource);
        return;
    };
    const RESOLVE_DEST: u32 = 0x1000;
    const RESOLVE_SOURCE: u32 = 0x2000;
    if unlike(dst, src) {
        return;
    }
    order::resolved(list, (dst, dst_sub), (src, src_sub));
    uses(list, dst, RESOLVE_DEST);
    uses(list, src, RESOLVE_SOURCE);
    const STENCIL: u32 = 1;
    if src_sub == STENCIL {
        list.stencil_taken(src, "resolve");
    }
    if dst_sub == STENCIL {
        list.stencil_filled(dst, true, crate::resource::stencil_home::CopyFor::Copy, "resolve");
    }
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
    if let Some(backend) = crate::backend::backend() {
        let desc = backend.image_desc(to);
        let fmt = if crate::resource::stands_in(dst) { desc.format } else { vesuvite_gpu_abi::DxgiFormat(format) };
        let rec = list.recording();
        backend.cmd_resolve_subresource(rec.cmd(), to, dst_sub, from, src_sub, fmt);
    }
}

#[repr(C)]
pub(crate) struct Rect {
    pub(super) left: i32,
    pub(super) top: i32,
    pub(super) right: i32,
    pub(super) bottom: i32,
}

pub(super) extern "win64" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    // SAFETY: the title passes four floats or null.
    let Some(&color) = (unsafe { color.as_ref() }) else {
        return;
    };
    let target = TargetRef::rtv(handle);
    checked(this, |sheet| sheet.targets([&target]));
    // SAFETY: the title passes `count` rectangles or null.
    append(this, |stream| stream.clear_color(target, color, unsafe { array(rects.cast(), count) }));
}

pub(super) fn run_clear_color(rec: &Recording, target: &TargetRef, color: [f32; 4], rects: &[vesuvite_gpu_abi::Rect]) {
    let _zone = vesuvite_tracy::zone_fine!("list: clear");
    if let (Some(list), Some(backend)) = (rec.recording_list(), crate::backend::backend()) {
        let rec = list.recording();
        let Some((img, desc)) = target.host_rtv() else {
            if target.handle != 0 && !target.described_null() {
                rec.fail(crate::host::RecordFault::MissingColor { slot: 0 });
            }
            return;
        };
        if let Some(record) = target.view() {
            const RENDER_TARGET: u32 = 0x4;
            order::cleared_target(list, record, !rects.is_empty());
            uses(list, record.resource, RENDER_TARGET);
        }
        backend.cmd_clear_rtv(rec.cmd(), img, &desc, color, rects);
    }
}

pub(super) extern "win64" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    let target = TargetRef::dsv(handle);
    checked(this, |sheet| sheet.targets([&target]));
    // SAFETY: the title passes `count` rectangles or null.
    append(this, |stream| stream.clear_depth(target, flags, depth, stencil, unsafe { array(rects.cast(), count) }));
}

pub(super) fn run_clear_depth(rec: &Recording, target: &TargetRef, flags: u32, depth: f32, stencil: u8, rects: &[vesuvite_gpu_abi::Rect]) {
    let _zone = vesuvite_tracy::zone_fine!("list: clear");
    if let (Some(list), Some(backend)) = (rec.recording_list(), crate::backend::backend()) {
        let rec = list.recording();
        let Some((img, desc)) = target.host_dsv() else {
            if target.handle != 0 && !target.described_null() {
                rec.fail(crate::host::RecordFault::MissingDepth);
            }
            return;
        };
        if let Some(record) = target.view() {
            const DEPTH_WRITE: u32 = 0x10;
            order::cleared_depth(list, record, flags, !rects.is_empty());
            uses(list, record.resource, DEPTH_WRITE);
            const STENCIL: u32 = 2;
            if flags & STENCIL != 0 {
                let whole = rects.is_empty();
                list.stencil_filled(record.resource, whole, crate::resource::stencil_home::CopyFor::Clear, "stencil clear");
            }
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        backend.cmd_clear_dsv(rec.cmd(), img, &desc, flags & 3, depth, stencil, rects);
    }
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
pub(super) extern "win64" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    checked(this, |sheet| sheet.views(Use::Copy, [(src, len), (dst, len)]));
    push(this, packet::CopyMemory { to: dst, from: src, bytes: len });
}

pub(super) fn run_copy_memory(rec: &Recording, copy: packet::CopyMemory) {
    let _zone = vesuvite_tracy::zone_fine!("list: copy memory");
    let packet::CopyMemory { to: dst, from: src, bytes: len } = copy;
    if let Some(list) = rec.recording_list()
        && dst != 0
        && src != 0
    {
        order::memory(list, dst, src, len);
        if !copy_owned(list, dst, src, len) {
            place_title_copy(list, dst as *mut u8, src as *const u8, len, crate::host::StepFrom::CopyRegion, true);
        }
    }
}

/// `DriverHintX(feature, value)`: no hints for the host.
pub(super) extern "win64" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}
