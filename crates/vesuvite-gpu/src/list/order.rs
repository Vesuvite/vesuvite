//! Names the memory of the title's copies, clears and resolves for `crate::frameorder`.

use super::copy::CopyLocation;
use super::*;
use crate::frameorder::{self, Images, Op, Place, Reach, Touch, Unknown, Via};
use crate::host::HostList;

fn lost(resource: This, writes: bool) -> Unknown {
    Unknown { why: Reach::Lost, at: resource as u64, reads_buffers: !writes, reads_images: !writes, writes_buffers: writes, writes_images: writes }
}

/// An operation that writes `to` and reads `from`; a side that names no memory is counted as unknown.
fn moved(kind: &'static str, to: (This, Option<Place>), from: Option<(This, Option<Place>)>, whole: bool) -> Op {
    let mut op = Op { kind, ..Op::default() };
    match to {
        (_, Some(place)) => {
            let mut touch = Touch::new(place, Via::Copy, false, true);
            touch.whole = whole;
            op.touches.push(touch);
        }
        (resource, None) => op.unknown.push(lost(resource, true)),
    }
    match from {
        Some((_, Some(place))) => op.touches.push(Touch::new(place, Via::Copy, true, false)),
        Some((resource, None)) => op.unknown.push(lost(resource, false)),
        None => {}
    }
    op
}

fn either(resource: This) -> Option<Place> {
    frameorder::image_place(resource, Images::WHOLE).or_else(|| frameorder::of_buffer(resource, 0, u64::MAX))
}

#[inline(always)]
pub(super) fn whole(list: &HostList, dst: This, src: This) {
    frameorder::op(list, || moved("copy", (dst, either(dst)), Some((src, either(src))), true));
}

#[inline(always)]
pub(super) fn memory(list: &HostList, dst: u64, src: u64, len: u64) {
    frameorder::op(list, || {
        let place = |at| (at as This, Some(Place::Buffer { at, len }));
        moved("copy", place(dst), Some(place(src)), true)
    });
}

fn located(at: &CopyLocation) -> Option<Place> {
    const FOOTPRINT: u32 = 1;
    if at.kind == FOOTPRINT {
        return frameorder::of_buffer(at.resource, at.footprint.offset, at.footprint.bytes()?);
    }
    frameorder::of_texture(at.resource, at.footprint.offset as u32)
}

/// `part`: the copy covers less than the whole destination.
#[inline(always)]
pub(super) fn texture(list: &HostList, dst: &CopyLocation, src: &CopyLocation, part: bool) {
    frameorder::op(list, || moved("copy", (dst.resource, located(dst)), Some((src.resource, located(src))), !part));
}

/// A copy of a subresource into a buffer of the layer's own.
#[inline(always)]
pub(super) fn taken(list: &HostList, src: This, subresource: u32) {
    frameorder::op(list, || {
        let mut op = moved("copy", (std::ptr::null(), None), Some((src, frameorder::of_texture(src, subresource))), false);
        op.unknown.retain(|u| u.at != 0);
        op
    });
}

#[inline(always)]
pub(super) fn resolved(list: &HostList, dst: (This, u32), src: (This, u32)) {
    frameorder::op(list, || {
        let place = |(r, sub)| (r, frameorder::of_texture(r, sub));
        moved("resolve", place(dst), Some(place(src)), true)
    });
}

/// Occlusion counts written to `at`: read from the layer's own buffers.
#[inline(always)]
pub(super) fn answers(list: &HostList, at: u64, len: u64) {
    frameorder::op(list, || moved("query", (at as This, Some(Place::Buffer { at, len })), None, true));
}

/// `part`: rectangles or one plane of it only.
#[inline(always)]
pub(super) fn cleared_target(list: &HostList, record: &crate::descriptor::RtvRecord, part: bool) {
    frameorder::op(list, || {
        let shown = record.desc().map_or(Images::WHOLE, |d| Images {
            mips: (d.mip_slice, 1),
            slices: (d.first_array_slice, d.array_size),
            planes: (d.plane_slice, 1),
        });
        moved("clear", (record.resource, frameorder::image_place(record.resource, shown)), None, !part)
    });
}

/// `flags`: 1 depth, 2 stencil.
#[inline(always)]
pub(super) fn cleared_depth(list: &HostList, record: &crate::descriptor::RtvRecord, flags: u32, part: bool) {
    frameorder::op(list, || {
        let planes = match flags & 3 {
            1 => (0, 1),
            2 => (1, 1),
            _ => (0, 2),
        };
        let shown = record.depth_desc().map_or(Images::WHOLE, |d| Images { mips: (d.mip_slice, 1), slices: (d.first_array_slice, d.array_size), planes });
        moved("clear", (record.resource, frameorder::image_place(record.resource, shown)), None, !part)
    });
}

/// The resources a call of old barriers names.
#[inline(always)]
pub(super) fn barriers(list: &HostList, barriers: &[super::barriers::Barrier]) {
    frameorder::barrier(list, || {
        let place = |r: This| either(r).map(|place| Touch::new(place, Via::Barrier, true, true));
        barriers.iter().filter_map(|b| place(b.first)).collect()
    });
}
