//! Names the memory of ray tracing builds and copies for `crate::frameorder`.

use super::batch::BatchEntry;
use super::*;
use crate::frameorder::{self, Op, Place, Reach, Touch, Unknown, Via};

const INSTANCE_BYTES: u64 = 64;

fn structure(at: u64, writes: bool) -> Touch {
    Touch::new(Place::Structure { at }, Via::Structure, !writes, writes)
}

fn input(at: u64, len: u64) -> Option<Touch> {
    (at != 0 && len != 0).then(|| Touch::new(Place::Buffer { at, len }, Via::Read, true, false))
}

fn geometry(d: &Described) -> impl Iterator<Item = Touch> {
    const PACKED: u32 = 53;
    let indices = u64::from(d.geo.index_count);
    let index_bytes = match d.index_format {
        PACKED => crate::bvh::packed_indices(d.ib).unwrap_or(0).max(16),
        42 => indices * 4,
        _ => indices * 2,
    };
    let vertex_bytes = u64::from(d.geo.vertex_count).saturating_sub(1) * d.stride + vertex_bytes(d.vertex_format);
    [input(d.vb, vertex_bytes), input(d.ib, index_bytes), input(d.transform, 48)].into_iter().flatten()
}

fn batch(raw: &[BatchEntry]) -> Op {
    let mut op = Op { kind: "build", args: vec![0, 0], ..Op::default() };
    for entry in raw {
        if let BatchEntry::Again { dest, recipe } = entry {
            op.args[0] += 1;
            op.touches.push(structure(*dest, true));
            op.touches.extend(recipe.descs.iter().flat_map(geometry));
        }
        let BatchEntry::Build { dest, h, source, .. } = entry else { continue };
        op.args[usize::from(h.top)] += 1;
        op.touches.push(structure(*dest, true));
        if *source != 0 {
            op.touches.push(structure(*source, false));
        }
        if h.top {
            op.touches.extend(input(h.descs, u64::from(h.count) * INSTANCE_BYTES));
            op.unknown.push(Unknown::structures(h.descs));
            continue;
        }
        for i in 0..u64::from(h.count.min(MOST_GEOMETRIES)) {
            let at = h.descs + i * 56;
            match describe_geometry(at, 0) {
                Some(d) => op.touches.extend(geometry(&d)),
                None => op.unknown.push(Unknown { why: Reach::Lost, at, reads_buffers: true, reads_images: false, writes_buffers: false, writes_images: false }),
            }
        }
    }
    op.unknown.dedup();
    op
}

#[inline(always)]
pub(super) fn built(list: &HostList, raw: &[BatchEntry]) {
    frameorder::op(list, || batch(raw));
}

#[inline(always)]
pub(super) fn copied(list: &HostList, dest: u64, source: u64) {
    frameorder::op(list, || Op { kind: "build copy", touches: vec![structure(dest, true), structure(source, false)], ..Op::default() });
}
