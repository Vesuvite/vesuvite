//! A discard behind a global barrier that absorbed the image's own one still orders the image's writes, in memory of its own and in shared memory.

use super::*;
use vesuvite_gpu_abi::{GlobalBarrier, ImageId};

const SIDE: u32 = 64;

fn desc() -> ResourceDesc {
    ResourceDesc {
        dimension: DIM_TEXTURE2D,
        width: u64::from(SIDE),
        height: SIDE,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        flags: FLAG_ALLOW_RENDER_TARGET,
        ..ResourceDesc::default()
    }
}

fn texture(image: ImageId, sync: [BarrierSync; 2], access: [BarrierAccess; 2], layout: [BarrierLayout; 2], discard: bool) -> TextureBarrier {
    TextureBarrier {
        sync: sync.map(|s| s.0),
        access: access.map(|a| a.0),
        layout: layout.map(|l| l.0),
        image,
        sub: [0, 1, 0, 1, 0, 1],
        discard,
    }
}

/// Renders into `image`, sends the barriers, copies known texels over it and reads them back.
fn overwrite(backend: &VulkanBackend, image: ImageId) {
    let rtv = RtvDesc { format: DxgiFormat::R8G8B8A8_UNORM, dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
    let mut footprint = [PlacedSubresourceFootprint::default(); 1];
    let bytes = backend.copyable_footprints(&desc(), 0, 1, 0, &mut footprint);
    let from = backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, bytes, false, false).expect("upload");
    let to = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, bytes, false, false).expect("readback");
    let want: Vec<u8> = (0..bytes).map(|i| (i * 7 + 13) as u8).collect();
    // SAFETY: the upload buffer holds `bytes` mapped bytes and no submit reads it yet.
    unsafe { std::ptr::copy_nonoverlapping(want.as_ptr(), backend.buffer_mapped_ptr(from).expect("mapped"), want.len()) };
    let at = |buffer| TextureCopyLocation::PlacedFootprint { buffer, footprint: footprint[0] };
    let texel = TextureCopyLocation::SubresourceIndex { image, subresource: 0 };
    let (sync, access) = (
        [BarrierSync::COPY, BarrierSync::COMPUTE_SHADING],
        [BarrierAccess::COPY_DEST, BarrierAccess::SHADER_RESOURCE],
    );

    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
    let target = [BarrierLayout::UNDEFINED, BarrierLayout::RENDER_TARGET];
    let entered = texture(image, [BarrierSync::NONE, BarrierSync::RENDER_TARGET], [BarrierAccess::NO_ACCESS, BarrierAccess::RENDER_TARGET], target, true);
    backend.cmd_barrier(cmd, &[], &[entered], &[]);
    backend.cmd_clear_rtv(cmd, image, &rtv, [1.0; 4], &[]);
    backend.cmd_barrier(cmd, &[GlobalBarrier { sync: sync.map(|s| s.0), access: access.map(|a| a.0) }], &[], &[]);
    backend.cmd_barrier(cmd, &[], &[texture(image, sync, access, [BarrierLayout::COMMON, BarrierLayout::SHADER_RESOURCE], false)], &[]);
    let discard = texture(
        image,
        [BarrierSync::RENDER_TARGET, BarrierSync::COPY],
        [BarrierAccess::RENDER_TARGET, BarrierAccess::COPY_DEST],
        [BarrierLayout::UNDEFINED, BarrierLayout::COPY_DEST],
        true,
    );
    backend.cmd_barrier(cmd, &[], &[discard], &[]);
    backend.cmd_copy_texture_region(cmd, &texel, [0, 0, 0], &at(from), None);
    let read = texture(
        image,
        [BarrierSync::COPY, BarrierSync::COPY],
        [BarrierAccess::COPY_DEST, BarrierAccess::COPY_SOURCE],
        [BarrierLayout::COPY_DEST, BarrierLayout::COPY_SOURCE],
        false,
    );
    backend.cmd_barrier(cmd, &[], &[read], &[]);
    backend.cmd_copy_texture_region(cmd, &at(to), [0, 0, 0], &texel, None);
    assert_eq!(backend.cmd_fault(cmd), None);
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    let row = footprint[0].footprint.row_pitch as usize;
    // SAFETY: the submit that wrote the read-back ran, and it holds `bytes` bytes.
    let got = unsafe { std::slice::from_raw_parts(backend.buffer_mapped_ptr(to).expect("mapped"), bytes as usize) };
    for y in 0..SIDE as usize {
        let line = y * row..y * row + SIDE as usize * 4;
        assert_eq!(got[line.clone()], want[line], "row {y}");
    }
    backend.destroy_buffer(from);
    backend.destroy_buffer(to);
}

#[test]
fn vk_a_discard_behind_an_absorbing_global_barrier_keeps_its_order() {
    let backend = shared_backend();
    let own = backend.create_image(MemoryPool::Textures, &desc(), BarrierLayout::UNDEFINED.0, &[], None).expect("image");
    let (bytes, _) = backend.resource_allocation_info(&desc());
    let heap = backend.create_heap(MemoryKind::Card, MemoryPool::Textures, bytes, true).expect("heap");
    let shared = backend.create_placed_image(heap, 0, &desc(), BarrierLayout::UNDEFINED.0, &[], None).expect("placed image");
    for image in [own, shared] {
        overwrite(backend, image);
        overwrite(backend, image);
        backend.destroy_image(image);
    }
    backend.destroy_heap(heap);
}
