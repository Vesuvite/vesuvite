//! `vesuvite_gpu::texprobe::readback` on the card: what it says of a filled, a half-filled, a zero-filled and a never-filled streamed texture.

use super::*;

use vesuvite_gpu::texprobe::readback::{Ask, Read, read};
use vesuvite_gpu_abi::ImageId;

const MIPS: u32 = 9;

fn desc(format: DxgiFormat, dimension: u32) -> ResourceDesc {
    ResourceDesc {
        dimension,
        width: 256,
        height: 256,
        depth_or_array_size: if dimension == DIM_TEXTURE3D { 4 } else { 1 },
        mip_levels: MIPS as u16,
        format,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..ResourceDesc::default()
    }
}

/// A streamed image of `desc` in the shader-read state, its levels filled by `byte` (`None`: no copy at all).
fn texture(backend: &VulkanBackend, desc: &ResourceDesc, byte: Option<fn(u32) -> u8>) -> ImageId {
    let (image, _) = backend.alloc_streamed_image(desc, ResourceState::COPY_DEST.0, true).expect("a streamed image");
    let mut fps = vec![PlacedSubresourceFootprint::default(); MIPS as usize];
    let bytes = backend.copyable_footprints(desc, 0, MIPS, 0, &mut fps);
    let upload = backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, bytes, false, false).expect("upload memory");
    let at = backend.buffer_mapped_ptr(upload).expect("mapped");
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    let fresh = TextureBarrier {
        sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
        access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_DEST.0],
        layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::COPY_DEST.0],
        image,
        sub: [u32::MAX, 0, 0, 0, 0, 0],
        discard: true,
    };
    backend.cmd_barrier(cmd, &[], &[fresh], &[]);
    if let Some(byte) = byte {
        for (level, footprint) in fps.iter().enumerate() {
            let end = fps.get(level + 1).map_or(bytes, |next| next.offset);
            // SAFETY: inside the mapped upload buffer.
            unsafe { std::ptr::write_bytes(at.add(footprint.offset as usize), byte(level as u32), (end - footprint.offset) as usize) };
            let dst = TextureCopyLocation::SubresourceIndex { image, subresource: level as u32 };
            let src = TextureCopyLocation::PlacedFootprint { buffer: upload, footprint: *footprint };
            backend.cmd_copy_texture_region_host(cmd, &dst, [0; 3], &src, None);
        }
    }
    let shown = LegacyBarrier::ImageTransition {
        image,
        subresource: u32::MAX,
        before: ResourceState::COPY_DEST.0,
        after: ResourceState::ALL_SHADER_RESOURCE.0,
    };
    backend.cmd_legacy_barriers(cmd, &[shown]);
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(upload);
    image
}

#[test]
fn vk_texture_probe_tells_good_zero_filled_and_empty_textures_apart() {
    let backend = shared_backend();
    let all = (1 << MIPS) - 1;
    for (format, dimension, smallest) in [
        (DxgiFormat::R8G8B8A8_UNORM, DIM_TEXTURE2D, 4),
        (DxgiFormat(98), DIM_TEXTURE2D, 16),
        (DxgiFormat(71), DIM_TEXTURE2D, 8),
        (DxgiFormat::R8G8B8A8_UNORM, DIM_TEXTURE3D, 4),
    ] {
        let desc = desc(format, dimension);
        let good = texture(backend, &desc, Some(|level| 0x40 + level as u8));
        let zeros = texture(backend, &desc, Some(|_| 0));
        let top_lost = texture(backend, &desc, Some(|level| if level == 0 { 0 } else { 0x40 + level as u8 }));
        let empty = texture(backend, &desc, None);
        let ask = |image, all_levels| Ask { image, desc, all_levels };
        let seen = read(backend, &[ask(good, true), ask(zeros, true), ask(top_lost, true), ask(empty, true), ask(good, false)]);
        let bytes = vec![0x40 + MIPS as u8 - 1; smallest];
        assert_eq!(seen[0], Some(Read { zero_levels: 0, read_levels: all, smallest: bytes.clone() }), "{format:?} good");
        assert_eq!(seen[1], Some(Read { zero_levels: all, read_levels: all, smallest: vec![0; smallest] }), "{format:?} zero-filled");
        assert_eq!(seen[2], Some(Read { zero_levels: 1, read_levels: all, smallest: bytes.clone() }), "{format:?} its largest level lost");
        let never = seen[3].as_ref().expect("an empty texture is read all the same");
        assert_ne!(never.smallest, bytes, "{format:?} never filled");
        println!("{format:?} dimension {dimension}: a texture never filled reads as zeros in levels {:b} of {all:b}", never.zero_levels);
        assert_eq!(seen[4], Some(Read { zero_levels: 0, read_levels: 1 << (MIPS - 1), smallest: bytes }), "the smallest level alone");
        for image in [good, zeros, top_lost, empty] {
            backend.destroy_image(image);
        }
    }
}

#[test]
fn vk_texture_probe_reads_more_than_one_list_holds() {
    let backend = shared_backend();
    let desc = desc(DxgiFormat::R8G8B8A8_UNORM, DIM_TEXTURE2D);
    let image = texture(backend, &desc, Some(|level| 0x40 + level as u8));
    let seen = read(backend, &vec![Ask { image, desc, all_levels: true }; 1000]);
    assert_eq!(seen.len(), 1000);
    assert!(seen.iter().all(|r| r.as_ref().is_some_and(|r| r.zero_levels == 0 && r.read_levels == (1 << MIPS) - 1)), "9,000 copies, over 8,192 a list");
    backend.destroy_image(image);
}
