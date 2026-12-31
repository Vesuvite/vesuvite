//! A program that reads each array of set 0, buffers as words and as texels, an image and a sampler, and the data it reads.

use vesuvite_gpu_abi::{DescHeapHandle, ImageId, PipelineId};

use super::*;

pub(crate) const SENTINEL: u32 = 0xDEAD_BEEF;
pub(crate) const OUT_WORDS: usize = 16;
pub(crate) const OUT_BYTES: u64 = (OUT_WORDS * 4) as u64;
pub(crate) const DATA_WORDS: u64 = 64;
pub(crate) const DATA_BYTES: u64 = DATA_WORDS * 4;
pub(crate) const SENTINEL_OFFSET: u64 = 2 * DATA_BYTES;
/// 0 to 2 show nothing in the final set.
pub(crate) const OUT_SLOT: u32 = 3;
pub(crate) const SRC_BASE: u32 = 8;
pub(crate) const DST_BASE: u32 = 16;
pub(crate) const SRC_SAMPLER: u32 = 2;
pub(crate) const DST_SAMPLER: u32 = 5;
pub(crate) const IMG_DIM: usize = 4;
pub(crate) const A_SEED: u32 = 0xA000_0000;
pub(crate) const B_SEED: u32 = 0xB000_0000;

const READ_SPV: &[u8] = include_bytes!("five_arrays.comp.spv");

pub(crate) fn a_word(i: u64) -> u32 {
    A_SEED + i as u32
}

pub(crate) fn b_word(i: u64) -> u32 {
    B_SEED + i as u32
}

pub(crate) fn texel_rgba(x: usize, y: usize) -> [u8; 4] {
    [(x * 40 + 10) as u8, (y * 50 + 20) as u8, (0x80 + x * y) as u8, (0xF0 + x) as u8]
}

pub(crate) struct Data {
    pub(crate) out: BufferId,
    sentinel_src: BufferId,
    pub(crate) readback: BufferId,
    pub(crate) in_a: BufferId,
    pub(crate) in_b: BufferId,
    img: ImageId,
}

pub(crate) fn mapped(backend: &VulkanBackend, b: BufferId) -> *mut u8 {
    backend.buffer_mapped_ptr(b).expect("buffer must be host-mapped")
}

fn card(backend: &VulkanBackend, size: u64) -> BufferId {
    backend
        .create_buffer(MemoryKind::Card, MemoryPool::Bind, size, true, false)
        .expect("create card buffer failed")
}

impl Data {
    pub(crate) fn new(backend: &VulkanBackend) -> Self {
        let in_a = card(backend, DATA_BYTES);
        let in_b = card(backend, DATA_BYTES);
        let out = card(backend, OUT_BYTES);
        let data_up = backend
            .create_buffer(MemoryKind::Upload, MemoryPool::Upload, SENTINEL_OFFSET + OUT_BYTES, false, false)
            .expect("create data upload failed");
        let readback = backend
            .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, OUT_BYTES, false, false)
            .expect("create readback failed");
        unsafe {
            let words = std::slice::from_raw_parts_mut(
                mapped(backend, data_up).cast::<u32>(),
                (SENTINEL_OFFSET + OUT_BYTES) as usize / 4,
            );
            for i in 0..DATA_WORDS {
                words[i as usize] = a_word(i);
                words[(DATA_WORDS + i) as usize] = b_word(i);
            }
            words[(SENTINEL_OFFSET / 4) as usize..].fill(SENTINEL);
        }

        let img_desc = ResourceDesc {
            dimension: DIM_TEXTURE2D,
            alignment: 0,
            width: IMG_DIM as u64,
            height: IMG_DIM as u32,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DxgiFormat::R8G8B8A8_UNORM,
            sample_desc: SampleDesc::default(),
            layout: 0,
            flags: 0,
        };
        let img = backend
            .create_image(MemoryPool::Textures, &img_desc, BarrierLayout::COMMON.0, &[], None)
            .expect("create_image failed");
        let mut fp = [PlacedSubresourceFootprint::default()];
        let total = backend.copyable_footprints(&img_desc, 0, 1, 0, &mut fp);
        let img_up = backend
            .create_buffer(MemoryKind::Upload, MemoryPool::Upload, total, false, false)
            .expect("create image upload failed");
        let pitch = fp[0].footprint.row_pitch as usize;
        unsafe {
            std::ptr::write_bytes(mapped(backend, img_up), 0, total as usize);
            for y in 0..IMG_DIM {
                for x in 0..IMG_DIM {
                    let dst = mapped(backend, img_up).add(y * pitch + x * 4);
                    std::ptr::copy_nonoverlapping(texel_rgba(x, y).as_ptr(), dst, 4);
                }
            }
        }

        let cmd = backend
            .create_cmd_list(QueueKind::Graphics, true)
            .expect("create_cmd_list failed");
        backend.cmd_copy_buffer_region(cmd, in_a, 0, data_up, 0, DATA_BYTES);
        backend.cmd_copy_buffer_region(cmd, in_b, 0, data_up, DATA_BYTES, DATA_BYTES);
        backend.cmd_copy_texture_region(
            cmd,
            &TextureCopyLocation::SubresourceIndex { image: img, subresource: 0 },
            [0, 0, 0],
            &TextureCopyLocation::PlacedFootprint { buffer: img_up, footprint: fp[0] },
            None,
        );
        backend.cmd_legacy_barriers(
            cmd,
            &[LegacyBarrier::ImageTransition {
                image: img,
                subresource: u32::MAX,
                before: ResourceState::COPY_DEST.0,
                after: ResourceState::NON_PIXEL_SHADER_RESOURCE.0,
            }],
        );
        let to_shader = |buffer| BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0],
            access: [
                BarrierAccess::COPY_DEST.0,
                BarrierAccess::SHADER_RESOURCE.0 | BarrierAccess::UNORDERED_ACCESS.0,
            ],
            buffer,
            offset: 0,
            size: DATA_BYTES,
        };
        backend.cmd_barrier(cmd, &[], &[], &[to_shader(in_a), to_shader(in_b)]);
        submit_and_wait(backend, QueueKind::Graphics, cmd);
        backend.destroy_cmd_list(cmd);
        backend.destroy_buffer(img_up);

        Self { out, sentinel_src: data_up, readback, in_a, in_b, img }
    }

    pub(crate) fn destroy(&self, backend: &VulkanBackend) {
        for buffer in [self.out, self.sentinel_src, self.readback, self.in_a, self.in_b] {
            backend.destroy_buffer(buffer);
        }
        backend.destroy_image(self.img);
    }
}

pub(crate) fn write_out(backend: &VulkanBackend, views: DescHeapHandle, slot: u32, data: &Data) {
    backend.write_uav_buffer(
        views,
        slot,
        data.out,
        &BufferUavDesc {
            format: DxgiFormat::UNKNOWN,
            first_element: 0,
            num_elements: OUT_WORDS as u32,
            structure_byte_stride: 4,
            counter_offset_in_bytes: 0,
            flags: 0,
            counter_buffer: None,
        },
    );
}

/// The three views and the sampler the program reads, at `base` and at `sampler`; `views` and `samplers` name the set or the heaps.
pub(crate) fn write_views(backend: &VulkanBackend, [views, samplers]: [DescHeapHandle; 2], data: &Data, base: u32, sampler: u32) {
    backend.write_srv_buffer(
        views,
        base,
        data.in_a,
        &BufferSrvDesc {
            format: DxgiFormat::R32_UINT,
            first_element: 0,
            num_elements: DATA_WORDS as u32,
            structure_byte_stride: 0,
            flags: 0,
            byte_offset: 0,
        },
    );
    backend.write_uav_buffer(
        views,
        base + 1,
        data.in_b,
        &BufferUavDesc {
            format: DxgiFormat::R32_UINT,
            first_element: 0,
            num_elements: DATA_WORDS as u32,
            structure_byte_stride: 0,
            counter_offset_in_bytes: 0,
            flags: 0,
            counter_buffer: None,
        },
    );
    backend.write_srv_image(
        views,
        base + 2,
        data.img,
        &ImageSrvDesc {
            format: DxgiFormat::R8G8B8A8_UNORM,
            dimension: 4,
            component_mapping: ComponentMapping::DEFAULT,
            most_detailed_mip: 0,
            mip_levels: 1,
            first_array_slice: 0,
            array_size: 1,
            plane_slice: 0,
            resource_min_lod_clamp: 0.0,
        },
    );
    backend.write_sampler(
        samplers,
        sampler,
        &SamplerDesc {
            filter: 0,
            address_u: 3,
            address_v: 3,
            address_w: 3,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: [0.0; 4],
            min_lod: 0.0,
            max_lod: f32::MAX,
        },
    );
}

/// `run` binds the program and dispatches it; what it left in `out` goes to `readback`.
pub(crate) fn record(backend: &VulkanBackend, data: &Data, readback: BufferId, run: impl FnOnce(CmdListHandle)) -> CmdListHandle {
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_region(cmd, data.out, 0, data.sentinel_src, SENTINEL_OFFSET, OUT_BYTES);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::UNORDERED_ACCESS.0],
            buffer: data.out,
            offset: 0,
            size: OUT_BYTES,
        }],
    );
    run(cmd);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COPY.0],
            access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
            buffer: data.out,
            offset: 0,
            size: OUT_BYTES,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, data.out, 0, OUT_BYTES);
    cmd
}

pub(crate) fn read_words(backend: &VulkanBackend, readback: BufferId) -> Vec<u32> {
    unsafe { std::slice::from_raw_parts(mapped(backend, readback).cast::<u32>(), OUT_WORDS) }.to_vec()
}

pub(crate) fn assert_set0_contents(got: &[u32], phase: &str) {
    assert_set0_contents_from(got, phase, a_word);
}

pub(crate) fn assert_set0_contents_from(got: &[u32], phase: &str, slot_x_word: fn(u64) -> u32) {
    let t = texel_rgba(2, 1).map(u32::from);
    let want = [
        slot_x_word(5),
        slot_x_word(6),
        b_word(7),
        b_word(8),
        b_word(9),
        t[0],
        t[1],
        t[2],
        t[3],
        DATA_WORDS as u32,
    ];
    assert_eq!(
        got[..want.len()],
        want,
        "{phase}: [ssbo, utexel, ssbo(uav), stexel, utexel(uav), rgba x4, length]"
    );
    assert!(
        got[want.len()..].iter().all(|&w| w == SENTINEL),
        "{phase}: stray stores past the result words: {got:x?}"
    );
}

pub(super) struct Fixture {
    pub(super) pso: PipelineId,
    data: Data,
}

pub(super) fn setup(backend: &records::Records) -> Fixture {
    let hash = 0x7732_B1D0_0002;
    let pso = backend
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Compute, Arc::from(READ_SPV), hash, None),
            schema: records::schema(),
            cache_key: hash,
        })
        .expect("create_compute_pipeline failed");
    let data = Data::new(backend);
    write_out(backend, backend.set(), OUT_SLOT, &data);
    write_views(backend, [backend.set(); 2], &data, SRC_BASE, SRC_SAMPLER);
    Fixture { pso, data }
}

fn dispatch_from(backend: &VulkanBackend, fx: &Fixture, base: u32, sampler: u32, run: impl FnOnce(CmdListHandle)) -> Vec<u32> {
    unsafe { std::ptr::write_bytes(mapped(backend, fx.data.readback), 0xAA, OUT_BYTES as usize) };
    let cmd = record(backend, &fx.data, fx.data.readback, |cmd| {
        records::bind_compute(backend, cmd, fx.pso, &records::compute_words([0; 2], &[base, sampler]));
        run(cmd);
    });
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);
    read_words(backend, fx.data.readback)
}

/// The words of `out` after `run` dispatched the fixture's program.
pub(super) fn dispatch_with(backend: &VulkanBackend, fx: &Fixture, run: impl FnOnce(CmdListHandle)) -> Vec<u32> {
    dispatch_from(backend, fx, SRC_BASE, SRC_SAMPLER, run)
}

#[test]
fn vk_set0_contents_readback() {
    let Some(backend) = records::own() else { return };
    let fx = setup(&backend);
    let read = |base, sampler| dispatch_from(&backend, &fx, base, sampler, |cmd| backend.cmd_dispatch(cmd, 1, 1, 1));
    assert_set0_contents(&read(SRC_BASE, SRC_SAMPLER), "written descriptors");
    write_views(&backend, [backend.set(); 2], &fx.data, DST_BASE, DST_SAMPLER);
    assert_set0_contents(&read(DST_BASE, DST_SAMPLER), "descriptors written at other slots");
    assert_set0_contents(&read(SRC_BASE, SRC_SAMPLER), "the first slots after that");
    backend.destroy_pipeline(fx.pso);
    fx.data.destroy(&backend);
}
