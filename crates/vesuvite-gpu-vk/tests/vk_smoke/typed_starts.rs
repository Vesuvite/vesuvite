//! A typed buffer view starts at the title's own element, off the card's coarse limit of 16 bytes too, and ends with the title's last one.

use super::*;

const OUT_WORDS: usize = 16;
const OUT_BYTES: u64 = OUT_WORDS as u64 * 4;
const DATA_BYTES: usize = 256;
const OUT_SLOT: u32 = 3;
const SRV_SLOT: u32 = 8;
const UAV_SLOT: u32 = 9;
const COUNT: u32 = 5;

fn data() -> Vec<u8> {
    (0..DATA_BYTES).map(|i| (i as u8).wrapping_mul(37).wrapping_add(11)).collect()
}

/// The first channel (`channel` bytes) of the view's elements.
fn want(first: u32, texel: usize, channel: usize) -> Vec<u32> {
    let data = data();
    (0..COUNT as usize)
        .map(|i| {
            let at = (first as usize + i) * texel;
            data[at..at + channel].iter().rev().fold(0, |v, &b| v << 8 | u32::from(b))
        })
        .collect()
}

struct Scene<'a> {
    backend: &'a records::Records,
    pso: vesuvite_gpu_abi::PipelineId,
    src: BufferId,
    out: BufferId,
}

impl Scene<'_> {
    fn srv(&self, format: DxgiFormat, first_element: u32, byte_offset: u64) -> vesuvite_gpu_abi::ViewWrite {
        let desc = BufferSrvDesc { format, first_element: first_element.into(), num_elements: COUNT, structure_byte_stride: 0, flags: 0, byte_offset };
        self.backend.write_srv_buffer_checked(self.backend.set(), SRV_SLOT, self.src, &desc)
    }

    fn uav(&self, buffer: BufferId, slot: u32, format: DxgiFormat, first_element: u32, num_elements: u32, stride: u32) -> vesuvite_gpu_abi::ViewWrite {
        let desc = BufferUavDesc { format, first_element: first_element.into(), num_elements, structure_byte_stride: stride, counter_offset_in_bytes: 0, flags: 0, counter_buffer: None };
        self.backend.write_uav_buffer_checked(self.backend.set(), slot, buffer, &desc)
    }

    /// Sizes of the two views, then up to seven elements of each.
    fn read(&self) -> Vec<u32> {
        let b = self.backend;
        let out = b.buffer_mapped_ptr(self.out).expect("mapped").cast::<u32>();
        // SAFETY: inside the buffer; no work that uses it is running.
        unsafe { std::slice::from_raw_parts_mut(out, OUT_WORDS) }.fill(0);
        let cmd = b.create_cmd_list(QueueKind::Graphics, true).expect("list");
        records::bind_compute(b, cmd, self.pso, &records::compute_words([0; 2], &[SRV_SLOT, UAV_SLOT, OUT_SLOT]));
        b.cmd_dispatch(cmd, 1, 1, 1);
        submit_and_wait(b, QueueKind::Graphics, cmd);
        b.destroy_cmd_list(cmd);
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts(out, OUT_WORDS) }.to_vec()
    }
}

#[test]
fn vk_typed_views_start_at_the_titles_own_element() {
    let Some(backend) = records::own() else { return };
    let hash = 0x7479_7065_0001;
    let spv = include_bytes!("typed_starts/read.comp.spv").to_vec();
    let pso = backend
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Compute, Arc::from(spv), hash, None),
            schema: records::schema(),
            cache_key: hash,
        })
        .expect("pipeline");
    let shared = |bytes| backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, bytes, true, false).expect("buffer");
    let (src, out) = (shared(DATA_BYTES as u64), shared(OUT_BYTES));
    let bytes = data();
    // SAFETY: both are DATA_BYTES long.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), backend.buffer_mapped_ptr(src).expect("mapped"), bytes.len()) };
    let scene = Scene { backend: &backend, pso, src, out };
    let written = vesuvite_gpu_abi::ViewWrite::Written;
    assert_eq!(scene.uav(out, OUT_SLOT, DxgiFormat::UNKNOWN, 0, OUT_WORDS as u32, 4), written);

    // R32G32B32A32, R16G16B16A16, R32G32, R16G16, R32, R8G8, R16 and R8, all _UINT, with the bytes of a texel and of its first channel.
    for (format, texel, channel) in [(3, 16, 4), (12, 8, 2), (17, 8, 4), (36, 4, 2), (42, 4, 4), (50, 2, 1), (57, 2, 2), (62, 1, 1)] {
        for first in [0, 1, 3, 7] {
            assert_eq!(scene.srv(DxgiFormat(format), first, 0), written);
            assert_eq!(scene.uav(src, UAV_SLOT, DxgiFormat(format), first, COUNT, 0), written);
            let got = scene.read();
            let want = want(first, texel, channel);
            let at = format!("format {format} from element {first}");
            assert_eq!(got[..2], [COUNT, COUNT], "{at}: the element counts");
            assert_eq!(got[2..7], want, "{at}: read");
            assert_eq!(got[9..14], want, "{at}: read-write");
        }
    }

    // Off the texel itself: refused, and the slot reads 0.
    let refused = vesuvite_gpu_abi::ViewWrite::Failed(vesuvite_gpu_abi::ViewFault::ViewCreateFailed);
    assert_eq!(scene.srv(DxgiFormat(57), 0, 3), refused);
    assert_eq!(scene.read()[2..9], [0; 7], "a refused view reads 0");

    backend.destroy_pipeline(pso);
    backend.destroy_buffer(src);
    backend.destroy_buffer(out);
}
