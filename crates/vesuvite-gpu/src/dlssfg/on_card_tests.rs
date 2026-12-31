//! On the card: a pass writes the title's depth and motion pictures, frame generation copies them, the title writes them again, and a compute shader in a submission of its own reads the copies.
//! `cargo test -p vesuvite-gpu --lib dlssfg::on_card_tests -- --ignored`, in a process of its own; on the software driver by `records/framegen/soft.sh`; with `VSV_VK_DEBUG=1 VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_VALIDATE_SYNC=1` the layer must be there, looks at the order too, and every message is red.

use vesuvite_gpu_abi::push_plan::{PUSH_WORDS, ROOTS_AT};
use vesuvite_gpu_abi::{
    BarrierAccess, BarrierSync, BlendDesc, BufferId, ComponentMapping, ComputePipelineDesc, DepthStencilDesc, DepthStencilDesc1, DepthStencilOpDesc, DescHeapHandle, DsvDesc,
    DxgiFormat, GlobalBarrier, GraphicsPipelineDesc, HostBackend, ImageId, ImageSrvDesc, IndexStripCut, MemoryKind, MemoryPool, PipelineId, PrimitiveTopologyType, QueueKind,
    RasterizerDesc, RecordsBind, Rect, RtFormatArray, RtvDesc, SampleDesc, ShaderBytecode, ShaderStage, ShaderTarget, StageBindingSchema, ViewWrite, Viewport,
    interface::ShaderInterface,
};

use super::*;
use crate::descriptor::cardrec::{shared, slots};
use crate::titlecopy::Frame;

#[path = "../list/stencil_card/held.rs"]
mod held;
#[path = "../list/stencil_card/host_reads.rs"]
mod host_reads;
#[path = "../list/stencil_card/tap.rs"]
mod tap;

use held::Held;
use host_reads::then_the_host_reads;

const SIZE: u32 = 256;
const BANDS: u32 = 16;
const TEXELS: usize = (SIZE * SIZE) as usize;
const BYTES: u64 = 12 * TEXELS as u64;
const ROUNDS: u32 = 12;
/// Rounds sent before the card is waited for.
const AHEAD: u32 = 2;
/// The longest wait for one submission.
const WAIT_NS: u64 = 20_000_000_000;

/// The title's, by the shapes of its TAA2 resolve's inputs in a recorded noon frame: 32-bit depth with stencil, and two halves.
const DEPTH: u32 = 19;
const DEPTH_TARGET: DxgiFormat = DxgiFormat(20);
const DEPTH_READ: DxgiFormat = DxgiFormat(21);
const VECTORS: DxgiFormat = DxgiFormat(34);

const DEPTH_WRITE: u32 = 0x10;
const RENDER_TARGET: u32 = 0x4;
const SHADER_READ: u32 = 0xC0;

const VERTEX: &[u8] = include_bytes!("../../../vesuvite-gpu-vk/src/shaders/depth_plane.vert.spv");
const PIXEL: &[u8] = include_bytes!("on_card_tests/one.frag.spv");
const READ: &[u8] = include_bytes!("on_card_tests/read.comp.spv");

fn code(stage: ShaderStage, bytes: &[u8], hash: u64) -> ShaderBytecode {
    ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(bytes), hash, None)
}

fn records() -> StageBindingSchema {
    StageBindingSchema { interface: Some(ShaderInterface::Records { k_high: 0 }), ..StageBindingSchema::default() }
}

/// Writes the viewport's depth, and the blend factor times (1, 0.5) as the vector.
fn writes(backend: &dyn HostBackend) -> PipelineId {
    const FACTOR: u32 = 14;
    const ZERO: u32 = 1;
    let mut blend = BlendDesc::default();
    let target = &mut blend.render_target[0];
    (target.blend_enable, target.src_blend, target.dest_blend, target.blend_op) = (1, FACTOR, ZERO, 1);
    (target.src_blend_alpha, target.dest_blend_alpha, target.blend_op_alpha, target.render_target_write_mask) = (FACTOR, ZERO, 1, 0xf);
    let mut rt_formats = RtFormatArray::default();
    (rt_formats.num_render_targets, rt_formats.rt_formats[0]) = (1, VECTORS);
    let keep = DepthStencilOpDesc { stencil_fail_op: 1, stencil_depth_fail_op: 1, stencil_pass_op: 1, stencil_func: 8 };
    let base = DepthStencilDesc {
        depth_enable: 1,
        depth_write_mask: 1,
        depth_func: 8,
        stencil_enable: 0,
        stencil_read_mask: 0xff,
        stencil_write_mask: 0xff,
        front_face: keep,
        back_face: keep,
    };
    let desc = GraphicsPipelineDesc {
        vs: Some(code(ShaderStage::Vertex, VERTEX, 0x6667_0001)),
        ms: None,
        ps: Some(code(ShaderStage::Pixel, PIXEL, 0x6667_0002)),
        gs: None,
        stage0_schema: records(),
        ps_schema: records(),
        blend,
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: 1, depth_clip_enable: 1, ..RasterizerDesc::default() },
        depth_stencil: DepthStencilDesc1 { base, depth_bounds_test_enable: 0 },
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats,
        dsv_format: DEPTH_TARGET,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        quad_mask: None,
        cache_key: 0x6667_0003,
    };
    backend.create_graphics_pipeline(&desc).expect("a pipeline")
}

fn texture(format: u32, flags: u32) -> This {
    let mut desc = [0u32; 14];
    (desc[0], desc[2], desc[4], desc[6]) = (3, 0x1_0000, SIZE, SIZE);
    (desc[7], desc[8], desc[9], desc[12]) = (1 | 1 << 16, format, 1, flags);
    crate::resource::test_committed_texture(&desc)
}

/// What the title draws into row band `band` in round `round`: exact in 32 and in 16 bits.
fn value(round: u32, band: u32) -> f32 {
    ((round * 5 + band) % 61 + 1) as f32 / 64.0
}

struct Title {
    host: &'static Host,
    backend: &'static dyn HostBackend,
    pipeline: PipelineId,
    /// The title's objects, and their images.
    this: [This; 2],
    images: [ImageId; 2],
}

impl Title {
    fn turns(&self, list: &HostList, from: [u32; 2], to: [u32; 2]) {
        for i in 0..2 {
            if from[i] != to[i] {
                crate::barriers::title_transition(list, self.this[i] as usize, u32::MAX, from[i], to[i]);
            }
        }
    }

    /// One pass over both pictures: much work that leaves nothing behind it, then a value a band.
    fn draws(&self, list: &HostList, value: impl Fn(u32) -> f32) {
        let (backend, cmd) = (self.backend, list.recording().cmd());
        let rtv = RtvDesc { format: VECTORS, dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
        let dsv = DsvDesc { format: DEPTH_TARGET, dimension: 3, array_size: 1, ..DsvDesc::default() };
        let words = [0; PUSH_WORDS as usize];
        backend.cmd_set_render_targets(cmd, &[(self.images[1], rtv)], Some((self.images[0], dsv)));
        backend.cmd_set_primitive_topology(cmd, 4);
        let band = |of: f32, top: u32, rows: u32| {
            let side = SIZE as f32;
            backend.cmd_set_viewports(cmd, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: side, height: side, min_depth: of, max_depth: of }]);
            backend.cmd_set_blend_factor(cmd, [of; 4]);
            backend.cmd_set_scissors(cmd, &[Rect { left: 0, top: top as i32, right: SIZE as i32, bottom: (top + rows) as i32 }]);
            backend.cmd_bind_records(cmd, &RecordsBind { compute: false, pipeline: Some(self.pipeline), push: &words, first: 0..ROOTS_AT, pixel: 0..0 }).expect("bound");
            assert!(backend.cmd_draw_instanced(cmd, 3, 1, 0, 0));
        };
        (0..64).for_each(|_| band(1.0, 0, SIZE));
        let rows = SIZE / BANDS;
        (0..BANDS).for_each(|i| band(value(i), i * rows, rows));
    }

    fn list(&self) -> HostList {
        HostList::new(self.backend.create_cmd_list(QueueKind::Graphics, true).expect("a list"))
    }

    /// Gives `list` to the card, and holds with it whatever else it uses.
    fn sends<T>(&self, what: &'static str, list: HostList, uses: T) -> Held<(HostList, T)> {
        assert_eq!(list.fault(), None);
        list.close();
        Held::sent(what, (list, uses), |(list, _)| self.host.execute(&[list]))
    }

    fn back<T>(&self, held: Held<(HostList, T)>) -> (HostList, T) {
        held.back(|(list, _)| self.host.through_with(list, WAIT_NS))
    }

    /// Two pictures as shaders see them, each image in a slot of its own for the run.
    fn slots(&self, set: DescHeapHandle, seen: &mut Vec<ImageId>, copies: &InputCopies) -> [u32; 2] {
        [(copies.depth, DEPTH_READ), (copies.vectors, VECTORS)].map(|(image, format)| {
            let known = seen.iter().position(|&i| i == image);
            let at = known.unwrap_or(seen.len());
            // The last slots of the final set: nobody here comes near them.
            let slot = slots::SLOTS - 1 - at as u32;
            // A slot the card may read is never written again.
            if known.is_none() {
                seen.push(image);
                let desc = ImageSrvDesc {
                    format,
                    dimension: 4,
                    component_mapping: ComponentMapping(0x1688),
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    first_array_slice: 0,
                    array_size: 1,
                    plane_slice: 0,
                    resource_min_lod_clamp: 0.0,
                };
                assert_eq!(self.backend.write_srv_image_checked(set, slot, image, &desc), ViewWrite::Written);
            }
            slot
        })
    }

    /// A list that reads the copies as NGX does, in a compute shader, into `out` and from there to a buffer of its own.
    fn reads(&self, read: PipelineId, slots: [u32; 2], out: BufferId) -> (HostList, BufferId) {
        let (backend, list) = (self.backend, self.list());
        let cmd = list.recording().cmd();
        let into = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, BYTES, false, false).expect("a buffer");
        let order = |from: (BarrierSync, BarrierAccess), to: (BarrierSync, BarrierAccess)| {
            backend.cmd_barrier(cmd, &[GlobalBarrier { sync: [from.0.0, to.0.0], access: [from.1.0, to.1.0] }], &[], &[]);
        };
        // The buffer's order alone: none of it names a write of the pictures.
        let (shader, copy) = ((BarrierSync::COMPUTE_SHADING, BarrierAccess::UNORDERED_ACCESS), (BarrierSync::COPY, BarrierAccess::COPY_SOURCE));
        let address = backend.buffer_gpu_address(out);
        assert!(address != 0 && address.is_multiple_of(4), "the shader writes the buffer by its address: {address:#x}");
        let mut words = [0; PUSH_WORDS as usize];
        words[2..6].copy_from_slice(&[slots[0], slots[1], address as u32, (address >> 32) as u32]);
        order(copy, shader);
        backend.cmd_bind_records(cmd, &RecordsBind { compute: true, pipeline: Some(read), push: &words, first: 0..6, pixel: 0..0 }).expect("bound");
        backend.cmd_dispatch(cmd, SIZE / 8, SIZE / 8, 1);
        order(shader, copy);
        backend.cmd_copy_buffer_region(cmd, into, 0, out, 0, BYTES);
        then_the_host_reads(backend, cmd, into, BYTES);
        (list, into)
    }
}

/// The shader writes three words for each texel the depth picture has, and reads the vectors at the same places: both must have the size the buffer is made for.
fn fits(backend: &dyn HostBackend, copies: &InputCopies) {
    for image in [copies.depth, copies.vectors] {
        let desc = backend.image_desc(image);
        assert_eq!((desc.width, desc.height), (u64::from(SIZE), SIZE), "a copy of another size than the buffer is for");
    }
}

fn check(backend: &dyn HostBackend, read: BufferId, round: u32) {
    let from = backend.buffer_mapped_ptr(read).expect("mapped").cast_const().cast::<[f32; 3]>();
    // SAFETY: the buffer holds three floats a texel, and the list that filled it is through.
    let texels = unsafe { std::slice::from_raw_parts(from, TEXELS) };
    let want = |i: usize| {
        let of = value(round, i as u32 / SIZE / (SIZE / BANDS));
        [of, of, of / 2.0]
    };
    let wrong = texels.iter().enumerate().filter(|&(i, got)| *got != want(i)).count();
    let first = texels.iter().enumerate().find(|&(i, got)| *got != want(i));
    assert_eq!(wrong, 0, "round {round}: the first {:?}", first.map(|(i, got)| (i, *got, want(i))));
}

fn said() -> usize {
    let said = tap::take_validation();
    said.iter().for_each(|(line, times)| println!("validation ({times}x): {line}"));
    said.len()
}

#[test]
#[ignore = "needs the graphics card, in a process of its own"]
fn the_copies_hold_what_the_pass_ahead_of_them_drew_and_not_what_the_title_draws_next() {
    generates_for_test();
    tap::listen();
    let backend = tap::device();
    crate::backend::install_backend(Box::new(backend));
    let host = crate::host::host().expect("a host");
    let backend = crate::backend::require_backend();
    if tap::software() {
        println!("NOT SHOWN: the start of the title's run, which the software driver has no memory for; this test reads nothing of it");
    } else {
        crate::pipeline::interface::as_asked().expect("the card runs records");
        assert!(crate::pipeline::interface::run().is_ok());
    }
    let set = shared::final_heap().expect("a final set");
    let this = [texture(DEPTH, 2 | 4), texture(VECTORS.0, 1 | 4)];
    let images = this.map(|t| crate::resource::host_resource(t).expect("made"));
    let title = Title { host, backend, pipeline: writes(backend), this, images };
    let read = ComputePipelineDesc { cs: code(ShaderStage::Compute, READ, 0x6667_0004), schema: records(), cache_key: 0x6667_0004 };
    let read = backend.create_compute_pipeline(&read).expect("a pipeline");
    let out = backend.create_buffer(MemoryKind::Card, MemoryPool::Bind, BYTES, true, false).expect("a buffer");
    if tap::validated() {
        assert!(tap::looks_at_the_order(backend), "the layer was asked for and does not look at the order");
    }
    let (drawn, shown) = ([DEPTH_WRITE, RENDER_TARGET], [SHADER_READ; 2]);
    let (mut seen, mut taken, mut on_their_way) = (Vec::new(), 0, Vec::new());
    for round in 0..ROUNDS {
        let list = title.list();
        title.turns(&list, if round == 0 { [0; 2] } else { shown }, drawn);
        title.draws(&list, |band| value(round, band));
        title.turns(&list, drawn, shown);
        dispatched(&list, || Dispatched::for_test(this[0], this[1], 0.0));
        // The title goes on with the same pictures.
        title.turns(&list, shown, drawn);
        title.draws(&list, |_| 0.0);
        title.turns(&list, drawn, shown);
        let frame = Frame::for_test(u64::from(round) + 1);
        list.framegen.given(frame);
        let list = title.sends("the title's list, its pictures and the copies", list, ());
        let inputs = held(&HANDED).for_present(frame).expect("the frame's inputs");
        taken += 1;
        fits(backend, &inputs.copies);
        let slots = title.slots(set, &mut seen, &inputs.copies);
        let (reads, into) = title.reads(read, slots, out);
        let reads = title.sends("the reader's list, the copies and its buffer", reads, inputs);
        on_their_way.push((round, list, reads, into));
        if (round + 1) % AHEAD == 0 {
            for (round, list, reads, into) in on_their_way.drain(..) {
                let through = (title.back(list), title.back(reads));
                check(backend, into, round);
                drop(through);
                backend.destroy_buffer(into);
            }
        }
    }
    assert_eq!(taken, ROUNDS);
    assert!(seen.len() <= 2 * MOST_COPIES && seen.len() < 2 * ROUNDS as usize, "the pictures are used again: {}", seen.len());
    assert_eq!(said(), 0, "messages of the validation layer");
    println!("validated: {}; ran on the card: {ROUNDS} rounds of {TEXELS} texels in {} pictures", tap::validated(), seen.len());
}
