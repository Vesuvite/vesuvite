//! The stencil of a depth texture shaders also write, on the card: every way of reading it must see the last write, bit for bit, whichever of its two images has it.
//! `cargo test -p vesuvite-gpu --lib list::stencil_card -- --ignored`, each test in a process of its own; for validation, which the control needs, also `VSV_VK_DEBUG=1 VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_VALIDATE_SYNC=1`.

use std::sync::Arc;

use vesuvite_gpu_abi::{
    BarrierAccess, BarrierSync, BlendDesc, BufferId, ComponentMapping, ComputePipelineDesc, DepthStencilDesc,
    DepthStencilDesc1, DepthStencilOpDesc, DescHeapHandle, DxgiFormat, GlobalBarrier, GraphicsPipelineDesc, HostBackend,
    ImageId, ImageSrvDesc, IndexStripCut, MemoryKind, MemoryPool, PipelineId, PlacedSubresourceFootprint, PrimitiveTopologyType, QueueKind,
    RasterizerDesc, RecordsBind, Rect, RtFormatArray, SampleDesc, SamplerDesc, ShaderBytecode, ShaderStage, ShaderTarget, StageBindingSchema,
    TextureCopyLocation, ViewWrite, Viewport,
    graphics_heap::HELD,
    interface::ShaderInterface,
    push_plan::{PUSH_WORDS, ROOTS_AT},
    view_record::{Content, unpack},
};

use super::*;
use crate::descriptor::cardrec::{at_bind, shared, slots, work_off};
use crate::host::{Host, HostList};
use crate::pipeline::host::{GraphicsState, HostPipeline};
use crate::resource::stencil_home::{CopyFor, IN_DEPTH, IN_TWIN, copies};
use crate::resource::{HostTexture, Twin};

mod cases;
mod tap;

const W: u32 = 250;
const H: u32 = 130;
const TEXELS: usize = (W * H) as usize;
const SLOTS: u32 = 256;
/// Of the final set's samplers: no sampler heap of the title's is made here, whose places these are.
const SAMPLER_SLOT: u32 = 1;
/// Of the final set, for the test's own view: the last slot of a chunk is no single view's, and nobody here comes near the last chunk.
const OLD_WAY_SLOT: u32 = slots::SLOTS - 1;

const UNORDERED: u32 = 0x8;
const DEPTH_WRITE: u32 = 0x10;
const SHADER_READ: u32 = 0x40;
const COPY_FROM: u32 = 0x800;
const COPY_TO: u32 = 0x400;

const VERTEX: &[u8] = include_bytes!("../../../vesuvite-gpu-vk/src/shaders/depth_plane.vert.spv");
const WRITE: &[u8] = include_bytes!("stencil_card/write.comp.spv");
const READ: &[u8] = include_bytes!("stencil_card/read.comp.spv");

/// A title format of a depth texture with stencil: its typeless name, the target's, the stencil view's.
#[derive(Clone, Copy, Debug)]
struct Format {
    texture: u32,
    target: u32,
    stencil: u32,
    host_target: u32,
}

const FORMATS: [Format; 3] = [
    Format { texture: 118, target: 118, stencil: 120, host_target: 45 },
    Format { texture: 44, target: 45, stencil: 47, host_target: 45 },
    Format { texture: 19, target: 20, stencil: 22, host_target: 20 },
];

struct Card {
    host: &'static Host,
    backend: &'static dyn HostBackend,
    heap: This,
    /// The final set 0.
    set: DescHeapHandle,
    write: PipelineId,
    read: PipelineId,
    out: BufferId,
    next_place: u32,
    cases: u32,
}

fn shader(stage: ShaderStage, bytes: &[u8], hash: u64) -> ShaderBytecode {
    ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(bytes), hash, None)
}

/// What every pipeline here is made for.
fn records() -> StageBindingSchema {
    StageBindingSchema { interface: Some(ShaderInterface::Records { k_high: 0 }), ..StageBindingSchema::default() }
}

fn compute_desc(bytes: &[u8], hash: u64) -> ComputePipelineDesc {
    ComputePipelineDesc { cs: shader(ShaderStage::Compute, bytes, hash), schema: records(), cache_key: hash }
}

/// A graphics pipeline with no colour target and no depth test.
fn stencil_desc(format: Format, read_mask: u8, write_mask: u8, func: u32) -> GraphicsPipelineDesc {
    let face = DepthStencilOpDesc { stencil_fail_op: 1, stencil_depth_fail_op: 1, stencil_pass_op: 3, stencil_func: func };
    let base = DepthStencilDesc {
        depth_enable: 0,
        depth_write_mask: 0,
        depth_func: 8,
        stencil_enable: 1,
        stencil_read_mask: read_mask,
        stencil_write_mask: write_mask,
        front_face: face,
        back_face: face,
    };
    let key = 0x5354_4500_0000 | u64::from(format.host_target) << 24 | u64::from(func) << 16 | u64::from(read_mask) << 8 | u64::from(write_mask);
    GraphicsPipelineDesc {
        vs: Some(shader(ShaderStage::Vertex, VERTEX, 0x5354_454e_0003)),
        ms: None,
        ps: None,
        gs: None,
        stage0_schema: records(),
        ps_schema: records(),
        blend: BlendDesc::default(),
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: 1, depth_clip_enable: 1, ..RasterizerDesc::default() },
        depth_stencil: DepthStencilDesc1 { base, depth_bounds_test_enable: 0 },
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats: RtFormatArray::default(),
        dsv_format: DxgiFormat(format.host_target),
        sample_desc: SampleDesc::default(),
        quad_mask: None,
        cache_key: key,
    }
}

/// The words of a dispatch's push data that its shader reads, the head with them.
const FIRST: std::ops::Range<u8> = 0..6;
/// Of a draw's: none but the host's.
const DRAWN: std::ops::Range<u8> = 0..ROOTS_AT;

/// The push data of a dispatch: a head of zeros, then `user`.
fn pushed(user: [u32; 4]) -> [u32; PUSH_WORDS as usize] {
    let mut words = [0; PUSH_WORDS as usize];
    words[2..6].copy_from_slice(&user);
    words
}

/// The title's view heap, of `SLOTS` places, where shaders look for its records.
fn view_heap() -> This {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE | libc::MAP_NORESERVE;
    // SAFETY: a mapping of its own where nothing else is.
    let at = unsafe { libc::mmap(HELD.at as *mut libc::c_void, HELD.len as usize, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0) };
    assert_eq!(at as u64, HELD.at, "the title's addresses are free in this process");
    // The description, then the address and size the title places the heap at.
    let words = [0u32, SLOTS, 1, 0, HELD.at as u32, (HELD.at >> 32) as u32, SLOTS * 32, 0];
    let iid = guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
    let mut heap: This = std::ptr::null_mut();
    assert_eq!(crate::descriptor::create_heap(std::ptr::null_mut(), words.as_ptr().cast(), &raw const iid, &raw mut heap), 0);
    assert_eq!(crate::descriptor::heap(heap).handle(0), Some(HELD.at));
    assert!(shared::all().is_some(), "the heap has records");
    heap
}

impl Card {
    fn new() -> Self {
        tap::listen();
        let backend = tap::device();
        assert_eq!(backend.records_refusal(), None);
        crate::backend::install_backend(Box::new(backend));
        let host = crate::host::host().expect("a host");
        let backend = crate::backend::require_backend();
        crate::pipeline::interface::as_asked().expect("the card runs records");
        assert!(crate::pipeline::interface::run().is_ok(), "{:?}", crate::pipeline::interface::run().err());
        let set = shared::final_heap().expect("a final set");
        let heap = view_heap();
        let nearest = SamplerDesc {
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
        };
        assert_eq!(backend.write_sampler_checked(set, SAMPLER_SLOT, &nearest), ViewWrite::Written);
        let compute = |bytes, hash| backend.create_compute_pipeline(&compute_desc(bytes, hash)).expect("compute pipeline");
        let (write, read) = (compute(WRITE, 0x5354_454e_0001), compute(READ, 0x5354_454e_0002));
        let out = backend.create_buffer(MemoryKind::Card, MemoryPool::Bind, 8 * TEXELS as u64, true, false).expect("output buffer");
        assert_ne!(backend.buffer_gpu_address(out), 0, "shaders write it by its address");
        Self { host, backend, heap, set, write, read, out, next_place: 0, cases: 0 }
    }

    /// The next unused place of the view heap.
    fn place(&mut self) -> u64 {
        let place = self.next_place;
        self.next_place += 1;
        crate::descriptor::heap(self.heap).handle(place).expect("a place of the heap")
    }

    fn case(&mut self, name: &str, format: Format) {
        self.cases += 1;
        println!("case {}: {name}, format {}", self.cases, format.texture);
    }

    /// A graphics pipeline of [`stencil_desc`], and the title's words of its state.
    fn stencil_pipeline(&self, format: Format, read_mask: u8, write_mask: u8, func: u32) -> HostPipeline {
        let desc = stencil_desc(format, read_mask, write_mask, func);
        let made = self.backend.create_graphics_pipeline(&desc).expect("stencil pipeline");
        HostPipeline::test_graphics(made, "stencil test draw", GraphicsState::test_stencil(desc.depth_stencil.base))
    }

    fn list(&self) -> Recording<'_> {
        let iid = |i: &Iid| std::ptr::from_ref(i);
        let (mut allocator, mut list): (This, This) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(create_allocator(std::ptr::null_mut(), 0, iid(&ALLOCATOR_IIDS[0]), &raw mut allocator), S_OK);
        assert_eq!(create_list(std::ptr::null_mut(), 0, 0, allocator, std::ptr::null_mut(), iid(&LIST_IIDS[0]), &raw mut list), S_OK);
        Recording { card: self, list }
    }

    fn submit(&self, lists: &[&Recording<'_>]) {
        self.send(lists);
        self.host.wait_idle();
        self.host.reap_in_flight();
    }

    /// Gives `lists` to the card, as `ExecuteCommandLists` does, and waits for nothing it does.
    fn send(&self, lists: &[&Recording<'_>]) {
        let named: Vec<This> = lists.iter().map(|l| l.list).collect();
        settle_submitted(&named);
        let named = borrow(&named);
        for list in named.hosts() {
            assert_eq!(list.fault(), None);
        }
        self.host.execute(&named.hosts());
    }

    fn readback(&self, bytes: u64) -> BufferId {
        self.backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, bytes, false, false).expect("readback")
    }

    fn mapped<'a>(&self, buffer: BufferId, bytes: usize) -> &'a [u8] {
        let at = self.backend.buffer_mapped_ptr(buffer).expect("mapped").cast_const();
        // SAFETY: the buffer has `bytes` bytes, lives for the test, and the list that filled it has run.
        unsafe { std::slice::from_raw_parts(at, bytes) }
    }

    /// Runs `record` in a list of the backend's alone, unseen by the code under test.
    fn aside(&self, record: impl FnOnce(vesuvite_gpu_abi::CmdListHandle)) {
        let cmd = self.backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
        let all = [GlobalBarrier { sync: [BarrierSync::ALL.0; 2], access: [BarrierAccess::COMMON.0; 2] }];
        self.backend.cmd_barrier(cmd, &all, &[], &[]);
        record(cmd);
        self.backend.cmd_barrier(cmd, &all, &[], &[]);
        assert_eq!(self.backend.cmd_fault(cmd), None);
        self.backend.close_cmd_list(cmd).expect("closed");
        let value = self.host.submit(QueueKind::Graphics, &[cmd]).expect("submitted");
        assert!(self.host.wait_fence(value));
        self.backend.destroy_cmd_list(cmd);
    }

    /// The control: whether the validation layer looks at the order at all.
    fn unordered_copies_reported(&self) -> bool {
        tap::looks_at_the_order(self.backend)
    }

    /// The bytes of subresource `sub` of `image`, rows packed, and how many a texel has.
    fn raw(&self, image: ImageId, sub: u32) -> (Vec<u8>, usize) {
        let desc = self.backend.image_desc(image);
        let mut at = [PlacedSubresourceFootprint::default()];
        let bytes = self.backend.copyable_footprints(&desc, sub, 1, 0, &mut at);
        let buffer = self.readback(bytes);
        self.aside(|cmd| {
            let dst = TextureCopyLocation::PlacedFootprint { buffer, footprint: at[0] };
            let src = TextureCopyLocation::SubresourceIndex { image, subresource: sub };
            self.backend.cmd_copy_texture_region_host(cmd, &dst, [0, 0, 0], &src, None);
        });
        let pitch = at[0].footprint.row_pitch as usize;
        let all = self.mapped(buffer, bytes as usize);
        let row = all.len() - pitch * (H as usize - 1);
        let texel = row / W as usize;
        let mut rows: Vec<u8> = (0..H as usize).flat_map(|y| all[y * pitch..][..W as usize * texel].iter().copied()).collect();
        if sub == 0 && desc.format.0 == 44 {
            // A copied 24-bit depth leaves the fourth byte undefined.
            rows.iter_mut().skip(3).step_by(4).for_each(|b| *b = 0);
        }
        self.backend.destroy_buffer(buffer);
        (rows, texel)
    }

    /// The stencil as the replaced code gave it to a shader: copied from the twin into the depth image, and read through a view of that.
    fn old_way(&self, t: &Texture) -> Vec<u32> {
        let words = t.view_words();
        let desc = ImageSrvDesc {
            format: DxgiFormat(crate::resource::pc_format(words[0])),
            dimension: 4,
            component_mapping: ComponentMapping(words[2]),
            most_detailed_mip: 0,
            mip_levels: 1,
            first_array_slice: 0,
            array_size: 1,
            plane_slice: 1,
            resource_min_lod_clamp: 0.0,
        };
        assert_eq!(self.backend.write_srv_image_checked(self.set, OLD_WAY_SLOT, t.host.image, &desc), ViewWrite::Written);
        let buffer = self.readback(8 * TEXELS as u64);
        self.aside(|cmd| {
            let dst = TextureCopyLocation::SubresourceIndex { image: t.host.image, subresource: 1 };
            let src = TextureCopyLocation::SubresourceIndex { image: t.twin.colour.image, subresource: 0 };
            self.backend.cmd_copy_texture_region(cmd, &dst, [0, 0, 0], &src, None);
            let all = [GlobalBarrier { sync: [BarrierSync::ALL.0; 2], access: [BarrierAccess::COMMON.0; 2] }];
            self.backend.cmd_barrier(cmd, &all, &[], &[]);
            self.record_read(cmd, OLD_WAY_SLOT, buffer);
        });
        self.backend.clear_final_slots(&[OLD_WAY_SLOT]);
        self.words(buffer)
    }

    fn words(&self, buffer: BufferId) -> Vec<u32> {
        self.mapped(buffer, 8 * TEXELS).chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn dispatch(&self, cmd: vesuvite_gpu_abi::CmdListHandle, pipeline: PipelineId, user: [u32; 4]) {
        let bind = RecordsBind { compute: true, pipeline: Some(pipeline), push: &pushed(user), first: FIRST, pixel: 0..0 };
        self.backend.cmd_bind_records(cmd, &bind).expect("a records bind");
        self.backend.cmd_dispatch(cmd, W.div_ceil(8), H.div_ceil(8), 1);
    }

    /// Has shaders write the stencil the final set shows in `slot`.
    fn dispatch_write(&self, cmd: vesuvite_gpu_abi::CmdListHandle, slot: u32, seed: u32) {
        self.dispatch(cmd, self.write, [slot, seed, 0, 0]);
    }

    /// Has a shader read the stencil the final set shows in `slot` into the output buffer.
    fn dispatch_read(&self, cmd: vesuvite_gpu_abi::CmdListHandle, slot: u32) {
        let out = self.backend.buffer_gpu_address(self.out);
        self.dispatch(cmd, self.read, [slot, SAMPLER_SLOT, out as u32, (out >> 32) as u32]);
    }

    fn record_read(&self, cmd: vesuvite_gpu_abi::CmdListHandle, slot: u32, into: BufferId) {
        let sync = |from: (BarrierSync, BarrierAccess), to: (BarrierSync, BarrierAccess)| {
            let one = GlobalBarrier { sync: [from.0.0, to.0.0], access: [from.1.0, to.1.0] };
            self.backend.cmd_barrier(cmd, &[one], &[], &[]);
        };
        let (shader, copy) = ((BarrierSync::COMPUTE_SHADING, BarrierAccess::UNORDERED_ACCESS), (BarrierSync::COPY, BarrierAccess::COPY_SOURCE));
        sync(copy, shader);
        self.dispatch_read(cmd, slot);
        sync(shader, copy);
        self.backend.cmd_copy_buffer_region(cmd, into, 0, self.out, 0, 8 * TEXELS as u64);
    }
}

/// A title texture with its views, and what its stencil must hold.
struct Texture {
    this: This,
    format: Format,
    target: u64,
    /// Places of the view heap.
    reads: u64,
    writes: u64,
    host: Arc<HostTexture>,
    twin: Arc<Twin>,
    depth: Vec<u8>,
    model: Vec<u8>,
}

impl Texture {
    fn view_words(&self) -> [u32; 10] {
        let mut w = [0u32; 10];
        (w[0], w[1], w[2], w[5], w[6]) = (self.format.stencil, 4, 0x1688, 1, 1);
        w
    }

    /// Its depth filled with a slope no two rows of which are alike, its stencil with 0x11 by a clear.
    fn new(card: &mut Card, format: Format) -> Self {
        let mut desc = [0u32; 14];
        (desc[0], desc[2], desc[4], desc[6]) = (3, 0x1_0000, W, H);
        (desc[7], desc[8], desc[9], desc[12]) = (1 | 1 << 16, format.texture, 1, 6);
        let this = crate::resource::test_committed_texture(&desc);
        let (host, twin) = crate::resource::tracked_stencil(this).expect("a stencil of its own state");
        assert_eq!(twin.stencil.rest(), IN_DEPTH);
        let target = std::ptr::from_ref(Box::leak(Box::new([0u64; 16]))) as u64;
        crate::descriptor::create_dsv(std::ptr::null_mut(), this, &[format.target, 3, 0, 0, 0, 0], target);
        let mut t = Self { this, format, target, reads: card.place(), writes: 0, host, twin, depth: Vec::new(), model: vec![0x11; TEXELS] };
        // The shader view first: it is made on the depth image.
        crate::descriptor::create_srv(std::ptr::null_mut(), this, &t.view_words(), t.reads);
        let l = card.list();
        l.barrier(&t, 0, DEPTH_WRITE);
        for y in 0..H as i32 {
            l.clear(&mut t, 3, y as f32 / H as f32, 0x11, Some([0, y, W as i32, y + 1]));
        }
        l.close();
        card.submit(&[&l]);
        l.done();
        t.depth = card.raw(t.host.image, 0).0;
        let distinct: std::collections::BTreeSet<&[u8]> = t.depth.chunks_exact(t.depth.len() / H as usize).collect();
        assert_eq!(distinct.len(), H as usize, "every row has a depth of its own");
        assert_eq!(card.raw(t.host.image, 1).0, t.model);
        t.writes = card.place();
        let mut w = [0u32; 10];
        (w[0], w[1], w[3]) = (format.stencil, 4, 1);
        crate::descriptor::create_uav(std::ptr::null_mut(), this, std::ptr::null_mut(), &w, t.writes);
        t
    }

    fn wrote(&mut self, seed: u32) {
        for (i, texel) in self.model.iter_mut().enumerate() {
            let (x, y) = (i as u32 % W, i as u32 / W);
            *texel = (x * 7 + y * 13 + seed) as u8;
        }
    }

    /// What the read shader must have written: the components of a stencil view, and the green of a gather's four texels.
    fn expected(&self) -> Vec<u32> {
        let at = |x: u32, y: u32| u32::from(self.model[(y.min(H - 1) * W + x.min(W - 1)) as usize]);
        (0..H)
            .flat_map(|y| (0..W).map(move |x| (x, y)))
            .flat_map(|(x, y)| {
                let fetched = at(x, y) << 8 | 1 << 24;
                [fetched, at(x, y + 1) | at(x + 1, y + 1) << 8 | at(x + 1, y) << 16 | at(x, y) << 24]
            })
            .collect()
    }

    /// The images said to have the stencil have it, and the depth is what it was.
    fn check_images(&self, card: &Card, what: &str) {
        let rest = self.twin.stencil.rest();
        assert_ne!(rest & (IN_DEPTH | IN_TWIN), 0, "{what}");
        if rest & IN_DEPTH != 0 {
            assert_same(&card.raw(self.host.image, 1).0, &self.model, &format!("{what}: the depth image's stencil"));
        }
        if rest & IN_TWIN != 0 {
            assert_same(&card.raw(self.twin.colour.image, 0).0, &self.model, &format!("{what}: the twin"));
        }
        assert_same(&card.raw(self.host.image, 0).0, &self.depth, &format!("{what}: the depth"));
    }
}

#[track_caller]
fn assert_same<T: PartialEq + std::fmt::Debug>(got: &[T], want: &[T], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let wrong = got.iter().zip(want).filter(|(g, w)| g != w).count();
    if let Some(i) = got.iter().zip(want).position(|(g, w)| g != w) {
        panic!("{what}: {wrong} of {} differ, the first at {i}: {:?} for {:?}", got.len(), got[i], want[i]);
    }
}

/// The slot of the final set that a bind of now finds for the image view at `handle`.
fn slot_of(handle: u64) -> u32 {
    work_off();
    let (content, _) = unpack(at_bind::record_at(handle)).expect("a record");
    let Content::Numbered { number, .. } = content else { panic!("the record at {handle:#x} is of no image: {content:?}") };
    let slot = at_bind::slot_now(number);
    assert_ne!(slot, slots::NULL_SLOT, "the view at {handle:#x} shows something");
    slot
}

/// The image the final set shows in `slot`.
fn shown_in(slot: u32) -> ImageId {
    use crate::descriptor::cardrec::now::ShownId;
    match at_bind::shown_in(slot).expect("a slot in use").0.id() {
        ShownId::Image(image) => image,
        ShownId::Structure(_) => panic!("slot {slot} shows a ray structure"),
    }
}

struct Recording<'a> {
    card: &'a Card,
    list: This,
}

impl Recording<'_> {
    fn with<R>(&self, f: impl FnOnce(&HostList, &mut crate::draw::State) -> R) -> R {
        with_recording(self.list, f).expect("one of our lists")
    }

    fn barrier(&self, t: &Texture, before: u32, after: u32) {
        self.with(|list, _| crate::barriers::title_transition(list, t.this as usize, u32::MAX, before, after));
    }

    /// Has the list use the view at `handle` as a bind of a table that holds it does; the slot its shaders find.
    fn bind(&self, handle: u64) -> u32 {
        self.with(|list, state| state.test_use_view(list, handle));
        slot_of(handle)
    }

    fn write(&self, t: &mut Texture, seed: u32) {
        self.write_shared(t, seed);
        t.wrote(seed);
    }

    /// [`Self::write`] while another thread looks at `t`.
    fn write_shared(&self, t: &Texture, seed: u32) {
        let slot = self.bind(t.writes);
        self.with(|list, _| self.card.dispatch_write(list.cmd(), slot, seed));
    }

    fn read(&self, t: &Texture) -> BufferId {
        let slot = self.bind(t.reads);
        let into = self.card.readback(8 * TEXELS as u64);
        self.with(|list, _| self.card.record_read(list.cmd(), slot, into));
        into
    }

    /// Clears the planes `flags` name, in `rect` or whole.
    fn clear(&self, t: &mut Texture, flags: u32, depth: f32, stencil: u8, rect: Option<[i32; 4]>) {
        let rects: Vec<super::Rect> = rect.iter().map(|r| super::Rect { left: r[0], top: r[1], right: r[2], bottom: r[3] }).collect();
        clear_dsv(self.list, t.target, flags, depth, stencil, rects.len() as u32, rects.as_ptr());
        let [x0, y0, x1, y1] = rect.unwrap_or([0, 0, W as i32, H as i32]);
        if flags & 2 != 0 {
            for y in y0..y1 {
                t.model[(y * W as i32 + x0) as usize..(y * W as i32 + x1) as usize].fill(stencil);
            }
        }
    }

    /// Draws the rectangle `r` with `p` and stencil reference `reference`, as the title's draws do it; its tables hold both views of the stencil.
    fn draw(&self, t: &mut Texture, p: &HostPipeline, reference: u8, r: [i32; 4], effect: impl Fn(u8) -> u8) {
        self.with(|list, state| {
            state.set_targets(list, &[], crate::descriptor::TargetRef::dsv(t.target));
            state.bring_stencil(list, p);
        });
        self.bind(t.writes);
        self.bind(t.reads);
        self.with(|list, _| {
            let (backend, cmd) = (self.card.backend, list.cmd());
            let bind = RecordsBind { compute: false, pipeline: Some(p.id), push: &pushed([0; 4]), first: DRAWN, pixel: 0..0 };
            backend.cmd_bind_records(cmd, &bind).expect("a records bind");
            backend.cmd_set_primitive_topology(cmd, 4);
            let whole = Viewport { top_left_x: 0.0, top_left_y: 0.0, width: W as f32, height: H as f32, min_depth: 0.0, max_depth: 1.0 };
            backend.cmd_set_viewports(cmd, &[whole]);
            backend.cmd_set_scissors(cmd, &[Rect { left: r[0], top: r[1], right: r[2], bottom: r[3] }]);
            backend.cmd_set_stencil_ref(cmd, u32::from(reference));
            assert!(backend.cmd_draw_instanced(cmd, 3, 1, 0, 0));
        });
        for y in r[1]..r[3] {
            for texel in &mut t.model[(y * W as i32 + r[0]) as usize..(y * W as i32 + r[2]) as usize] {
                *texel = effect(*texel);
            }
        }
    }

    fn copy(&self, dst: &mut Texture, src: &Texture) {
        copy_resource(self.list, dst.this, src.this);
        dst.model.clone_from(&src.model);
        dst.depth.clone_from(&src.depth);
    }

    fn close(&self) {
        close(self.list);
    }

    /// The title lets go of the list, which has run or never will.
    fn done(self) {
        list_release(self.list);
    }
}

/// How many copies each reason took since `before`: into the depth image and into the twin together.
struct Counted([u64; 10]);

const REASONS: [CopyFor; 10] = [
    CopyFor::BarrierIn,
    CopyFor::BarrierOut,
    CopyFor::BarrierRead,
    CopyFor::Draw,
    CopyFor::Clear,
    CopyFor::Copy,
    CopyFor::View,
    CopyFor::Capture,
    CopyFor::Bridge,
    CopyFor::Layered,
];

impl Counted {
    fn now() -> Self {
        Self(REASONS.map(|r| copies(r).iter().sum()))
    }

    #[track_caller]
    fn took(&self, want: &[(CopyFor, u64)]) {
        let now = Self::now();
        for (i, reason) in REASONS.iter().enumerate() {
            let wanted = want.iter().find(|w| w.0 == *reason).map_or(0, |w| w.1);
            assert_eq!(now.0[i] - self.0[i], wanted, "copies for {reason:?}");
        }
    }
}

/// Whether this is the process of the test `name`, in which it is to run: backend, view heap and listener are the process's.
fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_STENCIL_CARD", &format!("list::stencil_card::{name}"), |command| {
        command.arg("--ignored");
    })
}

#[test]
fn every_pipeline_and_push_here_is_of_the_records_interface() {
    let graphics = stencil_desc(FORMATS[0], 0xff, 0xff, 8);
    let schemas = [compute_desc(WRITE, 1).schema, compute_desc(READ, 2).schema, graphics.stage0_schema, graphics.ps_schema];
    assert_eq!(schemas.map(|schema| schema.interface), [Some(ShaderInterface::Records { k_high: 0 }); 4]);
    for bytes in [VERTEX, WRITE, READ] {
        assert_eq!((bytes.len() % 4, &bytes[..4]), (0, &0x0723_0203u32.to_le_bytes()[..]));
    }
    let words = pushed([u32::MAX; 4]);
    assert!(vesuvite_gpu_abi::push_plan::head_is_card_address(&words));
    assert_eq!(words[..2], [0, 0]);
    for first in [FIRST, DRAWN] {
        assert!(first.start == 0 && (ROOTS_AT..=PUSH_WORDS).contains(&first.end));
    }
    assert!(words[usize::from(FIRST.end)..].iter().all(|&word| word == 0), "the card gets every word its shader reads");
}

#[test]
#[ignore = "needs the card"]
fn every_reader_sees_the_last_write_of_the_stencil() {
    if !alone("every_reader_sees_the_last_write_of_the_stencil") {
        return;
    }
    let mut card = Card::new();
    let caps = card.backend.capabilities();
    println!("maintenance8 {}, validation layer {}", caps.has_maintenance8, tap::validated());
    for (message, times) in tap::take_validation() {
        println!("validation at the start, {times} times: {message}");
    }
    for format in FORMATS {
        cases::run(&mut card, format);
    }
    println!("cases run: {}, skipped: 0", card.cases);
    let said = tap::take_validation();
    for (message, times) in &said {
        println!("validation, {times} times: {message}");
    }
    assert!(said.is_empty(), "{} messages of the validation layer", said.len());
    if tap::validated() {
        assert!(card.unordered_copies_reported(), "the layer was not listening, so its silence says nothing");
        println!("validation: no message in {} cases, and the control at the end was reported", card.cases);
    }
}

/// The control of a run under the validation layer: pairs of accesses with nothing between them, and which of them it reports.
#[test]
#[ignore = "needs the card and the validation layer; it is right when the layer complains"]
fn validation_control_reads_the_twin_with_no_barrier() {
    if !alone("validation_control_reads_the_twin_with_no_barrier") {
        return;
    }
    let mut card = Card::new();
    let mut t = Texture::new(&mut card, FORMATS[0]);
    let l = card.list();
    l.barrier(&t, DEPTH_WRITE, UNORDERED);
    l.write(&mut t, 1);
    l.barrier(&t, UNORDERED, SHADER_READ);
    let _ = l.read(&t);
    l.close();
    card.submit(&[&l]);
    assert!(tap::validated(), "the control needs the layer");
    let hazards = |what: &str| {
        let said = tap::take_validation();
        println!("{what}: {said:#?}");
        said.keys().any(|m| m.contains(tap::HAZARD))
    };
    let _ = tap::take_validation();
    let of = |image, subresource| TextureCopyLocation::SubresourceIndex { image, subresource };
    let (depth, twin) = (of(t.host.image, 1), of(t.twin.colour.image, 0));
    let copies = card.unordered_copies_reported();
    let (_, dsv) = crate::descriptor::TargetRef::dsv(t.target).host_dsv().expect("a target");
    card.aside(|cmd| {
        card.backend.cmd_clear_dsv(cmd, t.host.image, &dsv, 2, 0.0, 1, &[]);
        card.backend.cmd_copy_texture_region(cmd, &twin, [0, 0, 0], &depth, None);
    });
    let cleared = hazards("a clear of the stencil and a copy of it");
    card.aside(|cmd| {
        card.dispatch_write(cmd, slot_of(t.writes), 1);
        card.backend.cmd_copy_texture_region(cmd, &depth, [0, 0, 0], &twin, None);
    });
    let written = hazards("a shader's write of the twin and a copy of it");
    card.aside(|cmd| {
        card.dispatch_write(cmd, slot_of(t.writes), 1);
        card.dispatch_read(cmd, slot_of(t.reads));
    });
    let read = hazards("a shader's write of the twin and a shader's read");
    println!("seen by the layer: copies {copies}, clear and copy {cleared}, shader and copy {written}, shader and shader {read}");
    assert!(copies && cleared, "the layer does not see a missing barrier");
}
