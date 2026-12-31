use std::sync::Arc;

use vesuvite_gpu_abi::interface::ShaderInterface;
use vesuvite_gpu_abi::{
    DescHeapHandle,
    BarrierLayout, BlendDesc, BufferSrvDesc, ComputePipelineDesc, DepthStencilDesc1, FINAL_VIEW_SLOTS, GraphicsPipelineDesc,
    HostBackend, ImageId, PrimitiveTopologyType, RasterizerDesc, ResourceDesc, RtFormatArray, SampleDesc, ShaderBytecode, ShaderStage,
    ShaderTarget, StageBindingSchema, ViewWrite,
};

use super::*;
use crate::VulkanBackend;
use crate::device_gate::{require_device, skip};
use crate::instance::WindowSurfaceDesc;

#[path = "records_counts_tests.rs"]
mod counts;

#[path = "records_mesh_tests.rs"]
mod mesh;

#[path = "records_plain_tests.rs"]
mod plain;

#[path = "records_rays_tests.rs"]
mod rays;

const RECORDS: Option<ShaderInterface> = Some(ShaderInterface::Records { k_high: 0 });
/// Words a shader of `records_shaders` writes for one draw, and where it puts what it read through set 0 and in the vertex stage.
const ROW: usize = 72;
const VIEW: usize = 64;
const VERTEX: usize = 65;
/// The rows, and one value of its own that the final set shows, at places written into the shaders: a test that fails must not write to an address it lost.
const ROWS_SLOT: u32 = 299;
const VIEW_SLOT: u32 = 300;
const ROWS: usize = 64;
const IN_FINAL: u32 = 0xF1A1;

fn bind<'a>(push: &'a [u32; WORDS], first: Range<u8>, pixel: Range<u8>) -> RecordsBind<'a> {
    RecordsBind { compute: false, pipeline: None, push, first, pixel }
}

#[test]
fn only_what_the_card_lacks_is_pushed_again() {
    let mut words: [u32; WORDS] = std::array::from_fn(|i| i as u32 + 1);
    let mut push = RecordsPush::NEW;
    push.take(&bind(&words, 0..20, 50..64), None);
    assert_eq!(push.due(false), [0..20, 50..64], "a new recording holds nothing");
    assert_eq!(push.due(false), [0..0, 0..0]);
    push.take(&bind(&words, 0..20, 50..64), None);
    assert_eq!(push.due(false), [0..0, 0..0], "the same words again");

    (words[7], words[9], words[63]) = (0, 0, 0);
    push.take(&bind(&words, 0..20, 50..64), None);
    assert_eq!(push.due(false), [7..10, 63..64]);
    words[30] = 0;
    push.take(&bind(&words, 0..20, 50..64), None);
    assert_eq!(push.due(false), [0..0, 0..0], "nobody reads word 30");
    push.take(&bind(&words, 0..32, 48..64), None);
    assert_eq!(push.due(false), [20..32, 48..50], "words only the next pipeline reads");
    assert_eq!(push.due(true), [0..32, 48..64], "after a pass of ours, all it reads");
    push.take(&bind(&words, 0..64, 0..0), None);
    assert_eq!(push.due(false), [32..48, 0..0]);
}

#[test]
fn a_misshapen_bind_is_refused() {
    let words = [0; WORDS];
    let compute = |first, pixel| RecordsBind { compute: true, ..bind(&words, first, pixel) };
    assert_eq!([misshapen(&bind(&words, 0..32, 32..64)), misshapen(&bind(&words, 0..4, 0..0)), misshapen(&compute(0..64, 64..64))], [None; 3]);
    for bad in [bind(&words, 0..3, 0..0), bind(&words, 1..8, 0..0), bind(&words, 0..65, 0..0), bind(&words, 0..33, 32..64), bind(&words, 0..8, 60..65), compute(0..8, 60..64)] {
        assert!(misshapen(&bad).is_some(), "{bad:?}");
    }
}

fn slot() -> CmdListSlot {
    let bundle = RecycledCmdPool { pool: vk::CommandPool::null(), buf: vk::CommandBuffer::null(), dispatch_scratch: None, room: Default::default(), dispatch_budget: None, budget_back: None };
    CmdListSlot::new(QueueKind::Graphics, bundle, true)
}

#[test]
fn our_passes_keep_the_words_and_a_new_recording_drops_them() {
    let words = [7; WORDS];
    let id = PipelineId::from_parts(3, 1);
    let info = PipelineBindingInfo {
        pipeline: vk::Pipeline::null().into(),
        layout: vk::PipelineLayout::null(),
        bind_point: vk::PipelineBindPoint::GRAPHICS,
        set1: None,
        set2: None,
        is_mesh: false,
        dual_src_blend: false,
        color_attachment_limit: 8,
        strip_cut: IndexStripCut::Disabled,
        dyn_state: None,
    };
    let mut s = slot();
    s.bound_gfx_handle = Some(id);
    assert!(!s.has_records_push(&info), "a pipeline without words is not drawn with");
    s.records_gfx.take(&bind(&words, 0..8, 0..0), Some(id));
    assert!(s.has_records_push(&info));
    for pass in [CmdListSlot::invalidate_gfx_after_internal as fn(&mut CmdListSlot), CmdListSlot::invalidate_bindings] {
        s.gfx_push_dirty = false;
        pass(&mut s);
        assert!(s.gfx_push_dirty && s.records_gfx.words == words);
        s.bound_gfx_handle = Some(id);
        assert!(s.has_records_push(&info));
    }
    s.bound_gfx_handle = Some(PipelineId::from_parts(4, 1));
    assert!(!s.has_records_push(&info), "the words were made for another pipeline");
    s.reset_state();
    s.bound_gfx_handle = Some(id);
    assert!(!s.has_records_push(&info));
}

/// Set 0, push data and pipelines of ours take the place of the title's (VUID 08065), so nothing that was bound may be taken for bound still.
#[test]
fn our_passes_leave_nothing_bound_behind() {
    let (id, set) = (PipelineId::from_parts(3, 1), vk::DescriptorSet::from_raw(7));
    for bound in [Set0Bind::Final, Set0Bind::Set(set)] {
        for (pass, both) in [(CmdListSlot::invalidate_gfx_after_internal as fn(&mut CmdListSlot), false), (CmdListSlot::invalidate_bindings, true)] {
            let mut s = slot();
            (s.bound_gfx_handle, s.bound_compute_handle) = (Some(id), Some(id));
            (s.bound_set0_gfx, s.bound_set0_compute, s.desc_buffers_bound) = (bound, bound, true);
            (s.gfx_push_dirty, s.compute_push_dirty) = (false, false);
            s.last_push_range = Some(state::PushConstantRangeKey::RECORDS);
            pass(&mut s);
            assert_eq!((s.bound_set0_gfx, s.bound_set0_compute, s.desc_buffers_bound), (Set0Bind::Unbound, Set0Bind::Unbound, false), "{bound:?}, both bind points: {both}");
            assert!(s.gfx_push_dirty && s.compute_push_dirty && s.last_push_range.is_none());
            assert_eq!((s.bound_gfx_handle, s.bound_compute_handle), (None, (!both).then_some(id)));
        }
    }
}

/// A backend with the final set, a buffer the shaders write rows to, and one pipeline of each kind.
struct Rig {
    backend: VulkanBackend,
    set: DescHeapHandle,
    rows: BufferId,
    target: ImageId,
    draw: PipelineId,
    dispatch: PipelineId,
    cmd: CmdListHandle,
}

fn schema(interface: Option<ShaderInterface>) -> StageBindingSchema {
    StageBindingSchema { interface, ..Default::default() }
}

fn code(stage: ShaderStage, spv: &[u8]) -> ShaderBytecode {
    ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(spv), 0x7265_6373_0001, None)
}

fn graphics(interface: Option<ShaderInterface>, vs: &[u8], ps: Option<&[u8]>) -> GraphicsPipelineDesc {
    let mut rt_formats = RtFormatArray::default();
    (rt_formats.num_render_targets, rt_formats.rt_formats[0]) = (1, DxgiFormat::R8G8B8A8_UNORM);
    GraphicsPipelineDesc {
        vs: Some(code(ShaderStage::Vertex, vs)),
        ms: None,
        ps: ps.map(|ps| code(ShaderStage::Pixel, ps)),
        gs: None,
        stage0_schema: schema(interface),
        ps_schema: schema(interface),
        blend: BlendDesc::default(),
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: 1, depth_clip_enable: 1, ..Default::default() },
        depth_stencil: DepthStencilDesc1::default(),
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats,
        dsv_format: DxgiFormat::UNKNOWN,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        quad_mask: None,
        cache_key: 0,
    }
}

const RECORDS_VS: &[u8] = include_bytes!("records_shaders/records.vert.spv");
const RECORDS_PS: &[u8] = include_bytes!("records_shaders/records.frag.spv");
const RECORDS_CS: &[u8] = include_bytes!("records_shaders/records.comp.spv");
const SIDE: u32 = 16;

impl Rig {
    fn new() -> Option<Self> {
        let backend = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless))?;
        if !backend.test_device().uses_descriptor_buffer() {
            skip("the device has no descriptor buffers");
            return None;
        }
        assert!(backend.check_records(0, FINAL_VIEW_SLOTS).is_err_and(|e| e.to_string().contains("no final set 0")));
        assert!(backend.create_compute_pipeline(&compute(RECORDS, RECORDS_CS)).is_err(), "no pipeline without the set");
        let set = match backend.create_final_set(FINAL_VIEW_SLOTS) {
            Ok(set) => set.heap,
            Err(e) => {
                skip(format!("no final set here: {e}"));
                return None;
            }
        };
        backend.check_records(0, FINAL_VIEW_SLOTS).expect("nothing is missing once the set is made");
        assert!(backend.check_records(1, FINAL_VIEW_SLOTS).is_err() && backend.check_records(0, FINAL_VIEW_SLOTS + 64).is_err());
        let buffer = |kind, bytes| backend.create_buffer(kind, MemoryPool::Bind, bytes, true, false).expect("buffer");
        let view = |value: u32| {
            let id = buffer(MemoryKind::Upload, 256);
            // SAFETY: the buffer is mapped and new.
            unsafe { backend.buffer_mapped_ptr(id).expect("mapped").cast::<u32>().write(value) };
            id
        };
        let bytes = (ROWS * ROW * 4) as u32;
        let rows = buffer(MemoryKind::ReadBack, u64::from(bytes));
        for (slot, shown, bytes) in [(ROWS_SLOT, rows, bytes), (VIEW_SLOT, view(IN_FINAL), 256)] {
            assert_eq!(backend.write_final_buffer(slot, backend.buffer_gpu_address(shown), u64::from(bytes)), ViewWrite::Written);
        }
        let target = image(&backend, DxgiFormat::R8G8B8A8_UNORM, 1);
        let draw = backend.create_graphics_pipeline(&graphics(RECORDS, RECORDS_VS, Some(RECORDS_PS))).expect("graphics pipeline");
        let dispatch = backend.create_compute_pipeline(&compute(RECORDS, RECORDS_CS)).expect("compute pipeline");
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
        let rig = Self { backend, set, rows, target, draw, dispatch, cmd };
        rig.begin_pass();
        Some(rig)
    }

    fn begin_pass(&self) {
        let rtv = RtvDesc { format: DxgiFormat::R8G8B8A8_UNORM, dimension: 4, ..Default::default() };
        let size = SIDE as f32;
        self.backend.cmd_clear_rtv(self.cmd, self.target, &rtv, [0.0; 4], &[]);
        self.backend.cmd_set_render_targets(self.cmd, &[(self.target, rtv)], None);
        self.backend.cmd_set_viewports(self.cmd, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: size, height: size, min_depth: 0.0, max_depth: 1.0 }]);
        self.backend.cmd_set_scissors(self.cmd, &[Rect { left: 0, top: 0, right: SIDE as i32, bottom: SIDE as i32 }]);
        self.backend.cmd_set_primitive_topology(self.cmd, PrimitiveTopology::TRIANGLELIST.0);
    }

    /// Words for a pipeline that writes its rows from `row` on; the others tell `seed`.
    fn words(&self, row: u32, seed: u32) -> [u32; WORDS] {
        let mut words = std::array::from_fn(|i| seed << 8 | i as u32);
        words[5] = row;
        words
    }

    fn bind_words(&self, compute: bool, words: &[u32; WORDS]) {
        let (pipeline, first, pixel) = if compute { (self.dispatch, 0..64, 64..64) } else { (self.draw, 0..32, 32..64) };
        self.backend.cmd_bind_records(self.cmd, &RecordsBind { compute, pipeline: Some(pipeline), push: words, first, pixel }).expect("bind");
    }

    fn draw(&self, row: u32) {
        assert!(self.backend.cmd_draw_instanced(self.cmd, 3, 1, 0, row));
    }

    /// Runs the list and returns `count` rows.
    fn run(&self, count: usize) -> Vec<[u32; ROW]> {
        self.run_list(self.cmd);
        let rows = self.backend.buffer_mapped_ptr(self.rows).expect("mapped").cast_const().cast::<[u32; ROW]>();
        // SAFETY: the card is done, and the buffer holds `ROWS` rows.
        (0..count).map(|i| unsafe { rows.add(i).read_volatile() }).collect()
    }

    fn run_list(&self, cmd: CmdListHandle) {
        assert_eq!(self.backend.cmd_fault(cmd), None);
        self.backend.close_cmd_list(cmd).expect("close");
        self.backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[]).expect("submit");
        self.backend.wait_idle();
        assert!(std::env::var("VSV_VK_DEBUG").as_deref() != Ok("1") || self.backend.test_device().instance.validation_active());
        let said = self.backend.test_device().instance.take_debug_messages();
        assert!(said.is_empty(), "with VSV_VK_DEBUG=1 the validation layers say nothing: {said:#?}");
    }
}

fn compute(interface: Option<ShaderInterface>, cs: &[u8]) -> ComputePipelineDesc {
    ComputePipelineDesc { cs: code(ShaderStage::Compute, cs), schema: schema(interface), cache_key: 0 }
}

fn image(backend: &VulkanBackend, format: DxgiFormat, flags: u32) -> ImageId {
    image_of(backend, SIDE, SIDE, format, flags)
}

fn image_of(backend: &VulkanBackend, width: u32, height: u32, format: DxgiFormat, flags: u32) -> ImageId {
    let desc = ResourceDesc { dimension: 3, width: u64::from(width), height, depth_or_array_size: 1, mip_levels: 1, format, flags, ..Default::default() };
    backend.create_image(MemoryPool::Textures, &desc, BarrierLayout::UNDEFINED.0, &[], None).expect("image")
}

/// `row` is what a pipeline of the records writes that was given `words`.
fn assert_row(what: &str, row: &[u32; ROW], words: &[u32; WORDS], draws: bool) {
    assert_eq!(row[..WORDS], words[..], "{what}: push data");
    assert_eq!(row[VIEW], IN_FINAL, "{what}: set 0");
    if draws {
        assert_eq!(row[VERTEX], words[9], "{what}: the vertex stage's word");
    }
}

/// A depth image with stencil and one without, both cleared.
fn depths(rig: &Rig) -> (ImageId, ImageId) {
    let made = |format, planes| {
        let made = image(&rig.backend, format, 2);
        rig.backend.cmd_clear_dsv(rig.cmd, made, &DsvDesc { format, dimension: 3, ..Default::default() }, planes, 0.5, 0, &[]);
        made
    };
    (made(DxgiFormat::D32_FLOAT_S8X24_UINT, 3), made(DxgiFormat::D32_FLOAT, 1))
}

/// A copy that is a draw of ours, with push data of its own.
fn our_draw(rig: &Rig, from: ImageId, to: ImageId) {
    let before = crate::shaders::depth_extract_dispatches();
    rig.backend.cmd_copy_image_whole(rig.cmd, to, from);
    assert!(crate::shaders::depth_extract_dispatches() > before, "the copy must take our draw");
}

#[test]
fn a_draw_after_a_depth_extract_sees_its_own_words() {
    let Some(rig) = Rig::new() else { return };
    let (from, to) = depths(&rig);
    let words = rig.words(0, 0xA1);
    rig.bind_words(false, &words);
    rig.draw(0);
    our_draw(&rig, from, to);
    rig.draw(1);
    let rows = rig.run(2);
    for (i, row) in rows.iter().enumerate() {
        assert_row(&format!("draw {i}"), row, &words, true);
    }
}

#[test]
fn a_dispatch_after_a_clamp_pass_sees_its_own_words() {
    let Some(rig) = Rig::new() else { return };
    let (b, cmd) = (&rig.backend, rig.cmd);
    let args = b.create_buffer(MemoryKind::Upload, MemoryPool::Bind, 256, true, false).expect("buffer");
    // SAFETY: the buffer is mapped and new.
    unsafe { b.buffer_mapped_ptr(args).expect("mapped").cast::<[u32; 3]>().write([2, 1, 1]) };
    let sig = b.create_command_signature(IndirectKind::Dispatch, 12).expect("signature");
    let words = rig.words(0, 0xC5);
    rig.bind_words(true, &words);
    b.cmd_dispatch(cmd, 1, 1, 1);
    assert!(b.cmd_execute_indirect_checked(cmd, sig, 1, args, 0, None));
    let clamped = b.cmd_manager().with_slot_mut(cmd, |slot| slot.dispatch_budget_zeroed).expect("live");
    assert!(clamped, "the indirect dispatch must take our clamp pass");
    b.cmd_dispatch(cmd, 3, 1, 1);
    for (i, row) in rig.run(3).iter().enumerate() {
        assert_row(&format!("group {i}"), row, &words, false);
    }
}

/// Held by the tests that read `push_seen::DIFFERS`, which is one for the process.
static COUNTED: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn counted() -> std::sync::MutexGuard<'static, ()> {
    COUNTED.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Arguments and signature of an indirect dispatch of one group, which takes our clamp pass ahead of it.
fn one_group(b: &VulkanBackend) -> (BufferId, CmdSigHandle) {
    let args = b.create_buffer(MemoryKind::Upload, MemoryPool::Bind, 256, true, false).expect("buffer");
    // SAFETY: the buffer is mapped and new.
    unsafe { b.buffer_mapped_ptr(args).expect("mapped").cast::<[u32; 3]>().write([1, 1, 1]) };
    (args, b.create_command_signature(IndirectKind::Dispatch, 12).expect("signature"))
}

/// Five dispatches, each with words of its own, the third behind our clamp pass: each has all its words on the card.
#[test]
fn a_dispatch_after_a_pass_of_ours_has_all_its_words() {
    let _counted = counted();
    let Some(rig) = Rig::new() else { return };
    let (b, cmd) = (&rig.backend, rig.cmd);
    let (args, sig) = one_group(b);
    let words: [_; 5] = std::array::from_fn(|row| rig.words(row as u32, 0xD7));
    let before = push_seen::DIFFERS.get();
    for (row, words) in words.iter().enumerate() {
        rig.bind_words(true, words);
        if row == 2 {
            assert!(b.cmd_execute_indirect_checked(cmd, sig, 1, args, 0, None));
        } else {
            b.cmd_dispatch(cmd, 1, 1, 1);
        }
    }
    assert_eq!(push_seen::DIFFERS.get(), before);
    for (i, (row, words)) in rig.run(5).iter().zip(&words).enumerate() {
        assert_row(&format!("dispatch {i}"), row, words, false);
    }
}

/// A compute pipeline bound for a dispatch that never comes, between two draws that share all words but one: a bind takes no push data, so the second draw is sent its one word and finds the rest.
#[test]
fn a_pipeline_bound_for_no_dispatch_leaves_the_next_draw_all_its_words() {
    let _counted = counted();
    let Some(rig) = Rig::new() else { return };
    let mut words = [rig.words(0, 0xE3); 2];
    words[1][9] ^= 1;
    let before = push_seen::DIFFERS.get();
    for (row, words) in words.iter().enumerate() {
        rig.bind_words(false, words);
        rig.draw(row as u32);
        rig.bind_words(true, &rig.words(9, 0xE4));
    }
    assert_eq!(push_seen::DIFFERS.get(), before);
    for (row, words) in rig.run(2).iter().zip(&words) {
        assert_row("a draw", row, words, true);
    }
}

/// The state takes words for the command buffer's that a draw or our pass has overwritten, or that were never pushed, and the check finds each. **Recorded and never submitted:** no card may run a dispatch whose push data is planted wrong.
#[test]
fn planted_loss_of_push_words_is_found_as_it_is_recorded() {
    let _counted = counted();
    let Some(rig) = Rig::new() else { return };
    let (b, cmd) = (&rig.backend, rig.cmd);
    let (from, to) = depths(&rig);
    let words = rig.words(0, 0xD7);
    let takes_them_for_present = || {
        b.cmd_manager().with_slot_mut(cmd, |slot| {
            slot.compute_push_dirty = false;
            slot.records_compute.stale = 0;
        });
    };
    let before = push_seen::DIFFERS.get();
    let found = || push_seen::DIFFERS.get() - before;
    rig.bind_words(true, &words);
    b.cmd_dispatch(cmd, 1, 1, 1);
    for ours in [false, true] {
        if ours {
            our_draw(&rig, from, to);
        } else {
            rig.bind_words(false, &rig.words(0, 0xD8));
            rig.draw(0);
        }
        rig.bind_words(true, &words);
        takes_them_for_present();
        b.cmd_dispatch(cmd, 1, 1, 1);
        assert_eq!(found(), 1 + u64::from(ours), "after a pass of ours: {ours}");
        b.cmd_manager().with_slot_mut(cmd, |slot| slot.compute_push_dirty = true);
        b.cmd_dispatch(cmd, 1, 1, 1);
        assert_eq!(found(), 1 + u64::from(ours), "whole again");
    }
    let mut one_other = words;
    one_other[5] ^= 1;
    rig.bind_words(true, &one_other);
    takes_them_for_present();
    b.cmd_dispatch(cmd, 1, 1, 1);
    assert_eq!(found(), 3, "one word that was not pushed");
}

/// The same for draws, whose words are in two parts: behind a dispatch, behind a draw of ours, and one word of each part. **Recorded and never submitted.**
#[test]
fn planted_loss_of_a_draws_push_words_is_found_as_it_is_recorded() {
    let _counted = counted();
    let Some(rig) = Rig::new() else { return };
    let (b, cmd) = (&rig.backend, rig.cmd);
    let (from, to) = depths(&rig);
    let words = rig.words(0, 0xE3);
    let takes_them_for_present = || {
        b.cmd_manager().with_slot_mut(cmd, |slot| {
            slot.gfx_push_dirty = false;
            slot.records_gfx.stale = 0;
        });
    };
    let before = push_seen::DIFFERS.get();
    let found = || push_seen::DIFFERS.get() - before;
    rig.bind_words(false, &words);
    rig.draw(0);
    for ours in [false, true] {
        if ours {
            our_draw(&rig, from, to);
        } else {
            rig.bind_words(true, &rig.words(0, 0xE4));
            b.cmd_dispatch(cmd, 1, 1, 1);
        }
        rig.bind_words(false, &words);
        takes_them_for_present();
        rig.draw(0);
        assert_eq!(found(), 1 + u64::from(ours), "after a draw of ours: {ours}");
        b.cmd_manager().with_slot_mut(cmd, |slot| slot.gfx_push_dirty = true);
        rig.draw(0);
        assert_eq!(found(), 1 + u64::from(ours), "whole again");
    }
    for (n, at) in [9, 40].into_iter().enumerate() {
        let mut one_other = words;
        one_other[at] ^= 1;
        rig.bind_words(false, &one_other);
        takes_them_for_present();
        rig.draw(0);
        assert_eq!(found(), 3 + n as u64, "word {at} was not pushed");
        rig.bind_words(false, &words);
        b.cmd_manager().with_slot_mut(cmd, |slot| slot.gfx_push_dirty = true);
        rig.draw(0);
        assert_eq!(found(), 3 + n as u64, "whole again");
    }
}

#[test]
fn draws_and_dispatches_in_turn_see_their_own_words_and_set_0() {
    let Some(rig) = Rig::new() else { return };
    let turns = [false, false, true, false, true, true, false, true];
    let words: Vec<_> = (0..turns.len() as u32).map(|i| rig.words(i, 0x40 + i)).collect();
    for (&compute, words) in turns.iter().zip(&words) {
        rig.bind_words(compute, words);
        if compute {
            rig.backend.cmd_dispatch(rig.cmd, 1, 1, 1);
        } else {
            rig.draw(0);
        }
    }
    for (i, (row, words)) in rig.run(turns.len()).iter().zip(&words).enumerate() {
        assert_row(&format!("turn {i}, compute {}", turns[i]), row, words, !turns[i]);
    }
}

/// Short constants that only the card has (`draw::linux::records::on_card` of `vesuvite-gpu`): copied where they are recorded, with zeros behind, they are what the dispatch before wrote, and the dispatch behind reads them.
#[test]
fn a_copy_between_two_dispatches_has_the_bytes_of_its_moment() {
    let Some(rig) = Rig::new() else { return };
    const ROOM: usize = 256;
    const LEN: usize = 32;
    let b = &rig.backend;
    let room = b.create_buffer(MemoryKind::Upload, MemoryPool::Bind, ROOM as u64, true, false).expect("buffer");
    let mapped = b.buffer_mapped_ptr(room).expect("mapped").cast::<[u32; ROOM / 4]>();
    // SAFETY: the buffer is mapped and new.
    unsafe { mapped.write([0; ROOM / 4]) };
    assert_eq!(b.write_final_buffer(VIEW_SLOT, b.buffer_gpu_address(room), ROOM as u64), ViewWrite::Written);
    // `crate::barriers::Wait` of `vesuvite-gpu`: before and after a copy on the card.
    let wait = |sync: [u32; 2], access: [u32; 2]| b.cmd_barrier(rig.cmd, &[vesuvite_gpu_abi::GlobalBarrier { sync, access }], &[], &[]);
    let (all, copy) = (vesuvite_gpu_abi::BarrierSync::ALL.0, vesuvite_gpu_abi::BarrierSync::COPY.0);
    let (common, copies) = (vesuvite_gpu_abi::BarrierAccess::COMMON.0, vesuvite_gpu_abi::BarrierAccess::COPY_SOURCE.0 | vesuvite_gpu_abi::BarrierAccess::COPY_DEST.0);
    // Row 0 is written twice, and copied each time from its ninth word on.
    let written = [0xE1, 0xE2].map(|seed| rig.words(0, seed));
    let readers = [1, 2].map(|row| rig.words(row, 0xE3));
    for (written, reader) in written.iter().zip(&readers) {
        rig.bind_words(true, written);
        b.cmd_dispatch(rig.cmd, 1, 1, 1);
        wait([all, copy], [common, common]);
        b.cmd_copy_buffer_region(rig.cmd, room, 0, rig.rows, 4 * 8, LEN as u64);
        wait([copy, all], [copies, common]);
        rig.bind_words(true, reader);
        b.cmd_dispatch(rig.cmd, 1, 1, 1);
    }
    let rows = rig.run(3);
    assert_eq!([rows[1][VIEW], rows[2][VIEW]], written.map(|words| words[8]), "each reads what was written directly before");
    assert_eq!(rows[1][..WORDS], readers[0], "and has its own words behind the copy");
    // SAFETY: the card is done.
    let room = unsafe { mapped.read_volatile() };
    assert_eq!((&room[..LEN / 4], &room[LEN / 4..]), (&written[1][8..8 + LEN / 4], &[0; (ROOM - LEN) / 4][..]));
}

#[test]
fn a_change_of_a_few_words_or_of_the_pipeline_alone_reaches_the_next_draw() {
    let Some(rig) = Rig::new() else { return };
    let mut words = rig.words(0, 0x11);
    let mut all = Vec::new();
    rig.bind_words(false, &words);
    for row in 0..4 {
        rig.draw(row);
        all.push(words);
        (words[9], words[31 - row as usize], words[32 + 9 * row as usize]) = (0xAA00 + row, 0xBB00 + row, 0xCC00 + row);
        rig.backend.cmd_bind_records(rig.cmd, &RecordsBind { compute: false, pipeline: None, push: &words, first: 0..32, pixel: 32..64 }).expect("bind");
    }
    for (row, words) in rig.run(4).iter().zip(&all) {
        assert_row("changed", row, words, true);
    }
}

#[test]
fn a_pipeline_without_an_interface_is_refused_and_leaves_no_library() {
    let Some(rig) = Rig::new() else { return };
    let b = &rig.backend;
    let plain: &[u8] = include_bytes!("../shaders/depth_plane.vert.spv");
    let counts = || b.cmd_manager().pipelines.gpl_lib_counts();
    let made = |interface| b.create_graphics_pipeline(&graphics(interface, plain, None));
    let start = counts();
    assert!(made(None).is_err());
    assert!(b.create_compute_pipeline(&compute(None, RECORDS_CS)).is_err());
    assert_eq!(counts(), start);
    made(RECORDS).expect("records");
    let one = counts();
    if b.test_device().has_gpl {
        assert_eq!((one.0 - start.0, one.1 - start.1), (1, 1), "a vertex and an empty pixel library");
        made(RECORDS).expect("records again");
        assert_eq!(counts(), one);
    }
    let mut mixed = graphics(RECORDS, plain, None);
    for other in [None, Some(ShaderInterface::Records { k_high: 0x2d5b })] {
        mixed.ps_schema.interface = other;
        assert!(matches!(b.create_graphics_pipeline(&mixed), Err(BackendError::InvalidArgument(_))));
    }
}

#[test]
fn a_draw_without_words_and_a_bind_at_the_other_bind_point_are_refused() {
    let Some(rig) = Rig::new() else { return };
    let (b, cmd) = (&rig.backend, rig.cmd);
    let words = rig.words(0, 1);
    let of = |pipeline| RecordsBind { compute: false, pipeline, push: &words, first: 0..32, pixel: 32..64 };
    let before = REFUSED.get();
    assert!(b.cmd_bind_records(cmd, &of(None)).is_err(), "nothing is bound");
    assert!(b.cmd_bind_records(cmd, &of(Some(rig.dispatch))).is_err(), "compute at the graphics bind point");
    assert!(REFUSED.get() >= before + 2);
    b.cmd_set_pipeline(cmd, rig.draw);
    assert!(!b.cmd_draw_instanced(cmd, 3, 1, 0, 0), "a draw without words");
    b.cmd_bind_records(cmd, &of(None)).expect("a pipeline is bound");
    rig.draw(0);
    assert_row("after the refusals", &rig.run(1)[0], &words, true);
}

/// The real calls, each kind alone in a list of its own: what of it goes to the queue.
#[test]
fn a_list_goes_to_the_queue_whatever_alone_is_in_it() {
    let Some(mut rig) = Rig::new() else { return };
    rig.run_list(rig.cmd);
    let words = rig.words(0, 0xC4);
    let [from, to] = [0; 2].map(|_| rig.backend.create_buffer(MemoryKind::Card, MemoryPool::Bind, 256, true, false).expect("buffer"));
    let mut sent = |record: &dyn Fn(&Rig)| {
        rig.cmd = rig.backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
        record(&rig);
        let unnoted = rig.backend.cmd_manager().with_slot_mut(rig.cmd, |slot| slot.buf.unnoted()).expect("live");
        assert!(unnoted.is_none(), "a command was recorded past the calls that note it, told of at {unnoted:?}");
        let before = rig.backend.submit_counts();
        rig.run_list(rig.cmd);
        let counts = rig.backend.submit_counts().since(before);
        [counts.lists, counts.lists_only_barriers, counts.lists_left_out]
    };
    let wait = |rig: &Rig| {
        let all = vesuvite_gpu_abi::GlobalBarrier { sync: [vesuvite_gpu_abi::BarrierSync::ALL.0; 2], access: [vesuvite_gpu_abi::BarrierAccess::COMMON.0; 2] };
        rig.backend.cmd_barrier(rig.cmd, &[all], &[], &[]);
    };
    assert_eq!(sent(&|_| ()), [0, 0, 1], "nothing");
    assert_eq!(sent(&|rig| { rig.bind_words(true, &words); rig.backend.cmd_dispatch(rig.cmd, 1, 1, 1) }), [1, 0, 0], "a bind of records and a dispatch");
    let row = |rig: &Rig| unsafe { rig.backend.buffer_mapped_ptr(rig.rows).expect("mapped").cast_const().cast::<[u32; ROW]>().read_volatile() };
    assert_eq!(sent(&|rig| { rig.begin_pass(); rig.bind_words(false, &words); rig.draw(0) }), [1, 0, 0], "a bind of records and a draw");
    assert_eq!(sent(&wait), [1, 1, 0], "a barrier");
    assert_eq!(sent(&|rig| { wait(rig); rig.backend.cmd_copy_buffer_region(rig.cmd, to, 0, from, 0, 256); wait(rig) }), [1, 0, 0], "a patch between two barriers");
    assert_row("the draw ran", &row(&rig), &words, true);
}

/// Median and best ns of one `step`, over batches of 200.
fn ns_each(mut step: impl FnMut(u32)) -> (u128, u128) {
    let mut took: Vec<_> = (0..100u32)
        .map(|batch| {
            let start = std::time::Instant::now();
            (batch * 200..(batch + 1) * 200).for_each(&mut step);
            start.elapsed().as_nanos() / 200
        })
        .collect();
    took.sort_unstable();
    (took[50], took[0])
}

#[test]
#[ignore = "timing; that profile leaves this crate unoptimized: CARGO_PROFILE_GPU_TEST_OPT_LEVEL=2 CARGO_PROFILE_GPU_TEST_DEBUG_ASSERTIONS=false, -- --ignored --nocapture"]
fn what_one_bind_and_push_costs() {
    let Some(rig) = Rig::new() else { return };
    let mgr = rig.backend.cmd_manager();
    let other = rig.backend.create_graphics_pipeline(&GraphicsPipelineDesc { quad_mask: Some(1), ..graphics(RECORDS, RECORDS_VS, Some(RECORDS_PS)) }).expect("pipeline");
    let words = [rig.words(0, 1), rig.words(0, 2)];
    let mut few = words;
    (few[1], few[1][40]) = (few[0], 9);
    let bind = |pipeline, push| rig.backend.cmd_bind_records(rig.cmd, &RecordsBind { compute: false, pipeline, push, first: 0..32, pixel: 38..64 }).expect("bind");
    let flush = || mgr.with_slot_mut(rig.cmd, |slot| mgr.flush_gfx_push(slot)).expect("live");
    bind(Some(rig.draw), &words[0]);
    let lines = [
        ("lock and an idle flush", ns_each(|_| flush())),
        ("bind and flush, the same words", ns_each(|_| { bind(None, &words[0]); flush() })),
        ("bind and flush, one word changed", ns_each(|i| { bind(None, &few[i as usize % 2]); flush() })),
        ("bind and flush, all words changed", ns_each(|i| { bind(None, &words[i as usize % 2]); flush() })),
        ("bind and flush, all words and the pipeline", ns_each(|i| { bind(Some([rig.draw, other][i as usize % 2]), &words[i as usize % 2]); flush() })),
    ];
    for (what, (median, best)) in lines {
        eprintln!("{what}: {median} ns, best {best} ns");
    }
}
