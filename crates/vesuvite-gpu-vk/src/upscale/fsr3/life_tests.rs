//! Lifecycle, leases, barriers, queues, views, scope, log line and memory of an FSR 3.1.4 context (FSR-SPEC.md, sections 2.2, 3, 5 and 7).

use std::mem::offset_of;
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::{
    BarrierAccess, BarrierLayout, BarrierSync, BufferBarrier, BufferId, CopyBufferRegion, DsvDesc, DxgiFormat, FenceHandle, HostBackend, ImageId, LegacyBarrier, MemoryKind, MemoryPool,
    PlacedSubresourceFootprint, ResourceDesc, ResourceState, RtvDesc, SubresourceFootprint, TextureBarrier, TextureCopyLocation, UpscalerCamera, UpscalerHandle, UpscalerKind,
};
use tracing::field::{Field, Visit};

use super::*;
use crate::VulkanBackend;
use crate::device_gate::require_device;
use crate::instance::{VkInstance, WindowSurfaceDesc};
use plan::Constants;

mod life_and_reset;
mod queues_views_scope;

const WAIT_NS: u64 = 60_000_000_000;
const RENDER: [u32; 2] = [128, 64];
const OUTPUT: [u32; 2] = [256, 128];
const RT: u32 = 0x1;
const DEPTH: u32 = 0x2;
const STORAGE: u32 = 0x4;
const NO_SRV: u32 = 0x8;
const PITCH: u32 = OUTPUT[0] * 8;
const PICTURE_AT: u64 = 1024;
const NO_LIST: CmdListHandle = CmdListHandle::from_parts(0x7_f5c0, 1);

fn validation_is_silent_on(instance: &VkInstance, driver: &str) {
    let active = instance.validation_active();
    let asked = std::env::var("VSV_VK_DEBUG").as_deref() == Ok("1");
    let mut heard = instance.hears();
    let mut said: Vec<String> = heard.take_out(|_| true).into_iter().map(|r| format!("[{}] {}", r.id.1, r.text)).collect();
    said.extend(heard.all());
    eprintln!("validation {}: {} messages, {driver}", if active { "on" } else { "OFF" }, said.len());
    assert!(active || !asked, "VSV_VK_DEBUG=1 asked for validation, but it is not active on {driver}");
    assert!(said.is_empty(), "{said:#?}");
}

fn validation_is_silent(backend: &VulkanBackend) {
    validation_is_silent_on(&backend.test_device().instance, &backend.driver());
}

fn resources(backend: &VulkanBackend) -> &Arc<ResourceStore> {
    &backend.test_upscale().resources
}

fn image_with(backend: &VulkanBackend, format: DxgiFormat, [width, height]: [u32; 2], flags: u32, castable: &[DxgiFormat]) -> ImageId {
    let desc = ResourceDesc { dimension: 3, width: u64::from(width), height, depth_or_array_size: 1, mip_levels: 1, format, flags, ..ResourceDesc::default() };
    backend.create_image(MemoryPool::Textures, &desc, BarrierLayout::COMMON.0, castable, None).expect("a picture")
}

fn image(backend: &VulkanBackend, format: DxgiFormat, size: [u32; 2], flags: u32) -> ImageId {
    image_with(backend, format, size, flags, &[])
}

fn context_desc(render: [u32; 2], output: [u32; 2], auto_exposure: bool) -> UpscalerCreateDesc {
    UpscalerCreateDesc {
        kind: UpscalerKind::Fsr,
        render_width: render[0],
        render_height: render[1],
        output_width: output[0],
        output_height: output[1],
        hdr: true,
        depth_inverted: true,
        auto_exposure,
        ..UpscalerCreateDesc::default()
    }
}

fn of_half(bits: u16) -> f32 {
    let (sign, exponent, rest) = (if bits >> 15 == 0 { 1.0 } else { -1.0 }, i32::from(bits >> 10 & 31), f32::from(bits & 1023) / 1024.0);
    match exponent {
        0 => sign * rest * 2f32.powi(-14),
        31 => if rest == 0.0 { sign * f32::INFINITY } else { f32::NAN },
        _ => sign * (1.0 + rest) * 2f32.powi(exponent - 15),
    }
}

fn tex_barrier(image: ImageId, sync: [BarrierSync; 2], access: [BarrierAccess; 2], layout: [BarrierLayout; 2]) -> TextureBarrier {
    TextureBarrier { sync: sync.map(|s| s.0), access: access.map(|a| a.0), layout: layout.map(|l| l.0), image, sub: [0, 1, 0, 1, 0, 1], discard: false }
}

fn uav_to_copy_source(backend: &VulkanBackend, list: CmdListHandle, output: ImageId) {
    let barrier = tex_barrier(
        output,
        [BarrierSync::COMPUTE_SHADING, BarrierSync::COPY],
        [BarrierAccess::UNORDERED_ACCESS, BarrierAccess::COPY_SOURCE],
        [BarrierLayout::UNORDERED_ACCESS, BarrierLayout::COPY_SOURCE],
    );
    backend.cmd_barrier(list, &[], &[barrier], &[]);
}

fn rt_to_copy_source(backend: &VulkanBackend, list: CmdListHandle, output: ImageId) {
    let barrier = tex_barrier(
        output,
        [BarrierSync::RENDER_TARGET, BarrierSync::COPY],
        [BarrierAccess::RENDER_TARGET, BarrierAccess::COPY_SOURCE],
        [BarrierLayout::RENDER_TARGET, BarrierLayout::COPY_SOURCE],
    );
    backend.cmd_barrier(list, &[], &[barrier], &[]);
}

fn copy_output_to(backend: &VulkanBackend, list: CmdListHandle, output: ImageId, back: BufferId) {
    let footprint = SubresourceFootprint { format: DxgiFormat::R16G16B16A16_FLOAT, width: OUTPUT[0], height: OUTPUT[1], depth: 1, row_pitch: PITCH };
    let to = TextureCopyLocation::PlacedFootprint { buffer: back, footprint: PlacedSubresourceFootprint { offset: PICTURE_AT, footprint } };
    backend.cmd_copy_texture_region(list, &to, [0; 3], &TextureCopyLocation::SubresourceIndex { image: output, subresource: 0 }, None);
}

fn clear_color(backend: &VulkanBackend, list: CmdListHandle, id: ImageId, rgba: [f32; 4]) {
    let rtv = RtvDesc { format: DxgiFormat::UNKNOWN, dimension: 4, ..RtvDesc::default() };
    backend.cmd_clear_rtv(list, id, &rtv, rgba, &[]);
}

fn read_back(backend: &VulkanBackend, back: BufferId) -> (f32, Vec<f32>) {
    let mapped = backend.buffer_mapped_ptr(back).expect("mapped");
    // SAFETY: mapped buffer holds constants at 0 and OUTPUT RGBA16F pixels at PICTURE_AT, and the card is done.
    unsafe {
        let index = mapped.add(offset_of!(Constants, frame_index)).cast::<f32>().read();
        let halves = std::slice::from_raw_parts(mapped.add(PICTURE_AT as usize).cast::<u16>(), (OUTPUT[0] * OUTPUT[1] * 4) as usize);
        (index, halves.chunks_exact(4).map(|texel| of_half(texel[0])).collect())
    }
}

fn submit_and_wait(backend: &VulkanBackend, list: CmdListHandle) {
    let done = backend.create_fence(0).expect("a fence");
    backend.queue_submit(QueueKind::Graphics, &[list], &[], &[(done, 1)]).expect("submitted");
    assert!(backend.fence_wait_cpu(done, 1, WAIT_NS).expect("a wait"));
    backend.destroy_fence(done);
}

/// A fence that holds a submission back; signals on drop so a failing assertion never deadlocks teardown.
struct Gate<'a>(&'a VulkanBackend, FenceHandle);

impl Drop for Gate<'_> {
    fn drop(&mut self) {
        let device = self.0.test_device();
        let info = vk::SemaphoreSignalInfo::default().semaphore(device.fence_semaphore(self.1).expect("a live fence")).value(1);
        unsafe { device.raw.signal_semaphore(&info) }.expect("vkSignalSemaphore");
    }
}

struct Scene<'a> {
    backend: &'a VulkanBackend,
    eval: UpscalerEvalDesc,
    back: BufferId,
}

impl<'a> Scene<'a> {
    fn new(backend: &'a VulkanBackend) -> Self {
        let eval = UpscalerEvalDesc {
            color: image(backend, DxgiFormat::R16G16B16A16_FLOAT, RENDER, RT | STORAGE),
            depth: image(backend, DxgiFormat::D32_FLOAT, RENDER, DEPTH),
            motion_vectors: image(backend, DxgiFormat::R16G16_FLOAT, RENDER, RT | STORAGE),
            output: image(backend, DxgiFormat::R16G16B16A16_FLOAT, OUTPUT, RT | STORAGE),
            exposure: None,
            render_size: RENDER,
            jitter: [0.25, -0.25],
            mv_scale: [1.0; 2],
            reset: false,
            sharpness: 0.0,
            pre_exposure: 1.0,
            reactive: None,
            transparency: None,
            frame_ms: 16.0,
            camera: UpscalerCamera { near: 0.1, far: 1000.0, fov: 1.0, metres: 1.0 },
        };
        let back = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, PICTURE_AT + u64::from(PITCH * OUTPUT[1]), false, false).expect("a buffer");
        Self { backend, eval, back }
    }

    fn context(&self, auto_exposure: bool) -> UpscalerHandle {
        self.backend.upscaler_create(NO_LIST, &context_desc(RENDER, OUTPUT, auto_exposure)).expect("a context")
    }

    fn context_of(&self, handle: UpscalerHandle) -> Arc<Fsr3Context> {
        self.backend.test_upscale().fsr_context(handle).expect("FSR's")
    }

    fn run(&self, list: CmdListHandle, handle: UpscalerHandle, eval: &UpscalerEvalDesc) -> (f32, Vec<f32>) {
        self.backend.open_cmd_list(list).expect("open");
        clear_color(self.backend, list, eval.color, [1.0; 4]);
        self.backend.upscaler_evaluate(list, handle, eval).expect("a frame");
        let constants = self.context_of(handle).pictures.ids().1;
        let out_b = tex_barrier(
            eval.output,
            [BarrierSync::COMPUTE_SHADING, BarrierSync::COPY],
            [BarrierAccess::UNORDERED_ACCESS, BarrierAccess::COPY_SOURCE],
            [BarrierLayout::UNORDERED_ACCESS, BarrierLayout::COPY_SOURCE],
        );
        // `vkCmdUpdateBuffer` wrote `constants` as a transfer write; synchronize it before `vkCmdCopyBuffer`.
        let buf_b = BufferBarrier {
            sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
            buffer: constants,
            offset: 0,
            size: size_of::<Constants>() as u64,
        };
        self.backend.cmd_barrier(list, &[], &[out_b], &[buf_b]);
        self.backend.cmd_copy_buffer_regions(list, self.back, constants, &[CopyBufferRegion { src_offset: 0, dst_offset: 0, size: size_of::<Constants>() as u64 }]);
        copy_output_to(self.backend, list, eval.output, self.back);
        self.backend.close_cmd_list(list).expect("closed");
        submit_and_wait(self.backend, list);
        read_back(self.backend, self.back)
    }

    fn read_constants_index(&self, handle: UpscalerHandle) -> f32 {
        let list = self.backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
        let constants = self.context_of(handle).pictures.ids().1;
        self.backend.cmd_copy_buffer_regions(list, self.back, constants, &[CopyBufferRegion { src_offset: 0, dst_offset: 0, size: size_of::<Constants>() as u64 }]);
        self.backend.close_cmd_list(list).expect("closed");
        submit_and_wait(self.backend, list);
        self.backend.destroy_cmd_list(list);
        read_back(self.backend, self.back).0
    }

    fn free(self, more: &[ImageId]) {
        let UpscalerEvalDesc { color, depth, motion_vectors, output, .. } = self.eval;
        [color, depth, motion_vectors, output].iter().chain(more).for_each(|&id| self.backend.destroy_image(id));
        self.backend.destroy_buffer(self.back);
    }
}

fn current_tid() -> i32 {
    #[cfg(target_os = "linux")]
    // SAFETY: gettid has no preconditions.
    {
        unsafe { libc::syscall(libc::SYS_gettid) as i32 }
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

fn wait_until_parked(tid: i32, what: &str) {
    #[cfg(target_os = "linux")]
    {
        let path = format!("/proc/self/task/{tid}/stat");
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            if let Ok(stat) = std::fs::read_to_string(&path)
                && let Some((_, rest)) = stat.rsplit_once(')')
                && matches!(rest.trim_start().as_bytes().first(), Some(b'S' | b'D'))
            {
                return;
            }
            std::thread::yield_now();
        }
        panic!("{what} (tid {tid}) did not park on its lock in time");
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (tid, what);
}

#[derive(Clone, Default)]
struct LogCapture(Arc<Mutex<Vec<(tracing::Level, String, String)>>>);

#[derive(Default)]
struct MessageVisitor(String);

impl Visit for MessageVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = format!("{value:?}");
        }
    }
}

impl tracing::Subscriber for LogCapture {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        *meta.level() <= tracing::Level::INFO
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        let mut msg = MessageVisitor::default();
        event.record(&mut msg);
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push((*event.metadata().level(), event.metadata().target().to_owned(), msg.0));
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// T9 (device): a finished recording keeps its sets while others fill the ring to empty, refuses new frames cleanly, and runs right again.
#[test]
fn t9_finished_recording_keeps_its_sets_when_the_ring_is_full() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let color_zero = image(&backend, DxgiFormat::R16G16B16A16_FLOAT, RENDER, RT | STORAGE);
    let output_other = image(&backend, DxgiFormat::R16G16B16A16_FLOAT, OUTPUT, RT | STORAGE);
    let [kept_ctx, other_ctx] = [scene.context(true), scene.context(true)];
    let eval_kept = UpscalerEvalDesc { reset: true, ..scene.eval };
    let eval_other = UpscalerEvalDesc { color: color_zero, output: output_other, ..scene.eval };

    let setup = backend.create_cmd_list(QueueKind::Graphics, true).expect("setup list");
    clear_color(&backend, setup, scene.eval.color, [1.0; 4]);
    clear_color(&backend, setup, color_zero, [0.0; 4]);
    backend.close_cmd_list(setup).expect("closed");
    submit_and_wait(&backend, setup);

    // Record and run `kept`, then hold it finished without releasing it.
    let kept = backend.create_cmd_list(QueueKind::Graphics, true).expect("kept list");
    backend.upscaler_evaluate(kept, kept_ctx, &eval_kept).expect("kept frame");
    uav_to_copy_source(&backend, kept, scene.eval.output);
    copy_output_to(&backend, kept, scene.eval.output, scene.back);
    backend.close_cmd_list(kept).expect("closed");
    submit_and_wait(&backend, kept);
    let (_, red) = read_back(&backend, scene.back);
    assert!(red.iter().all(|v| (0.9..1.1).contains(v)), "first run of kept wrote ~1.0");

    // Clear output and readback so the second run of `kept` must actually write ~1.0 again.
    backend.open_cmd_list(setup).expect("open");
    clear_color(&backend, setup, scene.eval.output, [0.0; 4]);
    rt_to_copy_source(&backend, setup, scene.eval.output);
    copy_output_to(&backend, setup, scene.eval.output, scene.back);
    backend.close_cmd_list(setup).expect("closed");
    submit_and_wait(&backend, setup);
    assert!(read_back(&backend, scene.back).1.iter().all(|&v| v == 0.0), "wiped to 0 before second run");

    // Fill the remaining 255 slots of FSR's rings across open unsubmitted lists.
    let mut fillers = Vec::new();
    for count in [16usize; 15].into_iter().chain([15]) {
        let list = backend.create_cmd_list(QueueKind::Graphics, true).expect("filler");
        for _ in 0..count {
            backend.upscaler_evaluate(list, other_ctx, &eval_other).expect("fills ring");
        }
        fillers.push(list);
    }

    // Ring is full (1 held by finished `kept`, 255 by `fillers`): both unsharpened and sharpened must be refused without touching `extra`.
    let extra = backend.create_cmd_list(QueueKind::Graphics, true).expect("extra");
    let other_arc = scene.context_of(other_ctx);
    for sharpness in [0.0, 1.0] {
        let before = (Arc::strong_count(&other_arc), crate::card_counts::of_this_thread());
        let refused = backend.upscaler_evaluate(extra, other_ctx, &UpscalerEvalDesc { sharpness, ..eval_other });
        assert!(refused.as_ref().is_err_and(|e| e.to_string().contains("256 descriptor sets")), "sharpness {sharpness}: {refused:?}");
        assert_eq!((Arc::strong_count(&other_arc), crate::card_counts::of_this_thread()), before, "list untouched when ring is empty");
    }
    drop(other_arc);

    // Resubmit `kept`: its sets must still hold its bindings and produce ~1.0 in its own output.
    submit_and_wait(&backend, kept);
    let (_, red_again) = read_back(&backend, scene.back);
    assert!(red_again.iter().all(|v| (0.9..1.1).contains(v)), "second run of kept wrote ~1.0");

    // Releasing one filler makes room again, proving refused frames leaked no leases.
    backend.destroy_cmd_list(fillers.pop().expect("filler"));
    backend.upscaler_evaluate(extra, other_ctx, &eval_other).expect("free again once a filler is released");

    backend.wait_idle();
    fillers.into_iter().chain([setup, kept, extra]).for_each(|l| backend.destroy_cmd_list(l));
    [kept_ctx, other_ctx].into_iter().for_each(|h| backend.upscaler_destroy(h));
    validation_is_silent(&backend);
    scene.free(&[color_zero, output_other]);
}

/// Records two unbarriered copies to one buffer (never submitted) to prove synchronization validation is active.
fn sync_validation_on(backend: &VulkanBackend) -> bool {
    let instance = &backend.test_device().instance;
    if !instance.validation_active() {
        return false;
    }
    let _ = instance.hears();
    let [from, to] = [(); 2].map(|()| backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, 4096, false, false).expect("control buffer"));
    let list = backend.create_cmd_list(QueueKind::Graphics, true).expect("control list");
    for _ in 0..2 {
        backend.cmd_copy_buffer_regions(list, to, from, &[CopyBufferRegion { src_offset: 0, dst_offset: 0, size: 4096 }]);
    }
    backend.close_cmd_list(list).expect("closed");
    let mut heard = instance.hears();
    let hits = heard.take_out(|r| r.id.1.starts_with("SYNC-HAZARD-") && r.text.contains("WRITE_AFTER_WRITE"));
    backend.destroy_cmd_list(list);
    [from, to].into_iter().for_each(|b| backend.destroy_buffer(b));
    !hits.is_empty()
}

/// T11: synchronization validation (with shader accesses) stays silent when inputs come from render passes (including unbarriered masks) and only the title's UAV barrier follows FSR.
#[test]
fn t11_validation_is_silent_with_the_titles_barrier_behind_fsr() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let shader_sync = std::env::var("VK_LAYER_SYNCVAL_SHADER_ACCESSES_HEURISTIC").as_deref() == Ok("1") && sync_validation_on(&backend);
    if !shader_sync {
        assert_ne!(std::env::var("VSV_FSR_T11_SYNCVAL").as_deref(), Ok("1"), "synchronization validation did not activate on {}", backend.driver());
        drop(backend);
        let out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
            .args(["--exact", "upscale::fsr3::life_tests::t11_validation_is_silent_with_the_titles_barrier_behind_fsr", "--nocapture", "--test-threads=1"])
            .env("VSV_FSR_T11_SYNCVAL", "1")
            .env("VSV_VK_DEBUG", "1")
            .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
            .env("VK_LAYER_VALIDATE_SYNC", "1")
            .env("VK_LAYER_SYNCVAL_SHADER_ACCESSES_HEURISTIC", "1")
            .env("VK_LAYER_ENABLE_MESSAGE_LIMIT", "0")
            .output()
            .expect("spawn syncval child");
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        eprint!("{stderr}");
        assert!(out.status.success(), "T11 syncval child failed ({}):\n{stdout}\n{stderr}", out.status);
        return;
    }
    let scene = Scene::new(&backend);
    let mask = image(&backend, DxgiFormat::R8_UNORM, RENDER, RT | STORAGE);
    let handle = scene.context(true);
    let list = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    let dsv = DsvDesc { format: DxgiFormat::D32_FLOAT, dimension: 3, ..DsvDesc::default() };

    let eval = UpscalerEvalDesc { reactive: Some(mask), transparency: Some(mask), ..scene.eval };
    let write_inputs = |list| {
        clear_color(&backend, list, eval.color, [1.0; 4]);
        clear_color(&backend, list, eval.motion_vectors, [0.0; 4]);
        clear_color(&backend, list, mask, [0.0; 4]);
        backend.cmd_clear_dsv(list, eval.depth, &dsv, 1, 0.5, 0, &[]);
    };
    let next_frame_barriers = |list| {
        let color_war = |id| {
            tex_barrier(
                id,
                [BarrierSync::COMPUTE_SHADING, BarrierSync::RENDER_TARGET],
                [BarrierAccess::SHADER_RESOURCE, BarrierAccess::RENDER_TARGET],
                [BarrierLayout::SHADER_RESOURCE, BarrierLayout::RENDER_TARGET],
            )
        };
        let depth_war = tex_barrier(
            eval.depth,
            [BarrierSync::COMPUTE_SHADING, BarrierSync::DEPTH_STENCIL],
            [BarrierAccess::SHADER_RESOURCE, BarrierAccess::DEPTH_STENCIL_WRITE],
            [BarrierLayout::SHADER_RESOURCE, BarrierLayout::DEPTH_STENCIL_WRITE],
        );
        let out_war = tex_barrier(
            eval.output,
            [BarrierSync::COPY, BarrierSync::COMPUTE_SHADING],
            [BarrierAccess::COPY_SOURCE, BarrierAccess::UNORDERED_ACCESS],
            [BarrierLayout::COPY_SOURCE, BarrierLayout::UNORDERED_ACCESS],
        );
        backend.cmd_barrier(list, &[], &[color_war(eval.color), color_war(eval.motion_vectors), color_war(mask), depth_war, out_war], &[]);
    };

    // Frame 0 (unsharpened, pass 7 writes output) followed only by the title's enhanced UAV -> CopySource barrier.
    write_inputs(list);
    backend.upscaler_evaluate(list, handle, &UpscalerEvalDesc { sharpness: 0.0, ..eval }).expect("frame 0");
    uav_to_copy_source(&backend, list, eval.output);
    copy_output_to(&backend, list, eval.output, scene.back);

    // Frame 1 (sharpened, pass 8 RCAS writes output) followed only by a legacy UAV -> CopySource image transition.
    next_frame_barriers(list);
    write_inputs(list);
    backend.upscaler_evaluate(list, handle, &UpscalerEvalDesc { sharpness: 1.0, ..eval }).expect("frame 1");
    backend.cmd_legacy_barriers(list, &[LegacyBarrier::ImageTransition {
        image: eval.output,
        subresource: 0,
        before: ResourceState::UNORDERED_ACCESS.0,
        after: ResourceState::COPY_SOURCE.0,
    }]);
    copy_output_to(&backend, list, eval.output, scene.back);

    // Frame 2 (reset + intermediate sharpness) with enhanced barrier again.
    next_frame_barriers(list);
    write_inputs(list);
    backend.upscaler_evaluate(list, handle, &UpscalerEvalDesc { sharpness: 0.5, reset: true, ..eval }).expect("frame 2");
    uav_to_copy_source(&backend, list, eval.output);
    copy_output_to(&backend, list, eval.output, scene.back);

    backend.close_cmd_list(list).expect("closed");
    submit_and_wait(&backend, list);
    let (_, red) = read_back(&backend, scene.back);
    assert!(red.iter().all(|v| (0.9..1.1).contains(v)), "output written cleanly");

    backend.upscaler_destroy(handle);
    backend.wait_idle();
    backend.destroy_cmd_list(list);
    validation_is_silent(&backend);
    scene.free(&[mask]);
}

/// Context creation logs sizes, picture count and MiB; every size is within 5% of what its pictures hold, and a card may round each picture up, 8 MiB in all (the RTX 4090 takes 6 to 11 MiB more than they hold).
#[test]
fn context_creation_logs_sizes_and_mib_near_what_the_pictures_hold() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let table: [([u32; 2], [u32; 2], f64); 7] = [
        ([1920, 1088], [3840, 2160], 220.0),
        ([2560, 1440], [3840, 2160], 286.0),
        ([1280, 720], [2560, 1440], 98.0),
        ([1712, 960], [2560, 1440], 127.0),
        ([1280, 720], [1920, 1080], 71.0),
        ([960, 544], [1920, 1080], 55.0),
        ([3840, 2160], [3840, 2160], 475.0),
    ];
    for (render, output, expected_mib) in table {
        let log = LogCapture::default();
        let desc = context_desc(render, output, true);
        let handle = tracing::subscriber::with_default(log.clone(), || backend.upscaler_create(NO_LIST, &desc)).expect("a context");
        let ctx = backend.test_upscale().fsr_context(handle).expect("FSR's");
        let mib = ctx.pictures.bytes as f64 / f64::from(1 << 20);
        let diff = (mib - expected_mib).abs() / expected_mib;
        eprintln!("{}x{} -> {}x{}: {mib:.1} MiB (spec {expected_mib:.0} MiB, diff {:.2}%)", render[0], render[1], output[0], output[1], diff * 100.0);
        assert!((expected_mib * 0.95..=expected_mib * 1.05 + 8.0).contains(&mib), "{render:?} -> {output:?}: {mib:.1} MiB differs from {expected_mib} MiB by {:.2}%", diff * 100.0);

        let lines: Vec<_> = log
            .0
            .lock()
            .expect("log")
            .iter()
            .filter(|(lvl, target, msg)| *lvl == tracing::Level::INFO && target == "vesuvite_gpu_vk::upscale" && msg.contains(&format!("FSR {VERSION}:")))
            .map(|(_, _, msg)| msg.clone())
            .collect();
        assert_eq!(lines.len(), 1, "expected one creation log line, got {lines:#?}");
        let line = &lines[0];
        let want_sizes = format!("{}x{} to {}x{}", render[0], render[1], output[0], output[1]);
        let want_mib = format!("{mib:.1} MiB");
        assert!(line.contains(&want_sizes) && line.contains("21 pictures") && line.contains(&want_mib), "unexpected creation line: {line}");

        drop(ctx);
        backend.upscaler_destroy(handle);
    }
    backend.wait_idle();
    validation_is_silent(&backend);
}
