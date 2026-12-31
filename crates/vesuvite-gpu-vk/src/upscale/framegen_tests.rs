//! NGX's frame generation on the card, over frames of a moving square. A status of NGX proves nothing here: the generated picture is read back and judged.

use std::cell::Cell;
use std::time::Instant;

use vesuvite_gpu_abi::{
    BufferId, DxgiFormat, FrameGenMatrices, HostBackend, LegacyBarrier, MemoryKind, MemoryPool, PlacedSubresourceFootprint,
    QueryPoolHandle, QueueKind, ResourceDesc, ResourceState, SampleDesc, SubresourceFootprint, TextureCopyLocation,
};

use super::framegen_scene::{Found, Picture, Rgb, Scene};
use super::*;
use crate::VulkanBackend;
use crate::card_test::{CardBackend, Held, Sent, then_the_host_reads};
use crate::instance::WindowSurfaceDesc;

const TEXTURE_2D: u32 = 3;
const FLAG_DEPTH: u32 = 0x2;
const FLAG_STORAGE: u32 = 0x4;
const UNTOUCHED: Rgb = [255, 0, 255];
const IDENTITY: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

struct Case {
    scene: Scene,
    /// The feature and the depth and motion pictures are made for this.
    render: [u32; 2],
    /// What each frame fills of them; the rest holds depths and vectors that belong to nothing.
    filled: [u32; 2],
    format: DxgiFormat,
    hudless: bool,
    /// Beside 1 the vectors are told wrongly on purpose.
    mv_factor: f32,
    frames: u32,
    /// Calls in a row in one list behind the frames, so that the card is awake while they are timed.
    burst: u32,
}

impl Case {
    fn new(scene: Scene, render: [u32; 2]) -> Self {
        Self { scene, render, filled: render, format: DxgiFormat::R8G8B8A8_UNORM, hudless: false, mv_factor: 1.0, frames: 5, burst: 0 }
    }
}

struct Ran {
    /// What NGX left for each frame, the first one a reset.
    generated: Vec<Picture>,
    card_ms: Vec<f64>,
    record_us: Vec<f64>,
    /// Bytes of the card this process has: before the feature, with it, after the calls, and after its release.
    memory: [u64; 4],
    /// Milliseconds a call of the burst: by the card's clock, and from the submission to its fence.
    burst_ms: Option<[f64; 2]>,
}

fn backend() -> CardBackend {
    let backend = CardBackend::new(WindowSurfaceDesc::Headless);
    let caps = backend.framegen_caps();
    assert!(caps.dlss_max_generated > 0, "NGX offers no frame generation: {caps:?}");
    println!("{caps:?}");
    backend
}

fn pack(format: DxgiFormat, [r, g, b]: Rgb) -> u32 {
    let ten = |v: u8| (u32::from(v) * 1023 + 127) / 255;
    match format {
        DxgiFormat::R8G8B8A8_UNORM => u32::from_le_bytes([r, g, b, 255]),
        DxgiFormat::B8G8R8A8_UNORM => u32::from_le_bytes([b, g, r, 255]),
        DxgiFormat::R10G10B10A2_UNORM => ten(r) | ten(g) << 10 | ten(b) << 20 | 3 << 30,
        other => panic!("no packing for {other:?}"),
    }
}

fn unpack(format: DxgiFormat, word: u32) -> Rgb {
    let [x, y, z, _] = word.to_le_bytes();
    let eight = |shift: u32| (((word >> shift & 1023) * 255 + 511) / 1023) as u8;
    match format {
        DxgiFormat::R8G8B8A8_UNORM => [x, y, z],
        DxgiFormat::B8G8R8A8_UNORM => [z, y, x],
        DxgiFormat::R10G10B10A2_UNORM => [eight(0), eight(10), eight(20)],
        other => panic!("no unpacking for {other:?}"),
    }
}

/// Exact for the whole numbers these scenes move by.
fn half(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exponent = ((bits >> 23 & 0xFF) as i32 - 127 + 15) as u16;
    (bits >> 16 & 0x8000) as u16 | exponent << 10 | (bits >> 13 & 0x3FF) as u16
}

/// A 4-byte picture in a mapped buffer, which only [`Made::free`] gives back.
#[derive(Clone, Copy)]
struct Rows<'a> {
    backend: &'a VulkanBackend,
    buffer: BufferId,
    at: PlacedSubresourceFootprint,
}

impl<'a> Rows<'a> {
    fn new(backend: &'a VulkanBackend, kind: MemoryKind, format: DxgiFormat, [width, height]: [u32; 2]) -> Self {
        let row_pitch = (width * 4).next_multiple_of(256);
        let pool = if kind == MemoryKind::ReadBack { MemoryPool::ReadBack } else { MemoryPool::Upload };
        let buffer = backend.create_buffer(kind, pool, u64::from(row_pitch * height), false, false).expect("buffer");
        let footprint = SubresourceFootprint { format, width, height, depth: 1, row_pitch };
        Self { backend, buffer, at: PlacedSubresourceFootprint { offset: 0, footprint } }
    }

    /// One row; no submission may use the buffer meanwhile.
    fn row(&self, y: u32) -> *mut u32 {
        let start = self.backend.buffer_mapped_ptr(self.buffer).expect("mapped");
        // SAFETY: `y` is a row of the footprint, which the buffer was made for.
        unsafe { start.add((y * self.at.footprint.row_pitch) as usize).cast() }
    }

    fn write(&self, word: impl Fn(u32, u32) -> u32) {
        for y in 0..self.at.footprint.height {
            let row = self.row(y);
            for x in 0..self.at.footprint.width {
                // SAFETY: inside the row; no submission reads it now.
                unsafe { row.add(x as usize).write(word(x, y)) };
            }
        }
    }

    fn read(&self) -> Vec<u32> {
        let f = self.at.footprint;
        // SAFETY: each row lies inside the buffer, which the finished list filled.
        (0..f.height).flat_map(|y| unsafe { std::slice::from_raw_parts(self.row(y), f.width as usize) }.to_vec()).collect()
    }

    fn location(&self) -> TextureCopyLocation {
        TextureCopyLocation::PlacedFootprint { buffer: self.buffer, footprint: self.at }
    }
}

/// All a case makes. Nothing in it goes by itself; the case holds it from before its first submission until the card is idle behind its last.
struct Made {
    images: Vec<ImageId>,
    buffers: Vec<BufferId>,
    clock: QueryPoolHandle,
    feature: Cell<Option<FrameGenHandle>>,
}

impl Made {
    /// Gives back what the process has on the card once the feature is gone.
    fn free(self, backend: &VulkanBackend) -> u64 {
        backend.framegen_destroy(self.feature.get().expect("the feature was made"));
        let left = memory(backend);
        backend.destroy_query_pool(self.clock);
        self.images.into_iter().for_each(|image| backend.destroy_image(image));
        self.buffers.into_iter().for_each(|buffer| backend.destroy_buffer(buffer));
        left
    }
}

/// Whether every queue is through, NGX's own work among it. Nothing else submits in these tests.
fn idle(backend: &VulkanBackend) -> Result<(), String> {
    // SAFETY: a live device, and no other thread uses its queues.
    unsafe { backend.test_device().raw.device_wait_idle() }.map_err(|e| format!("vkDeviceWaitIdle: {e}"))
}

fn image(backend: &VulkanBackend, [width, height]: [u32; 2], format: DxgiFormat, flags: u32) -> ImageId {
    let desc = ResourceDesc {
        dimension: TEXTURE_2D,
        width: u64::from(width),
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags,
        ..ResourceDesc::default()
    };
    backend.create_image(MemoryPool::FrameGen, &desc, 0, &[], None).expect("image")
}

/// Records on a list of its own, waits until the card is through, then calls `after`: the clock is read while the list's fence lives.
fn on_card(backend: &CardBackend, record: impl FnOnce(CmdListHandle), after: impl FnOnce()) {
    backend.list_begins();
    let list = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
    record(list);
    let raw = backend.cmd_manager().raw_cmd_buf(list).expect("a command buffer");
    assert_eq!(backend.cmd_fault(list), None);
    backend.close_cmd_list(list).expect("close");
    let fence = backend.create_fence(0).expect("fence");
    Sent::new(&**backend, "a list of the case", list, fence, ()).done(&**backend, after);
    backend.list_ends(raw);
}

fn memory(backend: &VulkanBackend) -> u64 {
    backend.video_memory_info().expect("VK_EXT_memory_budget").local_usage
}

fn run(backend: &CardBackend, case: &Case) -> Ran {
    let (scene, size, render) = (case.scene, case.scene.size, case.render);
    let (near, far, fov) = (0.1f32, 1000.0f32, 1.0f32);
    let (depth_format, mv_format) = (DxgiFormat::D32_FLOAT, DxgiFormat::R16G16_FLOAT);
    let colour = image(backend, size, case.format, FLAG_STORAGE);
    let hudless = case.hudless.then(|| image(backend, size, case.format, FLAG_STORAGE));
    let depth = image(backend, render, depth_format, FLAG_DEPTH);
    let vectors = image(backend, render, mv_format, FLAG_STORAGE);
    let output = image(backend, size, case.format, FLAG_STORAGE);
    let colour_rows = Rows::new(backend, MemoryKind::Upload, case.format, size);
    let untouched_rows = Rows::new(backend, MemoryKind::Upload, case.format, size);
    let depth_rows = Rows::new(backend, MemoryKind::Upload, DxgiFormat::R32_TYPELESS, render);
    let vector_rows = Rows::new(backend, MemoryKind::Upload, mv_format, render);
    let out_rows = Rows::new(backend, MemoryKind::ReadBack, case.format, size);
    let untouched = pack(case.format, UNTOUCHED);
    untouched_rows.write(|_, _| untouched);

    let inputs: Vec<_> = [colour, depth, vectors].into_iter().chain(hudless).collect();
    let clock = backend.create_host_read_timestamps(2).expect("clock");
    let made = Made {
        images: inputs.iter().copied().chain([output]).collect(),
        buffers: [colour_rows, untouched_rows, depth_rows, vector_rows, out_rows].map(|rows| rows.buffer).to_vec(),
        clock,
        feature: Cell::new(None),
    };
    let made = Held::sent("a case's feature, pictures, buffers and clock", made, |_| ());
    let empty = memory(backend);
    let desc = FrameGenCreateDesc {
        width: size[0],
        height: size[1],
        render_width: render[0],
        render_height: render[1],
        color_format: case.format,
        depth_format,
        mv_format,
        hdr: false,
        depth_inverted: true,
        max_generated: 1,
    };
    on_card(backend, |list| made.feature.set(Some(backend.framegen_create(list, &desc).expect("the feature is made"))), || ());
    let feature = made.feature.get().expect("made");
    let with_feature = memory(backend);

    let (across, up) = (1.0 / ((fov / 2.0).tan() * size[0] as f32 / size[1] as f32), 1.0 / (fov / 2.0).tan());
    let (a, b) = (near / (far - near), near * far / (far - near));
    let matrices = FrameGenMatrices {
        view_to_clip: [[across, 0.0, 0.0, 0.0], [0.0, up, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]],
        clip_to_view: [[1.0 / across, 0.0, 0.0, 0.0], [0.0, 1.0 / up, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]],
        clip_to_lens_clip: IDENTITY,
        clip_to_prev_clip: IDENTITY,
        prev_clip_to_clip: IDENTITY,
    };
    let period = f64::from(backend.capabilities().timestamp_period_ns);
    let whole = |image| TextureCopyLocation::SubresourceIndex { image, subresource: 0 };
    let turn = |list, images: &[ImageId], before: ResourceState, after: ResourceState| {
        let all: Vec<_> = images
            .iter()
            .map(|&image| LegacyBarrier::ImageTransition { image, subresource: u32::MAX, before: before.0, after: after.0 })
            .collect();
        backend.cmd_legacy_barriers(list, &all);
    };
    let mut ran = Ran { generated: Vec::new(), card_ms: Vec::new(), record_us: Vec::new(), memory: [empty, with_feature, 0, 0], burst_ms: None };
    let filled = case.filled;
    let to_render = filled[0] as f32 / size[0] as f32;
    let [square, ground] = [super::framegen_scene::SQUARE, super::framegen_scene::GROUND].map(|c| pack(case.format, c));
    let moved = u32::from(half(-(scene.speed as f32) * to_render));
    let astray = u32::from(half(-64.0)) << 16 | u32::from(half(64.0));
    let mut last = None;
    for frame in 0..case.frames {
        let at = frame as f32;
        colour_rows.write(|x, y| if scene.inside(x as f32 + 0.5, y as f32 + 0.5, at) { square } else { ground });
        let inside = |x: u32, y: u32| scene.inside((x as f32 + 0.5) / to_render, (y as f32 + 0.5) / to_render, at);
        // The square 1 from the camera, the ground 10.
        let used = |x: u32, y: u32| x < filled[0] && y < filled[1];
        depth_rows.write(|x, y| if used(x, y) { (b / if inside(x, y) { 1.0 } else { 10.0 } - a).to_bits() } else { 1.0f32.to_bits() });
        vector_rows.write(|x, y| if !used(x, y) { astray } else if inside(x, y) { moved } else { 0 });
        let eval = FrameGenEvalDesc {
            backbuffer: colour,
            hudless,
            depth,
            motion_vectors: vectors,
            output,
            width: size[0],
            height: size[1],
            render_size: filled,
            depth_size: filled,
            mv_size: filled,
            jitter: [0.0; 2],
            mv_scale: [case.mv_factor; 2],
            mv_jittered: false,
            camera_pos: [0.0; 3],
            camera_up: [0.0, 1.0, 0.0],
            camera_right: [1.0, 0.0, 0.0],
            camera_fwd: [0.0, 0.0, -1.0],
            camera_near: near,
            camera_far: far,
            camera_fov: fov,
            camera_aspect: size[0] as f32 / size[1] as f32,
            matrices,
            generated_index: 1,
            generated_count: 1,
            reset: frame == 0,
            frame_index: u64::from(frame),
        };
        last = Some(eval);
        let mut ticks = [0; 2];
        let mut read = false;
        let record = |list| {
            turn(list, &inputs, ResourceState::NON_PIXEL_SHADER_RESOURCE, ResourceState::COPY_DEST);
            turn(list, &[output], ResourceState::COPY_SOURCE, ResourceState::COPY_DEST);
            let mut fills = vec![(colour, &colour_rows), (depth, &depth_rows), (vectors, &vector_rows), (output, &untouched_rows)];
            fills.extend(hudless.map(|image| (image, &colour_rows)));
            for (image, rows) in fills {
                backend.cmd_copy_texture_region_host(list, &whole(image), [0; 3], &rows.location(), None);
            }
            turn(list, &inputs, ResourceState::COPY_DEST, ResourceState::NON_PIXEL_SHADER_RESOURCE);
            turn(list, &[output], ResourceState::COPY_DEST, ResourceState::UNORDERED_ACCESS);
            backend.cmd_write_timestamp(list, clock, 0);
            let started = Instant::now();
            backend.framegen_evaluate(list, feature, &eval).expect("the call is recorded");
            ran.record_us.push(started.elapsed().as_secs_f64() * 1e6);
            backend.cmd_write_timestamp(list, clock, 1);
            turn(list, &[output], ResourceState::UNORDERED_ACCESS, ResourceState::COPY_SOURCE);
            backend.cmd_copy_texture_region_host(list, &out_rows.location(), [0; 3], &whole(output), None);
            then_the_host_reads(&**backend, list, out_rows.buffer, u64::from(out_rows.at.footprint.row_pitch * out_rows.at.footprint.height));
        };
        on_card(backend, record, || read = backend.read_timestamps(clock, 0, &mut ticks));
        assert!(read, "the clock was not read");
        ran.card_ms.push(ticks[1].wrapping_sub(ticks[0]) as f64 * period / 1e6);
        ran.generated.push(Picture { size, pixels: out_rows.read().into_iter().map(|w| unpack(case.format, w)).collect() });
    }
    if let Some(eval) = last.filter(|_| case.burst > 0) {
        let mut ticks = [0; 2];
        let (mut read, mut recorded) = (false, Instant::now());
        let record = |list| {
            turn(list, &[output], ResourceState::COPY_SOURCE, ResourceState::UNORDERED_ACCESS);
            backend.cmd_write_timestamp(list, clock, 0);
            for _ in 0..case.burst {
                backend.framegen_evaluate(list, feature, &eval).expect("the call is recorded");
                turn(list, &[output], ResourceState::UNORDERED_ACCESS, ResourceState::UNORDERED_ACCESS);
            }
            turn(list, &[output], ResourceState::UNORDERED_ACCESS, ResourceState::COPY_SOURCE);
            backend.cmd_write_timestamp(list, clock, 1);
            recorded = Instant::now();
        };
        on_card(backend, record, || read = backend.read_timestamps(clock, 0, &mut ticks));
        let wall = recorded.elapsed().as_secs_f64() * 1e3;
        assert!(read, "the clock was not read");
        let card = ticks[1].wrapping_sub(ticks[0]) as f64 * period / 1e6;
        ran.burst_ms = Some([card, wall].map(|all| all / f64::from(case.burst)));
    }
    ran.memory[2] = memory(backend);
    ran.memory[3] = made.back(|_| idle(backend)).free(backend);
    ran
}

/// Judges every picture but the reset's, which must be no generated one.
fn judge(case: &Case, ran: &Ran) -> Vec<Found> {
    let reset = case.scene.judge(&ran.generated[0], 1);
    println!("RESET judged {reset:?}");
    assert!(reset.is_err(), "the picture of a reset passed as generated");
    let judged = (1..case.frames).map(|after| (after, case.scene.judge(&ran.generated[after as usize], after)));
    judged.map(|(after, j)| j.unwrap_or_else(|why| panic!("the picture before frame {after}: {why}"))).collect()
}

fn save(what: &str, picture: &Picture) {
    let folder = std::env::var_os("VSV_FRAMEGEN_OUT").map_or_else(std::env::temp_dir, PathBuf::from);
    let path = folder.join(format!("framegen-{what}.ppm"));
    picture.save(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    println!("SAVED {}", path.display());
}

const HD: Scene = Scene { size: [1280, 720], side: 160, speed: 48 };

#[test]
#[ignore = "hardware: an RTX 40 card and NVIDIA's libnvidia-ngx-dlssg.so in VSV_DLSS_PATH"]
fn framegen_moving_square_lies_halfway() {
    let backend = backend();
    let case = Case::new(HD, [640, 360]);
    let ran = run(&backend, &case);
    let last = case.frames - 1;
    // Saved before they are judged: a wrong picture is worth a look.
    save("1-before", &HD.draw(last as f32 - 1.0));
    save("2-generated", &ran.generated[last as usize]);
    save("3-after", &HD.draw(last as f32));
    let found = judge(&case, &ran);
    for (at, f) in found.iter().enumerate() {
        println!("GENERATED {} left {:.1} (neighbours {} and {}) {f:?}", at + 1, f.left, HD.left(at as f32), HD.left(at as f32 + 1.0));
    }
    assert!(!found.is_empty());
    println!("COUNT {} card_ms {:.3?} record_us {:.0?}", found.len(), ran.card_ms, ran.record_us);
    backend.finish(idle);
}

#[test]
#[ignore = "hardware: as framegen_moving_square_lies_halfway"]
fn framegen_takes_every_shown_format_and_a_hudless_picture() {
    let backend = backend();
    let mut wrong = Vec::new();
    for format in [DxgiFormat::R8G8B8A8_UNORM, DxgiFormat::B8G8R8A8_UNORM, DxgiFormat::R10G10B10A2_UNORM] {
        for hudless in [false, true] {
            let case = Case { format, hudless, ..Case::new(HD, [640, 360]) };
            let ran = run(&backend, &case);
            let judged = HD.judge(&ran.generated[4], 4);
            println!("FORMAT {format:?} hudless {hudless}: {judged:?}");
            if let Err(why) = judged {
                save(&format!("wrong-{}-{hudless}", format.0), &ran.generated[4]);
                wrong.push((format, hudless, why));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
    backend.finish(idle);
}

#[test]
#[ignore = "hardware: as framegen_moving_square_lies_halfway"]
fn framegen_reads_only_the_part_a_frame_filled() {
    let backend = backend();
    for filled in [[640, 360], [512, 288], [320, 180]] {
        let case = Case { filled, ..Case::new(HD, [640, 360]) };
        println!("PART {filled:?} {:?}", judge(&case, &run(&backend, &case)));
    }
    backend.finish(idle);
}

/// The square moves by more than its side, which NGX does not find in the colours alone: only vectors in its own unit put it halfway.
#[test]
#[ignore = "hardware: as framegen_moving_square_lies_halfway"]
fn framegen_takes_vectors_in_pixels_of_their_picture() {
    let backend = backend();
    let scene = Scene { speed: 240, ..HD };
    for (what, mv_factor) in [("pixels", 1.0), ("no vectors", 0.0), ("over the width", 1.0 / 640.0), ("twice over the width", 2.0 / 640.0), ("times the width", 640.0), ("backwards", -1.0)] {
        let case = Case { mv_factor, frames: 4, ..Case::new(scene, [640, 360]) };
        let judged = scene.judge(&run(&backend, &case).generated[3], 3);
        println!("UNIT {what}: {judged:?}");
        assert_eq!(judged.is_ok(), what == "pixels", "{what}: {judged:?}");
    }
    backend.finish(idle);
}

#[test]
#[ignore = "hardware: as framegen_moving_square_lies_halfway"]
fn framegen_cost_by_picture_size() {
    let backend = backend();
    for (size, render) in [([1920, 1080], [1280, 720]), ([2560, 1440], [1280, 720]), ([3840, 2160], [2560, 1440])] {
        let scene = Scene { size, side: size[1] / 6 * 2, speed: size[0] / 80 };
        let case = Case { frames: 4, burst: 200, ..Case::new(scene, render) };
        let ran = run(&backend, &case);
        let mb = |at: usize| (ran.memory[at] as i64 - ran.memory[0] as i64) / (1 << 20);
        let [card, wall] = ran.burst_ms.expect("a burst was asked for");
        println!("COST {size:?} from {render:?}: memory with the feature +{} MB, after the calls +{}, released +{}", mb(1), mb(2), mb(3));
        println!("COST {size:?} a call of {} in a row: {card:.3} ms by the card's clock, {wall:.3} to the fence; recording {:.0?} us", case.burst, ran.record_us);
        judge(&case, &ran);
    }
    backend.finish(idle);
}
