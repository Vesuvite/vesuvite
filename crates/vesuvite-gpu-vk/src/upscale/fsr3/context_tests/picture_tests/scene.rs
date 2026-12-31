//! What FSR is shown and what its answer is judged by: scenes that are formulas, so that the true picture is known at any size; the title's pictures around a context; and AMD's first frame and sharpening worked out again by hand, with zero for whatever lies outside a picture.

use std::cell::{Cell, RefCell};

use vesuvite_gpu_abi::FenceHandle;

use super::super::*;
use crate::upscale::framegen_scene;
use plan::Of2;

pub(super) type Rgb = [f32; 3];

/// What a scene shows at a place, given in output pixels.
#[derive(Clone, Copy)]
pub(super) struct Point {
    pub(super) colour: Rgb,
    pub(super) metres: f32,
    /// Output pixels it moved to the right and down since the frame before.
    pub(super) step: [f32; 2],
}

/// Pixels of 0 to 1. Detail down to one output pixel, other in each channel, and unlike itself however it is turned.
pub(super) fn still([x, y]: [f32; 2]) -> Point {
    let on = |yes: bool, a: f32, b: f32| if yes { a } else { b };
    let mut colour = [0.15 + 0.5 * x / 256.0, 0.6 - 0.4 * y / 128.0, 0.2 + 0.3 * (x + y) / 384.0];
    if (x - 62.0).hypot(y - 44.0) < 30.0 {
        let stripe = (x * 0.9 + y * 0.45).sin();
        colour = [0.75 + 0.2 * stripe, 0.4 + 0.3 * stripe, 0.2 - 0.1 * stripe];
    }
    if (130.0..226.0).contains(&x) && (14.0..62.0).contains(&y) {
        let odd = ((x / 5.0).floor() + (y / 3.0).floor()).rem_euclid(2.0) == 1.0;
        colour = [on(odd, 0.1, 0.7), on(odd, 0.8, 0.25), on(odd, 0.3, 0.9)];
    }
    if y > 80.0 && (x * 0.35 + y).rem_euclid(13.0) < 2.0 {
        colour = [0.95, 0.9, 0.85];
    }
    if (200.0..248.0).contains(&x) && y > 96.0 {
        colour = [0.05, 0.1, 0.45];
    }
    Point { colour, metres: 50.0, step: [0.0; 2] }
}

/// Side of the square of [`moving`], its place in frame 0, and output pixels a frame: whole ones, other in x and y.
pub(super) const SIDE: f32 = 32.0;
pub(super) const FROM: [f32; 2] = [17.0, 9.0];
pub(super) const STEP: [f32; 2] = [4.0, 2.0];
pub(super) const GROUND: Rgb = [0.06, 0.14, 0.35];
pub(super) const SQUARE: Rgb = [0.8, 0.45, 0.1];

pub(super) fn corner(frame: u32) -> [f32; 2] {
    [0, 1].map(|i| FROM[i] + STEP[i] * frame as f32)
}

/// A checked square, near, whose checks neither fit the render pixels nor repeat after twice a step, over a ground of faint stripes that stands still.
pub(super) fn moving(frame: u32, [x, y]: [f32; 2]) -> Point {
    let [u, v] = [x - corner(frame)[0], y - corner(frame)[1]];
    if (0.0..SIDE).contains(&u) && (0.0..SIDE).contains(&v) {
        let part = if ((u / 7.0).floor() + (v / 5.0).floor()).rem_euclid(2.0) == 1.0 { 0.35 } else { 1.0 };
        return Point { colour: SQUARE.map(|c| c * part), metres: 10.0, step: STEP };
    }
    let part = 1.0 + 0.25 * (x * 0.5 - y * 0.3).sin();
    Point { colour: GROUND.map(|c| c * part), metres: 50.0, step: [0.0; 2] }
}

/// One picture of a frame, all four channels of each texel.
#[derive(Clone, PartialEq, Debug)]
pub(super) struct Picture4 {
    pub(super) size: [u32; 2],
    pub(super) texels: Vec<[f32; 4]>,
}

pub(super) fn everywhere(_: [u32; 2]) -> bool {
    true
}

impl Picture4 {
    pub(super) fn of(size: [u32; 2], mut at: impl FnMut([u32; 2]) -> Rgb) -> Self {
        let places = (0..size[1]).flat_map(|y| (0..size[0]).map(move |x| [x, y]));
        Self { size, texels: places.map(|p| at(p)).map(|[r, g, b]| [r, g, b, 1.0]).collect() }
    }

    /// The scene itself: 16 places in each pixel.
    pub(super) fn truth(size: [u32; 2], world: impl Fn([f32; 2]) -> Point) -> Self {
        Self::of(size, |[x, y]| {
            let mut sum = [0.0; 3];
            for i in 0..16 {
                let part = [i % 4, i / 4].map(|p| (p as f32 + 0.5) / 4.0);
                let colour = world([x as f32 + part[0], y as f32 + part[1]]).colour;
                (0..3).for_each(|c| sum[c] += colour[c] / 16.0);
            }
            sum
        })
    }

    pub(super) fn at(&self, [x, y]: [u32; 2]) -> [f32; 4] {
        self.texels[(y * self.size[0] + x) as usize]
    }

    /// The texel, or zero outside, as D3D12 reads.
    fn or_zero(&self, [x, y]: [i32; 2]) -> Rgb {
        let inside = x >= 0 && y >= 0 && x < self.size[0] as i32 && y < self.size[1] as i32;
        if inside { self.rgb([x as u32, y as u32]) } else { [0.0; 3] }
    }

    pub(super) fn rgb(&self, at: [u32; 2]) -> Rgb {
        let [r, g, b, _] = self.at(at);
        [r, g, b]
    }

    fn places(&self) -> impl Iterator<Item = [u32; 2]> + use<> {
        let [w, h] = self.size;
        (0..h).flat_map(move |y| (0..w).map(move |x| [x, y]))
    }

    fn finite_pair(&self, other: &Self, at: [u32; 2]) -> (Rgb, Rgb) {
        let (a, b) = (self.rgb(at), other.rgb(at));
        assert!(a.iter().all(|v| v.is_finite()) && b.iter().all(|v| v.is_finite()), "non-finite colour at {at:?}: {a:?} against {b:?}");
        (a, b)
    }

    /// Root of the mean square of what the colours differ by, where `inside` says so.
    pub(super) fn error(&self, other: &Self, inside: impl Fn([u32; 2]) -> bool) -> f32 {
        assert_eq!(self.size, other.size, "picture sizes differ");
        let (mut sum, mut count) = (0.0f64, 0u32);
        for at in self.places().filter(|&at| inside(at)) {
            let (a, b) = self.finite_pair(other, at);
            sum += (0..3).map(|c| f64::from(a[c] - b[c]).powi(2)).sum::<f64>();
            count += 3;
        }
        assert!(count > 0, "nothing was compared");
        (sum / f64::from(count)).sqrt() as f32
    }

    /// The largest difference of a colour, and where.
    pub(super) fn worst(&self, other: &Self, inside: impl Fn([u32; 2]) -> bool) -> (f32, [u32; 2]) {
        assert_eq!(self.size, other.size, "picture sizes differ");
        let mut worst = (-1.0, [0; 2]);
        for at in self.places().filter(|&at| inside(at)) {
            let (a, b) = self.finite_pair(other, at);
            for apart in (0..3).map(|c| (a[c] - b[c]).abs()) {
                if apart > worst.0 {
                    worst = (apart, at);
                }
            }
        }
        assert!(worst.0 >= 0.0, "nothing was compared");
        worst
    }

    /// Mean step from a pixel to its right and lower neighbours.
    pub(super) fn contrast(&self) -> f32 {
        let [w, h] = self.size;
        let inner: Vec<_> = self.places().filter(|&[x, y]| x + 1 < w && y + 1 < h).collect();
        let steps = inner.iter().map(|&[x, y]| {
            let (here, right, down) = (self.rgb([x, y]), self.rgb([x + 1, y]), self.rgb([x, y + 1]));
            (0..3).map(|c| (here[c] - right[c]).abs() + (here[c] - down[c]).abs()).sum::<f32>()
        });
        steps.sum::<f32>() / inner.len() as f32
    }

    pub(super) fn finite(&self) -> bool {
        self.texels.iter().flatten().all(|v| v.is_finite())
    }

    /// Into the folder `VSV_FSR_OUT`, for a person to look at.
    pub(super) fn save(&self, name: &str) {
        let Some(folder) = std::env::var_os("VSV_FSR_OUT") else { return };
        let pixels = self.texels.iter().map(|t| [0, 1, 2].map(|c| (t[c].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8)).collect();
        let path = std::path::Path::new(&folder).join(format!("{name}.ppm"));
        framegen_scene::Picture { size: self.size, pixels }.save(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }

    /// Four times what the two differ by.
    pub(super) fn difference(&self, other: &Self) -> Self {
        Self::of(self.size, |at| [0, 1, 2].map(|c| (self.at(at)[c] - other.at(at)[c]).abs() * 4.0))
    }
}

/// The jitter of a frame, as games choose it: Halton's places, 32 of them.
pub(super) fn jitter(frame: u32) -> [f32; 2] {
    [2, 3].map(|base| {
        let (mut index, mut part, mut out) = (frame % 32 + 1, 1.0, 0.0);
        while index > 0 {
            part /= base as f32;
            out += part * (index % base) as f32;
            index /= base;
        }
        out - 0.5
    })
}

/// The title's picture of a scene, one place a pixel.
#[derive(Clone)]
pub(super) struct Shot {
    pub(super) size: [u32; 2],
    pub(super) jitter: [f32; 2],
    pub(super) colour: Vec<Rgb>,
    metres: Vec<f32>,
    /// Render pixels back to the place of the frame before.
    back: Vec<[f32; 2]>,
}

impl Shot {
    pub(super) fn even(size: [u32; 2], colour: Rgb) -> Self {
        let count = (size[0] * size[1]) as usize;
        Self { size, jitter: [0.0; 2], colour: vec![colour; count], metres: vec![50.0; count], back: vec![[0.0; 2]; count] }
    }

    /// A point that lies at `p` without jitter lies at `p + jitter` in it.
    pub(super) fn take(size: [u32; 2], output: [u32; 2], jitter: [f32; 2], world: impl Fn([f32; 2]) -> Point) -> Self {
        let mut shot = Self { size, jitter, colour: Vec::new(), metres: Vec::new(), back: Vec::new() };
        let scale = [0, 1].map(|i| output[i] as f32 / size[i] as f32);
        for (x, y) in (0..size[1]).flat_map(|y| (0..size[0]).map(move |x| (x, y))) {
            let at = [x, y].map(|p| p as f32 + 0.5);
            let point = world([0, 1].map(|i| (at[i] - jitter[i]) * scale[i]));
            shot.colour.push(point.colour);
            shot.metres.push(point.metres);
            shot.back.push([0, 1].map(|i| -point.step[i] / scale[i]));
        }
        shot
    }

    fn clamped(&self, [x, y]: [i32; 2]) -> Rgb {
        let at = |p: i32, i: usize| p.clamp(0, self.size[i] as i32 - 1) as u32;
        self.colour[(at(y, 1) * self.size[0] + at(x, 0)) as usize]
    }

    /// This one frame alone, made larger with a linear filter.
    pub(super) fn enlarged(&self, output: [u32; 2]) -> Picture4 {
        Picture4::of(output, |at| {
            let place = [0, 1].map(|i| (at[i] as f32 + 0.5) * self.size[i] as f32 / output[i] as f32 + self.jitter[i] - 0.5);
            let (low, part) = (place.map(|p| p.floor() as i32), place.map(|p| p - p.floor()));
            let texel = |x, y| self.clamped([low[0] + x, low[1] + y]);
            let (a, b, c, d) = (texel(0, 0), texel(1, 0), texel(0, 1), texel(1, 1));
            let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
            [0, 1, 2].map(|i| mix(mix(a[i], b[i], part[0]), mix(c[i], d[i], part[0]), part[1]))
        })
    }

    /// What `accumulate` makes of a frame without a past (`ComputeUpsampledColorAndWeight`, `bIsInitialSample`): the 3x3 texels around, weighed by distance, those outside not at all.
    pub(super) fn first_frame(&self, output: [u32; 2], exposure: f32) -> Picture4 {
        let peak = |c: Rgb| c[0].max(c[1]).max(c[2]);
        Picture4::of(output, |at| {
            let place = [0, 1].map(|i| (at[i] as f32 + 0.5) * (self.size[i] as f32 / output[i] as f32));
            let texel = place.map(|p| p.floor() as i32);
            let (mut sum, mut weights) = ([0.0; 3], 0.0);
            for (dx, dy) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))) {
                let from = [texel[0] + dx, texel[1] + dy];
                if (0..2).any(|i| from[i] < 0 || from[i] >= self.size[i] as i32) {
                    continue;
                }
                let away = [0, 1].map(|i| from[i] as f32 + 0.5 - self.jitter[i] - place[i]);
                let weight = (-2.3 * (away[0] * away[0] + away[1] * away[1])).exp();
                let colour = self.clamped(from).map(|c| c * exposure);
                (0..3).for_each(|c| sum[c] += colour[c] / (peak(colour) + 1.0) * weight);
                weights += weight;
            }
            let mean = sum.map(|c| c / weights);
            mean.map(|c| c / (1.0 - peak(mean)) / exposure)
        })
    }
}

/// `ffxApproximateReciprocalMedium`.
fn about_one_over(value: f32) -> f32 {
    let b = f32::from_bits(0x7ef1_9fff_u32.wrapping_sub(value.to_bits()));
    b * (-b * value + 2.0)
}

/// `FsrRcasF` at full strength, with zero outside or, to show that it matters, with the nearest texel.
pub(super) fn sharpened(input: &Picture4, exposure: f32, zero_outside: bool) -> Picture4 {
    let [w, h] = input.size.map(|side| side as i32);
    Picture4::of(input.size, |[x, y]| {
        let load = |dx: i32, dy: i32| {
            let at = [x as i32 + dx, y as i32 + dy];
            let at = if zero_outside { at } else { [at[0].clamp(0, w - 1), at[1].clamp(0, h - 1)] };
            input.or_zero(at).map(|c| c * exposure)
        };
        let (here, around) = (load(0, 0), [load(0, -1), load(-1, 0), load(1, 0), load(0, 1)]);
        let luma = |c: Rgb| c[2] * 0.5 + (c[0] * 0.5 + c[1]);
        let lumas = around.map(luma);
        let (most, least) = lumas.iter().fold((luma(here), luma(here)), |(a, b), &l| (a.max(l), b.min(l)));
        let noise = (lumas.iter().sum::<f32>() * 0.25 - luma(here)).abs() * about_one_over(most - least);
        let mut lobe = f32::MIN;
        for c in 0..3 {
            let ring = around.map(|n| n[c]);
            let (least, most) = (ring.into_iter().fold(f32::MAX, f32::min), ring.into_iter().fold(f32::MIN, f32::max));
            lobe = lobe.max((-least / (4.0 * most)).max((1.0 - most) / (4.0 * least - 4.0)));
        }
        let lobe = lobe.min(0.0).max(-0.1875) * (1.0 - 0.5 * noise.clamp(0.0, 1.0));
        [0, 1, 2].map(|c| (around.iter().map(|n| lobe * n[c]).sum::<f32>() + here[c]) * about_one_over(4.0 * lobe + 1.0) / exposure)
    })
}

/// A list that is recorded, sent and waited for, again and again.
pub(super) struct Card<'a> {
    pub(super) backend: &'a VulkanBackend,
    list: CmdListHandle,
    done: FenceHandle,
    sent: Cell<u64>,
}

impl<'a> Card<'a> {
    pub(super) fn new(backend: &'a VulkanBackend) -> Self {
        let list = backend.create_cmd_list(QueueKind::Graphics, false).expect("a list");
        Self { backend, list, done: backend.create_fence(0).expect("a fence"), sent: Cell::new(0) }
    }

    pub(super) fn run(&self, record: impl FnOnce(CmdListHandle)) {
        let backend = self.backend;
        backend.open_cmd_list(self.list).expect("open");
        record(self.list);
        backend.close_cmd_list(self.list).expect("closed");
        self.sent.set(self.sent.get() + 1);
        backend.queue_submit(QueueKind::Graphics, &[self.list], &[], &[(self.done, self.sent.get())]).expect("submitted");
        assert!(backend.fence_wait_cpu(self.done, self.sent.get(), WAIT_NS).expect("a wait"));
    }

    /// The title's kind of barrier, and with a picture a clear of it between two.
    fn barrier(&self, list: CmdListHandle, cleared: Option<ImageId>) {
        let (all, any) = (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        let everything = [vk::MemoryBarrier2::default().src_stage_mask(all).src_access_mask(any).dst_stage_mask(all).dst_access_mask(any)];
        let everything = vk::DependencyInfo::default().memory_barriers(&everything);
        let cleared = cleared.map(|id| resources(self.backend).get_image(id).expect("live").image);
        let recorded = self.backend.cmd_manager().with_guest(list, QueueKind::Graphics, |scope| {
            let mut work = scope.begin("a test", Arc::new(Nobody));
            work.barrier(BarrierSite::Enhanced, &everything);
            if let Some(image) = cleared {
                let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
                work.clear(image, range, vk::ClearColorValue { float32: [UNTOUCHED; 4] });
                work.barrier(BarrierSite::Enhanced, &everything);
            }
            Ok(())
        });
        recorded.expect("an open list");
    }

    /// The last step of a test: nothing may have been said.
    pub(super) fn end(self) {
        self.backend.wait_idle();
        self.backend.destroy_cmd_list(self.list);
        self.backend.destroy_fence(self.done);
        validation_is_silent(self.backend);
    }
}

/// What the output holds before a frame.
pub(super) const UNTOUCHED: f32 = 7.0;
/// What the title's pictures hold outside the render size.
const POISON: f32 = 900.0;

fn texel_bytes(format: DxgiFormat) -> u32 {
    match format {
        DxgiFormat::R8_UNORM => 1,
        DxgiFormat::R16_FLOAT => 2,
        DxgiFormat::R16G16_FLOAT | DxgiFormat::D32_FLOAT | DxgiFormat::R32_FLOAT => 4,
        DxgiFormat::R16G16B16A16_FLOAT => 8,
        DxgiFormat::R32G32B32A32_FLOAT => 16,
        other => panic!("no reader for {other:?}"),
    }
}

fn row(width: u32, format: DxgiFormat) -> u32 {
    (width * texel_bytes(format)).next_multiple_of(256)
}

fn footprint(offset: u64, format: DxgiFormat, [width, height]: [u32; 2]) -> PlacedSubresourceFootprint {
    PlacedSubresourceFootprint { offset, footprint: SubresourceFootprint { format, width, height, depth: 1, row_pitch: row(width, format) } }
}

/// One context and the title's pictures around it.
pub(super) struct Stage<'a> {
    card: &'a Card<'a>,
    create: UpscalerCreateDesc,
    pub(super) eval: UpscalerEvalDesc,
    handle: UpscalerHandle,
    up: BufferId,
    back: BufferId,
    /// The plan's own past: what the card's constants must be.
    past: RefCell<(History, plan::Constants)>,
    frames: Cell<u32>,
}

impl<'a> Stage<'a> {
    /// `whole` is the size of the title's output picture, which can be larger than the output.
    pub(super) fn new(card: &'a Card<'a>, render: [u32; 2], output: [u32; 2], whole: [u32; 2]) -> Self {
        Self::with_auto_exposure(card, render, output, whole, true)
    }

    pub(super) fn with_auto_exposure(card: &'a Card<'a>, render: [u32; 2], output: [u32; 2], whole: [u32; 2], auto_exposure: bool) -> Self {
        let backend = card.backend;
        let eval = UpscalerEvalDesc {
            color: image(backend, DxgiFormat::R16G16B16A16_FLOAT, render, STORAGE),
            depth: image(backend, DxgiFormat::D32_FLOAT, render, DEPTH),
            motion_vectors: image(backend, DxgiFormat::R16G16_FLOAT, render, STORAGE),
            output: image(backend, DxgiFormat::R16G16B16A16_FLOAT, whole, STORAGE),
            exposure: None,
            render_size: render,
            jitter: [0.0; 2],
            mv_scale: [1.0; 2],
            reset: false,
            sharpness: 0.0,
            pre_exposure: 1.0,
            reactive: None,
            transparency: None,
            frame_ms: 16.0,
            camera: UpscalerCamera { near: 0.1, far: 1000.0, fov: 1.0, metres: 1.0 },
        };
        let create = UpscalerCreateDesc {
            kind: UpscalerKind::Fsr,
            render_width: render[0],
            render_height: render[1],
            output_width: output[0],
            output_height: output[1],
            hdr: true,
            depth_inverted: true,
            auto_exposure,
            ..UpscalerCreateDesc::default()
        };
        let handle = backend.upscaler_create(CmdListHandle::from_parts(0x7_f5c1, 1), &create).expect("a context");
        let up = u64::from(row(render[0], DxgiFormat::R16G16B16A16_FLOAT)) * u64::from(render[1]) * 3;
        let largest = [0, 1].map(|i| render[i].max(whole[i]));
        let back = u64::from(row(largest[0], DxgiFormat::R16G16B16A16_FLOAT)) * u64::from(largest[1]);
        let up = backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, up, false, false).expect("a buffer");
        let back = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, back, false, false).expect("a buffer");
        Self { card, create, eval, handle, up, back, past: RefCell::default(), frames: Cell::new(0) }
    }

    fn context(&self) -> Arc<Fsr3Context> {
        self.card.backend.test_upscale().fsr_context(self.handle).expect("FSR's")
    }

    /// Lays a picture of the title's into the buffer, poison outside the shot, and records its copy.
    fn upload<const N: usize>(&self, list: CmdListHandle, to: ImageId, at: u32, shot: &Shot, texel: impl Fn(Option<usize>) -> [u8; N]) {
        let [width, height] = [self.create.render_width, self.create.render_height];
        let format = resources(self.card.backend).get_image(to).expect("live").desc.format;
        let pitch = row(width, format);
        let offset = u64::from(at) * u64::from(row(width, DxgiFormat::R16G16B16A16_FLOAT)) * u64::from(height);
        let mapped = self.card.backend.buffer_mapped_ptr(self.up).expect("mapped");
        // SAFETY: a third of the mapped buffer, and the card reads it only after the submission.
        let bytes = unsafe { std::slice::from_raw_parts_mut(mapped.add(offset as usize), (pitch * height) as usize) };
        for (y, line) in (0u32..).zip(bytes.chunks_exact_mut(pitch as usize)) {
            for (x, out) in (0u32..width).zip(line.as_chunks_mut::<N>().0) {
                let inside = x < shot.size[0] && y < shot.size[1];
                *out = texel(inside.then(|| (y * shot.size[0] + x) as usize));
            }
        }
        let from = TextureCopyLocation::PlacedFootprint { buffer: self.up, footprint: footprint(offset, format, [width, height]) };
        self.card.backend.cmd_copy_texture_region(list, &TextureCopyLocation::SubresourceIndex { image: to, subresource: 0 }, [0; 3], &from, None);
    }

    /// The title's pictures as its passes leave them, then FSR.
    pub(super) fn record(&self, list: CmdListHandle, shot: &Shot, change: impl FnOnce(&mut UpscalerEvalDesc)) {
        let mut eval = UpscalerEvalDesc { render_size: shot.size, jitter: shot.jitter, ..self.eval };
        change(&mut eval);
        self.card.barrier(list, Some(eval.output));
        let halves = |values: [f32; 4]| values.map(to_half);
        self.upload(list, eval.color, 0, shot, |i| {
            let [r, g, b] = i.map_or([POISON; 3], |i| shot.colour[i]);
            bytes_of::<4, 8>(halves([r, g, b, 1.0]))
        });
        let UpscalerCamera { near, far, .. } = eval.camera;
        let q = near / (far - near);
        self.upload(list, eval.depth, 1, shot, |i| i.map_or(1.0, |i| q * far / shot.metres[i] - q).to_le_bytes());
        self.upload(list, eval.motion_vectors, 2, shot, |i| {
            let back = i.map_or([POISON; 2], |i| shot.back[i]);
            bytes_of::<2, 4>([0, 1].map(|c| to_half(back[c] / self.eval.mv_scale[c])))
        });
        self.card.barrier(list, None);
        self.card.backend.upscaler_evaluate(list, self.handle, &eval).expect("a frame");
        self.card.barrier(list, None);
        let mut past = self.past.borrow_mut();
        let (next, frame) = past.0.next(&self.create, &eval).expect("a plan");
        *past = (next, frame.constants);
        self.frames.set(self.frames.get() + 1);
    }

    pub(super) fn upload_r32f(&self, to: ImageId, size: [u32; 2], values: &[f32]) {
        let pitch = row(size[0], DxgiFormat::R32_FLOAT);
        let mapped = self.card.backend.buffer_mapped_ptr(self.up).expect("mapped");
        // SAFETY: fits inside `self.up` and runs in its own submission before the next frame.
        let bytes = unsafe { std::slice::from_raw_parts_mut(mapped, (pitch * size[1]) as usize) };
        for (y, line) in (0..size[1]).zip(bytes.chunks_exact_mut(pitch as usize)) {
            for (x, out) in (0..size[0]).zip(line.as_chunks_mut::<4>().0) {
                *out = values[(y * size[0] + x) as usize].to_le_bytes();
            }
        }
        let from = TextureCopyLocation::PlacedFootprint { buffer: self.up, footprint: footprint(0, DxgiFormat::R32_FLOAT, size) };
        self.card.run(|list| {
            self.card.barrier(list, None);
            self.card.backend.cmd_copy_texture_region(list, &TextureCopyLocation::SubresourceIndex { image: to, subresource: 0 }, [0; 3], &from, None);
            self.card.barrier(list, None);
        });
    }

    pub(super) fn frame(&self, shot: &Shot, change: impl FnOnce(&mut UpscalerEvalDesc)) {
        self.card.run(|list| self.record(list, shot, change));
        self.constants_are_the_plans();
    }

    /// The constants the card has, against the plan's; T2 holds those against AMD's.
    pub(super) fn constants_are_the_plans(&self) {
        let buffer = self.context().pictures.ids().1;
        let size = size_of::<Constants>();
        self.card.run(|list| self.card.backend.cmd_copy_buffer_regions(list, self.back, buffer, &[CopyBufferRegion { src_offset: 0, dst_offset: 0, size: size as u64 }]));
        let mapped = self.card.backend.buffer_mapped_ptr(self.back).expect("mapped");
        // SAFETY: inside the mapped buffer, any bits are a `Constants`, and the card is done with it.
        let seen = unsafe { mapped.cast::<Constants>().read_unaligned() };
        assert_eq!(seen, self.past.borrow().1, "the constants of frame {}", self.frames.get());
    }

    /// Frame index of the last frame, by the plan.
    pub(super) fn frame_index(&self) -> f32 {
        self.past.borrow().1.frame_index
    }

    pub(super) fn output(&self) -> Picture4 {
        self.read_raw(self.eval.output).0
    }

    /// The output picture together with its raw tightly-packed texel bytes from the card.
    pub(super) fn output_with_bytes(&self) -> (Picture4, Vec<u8>) {
        self.read_raw(self.eval.output)
    }

    /// One of the context's own pictures.
    pub(super) fn own(&self, picture: Picture) -> Picture4 {
        let context = self.context();
        let (image, _) = context.pictures.whole(picture).expect("one of the context's");
        let id = context.pictures.ids().0.iter().copied().find(|&id| resources(self.card.backend).get_image(id).expect("live").image == image);
        self.read_raw(id.expect("of the context")).0
    }

    /// Of a pair, the one the last frame wrote, or read; from the count of frames alone.
    pub(super) fn written(&self, yes: bool) -> Of2 {
        if (self.frames.get() % 2 == 1) == yes { Of2::Two } else { Of2::One }
    }

    pub(super) fn exposure(&self) -> f32 {
        self.own(Picture::FrameInfo).texels[0][0]
    }

    fn read_raw(&self, id: ImageId) -> (Picture4, Vec<u8>) {
        let backend = self.card.backend;
        let desc = resources(backend).get_image(id).expect("live").desc;
        let (size, format) = ([desc.width as u32, desc.height], desc.format);
        let to = TextureCopyLocation::PlacedFootprint { buffer: self.back, footprint: footprint(0, format, size) };
        self.card.run(|list| {
            self.card.barrier(list, None);
            backend.cmd_copy_texture_region(list, &to, [0; 3], &TextureCopyLocation::SubresourceIndex { image: id, subresource: 0 }, None);
        });
        let pitch = row(size[0], format) as usize;
        let mapped = backend.buffer_mapped_ptr(self.back).expect("mapped");
        // SAFETY: inside the mapped buffer, and the card is done with it.
        let bytes = unsafe { std::slice::from_raw_parts(mapped, pitch * size[1] as usize) };
        let bytes_each = texel_bytes(format) as usize;
        let row_bytes = size[0] as usize * bytes_each;
        let raw: Vec<u8> = bytes.chunks_exact(pitch).flat_map(|line| &line[..row_bytes]).copied().collect();
        let texels = raw.chunks_exact(bytes_each).map(|texel| decoded(format, texel)).collect();
        (Picture4 { size, texels }, raw)
    }

    /// All of the title's and the context.
    pub(super) fn free(self) {
        let backend = self.card.backend;
        backend.upscaler_destroy(self.handle);
        let UpscalerEvalDesc { color, depth, motion_vectors, output, .. } = self.eval;
        [color, depth, motion_vectors, output].into_iter().for_each(|id| backend.destroy_image(id));
        [self.up, self.back].into_iter().for_each(|id| backend.destroy_buffer(id));
    }
}

fn decoded(format: DxgiFormat, texel: &[u8]) -> [f32; 4] {
    let mut out = [0.0; 4];
    match format {
        DxgiFormat::R8_UNORM => out[0] = f32::from(texel[0]) / 255.0,
        DxgiFormat::R32G32B32A32_FLOAT => out.iter_mut().zip(texel.as_chunks::<4>().0).for_each(|(o, &b)| *o = f32::from_le_bytes(b)),
        _ => out.iter_mut().zip(texel.as_chunks::<2>().0).for_each(|(o, &b)| *o = of_half(u16::from_le_bytes(b))),
    }
    out
}

fn bytes_of<const N: usize, const BYTES: usize>(halves: [u16; N]) -> [u8; BYTES] {
    std::array::from_fn(|i| halves[i / 2].to_le_bytes()[i % 2])
}

/// To the nearest half; the scenes stay below its largest.
fn to_half(value: f32) -> u16 {
    let (sign, size) = (((value.to_bits() >> 16) & 0x8000) as u16, value.abs());
    sign | if size.is_nan() {
        0x7e00
    } else if size.is_infinite() {
        0x7c00
    } else if size < 2f32.powi(-14) {
        (size * 2f32.powi(24)).round() as u16
    } else {
        (((size.to_bits() + 0x1000) >> 13) - (112 << 10)) as u16
    }
}
