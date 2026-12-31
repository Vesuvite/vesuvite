//! That a frame of each kind records, runs and leaves the validation layer silent, and that a refused one leaves nothing. What the pictures show is S5a's question, the rest of a context's life S5b's.

use std::mem::offset_of;

use vesuvite_gpu_abi::{
    AliasedResource, BarrierAccess, BarrierLayout, BarrierSync, BufferId, CopyBufferRegion, DxgiFormat, FrameGenCreateDesc, FrameGenEvalDesc, FrameGenHandle, HeapId, HostBackend, ImageId, LegacyBarrier, MemoryKind, MemoryPool,
    PlacedSubresourceFootprint, ResourceDesc, SubresourceFootprint, TextureBarrier, TextureCopyLocation, UpscalerCamera, UpscalerHandle, UpscalerKind,
};

use super::*;
use crate::VulkanBackend;
use crate::device_gate::require_device;
use crate::instance::WindowSurfaceDesc;
use plan::Constants;

mod picture_tests;

const WAIT_NS: u64 = 60_000_000_000;
const RENDER: [u32; 2] = [128, 64];
const OUTPUT: [u32; 2] = [256, 128];
const DEPTH: u32 = 0x2;
const STORAGE: u32 = 0x4;
/// Bytes of a row of the output, and where its copy begins behind the constants'.
const PITCH: u32 = OUTPUT[0] * 8;
const PICTURE_AT: u64 = 1024;

struct Nobody;

impl Guest for Nobody {
    fn never_ran(&self) {}
}

fn validation_is_silent(backend: &VulkanBackend) {
    let instance = &backend.test_device().instance;
    let said: Vec<_> = instance.take_debug_messages().into_iter().filter(|m| ["VUID-", "SYNC-HAZARD", "were lost"].iter().any(|bad| m.contains(bad))).collect();
    eprintln!("validation {}: {} messages, {}", if instance.validation_active() { "on" } else { "OFF" }, said.len(), backend.driver());
    assert!(said.is_empty(), "{said:#?}");
}

fn resources(backend: &VulkanBackend) -> &Arc<ResourceStore> {
    &backend.test_upscale().resources
}

fn image(backend: &VulkanBackend, format: DxgiFormat, [width, height]: [u32; 2], flags: u32) -> ImageId {
    let desc = ResourceDesc { dimension: 3, width: u64::from(width), height, depth_or_array_size: 1, mip_levels: 1, format, flags, ..ResourceDesc::default() };
    backend.create_image(MemoryPool::Textures, &desc, BarrierLayout::COMMON.0, &[], None).expect("a picture")
}

struct Scene<'a> {
    backend: &'a VulkanBackend,
    eval: UpscalerEvalDesc,
    back: BufferId,
}

impl<'a> Scene<'a> {
    fn new(backend: &'a VulkanBackend) -> Self {
        let eval = UpscalerEvalDesc {
            color: image(backend, DxgiFormat::R16G16B16A16_FLOAT, RENDER, STORAGE),
            depth: image(backend, DxgiFormat::D32_FLOAT, RENDER, DEPTH),
            motion_vectors: image(backend, DxgiFormat::R16G16_FLOAT, RENDER, STORAGE),
            output: image(backend, DxgiFormat::R16G16B16A16_FLOAT, OUTPUT, STORAGE),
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
        let desc = UpscalerCreateDesc {
            kind: UpscalerKind::Fsr,
            render_width: RENDER[0],
            render_height: RENDER[1],
            output_width: OUTPUT[0],
            output_height: OUTPUT[1],
            hdr: true,
            depth_inverted: true,
            auto_exposure,
            ..UpscalerCreateDesc::default()
        };
        self.backend.upscaler_create(CmdListHandle::from_parts(0x7_f5c0, 1), &desc).expect("a context")
    }

    /// Records with every picture written by a pass ahead, runs it, and gives the frame index the card had and the output's red.
    fn run(&self, list: CmdListHandle, handle: UpscalerHandle, eval: &UpscalerEvalDesc) -> (f32, Vec<f32>) {
        let (backend, mgr) = (self.backend, self.backend.cmd_manager());
        backend.open_cmd_list(list).expect("open");
        let entry = resources(backend).get_image(eval.color).expect("live");
        let everything = || {
            let (all, any) = (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
            vk::MemoryBarrier2::default().src_stage_mask(all).src_access_mask(any).dst_stage_mask(all).dst_access_mask(any)
        };
        let around = |color: Option<vk::Image>| {
            mgr.with_guest(list, QueueKind::Graphics, |scope| {
                let mut work = scope.begin("a test", Arc::new(Nobody));
                work.barrier(BarrierSite::Enhanced, &vk::DependencyInfo::default().memory_barriers(&[everything()]));
                if let Some(color) = color {
                    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
                    work.clear(color, range, vk::ClearColorValue { float32: [1.0; 4] });
                }
                Ok(())
            })
            .expect("an open list");
        };
        around(Some(entry.image));
        backend.upscaler_evaluate(list, handle, eval).expect("a frame");
        around(None);
        let constants = self.context_of(handle).pictures.ids().1;
        backend.cmd_copy_buffer_regions(list, self.back, constants, &[CopyBufferRegion { src_offset: 0, dst_offset: 0, size: size_of::<Constants>() as u64 }]);
        let footprint = SubresourceFootprint { format: DxgiFormat::R16G16B16A16_FLOAT, width: OUTPUT[0], height: OUTPUT[1], depth: 1, row_pitch: PITCH };
        let to = TextureCopyLocation::PlacedFootprint { buffer: self.back, footprint: PlacedSubresourceFootprint { offset: PICTURE_AT, footprint } };
        backend.cmd_copy_texture_region(list, &to, [0; 3], &TextureCopyLocation::SubresourceIndex { image: eval.output, subresource: 0 }, None);
        backend.close_cmd_list(list).expect("closed");
        let done = backend.create_fence(0).expect("a fence");
        backend.queue_submit(QueueKind::Graphics, &[list], &[], &[(done, 1)]).expect("submitted");
        assert!(backend.fence_wait_cpu(done, 1, WAIT_NS).expect("a wait"));
        backend.destroy_fence(done);
        let mapped = backend.buffer_mapped_ptr(self.back).expect("mapped");
        // SAFETY: both lie inside the mapped buffer, and the card is done with it.
        unsafe {
            let index = mapped.add(offset_of!(Constants, frame_index)).cast::<f32>().read();
            let halves = std::slice::from_raw_parts(mapped.add(PICTURE_AT as usize).cast::<u16>(), (OUTPUT[0] * OUTPUT[1] * 4) as usize);
            (index, halves.chunks_exact(4).map(|texel| of_half(texel[0])).collect())
        }
    }

    fn context_of(&self, handle: UpscalerHandle) -> Arc<Fsr3Context> {
        self.backend.test_upscale().fsr_context(handle).expect("FSR's")
    }

    fn free(self, more: &[ImageId]) {
        let UpscalerEvalDesc { color, depth, motion_vectors, output, .. } = self.eval;
        [color, depth, motion_vectors, output].iter().chain(more).for_each(|&id| self.backend.destroy_image(id));
        self.backend.destroy_buffer(self.back);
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

#[test]
fn a_frame_of_each_kind_runs_on_the_card() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let list = backend.create_cmd_list(QueueKind::Graphics, false).expect("a list");
    let mask = image(&backend, DxgiFormat::R8_UNORM, RENDER, STORAGE);
    let exposure = image(&backend, DxgiFormat::R32_FLOAT, [1, 1], STORAGE);
    let plain = scene.eval;
    let kinds = [
        ("plain, the first", plain, 0.0),
        ("sharpened", UpscalerEvalDesc { sharpness: 1.0, ..plain }, 1.0),
        ("a reset", UpscalerEvalDesc { reset: true, ..plain }, 0.0),
        ("smaller", UpscalerEvalDesc { render_size: [96, 48], ..plain }, 1.0),
        ("with masks and an exposure", UpscalerEvalDesc { reactive: Some(mask), transparency: Some(mask), exposure: Some(exposure), ..plain }, 2.0),
    ];
    for auto_exposure in [true, false] {
        let handle = scene.context(auto_exposure);
        let context = scene.context_of(handle);
        let (images, _) = context.pictures.ids();
        assert_eq!(images.len(), 21);
        for (what, eval, index) in kinds {
            let (seen, red) = scene.run(list, handle, &eval);
            let (least, most) = red.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            eprintln!("{what}, auto exposure {auto_exposure}: frame index {seen}, red {least} to {most}");
            assert_eq!(seen, index, "{what}");
            assert!(red.iter().all(|v| (0.9..1.1).contains(v)), "{what}: an even picture of 1 stays one, not {least} to {most}");
        }
        // The list keeps the context behind its handle, and the title's picture, and lets both go.
        let colour = Arc::downgrade(&resources(&backend).image_ref(plain.color).expect("live").0);
        assert_eq!(colour.strong_count(), 2, "the store's and the recording's");
        let weak = Arc::downgrade(&context);
        drop(context);
        backend.upscaler_destroy(handle);
        assert_eq!(weak.strong_count(), 1, "the recording's");
        backend.open_cmd_list(list).expect("open");
        assert_eq!((weak.strong_count(), colour.strong_count()), (0, 1));
        backend.close_cmd_list(list).expect("closed");
    }
    backend.wait_idle();
    backend.destroy_cmd_list(list);
    validation_is_silent(&backend);
    scene.free(&[mask, exposure]);
}

#[test]
fn a_refused_frame_leaves_the_list_as_it_was_and_the_next_is_a_reset() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let list = backend.create_cmd_list(QueueKind::Graphics, false).expect("a list");
    let handle = scene.context(true);
    let context = scene.context_of(handle);
    let whole = image(&backend, DxgiFormat::R32G32B32A32_UINT, OUTPUT, STORAGE);
    let small = image(&backend, DxgiFormat::R16G16B16A16_FLOAT, [64, 64], STORAGE);
    let plain = scene.eval;
    let wrong = [
        ("output", UpscalerEvalDesc { output: whole, ..plain }),
        ("colour", UpscalerEvalDesc { color: small, ..plain }),
        ("depth", UpscalerEvalDesc { depth: plain.color, ..plain }),
        ("motion vector scale", UpscalerEvalDesc { mv_scale: [f32::NAN, 1.0], ..plain }),
    ];
    assert_eq!(scene.run(list, handle, &plain).0, 0.0);
    for (what, eval) in wrong {
        assert_eq!(scene.run(list, handle, &plain).0, 1.0, "the frame behind a reset");
        backend.open_cmd_list(list).expect("open");
        let before = (Arc::strong_count(&context), crate::card_counts::of_this_thread());
        let refused = backend.upscaler_evaluate(list, handle, &eval);
        assert!(refused.as_ref().is_err_and(|e| e.to_string().contains(what)), "{refused:?}");
        assert_eq!((Arc::strong_count(&context), crate::card_counts::of_this_thread()), before, "{what}: nothing in the list");
        backend.close_cmd_list(list).expect("closed");
        assert_eq!(scene.run(list, handle, &plain).0, 0.0, "{what}: the next is a reset");
    }
    drop(context);
    backend.upscaler_destroy(handle);
    backend.wait_idle();
    backend.destroy_cmd_list(list);
    validation_is_silent(&backend);
    scene.free(&[whole, small]);
}

#[test]
fn fsr_is_offered_only_with_both_features_and_not_switched_off() {
    let caps = |extended, unformatted| DeviceCapabilities { storage_image_extended_formats: extended, storage_image_write_without_format: unformatted, ..DeviceCapabilities::default() };
    assert_eq!(missing(&caps(true, true), false), None);
    let why = |extended, unformatted, off| missing(&caps(extended, unformatted), off).expect("not offered");
    assert!(why(false, true, false).contains("ExtendedFormats") && why(true, false, false).contains("WriteWithoutFormat") && why(true, true, true).contains("VSV_UPSCALER"));
}

/// No picture of the store's.
const NO_PICTURE: ImageId = ImageId::from_parts(0x7_f5c1, 1);

#[test]
fn while_the_device_ends_no_call_looks_at_a_handle_or_a_picture() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let list = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    let handle = scene.context(true);
    // A look at the store or at a table answers with another error.
    let eval = UpscalerEvalDesc { output: NO_PICTURE, ..scene.eval };
    let generated = FrameGenHandle::from_parts(0x7_f5c2, 1);
    let frames = FrameGenEvalDesc { backbuffer: NO_PICTURE, ..crate::upscale::framegen_param_tests::call() };
    // Whoever ends the device takes this lock; it is given back alive.
    let ends = backend.test_device().device_alive.write();
    let answers = [
        ("evaluate", backend.upscaler_evaluate(list, handle, &eval)),
        ("create", backend.upscaler_create(list, &UpscalerCreateDesc::default()).map(drop)),
        ("create frame generation", backend.framegen_create(list, &FrameGenCreateDesc::default()).map(drop)),
        ("evaluate frame generation", backend.framegen_evaluate(list, generated, &frames)),
    ];
    backend.upscaler_destroy(handle);
    drop(ends);
    let looked: Vec<_> = answers.iter().filter(|(_, answer)| !matches!(answer, Err(BackendError::DeviceLost(_)))).collect();
    let left = backend.test_upscale().fsr_context(handle).is_some();
    assert!(looked.is_empty() && left, "looked: {looked:?}; the handle is left to the device's end: {left}");
    backend.close_cmd_list(list).expect("closed");
    assert_eq!(scene.run(list, handle, &scene.eval).0, 0.0, "the device lives on");
    backend.upscaler_destroy(handle);
    backend.wait_idle();
    backend.destroy_cmd_list(list);
    validation_is_silent(&backend);
    scene.free(&[]);
}

#[test]
fn the_device_does_not_end_between_a_context_and_its_handle() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let made = || backend.raw_handles_made().len();
    let before = made();
    let first = scene.context(true);
    let of_one = made() - before;
    assert!(of_one > 21, "its pictures, their views and its buffer");
    let (through, ended) = std::sync::mpsc::channel();
    // The gate: no handle is given out while the test has the table.
    let table = backend.test_upscale().upscalers.lock().expect("whole");
    let (early, second) = std::thread::scope(|threads| {
        let maker = threads.spawn(|| scene.context(true));
        let late = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while made() < before + 2 * of_one && std::time::Instant::now() < late {
            std::thread::yield_now();
        }
        threads.spawn(|| {
            drop(backend.test_device().device_alive.write());
            through.send(()).expect("the test listens");
        });
        let early = ended.recv_timeout(std::time::Duration::from_secs(2)).is_ok();
        drop(table);
        (early, maker.join().expect("a context"))
    });
    assert!(!early, "the device ended with a context that nobody had a handle of");
    ended.recv().expect("it ends behind the handle");
    [first, second].into_iter().for_each(|handle| backend.upscaler_destroy(handle));
    validation_is_silent(&backend);
    scene.free(&[]);
}

/// A picture in memory it may share, which holds nothing and is in no layout before its first use.
fn placed(backend: &VulkanBackend, format: DxgiFormat, [width, height]: [u32; 2], flags: u32) -> (HeapId, ImageId) {
    let desc = ResourceDesc { dimension: 3, width: u64::from(width), height, depth_or_array_size: 1, mip_levels: 1, format, flags, ..ResourceDesc::default() };
    let (size, _) = backend.resource_allocation_info(&desc);
    let heap = backend.create_heap(MemoryKind::Card, MemoryPool::Textures, size.max(1 << 16), true).expect("a heap");
    (heap, backend.create_placed_image(heap, 0, &desc, BarrierLayout::UNDEFINED.0, &[], None).expect("a placed picture"))
}

#[test]
fn a_frame_takes_the_first_use_of_the_pictures_that_await_it() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let handle = scene.context(true);
    let made = [
        placed(&backend, DxgiFormat::R16G16B16A16_FLOAT, OUTPUT, STORAGE),
        placed(&backend, DxgiFormat::D32_FLOAT, RENDER, DEPTH),
        placed(&backend, DxgiFormat::R8_UNORM, RENDER, STORAGE),
    ];
    let [output, depth, mask] = made.map(|(_, image)| image);
    // One picture under two names is taken once.
    let eval = UpscalerEvalDesc { output, depth, reactive: Some(mask), transparency: Some(mask), ..scene.eval };
    let record = || {
        let list = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
        backend.upscaler_evaluate(list, handle, &eval).expect("a frame");
        backend.close_cmd_list(list).expect("closed");
        list
    };
    let submit = |lists: &[CmdListHandle]| backend.queue_submit(QueueKind::Graphics, lists, &[], &[]);

    let (dropped, relied) = (record(), record());
    assert!(submit(&[relied]).is_err(), "it relies on the transition of a list that no queue took");
    backend.discard_cmd_list(dropped);
    assert!(submit(&[relied]).is_err(), "that transition never comes");
    let (first, second) = (record(), record());
    assert!(submit(&[second]).is_err(), "the first use went back, and the first list has it");
    submit(&[first, second]).expect("in their order");
    for image in [output, depth, mask] {
        let (image_use, tie) = resources(&backend).image_ref(image).expect("live").take_use();
        assert!(!image_use.first && tie.is_none(), "taken, and sent");
    }
    let list = backend.create_cmd_list(QueueKind::Graphics, false).expect("a list");
    scene.run(list, handle, &eval);

    backend.wait_idle();
    [dropped, relied, first, second, list].into_iter().for_each(|list| backend.destroy_cmd_list(list));
    backend.upscaler_destroy(handle);
    validation_is_silent(&backend);
    for (heap, image) in made {
        backend.destroy_image(image);
        backend.destroy_heap(heap);
    }
    scene.free(&[]);
}

#[test]
fn an_output_that_the_same_pass_reads_is_refused_with_both_names() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let list = backend.create_cmd_list(QueueKind::Graphics, false).expect("a list");
    let both = image(&backend, DxgiFormat::R16G16B16A16_FLOAT, OUTPUT, STORAGE);
    let plain = UpscalerEvalDesc { output: both, ..scene.eval };
    let (colour, exposure) = (UpscalerEvalDesc { color: both, ..plain }, UpscalerEvalDesc { exposure: Some(both), ..plain });
    let sharp = |eval| UpscalerEvalDesc { sharpness: 1.0, ..eval };
    let [automatic, given] = [true, false].map(|auto_exposure| scene.context(auto_exposure));
    for (handle, eval, what) in [(automatic, colour, "colour"), (given, exposure, "exposure"), (given, sharp(exposure), "exposure")] {
        backend.open_cmd_list(list).expect("open");
        let context = scene.context_of(handle);
        let before = (Arc::strong_count(&context), crate::card_counts::of_this_thread());
        let refused = backend.upscaler_evaluate(list, handle, &eval);
        assert!(refused.as_ref().is_err_and(|e| e.to_string().contains(&format!("the output and the {what} are one picture"))), "{refused:?}");
        assert_eq!((Arc::strong_count(&context), crate::card_counts::of_this_thread()), before, "{what}: nothing in the list");
        backend.close_cmd_list(list).expect("closed");
    }
    // Not read by the pass that writes, or not looked at at all.
    let earlier = UpscalerEvalDesc { reactive: Some(both), ..plain };
    for eval in [sharp(colour), exposure, earlier] {
        scene.run(list, automatic, &eval);
    }
    [automatic, given].into_iter().for_each(|handle| backend.upscaler_destroy(handle));
    backend.wait_idle();
    backend.destroy_cmd_list(list);
    validation_is_silent(&backend);
    scene.free(&[both]);
}

fn image_desc(format: DxgiFormat, [width, height]: [u32; 2], flags: u32) -> ResourceDesc {
    ResourceDesc { dimension: 3, width: u64::from(width), height, depth_or_array_size: 1, mip_levels: 1, format, flags, ..ResourceDesc::default() }
}

fn placed_at(backend: &VulkanBackend, heap: HeapId, offset: u64, desc: &ResourceDesc, layout: BarrierLayout) -> ImageId {
    backend.create_placed_image(heap, offset, desc, layout.0, &[], None).expect("a placed picture")
}

#[test]
fn placed_pictures_overlapping_in_one_heap_are_refused_in_the_same_pass_or_first_use() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let list = backend.create_cmd_list(QueueKind::Graphics, false).expect("a list");
    let [automatic, given] = [true, false].map(|auto_exposure| scene.context(auto_exposure));

    let color_desc = image_desc(DxgiFormat::R16G16B16A16_FLOAT, OUTPUT, STORAGE);
    let out_desc = image_desc(DxgiFormat::R16G16B16A16_FLOAT, OUTPUT, STORAGE);
    let mask_desc = image_desc(DxgiFormat::R8_UNORM, RENDER, STORAGE);
    let exp_desc = image_desc(DxgiFormat::R32_FLOAT, [1, 1], STORAGE);
    let c_req = resources(&backend).alias_requirements(&color_desc, &[]).expect("colour requirements");
    let o_req = resources(&backend).alias_requirements(&out_desc, &[]).expect("output requirements");
    let o_align = o_req.alignment.max(1);
    let neighbour_at = c_req.size.div_ceil(o_align) * o_align;
    let tail_at = ((c_req.size - 1) / o_align) * o_align;
    eprintln!("llvmpipe placed reqs: colour size={} align={}, output size={} align={}, tail_at={}, neighbour_at={}", c_req.size, c_req.alignment, o_req.size, o_req.alignment, tail_at, neighbour_at);
    assert!(tail_at > 0 && tail_at < c_req.size, "tail overlap must sit at a non-zero offset inside colour");

    let heap = backend.create_heap(MemoryKind::Card, MemoryPool::Textures, neighbour_at + o_req.size, true).expect("a heap");
    let colour = placed_at(&backend, heap, 0, &color_desc, BarrierLayout::COMMON);
    let same_out = placed_at(&backend, heap, 0, &out_desc, BarrierLayout::COMMON);
    let tail_out = placed_at(&backend, heap, tail_at, &out_desc, BarrierLayout::COMMON);
    let neighbour_out = placed_at(&backend, heap, neighbour_at, &out_desc, BarrierLayout::COMMON);
    let neighbour_uninit = placed_at(&backend, heap, neighbour_at, &out_desc, BarrierLayout::UNDEFINED);
    let uninit_out = placed_at(&backend, heap, 0, &out_desc, BarrierLayout::UNDEFINED);
    let uninit_mask = placed_at(&backend, heap, 0, &mask_desc, BarrierLayout::UNDEFINED);
    let same_exp = placed_at(&backend, heap, 0, &exp_desc, BarrierLayout::COMMON);

    let assert_refused = |handle, eval: &UpscalerEvalDesc, names: &[&str], label: &str| {
        backend.open_cmd_list(list).expect("open");
        let context = scene.context_of(handle);
        let before = (Arc::strong_count(&context), crate::card_counts::of_this_thread());
        let res = backend.upscaler_evaluate(list, handle, eval);
        let err = res.expect_err(label).to_string();
        for &name in names {
            assert!(err.contains(name), "{label}: expected {name:?} in {err:?}");
        }
        assert_eq!((Arc::strong_count(&context), crate::card_counts::of_this_thread()), before, "{label}: nothing in the list");
        backend.close_cmd_list(list).expect("closed");
    };

    let sharp = |eval| UpscalerEvalDesc { sharpness: 1.0, ..eval };
    let overlap_same = UpscalerEvalDesc { color: colour, output: same_out, ..scene.eval };
    let overlap_tail = UpscalerEvalDesc { color: colour, output: tail_out, ..scene.eval };
    let neighbour = UpscalerEvalDesc { color: colour, output: neighbour_out, ..scene.eval };
    let neighbour_first = UpscalerEvalDesc { color: colour, output: neighbour_uninit, ..scene.eval };
    let uninit_overlap_out = UpscalerEvalDesc { color: colour, output: uninit_out, ..scene.eval };
    let uninit_overlap_in = UpscalerEvalDesc { color: colour, reactive: Some(uninit_mask), ..scene.eval };
    let exp_overlap = UpscalerEvalDesc { output: same_out, exposure: Some(same_exp), ..scene.eval };

    // Same-pass overlap is refused without sharpening; the next accepted frame is a reset.
    assert_eq!(scene.run(list, automatic, &neighbour).0, 0.0);
    assert_eq!(scene.run(list, automatic, &neighbour).0, 1.0);
    assert_refused(automatic, &overlap_same, &["output", "colour"], "same-offset overlap without sharpening");
    assert_eq!(scene.run(list, automatic, &neighbour).0, 0.0, "the frame behind a refusal is a reset");
    assert_refused(automatic, &overlap_tail, &["output", "colour"], "tail overlap without sharpening");
    assert_refused(given, &exp_overlap, &["output", "exposure"], "exposure overlap without sharpening");
    assert_refused(given, &sharp(exp_overlap), &["output", "exposure"], "exposure overlap with sharpening");

    // First-use transition overlapping a read input is refused even with sharpening on.
    assert_refused(automatic, &sharp(uninit_overlap_out), &["output", "colour"], "uninit output overlapping colour with sharpening");
    assert_refused(automatic, &uninit_overlap_in, &["reactive mask", "colour"], "uninit reactive mask overlapping colour");
    assert_refused(automatic, &sharp(uninit_overlap_in), &["reactive mask", "colour"], "uninit reactive mask overlapping colour with sharpening");

    // Accepted cases: same overlapping pictures with sharpening (no first-use), neighbours with or without sharpening/first-use.
    for (label, eval) in [
        ("same-offset with sharpening", sharp(overlap_same)),
        ("tail overlap with sharpening", sharp(overlap_tail)),
        ("neighbours without sharpening", neighbour),
        ("neighbours with sharpening", sharp(neighbour)),
        ("neighbour awaiting first use", neighbour_first),
    ] {
        let (_, red) = scene.run(list, automatic, &eval);
        assert!(red.iter().all(|v| (0.9..1.1).contains(v)), "{label}: expected ~1.0");
    }

    [automatic, given].into_iter().for_each(|handle| backend.upscaler_destroy(handle));
    backend.wait_idle();
    backend.destroy_cmd_list(list);
    validation_is_silent(&backend);
    for id in [colour, same_out, tail_out, neighbour_out, neighbour_uninit, uninit_out, uninit_mask, same_exp] {
        backend.destroy_image(id);
    }
    backend.destroy_heap(heap);
    scene.free(&[]);
}

#[test]
fn destroying_a_placed_picture_leaves_its_heap_usable() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let list = backend.create_cmd_list(QueueKind::Graphics, false).expect("a list");
    let handle = scene.context(true);
    let desc = image_desc(DxgiFormat::R16G16B16A16_FLOAT, OUTPUT, STORAGE);
    let req = resources(&backend).alias_requirements(&desc, &[]).expect("requirements");
    let heap = backend.create_heap(MemoryKind::Card, MemoryPool::Textures, req.size.max(1 << 16), true).expect("a heap");
    let first = placed_at(&backend, heap, 0, &desc, BarrierLayout::COMMON);
    assert!(resources(&backend).get_image(first).expect("live").alloc.is_none());
    backend.destroy_image(first);

    let second = placed_at(&backend, heap, 0, &desc, BarrierLayout::COMMON);
    let (_, red) = scene.run(list, handle, &UpscalerEvalDesc { output: second, ..scene.eval });
    assert!(red.iter().all(|v| (0.9..1.1).contains(v)), "reused heap image rendered cleanly");

    backend.upscaler_destroy(handle);
    backend.wait_idle();
    backend.destroy_cmd_list(list);
    validation_is_silent(&backend);
    backend.destroy_image(second);
    backend.destroy_heap(heap);
    scene.free(&[]);
}

#[test]
fn two_placed_pictures_touching_by_one_byte_overlap_and_neighbours_do_not() {
    use ash::vk::Handle as _;
    let mem = vk::DeviceMemory::from_raw(0x10);
    let other = vk::DeviceMemory::from_raw(0x20);
    let entry = crate::resource::VkImageEntry {
        image: vk::Image::null(),
        alloc: None,
        desc: image_desc(DxgiFormat::R16G16B16A16_FLOAT, OUTPUT, STORAGE),
        vk_format: vk::Format::R16G16B16A16_SFLOAT,
        aspect: vk::ImageAspectFlags::COLOR,
        usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
        mip_levels: 1,
        array_layers: 1,
        swapchain_owned: false,
        can_clear: false,
    };
    let make = |m, offset, size, layout| crate::resource::ImageRef::test_placed(entry, layout, m, offset, size);
    let create = UpscalerCreateDesc {
        kind: UpscalerKind::Fsr,
        render_width: RENDER[0],
        render_height: RENDER[1],
        output_width: OUTPUT[0],
        output_height: OUTPUT[1],
        hdr: true,
        depth_inverted: true,
        auto_exposure: true,
        ..UpscalerCreateDesc::default()
    };
    let eval = |sharpness| UpscalerEvalDesc {
        color: NO_PICTURE,
        depth: NO_PICTURE,
        motion_vectors: NO_PICTURE,
        output: NO_PICTURE,
        exposure: None,
        render_size: RENDER,
        jitter: [0.0; 2],
        mv_scale: [1.0; 2],
        reset: false,
        sharpness,
        pre_exposure: 1.0,
        reactive: None,
        transparency: None,
        frame_ms: 16.0,
        camera: UpscalerCamera { near: 0.1, far: 1000.0, fov: 1.0, metres: 1.0 },
    };
    let (_, plain) = History::default().next(&create, &eval(0.0)).expect("plain");
    let (_, sharp) = History::default().next(&create, &eval(1.0)).expect("sharp");
    let pair = |a: crate::resource::ImageRef, b: crate::resource::ImageRef| {
        vec![
            Given { picture: Picture::TitleColor, what: "colour", image: a, used: Use::Fetched, least: RENDER },
            Given { picture: Picture::TitleOutput, what: "output", image: b, used: Use::Written, least: OUTPUT },
        ]
    };

    // Touch by 1 byte ([0, 100) vs [99, 199), both orders): refused without sharpening, accepted with sharpening.
    for (c_off, o_off) in [(0, 99), (99, 0)] {
        let given = pair(make(mem, c_off, 100, BarrierLayout::COMMON.0), make(mem, o_off, 100, BarrierLayout::COMMON.0));
        let err = check_memory_overlaps(&plain, &given, |i| given[i].image.awaits_first_use(), |_, _| {}).expect_err("1-byte overlap").to_string();
        assert!(err.contains("output") && err.contains("colour"), "{err}");
        check_memory_overlaps(&sharp, &given, |i| given[i].image.awaits_first_use(), |_, _| {}).expect("1-byte overlap across passes with sharpening");
    }
    // Exact neighbours ([0, 100) vs [100, 200), both orders) and different allocations: accepted without sharpening.
    for (cm, c_off, om, o_off) in [(mem, 0, mem, 100), (mem, 100, mem, 0), (mem, 0, other, 0)] {
        let given = pair(make(cm, c_off, 100, BarrierLayout::COMMON.0), make(om, o_off, 100, BarrierLayout::COMMON.0));
        check_memory_overlaps(&plain, &given, |i| given[i].image.awaits_first_use(), |_, _| {}).expect("disjoint");
    }
    // Overflow-safe check near u64::MAX.
    let near_max = pair(make(mem, u64::MAX - 10, 10, BarrierLayout::COMMON.0), make(mem, u64::MAX - 1, 10, BarrierLayout::COMMON.0));
    assert!(check_memory_overlaps(&plain, &near_max, |_| false, |_, _| {}).is_err());

    // `claim_first_uses` publishes nothing on error, deduplicates duplicates, and orders locks without deadlocking.
    let a = make(mem, 0, 100, BarrierLayout::UNDEFINED.0);
    let b = make(other, 0, 100, BarrierLayout::UNDEFINED.0);
    assert!(claim_first_uses(&[a.clone(), b.clone()], |awaited| {
        assert_eq!(awaited, &[true, true]);
        Err::<(), _>("refused")
    })
    .is_err());
    assert!(a.awaits_first_use() && b.awaits_first_use(), "refused check publishes no claims");
    let claimed = claim_first_uses(&[a.clone(), a.clone(), b.clone()], |awaited| {
        assert_eq!(awaited, &[true, true, true]);
        Ok::<(), ()>(())
    })
    .expect("claimed");
    assert_eq!(claimed.len(), 2, "distinct images claimed once");
    assert!(!a.awaits_first_use() && !b.awaits_first_use());
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|threads| {
        let (a_ref, b_ref, start_ref) = (&a, &b, &start);
        threads.spawn(move || {
            start_ref.wait();
            for _ in 0..64 {
                claim_first_uses(&[a_ref.clone(), b_ref.clone()], |_| Ok::<(), ()>(())).expect("ab");
            }
        });
        start.wait();
        for _ in 0..64 {
            claim_first_uses(&[b.clone(), a.clone()], |_| Ok::<(), ()>(())).expect("ba");
        }
    });
}

#[test]
fn a_swapchain_picture_has_unknown_backing_and_is_counted_not_refused() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let list = backend.create_cmd_list(QueueKind::Graphics, false).expect("a list");
    let handle = scene.context(true);
    let backing = image(&backend, DxgiFormat::R16G16B16A16_FLOAT, OUTPUT, STORAGE);
    // Run once so `backing` is already in GENERAL before wrapping its handle as swapchain-owned.
    scene.run(list, handle, &UpscalerEvalDesc { output: backing, ..scene.eval });
    let entry = resources(&backend).get_image(backing).expect("live");
    let swap = resources(&backend).register_swapchain_image(entry.image, entry.desc, entry.vk_format, entry.usage);
    assert_eq!(resources(&backend).image_ref(swap).expect("live").backing(), Err(UnknownBacking::Swapchain));

    let before = UNKNOWN_BACKING.get();
    for step in 1..=2 {
        let (_, red) = scene.run(list, handle, &UpscalerEvalDesc { output: swap, ..scene.eval });
        assert!(red.iter().all(|v| (0.9..1.1).contains(v)), "swapchain output step {step}");
        assert_eq!(UNKNOWN_BACKING.get(), before + step, "counted once per frame on step {step}");
    }
    // The exact same swapchain picture as colour and output in one pass is still refused via identity.
    backend.open_cmd_list(list).expect("open");
    let same = backend.upscaler_evaluate(list, handle, &UpscalerEvalDesc { color: swap, output: swap, ..scene.eval });
    assert!(same.as_ref().is_err_and(|e| e.to_string().contains("the output and the colour are one picture")), "{same:?}");
    backend.close_cmd_list(list).expect("closed");

    backend.upscaler_destroy(handle);
    backend.wait_idle();
    backend.destroy_cmd_list(list);
    resources(&backend).unregister_swapchain_image(swap);
    backend.destroy_image(backing);
    validation_is_silent(&backend);
    scene.free(&[]);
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

fn is_parked(tid: i32) -> bool {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string(format!("/proc/self/task/{tid}/stat"))
            .ok()
            .and_then(|s| s.rsplit_once(')').and_then(|(_, rest)| rest.trim_start().as_bytes().first().copied()))
            .is_some_and(|state| matches!(state, b'S' | b'D'))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = tid;
        true
    }
}

fn wait_until(deadline: std::time::Instant, what: &str, mut cond: impl FnMut() -> bool) {
    while std::time::Instant::now() < deadline {
        if cond() {
            return;
        }
        std::thread::yield_now();
    }
    panic!("{what} did not settle in time");
}

#[test]
fn concurrent_rearm_before_claim_never_revokes_another_lists_dependency() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let handle = scene.context(true);

    let color_desc = image_desc(DxgiFormat::R16G16B16A16_FLOAT, OUTPUT, STORAGE);
    let out_desc = image_desc(DxgiFormat::R16G16B16A16_FLOAT, OUTPUT, STORAGE);
    let depth_desc = image_desc(DxgiFormat::D32_FLOAT, RENDER, DEPTH);
    let c_req = resources(&backend).alias_requirements(&color_desc, &[]).expect("colour req");
    let o_req = resources(&backend).alias_requirements(&out_desc, &[]).expect("output req");
    let d_req = resources(&backend).alias_requirements(&depth_desc, &[]).expect("depth req");
    let o_align = o_req.alignment.max(1);
    let neighbour_at = c_req.size.div_ceil(o_align) * o_align;

    let heap_a = backend.create_heap(MemoryKind::Card, MemoryPool::Textures, neighbour_at + o_req.size, true).expect("heap a");
    let heap_b = backend.create_heap(MemoryKind::Card, MemoryPool::Textures, d_req.size.max(1 << 16), true).expect("heap b");
    let heap_c = backend.create_heap(MemoryKind::Card, MemoryPool::Textures, d_req.size.max(1 << 16), true).expect("heap c");
    let colour = placed_at(&backend, heap_a, 0, &color_desc, BarrierLayout::COMMON);
    let overlap_out = placed_at(&backend, heap_a, 0, &out_desc, BarrierLayout::COMMON);
    let neighbour_out = placed_at(&backend, heap_a, neighbour_at, &out_desc, BarrierLayout::COMMON);
    let depth_a = placed_at(&backend, heap_b, 0, &depth_desc, BarrierLayout::UNDEFINED);
    let depth_b = placed_at(&backend, heap_c, 0, &depth_desc, BarrierLayout::UNDEFINED);
    let mv_a = image(&backend, DxgiFormat::R16G16_FLOAT, RENDER, STORAGE);
    let mv_b = image(&backend, DxgiFormat::R16G16_FLOAT, RENDER, STORAGE);

    // Flush init barriers ahead of the race so COMMON pictures are already in GENERAL.
    let flush = backend.create_cmd_list(QueueKind::Graphics, true).expect("flush");
    backend.close_cmd_list(flush).expect("closed");
    let flush_done = backend.create_fence(0).expect("fence");
    backend.queue_submit(QueueKind::Graphics, &[flush], &[], &[(flush_done, 1)]).expect("flush submit");
    assert!(backend.fence_wait_cpu(flush_done, 1, WAIT_NS).expect("waited"));
    backend.destroy_cmd_list(flush);
    backend.destroy_fence(flush_done);

    let backend_ref = &backend;
    let run_race = |out_id: ImageId, depth_id: ImageId, mv_id: ImageId, expect_refused: bool, label: &str| {
        let fsr_list = backend_ref.create_cmd_list(QueueKind::Graphics, true).expect("fsr list");
        let rearm_list = backend_ref.create_cmd_list(QueueKind::Graphics, true).expect("rearm list");
        let other_list = backend_ref.create_cmd_list(QueueKind::Graphics, true).expect("other list");
        let out_ref = resources(backend_ref).image_ref(out_id).expect("live output");
        let mv_ref = resources(backend_ref).image_ref(mv_id).expect("live mv");
        assert!(!mv_ref.has_views() && !out_ref.has_views(), "{label}: fresh views required for gate");
        let eval = UpscalerEvalDesc { color: colour, depth: depth_id, motion_vectors: mv_id, output: out_id, sharpness: 1.0, ..scene.eval };
        let depth_barrier = TextureBarrier {
            sync: [BarrierSync::ALL_SHADING.0, BarrierSync::COMPUTE_SHADING.0],
            access: [BarrierAccess::SHADER_RESOURCE.0, BarrierAccess::SHADER_RESOURCE.0],
            layout: [BarrierLayout::SHADER_RESOURCE.0, BarrierLayout::SHADER_RESOURCE.0],
            image: depth_id,
            sub: [0, 1, 0, 1, 0, 1],
            discard: false,
        };
        let other_done = AtomicBool::new(false);
        let (fsr_res, other_finished_early) = std::thread::scope(|threads| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
            let gate1 = out_ref.hold_views();
            let (rec_tx, rec_rx) = std::sync::mpsc::channel();
            let eval_ref = &eval;
            let recorder = threads.spawn(move || {
                rec_tx.send(current_tid()).expect("tid");
                backend_ref.upscaler_evaluate(fsr_list, handle, eval_ref)
            });
            let rec_tid = rec_rx.recv().expect("rec tid");
            // Wait until FSR passed the first look and cached `mv`'s view, then parked on `output`'s view cache.
            wait_until(deadline, "mv view created", || mv_ref.has_views());
            wait_until(deadline, "recorder parked on output views", || is_parked(rec_tid));

            // Rearm `output` between the first look and the claim, then park FSR on `output`'s first-use lock.
            backend_ref.cmd_legacy_barriers(rearm_list, &[LegacyBarrier::Aliasing { before: None, after: Some(AliasedResource::Image(out_id)) }]);
            assert!(out_ref.awaits_first_use(), "{label}: output must be rearmed");
            let gate2 = out_ref.hold_first_use();
            drop(gate1);
            wait_until(deadline, "output view created", || out_ref.has_views());
            wait_until(deadline, "recorder parked on output first_use", || is_parked(rec_tid));

            // Another list records a barrier on `depth` concurrently while FSR is at its claim step.
            let (other_tx, other_rx) = std::sync::mpsc::channel();
            let other_done_ref = &other_done;
            let other = threads.spawn(move || {
                other_tx.send(current_tid()).expect("tid");
                backend_ref.cmd_barrier(other_list, &[], &[depth_barrier], &[]);
                other_done_ref.store(true, Ordering::Release);
            });
            let other_tid = other_rx.recv().expect("other tid");
            wait_until(deadline, "other list recorded or parked on depth", || other_done.load(Ordering::Acquire) || is_parked(other_tid));
            let early = other_done.load(Ordering::Acquire);

            drop(gate2);
            let res = recorder.join().expect("recorder join");
            other.join().expect("other join");
            (res, early)
        });

        backend_ref.close_cmd_list(other_list).expect("close other");
        backend_ref.close_cmd_list(fsr_list).expect("close fsr");
        backend_ref.close_cmd_list(rearm_list).expect("close rearm");
        assert_eq!(backend_ref.cmd_manager().cmd_fault(other_list), None, "{label}: other list must not fault with MissingImage");

        let done = backend_ref.create_fence(0).expect("done fence");
        if expect_refused {
            let err = fsr_res.expect_err("rearmed overlapping output must be refused").to_string();
            assert!(err.contains("output") && err.contains("colour"), "{label}: {err}");
            backend_ref.queue_submit(QueueKind::Graphics, &[other_list], &[], &[(done, 1)]).expect("other list submits without error");
        } else {
            fsr_res.expect("rearmed non-overlapping neighbour must record");
            let order = if other_finished_early { [other_list, fsr_list] } else { [fsr_list, other_list] };
            // FSR's claim came behind the rearm, so its list may not go ahead of it.
            backend_ref.queue_submit(QueueKind::Graphics, &order, &[], &[(done, 1)]).expect_err("without the rearm's list");
            let order = [rearm_list, order[0], order[1]];
            backend_ref.queue_submit(QueueKind::Graphics, &order, &[], &[(done, 1)]).expect("recorded fsr and other list submit behind the rearm");
        }
        assert!(backend_ref.fence_wait_cpu(done, 1, WAIT_NS).expect("waited"));
        backend_ref.destroy_fence(done);
        [fsr_list, rearm_list, other_list].into_iter().for_each(|l| backend_ref.destroy_cmd_list(l));
    };

    run_race(overlap_out, depth_a, mv_a, true, "rearmed overlapping output");
    run_race(neighbour_out, depth_b, mv_b, false, "rearmed non-overlapping neighbour");

    backend.upscaler_destroy(handle);
    backend.wait_idle();
    validation_is_silent(&backend);
    for id in [colour, overlap_out, neighbour_out, depth_a, depth_b, mv_a, mv_b] {
        backend.destroy_image(id);
    }
    for h in [heap_a, heap_b, heap_c] {
        backend.destroy_heap(h);
    }
    scene.free(&[]);
}
