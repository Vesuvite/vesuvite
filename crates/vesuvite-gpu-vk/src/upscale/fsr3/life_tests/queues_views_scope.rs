//! Queue checks (T17), view validation including linear-filter refusal (T18), and recording-scope concurrency (T19).

use std::sync::atomic::AtomicUsize;

use vesuvite_gpu_abi::SampleDesc;

use super::super::views::{Offers, wrong_with};
use super::*;

/// T17: compute list refused at recording; graphics list with FSR refused on compute queue with nothing reaching the card and next dispatch reset; plain graphics list passes.
#[test]
fn t17_queue_mismatch_refuses_recording_and_submission_and_resets_next() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let handle = scene.context(true);
    let ctx = scene.context_of(handle);
    let gfx = backend.create_cmd_list(QueueKind::Graphics, false).expect("gfx");
    let compute = backend.create_cmd_list(QueueKind::Compute, true).expect("compute");
    let plain = scene.eval;

    assert_eq!(scene.run(gfx, handle, &plain).0, 0.0);
    assert_eq!(scene.run(gfx, handle, &plain).0, 1.0);

    // Compute queue list refused at recording, untouched, and next dispatch resets.
    let before = (Arc::strong_count(&ctx), crate::card_counts::of_this_thread());
    let refused = backend.upscaler_evaluate(compute, handle, &plain);
    assert!(refused.as_ref().is_err_and(|e| e.to_string().contains("Graphics") && e.to_string().contains("Compute")), "{refused:?}");
    assert_eq!((Arc::strong_count(&ctx), crate::card_counts::of_this_thread()), before, "compute list untouched");
    assert_eq!(scene.run(gfx, handle, &plain).0, 0.0, "refused compute-list recording resets next dispatch");
    assert_eq!(scene.run(gfx, handle, &plain).0, 1.0);

    // Wipe output and readback, record FSR on graphics list, and attempt to submit it to the compute queue.
    backend.open_cmd_list(gfx).expect("open");
    clear_color(&backend, gfx, plain.output, [0.0; 4]);
    rt_to_copy_source(&backend, gfx, plain.output);
    copy_output_to(&backend, gfx, plain.output, scene.back);
    backend.close_cmd_list(gfx).expect("closed");
    submit_and_wait(&backend, gfx);
    assert!(read_back(&backend, scene.back).1.iter().all(|&v| v == 0.0));

    backend.open_cmd_list(gfx).expect("open");
    clear_color(&backend, gfx, plain.color, [1.0; 4]);
    backend.upscaler_evaluate(gfx, handle, &plain).expect("recorded on graphics");
    uav_to_copy_source(&backend, gfx, plain.output);
    copy_output_to(&backend, gfx, plain.output, scene.back);
    backend.close_cmd_list(gfx).expect("closed");

    let done = backend.create_fence(0).expect("a fence");
    let refused_submit = backend.queue_submit(QueueKind::Compute, &[gfx], &[], &[(done, 1)]);
    assert!(refused_submit.as_ref().is_err_and(|e| e.to_string().contains("Graphics") && e.to_string().contains("Compute")), "{refused_submit:?}");
    backend.wait_idle();
    assert_eq!(backend.fence_completed_value(done), 0, "nothing reached the card");
    assert!(read_back(&backend, scene.back).1.iter().all(|&v| v == 0.0), "output readback untouched");

    // Reopen the unsent list (never_ran fires) -> next dispatch is a reset.
    backend.open_cmd_list(gfx).expect("open");
    backend.close_cmd_list(gfx).expect("closed");
    assert_eq!(scene.run(gfx, handle, &plain).0, 0.0, "after refused compute submit, next dispatch resets");

    // Same graphics list without FSR submits to the compute queue as today when both share a family.
    backend.open_cmd_list(gfx).expect("open plain");
    backend.close_cmd_list(gfx).expect("closed plain");
    let families = [QueueKind::Graphics, QueueKind::Compute].map(|q| backend.test_device().queue(q).family);
    assert_eq!(families[0], families[1], "software driver shares graphics and compute family");
    backend.queue_submit(QueueKind::Compute, &[gfx], &[], &[(done, 1)]).expect("plain graphics list goes through on compute");
    assert!(backend.fence_wait_cpu(done, 1, WAIT_NS).expect("waited"));

    drop(ctx);
    backend.upscaler_destroy(handle);
    backend.wait_idle();
    backend.close_cmd_list(compute).expect("closed");
    [gfx, compute].into_iter().for_each(|l| backend.destroy_cmd_list(l));
    backend.destroy_fence(done);
    validation_is_silent(&backend);
    scene.free(&[]);
}

/// T18: every row of section 3's view table refuses wrong format, missing usage or too small before touching the list; 1x1 exposure passes.
#[test]
fn t18_every_view_check_refuses_before_touching_the_list_and_1x1_exposure_passes() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let [auto_ctx, manual_ctx] = [scene.context(true), scene.context(false)];
    let manual_arc = scene.context_of(manual_ctx);
    let list = backend.create_cmd_list(QueueKind::Graphics, false).expect("a list");
    let plain = scene.eval;

    let color_3d = {
        let desc = ResourceDesc { dimension: 4, width: u64::from(RENDER[0]), height: RENDER[1], depth_or_array_size: 2, mip_levels: 1, format: DxgiFormat::R16G16B16A16_FLOAT, flags: STORAGE, ..ResourceDesc::default() };
        backend.create_image(MemoryPool::Textures, &desc, BarrierLayout::COMMON.0, &[], None).expect("3d")
    };
    let color_msaa = {
        let desc = ResourceDesc { dimension: 3, width: u64::from(RENDER[0]), height: RENDER[1], depth_or_array_size: 1, mip_levels: 1, format: DxgiFormat::R16G16B16A16_FLOAT, sample_desc: SampleDesc { count: 4, quality: 0 }, flags: RT, ..ResourceDesc::default() };
        backend.create_image(MemoryPool::Textures, &desc, BarrierLayout::COMMON.0, &[], None).expect("msaa")
    };
    let mut extra = vec![color_3d, color_msaa];
    let mut make = |fmt, size, flags, castable: &[DxgiFormat]| {
        let id = image_with(&backend, fmt, size, flags, castable);
        extra.push(id);
        id
    };
    let color_int = make(DxgiFormat::R8G8B8A8_UINT, RENDER, STORAGE, &[]);
    let color_srgb = make(DxgiFormat::R8G8B8A8_UNORM_SRGB, RENDER, STORAGE, &[]);
    let color_nosrv = make(DxgiFormat::R16G16B16A16_FLOAT, RENDER, STORAGE | NO_SRV, &[]);
    let color_small = make(DxgiFormat::R16G16B16A16_FLOAT, [RENDER[0] - 1, RENDER[1]], STORAGE, &[]);
    let depth_int = make(DxgiFormat::R32_UINT, RENDER, STORAGE, &[]);
    let depth_nosrv = make(DxgiFormat::D32_FLOAT, RENDER, DEPTH | NO_SRV, &[]);
    let depth_small = make(DxgiFormat::D32_FLOAT, [RENDER[0], RENDER[1] - 1], DEPTH, &[]);
    let mv_int = make(DxgiFormat::R16G16_UINT, RENDER, STORAGE, &[]);
    let mv_1comp = make(DxgiFormat::R16_FLOAT, RENDER, STORAGE, &[]);
    let mv_nosrv = make(DxgiFormat::R16G16_FLOAT, RENDER, STORAGE | NO_SRV, &[]);
    let mv_small = make(DxgiFormat::R16G16_FLOAT, [RENDER[0] - 1, RENDER[1]], STORAGE, &[]);
    let mask_int = make(DxgiFormat::R8_UINT, RENDER, STORAGE, &[]);
    let mask_nosrv = make(DxgiFormat::R8_UNORM, RENDER, STORAGE | NO_SRV, &[]);
    let mask_small = make(DxgiFormat::R8_UNORM, [RENDER[0] - 1, RENDER[1]], STORAGE, &[]);
    let exp_int = make(DxgiFormat::R32_UINT, [1, 1], STORAGE, &[]);
    let exp_nosrv = make(DxgiFormat::R32_FLOAT, [1, 1], STORAGE | NO_SRV, &[]);
    let exp_1x1 = make(DxgiFormat::R32_FLOAT, [1, 1], STORAGE, &[]);
    let out_int = make(DxgiFormat::R32G32B32A32_UINT, OUTPUT, STORAGE, &[]);
    let out_srgb = make(DxgiFormat::R8G8B8A8_UNORM_SRGB, OUTPUT, STORAGE, &[]);
    let out_nouav = make(DxgiFormat::R16G16B16A16_FLOAT, OUTPUT, RT, &[]);
    let out_nowof = make(DxgiFormat::R9G9B9E5_SHAREDEXP, OUTPUT, STORAGE, &[DxgiFormat::R32_UINT]);
    let out_small = make(DxgiFormat::R16G16B16A16_FLOAT, [OUTPUT[0], OUTPUT[1] - 1], STORAGE, &[]);

    // Advance history past reset so we also confirm view refusals reset the next dispatch.
    assert_eq!(scene.run(list, manual_ctx, &plain).0, 0.0);
    assert_eq!(scene.run(list, manual_ctx, &plain).0, 1.0);

    let cases: [(&str, &str, UpscalerEvalDesc); 27] = [
        ("colour", "not in a float format", UpscalerEvalDesc { color: color_int, ..plain }),
        ("colour", "not in a float format", UpscalerEvalDesc { color: color_srgb, ..plain }),
        ("colour", "depth picture", UpscalerEvalDesc { color: plain.depth, ..plain }),
        ("colour", "read by shaders", UpscalerEvalDesc { color: color_nosrv, ..plain }),
        ("colour", "smaller than", UpscalerEvalDesc { color: color_small, ..plain }),
        ("colour", "not 2D with one sample", UpscalerEvalDesc { color: color_3d, ..plain }),
        ("colour", "not 2D with one sample", UpscalerEvalDesc { color: color_msaa, ..plain }),
        ("depth", "has no depth", UpscalerEvalDesc { depth: depth_int, ..plain }),
        ("depth", "read by shaders", UpscalerEvalDesc { depth: depth_nosrv, ..plain }),
        ("depth", "smaller than", UpscalerEvalDesc { depth: depth_small, ..plain }),
        ("motion vectors", "not in a float format", UpscalerEvalDesc { motion_vectors: mv_int, ..plain }),
        ("motion vectors", "less than two components", UpscalerEvalDesc { motion_vectors: mv_1comp, ..plain }),
        ("motion vectors", "read by shaders", UpscalerEvalDesc { motion_vectors: mv_nosrv, ..plain }),
        ("motion vectors", "smaller than", UpscalerEvalDesc { motion_vectors: mv_small, ..plain }),
        ("reactive mask", "not in a float format", UpscalerEvalDesc { reactive: Some(mask_int), ..plain }),
        ("reactive mask", "read by shaders", UpscalerEvalDesc { reactive: Some(mask_nosrv), ..plain }),
        ("reactive mask", "smaller than", UpscalerEvalDesc { reactive: Some(mask_small), ..plain }),
        ("transparency mask", "not in a float format", UpscalerEvalDesc { transparency: Some(mask_int), ..plain }),
        ("transparency mask", "read by shaders", UpscalerEvalDesc { transparency: Some(mask_nosrv), ..plain }),
        ("transparency mask", "smaller than", UpscalerEvalDesc { transparency: Some(mask_small), ..plain }),
        ("exposure", "not in a float format", UpscalerEvalDesc { exposure: Some(exp_int), ..plain }),
        ("exposure", "read by shaders", UpscalerEvalDesc { exposure: Some(exp_nosrv), ..plain }),
        ("output", "cannot be written without a format", UpscalerEvalDesc { output: out_nowof, ..plain }),
        ("output", "not in a float format", UpscalerEvalDesc { output: out_int, ..plain }),
        ("output", "not in a float format", UpscalerEvalDesc { output: out_srgb, ..plain }),
        ("output", "unordered access", UpscalerEvalDesc { output: out_nouav, ..plain }),
        ("output", "smaller than", UpscalerEvalDesc { output: out_small, ..plain }),
    ];

    // Check every refusal leaves the list untouched (no guest registered, no dispatches recorded, list still submits to compute as guest-free).
    backend.open_cmd_list(list).expect("open");
    for (input, why, eval) in cases {
        let before = (Arc::strong_count(&manual_arc), crate::card_counts::of_this_thread());
        let msg = backend.upscaler_evaluate(list, manual_ctx, &eval).expect_err("must be refused").to_string();
        assert!(msg.contains(input) && msg.contains(why), "{input} ({why}): got {msg}");
        assert_eq!((Arc::strong_count(&manual_arc), crate::card_counts::of_this_thread()), before, "{input}: list untouched");
    }
    backend.close_cmd_list(list).expect("closed");
    let done = backend.create_fence(0).expect("a fence");
    backend.queue_submit(QueueKind::Compute, &[list], &[], &[(done, 1)]).expect("guest-free list after refusals still goes on compute");
    assert!(backend.fence_wait_cpu(done, 1, WAIT_NS).expect("waited"));
    backend.destroy_fence(done);

    // 1x1 exposure passes without auto exposure (and resets behind the refusals); auto exposure ignores exposure input.
    let (index, red) = scene.run(list, manual_ctx, &UpscalerEvalDesc { exposure: Some(exp_1x1), ..plain });
    assert_eq!(index, 0.0, "refused view reset the next dispatch");
    assert!(red.iter().all(|v| (0.9..1.1).contains(v)), "1x1 exposure ran cleanly");
    assert_eq!(scene.run(list, auto_ctx, &UpscalerEvalDesc { exposure: Some(exp_int), ..plain }).0, 0.0, "auto exposure ignores exposure input");

    drop(manual_arc);
    [auto_ctx, manual_ctx].into_iter().for_each(|h| backend.upscaler_destroy(h));
    backend.wait_idle();
    backend.destroy_cmd_list(list);
    validation_is_silent(&backend);
    scene.free(&extra);
}

/// T18 (linear filter check): a format lacking SAMPLED_IMAGE_FILTER_LINEAR is refused for the transparency mask and accepted for fetched inputs.
#[test]
fn t18_transparency_mask_without_linear_filtering_is_refused() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let mask = image(&backend, DxgiFormat::R16_SNORM, RENDER, STORAGE);
    let mv = image(&backend, DxgiFormat::R16G16_SNORM, RENDER, STORAGE);

    // Pure check on `views::wrong_with`: llvmpipe filters all float formats, so we test with an `Offers` lacking SAMPLED_IMAGE_FILTER_LINEAR.
    let mask_entry = resources(&backend).get_image(mask).expect("live");
    let mv_entry = resources(&backend).get_image(mv).expect("live");
    let no_lin = |format| Offers { format, features: vk::FormatFeatureFlags::SAMPLED_IMAGE, written_without_format: false };
    let refused = wrong_with(&mask_entry, no_lin(mask_entry.vk_format), Use::Sampled, RENDER);
    assert!(refused.as_deref().is_some_and(|w| w.contains("cannot be filtered")), "{refused:?}");
    assert_eq!(wrong_with(&mask_entry, no_lin(mask_entry.vk_format), Use::Fetched, RENDER), None);
    assert_eq!(wrong_with(&mv_entry, no_lin(mv_entry.vk_format), Use::Vectors, RENDER), None);

    // Through `upscaler_evaluate` with that format's cached offers lacking linear filtering: transparency mask refused naming it, reactive mask accepted.
    let handle = scene.context(true);
    let ctx = scene.context_of(handle);
    ctx.state.lock().expect("state").formats.0.push(no_lin(mask_entry.vk_format));
    let list = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    let before = (Arc::strong_count(&ctx), crate::card_counts::of_this_thread());
    let err = backend.upscaler_evaluate(list, handle, &UpscalerEvalDesc { transparency: Some(mask), ..scene.eval }).expect_err("must refuse").to_string();
    assert!(err.contains("transparency mask") && err.contains("R16_SNORM") && err.contains("cannot be filtered"), "{err}");
    assert_eq!((Arc::strong_count(&ctx), crate::card_counts::of_this_thread()), before);
    backend.close_cmd_list(list).expect("closed");
    assert_eq!(scene.run(list, handle, &UpscalerEvalDesc { reactive: Some(mask), ..scene.eval }).0, 0.0, "fetched reactive mask accepts the same format");

    drop(ctx);
    backend.upscaler_destroy(handle);
    backend.wait_idle();
    backend.destroy_cmd_list(list);
    validation_is_silent(&backend);
    scene.free(&[mask, mv]);
}

/// T19: close, discard, destroy and device-end threads wait until the recording scope finishes and keeps its history.
#[test]
fn t19_close_discard_destroy_and_device_end_wait_for_recording_and_history() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let handle = scene.context(true);
    let ctx = scene.context_of(handle);
    let plain = scene.eval;
    let runner = backend.create_cmd_list(QueueKind::Graphics, false).expect("runner");
    assert_eq!(scene.run(runner, handle, &plain).0, 0.0);
    let output_ref = resources(&backend).image_ref(plain.output).expect("live");

    // Pause `upscaler_evaluate` while it holds device-live + slot lock, park contenders on those locks, release, and check none passed early.
    let race = |list: CmdListHandle, list_ops: &[&(dyn Fn() + Sync)], end_op: &(dyn Fn() + Sync)| {
        let base_refs = Arc::strong_count(&output_ref.0);
        let completed = AtomicUsize::new(0);
        let (rec_tx, rec_rx) = std::sync::mpsc::channel();
        let hold_state = ctx.state.lock().expect("state");
        std::thread::scope(|threads| {
            let recorder = threads.spawn(|| {
                rec_tx.send(current_tid()).expect("tid");
                backend.upscaler_evaluate(list, handle, &plain)
            });
            let rec_tid = rec_rx.recv().expect("tid");
            let deadline = Instant::now() + Duration::from_secs(15);
            while Arc::strong_count(&output_ref.0) == base_refs && Instant::now() < deadline {
                std::thread::yield_now();
            }
            wait_until_parked(rec_tid, "recorder on context.state");

            // Park list contenders on the slot lock first so device_alive.write() does not short-circuit their try_live_read().
            let mut joined = Vec::new();
            for &op in list_ops {
                let (tx, rx) = std::sync::mpsc::channel();
                let completed = &completed;
                joined.push(threads.spawn(move || {
                    tx.send(current_tid()).expect("tid");
                    op();
                    completed.fetch_add(1, Ordering::SeqCst);
                }));
                wait_until_parked(rx.recv().expect("tid"), "list contender on slot lock");
            }
            let (etx, erx) = std::sync::mpsc::channel();
            let completed_ref = &completed;
            let end_thread = threads.spawn(move || {
                etx.send(current_tid()).expect("tid");
                end_op();
                completed_ref.fetch_add(1, Ordering::SeqCst);
            });
            wait_until_parked(erx.recv().expect("tid"), "device-end contender on device_alive");
            assert_eq!(completed.load(Ordering::SeqCst), 0, "no contender finished while recording held the scope");

            drop(hold_state);
            recorder.join().expect("recorder join").expect("recording completed before contenders");
            for h in joined {
                h.join().expect("list contender join");
            }
            end_thread.join().expect("end contender join");
        });
        assert_eq!(completed.load(Ordering::SeqCst), list_ops.len() + 1);
    };

    // 1. close_cmd_list + device_alive.write() wait; closed list runs with kept history (frame_index 1.0).
    let list_close = backend.create_cmd_list(QueueKind::Graphics, true).expect("list_close");
    let close_ok = AtomicBool::new(false);
    race(
        list_close,
        &[&|| close_ok.store(backend.close_cmd_list(list_close).is_ok(), Ordering::SeqCst)],
        &|| drop(backend.test_device().device_alive.write()),
    );
    assert!(close_ok.load(Ordering::SeqCst), "close succeeded after recording finished");
    submit_and_wait(&backend, list_close);
    assert_eq!(scene.read_constants_index(handle), 1.0, "history kept before close");

    // 2. discard_cmd_list + device_alive.write() wait; open list is not discarded and keeps history (frame_index 2.0).
    let list_discard = backend.create_cmd_list(QueueKind::Graphics, true).expect("list_discard");
    race(list_discard, &[&|| backend.discard_cmd_list(list_discard)], &|| drop(backend.test_device().device_alive.write()));
    assert!(!ctx.missed.load(Ordering::Acquire), "open list was not discarded");
    backend.close_cmd_list(list_discard).expect("closed");
    submit_and_wait(&backend, list_discard);
    assert_eq!(scene.read_constants_index(handle), 2.0, "history kept before discard");

    // 3. destroy_cmd_list + device_alive.write() wait; destroy runs after recording and fires never_ran().
    let list_destroy = backend.create_cmd_list(QueueKind::Graphics, true).expect("list_destroy");
    race(list_destroy, &[&|| backend.destroy_cmd_list(list_destroy)], &|| drop(backend.test_device().device_alive.write()));
    assert!(ctx.missed.load(Ordering::Acquire), "destroy saw the recorded guest and marked never_ran");
    assert!(backend.close_cmd_list(list_destroy).is_err(), "list was destroyed after recording");
    assert_eq!(scene.run(runner, handle, &plain).0, 0.0, "recovery frame behind destroyed list");

    drop(ctx);
    drop(output_ref);
    backend.upscaler_destroy(handle);
    backend.wait_idle();
    [runner, list_close, list_discard].into_iter().for_each(|l| backend.destroy_cmd_list(l));
    validation_is_silent(&backend);
    scene.free(&[]);
    drop(backend);

    // 4. Close, discard, destroy and real backend.shutdown() all racing one recording on a dedicated backend.
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let raw_before: std::collections::HashSet<u64> = backend.raw_handles_made().into_iter().collect();
    let handle = scene.context(true);
    let ctx_raw: Vec<u64> = backend.raw_handles_made().into_iter().filter(|h| !raw_before.contains(h)).collect();
    assert!(ctx_raw.len() > 21);
    let list = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
    let output_ref = resources(&backend).image_ref(scene.eval.output).expect("live");
    let instance = Arc::clone(&backend.test_device().instance);
    let driver = backend.driver();
    let ctx = scene.context_of(handle);
    let (imgs, cbuf) = (ctx.pictures.ids().0.to_vec(), ctx.pictures.ids().1);
    let weak = Arc::downgrade(&ctx);
    let base_refs = Arc::strong_count(&output_ref.0);
    let completed = AtomicUsize::new(0);
    let op_close = || {
        let _ = backend.close_cmd_list(list);
    };
    let op_discard = || backend.discard_cmd_list(list);
    let op_destroy = || backend.destroy_cmd_list(list);
    let ops: [&(dyn Fn() + Sync); 3] = [&op_close, &op_discard, &op_destroy];
    std::thread::scope(|threads| {
        let hold_state = ctx.state.lock().expect("state");
        let (rtx, rrx) = std::sync::mpsc::channel();
        let backend_ref = &backend;
        let eval_ref = &scene.eval;
        let recorder = threads.spawn(move || {
            rtx.send(current_tid()).expect("tid");
            backend_ref.upscaler_evaluate(list, handle, eval_ref)
        });
        let rec_tid = rrx.recv().expect("tid");
        let deadline = Instant::now() + Duration::from_secs(15);
        while Arc::strong_count(&output_ref.0) == base_refs && Instant::now() < deadline {
            std::thread::yield_now();
        }
        wait_until_parked(rec_tid, "recorder before shutdown");

        let mut joined = Vec::new();
        for op in ops {
            let (tx, rx) = std::sync::mpsc::channel();
            let completed = &completed;
            joined.push(threads.spawn(move || {
                tx.send(current_tid()).expect("tid");
                op();
                completed.fetch_add(1, Ordering::SeqCst);
            }));
            wait_until_parked(rx.recv().expect("tid"), "list op before shutdown");
        }
        let (stx, srx) = std::sync::mpsc::channel();
        let completed_ref = &completed;
        let shut = threads.spawn(move || {
            stx.send(current_tid()).expect("tid");
            backend_ref.shutdown();
            completed_ref.fetch_add(1, Ordering::SeqCst);
        });
        wait_until_parked(srx.recv().expect("tid"), "shutdown on device_alive");
        assert_eq!(completed.load(Ordering::SeqCst), 0);

        drop(hold_state);
        drop(ctx);
        drop(output_ref);
        recorder.join().expect("recorder join").expect("recording finished before shutdown");
        for h in joined {
            h.join().expect("op join");
        }
        shut.join().expect("shutdown join");
    });
    assert_eq!(weak.strong_count(), 0, "shutdown freed the context");
    assert!(imgs.iter().all(|&id| resources(&backend).get_image(id).is_none()) && resources(&backend).get_buffer(cbuf).is_none());
    let raw_after: std::collections::HashSet<u64> = backend.raw_handles_made().into_iter().collect();
    assert!(ctx_raw.iter().all(|h| !raw_after.contains(h)), "every raw handle of the context gone at shutdown");
    drop(backend);
    validation_is_silent_on(&instance, &driver);
}
