//! Context lifetime through flight, open recording and shutdown (T15), and `never_ran` reset rules (T16 and concurrent drop).

use std::collections::HashSet;

use super::*;

/// T15: context survives handle destruction during in-flight submission and open recording, and shutdown frees live contexts without NGX or leaks.
#[test]
fn t15_context_lives_through_flight_open_recording_and_shutdown() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);

    // 1. Handle destroyed while a submission is in flight (list reopened, then another destroyed in flight).
    for destroy_in_flight in [false, true] {
        let handle = scene.context(true);
        let ctx = scene.context_of(handle);
        let (imgs, cbuf) = (ctx.pictures.ids().0.to_vec(), ctx.pictures.ids().1);
        let weak = Arc::downgrade(&ctx);
        drop(ctx);

        let list = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
        clear_color(&backend, list, scene.eval.color, [1.0; 4]);
        backend.upscaler_evaluate(list, handle, &scene.eval).expect("recorded");
        backend.close_cmd_list(list).expect("closed");

        let [gate, done] = [(); 2].map(|()| backend.create_fence(0).expect("a fence"));
        let held = Gate(&backend, gate);
        backend.queue_submit(QueueKind::Graphics, &[list], &[(gate, 1)], &[(done, 1)]).expect("submitted");
        backend.upscaler_destroy(handle);
        if destroy_in_flight {
            backend.destroy_cmd_list(list);
        } else {
            backend.open_cmd_list(list).expect("reopen while in flight");
        }
        backend.queue_submit(QueueKind::Graphics, &[], &[], &[]).expect("reap while in flight");
        assert_eq!(backend.fence_completed_value(done), 0, "submission still waits on gate");
        assert_eq!(weak.strong_count(), 1, "flight keeps context alive while submission runs");
        assert!(imgs.iter().all(|&id| resources(&backend).get_image(id).is_some()) && resources(&backend).get_buffer(cbuf).is_some());

        drop(held);
        assert!(backend.fence_wait_cpu(done, 1, WAIT_NS).expect("waited"));
        backend.queue_submit(QueueKind::Graphics, &[], &[], &[]).expect("reap after flight");
        assert_eq!(weak.strong_count(), 0, "context dropped once flight finished");
        assert!(imgs.iter().all(|&id| resources(&backend).get_image(id).is_none()), "every picture gone");
        assert!(resources(&backend).get_buffer(cbuf).is_none(), "constants buffer gone");
        if !destroy_in_flight {
            backend.close_cmd_list(list).expect("closed");
            backend.destroy_cmd_list(list);
        }
        backend.wait_idle();
        [gate, done].into_iter().for_each(|f| backend.destroy_fence(f));
    }

    // 2. Handle destroyed while a recording is still open.
    let list = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    let raw_before: HashSet<u64> = backend.raw_handles_made().into_iter().collect();
    let handle = scene.context(true);
    let ctx_raw: Vec<u64> = backend.raw_handles_made().into_iter().filter(|h| !raw_before.contains(h)).collect();
    assert!(ctx_raw.len() > 21, "context created images, views and buffer");
    let ctx = scene.context_of(handle);
    let (imgs, cbuf) = (ctx.pictures.ids().0.to_vec(), ctx.pictures.ids().1);
    let weak = Arc::downgrade(&ctx);
    drop(ctx);

    clear_color(&backend, list, scene.eval.color, [1.0; 4]);
    backend.upscaler_evaluate(list, handle, &scene.eval).expect("recorded");
    backend.upscaler_destroy(handle);
    assert!(weak.strong_count() >= 1, "open recording keeps context alive");
    assert!(imgs.iter().all(|&id| resources(&backend).get_image(id).is_some()));
    uav_to_copy_source(&backend, list, scene.eval.output);
    copy_output_to(&backend, list, scene.eval.output, scene.back);
    backend.close_cmd_list(list).expect("closed");
    submit_and_wait(&backend, list);
    assert!(read_back(&backend, scene.back).1.iter().all(|v| (0.9..1.1).contains(v)));

    backend.open_cmd_list(list).expect("reopened");
    assert_eq!(weak.strong_count(), 0, "released after recording ends");
    assert!(imgs.iter().all(|&id| resources(&backend).get_image(id).is_none()) && resources(&backend).get_buffer(cbuf).is_none());
    let raw_after: HashSet<u64> = backend.raw_handles_made().into_iter().collect();
    assert!(ctx_raw.iter().all(|h| !raw_after.contains(h)), "every raw handle of the context is gone");
    assert!(!backend.test_upscale().ngx_probed(), "FSR never needed NGX");
    backend.close_cmd_list(list).expect("closed");
    backend.destroy_cmd_list(list);
    backend.wait_idle();
    validation_is_silent(&backend);
    scene.free(&[]);
    drop(backend);

    // 3. Shutdown with live contexts (idle, open recording, submitted recording), without NGX.
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let raw_before: HashSet<u64> = backend.raw_handles_made().into_iter().collect();
    let [live_idle, live_open, live_ran] = [scene.context(true), scene.context(true), scene.context(true)];
    let ctx_raw: Vec<u64> = backend.raw_handles_made().into_iter().filter(|h| !raw_before.contains(h)).collect();
    assert!(ctx_raw.len() > 63, "three contexts created images, views and buffers");
    let tracked: Vec<_> = [live_idle, live_open, live_ran]
        .into_iter()
        .map(|h| {
            let ctx = scene.context_of(h);
            (Arc::downgrade(&ctx), ctx.pictures.ids().0.to_vec(), ctx.pictures.ids().1)
        })
        .collect();
    let open = backend.create_cmd_list(QueueKind::Graphics, true).expect("open list");
    backend.upscaler_evaluate(open, live_open, &scene.eval).expect("open frame");
    let ran = backend.create_cmd_list(QueueKind::Graphics, false).expect("ran list");
    scene.run(ran, live_ran, &scene.eval);
    assert!(!backend.test_upscale().ngx_probed(), "shutdown without NGX");

    let instance = Arc::clone(&backend.test_device().instance);
    let driver = backend.driver();
    backend.wait_idle();
    backend.shutdown();
    for (weak, imgs, cbuf) in &tracked {
        assert_eq!(weak.strong_count(), 0, "live context freed at shutdown");
        assert!(imgs.iter().all(|&id| resources(&backend).get_image(id).is_none()) && resources(&backend).get_buffer(*cbuf).is_none());
    }
    let raw_after: HashSet<u64> = backend.raw_handles_made().into_iter().collect();
    assert!(ctx_raw.iter().all(|h| !raw_after.contains(h)), "every raw handle of the live contexts gone at shutdown");
    assert!(!backend.test_upscale().ngx_probed(), "shutdown never probed NGX");
    drop(backend);
    validation_is_silent_on(&instance, &driver);
}

/// T16: unsubmitted recordings dropped by reopen, discard or destroy reset the next dispatch; submitted ones do not.
#[test]
fn t16_dropped_recordings_reset_and_submitted_ones_do_not() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let handle = scene.context(true);
    let runner = backend.create_cmd_list(QueueKind::Graphics, false).expect("runner");
    let plain = scene.eval;

    assert_eq!(scene.run(runner, handle, &plain).0, 0.0);
    assert_eq!(scene.run(runner, handle, &plain).0, 1.0);

    // Submitted recordings reopened or destroyed must not reset the next dispatch.
    let sent_reopen = backend.create_cmd_list(QueueKind::Graphics, false).expect("sent_reopen");
    assert_eq!(scene.run(sent_reopen, handle, &plain).0, 2.0);
    backend.open_cmd_list(sent_reopen).expect("reopen submitted");
    backend.close_cmd_list(sent_reopen).expect("closed");
    assert_eq!(scene.run(runner, handle, &plain).0, 3.0, "reopened submitted list is no reset");

    let sent_destroy = backend.create_cmd_list(QueueKind::Graphics, false).expect("sent_destroy");
    assert_eq!(scene.run(sent_destroy, handle, &plain).0, 4.0);
    backend.destroy_cmd_list(sent_destroy);
    assert_eq!(scene.run(runner, handle, &plain).0, 5.0, "destroyed submitted list is no reset");

    type DropEnd = (&'static str, fn(&VulkanBackend, CmdListHandle));
    let ends: [DropEnd; 3] = [
        ("reopened", |b, l| b.open_cmd_list(l).expect("reopen")),
        ("discarded", |b, l| b.discard_cmd_list(l)),
        ("destroyed", |b, l| b.destroy_cmd_list(l)),
    ];
    for (name, end) in ends {
        assert_ne!(scene.run(runner, handle, &plain).0, 0.0, "{name}: baseline non-reset");
        let dropped = backend.create_cmd_list(QueueKind::Graphics, true).expect("dropped");
        backend.upscaler_evaluate(dropped, handle, &plain).expect("recorded");
        backend.close_cmd_list(dropped).expect("closed");
        end(&backend, dropped);
        assert_eq!(scene.run(runner, handle, &plain).0, 0.0, "{name}: next dispatch is a reset");
        assert_eq!(scene.run(runner, handle, &plain).0, 1.0, "{name}: submitted reset does not reset again");
        if name != "destroyed" {
            let _ = backend.close_cmd_list(dropped);
            backend.destroy_cmd_list(dropped);
        }
    }

    backend.upscaler_destroy(handle);
    backend.wait_idle();
    [runner, sent_reopen].into_iter().for_each(|l| backend.destroy_cmd_list(l));
    validation_is_silent(&backend);
    scene.free(&[]);
}

/// A `never_ran` mark arriving from another list while a frame is being recorded belongs to the next frame and never deadlocks.
#[test]
fn never_ran_from_another_list_during_recording_resets_the_next_frame() {
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let scene = Scene::new(&backend);
    let handle = scene.context(true);
    let ctx = scene.context_of(handle);
    let runner = backend.create_cmd_list(QueueKind::Graphics, false).expect("runner");
    let plain = scene.eval;
    assert_eq!(scene.run(runner, handle, &plain).0, 0.0);
    let output_ref = resources(&backend).image_ref(plain.output).expect("live");

    let mut caught = false;
    for _ in 0..8 {
        let dropped = backend.create_cmd_list(QueueKind::Graphics, true).expect("dropped");
        backend.upscaler_evaluate(dropped, handle, &plain).expect("recorded dropped");
        backend.close_cmd_list(dropped).expect("closed");

        // Discard a separate list first so `ctx.missed` starts true; seeing it flip false under `ctx.state` proves `rec` is past swap and inside `frame()`.
        let pre = backend.create_cmd_list(QueueKind::Graphics, true).expect("pre");
        backend.upscaler_evaluate(pre, handle, &plain).expect("recorded pre");
        backend.close_cmd_list(pre).expect("closed");
        backend.discard_cmd_list(pre);
        assert!(ctx.missed.load(Ordering::Acquire));

        let rec = backend.create_cmd_list(QueueKind::Graphics, true).expect("rec");
        let base_refs = Arc::strong_count(&output_ref.0);
        let done = AtomicBool::new(false);
        let (tid_tx, tid_rx) = std::sync::mpsc::channel();
        let hold_state = ctx.state.lock().expect("state");

        let arrived = std::thread::scope(|threads| {
            let recorder = threads.spawn(|| {
                tid_tx.send(current_tid()).expect("tid");
                let res = backend.upscaler_evaluate(rec, handle, &plain);
                done.store(true, Ordering::Release);
                res
            });
            let rec_tid = tid_rx.recv().expect("tid");
            let deadline = Instant::now() + Duration::from_secs(15);
            while Arc::strong_count(&output_ref.0) == base_refs && Instant::now() < deadline {
                std::thread::yield_now();
            }
            wait_until_parked(rec_tid, "recorder on context.state");
            drop(hold_state);

            let mut dropped_during = false;
            while !done.load(Ordering::Acquire) {
                if ctx.state.try_lock().is_err() && !ctx.missed.load(Ordering::Acquire) {
                    backend.discard_cmd_list(dropped);
                    dropped_during = true;
                    break;
                }
                std::thread::yield_now();
            }
            recorder.join().expect("join").expect("recorded");
            dropped_during
        });

        backend.close_cmd_list(rec).expect("closed");
        if arrived {
            submit_and_wait(&backend, rec);
            assert_eq!(scene.read_constants_index(handle), 0.0, "this frame took pre's reset");
            assert!(ctx.missed.load(Ordering::Acquire), "mark arriving during recording stays for the next frame");
            assert_eq!(scene.run(runner, handle, &plain).0, 0.0, "next frame resets from the mark that arrived during recording");
            assert_eq!(scene.run(runner, handle, &plain).0, 1.0, "frame behind it is no reset");
            caught = true;
        } else {
            backend.discard_cmd_list(dropped);
            backend.discard_cmd_list(rec);
        }
        [dropped, pre, rec].into_iter().for_each(|l| backend.destroy_cmd_list(l));
        if caught {
            break;
        }
    }
    assert!(caught, "never_ran did not observe missed cleared while context.state was locked during recording");

    drop(ctx);
    drop(output_ref);
    backend.upscaler_destroy(handle);
    backend.wait_idle();
    backend.destroy_cmd_list(runner);
    validation_is_silent(&backend);
    scene.free(&[]);
}
