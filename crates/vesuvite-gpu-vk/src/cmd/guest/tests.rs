use std::sync::atomic::{AtomicBool, AtomicU32};
use std::time::Duration;

use vesuvite_gpu_abi::{HostBackend, PlacedSubresourceFootprint, ResourceDesc, SubresourceFootprint, UpscalerCamera, UpscalerCreateDesc, UpscalerEvalDesc, UpscalerKind};

use super::*;
use crate::VulkanBackend;
use crate::device_gate::require_device;
use crate::instance::WindowSurfaceDesc;
use crate::pipeline::compute_objects::{ObjectInterface, make_unstored};

const WAIT_NS: u64 = 20_000_000_000;

#[derive(Default)]
struct Counts(AtomicU32);

impl Guest for Counts {
    fn never_ran(&self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

impl Counts {
    fn told(&self) -> u32 {
        self.0.load(Ordering::Relaxed)
    }
}

fn backend() -> Option<VulkanBackend> {
    require_device(VulkanBackend::new(WindowSurfaceDesc::Headless))
}

/// Fails on what the validation layer said of the commands and their order, where the run has the layer.
fn validation_is_silent(backend: &VulkanBackend) {
    let instance = &backend.cmd_manager().device.instance;
    let said: Vec<_> = instance.take_debug_messages().into_iter().filter(|m| ["VUID-", "SYNC-HAZARD", "were lost"].iter().any(|bad| m.contains(bad))).collect();
    eprintln!("validation {}: {} messages", if instance.validation_active() { "on" } else { "OFF" }, said.len());
    assert!(said.is_empty(), "{said:#?}");
}

/// Something for the card that needs no resource.
fn nothing_much(work: &mut Work<'_>) {
    let all = vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER).dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER);
    work.barrier(BarrierSite::Enhanced, &vk::DependencyInfo::default().memory_barriers(&[all]));
}

fn record(backend: &VulkanBackend, cmd: CmdListHandle, guest: &Arc<Counts>) {
    let guest = Arc::clone(guest);
    backend
        .cmd_manager()
        .with_guest(cmd, QueueKind::Graphics, |scope| {
            nothing_much(&mut scope.begin("a guest", guest));
            Ok(())
        })
        .expect("an open graphics list takes a guest");
}

/// A closed graphics list with a guest in it.
fn list_with_guest(backend: &VulkanBackend) -> (CmdListHandle, Arc<Counts>) {
    let guest = Arc::new(Counts::default());
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    record(backend, cmd, &guest);
    backend.close_cmd_list(cmd).expect("closed");
    (cmd, guest)
}

fn waiting(backend: &VulkanBackend, cmd: CmdListHandle) -> (usize, Option<QueueKind>) {
    backend.cmd_manager().with_slot_mut(cmd, |slot| (slot.guests.waiting.len(), slot.guests.queue)).expect("a live list")
}

/// A fence that holds a submission back. It opens at the latest when a test fails, or the end of the backend would wait for good.
struct Gate<'a>(&'a VulkanBackend, FenceHandle);

impl Drop for Gate<'_> {
    fn drop(&mut self) {
        let device = &self.0.cmd_manager().device;
        let info = vk::SemaphoreSignalInfo::default().semaphore(device.fence_semaphore(self.1).expect("a live fence")).value(1);
        unsafe { device.raw.signal_semaphore(&info) }.expect("vkSignalSemaphore");
    }
}

#[test]
fn a_guest_whose_recording_goes_unsubmitted_is_told_once() {
    let Some(backend) = backend() else { return };
    type End = (&'static str, fn(&VulkanBackend, CmdListHandle));
    let ends: [End; 3] = [
        ("reopened", |b, cmd| b.open_cmd_list(cmd).expect("open")),
        ("discarded", |b, cmd| b.discard_cmd_list(cmd)),
        ("destroyed", |b, cmd| b.destroy_cmd_list(cmd)),
    ];
    for (name, end) in ends {
        let (cmd, guest) = list_with_guest(&backend);
        assert_eq!((guest.told(), Arc::strong_count(&guest)), (0, 3), "{name}: the list knows it and keeps it alive");
        end(&backend, cmd);
        assert_eq!((guest.told(), Arc::strong_count(&guest)), (1, 1), "{name}: told, and let go");
        let _ = backend.open_cmd_list(cmd);
        backend.destroy_cmd_list(cmd);
        assert_eq!(guest.told(), 1, "{name}: not told again");
    }

    let guest = Arc::new(Counts::default());
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    record(&backend, cmd, &guest);
    record(&backend, cmd, &guest);
    backend.open_cmd_list(cmd).expect("opened again while open");
    assert_eq!((guest.told(), Arc::strong_count(&guest)), (1, 1), "twice in one recording, told once");
    record(&backend, cmd, &guest);
    backend.destroy_cmd_list(cmd);
    assert_eq!(guest.told(), 2, "each recording tells for itself");
    validation_is_silent(&backend);
}

#[test]
fn a_discard_while_the_device_ends_lets_go_of_nothing() {
    let Some(backend) = backend() else { return };
    let (cmd, guest) = list_with_guest(&backend);
    // Whoever ends the device takes this lock; it is given back alive.
    let ends = backend.cmd_manager().device.device_alive.write();
    backend.discard_cmd_list(cmd);
    let then = (guest.told(), Arc::strong_count(&guest));
    drop(ends);
    assert_eq!(then, (0, 3), "what it holds goes with the device's end, not beside it");
    backend.discard_cmd_list(cmd);
    assert_eq!((guest.told(), Arc::strong_count(&guest)), (1, 1));
    backend.destroy_cmd_list(cmd);
    validation_is_silent(&backend);
}

#[test]
fn an_upscaler_whose_handle_is_gone_leaves_the_list_in_its_pass() {
    let Some(backend) = backend() else { return };
    let mgr = backend.cmd_manager();
    let desc = ResourceDesc { dimension: 3, width: 16, height: 16, depth_or_array_size: 1, mip_levels: 1, format: DxgiFormat::R8G8B8A8_UNORM, flags: 0x1, ..ResourceDesc::default() };
    let target = backend.create_image(MemoryPool::Textures, &desc, BarrierLayout::COMMON.0, &[], None).expect("a target");
    let fsr = UpscalerCreateDesc { kind: UpscalerKind::Fsr, render_width: 64, render_height: 64, output_width: 64, output_height: 64, hdr: true, depth_inverted: true, auto_exposure: true, ..UpscalerCreateDesc::default() };
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    let handle = backend.upscaler_create(cmd, &fsr).expect("a context");
    backend.upscaler_destroy(handle);
    backend.cmd_set_render_targets(cmd, &[(target, RtvDesc { format: desc.format, dimension: 4, ..RtvDesc::default() })], None);
    let state = || mgr.with_slot_mut(cmd, |slot| (slot.rendering_active, slot.viewports.len(), slot.vp_dirty, slot.scissor_dirty)).expect("a live list");
    assert_eq!(mgr.with_slot_mut(cmd, |slot| mgr.ensure_rendering_slot(slot)), Some(true));
    let before = state();
    assert!(before.0);
    let eval = UpscalerEvalDesc {
        color: target,
        depth: target,
        motion_vectors: target,
        output: target,
        exposure: None,
        render_size: [64; 2],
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
    let answer = backend.upscaler_evaluate(cmd, handle, &eval);
    assert_eq!(state(), before, "{answer:?}");
    assert!(matches!(answer, Err(BackendError::InvalidHandle("upscaler"))), "{answer:?}");
    backend.close_cmd_list(cmd).expect("closed");
    backend.destroy_cmd_list(cmd);
    backend.destroy_image(target);
    validation_is_silent(&backend);
}

#[test]
fn a_guest_of_a_submitted_recording_is_never_told_and_lives_until_the_card_is_done() {
    let Some(backend) = backend() else { return };
    type End = (&'static str, fn(&VulkanBackend, CmdListHandle));
    let ends: [End; 2] = [("reopened", |b, cmd| b.open_cmd_list(cmd).expect("open")), ("destroyed", |b, cmd| b.destroy_cmd_list(cmd))];
    for (name, end) in ends {
        let (cmd, guest) = list_with_guest(&backend);
        let [gate, done] = [(); 2].map(|()| backend.create_fence(0).expect("a fence"));
        let held = Gate(&backend, gate);
        backend.queue_submit(QueueKind::Graphics, &[cmd], &[(gate, 1)], &[(done, 1)]).expect("submitted");
        assert_eq!(Arc::strong_count(&guest), 2, "{name}: the recording alone keeps it");
        backend.discard_cmd_list(cmd);
        end(&backend, cmd);
        backend.cmd_manager().reap_deferred_retires();
        assert_eq!(backend.fence_completed_value(done), 0, "{name}: the submission still waits");
        assert_eq!((guest.told(), Arc::strong_count(&guest)), (0, 2), "{name} in flight: kept alive, not told");
        drop(held);
        assert!(backend.fence_wait_cpu(done, 1, WAIT_NS).expect("a wait"));
        backend.cmd_manager().reap_deferred_retires();
        assert_eq!((guest.told(), Arc::strong_count(&guest)), (0, 1), "{name}: let go behind the fence, never told");
        backend.destroy_cmd_list(cmd);
        backend.wait_idle();
        [gate, done].into_iter().for_each(|fence| backend.destroy_fence(fence));
    }
    validation_is_silent(&backend);
}

/// Opens the list as the title does, on a driver whose vkBeginCommandBuffer fails.
fn reopen_fails(backend: &VulkanBackend, cmd: CmdListHandle) {
    let (mgr, mut let_go) = (backend.cmd_manager(), RecordingRetain::new());
    let planted = |_| Err(BackendError::OutOfMemory("planted: begin_command_buffer".into()));
    let opened = mgr.with_slot_mut(cmd, |slot| mgr.open_slot_locked(cmd, false, slot, &mut let_go, planted)).expect("a live list");
    assert!(opened.is_err_and(|e| e.to_string().contains("planted")));
}

#[test]
fn a_list_whose_reopening_fails_at_the_begin_holds_no_recording() {
    let Some(backend) = backend() else { return };
    let state = |cmd| backend.cmd_manager().with_slot_mut(cmd, |slot| slot.cb).expect("a live list");
    for (name, sent, held) in [("never sent", false, false), ("ran", true, false), ("in flight", true, true)] {
        let (cmd, guest) = list_with_guest(&backend);
        let [gate, done] = [(); 2].map(|()| backend.create_fence(0).expect("a fence"));
        let gate_of = held.then(|| Gate(&backend, gate));
        if sent {
            let waits = [(gate, 1)];
            backend.queue_submit(QueueKind::Graphics, &[cmd], if held { &waits } else { &[] }, &[(done, 1)]).expect("submitted");
        }
        if sent && !held {
            assert!(backend.fence_wait_cpu(done, 1, WAIT_NS).expect("a wait"));
        }
        let told = u32::from(!sent);

        reopen_fails(&backend, cmd);
        assert_eq!(state(cmd), CbState::Idle, "{name}: the old recording is gone and there is no new one");
        assert_eq!(guest.told(), told, "{name}");
        let refused = backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[]);
        assert!(refused.is_err_and(|e| e.to_string().contains("never recorded")), "{name}");
        backend.close_cmd_list(cmd).expect("the title closes it all the same");
        assert_eq!(state(cmd), CbState::Idle, "{name}: closing makes no recording of it");
        reopen_fails(&backend, cmd);
        backend.discard_cmd_list(cmd);
        assert_eq!(guest.told(), told, "{name}: not told again");

        drop(gate_of);
        backend.open_cmd_list(cmd).expect("the driver is well again");
        record(&backend, cmd, &guest);
        backend.close_cmd_list(cmd).expect("closed");
        backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(done, 2)]).expect("submitted");
        assert!(backend.fence_wait_cpu(done, 2, WAIT_NS).expect("a wait"));
        backend.cmd_manager().reap_deferred_retires();
        backend.destroy_cmd_list(cmd);
        assert_eq!((guest.told(), Arc::strong_count(&guest)), (told, 1), "{name}: let go");
        backend.wait_idle();
        [gate, done].into_iter().for_each(|fence| backend.destroy_fence(fence));
    }
    validation_is_silent(&backend);
}

#[test]
fn a_refused_submission_leaves_the_guest_waiting() {
    let Some(backend) = backend() else { return };
    let (first, kept) = list_with_guest(&backend);
    let (bad, refused) = list_with_guest(&backend);
    backend.cmd_manager().fault_on(bad, vesuvite_gpu_abi::CmdFault::MissingBuffer);
    assert!(backend.queue_submit(QueueKind::Graphics, &[first, bad], &[], &[]).is_err());
    assert_eq!((kept.told(), refused.told()), (0, 0), "either may still be submitted");
    backend.queue_submit(QueueKind::Graphics, &[first], &[], &[]).expect("the list ahead of the refused one goes alone");
    backend.wait_idle();
    [first, bad].into_iter().for_each(|cmd| backend.destroy_cmd_list(cmd));
    assert_eq!((kept.told(), refused.told()), (0, 1), "one ran, the other did not");
    assert_eq!((Arc::strong_count(&kept), Arc::strong_count(&refused)), (1, 1));
    validation_is_silent(&backend);
}

#[test]
fn a_lost_device_tells_only_whom_no_queue_took() {
    let Some(backend) = backend() else { return };
    let (sent, ran) = list_with_guest(&backend);
    let (late, never) = list_with_guest(&backend);
    backend.queue_submit(QueueKind::Graphics, &[sent], &[], &[]).expect("submitted");
    backend.wait_idle();
    // It sets the flag alone; a driver's refusal goes the way of `a_refused_submission_leaves_the_guest_waiting`.
    backend.cmd_manager().device.diag.mark_device_lost();
    [sent, late].into_iter().for_each(|cmd| backend.destroy_cmd_list(cmd));
    assert_eq!((ran.told(), never.told()), (0, 1));
    assert_eq!((Arc::strong_count(&ran), Arc::strong_count(&never)), (1, 1));
}

#[test]
fn the_shutdown_tells_whom_no_queue_took_and_lets_all_go() {
    let Some(backend) = backend() else { return };
    let (sent, ran) = list_with_guest(&backend);
    let (gone, flown) = list_with_guest(&backend);
    let (_closed, never) = list_with_guest(&backend);
    let open = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    let half = Arc::new(Counts::default());
    record(&backend, open, &half);
    backend.queue_submit(QueueKind::Graphics, &[sent, gone], &[], &[]).expect("submitted");
    backend.destroy_cmd_list(gone);
    backend.wait_idle();
    backend.shutdown();
    assert_eq!([&ran, &flown, &never, &half].map(|g| g.told()), [0, 0, 1, 1]);
    assert_eq!([&ran, &flown, &never, &half].map(Arc::strong_count), [1; 4]);
    drop(backend);
    assert_eq!([&ran, &flown, &never, &half].map(|g| g.told()), [0, 0, 1, 1], "not told again");
}

#[test]
fn work_goes_only_to_the_queue_it_was_recorded_for() {
    let Some(backend) = backend() else { return };
    let mgr = backend.cmd_manager();
    let ask = |cmd| mgr.with_guest(cmd, QueueKind::Graphics, |_| -> BackendResult<()> { panic!("a refused scope opened") });
    let at_recording = REFUSED.get();
    let compute = backend.create_cmd_list(QueueKind::Compute, true).expect("a compute list");
    assert!(ask(compute).is_err(), "a list of the compute queue");
    backend.close_cmd_list(compute).expect("closed");
    let (cmd, guest) = list_with_guest(&backend);
    assert!(ask(cmd).is_err(), "a closed list");
    assert_eq!(REFUSED.get() - at_recording, 2);

    let done = backend.create_fence(0).expect("a fence");
    let plain: Vec<_> = (0..INLINE).map(|_| {
        let cmd = backend.create_cmd_list(QueueKind::Compute, true).expect("a list");
        backend.close_cmd_list(cmd).expect("closed");
        cmd
    }).collect();
    let long: Vec<_> = plain.iter().copied().chain([cmd]).collect();
    let at_submission = OTHER_QUEUE.get();
    for lists in [&[cmd][..], &[compute, cmd], &long] {
        assert!(backend.queue_submit(QueueKind::Compute, lists, &[], &[(done, 1)]).is_err(), "{} lists", lists.len());
    }
    assert_eq!(OTHER_QUEUE.get() - at_submission, 3);
    backend.wait_idle();
    assert_eq!((backend.fence_completed_value(done), guest.told()), (0, 0), "nothing reached the card");

    backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(done, 1)]).expect("its own queue takes it");
    assert!(backend.fence_wait_cpu(done, 1, WAIT_NS).expect("a wait"));
    assert_eq!(waiting(&backend, cmd), (0, Some(QueueKind::Graphics)), "the note stays behind the submission");
    assert!(backend.queue_submit(QueueKind::Compute, &[cmd], &[], &[]).is_err());

    backend.open_cmd_list(cmd).expect("open");
    backend.close_cmd_list(cmd).expect("closed");
    let room = mgr.with_slot_mut(backend.create_cmd_list(QueueKind::Graphics, true).expect("a list"), |slot| slot.guests.waiting.capacity());
    assert_eq!((waiting(&backend, cmd), room), ((0, None), Some(0)), "a list without a guest has no note and allocates nothing");
    let families = [QueueKind::Graphics, QueueKind::Compute].map(|queue| mgr.device.queue(queue).family);
    if families[0] == families[1] {
        backend.queue_submit(QueueKind::Compute, &[cmd], &[], &[]).expect("without a guest it goes through as ever");
    } else {
        crate::device_gate::nothing_to_check("a graphics list without a guest on a compute queue of another family");
    }
    backend.queue_submit(QueueKind::Compute, &long[..INLINE], &[], &[]).expect("the lists beside the refused one were let go");
    backend.wait_idle();
    assert_eq!(guest.told(), 0);
    long.into_iter().chain([compute]).for_each(|cmd| backend.destroy_cmd_list(cmd));
    backend.destroy_fence(done);
    validation_is_silent(&backend);
}

/// The lists a submission takes without an allocation of its own; more go another way.
const INLINE: usize = 16;

/// Runs `others` on threads of their own while a frame is recorded in `cmd`; each must come through only behind it.
fn while_a_frame_is_recorded(backend: &VulkanBackend, cmd: CmdListHandle, others: &[&(dyn Fn() + Sync)]) -> Arc<Counts> {
    let guest = Arc::new(Counts::default());
    let (history_kept, through) = (AtomicBool::new(false), AtomicU32::new(0));
    let start = std::sync::Barrier::new(others.len() + 1);
    std::thread::scope(|threads| {
        for &other in others {
            let (start, history_kept, through) = (&start, &history_kept, &through);
            threads.spawn(move || {
                start.wait();
                other();
                let kept = history_kept.load(Ordering::SeqCst);
                through.fetch_add(1, Ordering::SeqCst);
                assert!(kept, "came through while the frame was recorded");
            });
        }
        let kept = Arc::clone(&guest);
        backend
            .cmd_manager()
            .with_guest(cmd, QueueKind::Graphics, |scope| {
                start.wait();
                std::thread::sleep(Duration::from_millis(150));
                assert_ne!(scope.lease_owner(), 0);
                let mut work = scope.begin("a guest", kept);
                nothing_much(&mut work);
                std::thread::sleep(Duration::from_millis(150));
                nothing_much(&mut work);
                assert_eq!(through.load(Ordering::SeqCst), 0, "nobody came through");
                history_kept.store(true, Ordering::SeqCst);
                Ok(())
            })
            .expect("recorded");
    });
    assert_eq!(through.load(Ordering::SeqCst) as usize, others.len());
    guest
}

#[test]
fn the_list_and_the_device_wait_until_the_frame_is_recorded() {
    let Some(backend) = backend() else { return };
    let list = || backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");

    let cmd = list();
    let guest = while_a_frame_is_recorded(&backend, cmd, &[&|| backend.close_cmd_list(cmd).expect("closed")]);
    backend.discard_cmd_list(cmd);
    assert_eq!(guest.told(), 1);
    backend.destroy_cmd_list(cmd);
    let cmd = list();
    let guest = while_a_frame_is_recorded(&backend, cmd, &[&|| backend.open_cmd_list(cmd).expect("open")]);
    assert_eq!(guest.told(), 1);

    // Whoever ends the device takes this lock; it is given back alive.
    let guest = while_a_frame_is_recorded(&backend, cmd, &[&|| drop(backend.cmd_manager().device.device_alive.write())]);
    assert_eq!(guest.told(), 0);
    backend.destroy_cmd_list(cmd);
    assert_eq!(guest.told(), 1);

    let cmd = list();
    let guest = while_a_frame_is_recorded(&backend, cmd, &[&|| backend.discard_cmd_list(cmd), &|| backend.destroy_cmd_list(cmd), &|| backend.shutdown()]);
    assert_eq!((guest.told(), Arc::strong_count(&guest)), (1, 1), "however they came through, told once");
}

/// `d[i + 4] = d[i] * 3 + 1` for each of its invocations, one a group.
const TIMES_THREE_PLUS_ONE: [u32; 201] = [
    0x0723_0203, 0x0001_0500, 0x0008_000B, 0x23, 0, 0x0002_0011, 1, 0x0006_000B, 1, 0x4C53_4C47, 0x6474_732E, 0x3035_342E, 0, 0x0003_000E, 0, 1,
    0x0007_000F, 5, 4, 0x6E69_616D, 0, 0xB, 0x13, 0x0006_0010, 4, 0x11, 1, 1, 1, 0x0004_0047, 0xB, 0xB,
    0x1C, 0x0004_0047, 0x10, 6, 4, 0x0003_0047, 0x11, 2, 0x0005_0048, 0x11, 0, 0x23, 0, 0x0004_0047, 0x13, 0x21,
    0, 0x0004_0047, 0x13, 0x22, 0, 0x0004_0047, 0x22, 0xB, 0x19, 0x0002_0013, 2, 0x0003_0021, 3, 2, 0x0004_0015, 6,
    0x20, 0, 0x0004_0020, 7, 7, 6, 0x0004_0017, 9, 6, 3, 0x0004_0020, 0xA, 1, 9, 0x0004_003B, 0xA,
    0xB, 1, 0x0004_002B, 6, 0xC, 0, 0x0004_0020, 0xD, 1, 6, 0x0003_001D, 0x10, 6, 0x0003_001E, 0x11, 0x10,
    0x0004_0020, 0x12, 0xC, 0x11, 0x0004_003B, 0x12, 0x13, 0xC, 0x0004_0015, 0x14, 0x20, 1, 0x0004_002B, 0x14, 0x15, 0,
    0x0004_002B, 6, 0x17, 4, 0x0004_0020, 0x1A, 0xC, 6, 0x0004_002B, 6, 0x1D, 3, 0x0004_002B, 6, 0x1F, 1,
    0x0006_002C, 9, 0x22, 0x1F, 0x1F, 0x1F, 0x0005_0036, 2, 4, 0, 3, 0x0002_00F8, 5, 0x0004_003B, 7, 8,
    7, 0x0005_0041, 0xD, 0xE, 0xB, 0xC, 0x0004_003D, 6, 0xF, 0xE, 0x0003_003E, 8, 0xF, 0x0004_003D, 6, 0x16,
    8, 0x0005_0080, 6, 0x18, 0x16, 0x17, 0x0004_003D, 6, 0x19, 8, 0x0006_0041, 0x1A, 0x1B, 0x13, 0x15, 0x19,
    0x0004_003D, 6, 0x1C, 0x1B, 0x0005_0084, 6, 0x1E, 0x1C, 0x1D, 0x0005_0080, 6, 0x20, 0x1E, 0x1F, 0x0006_0041, 0x1A,
    0x21, 0x13, 0x15, 0x18, 0x0003_003E, 0x21, 0x20, 0x0001_00FD, 0x0001_0038,
];

#[test]
fn what_a_guest_records_runs_on_the_card() {
    let Some(backend) = backend() else { return };
    let mgr = backend.cmd_manager();
    let (device, raw) = (&mgr.device, &mgr.device.raw);
    let numbers = backend.create_buffer(MemoryKind::Card, MemoryPool::Geometry, 256, true, false).expect("a buffer");
    let back = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, 4096, false, false).expect("a buffer");
    let desc = ResourceDesc { dimension: 3, width: 16, height: 8, depth_or_array_size: 1, mip_levels: 1, format: DxgiFormat::R8G8B8A8_UNORM, flags: 0x4, ..ResourceDesc::default() };
    let picture = backend.create_image(MemoryPool::Textures, &desc, BarrierLayout::COMMON.0, &[], None).expect("a picture");
    let buffer = mgr.resources.get_buffer(numbers).expect("live").buffer;
    let image = mgr.resources.get_image(picture).expect("live").image;

    let binding = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let sets = [unsafe { raw.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding), None) }.expect("a set layout")];
    // Shader objects are always told of one push range (`compute_objects.rs`), so the layout has it too.
    let push = vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(4);
    let layout = unsafe { raw.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&[push]), None) }.expect("a layout");
    let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 }];
    let pool = unsafe { raw.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None) }.expect("a pool");
    let set = unsafe { raw.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sets)) }.expect("a set")[0];
    let whole = [vk::DescriptorBufferInfo { buffer, offset: 0, range: vk::WHOLE_SIZE }];
    unsafe { raw.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&whole)], &[]) };
    let program = make_unstored(device, "a guest's", &TIMES_THREE_PLUS_ONE, ObjectInterface { sets: &sets, push }, crate::device::StageSubgroupPlan::default()).map_or_else(
        || {
            let module = unsafe { raw.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&TIMES_THREE_PLUS_ONE), None) }.expect("a module");
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
            let made = unsafe { raw.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }.expect("a pipeline")[0];
            unsafe { raw.destroy_shader_module(module, None) };
            Program::Pipeline(made)
        },
        |made| made.expect("a shader object"),
    );

    let guest = Arc::new(Counts::default());
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    let between = |work: &mut Work<'_>, [from, to]: [vk::PipelineStageFlags2; 2]| {
        let all = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        let barrier = [vk::MemoryBarrier2::default().src_stage_mask(from).src_access_mask(all).dst_stage_mask(to).dst_access_mask(all)];
        work.barrier(BarrierSite::Enhanced, &vk::DependencyInfo::default().memory_barriers(&barrier));
    };
    let (compute, transfer) = (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::PipelineStageFlags2::ALL_TRANSFER);
    let first: Vec<u8> = [5u32, 6, 7, 8].iter().flat_map(|n| n.to_le_bytes()).collect();
    let dispatches = crate::card_counts::of_this_thread();
    mgr.with_guest(cmd, QueueKind::Graphics, |scope| {
        assert!(std::ptr::eq(scope.shaders(), &*mgr.shaders));
        let mut work = scope.begin("a guest", Arc::clone(&guest) as Arc<dyn Guest>);
        work.update_buffer(buffer, 0, &first);
        work.clear(image, range, vk::ClearColorValue { float32: [1.0, 0.0, 1.0, 0.0] });
        between(&mut work, [transfer, compute]);
        work.dispatch(program, layout, set, [4, 1, 1]);
        between(&mut work, [compute, transfer]);
        between(&mut work, [transfer, transfer]);
        Ok(())
    })
    .expect("recorded");
    let dispatched: Vec<_> = crate::card_counts::of_this_thread().iter().zip(dispatches).map(|(now, before)| now - before).collect();
    assert_eq!(dispatched, [0, 0, 0, 1], "counted as a dispatch of our own");
    backend.cmd_copy_buffer_regions(cmd, back, numbers, &[CopyBufferRegion { src_offset: 0, dst_offset: 0, size: 32 }]);
    let footprint = SubresourceFootprint { format: desc.format, width: 16, height: 8, depth: 1, row_pitch: 256 };
    let to = TextureCopyLocation::PlacedFootprint { buffer: back, footprint: PlacedSubresourceFootprint { offset: 512, footprint } };
    backend.cmd_copy_texture_region(cmd, &to, [0; 3], &TextureCopyLocation::SubresourceIndex { image: picture, subresource: 0 }, None);
    backend.close_cmd_list(cmd).expect("closed");
    let done = backend.create_fence(0).expect("a fence");
    backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(done, 1)]).expect("submitted");
    assert!(backend.fence_wait_cpu(done, 1, WAIT_NS).expect("a wait"));
    // SAFETY: mapped, 4096 bytes long, and the card is done with it.
    let read = unsafe { std::slice::from_raw_parts(backend.buffer_mapped_ptr(back).expect("mapped").cast::<u32>(), 1024) };
    assert_eq!(read[..8], [5, 6, 7, 8, 16, 19, 22, 25]);
    for y in 0..8 {
        assert_eq!(read[128 + y * 64..][..16], [0x00FF_00FF; 16], "row {y} of the cleared picture");
    }
    validation_is_silent(&backend);

    backend.wait_idle();
    backend.destroy_cmd_list(cmd);
    assert_eq!((guest.told(), Arc::strong_count(&guest)), (0, 1));
    unsafe {
        device.destroy_program(program);
        raw.destroy_descriptor_pool(pool, None);
        raw.destroy_pipeline_layout(layout, None);
        raw.destroy_descriptor_set_layout(sets[0], None);
    }
    backend.destroy_fence(done);
    backend.destroy_image(picture);
    [numbers, back].into_iter().for_each(|buffer| backend.destroy_buffer(buffer));
}
