use std::cell::{Cell, RefCell};

use super::*;

type Log = RefCell<Vec<String>>;

pub(super) fn windowed(id: u32) -> SwapchainEntry {
    SwapchainEntry {
        surface: None,
        vk_swapchain: Some(vk::SwapchainKHR::from_raw(1)),
        chains: Vec::new(),
        acquire_pool: Vec::new(),
        frame_slot: 0,
        size: SwapchainSize { width: id, height: 64, format: DxgiFormat::R8G8B8A8_UNORM, hdr10: false },
        fullscreen: false,
        status: PresentStatus::Ok,
        presents: 0,
        last_present_id: 0,
        asked: None,
        is_hdr10: false,
        fault: None,
        pictures: Pictures::default(),
        present_queue: QueueKind::Graphics,
        on_its_way: Default::default(),
    }
}

fn live(entries: u32) -> Mutex<SwapchainState> {
    let mut st = SwapchainState::new();
    for id in 1..=entries {
        st.table.insert(windowed(id));
    }
    Mutex::new(st)
}

fn retire_into<'a>(state: &'a Mutex<SwapchainState>, log: &'a Log) -> impl FnMut(SwapchainEntry) + 'a {
    move |entry| {
        log.borrow_mut().push(format!("retire-{}", entry.size.width));
        state.lock().unwrap().push_retired(entry, None, false);
    }
}

fn reclaim_when<'a>(
    state: &'a Mutex<SwapchainState>,
    log: &'a Log,
    fences_signaled: impl Fn() -> bool + 'a,
) -> impl FnMut() -> bool + 'a {
    move || {
        log.borrow_mut().push("reclaim".into());
        let signaled = fences_signaled();
        reclaim_with(
            state,
            |r, successor| Blocker::of(signaled, presentation_released(r, successor, true)),
            |_| panic!("no drain was expected"),
            || Ok(()),
            |entry| log.borrow_mut().push(format!("cleanup-{}", entry.size.width)),
        )
    }
}

#[test]
fn every_live_swapchain_is_retired_before_any_reclaim_and_cleanup() {
    let state = live(2);
    let log = Log::default();
    let settled = quiesce_with(
        &state,
        retire_into(&state, &log),
        reclaim_when(&state, &log, || true),
        || log.borrow_mut().push("idle".into()),
    );
    assert!(settled);
    assert_eq!(*log.borrow(), ["retire-1", "retire-2", "reclaim", "cleanup-1", "cleanup-2"]);
    assert!(state.lock().unwrap().table.drain().is_empty(), "the live table is empty after the quiesce");
}

#[test]
fn a_pending_present_fence_idles_the_device_before_its_swapchain_is_cleaned() {
    let state = live(1);
    let log = Log::default();
    let idled = Cell::new(false);
    let signaled = std::rc::Rc::new(Cell::new(false));
    let fences = {
        let signaled = std::rc::Rc::clone(&signaled);
        move || signaled.get()
    };
    let settled = quiesce_with(
        &state,
        retire_into(&state, &log),
        reclaim_when(&state, &log, fences),
        || {
            log.borrow_mut().push("idle".into());
            idled.set(true);
            signaled.set(true);
        },
    );
    assert!(settled);
    assert_eq!(*log.borrow(), ["retire-1", "reclaim", "idle", "reclaim", "cleanup-1"]);
    assert!(idled.get(), "cleanup never ran ahead of the device going idle");
}

#[test]
fn a_swapchain_that_never_settles_reports_unsettled_and_stays_untouched() {
    let state = live(1);
    let log = Log::default();
    let idles = Cell::new(0);
    let settled = quiesce_with(&state, retire_into(&state, &log), reclaim_when(&state, &log, || false), || {
        idles.set(idles.get() + 1);
    });
    assert!(!settled, "unconfirmed WSI completion on a live device must not report settled");
    assert_eq!(idles.get(), QUIESCE_ROUNDS);
    assert!(!log.borrow().iter().any(|l| l.starts_with("cleanup")), "nothing is destroyed while a fence is pending");
    let st = state.lock().unwrap();
    assert_eq!(st.retired.len(), 1, "the unsettled swapchain stays retired and intact");
    assert!(!st.wsi_settled());
}

pub(super) fn undrained_entry() -> SwapchainEntry {
    let timeline = FenceHandle::from_parts(200, 1);
    let mut entry = windowed(1);
    entry.chains.push(ImageChain {
        image: ImageId::from_parts(100, 1),
        timeline,
        written: 0,
        present_sem: vk::Semaphore::null(),
        present_fence: vk::Fence::null(),
        sent: Sent::Surely,
        to_present: vk::CommandBuffer::null(),
        held: None,
    });
    entry.acquire_pool.push(AcquireSem { sem: vk::Semaphore::from_raw(7), wait: AcquireWait::Undrained(timeline) });
    entry
}

fn reclaim_draining<'a>(
    state: &'a Mutex<SwapchainState>,
    log: &'a Log,
    drain_lands: impl Fn(usize) -> bool + 'a,
) -> impl FnMut() -> bool + 'a {
    let attempts = Cell::new(0);
    move || {
        reclaim_with(
            state,
            |r, successor| {
                Blocker::of(
                    pool_settled(&r.entry.acquire_pool, |_, _| true, false),
                    presentation_released(r, successor, true),
                )
            },
            |_| {
                attempts.set(attempts.get() + 1);
                drain_lands(attempts.get())
            },
            || Ok(()),
            |entry| log.borrow_mut().push(format!("cleanup-{}", entry.size.width)),
        )
    }
}

#[test]
fn an_unconsumed_acquire_whose_drain_never_submits_is_not_settled_across_idle_rounds() {
    let state = live(0);
    state.lock().unwrap().push_retired(undrained_entry(), None, false);
    let log = Log::default();
    let idles = Cell::new(0);
    let settled = quiesce_with(&state, retire_into(&state, &log), reclaim_draining(&state, &log, |_| false), || {
        idles.set(idles.get() + 1);
    });
    assert!(!settled, "an acquire that was never drained is not confirmed complete however often the device idles");
    assert_eq!(idles.get(), QUIESCE_ROUNDS);
    assert!(log.borrow().is_empty(), "the undrained semaphore and its swapchain are never destroyed");
    let st = state.lock().unwrap();
    assert_eq!(st.retired.len(), 1);
    assert!(matches!(st.retired[0].entry.acquire_pool[0].wait, AcquireWait::Undrained(_)));
}

#[test]
fn a_drain_that_lands_on_a_later_round_settles_and_cleans_up() {
    let state = live(0);
    state.lock().unwrap().push_retired(undrained_entry(), None, false);
    let log = Log::default();
    let settled = quiesce_with(&state, retire_into(&state, &log), reclaim_draining(&state, &log, |n| n >= 2), || {});
    assert!(settled);
    assert_eq!(*log.borrow(), ["cleanup-1"]);
    assert!(state.lock().unwrap().wsi_settled());
}

#[test]
fn concurrent_quiesces_serialize_so_the_second_never_sees_a_half_retired_table() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::channel;

    let state = live(1);
    let lock = Mutex::new(());
    let (entered_tx, entered_rx) = channel();
    let (release_tx, release_rx) = channel::<()>();
    let release_rx = Mutex::new(release_rx);
    let (b_started_tx, b_started_rx) = channel();
    let first_reclaimed = AtomicBool::new(false);
    let reclaim_all = |on_done: &dyn Fn()| {
        let reclaimed = reclaim_with(
            &state,
            |r, successor| Blocker::of(true, presentation_released(r, successor, true)),
            |_| panic!("no drain was expected"),
            || Ok(()),
            |_| {},
        );
        on_done();
        reclaimed
    };
    std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            quiesce_serialized(
                &lock,
                &state,
                |entry| {
                    assert!(lock.try_lock().is_err(), "the quiesce lock is held while entries are mid-retirement");
                    entered_tx.send(()).unwrap();
                    release_rx.lock().unwrap().recv_timeout(Duration::from_secs(10)).expect("released");
                    state.lock().unwrap().push_retired(entry, None, false);
                },
                || reclaim_all(&|| first_reclaimed.store(true, Ordering::Release)),
                || {},
            )
        });
        entered_rx.recv_timeout(Duration::from_secs(10)).expect("the first quiesce drained the live table");
        assert!(state.lock().unwrap().table.drain().is_empty(), "the live table is already drained mid-retirement");
        let second = scope.spawn(|| {
            b_started_tx.send(()).unwrap();
            let settled = quiesce_serialized(&lock, &state, |_| panic!("nothing live is left"), || reclaim_all(&|| {}), || {});
            (settled, first_reclaimed.load(Ordering::Acquire))
        });
        b_started_rx.recv_timeout(Duration::from_secs(10)).expect("the second quiesce started");
        release_tx.send(()).unwrap();
        assert!(first.join().unwrap());
        let (settled, saw_first_reclaimed) = second.join().unwrap();
        assert!(settled);
        assert!(saw_first_reclaimed, "the second caller returned before the first finished retiring");
    });
    assert!(state.lock().unwrap().wsi_settled());
}

#[test]
fn quiescing_without_swapchains_or_twice_is_a_no_op() {
    let state = live(0);
    let log = Log::default();
    for _ in 0..2 {
        let settled = quiesce_with(&state, retire_into(&state, &log), reclaim_when(&state, &log, || true), || {
            panic!("a headless device is not idled by the swapchain quiesce")
        });
        assert!(settled);
    }
    assert_eq!(*log.borrow(), ["reclaim", "reclaim"]);
}

#[test]
fn quiesce_closes_admission_so_late_insert_replace_and_surface_wait_are_rejected() {
    let state = live(1);
    let log = Log::default();
    let settled = quiesce_with(&state, retire_into(&state, &log), reclaim_when(&state, &log, || true), || {});
    assert!(settled);
    let mut st = state.lock().unwrap();
    assert!(st.shutting_down, "quiesce must close WSI admission before draining");
    assert!(st.insert_live(windowed(9)).is_err(), "late create must be rejected after shutdown starts");
    assert!(
        st.replace_entry(SwapchainHandle::from_parts(0, 1), windowed(10)).is_err(),
        "late resize must be rejected after shutdown starts"
    );
    drop(st);
    let cv = Condvar::new();
    let waited = wait_surface_retirement(&state, &cv, 1, Duration::from_secs(1), || panic!("should not wake"), || false);
    assert!(waited.is_err(), "surface retirement wait must abort when shutting down");
}

#[test]
fn preserve_unsettled_for_drop_keeps_surface_and_device_alive() {
    let surface_destroyed = Arc::new(AtomicBool::new(false));
    let destroyed_flag = Arc::clone(&surface_destroyed);
    let surface = SurfaceGen::adopt(vk::SurfaceKHR::from_raw(42), move |_| {
        destroyed_flag.store(true, Ordering::Release);
    });
    let mut live_entry = windowed(1);
    live_entry.surface = Some(Arc::clone(&surface));
    let mut retired_entry = undrained_entry();
    retired_entry.surface = Some(Arc::clone(&surface));

    let state = Mutex::new({
        let mut st = SwapchainState::new();
        st.table.insert(live_entry);
        st.push_retired(retired_entry, None, false);
        st
    });
    let slot = Mutex::new(SurfaceSlot { surface: Some(surface), win32_hwnd: 0, lazy_win32: None, refused: None });
    let device_token = Arc::new(());
    let weak_device = Arc::downgrade(&device_token);

    preserve_unsettled_for_drop_with(&state, &slot, Arc::clone(&device_token));
    drop(state);
    drop(slot);
    drop(device_token);

    assert!(!surface_destroyed.load(Ordering::Acquire), "unsettled drop must not destroy VkSurfaceKHR");
    assert_eq!(weak_device.strong_count(), 1, "unsettled drop must keep VkDevice Arc alive");

    let clean_destroyed = Arc::new(AtomicBool::new(false));
    let clean_flag = Arc::clone(&clean_destroyed);
    let clean_surface = SurfaceGen::adopt(vk::SurfaceKHR::from_raw(43), move |_| {
        clean_flag.store(true, Ordering::Release);
    });
    let clean_slot = Mutex::new(SurfaceSlot { surface: Some(clean_surface), win32_hwnd: 0, lazy_win32: None, refused: None });
    drop(clean_slot);
    assert!(clean_destroyed.load(Ordering::Acquire), "normal drop destroys VkSurfaceKHR once settled");
}
