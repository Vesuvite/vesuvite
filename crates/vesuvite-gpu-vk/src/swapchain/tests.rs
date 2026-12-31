use std::sync::Condvar;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};

use super::*;

struct Gate(Mutex<bool>, Condvar);

impl Gate {
    fn new() -> Self {
        Self(Mutex::new(false), Condvar::new())
    }

    fn open(&self) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.1.notify_all();
    }

    fn wait(&self) {
        let open = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let (open, _) = self
            .1
            .wait_timeout_while(open, Duration::from_secs(10), |open| !*open)
            .unwrap_or_else(|e| e.into_inner());
        assert!(*open, "the gate never opened: the other thread died");
    }
}

struct OpenOnDrop<'a>([&'a Gate; 2]);

impl Drop for OpenOnDrop<'_> {
    fn drop(&mut self) {
        self.0.iter().for_each(|gate| gate.open());
    }
}

pub(super) fn sem(raw: u64) -> vk::Semaphore {
    vk::Semaphore::from_raw(raw)
}

pub(super) fn cmd(i: u32) -> CmdListHandle {
    CmdListHandle::from_parts(i, 1)
}

fn chain(i: u32, windowed: bool) -> ImageChain {
    ImageChain {
        image: ImageId::from_parts(100 + i, 1),
        timeline: FenceHandle::from_parts(200 + i, 1),
        written: 0,
        present_sem: if windowed { sem(300 + u64::from(i)) } else { vk::Semaphore::null() },
        present_fence: vk::Fence::null(),
        sent: Sent::Surely,
        to_present: if windowed { vk::CommandBuffer::from_raw(400 + u64::from(i)) } else { vk::CommandBuffer::null() },
        held: None,
    }
}

pub(super) fn entry(images: u32, windowed: bool) -> SwapchainEntry {
    SwapchainEntry {
        surface: None,
        vk_swapchain: windowed.then(|| vk::SwapchainKHR::from_raw(1)),
        chains: (0..images).map(|i| chain(i, windowed)).collect(),
        acquire_pool: Vec::new(),
        frame_slot: 0,
        size: SwapchainSize {
            width: 128,
            height: 128,
            format: DxgiFormat::R8G8B8A8_UNORM,
            hdr10: false,
        },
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

pub(super) fn insert(st: &mut SwapchainState, e: SwapchainEntry) -> SwapchainHandle {
    let (i, g) = st.table.insert(e);
    SwapchainHandle::from_parts(i, g)
}

#[test]
fn each_image_chains_its_own_acquire_writer_and_present() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(3, true));
    st.hold_image(sc, 0, sem(10)).unwrap();
    st.hold_image(sc, 1, sem(11)).unwrap();
    assert!(!st.has_writers());

    assert!(st.take_writer_sync(&[cmd(7)]).is_none(), "a list no image names waits on no acquire");

    st.bind_writer(sc, 1, cmd(1)).unwrap();
    assert!(st.has_writers());
    let s1 = st.take_writer_sync(&[cmd(9), cmd(1)]).expect("writer of image 1");
    assert_eq!(s1.bin_waits, vec![(sem(11), vk::PipelineStageFlags2::ALL_COMMANDS)], "only image 1's acquire");
    assert_eq!(s1.signals, vec![(FenceHandle::from_parts(201, 1), 1)]);

    let again = st.take_writer_sync(&[cmd(1)]).expect("second write to image 1");
    assert!(again.bin_waits.is_empty(), "an acquire is waited once");
    assert_eq!(again.signals, vec![(FenceHandle::from_parts(201, 1), 2)]);

    let (plan, status) = st.take_present(sc, 1, 0, true).unwrap();
    let plan = plan.expect("windowed present");
    assert_eq!(status, PresentStatus::Ok);
    assert_eq!(plan.acquire_wait, None, "the writer consumed the acquire");
    assert_eq!((plan.timeline, plan.wait_value, plan.signal_value), (FenceHandle::from_parts(201, 1), 2, 3));
    assert_eq!(plan.present_sem, sem(301), "image 1 presents on image 1's semaphore");

    let e = st.table.get(sc.index(), sc.generation()).unwrap();
    assert!(e.chains[0].held.is_some(), "image 0 still holds its own acquire");
    assert_eq!(e.chains[0].written, 0, "image 1's writes never touch image 0");
    assert_eq!(
        e.acquire_pool,
        vec![AcquireSem { sem: sem(11), wait: AcquireWait::After(FenceHandle::from_parts(201, 1), 3) }]
    );
}

#[test]
fn a_failed_submit_restores_the_chain() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(2, true));
    st.hold_image(sc, 0, sem(10)).unwrap();
    st.bind_writer(sc, 0, cmd(1)).unwrap();
    let s = st.take_writer_sync(&[cmd(1)]).unwrap();
    st.restore_writer_sync(s.undo);
    let retry = st.take_writer_sync(&[cmd(1)]).unwrap();
    assert_eq!(retry.bin_waits, vec![(sem(10), vk::PipelineStageFlags2::ALL_COMMANDS)]);
    assert_eq!(retry.signals, vec![(FenceHandle::from_parts(200, 1), 1)]);
}

#[test]
fn an_unwritten_present_consumes_its_own_acquire() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(2, true));
    st.hold_image(sc, 0, sem(10)).unwrap();
    st.hold_image(sc, 1, sem(11)).unwrap();
    let (plan, _) = st.take_present(sc, 0, 0, false).unwrap();
    let plan = plan.unwrap();
    assert_eq!(plan.acquire_wait, Some(sem(10)));
    assert_eq!((plan.wait_value, plan.signal_value, plan.present_id), (0, 1, 0));
    assert!(st.take_present(sc, 0, 0, false).is_err(), "an image is presented once per acquire");
    assert!(st.bind_writer(sc, 0, cmd(1)).is_err(), "a presented image takes no writer");
}

#[test]
fn present_ids_only_rise() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(3, true));
    let mut ids = Vec::new();
    for (i, frame) in [(0u32, 10u64), (1, 4), (2, 4)] {
        st.hold_image(sc, i, sem(10 + u64::from(i))).unwrap();
        ids.push(st.take_present(sc, i, frame, true).unwrap().0.unwrap().present_id);
    }
    assert_eq!(ids, vec![10, 11, 12]);
}

#[test]
fn headless_images_go_round_and_carry_no_semaphores() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(3, false));
    let (first, _) = st.acquire_headless(sc).unwrap().unwrap();
    let i0 = st.index_held(sc, first).unwrap();
    st.bind_writer(sc, i0, cmd(1)).unwrap();
    let s = st.take_writer_sync(&[cmd(1)]).unwrap();
    assert!(s.bin_waits.is_empty());
    assert_eq!(s.signals.len(), 1);
    assert!(matches!(st.take_present(sc, i0, 1, true).unwrap(), (None, PresentStatus::Ok)));
    let (second, _) = st.acquire_headless(sc).unwrap().unwrap();
    let i1 = st.index_held(sc, second).unwrap();
    assert_ne!(i0, i1);
}

#[test]
fn a_resize_retires_the_old_swapchain_without_waiting_for_idle() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(3, true));
    st.hold_image(sc, 0, sem(10)).unwrap();
    st.bind_writer(sc, 0, cmd(1)).unwrap();
    let _ = st.take_writer_sync(&[cmd(1)]).unwrap();
    let old = st.replace_entry(sc, entry(3, true)).ok().expect("live swapchain");
    st.push_retired(old, Some(sc), false);

    let none = st.take_reclaimable(|r, s| Blocker::of(true, retired_presentation_done(r, s)));
    assert!(none.ready.is_empty(), "the successor has not presented yet");
    assert!(none.idle_claim.is_none(), "a live successor's presents release the old swapchain, no queue wait");
    st.entry_mut(sc).unwrap().presents = 3;
    let mut timeline_done = false;
    let early = st.take_reclaimable(|r, s| Blocker::of(timeline_done, retired_presentation_done(r, s)));
    assert!(early.ready.is_empty() && early.idle_claim.is_none());
    timeline_done = true;
    let ready = st.take_reclaimable(|r, s| Blocker::of(timeline_done, retired_presentation_done(r, s)));
    assert_eq!(ready.ready.len(), 1);
    assert!(st.retired.is_empty());
}

#[test]
fn a_retired_swapchain_whose_presents_completed_needs_no_successor_presents() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(3, true));
    let old = st.replace_entry(sc, entry(3, true)).ok().unwrap();
    st.push_retired(old, Some(sc), true);
    assert_eq!(st.take_reclaimable(|r, s| Blocker::of(true, retired_presentation_done(r, s))).ready.len(), 1);
}

#[test]
fn acquire_semaphores_are_reused_only_once_their_wait_completed() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(2, true));
    st.entry_mut(sc).unwrap().acquire_pool.push(AcquireSem {
        sem: sem(10),
        wait: AcquireWait::After(FenceHandle::from_parts(200, 1), 3),
    });
    let (_, got) = st.take_acquire_sem(sc, |_, v| v <= 2).unwrap();
    assert_eq!(got, None, "still pending: a new semaphore is made");
    let (_, got) = st.take_acquire_sem(sc, |_, v| v <= 3).unwrap();
    assert_eq!(got, Some(sem(10)));
}

fn transition(i: u64) -> Option<vk::CommandBuffer> {
    Some(vk::CommandBuffer::from_raw(400 + i))
}

#[test]
fn an_image_no_writer_wrote_is_presented_through_its_discard_transition() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(2, true));
    st.hold_image(sc, 1, sem(11)).unwrap();
    let plan = st.take_present(sc, 1, 0, false).unwrap().0.unwrap();
    assert_eq!(plan.transition, transition(1), "a give-back must reach PRESENT_SRC_KHR (VUID 01430)");
    assert_eq!(plan.acquire_wait, Some(sem(11)), "the transition runs after the acquire");
}

#[test]
fn a_bound_writer_that_was_never_submitted_does_not_make_an_image_presentable() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(2, true));
    st.hold_image(sc, 0, sem(10)).unwrap();
    st.bind_writer(sc, 0, cmd(1)).unwrap();
    let plan = st.take_present(sc, 0, 0, false).unwrap().0.unwrap();
    assert_eq!(plan.transition, transition(0));
}

#[test]
fn a_submitted_writer_presents_without_the_transition_and_a_failed_one_restores_it() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(2, true));
    st.hold_image(sc, 0, sem(10)).unwrap();
    st.bind_writer(sc, 0, cmd(1)).unwrap();
    st.bind_writer(sc, 0, cmd(2)).unwrap();
    let _ = st.take_writer_sync(&[cmd(1)]).unwrap();
    let failed = st.take_writer_sync(&[cmd(2)]).unwrap();
    st.restore_writer_sync(failed.undo);
    let plan = st.take_present(sc, 0, 0, false).unwrap().0.unwrap();
    assert_eq!(plan.transition, None, "a rejected second write never ran: the first one's picture stays");
    assert_eq!((plan.wait_value, plan.signal_value), (1, 2), "the present still waits the composite that ran");

    st.hold_image(sc, 1, sem(11)).unwrap();
    st.bind_writer(sc, 1, cmd(3)).unwrap();
    let _ = st.take_writer_sync(&[cmd(3)]).unwrap();
    let plan = st.take_present(sc, 1, 0, false).unwrap().0.unwrap();
    assert_eq!(plan.transition, None, "the submitted writer left the image in PRESENT_SRC_KHR");
}

#[test]
fn only_out_of_date_and_suboptimal_are_statuses_and_a_lost_device_is_never_out_of_date() {
    assert_eq!(Presented::of_present(Ok(false)), Presented::Shown(PresentStatus::Ok));
    assert_eq!(Presented::of_present(Ok(true)), Presented::Shown(PresentStatus::Suboptimal));
    assert_eq!(
        Presented::of_present(Err(vk::Result::ERROR_OUT_OF_DATE_KHR)),
        Presented::Refused(vk::Result::ERROR_OUT_OF_DATE_KHR)
    );
    assert_eq!(
        Presented::of_present(Err(vk::Result::ERROR_DEVICE_LOST)),
        Presented::Faulted(PresentFault::DeviceLost)
    );
    assert_eq!(
        Presented::of_present(Err(vk::Result::ERROR_SURFACE_LOST_KHR)),
        Presented::Faulted(PresentFault::SurfaceLost)
    );
    assert!(matches!(
        Presented::of_present(Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)),
        Presented::Stranded { submitted: true, error: BackendError::OutOfMemory(_) }
    ));
    assert_eq!(
        Presented::of_unsubmitted(BackendError::DeviceLost("vkQueueSubmit2".into())),
        Presented::Faulted(PresentFault::DeviceLost)
    );
    assert!(matches!(
        Presented::of_unsubmitted(BackendError::Other("x".into())),
        Presented::Stranded { submitted: false, .. }
    ));
    assert!(matches!(PresentFault::DeviceLost.error(), BackendError::DeviceLost(_)));
}

#[test]
fn a_device_loss_latches_and_never_asks_for_a_rebuild() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(2, true));
    st.hold_image(sc, 0, sem(10)).unwrap();
    st.hold_image(sc, 1, sem(11)).unwrap();
    let plan = st.take_present(sc, 0, 0, false).unwrap().0.unwrap();
    st.note_presented(&plan, &Presented::Faulted(PresentFault::DeviceLost));
    let e = st.entry_mut(sc).unwrap();
    assert_eq!(e.status, PresentStatus::Ok, "a lost device must not read as OutOfDate (hang to resize loop)");
    assert_eq!(e.presents, 0);
    assert!(matches!(st.take_present(sc, 1, 0, false), Err(BackendError::DeviceLost(_))));
    assert!(matches!(st.take_acquire_sem(sc, |_, _| true), Err(BackendError::DeviceLost(_))));
    assert!(matches!(st.live_entry(sc), Err(BackendError::DeviceLost(_))), "resize is refused too");
    st.note_fault(sc, PresentFault::SurfaceLost);
    assert_eq!(st.entry_mut(sc).unwrap().fault, Some(PresentFault::DeviceLost), "the first fault stays");
}

#[test]
fn an_out_of_date_present_does_not_count_and_asks_for_a_rebuild() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(2, true));
    st.hold_image(sc, 0, sem(10)).unwrap();
    let plan = st.take_present(sc, 0, 0, false).unwrap().0.unwrap();
    st.note_presented(&plan, &Presented::Refused(vk::Result::ERROR_OUT_OF_DATE_KHR));
    let e = st.entry_mut(sc).unwrap();
    assert_eq!((e.status, e.presents, e.fault), (PresentStatus::OutOfDate, 0, None));
}

#[test]
fn an_unsubmitted_present_holds_its_image_again_for_the_rebuild_to_retire() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(2, true));
    st.hold_image(sc, 0, sem(10)).unwrap();
    let plan = st.take_present(sc, 0, 0, false).unwrap().0.unwrap();
    let stranded = Presented::Stranded { submitted: false, error: BackendError::Other("x".into()) };
    st.note_presented(&plan, &stranded);
    let e = st.entry_mut(sc).unwrap();
    assert_eq!(e.status, PresentStatus::OutOfDate);
    assert!(e.acquire_pool.is_empty(), "the unconsumed acquire is not reusable");
    let chain = &e.chains[0];
    assert_eq!(chain.sent, Sent::Surely, "its fence is the last present's");
    assert_eq!(chain.written, 0, "the timeline value that was never signalled is given back");
    let held = chain.held.as_ref().expect("still acquired");
    assert_eq!((held.acquire_sem, held.acquire_waited, held.presentable), (sem(10), false, false));
    assert!(st.take_present(sc, 0, 0, false).is_ok(), "the image is presentable again");
}

#[test]
fn a_present_rejected_after_its_submit_keeps_the_signal_and_the_fence() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(2, true));
    let fence = vk::Fence::from_raw(500);
    st.entry_mut(sc).unwrap().chains[0].present_fence = fence;
    st.hold_image(sc, 0, sem(10)).unwrap();
    st.bind_writer(sc, 0, cmd(1)).unwrap();
    let _ = st.take_writer_sync(&[cmd(1)]).unwrap();
    let plan = st.take_present(sc, 0, 0, false).unwrap().0.unwrap();
    let stranded = Presented::Stranded { submitted: true, error: BackendError::OutOfMemory("x".into()) };
    st.note_presented(&plan, &stranded);
    let e = st.entry_mut(sc).unwrap();
    assert!(e.acquire_pool.is_empty());
    let chain = &e.chains[0];
    assert_eq!((chain.present_fence, chain.sent), (fence, Sent::Never));
    assert_eq!(chain.written, plan.signal_value, "the submitted batch still signals");
    let held = chain.held.as_ref().unwrap();
    assert_eq!((held.acquire_sem, held.acquire_waited), (sem(10), true));
}

#[test]
fn a_plan_for_a_replaced_swapchain_changes_nothing() {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(2, true));
    st.hold_image(sc, 0, sem(10)).unwrap();
    let plan = st.take_present(sc, 0, 0, false).unwrap().0.unwrap();
    let mut rebuilt = entry(2, true);
    rebuilt.vk_swapchain = Some(vk::SwapchainKHR::from_raw(2));
    let _ = st.replace_entry(sc, rebuilt);
    st.note_presented(&plan, &Presented::Faulted(PresentFault::SurfaceLost));
    assert_eq!(st.entry_mut(sc).unwrap().fault, None);
}

type Log = Arc<Mutex<Vec<String>>>;

fn new_log() -> Log {
    Arc::new(Mutex::new(Vec::new()))
}

fn note(log: &Log, what: impl Into<String>) {
    log.lock().unwrap().push(what.into());
}

fn seen(log: &Log) -> Vec<String> {
    log.lock().unwrap().clone()
}

fn logged_surface(log: &Log, name: &str) -> SurfaceRef {
    let (log, name) = (Arc::clone(log), name.to_owned());
    SurfaceGen::adopt(vk::SurfaceKHR::from_raw(9), move |_| note(&log, format!("surface-{name}")))
}

fn serial() -> std::sync::MutexGuard<'static, ()> {
    static COUNTERS: Mutex<()> = Mutex::new(());
    COUNTERS.lock().unwrap_or_else(|e| e.into_inner())
}

fn windowed_entry(id: u32, surface: Option<SurfaceRef>) -> SwapchainEntry {
    let mut e = entry(1, true);
    e.size.width = id;
    e.surface = surface;
    e
}

fn orphan(entry: SwapchainEntry) -> Retired {
    Retired { entry, successor: None, presented_all: false, idle: IdleWait::NotNeeded, retired_seq: 0, since: Instant::now(), told: false }
}

fn state_with(mut retired: Vec<Retired>) -> Mutex<SwapchainState> {
    let mut st = SwapchainState::new();
    for (i, r) in retired.iter_mut().enumerate() {
        r.retired_seq = i as u64 + 1;
    }
    st.retire_seq = retired.len() as u64;
    st.retired = retired;
    Mutex::new(st)
}

fn reclaim_without_drains(
    state: &Mutex<SwapchainState>,
    judge: impl FnMut(&Retired, Option<&SwapchainEntry>) -> Blocker,
    wait_present_queue: impl FnMut() -> Result<(), vk::Result>,
    cleanup: impl FnMut(SwapchainEntry),
) -> bool {
    reclaim_with(state, judge, |_| panic!("no drain was expected"), wait_present_queue, cleanup)
}

fn judge(maint1: bool) -> impl FnMut(&Retired, Option<&SwapchainEntry>) -> Blocker {
    move |r, s| Blocker::of(true, presentation_released(r, s, maint1))
}

fn upto(upto: u64) -> IdleClaim {
    IdleClaim { upto, queue: QueueKind::Graphics }
}

fn retired_left(state: &Mutex<SwapchainState>) -> Vec<IdleWait> {
    state.lock().unwrap().retired.iter().map(|r| r.idle).collect()
}

#[test]
fn surface_survives_building_swapchain() {
    let log = new_log();
    let mut slot = SurfaceSlot { surface: Some(logged_surface(&log, "old")), win32_hwnd: 1, lazy_win32: None, refused: None };
    let building = slot.surface.clone().expect("resolve_surface hands the builder its own reference");
    drop(slot.swap_in(logged_surface(&log, "new"), 2));
    assert_eq!(slot.win32_hwnd, 2);
    assert!(seen(&log).is_empty(), "the slot letting go must not destroy a surface a swapchain is being built on");

    let built = windowed_entry(1, Some(building));
    assert!(seen(&log).is_empty(), "the finished entry took over the builder's reference");
    drop(built);
    assert_eq!(seen(&log), ["surface-old"], "destroyed with its last holder, and the new surface is untouched");
    drop(slot);
    assert_eq!(seen(&log), ["surface-old", "surface-new"]);
}

#[test]
fn surface_survives_cleanup_in_progress() {
    let _serial = serial();
    let log = new_log();
    let mut slot = SurfaceSlot { surface: Some(logged_surface(&log, "old")), win32_hwnd: 1, lazy_win32: None, refused: None };
    let held_by_entry = slot.surface.clone();
    let state = state_with(vec![Retired { presented_all: true, ..orphan(windowed_entry(1, held_by_entry)) }]);
    drop(slot.swap_in(logged_surface(&log, "new"), 2));
    assert!(seen(&log).is_empty(), "the retired entry keeps the old surface alive");

    reclaim_without_drains(&state, judge(false), || panic!("no wait"), |entry| {
        assert!(entry.surface.is_some());
        note(&log, "cleanup");
        assert_eq!(seen(&log), ["cleanup"], "the surface outlives cleanup_entry's body");
    });
    assert_eq!(seen(&log), ["cleanup", "surface-old"], "destroyed once the removed entry is gone");
}

#[test]
fn destroy_no_device_idle() {
    let _serial = serial();
    let state = state_with(vec![
        orphan(windowed_entry(1, None)),
        orphan(SwapchainEntry { vk_swapchain: None, ..windowed_entry(2, None) }),
    ]);
    let cleaned = AtomicUsize::new(0);
    reclaim_without_drains(&state, judge(true), || panic!("a maintenance1 device never waits"), |_| {
        cleaned.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(cleaned.load(Ordering::Relaxed), 2);
    assert!(retired_left(&state).is_empty());
}

#[test]
fn no_maint1_one_queue_wait_outside_state_lock() {
    let _serial = serial();
    let state = state_with(vec![orphan(windowed_entry(1, None)), orphan(windowed_entry(2, None))]);
    let (waits, cleaned) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let before = SWAPCHAIN_RETIRE_QUEUE_WAITS.load(Ordering::Relaxed);

    reclaim_without_drains(
        &state,
        judge(false),
        || {
            let guard = state.try_lock().expect("the state lock is not held across the queue wait");
            assert!(guard.retired.iter().all(|r| r.idle == IdleWait::Claimed), "both entries are covered by the one claim");
            assert_eq!(cleaned.load(Ordering::Relaxed), 0, "nothing is destroyed before the wait");
            waits.fetch_add(1, Ordering::Relaxed);
            Ok(())
        },
        |_| {
            cleaned.fetch_add(1, Ordering::Relaxed);
        },
    );
    assert_eq!(waits.load(Ordering::Relaxed), 1);
    assert_eq!(cleaned.load(Ordering::Relaxed), 2);
    assert_eq!(SWAPCHAIN_RETIRE_QUEUE_WAITS.load(Ordering::Relaxed) - before, 1);
    assert!(retired_left(&state).is_empty());
}

#[test]
fn reclaim_order() {
    let _serial = serial();
    let log = new_log();
    let released = Retired { presented_all: true, ..orphan(windowed_entry(1, Some(logged_surface(&log, "1")))) };
    let blocked = orphan(windowed_entry(2, Some(logged_surface(&log, "2"))));
    let state = state_with(vec![released, blocked]);

    reclaim_without_drains(
        &state,
        judge(false),
        || {
            note(&log, "wait");
            Ok(())
        },
        |entry| note(&log, format!("cleanup-{}", entry.size.width)),
    );
    assert_eq!(
        seen(&log),
        ["cleanup-1", "surface-1", "wait", "cleanup-2", "surface-2"],
        "released entries go first; the blocked one only after the wait; each surface after its swapchain"
    );
}

#[test]
fn a_lost_device_releases_the_claimed_entries_without_counting_a_failure() {
    let _serial = serial();
    let state = state_with(vec![orphan(windowed_entry(1, None))]);
    let cleaned = AtomicUsize::new(0);
    let failed = SWAPCHAIN_IDLE_WAIT_FAILED.load(Ordering::Relaxed);
    reclaim_without_drains(&state, judge(false), || Err(vk::Result::ERROR_DEVICE_LOST), |_| {
        cleaned.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(cleaned.load(Ordering::Relaxed), 1, "every object may be destroyed after a loss");
    assert_eq!(SWAPCHAIN_IDLE_WAIT_FAILED.load(Ordering::Relaxed), failed);
    assert!(retired_left(&state).is_empty());
}

#[test]
fn another_wait_error_resets_the_claim_counts_a_failure_and_retries_at_the_next_reclaim() {
    let _serial = serial();
    let state = state_with(vec![orphan(windowed_entry(1, None))]);
    let (waits, cleaned) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let (failed, queue_waits) = (
        SWAPCHAIN_IDLE_WAIT_FAILED.load(Ordering::Relaxed),
        SWAPCHAIN_RETIRE_QUEUE_WAITS.load(Ordering::Relaxed),
    );
    let cleanup = |_: SwapchainEntry| {
        cleaned.fetch_add(1, Ordering::Relaxed);
    };
    reclaim_without_drains(
        &state,
        judge(false),
        || {
            waits.fetch_add(1, Ordering::Relaxed);
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
        },
        cleanup,
    );
    assert_eq!((waits.load(Ordering::Relaxed), cleaned.load(Ordering::Relaxed)), (1, 0), "no retry loop, nothing destroyed");
    assert_eq!(retired_left(&state), [IdleWait::NotNeeded]);
    assert_eq!(SWAPCHAIN_IDLE_WAIT_FAILED.load(Ordering::Relaxed) - failed, 1);

    reclaim_without_drains(
        &state,
        judge(false),
        || {
            waits.fetch_add(1, Ordering::Relaxed);
            Ok(())
        },
        |_| {
            cleaned.fetch_add(1, Ordering::Relaxed);
        },
    );
    assert_eq!((waits.load(Ordering::Relaxed), cleaned.load(Ordering::Relaxed)), (2, 1));
    assert_eq!(SWAPCHAIN_RETIRE_QUEUE_WAITS.load(Ordering::Relaxed) - queue_waits, 2);
}

#[test]
fn concurrent_reclaim_schedules_one_idle_wait() {
    let _serial = serial();
    let state = state_with(vec![orphan(windowed_entry(1, None))]);
    let (waits, cleaned) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let (in_wait, release) = (Gate::new(), Gate::new());

    std::thread::scope(|scope| {
        scope.spawn(|| {
            let _open_on_exit = OpenOnDrop([&in_wait, &release]);
            reclaim_without_drains(
                &state,
                judge(false),
                || {
                    waits.fetch_add(1, Ordering::Relaxed);
                    in_wait.open();
                    release.wait();
                    Ok(())
                },
                |_| {
                    cleaned.fetch_add(1, Ordering::Relaxed);
                },
            );
        });
        scope.spawn(|| {
            let _open_on_exit = OpenOnDrop([&in_wait, &release]);
            in_wait.wait();
            assert_eq!(retired_left(&state), [IdleWait::Claimed], "the first caller holds the claim");
            reclaim_without_drains(
                &state,
                judge(false),
                || {
                    waits.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
                |_| {
                    cleaned.fetch_add(1, Ordering::Relaxed);
                },
            );
            assert_eq!(cleaned.load(Ordering::Relaxed), 0, "the claimed entry waits for the claimer's wait");
            release.open();
        });
    });
    assert_eq!(waits.load(Ordering::Relaxed), 1, "exactly one queue wait was scheduled");
    assert_eq!(cleaned.load(Ordering::Relaxed), 1);
    assert!(retired_left(&state).is_empty());
}

#[test]
fn a_swapchain_whose_successor_is_gone_is_claimed_like_one_without_a_successor() {
    let mut st = SwapchainState::new();
    let gone = SwapchainHandle::from_parts(7, 1);
    st.retired.push(Retired { successor: Some(gone), ..orphan(windowed_entry(1, None)) });
    let first = st.take_reclaimable(judge(false));
    assert!(first.ready.is_empty() && first.idle_claim.is_some());
    assert_eq!(st.retired[0].idle, IdleWait::Claimed);
    assert!(st.take_reclaimable(judge(false)).idle_claim.is_none(), "a claimed entry is never claimed again");
    assert!(st.settle_idle(Ok(()), upto(st.retire_seq)));
    assert_eq!(st.take_reclaimable(judge(false)).ready.len(), 1);
}

#[test]
fn staggered_orphans_share_one_queue_wait() {
    let _serial = serial();
    let state = state_with(vec![orphan(windowed_entry(1, None)), orphan(windowed_entry(2, None))]);
    let second_settled = AtomicBool::new(false);
    let (waits, cleaned) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let before = SWAPCHAIN_RETIRE_QUEUE_WAITS.load(Ordering::Relaxed);
    let pending = reclaim_without_drains(
        &state,
        |r, s| {
            let settled = r.entry.size.width == 1 || second_settled.load(Ordering::Relaxed);
            Blocker::of(settled, presentation_released(r, s, false))
        },
        || {
            waits.fetch_add(1, Ordering::Relaxed);
            second_settled.store(true, Ordering::Relaxed);
            Ok(())
        },
        |_| {
            cleaned.fetch_add(1, Ordering::Relaxed);
        },
    );
    assert!(!pending);
    assert_eq!((waits.load(Ordering::Relaxed), cleaned.load(Ordering::Relaxed)), (1, 2), "the second predecessor settled after the wait and needs none");
    assert_eq!(SWAPCHAIN_RETIRE_QUEUE_WAITS.load(Ordering::Relaxed) - before, 1);
}

#[test]
fn a_swapchain_retired_after_the_wait_started_gets_its_own_wait() {
    let _serial = serial();
    let state = state_with(vec![orphan(windowed_entry(1, None))]);
    let waits = AtomicUsize::new(0);
    let late = AtomicBool::new(true);
    reclaim_without_drains(
        &state,
        judge(false),
        || {
            waits.fetch_add(1, Ordering::Relaxed);
            if late.swap(false, Ordering::Relaxed) {
                state.lock().unwrap().push_retired(windowed_entry(2, None), None, false);
            }
            Ok(())
        },
        |_| {},
    );
    assert_eq!(waits.load(Ordering::Relaxed), 2, "a present queued before the late retire is not covered by the first wait");
    assert!(retired_left(&state).is_empty());
}

#[test]
fn a_failed_wait_covers_nobody() {
    let mut st = SwapchainState::new();
    st.push_retired(windowed_entry(1, None), None, false);
    st.push_retired(windowed_entry(2, None), None, false);
    st.retired[0].idle = IdleWait::Claimed;
    assert!(!st.settle_idle(Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY), upto(st.retire_seq)));
    assert!(st.retired.iter().all(|r| r.idle == IdleWait::NotNeeded));
    assert!(st.settle_idle(Ok(()), upto(1)));
    assert_eq!(st.retired.iter().map(|r| r.idle).collect::<Vec<_>>(), [IdleWait::Done, IdleWait::NotNeeded]);
}

fn undrained_entry(id: u32) -> SwapchainEntry {
    let mut e = windowed_entry(id, None);
    let timeline = e.chains[0].timeline;
    e.acquire_pool.push(AcquireSem { sem: sem(10), wait: AcquireWait::Undrained(timeline) });
    e
}

fn pool_judge<'a>(reached: &'a AtomicU64, lost: &'a AtomicBool) -> impl FnMut(&Retired, Option<&SwapchainEntry>) -> Blocker + 'a {
    move |r, s| {
        let value = reached.load(Ordering::Relaxed);
        let settled = pool_settled(&r.entry.acquire_pool, |_, v| v <= value, lost.load(Ordering::Relaxed));
        Blocker::of(settled, presentation_released(r, s, true))
    }
}

#[test]
fn a_failed_drain_submit_keeps_the_acquire_semaphore_alive_until_a_retry_lands() {
    let _serial = serial();
    let state = state_with(vec![orphan(undrained_entry(1))]);
    let (reached, lost) = (AtomicU64::new(0), AtomicBool::new(false));
    let cleaned = AtomicUsize::new(0);
    let cleanup = |_: SwapchainEntry| {
        cleaned.fetch_add(1, Ordering::Relaxed);
    };

    let pending = reclaim_with(&state, pool_judge(&reached, &lost), |_| false, || panic!("no wait"), cleanup);
    assert!(pending && cleaned.load(Ordering::Relaxed) == 0, "an unconsumed acquire signal must not be destroyed");
    let waits = state.lock().unwrap().retired[0].entry.acquire_pool[0].wait;
    assert!(matches!(waits, AcquireWait::Undrained(_)), "a failed retry is claimed again next time, got {waits:?}");

    let pending = reclaim_with(
        &state,
        pool_judge(&reached, &lost),
        |d| {
            assert_eq!((d.sem, d.value), (sem(10), 1));
            true
        },
        || panic!("no wait"),
        cleanup,
    );
    assert!(pending && cleaned.load(Ordering::Relaxed) == 0, "the drain is submitted but not yet complete");
    let st = state.lock().unwrap();
    let timeline = st.retired[0].entry.chains[0].timeline;
    assert_eq!(st.retired[0].entry.acquire_pool[0].wait, AcquireWait::After(timeline, 1));
    assert_eq!(st.retired[0].entry.chains[0].written, 1, "the chain counts the drain's signal");
    drop(st);

    reached.store(1, Ordering::Relaxed);
    let pending = reclaim_with(&state, pool_judge(&reached, &lost), |_| panic!("drained"), || panic!("no wait"), cleanup);
    assert!(!pending);
    assert_eq!(cleaned.load(Ordering::Relaxed), 1);
}

#[test]
fn a_lost_device_releases_an_undrained_acquire_semaphore() {
    let _serial = serial();
    let state = state_with(vec![orphan(undrained_entry(1))]);
    let (reached, lost) = (AtomicU64::new(0), AtomicBool::new(true));
    let cleaned = AtomicUsize::new(0);
    reclaim_with(&state, pool_judge(&reached, &lost), |_| false, || panic!("no wait"), |_| {
        cleaned.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(cleaned.load(Ordering::Relaxed), 1);
}

#[test]
fn a_claimed_drain_is_not_submitted_twice() {
    let mut st = SwapchainState::new();
    st.push_retired(undrained_entry(1), None, false);
    let first = st.pending_drains(None);
    assert_eq!(first.len(), 1);
    assert!(st.pending_drains(None).is_empty(), "a concurrent reclaim must not submit the same drain");
    st.settle_drains([(first[0], false)]);
    assert_eq!(st.pending_drains(None).len(), 1, "a failed submit is offered again");
}

#[test]
fn resize_preserves_old_swapchain_surface_across_surface_replacement() {
    let log = new_log();
    let mut slot = SurfaceSlot { surface: Some(logged_surface(&log, "a")), win32_hwnd: 1, lazy_win32: None, refused: None };
    let live = windowed_entry(1, slot.surface.clone());
    let predecessor = Predecessor::of(&live).expect("a windowed entry is a predecessor");
    let replaced = slot.swap_in(logged_surface(&log, "b"), 2);
    let newer = slot.surface.as_ref().unwrap().generation;
    assert_ne!(newer, predecessor.surface.generation);

    let picked = surface_for_build(Some(&predecessor), || panic!("a resize never resolves another surface")).unwrap().unwrap();
    assert_eq!(picked.generation, predecessor.surface.generation, "oldSwapchain is paired with its own surface");
    assert_eq!(predecessor.vk_swapchain, vk::SwapchainKHR::from_raw(1));
    let fresh = surface_for_build(None, || Ok(slot.surface.clone())).unwrap().unwrap();
    assert_eq!(fresh.generation, newer, "a first create takes the slot's current surface");
    assert!(Predecessor::of(&windowed_entry(2, None)).is_none());
    drop(replaced);
}

fn retired_on(surface: &SurfaceRef) -> Retired {
    orphan(windowed_entry(1, Some(Arc::clone(surface))))
}

#[test]
fn same_window_recreate_waits_for_the_retired_swapchain_cleanup() {
    let log = new_log();
    let (window, other) = (logged_surface(&log, "window"), logged_surface(&log, "other"));
    let generation = window.generation;
    let mut elsewhere = retired_on(&other);
    elsewhere.entry.size.width = 2;
    let state = Arc::new(state_with(vec![retired_on(&window), elsewhere]));
    let retired_done = Arc::new(Condvar::new());
    drop(window);
    let entered_cleanup = Arc::new(Gate::new());
    let release_cleanup = Arc::new(Gate::new());
    let cleanup_finished = Arc::new(AtomicBool::new(false));
    let wakes = Arc::new(AtomicUsize::new(0));

    let st_w = Arc::clone(&state);
    let cv_w = Arc::clone(&retired_done);
    let entered_w = Arc::clone(&entered_cleanup);
    let release_w = Arc::clone(&release_cleanup);
    let finished_w = Arc::clone(&cleanup_finished);
    let worker = std::thread::spawn(move || {
        let _open = OpenOnDrop([&entered_w, &release_w]);
        reclaim_with_notify(
            &st_w,
            Some(&cv_w),
            Some(generation),
            false,
            judge(true),
            |_| panic!("no drains"),
            |_| panic!("no queue wait"),
            |entry| {
                entered_w.open();
                release_w.wait();
                finished_w.store(true, Ordering::SeqCst);
                drop(entry);
            },
        );
    });

    entered_cleanup.wait();
    assert!(state.lock().unwrap().retired.iter().all(|r| r.entry.size.width != 1), "retired entry already popped");
    assert!(state.lock().unwrap().surface_busy(generation), "surface stays busy while cleanup runs");

    let release_t = Arc::clone(&release_cleanup);
    let st_c = Arc::clone(&state);
    let cv_c = Arc::clone(&retired_done);
    let wakes_c = Arc::clone(&wakes);
    let finished_c = Arc::clone(&cleanup_finished);
    let creator = std::thread::spawn(move || {
        let _open = OpenOnDrop([&release_t, &release_t]);
        wait_surface_retirement(
            &st_c,
            &cv_c,
            generation,
            Duration::from_secs(5),
            || {
                wakes_c.fetch_add(1, Ordering::SeqCst);
                release_t.open();
            },
            || false,
        )
        .expect("create succeeds once cleanup completes and signals retired_done");
        assert!(finished_c.load(Ordering::SeqCst), "create must not proceed before cleanup finishes");
    });

    worker.join().unwrap();
    creator.join().unwrap();
    assert_eq!(wakes.load(Ordering::SeqCst), 1);
    assert_eq!(state.lock().unwrap().retired.len(), 1, "another window's retirement is left alone");
    assert_eq!(seen(&log), ["surface-window"]);
}

#[test]
fn same_window_recreate_gives_up_after_its_budget_and_ignores_free_or_lost_cases() {
    let log = new_log();
    let window = logged_surface(&log, "window");
    let state = state_with(vec![retired_on(&window)]);
    let retired_done = Condvar::new();
    let wakes = AtomicUsize::new(0);
    let err = wait_surface_retirement(
        &state,
        &retired_done,
        window.generation,
        Duration::from_millis(30),
        || {
            wakes.fetch_add(1, Ordering::Relaxed);
        },
        || false,
    )
    .expect_err("a swapchain that never retires must fail the create, not hang it");
    assert!(err.to_string().contains("still retiring"), "{err}");
    assert_eq!(wakes.load(Ordering::Relaxed), 1);

    let lost = wait_surface_retirement(&state, &retired_done, window.generation, Duration::ZERO, || panic!("lost device skips wake"), || true);
    assert!(lost.is_ok(), "a lost device lets the create report its own error");
    let unrelated = logged_surface(&log, "unrelated");
    let free = wait_surface_retirement(&state, &retired_done, unrelated.generation, Duration::ZERO, || panic!("unrelated surface must not wake"), || false);
    assert!(free.is_ok());

    let mut successor_live = SwapchainState::new();
    let live = insert(&mut successor_live, entry(1, true));
    successor_live.push_retired(windowed_entry(1, Some(Arc::clone(&window))), Some(live), false);
    assert!(
        !successor_live.surface_busy(window.generation),
        "a retired swapchain with a live successor never frees the window by waiting"
    );
}

#[test]
fn surface_scoped_reclaim_never_waits_for_unrelated_surface_or_queue_idle() {
    let _serial = serial();
    let log = new_log();
    let (target, other) = (logged_surface(&log, "target"), logged_surface(&log, "other"));
    let state = state_with(vec![retired_on(&target), retired_on(&other)]);
    let cleaned = AtomicUsize::new(0);
    let pending = reclaim_with_notify(
        &state,
        None,
        Some(target.generation),
        false,
        judge(false),
        |_| panic!("no drains"),
        |_| panic!("bounded create path must never call vkQueueWaitIdle"),
        |_| {
            cleaned.fetch_add(1, Ordering::Relaxed);
        },
    );
    assert!(pending, "target orphan still awaits background queue-idle wait");
    assert_eq!(cleaned.load(Ordering::Relaxed), 0);
    assert_eq!(state.lock().unwrap().retired.len(), 2, "unrelated surface orphan stays untouched");
}

#[test]
fn idle_worker_does_not_poll_for_live_successor_presents() {
    let _serial = serial();
    let mut st = SwapchainState::new();
    let live = insert(&mut st, windowed_entry(2, None));
    st.push_retired(windowed_entry(1, None), Some(live), false);
    let state = Mutex::new(st);
    let pending = reclaim_with(&state, judge(false), |_| panic!("no drains"), || panic!("no queue wait for live successor"), |_| panic!("not ready"));
    assert!(!pending, "a retired swapchain blocked only on a live successor's presents must not arm timed wakes");
    assert_eq!(state.lock().unwrap().retired.len(), 1);
}
