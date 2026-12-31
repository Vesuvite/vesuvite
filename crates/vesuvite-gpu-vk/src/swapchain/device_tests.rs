use std::sync::mpsc::channel;

use super::*;
use crate::device::QueueTurn;
use crate::device_gate::require_device;
use crate::instance::VkInstance;
use crate::memory::MemoryManager;

const BOUND: Duration = Duration::from_secs(10);
const FORMAT: DxgiFormat = DxgiFormat::R8G8B8A8_UNORM;

/// One device of these tests at a time. NVIDIA's driver holds a lock of the whole process in vkDestroyDevice, so a device that ends beside a stalled one makes the other test's calls wait past [`BOUND`]. First in the tuple: it goes when the device is gone.
static TURN: Mutex<()> = Mutex::new(());

fn headless() -> Option<(std::sync::MutexGuard<'static, ()>, Arc<VkDevice>, Arc<SwapchainManager>)> {
    let turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let device = require_device(VkInstance::new(&[]).and_then(|instance| VkDevice::new(instance, &[])))?;
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), memory));
    let manager = SwapchainManager::new(Arc::clone(&device), resources, WindowSurfaceDesc::Headless).expect("manager");
    Some((turn, device, Arc::new(manager)))
}

/// Runs `body` on its own thread, so a deadlock or an endless GPU wait fails the test instead of hanging it.
fn bounded<T: Send + 'static>(what: &str, body: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let _ = tx.send(body());
    });
    rx.recv_timeout(BOUND).unwrap_or_else(|e| panic!("{what}: {e}"))
}

fn host_signal(device: &VkDevice, fence: FenceHandle, value: u64) {
    let semaphore = device.fence_semaphore(fence).expect("a live fence");
    let info = vk::SemaphoreSignalInfo::default().semaphore(semaphore).value(value);
    unsafe { device.raw.signal_semaphore(&info) }.expect("vkSignalSemaphore");
}

fn wait_reached(device: &VkDevice, fence: FenceHandle, value: u64) {
    let reached = device.fence_wait_cpu(fence, value, BOUND.as_nanos() as u64).expect("fence wait");
    assert!(reached, "the batch signalling {value} never finished");
}

fn distinct_queues(device: &VkDevice) -> Vec<QueueKind> {
    let owners = device.queue_owners();
    let kinds = [QueueKind::Graphics, QueueKind::Compute, QueueKind::Copy];
    kinds.into_iter().filter(|&kind| owners[kind as usize] == kind as usize).collect()
}

/// Leaves an unfinished batch on every `VkQueue`: any queue or device idle blocks until this drops.
struct StalledQueues {
    device: Arc<VkDevice>,
    gate: FenceHandle,
}

impl StalledQueues {
    fn stall(device: &Arc<VkDevice>) -> Self {
        let stalled = Self { device: Arc::clone(device), gate: device.create_fence(0).expect("gate fence") };
        for queue in distinct_queues(device) {
            let done = (device.create_fence(0).expect("done fence"), 1);
            let batch = Submit2 { waits: &[(stalled.gate, 1)], signals: &[done], ..Submit2::default() };
            device.submit_batch(device.reserve_batch(queue), &batch, Some(done)).expect("stalling batch");
        }
        stalled
    }
}

impl Drop for StalledQueues {
    fn drop(&mut self) {
        host_signal(&self.device, self.gate, 1);
    }
}

fn lock_queues(device: &VkDevice) -> Vec<QueueTurn<'_>> {
    distinct_queues(device).into_iter().map(|queue| device.queue_turn(queue)).collect()
}

fn graphics_submitted(device: &VkDevice) -> u64 {
    device.submitted_values()[QueueKind::Graphics as usize]
}

fn graphics_completed(device: &VkDevice) -> u64 {
    device.completed_values()[QueueKind::Graphics as usize]
}

/// An acquire semaphore as WSI leaves it: signalled, with nothing waiting on it yet.
fn signalled_semaphore(device: &VkDevice, core: &Core) -> vk::Semaphore {
    let sem = core.create_semaphores(1).expect("semaphore")[0];
    let done = (device.create_fence(0).expect("fence"), 1);
    let batch = Submit2 { signals: &[done], bin_signals: &[sem], ..Submit2::default() };
    device.submit_batch(device.reserve_batch(QueueKind::Graphics), &batch, Some(done)).expect("signal batch");
    wait_reached(device, done.0, 1);
    sem
}

/// A live headless swapchain whose first image holds an unconsumed acquire, so retiring it submits a drain.
fn swapchain_owing_a_drain(device: &VkDevice, manager: &SwapchainManager) -> SwapchainHandle {
    let sc = manager.create_swapchain(64, 64, FORMAT, false).expect("headless swapchain");
    let sem = signalled_semaphore(device, &manager.core);
    manager.core.lock_state().hold_image(sc, 0, sem).expect("hold image 0");
    sc
}

fn install_surface(manager: &SwapchainManager) -> Arc<AtomicBool> {
    let destroyed = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&destroyed);
    let surface = SurfaceGen::adopt(vk::SurfaceKHR::from_raw(42), move |_| flag.store(true, Ordering::Release));
    manager.core.surface.lock().unwrap().surface = Some(surface);
    destroyed
}

/// Runs the real teardown with every queue locked and busy, as `shutdown_quiesced` holds them.
fn teardown_under_queue_locks(device: &Arc<VkDevice>, manager: &Arc<SwapchainManager>) -> bool {
    let submitted = device.submitted_values();
    let turns = lock_queues(device);
    let manager = Arc::clone(manager);
    let destroyed = bounded("destroy_vk_children took a queue lock or idled", move || manager.destroy_vk_children());
    drop(turns);
    assert_eq!(device.submitted_values(), submitted, "the final teardown submits nothing");
    destroyed
}

#[test]
fn the_final_teardown_under_the_queue_locks_leaves_unsettled_swapchains_alone() {
    let Some((_turn, device, manager)) = headless() else { return };
    swapchain_owing_a_drain(&device, &manager);
    let size = SwapchainSize { width: 64, height: 64, format: FORMAT, hdr10: false };
    let reclaimable = manager.core.build_headless_swapchain(super::rebuild::Want { size, wish: 0 }).expect("retired swapchain");
    manager.core.lock_state().push_retired(reclaimable, None, false);
    let surface_destroyed = install_surface(&manager);
    let stalled = StalledQueues::stall(&device);

    assert!(!teardown_under_queue_locks(&device, &manager), "unsettled swapchains on a live device block the teardown");
    let (live, retired, held) = {
        let st = manager.core.lock_state();
        (st.table.values().count(), st.retired.len(), st.table.values().any(|e| e.chains[0].held.is_some()))
    };
    assert_eq!((live, retired), (1, 1), "nothing is retired and nothing is reclaimed");
    assert!(held, "the unconsumed acquire is not drained");
    assert!(!surface_destroyed.load(Ordering::Acquire), "the surface outlives its unsettled swapchains");
    drop(stalled);
}

#[test]
fn the_final_teardown_under_the_queue_locks_destroys_a_settled_surface() {
    let Some((_turn, device, manager)) = headless() else { return };
    let surface_destroyed = install_surface(&manager);
    let stalled = StalledQueues::stall(&device);
    assert!(teardown_under_queue_locks(&device, &manager));
    assert!(surface_destroyed.load(Ordering::Acquire));
    assert!(teardown_under_queue_locks(&device, &manager), "a repeated teardown stays settled");
    drop(stalled);
}

#[test]
fn the_final_teardown_of_a_lost_device_destroys_every_entry_under_the_queue_locks() {
    let Some((_turn, device, manager)) = headless() else { return };
    swapchain_owing_a_drain(&device, &manager);
    let surface_destroyed = install_surface(&manager);
    let stalled = StalledQueues::stall(&device);
    device.diag.mark_device_lost();
    assert!(teardown_under_queue_locks(&device, &manager), "a lost device has nothing left to wait for");
    assert!(manager.core.lock_state().wsi_settled());
    assert!(surface_destroyed.load(Ordering::Acquire));
    drop(stalled);
}

#[test]
fn destroying_and_resizing_swapchains_never_idles_a_busy_device() {
    let Some((_turn, device, manager)) = headless() else { return };
    let owing = swapchain_owing_a_drain(&device, &manager);
    let submitted = graphics_submitted(&device);
    let stalled = StalledQueues::stall(&device);
    {
        let manager = Arc::clone(&manager);
        bounded("a swapchain destroy or resize idled the device", move || {
            manager.destroy_swapchain(owing);
            let sc = manager.create_swapchain(64, 64, FORMAT, false).expect("create");
            let (image, _) = manager.acquire_next(sc).expect("acquire");
            manager.present(sc, image, false, 1).expect("present");
            manager.resize_swapchain(sc, 128, 128, FORMAT, false).expect("resize");
            manager.destroy_swapchain(sc);
        });
    }
    assert_eq!(graphics_submitted(&device), submitted + 2, "the stalling batch and one tracked drain");
    drop(stalled);
    let idling = Arc::clone(&device);
    bounded("the released device never went idle", move || idling.wait_idle());
    manager.core.reclaim();
    assert!(manager.core.lock_state().wsi_settled(), "the drained swapchain is freed once its drain finished");
}

#[test]
fn an_acquire_drain_is_a_tracked_batch() {
    let Some((_turn, device, manager)) = headless() else { return };
    let core = &manager.core;
    let sem = signalled_semaphore(&device, core);
    let timeline = device.create_fence(0).expect("timeline");
    let submitted = graphics_submitted(&device);
    assert!(core.submit_drain(sem, timeline, 1));
    assert_eq!(graphics_submitted(&device), submitted + 1, "the drain has a serial in the fence book");
    wait_reached(&device, timeline, 1);
    assert_eq!(graphics_completed(&device), submitted + 1, "the drain's timeline signal completes its serial");
    core.destroy_semaphores(&[sem]);
}

#[test]
fn a_present_submit_is_a_tracked_batch_until_its_timeline_signal() {
    let Some((_turn, device, manager)) = headless() else { return };
    let core = &manager.core;
    let present_sem = core.create_semaphores(1).expect("present semaphore")[0];
    let timeline = device.create_fence(0).expect("timeline");
    let plan = PresentPlan {
        swapchain: SwapchainHandle::from_parts(0, 1),
        vk_swapchain: vk::SwapchainKHR::null(),
        image_index: 0,
        acquire_wait: None,
        timeline,
        wait_value: 1,
        signal_value: 2,
        present_sem,
        present_fence: vk::Fence::null(),
        present_id: 0,
        transition: None,
        shows: vesuvite_gpu_abi::Shows::Uncounted,
        queue: QueueKind::Graphics,
        on_its_way: Default::default(),
    };
    let submitted = graphics_submitted(&device);
    core.submit_present(&plan, None).expect("present submit");
    let (queued, finished_early) = (graphics_submitted(&device), graphics_completed(&device) > submitted);
    host_signal(&device, timeline, 1);
    assert_eq!(queued, submitted + 1, "the present has a serial in the fence book");
    assert!(!finished_early, "the serial stays in flight while the present still waits its writer");
    wait_reached(&device, timeline, 2);
    assert_eq!(graphics_completed(&device), submitted + 1, "the present's timeline signal completes its serial");
    core.destroy_semaphores(&[present_sem]);
}

#[test]
fn a_rejected_swapchain_submit_gives_its_serial_back() {
    let Some((_turn, device, manager)) = headless() else { return };
    let submitted = graphics_submitted(&device);
    assert!(!manager.core.submit_drain(vk::Semaphore::null(), FenceHandle::from_parts(u32::MAX, 1), 1));
    assert_eq!(graphics_submitted(&device), submitted + 1);
    assert_eq!(graphics_completed(&device), submitted + 1, "a cancelled serial never blocks the queue's line");
}

#[test]
fn the_card_writes_when_it_was_through_and_our_clock_agrees() {
    let Some((_turn, device, manager)) = headless() else { return };
    let core = &manager.core;
    let done = core.card_done().expect("timeline");
    // Each slot is used again and again.
    for mark in 1..=50 {
        let Some(stamp) = core.stamp(mark) else { panic!("no time is written: {:?}", core.card_clock.missing()) };
        let gate = device.create_fence(0).expect("gate");
        let signal = (done, mark);
        let batch = Submit2 { cmd_bufs: &[stamp], waits: &[(gate, 1)], signals: &[signal], ..Submit2::default() };
        device.submit_batch(device.reserve_batch(QueueKind::Graphics), &batch, Some(signal)).expect("stamped batch");
        let opened = Instant::now();
        host_signal(&device, gate, 1);
        wait_reached(&device, done, mark);
        let heard = Instant::now();
        let time = core.card_time(mark).expect("the card's time");
        let slack = Duration::from_millis(1);
        assert!(time + slack >= opened && time <= heard + slack, "{mark}: {:?} behind the start, heard of after {:?}", time.saturating_duration_since(opened), heard - opened);
        assert_eq!(core.card_time(mark), None, "a time is read once");
    }
    // Sixteen under way at most, and those that never went to the card are free again.
    let marks: Vec<u64> = (100..120).filter(|&mark| core.stamp(mark).is_some()).collect();
    assert_eq!(marks.len(), 16);
    let refused = BackendError::OutOfMemory("a submit of the test's".into());
    marks.into_iter().for_each(|mark| core.unstamp(mark, &refused));
    assert!(core.stamp(200).is_some());
    core.unstamp(200, &refused);
    println!("STAMPS 50 batches on {}", device.instance.device_name);
}

#[test]
fn nothing_is_destroyed_while_a_batch_that_writes_its_time_is_under_way() {
    let Some((_turn, device, manager)) = headless() else { return };
    let core = &manager.core;
    let done = core.card_done().expect("timeline");
    let gate = device.create_fence(0).expect("gate");
    let stamp = core.stamp(1).expect("a slot");
    let batch = Submit2 { cmd_bufs: &[stamp], waits: &[(gate, 1)], signals: &[(done, 1)], ..Submit2::default() };
    device.submit_batch(device.reserve_batch(QueueKind::Graphics), &batch, Some((done, 1))).expect("stamped batch");
    // Its picture may have been refused and its swapchain be long gone: nobody reads the time any more.
    let early = (core.stamps_over(), manager.destroy_vk_children());
    host_signal(&device, gate, 1);
    wait_reached(&device, done, 1);
    assert_eq!(early, (false, false));
    assert!(core.stamps_over() && manager.destroy_vk_children());
    assert!(core.stamp(2).is_none(), "none is made anew behind the end");
    println!("STAMPS kept until over on {}", device.instance.device_name);
}
