use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

use crate::reclaim::Reclaimed;

use vesuvite_gpu_abi::{
    AccelStructHandle, BackendResult, BufferId, CmdListHandle, CopyBufferRegion, DeviceCapabilities, DxgiFormat,
    FenceHandle, HeapId, HostBackend, ImageId, MemoryKind, MemoryPool, PipelineId, PlacedSubresourceFootprint,
    QueueKind, SwapchainHandle,
};

mod hang_report;
pub(crate) mod micro_capture;
pub(crate) mod war_diag;
#[allow(unused_imports)]
pub(crate) use war_diag::{WarKind, WarSpace, note_war_title_write, note_war_write};

mod stats;
#[allow(unused_imports)]
pub use stats::*;

mod copy_plan;
#[allow(unused_imports)]
pub use copy_plan::*;

mod card_fills;
mod copy_spans;
#[allow(unused_imports)]
pub(crate) use card_fills::CardFill;
pub use copy_spans::*;

mod probes;
#[allow(unused_imports)]
pub use probes::*;

#[cfg(windows)]
pub mod win32_window;
#[cfg(windows)]
#[allow(unused_imports)]
pub use win32_window::attach_title_window;

mod sync_cfg;
#[allow(unused_imports)]
pub use sync_cfg::*;

mod access_summary;

#[cfg(target_os = "linux")]
mod slow_frame;

mod ring;
#[allow(unused_imports)]
pub use ring::*;

#[derive(Default)]
pub(super) struct JournalGate {
    pub(super) terminal_failed: bool,
}

#[cfg(test)]
pub(crate) mod test_gate {
    use std::cell::RefCell;
    use std::sync::{Arc, Barrier, Condvar, Mutex};

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Site {
        Staging,
        StagingBracket,
        AfterSubmitBeforeAccept,
        BeforeAsyncEnqueue,
        FgAfterAcceptBeforeFencePublish,
        BeforeReleaseShutdownRetirement,
        BeforeFinishInline,
        AfterFinishInlineAdmit,
        AfterMicroCaptureProducerAdmit,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum SignalSite {
        FlushWait,
        MicroCaptureWaitBackendOpsIdle,
    }

    #[derive(Default)]
    struct Hooks {
        staging: Option<(Arc<Barrier>, Arc<Barrier>)>,
        staging_bracket: Option<(Arc<Barrier>, Arc<Barrier>)>,
        after_submit_before_accept: Option<(Arc<Barrier>, Arc<Barrier>)>,
        before_async_enqueue: Option<(Arc<Barrier>, Arc<Barrier>)>,
        fg_after_accept_before_fence_publish: Option<(Arc<Barrier>, Arc<Barrier>)>,
        before_release_shutdown_retirement: Option<(Arc<Barrier>, Arc<Barrier>)>,
        before_finish_inline: Option<(Arc<Barrier>, Arc<Barrier>)>,
        after_finish_inline_admit: Option<(Arc<Barrier>, Arc<Barrier>)>,
        after_micro_capture_producer_admit: Option<(Arc<Barrier>, Arc<Barrier>)>,
        flush_wait: Option<Arc<(Mutex<bool>, Condvar)>>,
        micro_capture_wait_backend_ops_idle: Option<Arc<(Mutex<bool>, Condvar)>>,
    }

    thread_local! {
        static HOOKS: RefCell<Hooks> = RefCell::new(Hooks::default());
    }

    pub(crate) struct Guard {
        site: Site,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            HOOKS.with(|h| {
                let mut hooks = h.borrow_mut();
                match self.site {
                    Site::Staging => hooks.staging = None,
                    Site::StagingBracket => hooks.staging_bracket = None,
                    Site::AfterSubmitBeforeAccept => hooks.after_submit_before_accept = None,
                    Site::BeforeAsyncEnqueue => hooks.before_async_enqueue = None,
                    Site::FgAfterAcceptBeforeFencePublish => hooks.fg_after_accept_before_fence_publish = None,
                    Site::BeforeReleaseShutdownRetirement => hooks.before_release_shutdown_retirement = None,
                    Site::BeforeFinishInline => hooks.before_finish_inline = None,
                    Site::AfterFinishInlineAdmit => hooks.after_finish_inline_admit = None,
                    Site::AfterMicroCaptureProducerAdmit => hooks.after_micro_capture_producer_admit = None,
                }
            });
        }
    }

    pub(crate) struct SignalGuard {
        site: SignalSite,
    }

    impl Drop for SignalGuard {
        fn drop(&mut self) {
            HOOKS.with(|h| {
                let mut hooks = h.borrow_mut();
                match self.site {
                    SignalSite::FlushWait => hooks.flush_wait = None,
                    SignalSite::MicroCaptureWaitBackendOpsIdle => {
                        hooks.micro_capture_wait_backend_ops_idle = None;
                    }
                }
            });
        }
    }

    pub(crate) fn arm(site: Site, arrived: Arc<Barrier>, resume: Arc<Barrier>) -> Guard {
        HOOKS.with(|h| {
            let mut hooks = h.borrow_mut();
            match site {
                Site::Staging => hooks.staging = Some((arrived, resume)),
                Site::StagingBracket => hooks.staging_bracket = Some((arrived, resume)),
                Site::AfterSubmitBeforeAccept => hooks.after_submit_before_accept = Some((arrived, resume)),
                Site::BeforeAsyncEnqueue => hooks.before_async_enqueue = Some((arrived, resume)),
                Site::FgAfterAcceptBeforeFencePublish => {
                    hooks.fg_after_accept_before_fence_publish = Some((arrived, resume));
                }
                Site::BeforeReleaseShutdownRetirement => {
                    hooks.before_release_shutdown_retirement = Some((arrived, resume));
                }
                Site::BeforeFinishInline => {
                    hooks.before_finish_inline = Some((arrived, resume));
                }
                Site::AfterFinishInlineAdmit => {
                    hooks.after_finish_inline_admit = Some((arrived, resume));
                }
                Site::AfterMicroCaptureProducerAdmit => {
                    hooks.after_micro_capture_producer_admit = Some((arrived, resume));
                }
            }
        });
        Guard { site }
    }

    pub(crate) fn arm_signal(site: SignalSite, sig: Arc<(Mutex<bool>, Condvar)>) -> SignalGuard {
        HOOKS.with(|h| {
            let mut hooks = h.borrow_mut();
            match site {
                SignalSite::FlushWait => hooks.flush_wait = Some(sig),
                SignalSite::MicroCaptureWaitBackendOpsIdle => {
                    hooks.micro_capture_wait_backend_ops_idle = Some(sig);
                }
            }
        });
        SignalGuard { site }
    }

    pub(crate) fn pause(site: Site) {
        let pair = HOOKS.with(|h| {
            let mut hooks = h.borrow_mut();
            match site {
                Site::Staging => hooks.staging.take(),
                Site::StagingBracket => hooks.staging_bracket.take(),
                Site::AfterSubmitBeforeAccept => hooks.after_submit_before_accept.take(),
                Site::BeforeAsyncEnqueue => hooks.before_async_enqueue.take(),
                Site::FgAfterAcceptBeforeFencePublish => hooks.fg_after_accept_before_fence_publish.take(),
                Site::BeforeReleaseShutdownRetirement => hooks.before_release_shutdown_retirement.take(),
                Site::BeforeFinishInline => hooks.before_finish_inline.take(),
                Site::AfterFinishInlineAdmit => hooks.after_finish_inline_admit.take(),
                Site::AfterMicroCaptureProducerAdmit => hooks.after_micro_capture_producer_admit.take(),
            }
        });
        if let Some((arrived, resume)) = pair {
            arrived.wait();
            resume.wait();
        }
    }

    pub(crate) fn signal(site: SignalSite) {
        let sig = HOOKS.with(|h| {
            let mut hooks = h.borrow_mut();
            match site {
                SignalSite::FlushWait => hooks.flush_wait.take(),
                SignalSite::MicroCaptureWaitBackendOpsIdle => {
                    hooks.micro_capture_wait_backend_ops_idle.take()
                }
            }
        });
        if let Some(sig) = sig {
            let (mu, cv) = &*sig;
            *mu.lock().unwrap_or_else(|e| e.into_inner()) = true;
            cv.notify_all();
        }
    }
}

pub(crate) struct Host {
    backend: &'static dyn HostBackend,
    caps: DeviceCapabilities,
    sync_config: SyncConfig,
    fence: FenceHandle,
    fence_value: AtomicU64,
    copy_fence: FenceHandle,
    copy_fence_value: AtomicU64,
    gfx_submitted_value: AtomicU64,
    gfx_waited_copy: AtomicU64,
    sparse_fence_value: AtomicU64,
    sparse_waited_by_copy: AtomicU64,
    present_seq: AtomicU64,
    swapchain: Mutex<Option<SwapchainState>>,
    retired_cmd_lists: Mutex<RetiredCmdQueue<crate::reclaim::Retired>>,
    retired_copy_cmd_lists: Mutex<RetiredCmdQueue<OwnedBuffer>>,
    retired_pending: AtomicUsize,
    last_copy_submit: Mutex<Option<SubmittedFence>>,
    helper_pool: Arc<Mutex<HelperPool>>,
    last_queue: Mutex<(Option<QueueKind>, bool)>,
    submit_lock: Mutex<()>,
    execute_lock: Mutex<()>,
    in_flight: Arc<Mutex<InFlightQueue>>,
    in_flight_notify: Arc<Condvar>,
    reap_lock: Mutex<()>,
    reaped_fence: AtomicU64,
    card_send_seq: AtomicU64,
    card_send_submitted: AtomicU64,
    card_ring: Mutex<Option<CardUploadRing>>,
    present_pool: Mutex<PresentPool>,
    submit_worker: OnceLock<SubmitWorker>,
    shutting_down: AtomicBool,
    reaper_threads: Mutex<ReaperThreads>,
    hang_latch: Arc<vesuvite_gpu_abi::HangLatch>,
    journal_gate: Arc<Mutex<JournalGate>>,
    terminal_failed_hint: Arc<AtomicBool>,
    micro_capture: Arc<micro_capture::MicroCaptureHub>,
    #[cfg(test)]
    test_failure_hook: Arc<Mutex<Option<Arc<dyn Fn(&str) + Send + Sync>>>>,
    #[cfg(test)]
    test_skip_terminal_latch: Arc<AtomicBool>,
}

impl Host {
    fn create() -> Option<Self> {
        let backend = crate::backend::backend()?;
        let host = Self::create_with_backend(backend)?;
        crate::pipeline::prepare_host();
        crate::workers::count();
        crate::backend::register_shutdown_quiesce(quiesce_for_shutdown);
        Some(host)
    }

    pub(super) fn create_with_backend(backend: &'static dyn HostBackend) -> Option<Self> {
        micro_capture::install_recorder_hook();
        // Its 0 shows in the summary at the end.
        crate::shadow::NOTE_OUTLIVED.register();
        let caps = backend.capabilities();
        let hang_latch = Arc::new(vesuvite_gpu_abi::HangLatch::new());
        let descriptor_slots = backend.descriptor_frame_count();
        let sync_config = resolve_sync_config(
            frame_latency_env(),
            Some(sync_mode()),
            descriptor_slots,
            capture_world_on(),
            sync_submit_on(),
        );
        let fence = match backend.create_fence(0) {
            Ok(f) => f,
            Err(e) => {
                tracing::error!(error = %e, "host: failed to create timeline fence");
                return None;
            }
        };
        let copy_fence = match backend.create_fence(0) {
            Ok(f) => f,
            Err(e) => {
                backend.destroy_fence(fence);
                tracing::error!(error = %e, "host: failed to create copy timeline fence");
                return None;
            }
        };
        tracing::info!(
            descriptor_slots,
            frame_latency = sync_config.frame_latency,
            sync_backs = sync_config.sync_backs,
            sync_mapped = sync_config.sync_mapped,
            "host: Vulkan frame pacing configured"
        );
        Some(Host {
            backend,
            caps,
            sync_config,
            fence,
            fence_value: AtomicU64::new(0),
            copy_fence,
            copy_fence_value: AtomicU64::new(0),
            gfx_submitted_value: AtomicU64::new(0),
            gfx_waited_copy: AtomicU64::new(0),
            sparse_fence_value: AtomicU64::new(0),
            sparse_waited_by_copy: AtomicU64::new(0),
            present_seq: AtomicU64::new(0),
            swapchain: Mutex::new(None),
            retired_cmd_lists: Mutex::new(RetiredCmdQueue::default()),
            retired_copy_cmd_lists: Mutex::new(RetiredCmdQueue::default()),
            retired_pending: AtomicUsize::new(0),
            last_copy_submit: Mutex::new(None),
            helper_pool: Arc::new(Mutex::new(HelperPool::default())),
            last_queue: Mutex::new((None, false)),
            submit_lock: Mutex::new(()),
            execute_lock: Mutex::new(()),
            in_flight: Arc::new(Mutex::new(InFlightQueue::default())),
            in_flight_notify: Arc::new(Condvar::new()),
            reap_lock: Mutex::new(()),
            reaped_fence: AtomicU64::new(0),
            card_send_seq: AtomicU64::new(0),
            card_send_submitted: AtomicU64::new(0),
            card_ring: Mutex::new(None),
            present_pool: Mutex::new(PresentPool::default()),
            submit_worker: OnceLock::new(),
            shutting_down: AtomicBool::new(false),
            reaper_threads: Mutex::new(ReaperThreads::default()),
            hang_latch: Arc::clone(&hang_latch),
            journal_gate: Arc::new(Mutex::new(JournalGate::default())),
            terminal_failed_hint: Arc::new(AtomicBool::new(false)),
            micro_capture: Arc::new(micro_capture::MicroCaptureHub::new(
                micro_capture::MAX_GPU_STAGING_POOL_BYTES,
                hang_latch,
            )),
            #[cfg(test)]
            test_failure_hook: Arc::new(Mutex::new(None)),
            #[cfg(test)]
            test_skip_terminal_latch: Arc::new(AtomicBool::new(false)),
        })
    }

    pub(super) fn is_terminal_failed_locked(&self) -> bool {
        self.journal_gate.lock().unwrap_or_else(|e| e.into_inner()).terminal_failed
    }

    pub(super) fn accept_layout_through(&self, txn: &mut crate::resource::LayoutTxn, phase: u32) -> bool {
        let gate = self.journal_gate.lock().unwrap_or_else(|e| e.into_inner());
        if gate.terminal_failed {
            return false;
        }
        txn.accept_through(phase);
        true
    }

    #[cfg(test)]
    pub(crate) fn all_reaped_for_test(&self) -> bool {
        self.reaped_fence.load(Ordering::Acquire) >= self.fence_value.load(Ordering::Acquire)
    }

    /// As when the device is lost or the submit worker fails.
    #[cfg(test)]
    pub(crate) fn fails_for_test(&self) {
        self.journal_gate.lock().unwrap_or_else(|e| e.into_inner()).mark_terminal_failed(&self.terminal_failed_hint);
    }

    #[cfg(test)]
    pub(super) fn set_test_failure_hook(&self, cb: impl Fn(&str) + Send + Sync + 'static) {
        *self.test_failure_hook.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(cb));
    }

    #[cfg(test)]
    pub(super) fn set_test_skip_terminal_latch(&self, skip: bool) {
        self.test_skip_terminal_latch.store(skip, Ordering::Release);
    }

    pub(crate) fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::Acquire)
    }

    pub(super) fn has_pending_retired(&self) -> bool {
        self.retired_pending.load(Ordering::Acquire) > 0
    }

    pub(crate) fn quiesce_for_shutdown(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
        self.micro_capture.begin_shutdown();
        let of_the_process = host_if_initialized().is_some_and(|host| std::ptr::eq(host, self));
        let framegen_closed = !of_the_process || crate::dlssfg::close();
        // They serve the process's host alone.
        if of_the_process {
            crate::workers::stop();
            crate::draw::records_report::judge();
            crate::packets::check::report();
            crate::list::releases::finish();
        }
        {
            let _submit_barrier = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        }
        if let Some(worker) = self.submit_worker.get() {
            worker.shutdown();
        }
        // The thread that opens them has ended.
        helper_lists::end_ahead(&self.helper_pool, self.backend);
        let (reaper, late_wait) = {
            let mut threads = self.reaper_threads.lock().unwrap_or_else(|e| e.into_inner());
            threads.closed = true;
            (threads.reaper.take(), threads.late_wait.take())
        };
        {
            let _q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        }
        self.in_flight_notify.notify_all();
        {
            let mut poked = LATE_POKE.0.lock().unwrap_or_else(|e| e.into_inner());
            *poked = true;
        }
        LATE_POKE.1.notify_all();
        let me = std::thread::current().id();
        if let Some(handle) = reaper
            && handle.thread().id() != me
        {
            let _ = handle.join();
        }
        if let Some(handle) = late_wait
            && handle.thread().id() != me
        {
            let _ = handle.join();
        }
        self.micro_capture.wait_backend_ops_idle();
        self.micro_capture.shutdown_publisher();
        let confirmed_lost = self.confirmed_device_lost();
        if !confirmed_lost {
            self.backend.wait_idle();
        }
        if !framegen_closed && !crate::dlssfg::close() {
            tracing::error!("host: a present still has the turn of frame generation at the shutdown; its lists, pictures and feature are kept");
        }
        self.drain_for_shutdown(!self.hang_latch.lost_latched());
        crate::reclaim::shutdown_drop_worker();
        self.finalize_micro_capture_shutdown(confirmed_lost);
    }

    #[cfg(test)]
    pub(crate) fn micro_capture_hub(&self) -> &Arc<micro_capture::MicroCaptureHub> {
        &self.micro_capture
    }

    pub(crate) fn try_allocate_micro_capture_staging_admitted(
        &self,
        op_guard: &micro_capture::BackendOpGuard,
        backend: &'static dyn HostBackend,
        size_bytes: u64,
    ) -> Result<Arc<micro_capture::StagingLease>, micro_capture::StagingAllocError> {
        self.poll_quarantined_micro_capture_staging();
        self.micro_capture.try_allocate_staging(op_guard, backend, size_bytes)
    }

    pub(crate) fn try_allocate_micro_capture_staging(
        &self,
        backend: &'static dyn HostBackend,
        size_bytes: u64,
    ) -> Option<Arc<micro_capture::StagingLease>> {
        let op_guard = self.micro_capture.try_enter_backend_op()?;
        self.try_allocate_micro_capture_staging_admitted(&op_guard, backend, size_bytes)
            .ok()
    }

    pub(crate) fn backend(&self) -> &'static dyn HostBackend {
        self.backend
    }

    pub(crate) fn caps(&self) -> DeviceCapabilities {
        self.caps
    }

    pub(crate) fn is_amd(&self) -> bool {
        self.caps.is_amd
    }

    pub(crate) fn is_discrete_nvidia(&self) -> bool {
        self.caps.is_nvidia && self.adapter_memory() > 0
    }

    pub(crate) fn is_nvidia_blackwell(&self) -> bool {
        false
    }

    pub(crate) fn nvidia_driver_version(&self) -> Option<u32> {
        None
    }

    /// The card's own memory, all of it: not the budget, which moves with what other programs hold.
    pub(crate) fn adapter_memory(&self) -> u64 {
        self.backend.video_memory_info().map_or(0, |info| info.local_avail_res)
    }

    pub(crate) fn mesh_shaders(&self) -> bool {
        self.caps.mesh_shaders
    }

    pub(crate) fn depth_bounds(&self) -> bool {
        self.caps.depth_bounds
    }

    /// Releases `item` once every list live now has ended and every queue ran the batches submitted now (`reclaim::HOST`).
    fn retire_reclaimed(&self, item: Reclaimed) {
        if self.is_shutting_down() {
            return;
        }
        let reaped = {
            let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
            if self.is_shutting_down() {
                return;
            }
            crate::reclaim::HOST.retire_now(self.backend.submitted_values(), [item])
        };
        crate::reclaim::release(reaped.ready);
    }

    pub(crate) fn retire_buffer(&self, id: BufferId) {
        self.retire_reclaimed(Reclaimed::Buffer(id));
    }

    pub(crate) fn retire_image(&self, id: ImageId) {
        self.retire_reclaimed(Reclaimed::Image(id));
    }

    pub(crate) fn retire_accel_struct(&self, handle: AccelStructHandle) {
        self.retire_reclaimed(Reclaimed::AccelStruct(handle));
    }

    pub(crate) fn retire_heap(&self, id: HeapId) {
        self.retire_reclaimed(Reclaimed::Heap(id));
    }

    pub(crate) fn retire_pipeline(&self, id: PipelineId) {
        if !self.is_shutting_down()
            && let Some(probe_pid) = self.micro_capture.take_probe_pipeline(id.raw())
        {
            self.retire_reclaimed(Reclaimed::Pipeline(probe_pid));
        }
        self.retire_reclaimed(Reclaimed::Pipeline(id));
    }

    pub(super) fn retire_probe_pipeline_id(&self, probe_pid: PipelineId) {
        self.retire_reclaimed(Reclaimed::Pipeline(probe_pid));
    }

    pub(super) fn sync_probe_session(&self, session_id: u64) {
        self.micro_capture.reset_probe_session(session_id);
    }

    pub(super) fn drain_deferred_probe_pipelines(&self) {
        if self.is_shutting_down() {
            return;
        }
        for probe_pid in self.micro_capture.take_deferred_probe_pipelines() {
            self.retire_reclaimed(Reclaimed::Pipeline(probe_pid));
        }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        // The publisher and the pair book hold staging leases, which can only be freed before the pool is.
        self.micro_capture.shutdown_publisher();
        self.finalize_micro_capture_on_drop();
    }
}

mod helper_lists;
use helper_lists::HelperPool;

mod reap;
#[allow(unused_imports)]
pub use reap::*;

mod submit;
#[allow(unused_imports)]
pub use submit::*;

mod copy_sends;
#[allow(unused_imports)]
pub use copy_sends::*;

mod copy_queue;
#[allow(unused_imports)]
pub use copy_queue::*;

mod side_sends;
mod first_fill;
mod view_records;
#[cfg(test)]
mod view_cost_tests;
#[allow(unused_imports)]
pub use side_sends::*;

mod execute;
pub(crate) mod prep_cpu;
#[allow(unused_imports)]
pub use execute::*;

mod present;
#[allow(unused_imports)]
pub use present::*;

mod device_memory;
mod mapped_card;
#[allow(unused_imports)]
pub use device_memory::*;

static HOST: OnceLock<Option<Host>> = OnceLock::new();

pub(crate) fn host_if_initialized() -> Option<&'static Host> {
    HOST.get().and_then(Option::as_ref)
}

pub(crate) fn quiesce_for_shutdown() {
    crate::descriptor::cardrec::report::report_end();
    crate::draw::records_report::report_end();
    if let Some(h) = host_if_initialized() {
        if crate::descriptor::cardrec::patch::check_on() {
            let _ = h.check_view_records();
        }
        h.quiesce_for_shutdown();
    }
    crate::loopreport::end();
}

pub(crate) fn host() -> Option<&'static Host> {
    HOST.get_or_init(Host::create).as_ref()
}

enum LinuxStep {
    Copy(usize, usize, usize),
    Fill(usize, usize, usize),
    Refresh(Arc<crate::shadow::Shadow>, usize, usize, crate::askwhy::Ask),
    Exact(Arc<crate::shadow::Shadow>, usize, usize, crate::askwhy::Ask),
    GpuWrite(Arc<crate::shadow::Shadow>, usize, usize),
}

/// `name` kept for the run, the same one for every caller: a list notes pipelines by it and counts nothing, so no two threads that record the same programs meet at a counter. The title's programs are some thousands; past [`MOST_NAMES`] all share one name (said once).
pub(crate) fn kept_pipeline_name(name: &str) -> &'static str {
    static KEPT: OnceLock<std::sync::RwLock<FastSet<&'static str>>> = OnceLock::new();
    const MOST_NAMES: usize = 65_536;
    const MANY: &str = "(a pipeline past the names kept)";
    let kept = KEPT.get_or_init(|| std::sync::RwLock::new(FastSet::default()));
    if let Some(&known) = kept.read().unwrap_or_else(|e| e.into_inner()).get(name) {
        return known;
    }
    let mut kept = kept.write().unwrap_or_else(|e| e.into_inner());
    if let Some(&known) = kept.get(name) {
        return known;
    }
    if kept.len() >= MOST_NAMES {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(MOST_NAMES, name, "command lists name no more pipelines: from this one on they share one name"));
        return MANY;
    }
    let known: &'static str = Box::leak(name.into());
    kept.insert(known);
    known
}

pub(crate) struct HeldCopySet {
    copies: Box<[Arc<crate::shadow::Shadow>]>,
    #[cfg(not(feature = "diagnostics"))]
    uploaded: Box<[usize]>,
    /// Those in an arena over title memory: each list that holds the set stamps them, and has no other business with the copies one by one.
    in_arenas: Box<[usize]>,
    read_in_stamped: AtomicU64,
}

impl HeldCopySet {
    pub(crate) fn new(copies: Vec<Arc<crate::shadow::Shadow>>) -> Arc<Self> {
        #[cfg(not(feature = "diagnostics"))]
        let uploaded: Vec<usize> = copies
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.uploaded().then_some(i))
            .collect();
        let in_arenas = copies.iter().enumerate().filter_map(|(i, s)| s.in_an_arena().then_some(i)).collect();
        Arc::new(Self {
            in_arenas,
            copies: copies.into_boxed_slice(),
            #[cfg(not(feature = "diagnostics"))]
            uploaded: uploaded.into_boxed_slice(),
            read_in_stamped: AtomicU64::new(0),
        })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.copies.is_empty()
    }

    pub(crate) fn copies(&self) -> &[Arc<crate::shadow::Shadow>] {
        &self.copies
    }

    #[cfg(not(feature = "diagnostics"))]
    pub(crate) fn uploaded(&self) -> impl Iterator<Item = &Arc<crate::shadow::Shadow>> + '_ {
        self.uploaded.iter().map(|&i| &self.copies[i])
    }

    /// A list holds the set for the first time in its recording.
    fn note_arenas_used(&self) {
        self.in_arenas.iter().for_each(|&i| self.copies[i].note_arena_used());
    }

    pub(crate) fn contains(&self, shadow: &Arc<crate::shadow::Shadow>) -> bool {
        self.copies.iter().any(|s| Arc::ptr_eq(s, shadow))
    }

    /// Stamps every copy, once a submission; gives how many it stamped.
    pub(crate) fn stamp_read_in(&self, submission: u64) -> usize {
        self.stamp_read_in_with(submission, |sh, s| sh.note_read_in(s))
    }

    pub(crate) fn stamp_read_in_with(
        &self,
        submission: u64,
        mut stamp: impl FnMut(&Arc<crate::shadow::Shadow>, u64),
    ) -> usize {
        if submission == 0 || self.copies.is_empty() {
            return 0;
        }
        if self.read_in_stamped.load(Ordering::Acquire) >= submission {
            return 0;
        }
        for sh in &self.copies {
            stamp(sh, submission);
        }
        self.read_in_stamped.fetch_max(submission, Ordering::Release);
        self.copies.len()
    }

    #[cfg(test)]
    pub(crate) fn stamped_submission(&self) -> u64 {
        self.read_in_stamped.load(Ordering::Acquire)
    }
}

/// Bytes `[from, to)` that a bind of `pipeline` has a list copy from title memory, of the title's graphics heap or elsewhere.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HeapCopy {
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) pipeline: Box<str>,
}

#[derive(Default)]
struct LinuxDeferred {
    retain: vesuvite_gpu_abi::RecordingRetain,
    /// Kept alive by `retain` for as long, so a strong reference here extends nothing.
    copies_held: FastMap<usize, Arc<crate::shadow::Shadow>>,
    held_copy_sets: Vec<Arc<HeldCopySet>>,
    open_objects: FastMap<usize, std::sync::Weak<crate::bufobj::Object>>,
    /// What it writes of the title's graphics heap, by title address ([`crate::heapfeed::take_for_send`]).
    heap_writes: Vec<(usize, usize)>,
    /// What it copies from title memory at its submission for constants of records.
    heap_copies: Vec<HeapCopy>,
    /// The copies of other title memory it writes that no list sent before wrote, in a run with records.
    copies_written: FastMap<usize, std::sync::Weak<crate::shadow::Shadow>>,
    first_uses: FastSet<usize>,
    /// The ray-tracing structures it builds and reads.
    structures: crate::rt::OnList,
    /// The refreshes in `steps`, by copy, address and length, and whether a bind asked for each: one that the view heap alone asked for may be excused at the submission and stands for no bind's.
    refreshed: FastMap<(usize, usize, usize), bool>,
    wrote: FastMap<usize, std::sync::Weak<crate::resource::HostTexture>>,
    write_gen: FastMap<usize, u64>,
    alias_gen: FastMap<usize, (usize, u64)>,
    readbacks: Vec<crate::copyback::readbacks::Writes>,
    /// Copy's address → its entry in `readbacks`.
    readback_index: FastMap<usize, usize>,
    texture_backs: Vec<crate::copyback::Back>,
    readback_backs: Vec<crate::copyback::readbacks::Back>,
    backs: Vec<(OwnedBuffer, usize, BackRows)>,
    writes: Vec<(usize, crate::queue::Written, usize)>,
    steps: Vec<LinuxStep>,
    spans: ListSpans,
    entries: Vec<(std::sync::Weak<crate::resource::HostTexture>, [u32; 6], u32)>,
    /// The stencils with two images the list used (`stencil_lists`).
    stencils: Vec<ListStencil>,
    /// Names of [`kept_pipeline_name`], and where each lies.
    pipelines: Vec<&'static str>,
    pipeline_seen: FastSet<usize>,
    dump_targets: Vec<(ImageId, u32, u32, DxgiFormat, String)>,
    bda_chunk_ids: Vec<BufferId>,
    micro_captures: Vec<micro_capture::PendingMicroCapture>,
    micro_capture_leases: Vec<Arc<micro_capture::StagingLease>>,
    probe_captures: Vec<micro_capture::PendingProbe>,
}

impl LinuxDeferred {
    fn take_micro_captures(
        &mut self,
    ) -> (
        Vec<micro_capture::PendingMicroCapture>,
        Vec<Arc<micro_capture::StagingLease>>,
        Vec<micro_capture::PendingProbe>,
    ) {
        (
            std::mem::take(&mut self.micro_captures),
            std::mem::take(&mut self.micro_capture_leases),
            std::mem::take(&mut self.probe_captures),
        )
    }

    fn clear(&mut self) {
        self.retain.reset();
        self.bda_chunk_ids.reuse();
        self.copies_held.reuse();
        self.held_copy_sets.reuse();
        self.open_objects.reuse();
        self.heap_writes.reuse();
        self.heap_copies.reuse();
        self.copies_written.reuse();
        self.first_uses.reuse();
        self.structures.clear();
        self.refreshed.reuse();
        self.wrote.reuse();
        self.write_gen.reuse();
        self.alias_gen.reuse();
        self.readbacks.reuse();
        self.readback_index.reuse();
        self.texture_backs.reuse();
        self.readback_backs.reuse();
        self.backs.reuse();
        self.writes.reuse();
        self.steps.reuse();
        self.spans.clear();
        self.entries.reuse();
        self.stencils.clear();
        self.pipelines.clear();
        self.pipeline_seen.clear();
        self.dump_targets.clear();
    }

    fn note_use_key(&mut self, key: usize, wanted: u32) {
        if (wanted & WRITE_STATES) != 0 {
            *self.write_gen.entry(key).or_insert(0) += 1;
        }
    }

    fn note_stated_key(&mut self, key: usize, written: bool) {
        if written {
            *self.write_gen.entry(key).or_insert(0) += 1;
        }
    }

    fn alias_refresh_key(&mut self, dst_key: usize, src_key: usize) -> bool {
        let src_gen = self.write_gen.get(&src_key).copied().unwrap_or(0);
        if self.alias_gen.get(&dst_key) == Some(&(src_key, src_gen)) {
            return false;
        }
        self.alias_gen.insert(dst_key, (src_key, src_gen));
        true
    }
}

/// Why a recording was poisoned: the first refused open, close or recording call, which keeps its batch from the queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecordFault {
    OpenFailed,
    CloseFailed,
    MissingColor { slot: u8 },
    MissingDepth,
    MissingResource,
    CopyRange,
    /// The BDA upload arena could not give a recording call its bytes (`draw::linux::arena_oom`).
    ArenaOom,
    /// A deferred fill's read of title memory was refused at submission (`crate::titleread`): its scratch holds no title bytes.
    TitleReadRefused,
    /// It reads a ray-tracing structure whose build never ran (`crate::rt::unrun`).
    StructureLost,
    /// A thread left the title list's packets half run, or none will run them (`crate::list::Work::failed`).
    PacketsLost,
    Backend(vesuvite_gpu_abi::CmdFault),
}

pub(crate) struct HostList {
    /// Private: record through [`HostList::recording`] or [`HostList::unnamed`].
    list: CmdListHandle,
    fault: Mutex<Option<RecordFault>>,
    pub(crate) zones: std::sync::Arc<crate::cardzones::OnList>,
    queries: crate::query::OnList,
    /// Its copies of the frame without the interface, for frame generation.
    pub(crate) hudless: crate::hudless::OnList,
    pub(crate) framegen: crate::dlssfg::OnList,
    id: AtomicU64,
    last_submit: AtomicU64,
    untouched: AtomicBool,
    ends_at_write: AtomicBool,
    pass_state: AtomicBool,
    reads_records: AtomicBool,
    picks_records: AtomicBool,
    /// Its shaders pick buffers of the view heap by index through slot lists, whatever else it does.
    picks_slots: AtomicBool,
    /// 0, or one above K's upper word: a walk of a program that picks was compared, so views of the heap are as the list goes ([`crate::draw::compare_picked`]).
    compares_picks: AtomicU64,
    /// It picked through records since [`HostList::take_untold_picks`].
    untold_picks: AtomicBool,
    /// The slots of the final set its binds name.
    pub(crate) named: crate::descriptor::cardrec::named::OfList,
    pipelines_full: AtomicBool,
    repeat: AtomicU8,
    stencil_gen: AtomicU64,
    /// Calls of [`HostList::note_heap_write`].
    heap_writes_told: AtomicU64,
    released: AtomicBool,
    has_micro_captures: AtomicBool,
    live_active: AtomicBool,
    live: Mutex<crate::reclaim::Live>,
    deferred: Mutex<LinuxDeferred>,
    held_recent: held_recent::HeldRecent,
    #[cfg(feature = "diagnostics")]
    barrier_marks: Mutex<crate::barriers::Marks>,
}

/// Proof that a host list is live in `reclaim::HOST` ([`HostList::recording`]): the one way to look up and record what it names.
#[derive(Clone, Copy)]
pub(crate) struct Recording<'a> {
    list: &'a HostList,
}

mod stores;

mod held_recent;

mod hostlist_ops;
#[allow(unused_imports)]
pub use hostlist_ops::*;

mod depth_twin;
#[allow(unused_imports)]
pub use depth_twin::*;

mod stencil_lists;
pub(crate) use stencil_lists::StencilMove;
use stencil_lists::{ListStencil, StencilWalk, record_bridges};

mod hostlist_twin;
#[allow(unused_imports)]
pub use hostlist_twin::*;

impl Drop for HostList {
    fn drop(&mut self) {
        if host_if_initialized().is_some_and(Host::is_shutting_down) {
            let (caps, leases, probes) = {
                let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
                d.retain.reset();
                d.held_copy_sets.clear();
                self.has_micro_captures.store(false, Ordering::Release);
                d.take_micro_captures()
            };
            micro_capture::cancel_probes(&probes);
            drop(caps);
            drop(leases);
            self.end_live();
            return;
        }
        crate::rt::let_go(self);
        self.wait_submitted();
        let (caps, leases, probes) = {
            let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
            d.retain.reset();
            d.held_copy_sets.clear();
            self.has_micro_captures.store(false, Ordering::Release);
            d.take_micro_captures()
        };
        micro_capture::cancel_probes(&probes);
        drop(caps);
        drop(leases);
        self.end_live();
        if let Some(b) = crate::backend::backend() {
            b.destroy_cmd_list(self.list);
        }
    }
}

#[cfg(test)]
mod linux_overlap_tests;
#[cfg(test)]
pub(crate) mod test_card;

#[cfg(test)]
mod card_wait;
#[cfg(test)]
mod hostlist_lifecycle_tests;

#[cfg(test)]
mod shutdown_quiesce_tests;
