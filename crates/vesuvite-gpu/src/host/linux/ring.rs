#[allow(unused_imports)]
use super::*;

/// A host object retired without a `Send` bound ([`retire`]): `reclaim::Reclaimed::Object`.
pub(crate) struct Unsent(#[allow(dead_code)] pub(crate) Box<dyn std::any::Any>);

// SAFETY: the host's objects are made and dropped on any thread already; only the epoch moves it between them.
unsafe impl Send for Unsent {}

pub(crate) fn retire<T: 'static>(object: T) {
    if let Some(h) = host() {
        h.retire_reclaimed(Reclaimed::Object(Unsent(Box::new(object))));
    } else {
        drop(object);
    }
}

pub(crate) fn reap_now<T: Send + 'static>(_bytes: usize, object: T) {
    drop(object);
}

/// Host objects and GPU handles waiting in `reclaim::HOST` for lists or queue batches: every kind but the boxed owners.
pub(crate) fn retired_waiting() -> usize {
    crate::reclaim::HOST.report().kinds[1..].iter().sum()
}

pub(crate) fn shown_client_size() -> Option<[u32; 2]> {
    #[cfg(windows)]
    if let Some(size) = super::win32_window::shown_client_size() {
        return Some(size);
    }
    let h = host()?;
    let sc = h.swapchain.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|s| s.handle)?;
    h.backend.swapchain_client_size(sc)
}

pub(crate) fn shown_dpi() -> Option<(u32, u32)> {
    #[cfg(windows)]
    if let Some(dpi) = super::win32_window::shown_dpi() {
        return Some(dpi);
    }
    let h = host()?;
    let sc = h.swapchain.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|s| s.handle)?;
    h.backend.swapchain_dpi(sc)
}

pub(super) struct SwapchainState {
    pub(super) handle: SwapchainHandle,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) format: DxgiFormat,
    pub(super) hdr: bool,
}

pub(crate) fn swap_format(format: DxgiFormat) -> Option<DxgiFormat> {
    Some(match format.0 {
        27..=32 => DxgiFormat::R8G8B8A8_UNORM,
        87 | 90 | 91 => DxgiFormat::B8G8R8A8_UNORM,
        23..=25 => DxgiFormat::R10G10B10A2_UNORM,
        9..=14 => DxgiFormat::R16G16B16A16_FLOAT,
        _ => return None,
    })
}

pub(super) struct PresentSlot {
    pub(super) cmd: CmdListHandle,
    pub(super) fence_val: u64,
    pub(super) held_planes: Vec<Arc<crate::resource::HostTexture>>,
    pub(super) held_overlay: Vec<OwnedBuffer>,
}

#[derive(Default)]
pub(super) struct PresentPool {
    pub(super) slots: Vec<PresentSlot>,
    pub(super) next: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RingReserve {
    pub(super) offset: u64,
    pub(super) new_head: u64,
    pub(super) consumed: u64,
}

pub(super) struct UploadRingState {
    pub(super) cap: u64,
    pub(super) head: u64,
    pub(super) tail: u64,
    pub(super) used: u64,
    pub(super) in_flight: VecDeque<(u64, u64)>,
}

impl UploadRingState {
    pub(super) fn new(cap: u64) -> Self {
        Self { cap, head: 0, tail: 0, used: 0, in_flight: VecDeque::new() }
    }

    pub(super) fn reclaim(&mut self, completed_fence: u64) {
        while let Some(&(len, fence)) = self.in_flight.front() {
            if fence <= completed_fence {
                self.in_flight.pop_front();
                self.used = self.used.saturating_sub(len);
                self.tail = if self.cap > 0 { (self.tail + len) % self.cap } else { 0 };
            } else {
                break;
            }
        }
        if self.in_flight.is_empty() {
            self.head = 0;
            self.tail = 0;
            self.used = 0;
        }
    }

    pub(super) fn reserve(&mut self, completed_fence: u64, size: u64) -> Option<RingReserve> {
        self.reclaim(completed_fence);
        if size == 0 || self.cap == 0 {
            return None;
        }
        let aligned = size.checked_next_multiple_of(256)?;
        if aligned > self.cap {
            return None;
        }
        if self.head.checked_add(aligned)? <= self.cap {
            if self.used.checked_add(aligned)? <= self.cap {
                let offset = self.head;
                let new_head = (self.head + aligned) % self.cap;
                return Some(RingReserve { offset, new_head, consumed: aligned });
            }
            return None;
        }
        let pad = self.cap - self.head;
        let consumed = pad.checked_add(aligned)?;
        if self.used.checked_add(consumed)? <= self.cap {
            let new_head = aligned % self.cap;
            return Some(RingReserve { offset: 0, new_head, consumed });
        }
        None
    }

    pub(super) fn commit(&mut self, reserve: RingReserve, fence_val: u64) {
        self.head = reserve.new_head;
        self.used = self.used.saturating_add(reserve.consumed);
        self.in_flight.push_back((reserve.consumed, fence_val));
    }
}

pub(super) struct CardUploadRing {
    pub(super) buffer: OwnedBuffer,
    pub(super) ptr: *mut u8,
    pub(super) state: UploadRingState,
}

// SAFETY: persistently mapped upload ring pointer is synchronized by the ring mutex and GPU fence tracking.
unsafe impl Send for CardUploadRing {}

#[derive(Default)]
pub(super) struct CopyQueueBatch {
    pub(super) cmd: Option<CmdListHandle>,
    pub(super) fence_val: Option<u64>,
    pub(super) held: Vec<Box<dyn std::any::Any + Send>>,
    pub(super) copy_send_stats: (u64, u64),
    pub(super) small_send_stats: (u64, u64),
}

#[derive(Default)]
pub(super) struct SideSendBatch {
    pub(super) cmd: Option<CmdListHandle>,
    pub(super) retain: vesuvite_gpu_abi::RecordingRetain,
    pub(super) sent_objects: Vec<crate::texevents::ObjectUpload>,
    pub(super) card_seq: Option<u64>,
    pub(super) card_ring_reserve: Option<RingReserve>,
    pub(super) card_sync_stats: (u64, u64),
    pub(super) small_send_stats: (u64, u64),
    pub(super) object_hosts: Vec<Arc<crate::resource::HostTexture>>,
    pub(super) shadow_ops: Option<crate::shadow::ShadowOpBatch>,
    pub(super) war_reads: Vec<war_diag::WarRange>,
    /// Dropped before [`Host::commit_side_send`], they go with the next submission.
    pub(super) patches: crate::descriptor::cardrec::patch::Patches,
}

pub(super) struct CardFetchSpan {
    pub(super) shadow: Arc<crate::shadow::Shadow>,
    pub(super) addr: usize,
    pub(super) len: usize,
    pub(super) from: usize,
    pub(super) n: usize,
    pub(super) off: u64,
}

pub(super) struct CardFetch {
    pub(super) cmd: CmdListHandle,
    pub(super) rb: BufferId,
    pub(super) spans: Vec<CardFetchSpan>,
    pub(super) unspanned: Vec<(Arc<crate::shadow::Shadow>, usize, usize)>,
    pub(super) fetched_after: u64,
}

#[derive(Default)]
pub(super) struct InFlightSubmit {
    pub(super) fence_val: u64,
    pub(super) line: u8,
    pub(super) serial: u64,
    pub(super) copy_fence_value: u64,
    pub(super) copy_line: u8,
    pub(super) copy_serial: u64,
    pub(super) submission: u64,
    /// The title's frame it belongs to: the presents before it, plus one.
    pub(super) title_frame: u64,
    pub(super) copy_cmd: Option<CmdListHandle>,
    pub(super) side_cmd: Option<CmdListHandle>,
    pub(super) behind_cmd: Option<CmdListHandle>,
    pub(super) sync_cmds: Vec<CmdListHandle>,
    pub(super) detached: Option<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// Asked as the flight goes, with the lists' recordings still live: ahead of them.
    pub(super) named: Vec<crate::descriptor::cardrec::named::InFlight>,
    /// The lists' recordings, ended when the flight goes, before what it retains.
    pub(super) lives: Vec<crate::reclaim::Live>,
    pub(super) retained: Vec<vesuvite_gpu_abi::FlightRef>,
    pub(super) readback_stats: (u64, u64),
    pub(super) backs: Vec<(OwnedBuffer, usize, BackRows)>,
    pub(super) writes: Vec<(usize, crate::queue::Written, usize)>,
    pub(super) texture_backs: Vec<crate::copyback::Back>,
    pub(super) readback_backs: Vec<crate::copyback::readbacks::Back>,
    pub(super) gpu_writes: Vec<(Arc<crate::shadow::Shadow>, usize, usize)>,
    pub(super) access: access_summary::FlightAccess,
    pub(super) card_fetch: Option<CardFetch>,
    pub(super) signals: Vec<(usize, u64)>,
    pub(super) micro_captures: Vec<micro_capture::PendingMicroCapture>,
    pub(super) micro_capture_leases: Vec<Arc<micro_capture::StagingLease>>,
    pub(super) probe_captures: Vec<micro_capture::PendingProbe>,
}

impl InFlightSubmit {
    pub(super) fn build_access(&mut self) {
        self.access.index_flight(&self.gpu_writes, &self.backs, &self.writes);
    }

    pub(super) fn overlaps_shadow_gpu_write(&self, shadow_key: usize, from: usize, to: usize) -> bool {
        if self.access.is_built() {
            self.access.overlaps_shadow_gpu_write(shadow_key, from, to)
        } else {
            self.access.overlaps_shadow_gpu_write(shadow_key, from, to)
                || self.gpu_writes.iter().any(|(sh, a, len)| {
                    let end = a.saturating_add(*len);
                    Arc::as_ptr(sh) as usize == shadow_key && *a < end && from < end && *a < to
                })
        }
    }

    pub(super) fn overlaps_title_write(&self, owner: Option<usize>, from: usize, to: usize) -> bool {
        if self.access.is_built() {
            self.access.overlaps_title_write(owner, from, to)
        } else {
            let overlaps = |c: usize, d: usize| c < d && from < d && c < to;
            self.access.overlaps_title_write(owner, from, to)
                || self
                    .gpu_writes
                    .iter()
                    .any(|(sh, a, len)| owner != Some(Arc::as_ptr(sh) as usize) && overlaps(*a, a.saturating_add(*len)))
                || self
                    .backs
                    .iter()
                    .any(|&(_, dst, rows)| {
                        let (lo, hi) = rows.title_range(dst);
                        overlaps(lo, hi)
                    })
                || self.writes.iter().any(|&(at, _, n)| overlaps(at, at.saturating_add(n)))
        }
    }

    pub(super) fn retain(&mut self, flight_ref: vesuvite_gpu_abi::FlightRef) {
        if !flight_ref.is_empty() {
            self.retained.push(flight_ref);
        }
    }

    pub(super) fn retain_owned(&mut self, v: impl Send + Sync + 'static) {
        let mut rec = vesuvite_gpu_abi::RecordingRetain::new();
        rec.retain_owned(v);
        self.retained.push(rec.flight_ref());
    }
}

pub(super) struct StagedRetiring {
    pub(super) submitted: SubmittedFence,
    pub(super) batch: StagedBatch,
    pub(super) clearing: bool,
}

#[derive(Default)]
pub(super) struct InFlightQueue {
    pub(super) entries: VecDeque<InFlightSubmit>,
    pub(super) staged_retiring: VecDeque<StagedRetiring>,
    pub(super) closed: bool,
    pub(super) reaping: bool,
    pub(super) reaping_signals: Vec<(usize, u64)>,
    pub(super) reaping_writes: Vec<(usize, crate::queue::Written, usize)>,
    pub(super) reaping_ranges: access_summary::FlightAccess,
}

pub(super) struct RetiredCmdEntry<H> {
    pub(super) submitted: SubmittedFence,
    pub(super) cmd: CmdListHandle,
    pub(super) held: Vec<H>,
}

pub(super) struct RetiredCmdQueue<H> {
    pub(super) entries: VecDeque<RetiredCmdEntry<H>>,
    pub(super) closed: bool,
}

impl<H> Default for RetiredCmdQueue<H> {
    fn default() -> Self {
        Self { entries: VecDeque::new(), closed: false }
    }
}

pub(super) static LATE_POKE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

pub(super) struct StagedCmd {
    pub(super) cmd: CmdListHandle,
    pub(super) held: Vec<crate::reclaim::Retired>,
}

#[derive(Default)]
pub(super) struct StagedBatch {
    pub(super) cmds: Vec<StagedCmd>,
    pub(super) live: Option<crate::reclaim::Live>,
    pub(super) access: access_summary::FlightAccess,
}

impl StagedBatch {
    pub(super) fn len(&self) -> usize {
        self.cmds.len()
    }

    pub(super) fn handles(&self) -> Vec<CmdListHandle> {
        self.cmds.iter().map(|s| s.cmd).collect()
    }

    pub(super) fn attach_to_flight(self, flight: &mut InFlightSubmit) {
        let mut rec = vesuvite_gpu_abi::RecordingRetain::new();
        let mut held = Vec::new();
        for mut item in self.cmds {
            held.append(&mut item.held);
        }
        if !held.is_empty() {
            rec.retain_owned(Mutex::new(held));
        }
        if let Some(live) = self.live
            && live.serial() != 0
        {
            rec.retain_owned(live);
        }
        flight.retain(rec.flight_ref());
        flight.access.merge_from(self.access);
    }

    #[cfg(test)]
    pub(super) fn live_serial(&self) -> u64 {
        self.live.as_ref().map_or(0, crate::reclaim::Live::serial)
    }
}

struct StagedGfxInner {
    cmds: Vec<StagedCmd>,
    live: Option<crate::reclaim::Live>,
    access: access_summary::FlightAccess,
}

pub(super) struct StagedAccessGuard<'a>(std::sync::MutexGuard<'a, StagedGfxInner>);

impl StagedAccessGuard<'_> {
    pub(super) fn overlaps_title_write(&self, owner: Option<usize>, from: usize, to: usize) -> bool {
        self.0.access.overlaps_title_write(owner, from, to)
    }

    pub(super) fn overlaps_shadow_gpu_write(&self, shadow_key: usize, from: usize, to: usize) -> bool {
        self.0.access.overlaps_shadow_gpu_write(shadow_key, from, to)
    }
}

pub(super) struct StagedGfx {
    inner: Mutex<StagedGfxInner>,
    has_writes: AtomicBool,
}

impl StagedGfx {
    pub(super) const fn new() -> Self {
        Self {
            inner: Mutex::new(StagedGfxInner {
                cmds: Vec::new(),
                live: None,
                access: access_summary::FlightAccess::new(),
            }),
            has_writes: AtomicBool::new(false),
        }
    }

    pub(super) fn push_held(&self, cmd: CmdListHandle, held: Vec<crate::reclaim::Retired>) {
        self.push_held_with_writes(cmd, held, Vec::new());
    }

    pub(super) fn push_held_with_writes(
        &self,
        cmd: CmdListHandle,
        held: Vec<crate::reclaim::Retired>,
        gpu_writes: Vec<(Arc<crate::shadow::Shadow>, usize, usize)>,
    ) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.live.is_none() {
            let mut live = crate::reclaim::Live::default();
            live.begin();
            inner.live = Some(live);
        }
        inner.cmds.push(StagedCmd { cmd, held });
        if !gpu_writes.is_empty() {
            inner.access.add_staged_gpu_writes(gpu_writes);
            self.has_writes.store(true, Ordering::Release);
        }
    }

    pub(super) fn take_held(&self) -> StagedBatch {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.has_writes.store(false, Ordering::Release);
        StagedBatch {
            cmds: std::mem::take(&mut inner.cmds),
            live: inner.live.take(),
            access: std::mem::take(&mut inner.access),
        }
    }

    pub(super) fn has_writes(&self) -> bool {
        self.has_writes.load(Ordering::Acquire)
    }

    pub(super) fn lock_access(&self) -> StagedAccessGuard<'_> {
        StagedAccessGuard(self.inner.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(super) fn overlaps_shadow_gpu_write(&self, shadow_key: usize, from: usize, to: usize) -> bool {
        if !self.has_writes.load(Ordering::Acquire) {
            return false;
        }
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .access
            .overlaps_shadow_gpu_write(shadow_key, from, to)
    }

    pub(super) fn overlaps_title_write(&self, owner: Option<usize>, from: usize, to: usize) -> bool {
        if !self.has_writes.load(Ordering::Acquire) {
            return false;
        }
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .access
            .overlaps_title_write(owner, from, to)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).cmds.is_empty()
    }

    #[cfg(test)]
    pub(super) fn push(&self, cmd: CmdListHandle) {
        self.push_held(cmd, Vec::new());
    }

    #[cfg(test)]
    pub(super) fn take(&self) -> Vec<CmdListHandle> {
        let batch = self.take_held();
        let cmds = batch.cmds.into_iter().map(|s| s.cmd).collect();
        drop(batch.live);
        cmds
    }

    #[cfg(test)]
    pub(super) fn live_serial(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .live
            .as_ref()
            .map_or(0, crate::reclaim::Live::serial)
    }
}

pub(super) static STAGED_GFX: StagedGfx = StagedGfx::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum SubmitSource {
    Main = 0,
    Copy = 1,
    Staged = 2,
    Present = 3,
    Wait = 4,
    Bridge = 5,
    Sparse = 6,
    Other = 7,
}

impl SubmitSource {
    pub(super) const N: usize = 8;
}

pub(super) struct SubmitTally([AtomicU64; SubmitSource::N]);

impl SubmitTally {
    pub(super) const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; SubmitSource::N])
    }

    pub(super) fn note(&self, s: SubmitSource) {
        self.0[s as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn take(&self) -> [u64; SubmitSource::N] {
        std::array::from_fn(|i| self.0[i].swap(0, Ordering::Relaxed))
    }
}

pub(super) static SUBMIT_TALLY: SubmitTally = SubmitTally::new();

#[derive(Default)]
pub(super) struct ReaperThreads {
    pub(super) started: bool,
    pub(super) closed: bool,
    pub(super) reaper: Option<std::thread::JoinHandle<()>>,
    pub(super) late_wait: Option<std::thread::JoinHandle<()>>,
}

pub(super) fn poke_late_helper() {
    if host_if_initialized().is_some_and(Host::is_shutting_down) {
        return;
    }
    start_reaper();
    let mut poked = LATE_POKE.0.lock().unwrap_or_else(|e| e.into_inner());
    *poked = true;
    drop(poked);
    LATE_POKE.1.notify_one();
}

pub(super) enum ExecBatch<'a> {
    Borrowed(&'a [&'a HostList]),
    Detached(Vec<crate::list::Detached>, Vec<usize>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FrontFlight {
    fence_val: u64,
    line: u8,
    serial: u64,
    copy_fence_value: u64,
    copy_line: u8,
    copy_serial: u64,
}

impl FrontFlight {
    fn of(e: &InFlightSubmit) -> Self {
        Self {
            fence_val: e.fence_val,
            line: e.line,
            serial: e.serial,
            copy_fence_value: e.copy_fence_value,
            copy_line: e.copy_line,
            copy_serial: e.copy_serial,
        }
    }
}

fn reaper_wait_target(target: u64, failed_from: u64) -> u64 {
    if target > 0 && target < failed_from {
        target
    } else {
        let prev = target.saturating_sub(1);
        if prev > 0 && prev < failed_from { prev } else { 0 }
    }
}

fn reaper_wait_fence(h: &Host, fence: FenceHandle, target: u64) -> Option<bool> {
    let res = h.backend.fence_wait_cpu(fence, target, 100_000_000);
    if h.is_shutting_down() {
        return None;
    }
    let lost = matches!(res, Err(vesuvite_gpu_abi::BackendError::DeviceLost(_)));
    if lost {
        h.mark_confirmed_device_lost();
    }
    if lost || h.hang_latch.lost_latched() {
        h.dump_in_flight_summary(vesuvite_gpu_abi::HangReason::DeviceLost);
        h.release_on_device_lost();
        tracing::error!(target, "host: gpu reaper stopping after device lost");
        return None;
    }
    if res.is_err() {
        h.dump_in_flight_summary(vesuvite_gpu_abi::HangReason::Error);
        return Some(false);
    }
    Some(matches!(res, Ok(true)))
}

impl Host {
    pub(super) fn ensure_reaper_started(&'static self) {
        if self.is_shutting_down() {
            return;
        }
        let mut threads = self.reaper_threads.lock().unwrap_or_else(|e| e.into_inner());
        if threads.started || threads.closed || self.is_shutting_down() {
            return;
        }
        threads.started = true;
        let h_late = self;
        threads.late_wait = std::thread::Builder::new()
            .name("vsv-late-wait".to_owned())
            .spawn(move || {
                frame_thread();
                loop {
                    {
                        let mut poked = LATE_POKE.0.lock().unwrap_or_else(|e| e.into_inner());
                        while !*poked && !h_late.is_shutting_down() {
                            poked = LATE_POKE.1.wait(poked).unwrap_or_else(|e| e.into_inner());
                        }
                        if h_late.is_shutting_down() {
                            return;
                        }
                        *poked = false;
                    }
                    if h_late.is_shutting_down() {
                        return;
                    }
                    crate::queue::release_held(false, crate::queue::Releaser::Helper);
                }
            })
            .ok();
        let h_reap = self;
        threads.reaper = std::thread::Builder::new()
            .name("vsv-gpu-reaper".to_owned())
            .spawn(move || {
                frame_thread();
                loop {
                    let front = {
                        let mut q = h_reap.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                        while q.entries.is_empty()
                            && q.staged_retiring.is_empty()
                            && !h_reap.has_pending_retired()
                            && !h_reap.is_shutting_down()
                        {
                            q = h_reap.in_flight_notify.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        if h_reap.is_shutting_down() {
                            return;
                        }
                        q.entries.front().map(FrontFlight::of)
                    };
                    let Some(f) = front else {
                        h_reap.reap_in_flight();
                        if h_reap.is_shutting_down() {
                            return;
                        }
                        let q = h_reap.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                        if q.entries.is_empty()
                            && (!q.staged_retiring.is_empty() || h_reap.has_pending_retired())
                            && !h_reap.is_shutting_down()
                        {
                            let _ = h_reap
                                .in_flight_notify
                                .wait_timeout(q, std::time::Duration::from_millis(10));
                        }
                        continue;
                    };
                    if f.fence_val == 0 && f.serial == 0 && f.copy_fence_value == 0 && f.copy_serial == 0 {
                        h_reap.reap_in_flight();
                        continue;
                    }
                    if f.fence_val > 0
                        && let Err(e) = h_reap.flush_submit_gfx_upto(f.fence_val)
                    {
                        if h_reap.is_shutting_down() {
                            return;
                        }
                        if matches!(e, vesuvite_gpu_abi::BackendError::DeviceLost(_)) {
                            h_reap.mark_confirmed_device_lost();
                        }
                        let reason = super::submit::hang_reason_for(&e);
                        h_reap.dump_in_flight_summary(reason);
                        if reason == vesuvite_gpu_abi::HangReason::DeviceLost || h_reap.hang_latch.lost_latched() {
                            h_reap.release_on_device_lost();
                            tracing::error!(target = f.fence_val, error = %e, "host: gpu reaper stopping after device lost");
                            return;
                        }
                    }
                    if f.copy_fence_value > 0
                        && let Err(e) = h_reap.flush_submit_copy_upto(f.copy_fence_value)
                    {
                        if h_reap.is_shutting_down() {
                            return;
                        }
                        if matches!(e, vesuvite_gpu_abi::BackendError::DeviceLost(_)) {
                            h_reap.mark_confirmed_device_lost();
                        }
                        let reason = super::submit::hang_reason_for(&e);
                        h_reap.dump_in_flight_summary(reason);
                        if reason == vesuvite_gpu_abi::HangReason::DeviceLost || h_reap.hang_latch.lost_latched() {
                            h_reap.release_on_device_lost();
                            tracing::error!(target = f.copy_fence_value, error = %e, "host: gpu reaper stopping after copy device lost");
                            return;
                        }
                    }
                    if h_reap.is_shutting_down() {
                        return;
                    }
                    let domain = h_reap.submit_worker_domain_state();
                    let completed = h_reap.backend.completed_values();
                    let gfx_done = h_reap.completed_fence_value();
                    let copy_done = h_reap.backend.fence_completed_value(h_reap.copy_fence);
                    let gfx_ready = super::reap::domain_completed(
                        f.fence_val,
                        f.line,
                        f.serial,
                        completed,
                        gfx_done,
                        domain.gfx,
                    );
                    let copy_ready = super::reap::domain_completed(
                        f.copy_fence_value,
                        f.copy_line,
                        f.copy_serial,
                        completed,
                        copy_done,
                        domain.copy,
                    );
                    let mut signaled = false;
                    if !gfx_ready {
                        let wait_gfx = reaper_wait_target(f.fence_val, domain.gfx.failed_from);
                        if wait_gfx > 0 && gfx_done < wait_gfx {
                            let Some(ok) = reaper_wait_fence(h_reap, h_reap.fence, wait_gfx) else {
                                return;
                            };
                            signaled |= ok;
                        }
                    }
                    if !copy_ready {
                        let wait_copy = reaper_wait_target(f.copy_fence_value, domain.copy.failed_from);
                        if wait_copy > 0 && copy_done < wait_copy {
                            let Some(ok) = reaper_wait_fence(h_reap, h_reap.copy_fence, wait_copy) else {
                                return;
                            };
                            signaled |= ok;
                        }
                    }
                    if h_reap.is_shutting_down() {
                        return;
                    }
                    h_reap.reap_in_flight();
                    if h_reap.is_shutting_down() {
                        return;
                    }
                    if !signaled && !(gfx_ready && copy_ready) {
                        let q = h_reap.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                        if q.entries.front().map(FrontFlight::of) == Some(f) && !h_reap.is_shutting_down() {
                            let _ = h_reap
                                .in_flight_notify
                                .wait_timeout(q, std::time::Duration::from_millis(10));
                        }
                    }
                }
            })
            .ok();
    }
}

pub(super) fn start_reaper() {
    if let Some(h) = host() {
        h.ensure_reaper_started();
    }
}

#[cfg(test)]
mod ring_overlap_tests {
    use super::{Host, MockDomainBackend, UploadRingState, reaper_wait_fence};

    #[test]
    fn reaper_fence_device_loss_latches_terminal_failure() {
        // A lost device or a reaper closes whatever capture session is open.
        let _capture = crate::cardzones::veprof_test_lock();
        let mock = MockDomainBackend::new([0, 1, 2], true, false);
        let host = Host::create_with_backend(mock).expect("mock host");
        mock.set_device_lost();
        assert_eq!(reaper_wait_fence(&host, host.fence, 1), None);
        assert!(host.is_terminal_failed_locked());
        host.quiesce_for_shutdown();
    }

    #[test]
    fn fl1_overlap_never_hands_out_the_slice_of_the_flight_still_running() {
        let mut ring = UploadRingState::new(4096);
        let mut in_flight: Vec<(u64, u64, u64)> = Vec::new();
        for fence in 1..=64u64 {
            let completed = fence - 1;
            in_flight.retain(|&(f, _, _)| f > completed);
            let size = 700 + (fence * 37) % 900;
            let Some(slice) = ring.reserve(completed, size) else {
                assert!(!in_flight.is_empty(), "an idle ring always has room for {size} bytes");
                continue;
            };
            let end = slice.offset + size;
            for &(f, at, to) in &in_flight {
                assert!(end <= at || to <= slice.offset, "fence {fence} got [{}, {end}) over fence {f}'s [{at}, {to})", slice.offset);
            }
            ring.commit(slice, fence);
            in_flight.push((fence, slice.offset, end));
        }
    }
}
