use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use ash::vk::{self, Handle as _};
use vesuvite_gpu_abi::{
    BackendError, BackendResult, CmdListHandle, DxgiFormat, FenceHandle, ImageId, MemoryPool,
    PresentStatus, QueueKind, ResourceDesc, SampleDesc, SwapchainHandle,
};

use super::device::{FenceRead, Submit2, VkDevice, tell_failed_query};
use super::instance::WindowSurfaceDesc;
use super::resource::{ResourceStore, dxgi_to_vk_format};

mod acquire;
mod answers;
mod build;
mod card_clock;
mod helpers;
mod lateness;
mod manager;
mod pace;
mod paced;
mod parked;
mod place;
mod present_halves;
mod present_queue;
mod present_thread;
mod presented;
mod rebuild;
mod retire;
mod slots;
mod submits;
mod teardown;
mod through;
mod wish;
mod writers;

use present_thread::{PresentThread, PresentWorker};
use presented::Presented;
#[cfg(test)]
use retire::{pool_settled, presentation_released, quiesce_with, reclaim_with, retired_presentation_done};
use retire::{card_through, judge, quiesce_serialized, reclaim_with_notify, retire_with, wait_surface_retirement};
use slots::SlotTable;
use wish::{Granted, Pictures, Wish};

const SWAPCHAIN_MIN_IMAGES: u32 = 3;
const SURFACE_RETIRE_BUDGET: Duration = Duration::from_secs(2);
const SURFACE_SETTLE_BUDGET: Duration = Duration::from_millis(500);
const SURFACE_RETIRE_WAIT_SLICE: Duration = Duration::from_millis(20);
const QUIESCE_ROUNDS: usize = 3;
const TOKEN_INDEX_BITS: u32 = 8;
const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
const D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;

/// Present-queue `vkQueueWaitIdle` calls made to retire a swapchain that has no successor.
pub static SWAPCHAIN_RETIRE_QUEUE_WAITS: AtomicU64 = AtomicU64::new(0);
/// Those waits that failed with anything but a device loss and were left to retry.
pub static SWAPCHAIN_IDLE_WAIT_FAILED: AtomicU64 = AtomicU64::new(0);

static NEXT_SURFACE_GENERATION: AtomicU64 = AtomicU64::new(1);

/// One window surface; `vkDestroySurfaceKHR` runs when the last `SurfaceRef` drops (VUID vkDestroySurfaceKHR-surface-01266).
struct SurfaceGen {
    surface: vk::SurfaceKHR,
    generation: u64,
    destroy: Box<dyn Fn(vk::SurfaceKHR) + Send + Sync>,
}

type SurfaceRef = Arc<SurfaceGen>;

impl SurfaceGen {
    fn adopt(surface: vk::SurfaceKHR, destroy: impl Fn(vk::SurfaceKHR) + Send + Sync + 'static) -> SurfaceRef {
        Arc::new(Self {
            surface,
            generation: NEXT_SURFACE_GENERATION.fetch_add(1, Ordering::Relaxed),
            destroy: Box::new(destroy),
        })
    }

    fn on_device(device: &Arc<VkDevice>, surface: vk::SurfaceKHR) -> SurfaceRef {
        let device = Arc::clone(device);
        Self::adopt(surface, move |surface| {
            if device.try_live_read().is_some() {
                unsafe { device.instance.surface_loader.destroy_surface(surface, None) };
            }
        })
    }
}

impl Drop for SurfaceGen {
    fn drop(&mut self) {
        tracing::debug!(generation = self.generation, "swapchain: the last reference to the surface is gone; destroying it");
        (self.destroy)(self.surface);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SwapchainSize {
    width: u32,
    height: u32,
    format: DxgiFormat,
    hdr10: bool,
}

#[derive(Clone, PartialEq, Eq, Debug)]
struct HeldImage {
    /// What the acquire handed out for the picture: its index below, a number of this very acquire above.
    token: u32,
    /// False while nobody has the token: the acquire came too late for its caller, or the present failed.
    owned: bool,
    acquire_sem: vk::Semaphore,
    acquire_waited: bool,
    writers: Vec<CmdListHandle>,
    /// A bound writer's submit succeeded, so the image is in PRESENT_SRC_KHR.
    presentable: bool,
}

struct ImageChain {
    image: ImageId,
    timeline: FenceHandle,
    written: u64,
    present_sem: vk::Semaphore,
    present_fence: vk::Fence,
    sent: Sent,
    /// Pre-recorded UNDEFINED to PRESENT_SRC_KHR transition, null for headless images.
    to_present: vk::CommandBuffer,
    held: Option<HeldImage>,
}

/// Whether the last present of an image was enqueued, with the signal of its fence and the wait on its semaphore. Only behind `Surely` is the image used again.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sent {
    Surely,
    Never,
    Unclear,
}

/// What must happen before an acquire semaphore may be reused or destroyed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AcquireWait {
    Free,
    After(FenceHandle, u64),
    /// Its acquire signal is still unconsumed and the drain submit failed, so the semaphore stays alive until a retry lands.
    Undrained(FenceHandle),
    Draining(FenceHandle),
}

impl AcquireWait {
    fn settled(self, reached: impl Fn(FenceHandle, u64) -> bool, device_lost: bool) -> bool {
        match self {
            Self::Free => true,
            Self::After(fence, value) => reached(fence, value),
            Self::Undrained(_) | Self::Draining(_) => device_lost,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct AcquireSem {
    sem: vk::Semaphore,
    wait: AcquireWait,
}

/// A retired image's drain batch to submit: it waits `sem` and signals `timeline` to `value`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PendingDrain {
    retired_seq: u64,
    sem: vk::Semaphore,
    timeline: FenceHandle,
    value: u64,
}

/// The live swapchain a rebuild replaces, with the surface it was created on; `oldSwapchain` is only valid beside that surface.
struct Predecessor {
    vk_swapchain: vk::SwapchainKHR,
    surface: SurfaceRef,
}

impl Predecessor {
    fn of(entry: &SwapchainEntry) -> Option<Self> {
        Some(Self { vk_swapchain: entry.vk_swapchain?, surface: entry.surface.clone()? })
    }
}

fn surface_for_build(
    predecessor: Option<&Predecessor>,
    resolve: impl FnOnce() -> BackendResult<Option<SurfaceRef>>,
) -> BackendResult<Option<SurfaceRef>> {
    match predecessor {
        Some(p) => Ok(Some(Arc::clone(&p.surface))),
        None => resolve(),
    }
}

struct SwapchainEntry {
    surface: Option<SurfaceRef>,
    vk_swapchain: Option<vk::SwapchainKHR>,
    chains: Vec<ImageChain>,
    acquire_pool: Vec<AcquireSem>,
    frame_slot: usize,
    size: SwapchainSize,
    fullscreen: bool,
    status: PresentStatus,
    presents: u64,
    last_present_id: u64,
    /// What the title asked for while there was no place for a new one.
    asked: Option<SwapchainSize>,
    /// The colour space it was made with.
    is_hdr10: bool,
    fault: Option<PresentFault>,
    pictures: Pictures,
    present_queue: QueueKind,
    on_its_way: OnItsWay,
}

/// A picture taken for a present names its swapchain, semaphores and fence until it was handed to the window. No timeline and no fence tells of that: the swapchain stays while a plan has one of these.
#[derive(Clone, Default, Debug)]
struct OnItsWay(Arc<()>);

impl SwapchainEntry {
    /// Whether a plan of one of its pictures is still to be handed over, by whichever thread, or being so.
    fn awaits_hand_over(&self) -> bool {
        Arc::strong_count(&self.on_its_way.0) > 1
    }
}

/// A loss no swapchain rebuild recovers from: every later acquire, present and resize reports it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PresentFault {
    DeviceLost,
    SurfaceLost,
    /// Its swapchain was retired by a rebuild that failed, and no other could be made; the next acquire or resize tries again.
    Unbuilt,
}

impl PresentFault {
    fn of(result: vk::Result) -> Option<Self> {
        match result {
            vk::Result::ERROR_DEVICE_LOST => Some(Self::DeviceLost),
            vk::Result::ERROR_SURFACE_LOST_KHR => Some(Self::SurfaceLost),
            _ => None,
        }
    }

    fn of_error(error: &BackendError) -> Option<Self> {
        match error {
            BackendError::DeviceLost(_) => Some(Self::DeviceLost),
            BackendError::Driver { code, .. } if *code == i64::from(vk::Result::ERROR_SURFACE_LOST_KHR.as_raw()) => Some(Self::SurfaceLost),
            _ => None,
        }
    }

    fn error(self) -> BackendError {
        match self {
            Self::DeviceLost => BackendError::DeviceLost("swapchain: the device is lost".into()),
            Self::SurfaceLost => BackendError::Driver {
                code: vk::Result::ERROR_SURFACE_LOST_KHR.as_raw() as i64,
                message: "swapchain: the window surface is lost".into(),
            },
            Self::Unbuilt => BackendError::Other("swapchain: there is none, the last rebuild failed; the next acquire tries again".into()),
        }
    }
}

/// The wait for its present queue that a retired swapchain without a successor and without present fences needs before its presents count as released.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum IdleWait {
    NotNeeded,
    Claimed,
    Done,
}

struct Retired {
    entry: SwapchainEntry,
    successor: Option<SwapchainHandle>,
    presented_all: bool,
    idle: IdleWait,
    retired_seq: u64,
    since: Instant,
    /// It was said that it is kept without a proof.
    told: bool,
}

/// What still holds a retired swapchain back.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Blocker {
    Nothing,
    Presentation,
    Other,
}

impl Blocker {
    fn of(settled: bool, presented: bool) -> Self {
        match (settled, presented) {
            (false, _) => Self::Other,
            (true, false) => Self::Presentation,
            (true, true) => Self::Nothing,
        }
    }
}

/// The present-queue wait to be made: it covers what was retired from `queue` up to `upto`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct IdleClaim {
    upto: u64,
    queue: QueueKind,
}

struct Reclaimed {
    ready: Vec<SwapchainEntry>,
    idle_claim: Option<IdleClaim>,
    pending: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct WriterUndo {
    swapchain: SwapchainHandle,
    image: u32,
    timeline: FenceHandle,
    written: u64,
    acquire_waited: bool,
    presentable: bool,
}

#[derive(Debug, Default)]
pub struct WriterSync {
    pub bin_waits: Vec<(vk::Semaphore, vk::PipelineStageFlags2)>,
    pub signals: Vec<(FenceHandle, u64)>,
    undo: Vec<WriterUndo>,
}

/// It keeps its swapchain as long as it is there, see [`OnItsWay`].
#[derive(Clone, Debug)]
pub(crate) struct PresentPlan {
    swapchain: SwapchainHandle,
    vk_swapchain: vk::SwapchainKHR,
    image_index: u32,
    acquire_wait: Option<vk::Semaphore>,
    timeline: FenceHandle,
    wait_value: u64,
    signal_value: u64,
    present_sem: vk::Semaphore,
    present_fence: vk::Fence,
    present_id: u64,
    transition: Option<vk::CommandBuffer>,
    shows: vesuvite_gpu_abi::Shows,
    queue: QueueKind,
    #[expect(dead_code, reason = "it works by being there: its swapchain counts it")]
    on_its_way: OnItsWay,
}

struct SwapchainState {
    table: SlotTable<SwapchainEntry>,
    retired: Vec<Retired>,
    cleaning_surfaces: Vec<u64>,
    retire_seq: u64,
    last_present_id: u64,
    unwritten_presents: u64,
    acquires: u32,
    shutting_down: bool,
    told: Option<(Granted, Option<(Duration, String)>)>,
    /// Rebuilds in a row that left no swapchain.
    unbuilt: u32,
    late_undos: Vec<WriterUndo>,
}

impl SwapchainState {
    fn new() -> Self {
        Self {
            table: SlotTable::new(),
            retired: Vec::new(),
            cleaning_surfaces: Vec::new(),
            retire_seq: 0,
            last_present_id: 0,
            unwritten_presents: 0,
            acquires: 0,
            shutting_down: false,
            told: None,
            unbuilt: 0,
            late_undos: Vec::new(),
        }
    }

    fn insert_live(&mut self, entry: SwapchainEntry) -> Result<SwapchainHandle, SwapchainEntry> {
        if self.shutting_down {
            return Err(entry);
        }
        let (index, generation) = self.table.insert(entry);
        Ok(SwapchainHandle::from_parts(index, generation))
    }

    fn push_retired(&mut self, mut entry: SwapchainEntry, successor: Option<SwapchainHandle>, presented_all: bool) {
        self.settle_late_undos(&mut entry);
        self.retire_seq += 1;
        self.retired.push(Retired {
            entry,
            successor,
            presented_all,
            idle: IdleWait::NotNeeded,
            retired_seq: self.retire_seq,
            since: Instant::now(),
            told: false,
        });
    }

    /// Claims every undrained acquire semaphore of a retired swapchain for a drain submit.
    fn pending_drains(&mut self, surface_filter: Option<u64>) -> Vec<PendingDrain> {
        let mut drains = Vec::new();
        for r in &mut self.retired {
            if let Some(target_gen) = surface_filter
                && r.entry.surface.as_ref().is_none_or(|s| s.generation != target_gen)
            {
                continue;
            }
            let SwapchainEntry { chains, acquire_pool, .. } = &mut r.entry;
            for a in acquire_pool.iter_mut() {
                let AcquireWait::Undrained(timeline) = a.wait else {
                    continue;
                };
                if let Some(chain) = chains.iter().find(|c| c.timeline == timeline) {
                    a.wait = AcquireWait::Draining(timeline);
                    drains.push(PendingDrain { retired_seq: r.retired_seq, sem: a.sem, timeline, value: chain.written + 1 });
                }
            }
        }
        drains
    }

    /// Records each claimed drain: a landed submit now waits on its timeline value, a failed one stays undrained.
    fn settle_drains(&mut self, results: impl IntoIterator<Item = (PendingDrain, bool)>) {
        for (drain, submitted) in results {
            let Some(r) = self.retired.iter_mut().find(|r| r.retired_seq == drain.retired_seq) else {
                continue;
            };
            let Some(a) = r.entry.acquire_pool.iter_mut().find(|a| a.sem == drain.sem) else {
                continue;
            };
            if !submitted {
                a.wait = AcquireWait::Undrained(drain.timeline);
                continue;
            }
            a.wait = AcquireWait::After(drain.timeline, drain.value);
            if let Some(chain) = r.entry.chains.iter_mut().find(|c| c.timeline == drain.timeline) {
                chain.written = drain.value;
            }
        }
    }

    /// True when no swapchain is live, retired or mid-cleanup, so every WSI object has a confirmed completion.
    fn wsi_settled(&self) -> bool {
        self.table.values().next().is_none() && self.retired.is_empty() && self.cleaning_surfaces.is_empty()
    }

    /// Whether any orphaned retired or mid-cleanup swapchain still holds `generation`'s surface.
    fn surface_busy(&self, generation: u64) -> bool {
        if self.cleaning_surfaces.contains(&generation) {
            return true;
        }
        self.retired.iter().any(|r| {
            let on_surface = r.entry.vk_swapchain.is_some()
                && r.entry.surface.as_ref().is_some_and(|s| s.generation == generation);
            let orphan = r
                .successor
                .is_none_or(|s| self.table.get(s.index(), s.generation()).is_none());
            on_surface && orphan
        })
    }

    fn finish_cleaning(&mut self, generation: u64) {
        if let Some(idx) = self.cleaning_surfaces.iter().position(|&g| g == generation) {
            self.cleaning_surfaces.swap_remove(idx);
        }
    }

    fn entry_mut(&mut self, sc: SwapchainHandle) -> BackendResult<&mut SwapchainEntry> {
        self.table
            .get_mut(sc.index(), sc.generation())
            .ok_or(BackendError::InvalidHandle("swapchain"))
    }

    fn has_writers(&self) -> bool {
        self.table.values().any(|e| {
            e.chains
                .iter()
                .any(|c| c.held.as_ref().is_some_and(|h| !h.writers.is_empty()))
        })
    }

    fn hold_image(
        &mut self,
        sc: SwapchainHandle,
        image_index: u32,
        acquire_sem: vk::Semaphore,
    ) -> BackendResult<(u32, ImageId)> {
        if image_index >> TOKEN_INDEX_BITS != 0 {
            return Err(BackendError::Other(format!("swapchain image index {image_index} is too large")));
        }
        self.acquires = self.acquires.wrapping_add(1);
        let token = self.acquires << TOKEN_INDEX_BITS | image_index;
        let entry = self.live_entry(sc)?;
        let chain = entry.chains.get_mut(image_index as usize).ok_or_else(|| {
            BackendError::Other(format!("swapchain image index {image_index} out of range"))
        })?;
        if chain.held.is_some() {
            return Err(BackendError::Other(format!(
                "swapchain image {image_index} acquired twice without a present"
            )));
        }
        chain.held = Some(HeldImage {
            token,
            owned: true,
            acquire_sem,
            acquire_waited: acquire_sem == vk::Semaphore::null(),
            writers: Vec::new(),
            presentable: false,
        });
        entry.frame_slot = entry.frame_slot.wrapping_add(1);
        Ok((token, chain.image))
    }

    fn acquire_headless(&mut self, sc: SwapchainHandle) -> BackendResult<Option<(u32, ImageId)>> {
        let entry = self.live_entry(sc)?;
        if entry.vk_swapchain.is_some() {
            return Ok(None);
        }
        let count = entry.chains.len();
        if count == 0 {
            return Err(BackendError::Other("swapchain has no images".into()));
        }
        let Some(index) = (0..count)
            .map(|i| (entry.frame_slot + i) % count)
            .find(|&i| entry.chains[i].held.is_none())
        else {
            return Err(BackendError::Other("every headless swapchain image is acquired".into()));
        };
        entry.frame_slot = index;
        self.hold_image(sc, index as u32, vk::Semaphore::null()).map(Some)
    }

    fn bind_writer(
        &mut self,
        sc: SwapchainHandle,
        image_index: u32,
        cmd: CmdListHandle,
    ) -> BackendResult<()> {
        let held = self
            .entry_mut(sc)?
            .chains
            .get_mut(image_index as usize)
            .and_then(|c| c.held.as_mut())
            .ok_or_else(|| {
                BackendError::InvalidArgument(format!(
                    "swapchain image {image_index} is not acquired"
                ))
            })?;
        if !held.writers.contains(&cmd) {
            held.writers.push(cmd);
        }
        Ok(())
    }

    fn take_present(
        &mut self,
        sc: SwapchainHandle,
        image_index: u32,
        frame_id: u64,
        present_ids: bool,
    ) -> BackendResult<(Option<PresentPlan>, PresentStatus)> {
        let next_id = self.last_present_id.saturating_add(1).max(frame_id);
        let entry = self.live_entry(sc)?;
        let status = entry.status;
        let vk_swapchain = entry.vk_swapchain;
        let queue = entry.present_queue;
        let on_its_way = entry.on_its_way.clone();
        let chain = entry.chains.get_mut(image_index as usize).ok_or_else(|| {
            BackendError::InvalidArgument(format!("swapchain image index {image_index} out of range"))
        })?;
        let held = chain.held.take().ok_or_else(|| {
            BackendError::InvalidArgument(format!("swapchain image {image_index} is not acquired"))
        })?;
        let Some(vk_swapchain) = vk_swapchain else {
            return Ok((None, PresentStatus::Ok));
        };
        let unwritten = !held.presentable;
        let wait_value = chain.written;
        chain.written += 1;
        let plan = PresentPlan {
            swapchain: sc,
            vk_swapchain,
            image_index,
            acquire_wait: (!held.acquire_waited).then_some(held.acquire_sem),
            timeline: chain.timeline,
            wait_value,
            signal_value: chain.written,
            present_sem: chain.present_sem,
            present_fence: chain.present_fence,
            present_id: if present_ids { next_id } else { 0 },
            transition: unwritten.then_some(chain.to_present),
            shows: vesuvite_gpu_abi::Shows::Uncounted,
            queue,
            on_its_way,
        };
        entry.acquire_pool.push(AcquireSem {
            sem: held.acquire_sem,
            wait: AcquireWait::After(chain.timeline, chain.written),
        });
        if present_ids {
            entry.last_present_id = next_id;
            self.last_present_id = next_id;
        }
        if unwritten {
            self.unwritten_presents += 1;
            if self.unwritten_presents == 1 {
                tracing::warn!(
                    image_index,
                    "swapchain: an image no submitted writer wrote is presented discarded (said once)"
                );
            }
        }
        Ok((Some(plan), status))
    }

    fn take_acquire_sem(
        &mut self,
        sc: SwapchainHandle,
        reached: impl Fn(FenceHandle, u64) -> bool,
    ) -> BackendResult<(vk::SwapchainKHR, Option<vk::Semaphore>)> {
        let entry = self.live_entry(sc)?;
        let vk_swapchain = entry
            .vk_swapchain
            .ok_or_else(|| BackendError::Other("headless swapchain has no surface".into()))?;
        let free = entry
            .acquire_pool
            .iter()
            .position(|a| a.wait.settled(&reached, false));
        Ok((vk_swapchain, free.map(|i| entry.acquire_pool.swap_remove(i).sem)))
    }

    fn return_acquire_sem(&mut self, sc: SwapchainHandle, sem: vk::Semaphore) -> bool {
        match self.entry_mut(sc) {
            Ok(entry) => {
                entry.acquire_pool.push(AcquireSem { sem, wait: AcquireWait::Free });
                true
            }
            Err(_) => false,
        }
    }

    fn live_entry(&mut self, sc: SwapchainHandle) -> BackendResult<&mut SwapchainEntry> {
        let entry = self.entry_mut(sc)?;
        match entry.fault {
            Some(fault) => Err(fault.error()),
            None => Ok(entry),
        }
    }

    fn note_fault(&mut self, sc: SwapchainHandle, fault: PresentFault) {
        if let Ok(entry) = self.entry_mut(sc) {
            if entry.fault.is_none_or(|f| f == PresentFault::Unbuilt) {
                entry.fault = Some(fault);
            }
        }
    }

    fn replace_entry(
        &mut self,
        sc: SwapchainHandle,
        rebuilt: SwapchainEntry,
    ) -> Result<SwapchainEntry, SwapchainEntry> {
        if self.shutting_down {
            return Err(rebuilt);
        }
        match self.table.get_mut(sc.index(), sc.generation()) {
            Some(entry) => Ok(std::mem::replace(entry, rebuilt)),
            None => Err(rebuilt),
        }
    }

    #[cfg(test)]
    fn take_reclaimable(
        &mut self,
        judge: impl FnMut(&Retired, Option<&SwapchainEntry>) -> Blocker,
    ) -> Reclaimed {
        self.take_reclaimable_for(None, true, judge)
    }

    fn take_reclaimable_for(
        &mut self,
        surface_filter: Option<u64>,
        allow_idle_wait: bool,
        mut judge: impl FnMut(&Retired, Option<&SwapchainEntry>) -> Blocker,
    ) -> Reclaimed {
        let wait_in_flight = self.retired.iter().any(|r| r.idle == IdleWait::Claimed);
        let upto = self.retire_seq;
        let mut ready = Vec::new();
        let mut idle_claim: Option<IdleClaim> = None;
        let mut wake_needed = false;
        let mut i = 0;
        while i < self.retired.len() {
            if let Some(target_gen) = surface_filter
                && self.retired[i].entry.surface.as_ref().is_none_or(|s| s.generation != target_gen)
            {
                i += 1;
                continue;
            }
            let successor = self.retired[i]
                .successor
                .and_then(|s| self.table.get(s.index(), s.generation()));
            let orphan = successor.is_none();
            let blocker = judge(&self.retired[i], successor);
            if blocker != Blocker::Nothing {
                self.retired[i].tell_unproven();
            }
            match blocker {
                Blocker::Nothing => {
                    let entry = self.retired.swap_remove(i).entry;
                    if entry.vk_swapchain.is_some()
                        && let Some(surface) = entry.surface.as_ref()
                    {
                        self.cleaning_surfaces.push(surface.generation);
                    }
                    ready.push(entry);
                    continue;
                }
                Blocker::Presentation => {
                    let r = &mut self.retired[i];
                    if orphan {
                        wake_needed = true;
                        let queue = r.entry.present_queue;
                        if allow_idle_wait && !wait_in_flight && r.idle == IdleWait::NotNeeded && idle_claim.is_none_or(|c| c.queue == queue) {
                            r.idle = IdleWait::Claimed;
                            idle_claim = Some(IdleClaim { upto, queue });
                        }
                    }
                }
                Blocker::Other => {
                    wake_needed = true;
                }
            }
            i += 1;
        }
        Reclaimed { ready, idle_claim, pending: wake_needed }
    }

    /// Records the claimed wait's result; true when its entries may now be destroyed.
    fn settle_idle(&mut self, waited: Result<(), vk::Result>, claim: IdleClaim) -> bool {
        let released = matches!(waited, Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST));
        for r in &mut self.retired {
            if released && r.retired_seq <= claim.upto && r.entry.present_queue == claim.queue {
                r.idle = IdleWait::Done;
            } else if !released && r.idle == IdleWait::Claimed {
                r.idle = IdleWait::NotNeeded;
            }
        }
        released
    }
}

struct SurfaceSlot {
    surface: Option<SurfaceRef>,
    win32_hwnd: usize,
    lazy_win32: Option<fn() -> Option<(usize, usize)>>,
    /// The window this card shows no pictures in: it is not asked again.
    refused: Option<usize>,
}

impl SurfaceSlot {
    /// Installs `created` and hands back the surface it replaces; the caller drops it with no lock held, and it dies only with its last holder.
    fn swap_in(&mut self, created: SurfaceRef, hwnd: usize) -> Option<SurfaceRef> {
        self.win32_hwnd = hwnd;
        self.surface.replace(created)
    }
}

struct Core {
    device: Arc<VkDevice>,
    resources: Arc<ResourceStore>,
    surface: Mutex<SurfaceSlot>,
    present_wait: Option<ash::khr::present_wait::Device>,
    present_pool: Mutex<vk::CommandPool>,
    has_writers: AtomicBool,
    state: Mutex<SwapchainState>,
    retired_done: Condvar,
    wish: Wish,
    through: through::Confirms,
    answers: answers::Answers,
    parked: Mutex<parked::Parked>,
    /// Whether any present is parked.
    stands_still: AtomicBool,
    /// The timeline that says how far the card is with the pictures shown for frame generation; made with the first of them.
    card_done: std::sync::OnceLock<Option<FenceHandle>>,
    card_clock: card_clock::CardClock,
    screen_by: std::sync::OnceLock<fn() -> Option<(Duration, String)>>,
}

pub struct SwapchainManager {
    core: Arc<Core>,
    thread: Option<PresentThread>,
    quiesce_lock: Mutex<()>,
}

// Retains unsettled WSI handles and the device Arc past Drop so neither VkSurfaceKHR nor VkDevice is destroyed underneath a live swapchain.
fn preserve_unsettled_for_drop_with<T>(
    state: &Mutex<SwapchainState>,
    surface: &Mutex<SurfaceSlot>,
    keep_alive: T,
) {
    let (entries, retired) = {
        let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
        st.shutting_down = true;
        (st.table.drain(), st.retired.drain(..).collect::<Vec<_>>())
    };
    let surface = surface.lock().unwrap_or_else(|e| e.into_inner()).surface.take();
    std::mem::forget((entries, retired, surface, keep_alive));
}

impl SwapchainManager {
    // Joins the present thread; it runs before the queues are locked for shutdown, since a present job waits on them.
    fn stop_present_thread(&self) {
        if let Some(thread) = &self.thread {
            thread.stop();
        }
        self.core.through.end();
    }

    // Runs before shutdown takes the queue locks and is serialized end to end; true only when every WSI object is confirmed complete or the device is lost or gone.
    pub(crate) fn quiesce_for_shutdown(&self) -> bool {
        self.stop_present_thread();
        let core = &self.core;
        core.lock_state().shutting_down = true;
        core.retired_done.notify_all();
        if core.device.diag.is_device_lost() || core.device.try_live_read().is_none() {
            return true;
        }
        core.has_writers.store(false, Ordering::Release);
        let settled = quiesce_serialized(
            &self.quiesce_lock,
            &core.state,
            |entry| core.retire(entry, None, false),
            || core.reclaim(),
            || core.device.wait_idle(),
        );
        core.retired_done.notify_all();
        if !settled {
            tracing::warn!("swapchain: WSI completion is unconfirmed on a live device after the shutdown quiesce; the swapchains, surface and device are left undestroyed");
        }
        settled
    }

    fn preserve_unsettled_for_drop(&self) {
        preserve_unsettled_for_drop_with(
            &self.core.state,
            &self.core.surface,
            Arc::clone(&self.core.device),
        );
    }
}

impl Drop for SwapchainManager {
    fn drop(&mut self) {
        if self.quiesce_for_shutdown() {
            self.core.device.wait_idle();
            if !self.destroy_vk_children() {
                self.preserve_unsettled_for_drop();
            }
        } else {
            self.preserve_unsettled_for_drop();
        }
    }
}
#[cfg(test)]
mod answers_tests;
#[cfg(test)]
mod device_tests;
#[cfg(test)]
mod lateness_tests;
#[cfg(test)]
mod pace_tests;
#[cfg(test)]
mod paced_tests;
#[cfg(test)]
mod pair_card_tests;
#[cfg(test)]
mod parked_tests;
#[cfg(test)]
mod present_fence_tests;
#[cfg(test)]
mod present_tests;
#[cfg(test)]
mod query_error_tests;
#[cfg(test)]
mod quiesce_tests;
#[cfg(test)]
mod rebuild_tests;
#[cfg(test)]
mod teardown_tests;
#[cfg(test)]
mod stash_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod wish_tests;
