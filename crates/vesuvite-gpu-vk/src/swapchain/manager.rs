use std::sync::MutexGuard;
use std::time::Instant;

use super::acquire::{AcquireOutcome, acquire_until};
use super::build::{OnDevice, surface_shows_pictures};
use super::helpers::vk_err;
use super::rebuild::{NotAsWanted, Want, admitted, make, rebuild_with, renew, resized};
use super::parked::{Parked, REST, given_up, make_way};
use super::submits::hand_over_in_order;
use super::paced::CardSays;
use super::present_halves::AtOnce;
use super::wish::EXTRA_ACQUIRE_BUDGET;
use super::*;
use crate::vk_backend::StartError;

impl SwapchainManager {
    pub fn new(
        device: Arc<VkDevice>,
        resources: Arc<ResourceStore>,
        surface_desc: WindowSurfaceDesc,
    ) -> Result<Self, StartError> {
        let inst = &device.instance;
        let (surface, win32_hwnd, lazy_win32) = match surface_desc {
            WindowSurfaceDesc::Wayland { display, surface } => {
                let loader = ash::khr::wayland_surface::Instance::new(&inst.entry, &inst.instance);
                let info = vk::WaylandSurfaceCreateInfoKHR::default()
                    .display(display)
                    .surface(surface);
                let s = unsafe { loader.create_wayland_surface(&info, None) }
                    .map_err(|e| vk_err("vkCreateWaylandSurfaceKHR", e))?;
                (Some(s), 0, None)
            }
            WindowSurfaceDesc::Xcb { connection, window } => {
                let loader = ash::khr::xcb_surface::Instance::new(&inst.entry, &inst.instance);
                let info = vk::XcbSurfaceCreateInfoKHR::default()
                    .connection(connection)
                    .window(window);
                let s = unsafe { loader.create_xcb_surface(&info, None) }
                    .map_err(|e| vk_err("vkCreateXcbSurfaceKHR", e))?;
                (Some(s), 0, None)
            }
            WindowSurfaceDesc::Win32 { hinstance, hwnd } => {
                let s = create_win32_surface(inst, hinstance, hwnd)?;
                (Some(s), hwnd, None)
            }
            WindowSurfaceDesc::LazyWin32(factory) => (None, 0, Some(factory)),
            WindowSurfaceDesc::SurfaceFactory(factory) => (
                factory(inst.instance.handle().as_raw())
                    .filter(|&raw| raw != 0)
                    .map(vk::SurfaceKHR::from_raw),
                0,
                None,
            ),
            WindowSurfaceDesc::Headless => (None, 0, None),
        };
        let surface = surface.map(|s| SurfaceGen::on_device(&device, s));
        if let Some(surface) = &surface
            && !surface_shows_pictures(&device, surface.surface, win32_hwnd)
        {
            return Err(StartError::NoWindow { card: device.instance.device_name.clone() });
        }
        let windowed = surface.is_some() || lazy_win32.is_some();
        let present_wait = device
            .has_present_wait
            .then(|| ash::khr::present_wait::Device::new(&inst.instance, &device.raw));
        let present_pool = if windowed {
            create_present_pool(&device)?
        } else {
            vk::CommandPool::null()
        };
        let core = Arc::new(Core {
            device,
            resources,
            surface: Mutex::new(SurfaceSlot {
                surface,
                win32_hwnd,
                lazy_win32,
                refused: None,
            }),
            present_wait,
            present_pool: Mutex::new(present_pool),
            has_writers: AtomicBool::new(false),
            state: Mutex::new(SwapchainState::new()),
            retired_done: std::sync::Condvar::new(),
            wish: Wish::default(),
            through: Default::default(),
            answers: Default::default(),
            parked: Mutex::new(Parked::default()),
            stands_still: AtomicBool::new(false),
            card_done: Default::default(),
            card_clock: Default::default(),
            screen_by: Default::default(),
        });
        let thread = match PresentThread::for_surface(windowed, Arc::clone(&core) as Arc<dyn PresentWorker>) {
            Ok(t) => t,
            Err(err) => {
                core.destroy_present_pool();
                return Err(err.into());
            }
        };
        Ok(Self { core, thread, quiesce_lock: Mutex::new(()) })
    }

    pub fn has_present_thread(&self) -> bool {
        self.thread.is_some()
    }

    pub fn bind_writer(
        &self,
        swapchain: SwapchainHandle,
        image_index: u32,
        cmd: CmdListHandle,
    ) -> BackendResult<()> {
        let mut state = self.core.lock_state();
        let index = state.index_held(swapchain, image_index)?;
        state.bind_writer(swapchain, index, cmd)?;
        self.core.has_writers.store(true, Ordering::Release);
        Ok(())
    }

    pub fn take_writer_sync(&self, lists: &[CmdListHandle]) -> Option<WriterSync> {
        if !self.core.has_writers.load(Ordering::Acquire) {
            return None;
        }
        self.core.lock_state().take_writer_sync(lists)
    }

    pub fn restore_writer_sync(&self, sync: WriterSync) {
        self.core.lock_state().restore_writer_sync(sync.undo);
    }

    pub fn hdr_display_info(&self) -> Option<[f32; 3]> {
        if std::env::var("VSV_HDR").ok().as_deref() != Some("1") {
            return None;
        }
        let surface = self.core.resolve_surface(false).ok().flatten()?;
        let formats = unsafe {
            self.core
                .device
                .instance
                .surface_loader
                .get_physical_device_surface_formats(
                    self.core.device.instance.physical_device,
                    surface.surface,
                )
        }
        .ok()?;
        let has_hdr10 = formats.iter().any(|sf| {
            sf.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT
                && matches!(
                    sf.format,
                    vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32
                )
        });
        if !has_hdr10 {
            return None;
        }
        let max_nits = std::env::var("VSV_HDR_MAX_NITS")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 100.0)
            .unwrap_or(1000.0);
        Some([0.001, max_nits, max_nits])
    }

    pub fn create_swapchain(
        &self,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<SwapchainHandle> {
        if self.core.lock_state().shutting_down {
            return Err(BackendError::Other("swapchain manager is shutting down".into()));
        }
        let size = SwapchainSize { width, height, format, hdr10 };
        if let Some(thread) = &self.thread {
            thread.sync()?;
        }
        let created = self.core.create(size, self.thread.as_ref());
        if matches!(created, Err(BackendError::Unsupported(_))) {
            // It stays so, and the title asks at every present.
            std::thread::sleep(REST);
        }
        created
    }

    pub fn resize_swapchain(
        &self,
        swapchain: SwapchainHandle,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<()> {
        let size = SwapchainSize { width, height, format, hdr10 };
        match &self.thread {
            Some(thread) => thread.resize(swapchain, size),
            None => {
                let res = self.core.resize(swapchain, size);
                self.core.reclaim();
                res
            }
        }
    }

    pub fn destroy_swapchain(&self, swapchain: SwapchainHandle) {
        match &self.thread {
            Some(thread) => thread.destroy(swapchain),
            None => self.core.destroy(swapchain),
        }
    }

    pub fn acquire_next(&self, swapchain: SwapchainHandle) -> BackendResult<(u32, ImageId)> {
        match &self.thread {
            Some(thread) => {
                let beside_held = self.core.lock_state().is_extra(swapchain, self.core.wish.get().images);
                let acquired = thread.acquire(swapchain, beside_held.then_some(EXTRA_ACQUIRE_BUDGET));
                if acquired.is_err() && !beside_held && self.core.has_none_now(swapchain) {
                    std::thread::sleep(REST);
                }
                acquired
            }
            None => {
                let rebuilt = admitted(&self.core.state, &self.core.wish, &mut self.core.maker(), swapchain, None);
                self.core.reclaim();
                rebuilt?;
                self.core.lock_state().acquire_headless(swapchain)?.ok_or_else(|| BackendError::Other("windowed swapchain without a present thread".into()))
            }
        }
    }

    pub fn present(
        &self,
        swapchain: SwapchainHandle,
        image_index: u32,
        _tearing: bool,
        frame_id: u64,
    ) -> BackendResult<PresentStatus> {
        self.present_counted(swapchain, image_index, frame_id, vesuvite_gpu_abi::Shows::Uncounted)
    }

    /// The driver's answer to it is counted by what it `shows`.
    pub fn present_counted(&self, swapchain: SwapchainHandle, image_index: u32, frame_id: u64, shows: vesuvite_gpu_abi::Shows) -> BackendResult<PresentStatus> {
        if self.core.device.diag.is_device_lost() {
            return Err(self.core.fault(swapchain, PresentFault::DeviceLost));
        }
        let mut state = self.core.lock_state();
        let index = state.index_held(swapchain, image_index)?;
        let taken = state.take_present(swapchain, index, frame_id, self.core.device.has_present_id);
        self.core.has_writers.store(state.has_writers(), Ordering::Release);
        let (plan, status) = taken?;
        if let Some(plan) = plan.map(|plan| PresentPlan { shows, ..plan }) {
            match &self.thread {
                // Queued under the lock: present ids must reach the driver in rising order, whichever thread presents.
                Some(thread) => {
                    if let Some(plan) = thread.present(plan) {
                        tracing::warn!(image_index, "swapchain: a present came behind the end; its picture is given back");
                        state.note_presented(&plan, &given_up());
                    }
                }
                None => {
                    drop(state);
                    self.core.present(plan);
                }
            }
        }
        Ok(status)
    }

    pub fn client_size(&self, swapchain: SwapchainHandle) -> Option<[u32; 2]> {
        let state = self.core.lock_state();
        let entry = state.table.get(swapchain.index(), swapchain.generation())?;
        Some([entry.size.width, entry.size.height])
    }

    /// Whether the live one presents in the HDR10 colour space, whatever was asked for.
    pub fn is_hdr10(&self, swapchain: SwapchainHandle) -> bool {
        self.core.lock_state().entry_mut(swapchain).is_ok_and(|e| e.is_hdr10)
    }

    pub fn dpi(&self, swapchain: SwapchainHandle) -> Option<(u32, u32)> {
        let state = self.core.lock_state();
        let entry = state.table.get(swapchain.index(), swapchain.generation())?;
        Some((96, entry.size.height))
    }

    pub fn toggle_fullscreen(&self, swapchain: SwapchainHandle) {
        let mut state = self.core.lock_state();
        if let Some(entry) = state
            .table
            .get_mut(swapchain.index(), swapchain.generation())
        {
            entry.fullscreen = !entry.fullscreen;
        }
    }

    pub fn raw_swapchain(&self, swapchain: SwapchainHandle) -> Option<vk::SwapchainKHR> {
        let state = self.core.lock_state();
        state
            .table
            .get(swapchain.index(), swapchain.generation())
            .and_then(|entry| entry.vk_swapchain)
    }
}

impl PresentWorker for Core {
    fn acquire(&self, sc: SwapchainHandle, until: Option<Instant>) -> BackendResult<(u32, ImageId)> {
        Core::acquire(self, sc, until)
    }

    fn let_go(&self, sc: SwapchainHandle, token: u32) {
        self.lock_state().let_go(sc, token);
    }

    fn take_up(&self, sc: SwapchainHandle, token: u32) -> bool {
        self.lock_state().take_up(sc, token)
    }

    fn present(&self, plan: PresentPlan) {
        Core::present(self, plan);
    }

    fn prepare(&self, plan: &PresentPlan, mark: Option<u64>) -> bool {
        Core::prepare(self, plan, mark)
    }

    fn hand_over(&self, plan: PresentPlan) -> bool {
        Core::hand_over(self, plan)
    }

    fn acquire_now(&self, sc: SwapchainHandle) -> AtOnce {
        Core::acquire_now(self, sc)
    }

    fn wait_card(&self, mark: u64, at_most: Duration) -> CardSays {
        Core::wait_card(self, mark, at_most)
    }

    fn card_time(&self, mark: u64) -> Option<Instant> {
        Core::card_time(self, mark)
    }

    fn ways(&self) -> Option<&Mutex<super::lateness::Ways>> {
        self.present_wait.is_some().then(|| self.through.ways())
    }

    fn resize(&self, sc: SwapchainHandle, size: SwapchainSize) -> BackendResult<()> {
        Core::resize(self, sc, size)
    }

    fn destroy(&self, sc: SwapchainHandle) {
        Core::destroy(self, sc);
    }

    fn reclaim(&self) -> bool {
        let parked = self.with_parked(|parked| parked.go_on(self));
        if parked {
            make_way(&self.parked, &self.state, &self.wish, &mut self.maker());
        }
        Core::reclaim(self) | parked
    }
}

fn create_win32_surface(
    inst: &crate::instance::VkInstance,
    hinstance: usize,
    hwnd: usize,
) -> BackendResult<vk::SurfaceKHR> {
    let loader = ash::khr::win32_surface::Instance::new(&inst.entry, &inst.instance);
    let info = vk::Win32SurfaceCreateInfoKHR::default()
        .hinstance(hinstance as vk::HINSTANCE)
        .hwnd(hwnd as vk::HWND);
    unsafe { loader.create_win32_surface(&info, None) }
        .map_err(|e| vk_err("vkCreateWin32SurfaceKHR", e))
}

fn create_present_pool(device: &VkDevice) -> BackendResult<vk::CommandPool> {
    let info = vk::CommandPoolCreateInfo::default().queue_family_index(device.queue(QueueKind::Graphics).family);
    unsafe { device.raw.create_command_pool(&info, None) }.map_err(|e| vk_err("vkCreateCommandPool(present)", e))
}

impl Core {
    pub(super) fn lock_state(&self) -> MutexGuard<'_, SwapchainState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Latches `fault` on `sc` so no later call rebuilds it, and dumps a device loss once.
    pub(super) fn fault(&self, sc: SwapchainHandle, fault: PresentFault) -> BackendError {
        self.lock_state().note_fault(sc, fault);
        self.dump_if_lost(fault);
        fault.error()
    }

    fn dump_if_lost(&self, fault: PresentFault) {
        if fault == PresentFault::DeviceLost {
            if !self.device.diag.is_device_lost() {
                self.device.dump_gpu_hang_diagnostics_for(vesuvite_gpu_abi::HangReason::DeviceLost);
            }
            self.retired_done.notify_all();
        }
    }

    fn acquire(&self, sc: SwapchainHandle, until: Option<Instant>) -> BackendResult<(u32, ImageId)> {
        if self.device.diag.is_device_lost() {
            return Err(self.fault(sc, PresentFault::DeviceLost));
        }
        for attempt in 0..2 {
            let end = admitted(&self.state, &self.wish, &mut self.maker(), sc, until)?;
            // Behind the rebuild it may have made, which ends what was parked.
            if self.parked().holds() {
                return Err(Self::none_now());
            }
            let (vk_sc, pooled) = self
                .lock_state()
                .take_acquire_sem(sc, |f, v| self.device.read_fence(f).passed(v))?;
            let sem = match pooled {
                Some(sem) => sem,
                None => self.create_semaphores(1)?[0],
            };
            let outcome = acquire_until(end, |slice| unsafe {
                self.device.ext_swapchain.acquire_next_image(vk_sc, slice, sem, vk::Fence::null())
            });
            if let Ok(AcquireOutcome::Got(index)) = outcome {
                let held = self.lock_state().hold_image(sc, index, sem);
                if let Err(err) = &held {
                    tracing::error!(error = %err, index, "swapchain: acquired image could not be held");
                }
                return held;
            }
            if !self.lock_state().return_acquire_sem(sc, sem) {
                self.destroy_semaphores(&[sem]);
            }
            if let AcquireOutcome::Faulted(fault) = outcome? {
                tracing::error!(?fault, "swapchain: acquire faulted; the swapchain is not rebuilt");
                return Err(self.fault(sc, fault));
            }
            if self.lock_state().stay_for_held(sc, self.wish.get().images) {
                return Err(Self::out_of_date());
            }
            if until.is_some() {
                break;
            }
            if attempt == 0 {
                renew(&self.state, &self.wish, &mut self.maker(), sc)?;
            }
        }
        Err(Self::out_of_date())
    }

    fn present(&self, plan: PresentPlan) {
        if self.with_parked(|parked| parked.send(self, &plan, None)) {
            self.hand_over(plan);
        }
    }

    pub(super) fn hand_over_now(&self, plan: &PresentPlan) -> Presented {
        if self.device.diag.is_device_lost() {
            return Presented::Faulted(PresentFault::DeviceLost);
        }
        hand_over_in_order(|| self.reset_present_fence(plan.present_fence), || self.queue_present(plan))
    }

    pub(super) fn settle(&self, plan: &PresentPlan, presented: &Presented) {
        self.answers.settle(plan, presented, |plan| self.note_through(plan));
        match presented {
            Presented::Shown(_) => {}
            Presented::Refused(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                tracing::debug!(image = plan.image_index, "swapchain: a present was out of date; the swapchain is to be rebuilt");
            }
            Presented::Refused(result) => {
                tracing::error!(?result, image = plan.image_index, "swapchain: the window refused a present; the swapchain is to be rebuilt");
            }
            Presented::Unclear(result) => tracing::error!(
                ?result,
                image = plan.image_index,
                swapchain = ?plan.vk_swapchain,
                "swapchain: the driver does not say whether it took a present; the swapchain is to be rebuilt, and kept until the present's fence signals"
            ),
            Presented::Stranded { submitted, error } => tracing::error!(
                error = %error,
                image = plan.image_index,
                swapchain = ?plan.vk_swapchain,
                submitted,
                "swapchain: present failed; the image stays acquired until the swapchain is rebuilt"
            ),
            Presented::Faulted(fault) => {
                tracing::error!(?fault, image = plan.image_index, "swapchain: present faulted; the swapchain is not rebuilt");
                self.dump_if_lost(*fault);
            }
        }
        self.lock_state().note_presented(plan, presented);
    }

    fn reset_present_fence(&self, fence: vk::Fence) -> Result<(), vk::Result> {
        if fence == vk::Fence::null() {
            return Ok(());
        }
        unsafe { self.device.raw.reset_fences(&[fence]) }
    }

    fn queue_present(&self, plan: &PresentPlan) -> Result<bool, vk::Result> {
        let wait_sems = [plan.present_sem];
        let swapchains = [plan.vk_swapchain];
        let indices = [plan.image_index];
        let present_ids = [plan.present_id];
        let present_fences = [plan.present_fence];
        let mut present_id_info = vk::PresentIdKHR::default().present_ids(&present_ids);
        let mut present_fence_info =
            vk::SwapchainPresentFenceInfoEXT::default().fences(&present_fences);
        let mut present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_sems)
            .swapchains(&swapchains)
            .image_indices(&indices);
        if plan.present_id > 0 {
            present_info = present_info.push_next(&mut present_id_info);
        }
        if plan.present_fence != vk::Fence::null() {
            present_info = present_info.push_next(&mut present_fence_info);
        }
        self.device.queue_turn(plan.queue).present(&present_info)
    }

    fn create(&self, size: SwapchainSize, thread: Option<&PresentThread>) -> BackendResult<SwapchainHandle> {
        let Some(_alive) = self.device.try_live_read() else {
            return Err(BackendError::Other("swapchain manager is shutting down".into()));
        };
        if self.lock_state().shutting_down {
            return Err(BackendError::Other("swapchain manager is shutting down".into()));
        }
        let entry = make(&mut OnDevice { core: self, thread, settle: Duration::ZERO }, Want { size, wish: self.wish.get().images }, None).map_err(|f| f.error)?;
        match self.lock_state().insert_live(entry) {
            Ok(handle) => Ok(handle),
            Err(entry) => {
                self.cleanup_entry(entry);
                Err(BackendError::Other("swapchain manager is shutting down".into()))
            }
        }
    }

    pub(super) fn rebuild(&self, sc: SwapchainHandle, size: SwapchainSize) -> Result<(), NotAsWanted> {
        rebuild_with(&self.state, &self.wish, &mut self.maker(), sc, size)
    }

    fn resize(&self, sc: SwapchainHandle, size: SwapchainSize) -> BackendResult<()> {
        resized(&self.state, sc, self.rebuild(sc, size))
    }

    /// Without present fences what proves an old swapchain done are the pictures of the new one: a bound could wait for itself.
    pub(super) fn has_place(&self, sc: SwapchainHandle) -> bool {
        if !self.device.has_swapchain_maint1 {
            return true;
        }
        self.reclaim();
        let done = |e: &SwapchainEntry| card_through(e, |f| self.device.read_fence(f), |f| self.fence_status(f), self.device.diag.is_device_lost());
        self.lock_state().has_place(sc, done)
    }

    /// Reclaims until no orphan is left on `surface` or `budget` is over: Vulkan lets a new swapchain stand beside retired ones.
    pub(super) fn settle_surface(&self, surface: &SurfaceRef, budget: Duration) {
        let started = Instant::now();
        loop {
            self.reclaim();
            if !self.lock_state().surface_busy(surface.generation) || self.device.diag.is_device_lost() {
                return;
            }
            if started.elapsed() >= budget {
                tracing::debug!("swapchain: a retired swapchain is still on the window; the new one is made beside it");
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    pub(super) fn retire(&self, entry: SwapchainEntry, successor: Option<SwapchainHandle>, presented_all: bool) {
        let parked = entry.vk_swapchain.map(|raw| self.with_parked(|parked| parked.take(raw))).unwrap_or_default();
        retire_with(&self.state, entry, successor, presented_all, |sem, timeline, value| self.submit_drain(sem, timeline, value));
        for plan in parked {
            self.settle(&plan, &given_up());
        }
    }

    fn fence_status(&self, fence: vk::Fence) -> Result<bool, vk::Result> {
        let status = unsafe { self.device.raw.get_fence_status(fence) };
        if let Err(error) = status
            && error != vk::Result::ERROR_DEVICE_LOST
        {
            tell_failed_query("vkGetFenceStatus", error);
        }
        status
    }

    /// False also while the device is torn down: its children end with it, and none may be touched beside it.
    pub(super) fn reclaim(&self) -> bool {
        let Some(_alive) = self.device.try_live_read() else {
            return false;
        };
        reclaim_with_notify(
            &self.state,
            Some(&self.retired_done),
            None,
            true,
            |r, successor| judge(r, successor, |f| self.device.read_fence(f), |f| self.fence_status(f), self.device.has_swapchain_maint1, self.device.diag.is_device_lost()),
            |d| !self.device.diag.is_device_lost() && self.submit_drain(d.sem, d.timeline, d.value),
            |queue| self.wait_present_queue(queue),
            |entry| self.cleanup_entry(entry),
        )
    }

    pub(super) fn await_surface_retirement(&self, surface: &SurfaceRef, thread: &PresentThread) -> BackendResult<()> {
        wait_surface_retirement(
            &self.state,
            &self.retired_done,
            surface.generation,
            SURFACE_RETIRE_BUDGET,
            || thread.wake_reclaim(),
            || self.device.diag.is_device_lost(),
        )
    }

    fn wait_present_queue(&self, queue: QueueKind) -> Result<(), vk::Result> {
        if self.device.diag.is_device_lost() {
            return Err(vk::Result::ERROR_DEVICE_LOST);
        }
        let waited = self.device.wait_present_queue_idle(queue);
        if waited == Err(vk::Result::ERROR_DEVICE_LOST) {
            self.dump_if_lost(PresentFault::DeviceLost);
        }
        waited
    }

    fn destroy(&self, sc: SwapchainHandle) {
        let removed = {
            let mut state = self.lock_state();
            let removed = state.table.remove(sc.index(), sc.generation());
            self.has_writers
                .store(state.has_writers(), Ordering::Release);
            removed
        };
        if let Some(entry) = removed {
            self.retire(entry, None, false);
            self.reclaim();
        }
    }

    pub(super) fn resolve_surface(&self, allow_replace: bool) -> BackendResult<Option<SurfaceRef>> {
        let mut slot = self.surface.lock().unwrap_or_else(|e| e.into_inner());
        let Some(factory) = slot.lazy_win32 else {
            return Ok(slot.surface.clone());
        };
        let Some((hinstance, hwnd)) = factory() else {
            return Err(BackendError::Other("title window is not ready yet".into()));
        };
        if slot.surface.is_some() && (slot.win32_hwnd == hwnd || !allow_replace) {
            return Ok(slot.surface.clone());
        }
        let cannot = || StartError::NoWindow { card: self.device.instance.device_name.clone() }.into_backend();
        if slot.refused == Some(hwnd) {
            return Err(cannot());
        }
        let created = SurfaceGen::on_device(&self.device, create_win32_surface(&self.device.instance, hinstance, hwnd)?);
        if !surface_shows_pictures(&self.device, created.surface, hwnd) {
            slot.refused = Some(hwnd);
            return Err(cannot());
        }
        let old = slot.swap_in(Arc::clone(&created), hwnd);
        drop(slot);
        drop(old);
        Ok(Some(created))
    }

    pub(super) fn create_semaphores(&self, count: usize) -> BackendResult<Vec<vk::Semaphore>> {
        let info = vk::SemaphoreCreateInfo::default();
        let mut sems = Vec::with_capacity(count);
        for _ in 0..count {
            match unsafe { self.device.raw.create_semaphore(&info, None) } {
                Ok(sem) => sems.push(sem),
                Err(e) => {
                    self.destroy_semaphores(&sems);
                    return Err(vk_err("vkCreateSemaphore", e));
                }
            }
        }
        Ok(sems)
    }

    pub(super) fn destroy_semaphores(&self, sems: &[vk::Semaphore]) {
        for &sem in sems {
            if sem != vk::Semaphore::null() {
                unsafe { self.device.raw.destroy_semaphore(sem, None) };
            }
        }
    }

    pub(super) fn destroy_chain_sync(&self, chain: &ImageChain) {
        if chain.to_present != vk::CommandBuffer::null() {
            let pool = self.present_pool.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { self.device.raw.free_command_buffers(*pool, &[chain.to_present]) };
        }
        self.destroy_semaphores(&[chain.present_sem]);
        if chain.present_fence != vk::Fence::null() {
            unsafe { self.device.raw.destroy_fence(chain.present_fence, None) };
        }
        self.device.destroy_fence(chain.timeline);
    }

    pub(super) fn cleanup_entry(&self, entry: SwapchainEntry) {
        let windowed = entry.vk_swapchain.is_some();
        for chain in entry.chains {
            if windowed {
                self.resources.unregister_swapchain_image(chain.image);
            } else {
                self.resources.destroy_image(chain.image);
            }
            if let Some(held) = &chain.held {
                self.destroy_semaphores(&[held.acquire_sem]);
            }
            self.destroy_chain_sync(&chain);
        }
        for a in entry.acquire_pool {
            self.destroy_semaphores(&[a.sem]);
        }
        if let Some(vk_sc) = entry.vk_swapchain {
            self.through.leave(vk_sc);
            unsafe { self.device.ext_swapchain.destroy_swapchain(vk_sc, None) };
        }
        drop(entry.surface);
    }
}
