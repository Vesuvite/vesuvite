#[allow(unused_imports)]
use super::*;
use crate::hdr::Encoding;
use crate::planes::Source;

mod window_lines;

#[path = "present_pair.rs"]
mod pair;
use pair::Back;

#[path = "give_back.rs"]
mod give_back;

static POISONED_PRESENT: vesuvite_core::FaultCounter =
    vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.present", "poisoned")
        .what("Present list refused because a recording call on it was refused");

/// Frames in a row that were not shown, for the log.
static NOT_SHOWN: AtomicU64 = AtomicU64::new(0);

pub(super) fn discard_present_slot_from(pool: &mut PresentPool, cmd: CmdListHandle) -> bool {
    let before = pool.slots.len();
    pool.slots.retain(|slot| slot.cmd != cmd);
    pool.slots.len() != before
}

/// What one present shows: the planes laid over the title's picture that can be, and all that is held for them.
struct Layout {
    size: [u32; 2],
    format: DxgiFormat,
    over: Vec<Source>,
    held: Vec<Arc<crate::resource::HostTexture>>,
}

struct PreparedPresentSlot {
    cmd: CmdListHandle,
}

#[allow(clippy::too_many_arguments)]
fn prepare_present_slot_with(
    present_pool: &Mutex<PresentPool>,
    frame: u64,
    create_cmd: impl FnOnce() -> Result<CmdListHandle, ()>,
    wait_fence: impl FnOnce(u64) -> bool,
    device_removed_reason: impl FnOnce() -> Option<String>,
    retire_layer: impl FnOnce(CmdListHandle, u64),
    quarantine_layer: impl FnOnce(CmdListHandle, u64),
    open_cmd: impl FnOnce(CmdListHandle) -> Result<(), ()>,
    discard_slot: impl FnOnce(CmdListHandle),
) -> Result<PreparedPresentSlot, &'static str> {
    let (cmd, prev_fence, is_fresh) = {
        let mut pool = present_pool.lock().unwrap_or_else(|e| e.into_inner());
        let slot_i = pool.next % PRESENT_SLOTS;
        pool.next = (slot_i + 1) % PRESENT_SLOTS;
        if slot_i < pool.slots.len() {
            let slot = &pool.slots[slot_i];
            (slot.cmd, slot.fence_val, false)
        } else {
            drop(pool);
            let Ok(new_cmd) = create_cmd() else {
                return Err("create_cmd_list failed");
            };
            let mut pool = present_pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.slots.push(PresentSlot {
                cmd: new_cmd,
                fence_val: 0,
                held_planes: Vec::new(),
                held_overlay: Vec::new(),
            });
            (new_cmd, 0, true)
        }
    };
    if !is_fresh {
        if prev_fence > 0 {
            let wt = Instant::now();
            let settled = wait_fence(prev_fence);
            PROF_PRESENT_WAIT.add_slot(wt.elapsed().as_nanos() as u64);
            if !settled {
                tracing::warn!(
                    frame,
                    prev_fence,
                    cmd = cmd.index(),
                    "host: present slot fence wait failed; leaving slot unavailable"
                );
                if let Some(reason) = device_removed_reason() {
                    tracing::error!(
                        frame,
                        prev_fence,
                        cmd = cmd.index(),
                        reason = %reason,
                        "host: device removed while waiting on present slot; quarantining present layer"
                    );
                    quarantine_layer(cmd, prev_fence);
                }
                return Err("present slot fence wait failed");
            }
            retire_layer(cmd, prev_fence);
        }
        {
            let mut pool = present_pool.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = pool.slots.iter_mut().find(|s| s.cmd == cmd) {
                slot.held_planes.clear();
                slot.held_overlay.clear();
            }
        }
        if open_cmd(cmd).is_err() {
            discard_slot(cmd);
            return Err("open_cmd_list failed");
        }
    }
    Ok(PreparedPresentSlot { cmd })
}

#[allow(clippy::too_many_arguments)]
fn finish_composite_submit_with<L, E: std::fmt::Display>(
    present_pool: &Mutex<PresentPool>,
    cmd: CmdListHandle,
    frame: u64,
    mut present_layer: Option<L>,
    held_planes: &[Arc<crate::resource::HostTexture>],
    overlay_bufs: Option<Vec<OwnedBuffer>>,
    close_layer: impl FnOnce(&mut L, CmdListHandle),
    abort_layer: impl FnOnce(L),
    fail_layer: impl FnOnce(L),
    submit_layer: impl FnOnce(L, CmdListHandle, u64),
    close_cmd: impl FnOnce(CmdListHandle) -> Result<(), E>,
    is_poisoned: impl FnOnce(CmdListHandle) -> bool,
    bind_writer: impl FnOnce(CmdListHandle) -> Result<(), E>,
    submit_cmd: impl FnOnce(CmdListHandle) -> Result<u64, E>,
    cleanup_aborted: impl FnOnce(CmdListHandle),
) -> Result<u64, &'static str> {
    if let Some(layer) = present_layer.as_mut() {
        close_layer(layer, cmd);
    }
    let abort_reason = if let Err(e) = close_cmd(cmd) {
        tracing::error!(error = %e, frame, "host: the composite could not be closed");
        Some("close_cmd_list failed")
    } else if is_poisoned(cmd) {
        Some("the composite's recording was poisoned")
    } else if let Err(e) = bind_writer(cmd) {
        tracing::error!(error = %e, frame, "host: the composite could not be bound to its swapchain image");
        Some("swapchain_bind_writer failed")
    } else {
        None
    };
    if let Some(why) = abort_reason {
        cleanup_aborted(cmd);
        if let Some(l) = present_layer.take() {
            abort_layer(l);
        }
        return Err(why);
    }
    match submit_cmd(cmd) {
        Ok(v) => {
            {
                let mut pool = present_pool.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(slot) = pool.slots.iter_mut().find(|s| s.cmd == cmd) {
                    slot.fence_val = v;
                    slot.held_planes.clear();
                    slot.held_planes.extend_from_slice(held_planes);
                    slot.held_overlay = overlay_bufs.unwrap_or_default();
                }
            }
            if let Some(l) = present_layer.take() {
                submit_layer(l, cmd, v);
            }
            Ok(v)
        }
        Err(e) => {
            tracing::warn!(error = %e, frame, "host: present composite submit failed; aborting acquired image safely");
            if let Some(l) = present_layer.take() {
                fail_layer(l);
            }
            cleanup_aborted(cmd);
            Err("present composite submit failed")
        }
    }
}

pub(super) fn compute_drain_target(
    frame_latency: u32,
    capture_this_frame: bool,
    submitted_val: Option<u64>,
    ring_fences: [u64; 3],
    cur_ring: usize,
) -> Option<u64> {
    if capture_this_frame || frame_latency == 0 {
        return submitted_val;
    }
    let behind = if frame_latency == 1 { 2 } else { 1 };
    let prev = ring_fences[(cur_ring + behind) % 3];
    (prev > 0).then_some(prev)
}

impl Host {
    pub(super) fn run_dump_targets(&self, lists: &[&HostList]) {
        let Some(target_frame) = crate::capture::dump_frame() else {
            return;
        };
        let mut seen = std::collections::BTreeSet::new();
        let mut targets = Vec::new();
        for l in lists {
            for t in l.take_dump_targets() {
                if targets.len() < 256 && seen.insert(t.0) {
                    targets.push(t);
                }
            }
        }
        if !targets.is_empty() {
            static DUMP_SEQ: AtomicU64 = AtomicU64::new(0);
            let dir = crate::capture::dump_dir(target_frame);
            let _ = std::fs::create_dir_all(&dir);
            for (img, w, h, fmt, label) in targets {
                if crate::capture::format_bpp(fmt).is_none() {
                    continue;
                }
                let idx = DUMP_SEQ.fetch_add(1, Ordering::Relaxed);
                if idx >= 256 {
                    break;
                }
                let path = dir.join(format!("rt-{idx:02}-img{}-{w}x{h}.png", img.index()));
                crate::capture::capture_image_to_path(self, img, w, h, fmt, &label, &path);
            }
        }
    }

    pub(crate) fn present_image(&self, image: ImageId, width: u32, height: u32, format: DxgiFormat, frame: u64) -> bool {
        let Some(fmt) = swap_format(format) else {
            tracing::warn!(format = format.0, "present: unsupported format");
            return false;
        };
        // No plane of the title comes with it: taken as SDR.
        self.present_planes(Source { image, format: fmt, encoding: Encoding::Sdr }, width.max(1), height.max(1), &[], &[], frame, None, crate::capture::readback_of(frame))
    }

    /// The swapchain, made or resized to what this present shows; `None` when that failed, which is said.
    fn swapchain_for(&self, width: u32, height: u32, format: DxgiFormat, frame: u64) -> Option<SwapchainHandle> {
        let mut guard = self.swapchain.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(windows)]
        if let Some(state) = guard.as_ref()
            && !win32_window::shown_window_alive()
        {
            tracing::warn!(frame, "host: title window was destroyed; recreating swapchain for current window");
            let handle = state.handle;
            *guard = None;
            drop(guard);
            self.backend.destroy_swapchain(handle);
            win32_window::clear_shown_window();
            guard = self.swapchain.lock().unwrap_or_else(|e| e.into_inner());
        }
        let hdr = crate::hdr::hdr_enabled() && self.caps.supports_hdr10;
        Some(match guard.as_mut() {
            Some(state) => {
                if (state.width, state.height, state.format, state.hdr) != (width, height, format, hdr) {
                    if let Err(e) = self.backend.resize_swapchain(state.handle, width, height, format, hdr) {
                        tracing::warn!(error = %e, width, height, format = format.0, "host: resize_swapchain failed");
                        return None;
                    }
                    state.width = width;
                    state.height = height;
                    state.format = format;
                    state.hdr = hdr;
                    #[cfg(windows)]
                    win32_window::update_oversized_for_extent(width, height);
                    tracing::info!(width, height, format = format.0, hdr, frame, "host: swapchain resized");
                }
                state.handle
            }
            None => match self.backend.create_swapchain(width, height, format, hdr) {
                Ok(handle) => {
                    *guard = Some(SwapchainState { handle, width, height, format, hdr });
                    #[cfg(windows)]
                    win32_window::update_oversized_for_extent(width, height);
                    handle
                }
                Err(e) => {
                    tracing::warn!(error = %e, "host: create_swapchain failed");
                    return None;
                }
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn present_planes(
        &self,
        base: Source,
        width: u32,
        height: u32,
        over: &[Source],
        held_planes: &[Arc<crate::resource::HostTexture>],
        frame: u64,
        between: Option<&crate::dlssfg::Between>,
        mut readback: crate::capture::Readback,
    ) -> bool {
        use vesuvite_gpu_abi::BarrierLayout;
        let format = base.format;
        let rt = Instant::now();
        self.try_reap_in_flight();
        PROF_WAIT_REAP_NS.fetch_add(rt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let Some(sc) = self.swapchain_for(width, height, format, frame) else {
            return false;
        };
        let backs = match self.acquire_backs(sc, format, between, frame) {
            Ok(Some(backs)) => backs,
            Ok(None) => return false,
            Err(e) => {
                self.present_failed("swapchain_acquire_next", &e, frame);
                return false;
            }
        };
        let give_back = |why: &str| {
            self.give_back(sc, &backs, (BarrierLayout::UNDEFINED.0, true), [width, height], format, frame, why);
            false
        };
        let Back { token: idx, image: back, size: [back_w, back_h], format: back_fmt, .. } = backs.real;
        let PreparedPresentSlot { cmd } = match prepare_present_slot_with(
            &self.present_pool,
            frame,
            || self.backend.create_cmd_list(QueueKind::Graphics, true).map_err(|_| ()),
            |fence| self.wait_fence_raw(fence),
            || self.backend.device_removed_reason(),
            crate::cardzones::retire_present_layer,
            crate::cardzones::quarantine_present_layer,
            |c| self.backend.open_cmd_list(c).map_err(|_| ()),
            |c| self.discard_present_slot(c),
        ) {
            Ok(slot) => slot,
            Err(why) => return give_back(why),
        };
        let capture_cmd = if readback.any() { self.capture_transition(back, frame) } else { None };
        let want_capture = capture_cmd.is_some();
        let final_layout = if want_capture { BarrierLayout::COMMON.0 } else { BarrierLayout::DISPLAYED.0 };
        let present_layer = crate::cardzones::begin_present_layer(cmd);
        // A shot is of the title's picture: that one frame goes without our panels, and none does that is not read back.
        let panels = !(want_capture && readback.shot.is_some());
        let mut overlay_bufs = self.compose(cmd, &backs.real, base, over, final_layout, panels);
        if let (Some(ahead), Some(between)) = (&backs.generated, between) {
            let more = self.compose(cmd, ahead, between.picture, over, BarrierLayout::DISPLAYED.0, panels);
            overlay_bufs = match (overlay_bufs, more) {
                (Some(mut all), Some(more)) => {
                    all.extend(more);
                    Some(all)
                }
                (one, other) => one.or(other),
            };
        }
        let capture_this_frame = want_capture || sync_submit_on() || crate::capture::is_dumping_now();
        let submitted_val = match finish_composite_submit_with(
            &self.present_pool,
            cmd,
            frame,
            present_layer,
            held_planes,
            overlay_bufs,
            crate::cardzones::PresentLayer::close,
            crate::cardzones::PresentLayer::abort_unsubmitted,
            crate::cardzones::PresentLayer::submit_failed,
            crate::cardzones::PresentLayer::submitted,
            |c| self.backend.close_cmd_list(c),
            |c| self.refuse_poisoned(c, frame, "composite"),
            |c| {
                backs.all().try_for_each(|back| self.backend.swapchain_bind_writer(sc, back.token, c)).and_then(|()| {
                    capture_cmd.map_or(Ok(()), |pcmd| self.backend.swapchain_bind_writer(sc, idx, pcmd))
                })
            },
            |c| self.submit_graphics_tagged(QueueKind::Graphics, &[c], false, false, SubmitSource::Present),
            |c| {
                if let Some(pcmd) = capture_cmd {
                    self.backend.destroy_cmd_list(pcmd);
                }
                self.discard_present_slot(c);
            },
        ) {
            Ok(v) => v,
            Err(why) => return give_back(why),
        };
        if let Some(between) = between {
            crate::frame::retire(between.kept.clone());
        }
        let cur_ring = PRESENT_RING_IDX.load(Ordering::Relaxed) % 3;
        let next_ring = (cur_ring + 1) % 3;
        PRESENT_RING_FENCES[cur_ring].store(submitted_val, Ordering::Release);
        let ring_fences = std::array::from_fn(|i| PRESENT_RING_FENCES[i].load(Ordering::Acquire));
        let drain_target = compute_drain_target(
            self.sync_config.frame_latency,
            capture_this_frame,
            Some(submitted_val),
            ring_fences,
            cur_ring,
        );
        if let Some(v) = drain_target {
            let wt = Instant::now();
            self.wait_fence_raw(v);
            let after_wait = Instant::now();
            PROF_PRESENT_WAIT.add_lat(after_wait.duration_since(wt).as_nanos() as u64);
            self.reap_in_flight();
            PROF_WAIT_REAP_NS.fetch_add(after_wait.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        PRESENT_RING_IDX.store(next_ring, Ordering::Release);
        self.present_seq.fetch_add(1, Ordering::Release);
        self.backend.advance_descriptor_frame();
        let mut is_black = false;
        let mut capture_displayed = true;
        if let Some(pcmd) = capture_cmd {
            if let Some(shot) = readback.shot.take() {
                crate::capture::take_shot(shot, self, back, back_w, back_h, back_fmt);
            }
            if let Some(black) = crate::capture::capture_image(self, back, back_w, back_h, back_fmt, frame) {
                is_black = black;
            }
            match self.submit_graphics_tagged(QueueKind::Graphics, &[pcmd], false, false, SubmitSource::Present) {
                Ok(v) => {
                    let wt = Instant::now();
                    self.wait_fence_raw(v);
                    PROF_PRESENT_WAIT.add_cap(wt.elapsed().as_nanos() as u64);
                }
                Err(e) => {
                    tracing::warn!(error = %e, frame, "host: capture transition submit failed; aborting acquired image safely");
                    capture_displayed = false;
                }
            }
            self.backend.destroy_cmd_list(pcmd);
        }
        let shown = if capture_displayed {
            self.show_backs(sc, &backs, [width, height], format, frame)
        } else {
            self.give_back(sc, &backs, (BarrierLayout::COMMON.0, false), [width, height], format, frame, "capture transition submit failed");
            false
        };
        if crate::capture::is_dumping_now()
            && crate::capture::dump_frame().is_some_and(|tf| frame >= tf)
        {
            crate::rt::log_stats("dump_frame");
            tracing::info!(
                twins_alive = crate::resource::TWINS[0].load(Ordering::Relaxed),
                twins_failed = crate::resource::TWINS[1].load(Ordering::Relaxed),
                twins_to_depth = crate::resource::TWINS[2].load(Ordering::Relaxed),
                twins_to_colour = crate::resource::TWINS[3].load(Ordering::Relaxed),
                planes_drawn = crate::resource::PLANES[0].load(Ordering::Relaxed),
                plane_twins_not_loaded = crate::resource::PLANES[1].load(Ordering::Relaxed),
                "dump_frame: depth twin and plane stats"
            );
            crate::capture::flush_dump_frame();
        }
        crate::slotguard::frame();
        crate::texprobe::frame(self);
        crate::overlay::perf::frame();
        if shown {
            if backs.on { crate::overlay::perf::queued() } else { crate::overlay::perf::presented() }
        }
        crate::cardzones::frame();
        crate::resource::stencil_home::report(frame);
        let tick_now = Instant::now();
        let raw_capture_id = vesuvite_perf_format::recorder::session_id();
        let capture_id = if raw_capture_id != 0 && super::is_veprof_stats_active(raw_capture_id) {
            raw_capture_id
        } else {
            0
        };
        let (perf_frames_due, fps_due, mut fps_close) = advance_present_timers(tick_now, capture_id, window_lines::LINES.free());
        crate::overlay::frame_split::presented(tick_now, perf_frames_due.is_some());
        if let Some(frames) = perf_frames_due {
            let gpu_pct = self.backend.gpu_busy_percent_and_reset().map(f64::from);
            let copy_mb = COPY_BYTES.swap(0, Ordering::Relaxed) as f64 / (1024.0 * 1024.0) / frames;
            crate::overlay::perf::second(gpu_pct, copy_mb);
        }
        let drained_this_present = if capture_id != 0 {
            self.record_veprof_frame(capture_id, frame, tick_now)
        } else {
            false
        };
        if let Some((n, elapsed)) = fps_due {
            let fps_close = fps_close.take().unwrap_or_else(|| {
                let mut timers = PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner());
                close_fps_window_locked(&mut timers, capture_id, drained_this_present, take_shared_frame_counters)
            });
            self.window_over(frame, n, elapsed, fps_close, capture_id, tick_now);
        }
        memory_lines_at(tick_now);
        #[cfg(target_os = "linux")]
        super::slow_frame::presented(frame, tick_now, super::stats::vk_stats_on());
        crate::pipeline::save_lists_soon();
        is_black
    }

    /// Records and closes the capture's COMMON to DISPLAYED transition before the composite is submitted, so a failure here only skips the capture.
    fn capture_transition(&self, back: ImageId, frame: u64) -> Option<CmdListHandle> {
        use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout, BarrierSync, TextureBarrier};
        let pcmd = match self.backend.create_cmd_list(QueueKind::Graphics, true) {
            Ok(pcmd) => pcmd,
            Err(e) => {
                tracing::warn!(error = %e, frame, "host: no capture transition list; this frame is not captured");
                return None;
            }
        };
        let to_present = TextureBarrier {
            sync: [BarrierSync::ALL.0, BarrierSync::ALL.0],
            access: [BarrierAccess::COMMON.0, BarrierAccess::COMMON.0],
            layout: [BarrierLayout::COMMON.0, BarrierLayout::DISPLAYED.0],
            image: back,
            sub: crate::barriers::WHOLE,
            discard: false,
        };
        self.backend.cmd_barrier(pcmd, &[], &[to_present], &[]);
        if let Err(e) = self.backend.close_cmd_list(pcmd) {
            tracing::warn!(error = %e, frame, "host: the capture transition list did not close; this frame is not captured");
            self.backend.destroy_cmd_list(pcmd);
            return None;
        }
        if self.refuse_poisoned(pcmd, frame, "capture transition") {
            self.backend.destroy_cmd_list(pcmd);
            return None;
        }
        Some(pcmd)
    }

    /// Whether a present-path list that closed has a backend-refused recording: then it is discarded and counted, and must not be submitted.
    fn refuse_poisoned(&self, cmd: CmdListHandle, frame: u64, list: &'static str) -> bool {
        let Some(fault) = self.backend.cmd_fault(cmd) else {
            return false;
        };
        self.backend.discard_cmd_list(cmd);
        FAILED_SUBMITS.fetch_add(1, Ordering::Relaxed);
        let n = POISONED_PRESENT.hit();
        if vesuvite_core::should_warn_pow2(n) {
            tracing::error!(
                list,
                ?fault,
                frame,
                hits = n,
                "host: a present list was poisoned and not submitted (logged at power-of-two hits)"
            );
        }
        true
    }

    fn transition_acquired_to_displayed(
        &self,
        sc: SwapchainHandle,
        idx: u32,
        back: ImageId,
        old_layout: u32,
        discard: bool,
        frame: u64,
    ) -> bool {
        use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout, BarrierSync, TextureBarrier};
        let Ok(tcmd) = self.acquire_helper_list(QueueKind::Graphics) else {
            return false;
        };
        let to_displayed = TextureBarrier {
            sync: [BarrierSync::ALL.0, BarrierSync::ALL.0],
            access: [BarrierAccess::COMMON.0, BarrierAccess::COMMON.0],
            layout: [old_layout, BarrierLayout::DISPLAYED.0],
            image: back,
            sub: crate::barriers::WHOLE,
            discard,
        };
        self.backend.cmd_barrier(tcmd, &[], &[to_displayed], &[]);
        if let Err(e) = self.backend.close_cmd_list(tcmd) {
            tracing::warn!(error = %e, frame, "host: fallback DISPLAYED transition did not close");
            self.release_helper_list(QueueKind::Graphics, tcmd);
            return false;
        }
        if self.refuse_poisoned(tcmd, frame, "fallback DISPLAYED transition") {
            self.release_helper_list(QueueKind::Graphics, tcmd);
            return false;
        }
        if let Err(e) = self.backend.swapchain_bind_writer(sc, idx, tcmd) {
            tracing::warn!(error = %e, frame, "host: fallback DISPLAYED transition bind failed");
            self.release_helper_list(QueueKind::Graphics, tcmd);
            return false;
        }
        match self.submit_graphics_tagged(QueueKind::Graphics, &[tcmd], false, false, SubmitSource::Present) {
            Ok(v) => {
                self.retire_cmds_at(v, &[tcmd]);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, frame, "host: fallback DISPLAYED transition submit failed");
                self.backend.destroy_cmd_list(tcmd);
                false
            }
        }
    }

    fn discard_present_slot(&self, cmd: CmdListHandle) {
        let mut pool = self.present_pool.lock().unwrap_or_else(|e| e.into_inner());
        discard_present_slot_from(&mut pool, cmd);
        drop(pool);
        self.backend.destroy_cmd_list(cmd);
    }

    /// Hands the acquired image back to the backend, rebuilding the swapchain only when it is out of date.
    fn show(&self, sc: SwapchainHandle, idx: u32, extent: [u32; 2], format: DxgiFormat, frame: u64) -> bool {
        match self.backend.swapchain_present(sc, idx, false, frame) {
            Ok(vesuvite_gpu_abi::PresentStatus::OutOfDate) => {
                self.rebuild_out_of_date(sc, extent, format, frame);
                false
            }
            Ok(_) => {
                NOT_SHOWN.store(0, Ordering::Relaxed);
                true
            }
            Err(e) => {
                self.present_failed("swapchain_present", &e, frame);
                false
            }
        }
    }

    fn rebuild_out_of_date(&self, sc: SwapchainHandle, [width, height]: [u32; 2], format: DxgiFormat, frame: u64) {
        let hdr = crate::hdr::hdr_enabled() && self.caps.supports_hdr10;
        match self.backend.resize_swapchain(sc, width, height, format, hdr) {
            Ok(()) => {}
            Err(e) => tracing::warn!(error = %e, frame, "host: rebuilding the out-of-date swapchain failed"),
        }
    }

    fn present_failed(&self, op: &'static str, e: &vesuvite_gpu_abi::BackendError, frame: u64) {
        let reason = super::submit::hang_reason_for(e);
        if reason != vesuvite_gpu_abi::HangReason::DeviceLost {
            let in_a_row = NOT_SHOWN.fetch_add(1, Ordering::Relaxed) + 1;
            if vesuvite_core::should_warn_pow2(in_a_row) {
                tracing::warn!(op, error = %e, frame, in_a_row, "host: frame not shown (said at powers of two until one is)");
            }
        } else if self.dump_in_flight_summary(reason) == vesuvite_gpu_abi::HangGate::Dump {
            tracing::error!(op, error = %e, frame, "host: the device is lost; frames are no longer shown");
        }
    }

    pub(crate) fn present(
        &self,
        (texture, encoding): (&Arc<crate::resource::HostTexture>, Encoding),
        over: &[(Arc<crate::resource::HostTexture>, Encoding)],
        frame: u64,
        made: crate::titlecopy::Frame,
    ) -> bool {
        #[cfg(test)]
        crate::queue::asked_to_show(made);
        // Ahead of every way out: a present that does not ask leaves its frame's inputs behind. `frame` is a count for logs, captures and present ids, `made` the title's frame.
        let readback = crate::capture::readback_of(frame);
        let captured = || readback.any() || crate::capture::is_dumping_now();
        let layout = self.layout_of(texture, over);
        // The configuration this frame is shown in stands before anything is generated for it.
        let commit = || layout.as_ref().is_some_and(|l| self.swapchain_for(l.size[0], l.size[1], l.format, frame).is_some());
        // Held to the end: no other present generates or hands over a pair before this one's pictures are away.
        let laid_over = layout.as_ref().is_some_and(|l| !l.over.is_empty());
        let turn = crate::dlssfg::turn(self, (texture, encoding), laid_over, made, frame, captured, commit);
        let Some(Layout { size: [width, height], format, over, held }) = layout else {
            return false;
        };
        self.present_planes(Source { image: texture.image, format, encoding }, width, height, &over, &held, frame, turn.between.as_ref(), readback)
    }

    /// `None`, said, for a base plane that is not shown.
    fn layout_of(&self, texture: &Arc<crate::resource::HostTexture>, over: &[(Arc<crate::resource::HostTexture>, Encoding)]) -> Option<Layout> {
        let desc = self.backend.image_desc(texture.image);
        let Some(format) = swap_format(desc.format) else {
            tracing::warn!(format = desc.format.0, "present: unsupported base plane format");
            return None;
        };
        let mut layout = Layout { size: [(desc.width as u32).max(1), desc.height.max(1)], format, over: Vec::with_capacity(over.len()), held: Vec::with_capacity(1 + over.len()) };
        layout.held.push(texture.clone());
        for (plane, encoding) in over {
            let desc = self.backend.image_desc(plane.image);
            let Some(format) = swap_format(desc.format) else {
                continue;
            };
            layout.size = [layout.size[0].max(desc.width as u32), layout.size[1].max(desc.height)];
            layout.over.push(Source { image: plane.image, format, encoding: *encoding });
            layout.held.push(plane.clone());
        }
        Some(layout)
    }

    fn record_veprof_frame(&self, id: u64, frame: u64, tick_now: Instant) -> bool {
        let ext = FrameExternalSnapshot {
            draws: crate::draw::drawn(),
            dispatches: crate::draw::dispatched(),
            desc_writes: self.backend.descriptor_frame_stats().0,
            in_flight: self.in_flight.lock().unwrap_or_else(|e| e.into_inner()).entries.len() as u32,
            world_3d: crate::capture::world_first().is_some(),
            cpu: crate::overlay::frame_split::last_frame(),
            card_ns: self.backend.gpu_busy_ns().unwrap_or(0),
        };
        let Some(veprof_1hz_due) = commit_veprof_frame_locked_with(
            id,
            frame,
            tick_now,
            ext,
            take_shared_frame_counters,
            vesuvite_perf_format::recorder::elapsed_ns_for,
            crate::cardzones::commit_capture_frame,
        ) else {
            return false;
        };
        if veprof_1hz_due {
            super::record_veprof_1hz(id, &*self.backend);
        }
        true
    }
}

struct PresentTimers {
    perf_at: Option<Instant>,
    perf_frames: u64,
    fps_at: Option<Instant>,
    fps_frames: u32,
    host_id: Option<u64>,
    log_carry: VeprofWinAccum,
    log_carry_active: bool,
}

impl PresentTimers {
    const fn new() -> Self {
        Self {
            perf_at: None,
            perf_frames: 0,
            fps_at: None,
            fps_frames: 0,
            host_id: None,
            log_carry: VeprofWinAccum::ZERO,
            log_carry_active: false,
        }
    }
}

struct CapturePresent {
    id: u64,
    win: VeprofWinAccum,
    prev: VeprofFramePrev,
    last_present: Option<Instant>,
    veprof_1hz_last: Option<Instant>,
}

impl CapturePresent {
    fn new(id: u64) -> Self {
        Self {
            id,
            win: VeprofWinAccum::default(),
            prev: VeprofFramePrev::default(),
            last_present: None,
            veprof_1hz_last: None,
        }
    }
}

static PRESENT_TIMERS: Mutex<PresentTimers> = Mutex::new(PresentTimers::new());
static CAPTURE_PRESENT: Mutex<Option<CapturePresent>> = Mutex::new(None);

pub(crate) fn begin_veprof_present(id: u64) {
    if id == 0 {
        return;
    }
    *CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner()) = Some(CapturePresent::new(id));
}

pub(crate) fn end_veprof_present(id: u64) {
    if id == 0 {
        return;
    }
    let mut guard = CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_some_and(|cap| cap.id == id) {
        *guard = None;
    }
}

pub(crate) fn prepare_veprof_host(id: u64, header: vesuvite_perf_format::v1::RunHeader) {
    if id == 0 {
        return;
    }
    let mut timers = PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner());
    timers.host_id = Some(id);
    begin_veprof_present(id);
    super::prepare_veprof_stats(id, header);
}

pub(crate) fn begin_veprof_host(id: u64, header: vesuvite_perf_format::v1::RunHeader) {
    prepare_veprof_host(id, header);
    super::activate_veprof_stats(id);
}

pub(crate) fn freeze_veprof_host(id: u64) {
    if id == 0 {
        return;
    }
    let mut timers = PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner());
    if timers.host_id != Some(id) {
        return;
    }
    timers.host_id = None;
    end_veprof_present(id);
    super::freeze_veprof_stats(id);
}

pub(crate) fn end_veprof_host(id: u64) {
    if id == 0 {
        return;
    }
    let mut timers = PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner());
    if timers.host_id == Some(id) {
        timers.host_id = None;
    }
    end_veprof_present(id);
    super::end_veprof_stats(id);
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct SharedFrameDrain {
    exec_calls: u64,
    prep_ns: u64,
    submit_ns: u64,
    submit_cpu_ns: u64,
    sync_ns: u64,
    reap_ns: u64,
    present_wait: PresentWaitSample,
    prep: ParsedPrepFrame,
}

#[derive(Clone, Copy, Debug, Default)]
struct FrameExternalSnapshot {
    draws: u64,
    dispatches: u64,
    desc_writes: u64,
    in_flight: u32,
    world_3d: bool,
    /// The CPU's span in this frame.
    cpu: std::time::Duration,
    /// The card's busy time so far.
    card_ns: u64,
}

struct RecordedFrameStep {
    sample: vesuvite_perf_format::v1::FrameSample,
    veprof_1hz_due: bool,
}

struct FpsWindowClose {
    log_window: Option<VeprofWinAccum>,
    flush_shaders: bool,
    transfer_log: Option<(u64, u64, u64, u64)>,
}

fn take_shared_frame_counters_with(
    take_prep: impl FnOnce() -> (super::execute::PrepWindow, Option<String>),
) -> SharedFrameDrain {
    let exec_calls = PROF_EXEC_CALLS.swap(0, Ordering::Relaxed);
    let prep_ns = PROF_EXEC_PREP_NS.swap(0, Ordering::Relaxed);
    let submit_ns = PROF_EXEC_SUBMIT_NS.swap(0, Ordering::Relaxed);
    let submit_cpu_ns = PROF_SUBMIT_CPU_NS.swap(0, Ordering::Relaxed);
    let sync_ns = PROF_WAIT_SYNC_NS.swap(0, Ordering::Relaxed);
    let reap_ns = PROF_WAIT_REAP_NS.swap(0, Ordering::Relaxed);
    let present_wait = PROF_PRESENT_WAIT.take();
    let (prep_window, prep_line) = take_prep();
    let prep = prep_line
        .map(|line| parse_prep_phases_sample(&line))
        .unwrap_or_default()
        .with_longest_of(&prep_window);
    SharedFrameDrain {
        exec_calls,
        prep_ns,
        submit_ns,
        submit_cpu_ns,
        sync_ns,
        reap_ns,
        present_wait,
        prep,
    }
}

fn take_shared_frame_counters() -> SharedFrameDrain {
    take_shared_frame_counters_with(|| super::execute::take_prep_window(0.001))
}

fn advance_present_timers(
    tick_now: Instant,
    capture_id: u64,
    last_said: bool,
) -> (Option<f64>, Option<(f64, f64)>, Option<FpsWindowClose>) {
    let mut timers = PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner());
    timers.perf_frames += 1;
    let perf_due = if timers
        .perf_at
        .map_or(true, |t| tick_now.saturating_duration_since(t) >= std::time::Duration::from_secs(1))
    {
        let frames = timers.perf_frames.max(1) as f64;
        timers.perf_at = Some(tick_now);
        timers.perf_frames = 0;
        Some(frames)
    } else {
        None
    };
    let fps_due = if let Some(start) = timers.fps_at {
        timers.fps_frames += 1;
        let elapsed = tick_now.saturating_duration_since(start).as_secs_f64();
        // While the last window's lines are not out, this one goes on.
        if last_said && (timers.fps_frames >= 60 || elapsed >= 2.0) && timers.fps_frames > 0 && elapsed > 0.0 {
            let n = timers.fps_frames as f64;
            timers.fps_at = Some(tick_now);
            timers.fps_frames = 0;
            Some((n, elapsed))
        } else {
            None
        }
    } else {
        timers.fps_at = Some(tick_now);
        None
    };
    let off_fps_close = if capture_id == 0 && fps_due.is_some() {
        Some(close_fps_window_locked(&mut timers, 0, false, take_shared_frame_counters))
    } else {
        None
    };
    (perf_due, fps_due, off_fps_close)
}

fn close_fps_window_locked(
    timers: &mut PresentTimers,
    capture_id: u64,
    drained_this_present: bool,
    take_remainder: impl FnOnce() -> SharedFrameDrain,
) -> FpsWindowClose {
    let log_window = if timers.log_carry_active {
        if !drained_this_present {
            let rem = take_remainder();
            timers.log_carry.merge_drain(&rem);
        }
        timers.log_carry_active = false;
        Some(std::mem::take(&mut timers.log_carry))
    } else {
        None
    };
    let flush_shaders = if capture_id != 0 {
        let mut cap_guard = CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cap) = cap_guard.as_mut().filter(|c| c.id == capture_id) {
            cap.win = VeprofWinAccum::default();
            true
        } else {
            false
        }
    } else {
        false
    };
    let transfer_log = if super::stats::vk_stats_log_enabled() {
        Some(super::take_transfer_log_window(timers.host_id))
    } else {
        None
    };
    FpsWindowClose {
        log_window,
        flush_shaders,
        transfer_log,
    }
}

fn build_veprof_frame_step(
    cap: &mut CapturePresent,
    timers: &mut PresentTimers,
    frame: u64,
    tick_now: Instant,
    ext: FrameExternalSnapshot,
    take_counters: impl FnOnce() -> SharedFrameDrain,
) -> RecordedFrameStep {
    let drained = take_counters();
    timers.log_carry.merge_drain(&drained);
    timers.log_carry_active = true;

    let is_first = !cap.prev.initialized;
    let (sample, veprof_1hz_due) = if is_first {
        if cap.win.win_start_frame == 0 {
            cap.win.win_start_frame = frame;
        }
        cap.prev = VeprofFramePrev {
            draws: ext.draws,
            dispatches: ext.dispatches,
            desc_writes: ext.desc_writes,
            card_ns: ext.card_ns,
            initialized: true,
        };
        cap.last_present = Some(tick_now);
        cap.veprof_1hz_last = Some(tick_now);
        let phase = if ext.world_3d {
            vesuvite_perf_format::v1::FramePhase::FramePhase3d
        } else if ext.draws > 0 {
            vesuvite_perf_format::v1::FramePhase::Menu
        } else {
            vesuvite_perf_format::v1::FramePhase::Boot
        };
        (
            vesuvite_perf_format::v1::FrameSample {
                frame_index: frame,
                timestamp_ns: 0,
                phase: phase as i32,
                frame_us: 0,
                prep_us: 0,
                submit_us: 0,
                sync_us: 0,
                reap_us: 0,
                present_wait_us: 0,
                in_flight: ext.in_flight,
                exec_calls: 0,
                desc_writes: 0,
                draws: 0,
                dispatches: 0,
                prep_phases: Some(vesuvite_perf_format::v1::PrepPhaseBreakdown::from_array([0; 14])),
                cpu_us: 0,
                card_us: 0,
            },
            true,
        )
    } else {
        if cap.win.win_start_frame == 0 {
            cap.win.win_start_frame = frame;
        }
        cap.win.merge_drain(&drained);
        let frame_us = cap.last_present.map_or(0, |prev| {
            tick_now
                .saturating_duration_since(prev)
                .as_micros()
                .min(u64::MAX as u128) as u64
        });
        cap.last_present = Some(tick_now);
        let draws_delta = ext.draws.saturating_sub(cap.prev.draws);
        let dispatches_delta = ext.dispatches.saturating_sub(cap.prev.dispatches);
        let desc_delta = ext.desc_writes.saturating_sub(cap.prev.desc_writes);
        cap.prev.draws = ext.draws;
        cap.prev.dispatches = ext.dispatches;
        cap.prev.desc_writes = ext.desc_writes;
        let card_ns = ext.card_ns.saturating_sub(std::mem::replace(&mut cap.prev.card_ns, ext.card_ns));
        let due_1hz = cap.veprof_1hz_last.map_or(true, |last| {
            tick_now.saturating_duration_since(last) >= std::time::Duration::from_secs(1)
        });
        if due_1hz {
            cap.veprof_1hz_last = Some(tick_now);
        }
        let phase = if ext.world_3d {
            vesuvite_perf_format::v1::FramePhase::FramePhase3d
        } else if draws_delta > 0 {
            vesuvite_perf_format::v1::FramePhase::Menu
        } else {
            vesuvite_perf_format::v1::FramePhase::Boot
        };
        (
            vesuvite_perf_format::v1::FrameSample {
                frame_index: frame,
                timestamp_ns: 0,
                phase: phase as i32,
                frame_us,
                prep_us: drained.prep_ns / 1_000,
                submit_us: drained.submit_ns / 1_000,
                sync_us: drained.sync_ns / 1_000,
                reap_us: drained.reap_ns / 1_000,
                present_wait_us: drained.present_wait.total_ns() / 1_000,
                in_flight: ext.in_flight,
                exec_calls: drained.exec_calls.min(u32::MAX as u64) as u32,
                desc_writes: desc_delta,
                draws: draws_delta,
                dispatches: dispatches_delta,
                prep_phases: Some(vesuvite_perf_format::v1::PrepPhaseBreakdown::from_array(
                    drained.prep.phases_us,
                )),
                cpu_us: ext.cpu.as_micros() as u64,
                card_us: card_ns / 1_000,
            },
            due_1hz,
        )
    };
    RecordedFrameStep {
        sample,
        veprof_1hz_due,
    }
}

fn commit_veprof_frame_locked_with(
    id: u64,
    frame: u64,
    tick_now: Instant,
    ext: FrameExternalSnapshot,
    take_counters: impl FnOnce() -> SharedFrameDrain,
    elapsed_for: impl FnOnce(u64) -> Option<u64>,
    commit_frame: impl FnOnce(u64, u64, vesuvite_perf_format::v1::FrameSample) -> vesuvite_perf_format::recorder::Publish,
) -> Option<bool> {
    if id == 0 || !super::is_veprof_stats_active(id) {
        return None;
    }
    let mut timers = PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner());
    let mut cap_guard = CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner());
    let cap = cap_guard.as_mut().filter(|c| c.id == id)?;
    let mut step = build_veprof_frame_step(cap, &mut timers, frame, tick_now, ext, take_counters);
    if let Some(ts) = elapsed_for(id) {
        step.sample.timestamp_ns = ts;
        let _ = commit_frame(id, frame, step.sample);
    }
    Some(step.veprof_1hz_due)
}

#[cfg(test)]
fn sample_veprof_frame_locked(
    id: u64,
    frame: u64,
    tick_now: Instant,
    ext: FrameExternalSnapshot,
    take_counters: impl FnOnce() -> SharedFrameDrain,
) -> Option<RecordedFrameStep> {
    if id == 0 || !super::is_veprof_stats_active(id) {
        return None;
    }
    let mut timers = PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner());
    let mut cap_guard = CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner());
    let cap = cap_guard.as_mut().filter(|c| c.id == id)?;
    Some(build_veprof_frame_step(cap, &mut timers, frame, tick_now, ext, take_counters))
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ParsedPrepFrame {
    pub(super) phases_us: [u64; 14],
    pub(super) calls: u64,
    pub(super) lists: u64,
    pub(super) steps: u64,
    pub(super) refresh_steps: u64,
    pub(super) exact_steps: u64,
    pub(super) copy_steps: u64,
    pub(super) fill_steps: u64,
    pub(super) gpu_write_steps: u64,
    pub(super) helper_lists: u64,
    pub(super) open_sent: u64,
    pub(super) open_ordered: u64,
    pub(super) open_before_use: u64,
    pub(super) heap_sends: u64,
    pub(super) piece_copies: u64,
    pub(super) small_sends: u64,
    pub(super) helpers_found_open: u64,
    pub(super) helpers_opened_here: u64,
    pub(super) gfx_entry_caught_up_us: u64,
    pub(super) gfx_exit_caught_up_us: u64,
    pub(super) unphased_us: u64,
    pub(super) unphased_clamped: u64,
    pub(super) longest_total_ns: u64,
    pub(super) longest_phases_ns: [u64; 14],
}

#[derive(Default)]
struct VeprofWinAccum {
    exec_calls: u64,
    prep_ns: u64,
    submit_ns: u64,
    submit_cpu_ns: u64,
    sync_ns: u64,
    reap_ns: u64,
    present_wait: PresentWaitSample,
    prep_phases_us: [u64; 14],
    prep_calls: u64,
    prep_lists: u64,
    prep_steps: u64,
    prep_refresh_steps: u64,
    prep_exact_steps: u64,
    prep_copy_steps: u64,
    prep_fill_steps: u64,
    prep_gpu_write_steps: u64,
    prep_helper_lists: u64,
    prep_open_sent: u64,
    prep_open_ordered: u64,
    prep_open_before_use: u64,
    prep_heap_sends: u64,
    prep_piece_copies: u64,
    prep_small_sends: u64,
    prep_helpers_found_open: u64,
    prep_helpers_opened_here: u64,
    prep_gfx_entry_caught_up_us: u64,
    prep_gfx_exit_caught_up_us: u64,
    prep_unphased_us: u64,
    prep_unphased_clamped: u64,
    prep_longest_total_ns: u64,
    prep_longest_phases_ns: [u64; 14],
    #[cfg_attr(not(test), allow(dead_code))]
    win_start_frame: u64,
}

impl VeprofWinAccum {
    const ZERO: Self = Self {
        exec_calls: 0,
        prep_ns: 0,
        submit_ns: 0,
        submit_cpu_ns: 0,
        sync_ns: 0,
        reap_ns: 0,
        present_wait: PresentWaitSample::ZERO,
        prep_phases_us: [0; 14],
        prep_calls: 0,
        prep_lists: 0,
        prep_steps: 0,
        prep_refresh_steps: 0,
        prep_exact_steps: 0,
        prep_copy_steps: 0,
        prep_fill_steps: 0,
        prep_gpu_write_steps: 0,
        prep_helper_lists: 0,
        prep_open_sent: 0,
        prep_open_ordered: 0,
        prep_open_before_use: 0,
        prep_heap_sends: 0,
        prep_piece_copies: 0,
        prep_small_sends: 0,
        prep_helpers_found_open: 0,
        prep_helpers_opened_here: 0,
        prep_gfx_entry_caught_up_us: 0,
        prep_gfx_exit_caught_up_us: 0,
        prep_unphased_us: 0,
        prep_unphased_clamped: 0,
        prep_longest_total_ns: 0,
        prep_longest_phases_ns: [0; 14],
        win_start_frame: 0,
    };

    fn merge_drain(&mut self, drained: &SharedFrameDrain) {
        self.exec_calls = self.exec_calls.saturating_add(drained.exec_calls);
        self.prep_ns = self.prep_ns.saturating_add(drained.prep_ns);
        self.submit_ns = self.submit_ns.saturating_add(drained.submit_ns);
        self.submit_cpu_ns = self.submit_cpu_ns.saturating_add(drained.submit_cpu_ns);
        self.sync_ns = self.sync_ns.saturating_add(drained.sync_ns);
        self.reap_ns = self.reap_ns.saturating_add(drained.reap_ns);
        self.present_wait = self.present_wait.saturating_add(drained.present_wait);
        self.merge_prep(&drained.prep);
    }

    /// Whether any prepare data was seen (matching `PrepWindow::line()`), including count-only drains.
    fn has_prep_data(&self) -> bool {
        self.prep_calls > 0
            || self.prep_lists > 0
            || self.prep_steps > 0
            || self.prep_refresh_steps > 0
            || self.prep_exact_steps > 0
            || self.prep_copy_steps > 0
            || self.prep_fill_steps > 0
            || self.prep_gpu_write_steps > 0
            || self.prep_helper_lists > 0
            || self.prep_open_sent > 0
            || self.prep_open_ordered > 0
            || self.prep_open_before_use > 0
            || self.prep_heap_sends > 0
            || self.prep_piece_copies > 0
            || self.prep_small_sends > 0
            || self.prep_helpers_found_open > 0
            || self.prep_helpers_opened_here > 0
            || self.prep_phases_us.iter().any(|&us| us > 0)
            || self.prep_gfx_entry_caught_up_us > 0
            || self.prep_gfx_exit_caught_up_us > 0
            || self.prep_unphased_us > 0
            || self.prep_unphased_clamped > 0
            || self.prep_longest_total_ns > 0
    }

    fn merge_prep(&mut self, p: &ParsedPrepFrame) {
        for (dst, &src) in self.prep_phases_us.iter_mut().zip(&p.phases_us) {
            *dst = dst.saturating_add(src);
        }
        self.prep_calls = self.prep_calls.saturating_add(p.calls);
        self.prep_lists = self.prep_lists.saturating_add(p.lists);
        self.prep_steps = self.prep_steps.saturating_add(p.steps);
        self.prep_refresh_steps = self.prep_refresh_steps.saturating_add(p.refresh_steps);
        self.prep_exact_steps = self.prep_exact_steps.saturating_add(p.exact_steps);
        self.prep_copy_steps = self.prep_copy_steps.saturating_add(p.copy_steps);
        self.prep_fill_steps = self.prep_fill_steps.saturating_add(p.fill_steps);
        self.prep_gpu_write_steps = self.prep_gpu_write_steps.saturating_add(p.gpu_write_steps);
        self.prep_helper_lists = self.prep_helper_lists.saturating_add(p.helper_lists);
        self.prep_open_sent = self.prep_open_sent.saturating_add(p.open_sent);
        self.prep_open_ordered = self.prep_open_ordered.saturating_add(p.open_ordered);
        self.prep_open_before_use = self.prep_open_before_use.saturating_add(p.open_before_use);
        self.prep_heap_sends = self.prep_heap_sends.saturating_add(p.heap_sends);
        self.prep_piece_copies = self.prep_piece_copies.saturating_add(p.piece_copies);
        self.prep_small_sends = self.prep_small_sends.saturating_add(p.small_sends);
        self.prep_helpers_found_open = self.prep_helpers_found_open.saturating_add(p.helpers_found_open);
        self.prep_helpers_opened_here = self.prep_helpers_opened_here.saturating_add(p.helpers_opened_here);
        self.prep_gfx_entry_caught_up_us = self.prep_gfx_entry_caught_up_us.saturating_add(p.gfx_entry_caught_up_us);
        self.prep_gfx_exit_caught_up_us = self.prep_gfx_exit_caught_up_us.saturating_add(p.gfx_exit_caught_up_us);
        self.prep_unphased_us = self.prep_unphased_us.saturating_add(p.unphased_us);
        self.prep_unphased_clamped = self.prep_unphased_clamped.saturating_add(p.unphased_clamped);
        if p.longest_total_ns > self.prep_longest_total_ns {
            self.prep_longest_total_ns = p.longest_total_ns;
            self.prep_longest_phases_ns = p.longest_phases_ns;
        }
    }
}

#[derive(Default)]
struct VeprofFramePrev {
    draws: u64,
    dispatches: u64,
    desc_writes: u64,
    card_ns: u64,
    initialized: bool,
}

fn parse_scaled_count(raw: &str) -> Option<u64> {
    let v = raw.parse::<f64>().ok()?;
    if v.is_finite() && v >= 0.0 {
        Some((v / 1_000.0).round() as u64)
    } else {
        None
    }
}

fn parse_nonneg(raw: &str) -> Option<f64> {
    raw.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0)
}

/// A printed value that was per-frame milliseconds at `frames = 0.001`, as whole microseconds.
fn parse_us(raw: &str) -> Option<u64> {
    parse_nonneg(raw).map(|v| v.round() as u64)
}

/// The veprof phase a prepare part is recorded under: a part inside another is already out of its parent's lap, so it adds back to it.
fn prep_phase_index(name: &str) -> Option<usize> {
    let parent = match name {
        "side_stage" | "side_objects" | "side_heap" | "side_small" => "side",
        "ask_ranges" => "ask",
        "behind_find" => "behind",
        "flight_lists" => "flight",
        other => other,
    };
    vesuvite_perf_format::PREP_PHASE_NAMES.iter().position(|&n| n == parent)
}

impl ParsedPrepFrame {
    /// Takes the slowest call from the typed window, whole nanoseconds, in place of the line's two-decimal milliseconds.
    fn with_longest_of(mut self, window: &super::execute::PrepWindow) -> Self {
        self.longest_total_ns = 0;
        self.longest_phases_ns = [0; 14];
        if let Some((total, parts)) = window.longest_ns() {
            self.longest_total_ns = total;
            for (name, ns) in parts {
                if let Some(idx) = prep_phase_index(name) {
                    self.longest_phases_ns[idx] = self.longest_phases_ns[idx].saturating_add(ns);
                }
            }
        }
        self
    }
}

pub(super) fn parse_prep_phases_sample(line: &str) -> ParsedPrepFrame {
    let mut out = ParsedPrepFrame::default();
    let Some(open) = line.find('[') else {
        return out;
    };
    let head = &line[..open];
    for token in head.split_whitespace() {
        if let Some(raw) = token.strip_prefix("calls=")
            && let Some(v) = parse_scaled_count(raw)
        {
            out.calls = v;
        }
    }
    let rest = &line[open + 1..];
    let Some(close) = rest.find(']') else {
        return out;
    };
    for token in rest[..close].split_whitespace() {
        let Some((name, raw_val)) = token.split_once('=') else {
            continue;
        };
        if let Some(idx) = prep_phase_index(name)
            && let Some(us) = parse_us(raw_val)
        {
            out.phases_us[idx] = out.phases_us[idx].saturating_add(us);
        }
    }
    let tail = &rest[close + 1..];
    let tail = tail.split_once(" longest=[").map_or(tail, |(before, _)| before);
    for token in tail.split_whitespace() {
        if let Some(inner) = token.strip_prefix("open_objects=[").and_then(|s| s.strip_suffix(']')) {
            for part in inner.split(',') {
                if let Some((k, raw)) = part.split_once('=')
                    && let Some(v) = parse_scaled_count(raw)
                {
                    match k {
                        "sent" => out.open_sent = v,
                        "ordered" => out.open_ordered = v,
                        "before_use" => out.open_before_use = v,
                        _ => {}
                    }
                }
            }
            continue;
        }
        let Some((k, raw)) = token.split_once('=') else {
            continue;
        };
        let us_slot = match k {
            "gfx_entry_caught_up_ms" => Some(&mut out.gfx_entry_caught_up_us),
            "gfx_exit_caught_up_ms" => Some(&mut out.gfx_exit_caught_up_us),
            "unphased_ms" => Some(&mut out.unphased_us),
            _ => None,
        };
        if let Some(slot) = us_slot {
            *slot = parse_us(raw).unwrap_or(0);
            continue;
        }
        let Some(v) = parse_scaled_count(raw) else {
            continue;
        };
        match k {
            "unphased_clamped" => out.unphased_clamped = v,
            "lists" => out.lists = v,
            "steps" => out.steps = v,
            "refresh" => out.refresh_steps = v,
            "exact" => out.exact_steps = v,
            "copy" => out.copy_steps = v,
            "fill" => out.fill_steps = v,
            "gpu_write" => out.gpu_write_steps = v,
            "helper_lists" => out.helper_lists = v,
            "heap_sends" => out.heap_sends = v,
            "piece_copies" => out.piece_copies = v,
            "small_sends" => out.small_sends = v,
            "helpers_found_open" => out.helpers_found_open = v,
            "helpers_opened_here" => out.helpers_opened_here = v,
            _ => {}
        }
    }
    out
}

pub(super) fn parse_prep_phases_us(line: &str) -> [u64; 14] {
    parse_prep_phases_sample(line).phases_us
}

fn format_present_wait(sample: PresentWaitSample, frames: f64) -> String {
    let ms = |ns: u64| (ns as f64) / 1_000_000.0 / frames;
    format!(
        "present_wait_ms={:.2} [slot={:.2} lat={:.2} cap={:.2}]",
        ms(sample.total_ns()),
        ms(sample.slot_ns),
        ms(sample.lat_ns),
        ms(sample.cap_ns),
    )
}

fn format_veprof_prep_phases_line(acc: &VeprofWinAccum, frames: f64, steps_by_kind: bool) -> String {
    let per = |v: u64| v as f64 / frames;
    let ms = |us: u64| us as f64 / 1_000.0 / frames;
    let total_us: u64 = acc.prep_phases_us.iter().copied().sum();
    let phases: Vec<String> = vesuvite_perf_format::PREP_PHASE_NAMES
        .iter()
        .zip(&acc.prep_phases_us)
        .map(|(name, &us)| format!("{name}={:.2}", ms(us)))
        .collect();
    let kinds = if steps_by_kind {
        format!(
            "refresh={:.1} exact={:.1} copy={:.1} fill={:.1} gpu_write={:.1}",
            per(acc.prep_refresh_steps),
            per(acc.prep_exact_steps),
            per(acc.prep_copy_steps),
            per(acc.prep_fill_steps),
            per(acc.prep_gpu_write_steps)
        )
    } else {
        "kinds=off".to_string()
    };
    let longest_parts: String = vesuvite_perf_format::PREP_PHASE_NAMES
        .iter()
        .zip(&acc.prep_longest_phases_ns)
        .filter(|&(_, &ns)| ns > 0)
        .map(|(name, &ns)| format!(" {name}={:.2}", ns as f64 / 1_000_000.0))
        .collect();
    format!(
        "prep_phases: calls={:.1} total_ms={:.2} [{}] lists={:.1} steps={:.1} {kinds} helper_lists={:.1} open_objects=[sent={:.1},ordered={:.1},before_use={:.1}] heap_sends={:.1} piece_copies={:.1} small_sends={:.1} helpers_found_open={:.1} helpers_opened_here={:.1} gfx_entry_caught_up_ms={:.2} gfx_exit_caught_up_ms={:.2} unphased_ms={:.2} unphased_clamped={:.1} longest=[total={:.2}{longest_parts}]",
        per(acc.prep_calls),
        ms(total_us),
        phases.join(" "),
        per(acc.prep_lists),
        per(acc.prep_steps),
        per(acc.prep_helper_lists),
        per(acc.prep_open_sent),
        per(acc.prep_open_ordered),
        per(acc.prep_open_before_use),
        per(acc.prep_heap_sends),
        per(acc.prep_piece_copies),
        per(acc.prep_small_sends),
        per(acc.prep_helpers_found_open),
        per(acc.prep_helpers_opened_here),
        ms(acc.prep_gfx_entry_caught_up_us),
        ms(acc.prep_gfx_exit_caught_up_us),
        ms(acc.prep_unphased_us),
        per(acc.prep_unphased_clamped),
        acc.prep_longest_total_ns as f64 / 1_000_000.0,
    )
}

#[cfg(test)]
mod veprof_present_tests {
    use super::super::execute::{PrepPhase, PrepStats};
    use super::*;

    #[test]
    fn parse_prep_phases_us_parses_all_14_phases() {
        let line = "prep_phases: calls=12000.0 total_ms=1050.00 [plan=10.20 census=20.60 begin=30.00 ask=40.49 refresh=50.51 textures=60.00 open_uses=70.00 small_sends=80.00 heap_feed=90.00 copy_route=100.00 side=110.00 behind=120.00 flight=130.00 settle=140.00] lists=15000.0 steps=100000.0 refresh=1000.0 exact=2000.0 copy=3000.0 fill=4000.0 gpu_write=5000.0 helper_lists=6000.0 open_objects=[sent=7000.0,ordered=8000.0,before_use=9000.0] heap_sends=10000.0 piece_copies=11000.0 small_sends=12000.0 helpers_found_open=13000.0 helpers_opened_here=14000.0";
        let got = parse_prep_phases_sample(line);
        assert_eq!(got.phases_us, [10, 21, 30, 40, 51, 60, 70, 80, 90, 100, 110, 120, 130, 140]);
        assert_eq!(got.calls, 12);
        assert_eq!(got.lists, 15);
        assert_eq!(got.steps, 100);
        assert_eq!(got.refresh_steps, 1);
        assert_eq!(got.exact_steps, 2);
        assert_eq!(got.copy_steps, 3);
        assert_eq!(got.fill_steps, 4);
        assert_eq!(got.gpu_write_steps, 5);
        assert_eq!(got.helper_lists, 6);
        assert_eq!(got.open_sent, 7);
        assert_eq!(got.open_ordered, 8);
        assert_eq!(got.open_before_use, 9);
        assert_eq!(got.heap_sends, 10);
        assert_eq!(got.piece_copies, 11);
        assert_eq!(got.small_sends, 12);
        let mut acc = VeprofWinAccum::default();
        acc.merge_prep(&got);
        let formatted = format_veprof_prep_phases_line(&acc, 1.0, true);
        assert!(formatted.contains("lists=15.0 steps=100.0 refresh=1.0 exact=2.0 copy=3.0 fill=4.0 gpu_write=5.0 helper_lists=6.0 open_objects=[sent=7.0,ordered=8.0,before_use=9.0] heap_sends=10.0 piece_copies=11.0 small_sends=12.0 helpers_found_open=13.0 helpers_opened_here=14.0"));
        let formatted_off = format_veprof_prep_phases_line(&acc, 1.0, false);
        assert!(formatted_off.contains("kinds=off"));
    }

    #[test]
    fn veprof_prep_line_folds_side_stage_and_ask_ranges() {
        let line = "prep_phases: calls=1000.0 total_ms=1000.00 [plan=1.00 census=0.00 begin=0.00 ask=10.00 refresh=0.00 textures=0.00 open_uses=0.00 small_sends=0.00 heap_feed=0.00 copy_route=0.00 side=100.00 behind=0.00 flight=0.00 settle=0.00 side_stage=30.00 ask_ranges=4.00] lists=2000.0 steps=0.0 kinds=off helper_lists=0.0 open_objects=[sent=0.0,ordered=0.0,before_use=0.0] heap_sends=0.0 piece_copies=0.0 small_sends=7000.0 gfx_entry_caught_up_ms=5000.00 gfx_exit_caught_up_ms=3000.00 unphased_ms=2000.00 unphased_clamped=3000.0 longest=[total=12.50 refresh=9.00 small_sends=0.25 side=3.00 side_stage=0.50]";
        let got = parse_prep_phases_sample(line);
        assert_eq!(got.phases_us, [1, 0, 0, 14, 0, 0, 0, 0, 0, 0, 130, 0, 0, 0], "sub-laps add to their parents");
        assert_eq!(got.refresh_steps, 0, "a longest part never reads as a step count");
        assert_eq!(got.small_sends, 7, "a longest part never reads as the send count");
        assert_eq!(
            (got.gfx_entry_caught_up_us, got.gfx_exit_caught_up_us, got.unphased_us, got.unphased_clamped),
            (5000, 3000, 2000, 3)
        );
        assert_eq!(got.longest_total_ns, 0, "the slowest call comes from the typed window, not the rounded line");
        let mut acc = VeprofWinAccum::default();
        acc.merge_prep(&got);
        acc.merge_prep(&got);
        let formatted = format_veprof_prep_phases_line(&acc, 1.0, false);
        assert!(
            formatted.contains(" gfx_entry_caught_up_ms=10.00 gfx_exit_caught_up_ms=6.00 unphased_ms=4.00 unphased_clamped=6.0 longest=[total=0.00]"),
            "{formatted}"
        );
        assert!(!formatted.contains("side_stage") && !formatted.contains("ask_ranges"), "{formatted}");
    }

    fn window_with_longest(laps: &[(PrepPhase, u64)]) -> super::super::execute::PrepWindow {
        let stats = PrepStats::new();
        let mut all = [0u64; PrepPhase::N];
        for &(phase, ns) in laps {
            all[phase as usize] = ns;
        }
        stats.note_longest(&all);
        stats.take()
    }

    #[test]
    fn veprof_longest_keeps_whole_nanoseconds_across_frames_and_folds_sub_laps() {
        let slow = window_with_longest(&[
            (PrepPhase::Refresh, 9_000_001),
            (PrepPhase::SmallSends, 250_000),
            (PrepPhase::SideSends, 3_000_000),
            (PrepPhase::SideStage, 500_003),
        ]);
        let lower = window_with_longest(&[(PrepPhase::Refresh, 12_000_000)]);
        let quick = window_with_longest(&[(PrepPhase::Plan, 1_000_000)]);
        let slow_frame = ParsedPrepFrame::default().with_longest_of(&slow);
        assert_eq!(slow_frame.longest_total_ns, 12_750_004);
        assert_eq!(slow_frame.longest_phases_ns, [0, 0, 0, 0, 9_000_001, 0, 0, 250_000, 0, 0, 3_500_003, 0, 0, 0]);
        let mut acc = VeprofWinAccum::default();
        acc.merge_prep(&ParsedPrepFrame::default().with_longest_of(&quick));
        acc.merge_prep(&slow_frame);
        acc.merge_prep(&ParsedPrepFrame::default().with_longest_of(&lower));
        acc.merge_prep(&ParsedPrepFrame::default());
        assert_eq!(acc.prep_longest_total_ns, 12_750_004, "the slowest call wins by whole nanoseconds, not by a rounded 0.01 ms");
        assert_eq!(acc.prep_longest_phases_ns, slow_frame.longest_phases_ns);
        let formatted = format_veprof_prep_phases_line(&acc, 1.0, false);
        assert!(formatted.contains(" longest=[total=12.75 refresh=9.00 small_sends=0.25 side=3.50]"), "{formatted}");
        let near = window_with_longest(&[(PrepPhase::Plan, 12_750_005)]);
        acc.merge_prep(&ParsedPrepFrame::default().with_longest_of(&near));
        assert_eq!(acc.prep_longest_total_ns, 12_750_005, "a single nanosecond longer replaces it");
    }

    #[test]
    fn veprof_window_holds_prep_data_whose_calls_were_counted_in_an_earlier_window() {
        assert!(!VeprofWinAccum::default().has_prep_data());
        let mut acc = VeprofWinAccum::default();
        acc.merge_prep(&ParsedPrepFrame { unphased_us: 5, ..ParsedPrepFrame::default() });
        assert_eq!(acc.prep_calls, 0);
        assert!(acc.has_prep_data(), "a drained window with probe data and no counted call still reports");
        let mut acc = VeprofWinAccum::default();
        acc.merge_prep(&ParsedPrepFrame::default().with_longest_of(&window_with_longest(&[(PrepPhase::Plan, 1)])));
        assert!(acc.has_prep_data());
        for frame in [
            ParsedPrepFrame { lists: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { steps: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { refresh_steps: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { exact_steps: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { copy_steps: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { fill_steps: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { gpu_write_steps: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { helper_lists: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { open_sent: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { open_ordered: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { open_before_use: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { heap_sends: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { piece_copies: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { small_sends: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { helpers_found_open: 1, ..ParsedPrepFrame::default() },
            ParsedPrepFrame { helpers_opened_here: 1, ..ParsedPrepFrame::default() },
        ] {
            let mut acc = VeprofWinAccum::default();
            acc.merge_prep(&frame);
            assert!(acc.has_prep_data(), "count-only prep data must not be discarded by veprof");
        }
    }

    #[test]
    fn parse_prep_phases_us_handles_empty_or_malformed() {
        assert_eq!(parse_prep_phases_us(""), [0; 14]);
        assert_eq!(parse_prep_phases_us("prep_phases: no brackets"), [0; 14]);
        assert_eq!(parse_prep_phases_us("prep_phases: [unknown=5.0 plan=bad]"), [0; 14]);
    }

    #[test]
    fn veprof_disabled_path_is_inactive_by_default() {
        let _g = crate::cardzones::veprof_test_lock();
        assert!(!vesuvite_perf_format::is_recording());
    }

    #[test]
    fn discard_present_slot_removes_only_aborted_cmd_list() {
        let a = CmdListHandle::from_parts(1, 1);
        let b = CmdListHandle::from_parts(2, 1);
        let mut pool = PresentPool {
            slots: vec![
                PresentSlot { cmd: a, fence_val: 10, held_planes: Vec::new(), held_overlay: Vec::new() },
                PresentSlot { cmd: b, fence_val: 11, held_planes: Vec::new(), held_overlay: Vec::new() },
            ],
            next: 1,
        };
        assert!(discard_present_slot_from(&mut pool, a));
        assert!(!discard_present_slot_from(&mut pool, a));
        assert_eq!(pool.slots.len(), 1);
        assert_eq!(pool.slots[0].cmd, b);
    }

    #[test]
    fn present_wait_accumulators_split_slot_latency_and_capture_waits() {
        let counters = PresentWaitCounters::new();
        counters.add_slot(1_500_000);
        counters.add_slot(500_000);
        counters.add_lat(6_000_000);
        counters.add_cap(2_000_000);

        let first = counters.take();
        assert_eq!(first, PresentWaitSample { slot_ns: 2_000_000, lat_ns: 6_000_000, cap_ns: 2_000_000 });
        assert_eq!(first.total_ns(), 10_000_000);
        assert_eq!(counters.take(), PresentWaitSample::ZERO);

        let second = PresentWaitSample { slot_ns: 1_000_000, lat_ns: 2_000_000, cap_ns: 1_000_000 };
        let merged = first.saturating_add(second);
        assert_eq!(merged, PresentWaitSample { slot_ns: 3_000_000, lat_ns: 8_000_000, cap_ns: 3_000_000 });
        assert_eq!(merged.total_ns(), 14_000_000);
        assert_eq!(format_present_wait(merged, 2.0), "present_wait_ms=7.00 [slot=1.50 lat=4.00 cap=1.50]");
    }

    struct PresentStateGuard;

    impl PresentStateGuard {
        fn reset_globals() {
            *PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner()) = PresentTimers::new();
            *CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner()) = None;
            PROF_EXEC_CALLS.store(0, Ordering::Relaxed);
            PROF_EXEC_PREP_NS.store(0, Ordering::Relaxed);
            PROF_EXEC_SUBMIT_NS.store(0, Ordering::Relaxed);
            PROF_SUBMIT_CPU_NS.store(0, Ordering::Relaxed);
            PROF_WAIT_SYNC_NS.store(0, Ordering::Relaxed);
            PROF_WAIT_REAP_NS.store(0, Ordering::Relaxed);
            let _ = PROF_PRESENT_WAIT.take();
        }

        fn new() -> Self {
            Self::reset_globals();
            Self
        }
    }

    impl Drop for PresentStateGuard {
        fn drop(&mut self) {
            Self::reset_globals();
        }
    }

    struct TempTestDir {
        path: std::path::PathBuf,
    }

    impl TempTestDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "vesuvite-veprof-present-{tag}-{}-{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn make_prep_drain(calls: u64, phase_us: (&str, u64), longest: &[(PrepPhase, u64)]) -> (super::super::execute::PrepWindow, Option<String>) {
        let win = window_with_longest(longest);
        let line = format!(
            "prep_phases: calls={:.1} total_ms={:.2} [{}={:.2}] lists=0.0 steps=0.0 kinds=off",
            (calls as f64) * 1_000.0,
            phase_us.1 as f64,
            phase_us.0,
            phase_us.1 as f64,
        );
        (win, Some(line))
    }

    fn open_capture_file(path: &std::path::Path) -> std::fs::File {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .expect("create unique capture file")
    }

    fn make_test_texture(id: u32) -> Arc<crate::resource::HostTexture> {
        crate::resource::HostTexture::test_with_shape(
            ImageId::from_parts(id, 1),
            vesuvite_gpu_abi::ImageShape {
                mips: 1,
                layers: 1,
                guest_planes: 1,
                host_aspects: vesuvite_gpu_abi::HostAspects::Color,
                split_ds_layouts: true,
            },
            0,
        )
    }

    #[test]
    fn veprof_restart_seeds_deltas_and_keeps_log_carry() {
        let _lock = crate::cardzones::veprof_test_lock();
        let _state = PresentStateGuard::new();
        let dir = TempTestDir::new("restart");
        let path_a = dir.path.join("session_a.veprof");
        let path_b = dir.path.join("session_b.veprof");

        let plan_idx = prep_phase_index("plan").unwrap();
        let ask_idx = prep_phase_index("ask").unwrap();
        let refresh_idx = prep_phase_index("refresh").unwrap();
        let side_idx = prep_phase_index("side").unwrap();

        let t0 = Instant::now();
        {
            let mut timers = PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner());
            timers.perf_at = Some(t0);
            timers.fps_at = Some(t0);
        }

        let make_shared_drain = |exec_calls: u64,
                                 prep_ns: u64,
                                 submit_ns: u64,
                                 submit_cpu_ns: u64,
                                 sync_ns: u64,
                                 reap_ns: u64,
                                 present_wait: PresentWaitSample,
                                 prep_tuple: (super::execute::PrepWindow, Option<String>)| {
            let (prep_window, prep_line) = prep_tuple;
            let prep = prep_line
                .map(|line| parse_prep_phases_sample(&line))
                .unwrap_or_default()
                .with_longest_of(&prep_window);
            SharedFrameDrain {
                exec_calls,
                prep_ns,
                submit_ns,
                submit_cpu_ns,
                sync_ns,
                reap_ns,
                present_wait,
                prep,
            }
        };

        let id_a = {
            let header_a = vesuvite_perf_format::v1::RunHeader::default();
            let prep_a = vesuvite_perf_format::recorder::prepare_file(
                open_capture_file(&path_a),
                path_a.clone(),
                header_a.clone(),
                |_| {},
            )
            .expect("prepare A");
            let id_a = prep_a.session_id();
            begin_veprof_host(id_a, header_a);
            let _guard_a = prep_a.activate().expect("activate A");

            let t_a1 = t0 + std::time::Duration::from_millis(10);
            let ext_a1 = FrameExternalSnapshot {
                draws: 500,
                dispatches: 120,
                desc_writes: 900,
                in_flight: 2,
                world_3d: true,
                cpu: std::time::Duration::from_millis(3),
                card_ns: 10_000_000,
            };
            let mut step_a1 = sample_veprof_frame_locked(id_a, 10, t_a1, ext_a1, || {
                make_shared_drain(
                    10,
                    10_000_000,
                    2_000_000,
                    1_000_000,
                    3_000_000,
                    4_000_000,
                    PresentWaitSample { slot_ns: 5_000_000, lat_ns: 0, cap_ns: 0 },
                    make_prep_drain(10, ("plan", 10_000), &[(PrepPhase::Plan, 10_000_000)]),
                )
            })
            .expect("A frame 1 accepted");
            assert!(step_a1.veprof_1hz_due, "first present of A fires 1 Hz independently of F9");
            assert_eq!(step_a1.sample.frame_index, 10);
            assert_eq!(step_a1.sample.frame_us, 0);
            assert_eq!(step_a1.sample.prep_us, 0);
            assert_eq!(step_a1.sample.submit_us, 0);
            assert_eq!(step_a1.sample.sync_us, 0);
            assert_eq!(step_a1.sample.reap_us, 0);
            assert_eq!(step_a1.sample.present_wait_us, 0);
            assert_eq!(step_a1.sample.exec_calls, 0);
            assert_eq!(step_a1.sample.draws, 0);
            assert_eq!(step_a1.sample.dispatches, 0);
            assert_eq!(step_a1.sample.desc_writes, 0);
            assert_eq!(step_a1.sample.in_flight, 2);
            assert_eq!(step_a1.sample.phase, vesuvite_perf_format::v1::FramePhase::FramePhase3d as i32);
            assert_eq!(step_a1.sample.prep_phases.as_ref().unwrap().to_array(), [0; 14]);
            step_a1.sample.timestamp_ns = vesuvite_perf_format::recorder::elapsed_ns_for(id_a).unwrap();
            assert_eq!(
                vesuvite_perf_format::recorder::record_frame_for(id_a, step_a1.sample),
                vesuvite_perf_format::recorder::Publish::Accepted
            );
            {
                let cap = CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner());
                let a = cap.as_ref().expect("A active");
                assert_eq!(a.win.exec_calls, 0, "boot drain goes to FPS log carry only");
                assert_eq!(a.win.prep_longest_total_ns, 0);
                assert_eq!(a.win.win_start_frame, 10);
            }

            let t_a2 = t0 + std::time::Duration::from_millis(26);
            let ext_a2 = FrameExternalSnapshot {
                draws: 540,
                dispatches: 135,
                desc_writes: 980,
                in_flight: 3,
                world_3d: true,
                cpu: std::time::Duration::from_millis(4),
                card_ns: 25_000_000,
            };
            let mut step_a2 = sample_veprof_frame_locked(id_a, 11, t_a2, ext_a2, || {
                make_shared_drain(
                    3,
                    6_000_000,
                    1_000_000,
                    500_000,
                    2_000_000,
                    1_500_000,
                    PresentWaitSample { slot_ns: 0, lat_ns: 2_500_000, cap_ns: 0 },
                    make_prep_drain(3, ("refresh", 6_000), &[(PrepPhase::Refresh, 15_000_000)]),
                )
            })
            .expect("A frame 2 accepted");
            assert!(!step_a2.veprof_1hz_due, "16 ms after A frame 1 must not re-fire 1 Hz");
            assert_eq!(step_a2.sample.frame_us, 16_000);
            assert_eq!(step_a2.sample.prep_us, 6_000);
            assert_eq!(step_a2.sample.submit_us, 1_000);
            assert_eq!(step_a2.sample.sync_us, 2_000);
            assert_eq!(step_a2.sample.reap_us, 1_500);
            assert_eq!(step_a2.sample.present_wait_us, 2_500);
            assert_eq!(step_a2.sample.exec_calls, 3);
            assert_eq!(step_a2.sample.draws, 40);
            assert_eq!(step_a2.sample.dispatches, 15);
            assert_eq!(step_a2.sample.desc_writes, 80);
            assert_eq!((step_a2.sample.cpu_us, step_a2.sample.card_us), (4_000, 15_000));
            assert_eq!(step_a2.sample.prep_phases.as_ref().unwrap().to_array()[refresh_idx], 6_000);
            step_a2.sample.timestamp_ns = vesuvite_perf_format::recorder::elapsed_ns_for(id_a).unwrap();
            assert_eq!(
                vesuvite_perf_format::recorder::record_frame_for(id_a, step_a2.sample),
                vesuvite_perf_format::recorder::Publish::Accepted
            );
            {
                let cap = CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner());
                let a = cap.as_ref().expect("A active");
                assert_eq!(a.win.prep_longest_total_ns, 15_000_000);
                assert_eq!(a.win.win_start_frame, 10);
            }

            freeze_veprof_host(id_a);
            vesuvite_perf_format::recorder::begin_drain_for(id_a)
                .expect("drain A")
                .finish("test")
                .expect("finish A");
            end_veprof_host(id_a);
            {
                let timers = PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner());
                assert!(timers.log_carry_active, "stopping A keeps FPS log carry");
                assert_eq!(timers.log_carry.exec_calls, 13);
                assert_eq!(timers.log_carry.prep_longest_total_ns, 15_000_000);
            }
            id_a
        };

        let id_b = {
            let header_b = vesuvite_perf_format::v1::RunHeader::default();
            let prep_b = vesuvite_perf_format::recorder::prepare_file(
                open_capture_file(&path_b),
                path_b.clone(),
                header_b.clone(),
                |_| {},
            )
            .expect("prepare B");
            let id_b = prep_b.session_id();
            assert!(id_b > id_a);
            begin_veprof_host(id_b, header_b);
            let _guard_b = prep_b.activate().expect("activate B");

            {
                let cap = CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner());
                let b = cap.as_ref().expect("B initialized");
                assert_eq!(b.id, id_b);
                assert_eq!(b.win.win_start_frame, 0, "fresh session clears old win_start");
                assert_eq!(b.win.prep_longest_total_ns, 0, "fresh session clears old longest");
                assert!(b.last_present.is_none());
                assert!(b.veprof_1hz_last.is_none());
            }

            end_veprof_present(id_a);
            freeze_veprof_host(id_a);
            end_veprof_host(id_a);
            assert!(
                sample_veprof_frame_locked(
                    id_a,
                    99,
                    t0 + std::time::Duration::from_millis(4_000),
                    FrameExternalSnapshot::default(),
                    || panic!("stale id must not drain shared counters"),
                )
                .is_none(),
                "stale id must not touch B state"
            );

            let t_b1 = t0 + std::time::Duration::from_millis(5_026);
            let ext_b1 = FrameExternalSnapshot {
                draws: 1_540,
                dispatches: 435,
                desc_writes: 2_980,
                in_flight: 4,
                world_3d: true,
                cpu: std::time::Duration::from_millis(3),
                card_ns: 10_000_000,
            };
            let mut step_b1 = sample_veprof_frame_locked(id_b, 200, t_b1, ext_b1, || {
                make_shared_drain(
                    7,
                    4_000_000,
                    500_000,
                    250_000,
                    1_000_000,
                    500_000,
                    PresentWaitSample { slot_ns: 0, lat_ns: 0, cap_ns: 1_000_000 },
                    make_prep_drain(7, ("side", 4_000), &[(PrepPhase::SideSends, 18_000_000)]),
                )
            })
            .expect("B frame 1 accepted");
            assert!(step_b1.veprof_1hz_due, "B first present fires its own 1 Hz tick");
            assert_eq!(step_b1.sample.frame_index, 200);
            assert_eq!(step_b1.sample.frame_us, 0, "B first frame_us is zero after long idle");
            assert_eq!(step_b1.sample.prep_us, 0);
            assert_eq!(step_b1.sample.submit_us, 0);
            assert_eq!(step_b1.sample.sync_us, 0);
            assert_eq!(step_b1.sample.reap_us, 0);
            assert_eq!(step_b1.sample.present_wait_us, 0);
            assert_eq!(step_b1.sample.exec_calls, 0);
            assert_eq!(step_b1.sample.draws, 0);
            assert_eq!(step_b1.sample.dispatches, 0);
            assert_eq!(step_b1.sample.desc_writes, 0);
            assert_eq!(step_b1.sample.in_flight, 4);
            assert_eq!(step_b1.sample.phase, vesuvite_perf_format::v1::FramePhase::FramePhase3d as i32);
            assert_eq!(step_b1.sample.prep_phases.as_ref().unwrap().to_array(), [0; 14]);
            step_b1.sample.timestamp_ns = vesuvite_perf_format::recorder::elapsed_ns_for(id_b).unwrap();
            assert_eq!(
                vesuvite_perf_format::recorder::record_frame_for(id_b, step_b1.sample),
                vesuvite_perf_format::recorder::Publish::Accepted
            );
            {
                let cap = CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner());
                let b = cap.as_ref().expect("B active");
                assert_eq!(b.win.exec_calls, 0);
                assert_eq!(b.win.prep_longest_total_ns, 0, "idle spike must not enter B win");
                assert_eq!(b.win.win_start_frame, 200);
            }

            let t_b2 = t_b1 + std::time::Duration::from_millis(16);
            let ext_b2 = FrameExternalSnapshot {
                draws: 1_565,
                dispatches: 442,
                desc_writes: 3_030,
                in_flight: 1,
                world_3d: true,
                cpu: std::time::Duration::from_millis(4),
                card_ns: 25_000_000,
            };
            let mut step_b2 = sample_veprof_frame_locked(id_b, 201, t_b2, ext_b2, || {
                make_shared_drain(
                    4,
                    2_000_000,
                    700_000,
                    300_000,
                    800_000,
                    600_000,
                    PresentWaitSample { slot_ns: 900_000, lat_ns: 0, cap_ns: 0 },
                    make_prep_drain(4, ("ask", 2_000), &[(PrepPhase::Ask, 2_000_000)]),
                )
            })
            .expect("B frame 2 accepted");
            assert!(!step_b2.veprof_1hz_due);
            assert_eq!(step_b2.sample.frame_index, 201);
            assert_eq!(step_b2.sample.frame_us, 16_000);
            assert_eq!(step_b2.sample.prep_us, 2_000);
            assert_eq!(step_b2.sample.submit_us, 700);
            assert_eq!(step_b2.sample.sync_us, 800);
            assert_eq!(step_b2.sample.reap_us, 600);
            assert_eq!(step_b2.sample.present_wait_us, 900);
            assert_eq!(step_b2.sample.exec_calls, 4);
            assert_eq!(step_b2.sample.draws, 25);
            assert_eq!(step_b2.sample.dispatches, 7);
            assert_eq!(step_b2.sample.desc_writes, 50);
            assert_eq!(step_b2.sample.in_flight, 1);
            assert_eq!(step_b2.sample.prep_phases.as_ref().unwrap().to_array()[ask_idx], 2_000);
            step_b2.sample.timestamp_ns = vesuvite_perf_format::recorder::elapsed_ns_for(id_b).unwrap();
            assert_eq!(
                vesuvite_perf_format::recorder::record_frame_for(id_b, step_b2.sample),
                vesuvite_perf_format::recorder::Publish::Accepted
            );
            {
                let cap = CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner());
                let b = cap.as_ref().expect("B active");
                assert_eq!(b.win.exec_calls, 4);
                assert_eq!(b.win.prep_longest_total_ns, 2_000_000, "B win carries only B longest");
                assert_eq!(b.win.win_start_frame, 200);
            }

            let step_999 = sample_veprof_frame_locked(
                id_b,
                202,
                t_b1 + std::time::Duration::from_millis(999),
                ext_b2,
                || SharedFrameDrain::default(),
            )
            .expect("B 999 ms tick");
            assert!(!step_999.veprof_1hz_due, "999 ms elapsed must not fire 1 Hz");
            let step_1000 = sample_veprof_frame_locked(
                id_b,
                203,
                t_b1 + std::time::Duration::from_millis(1_000),
                ext_b2,
                || SharedFrameDrain::default(),
            )
            .expect("B 1000 ms tick");
            assert!(step_1000.veprof_1hz_due, "exact +1 s fires capture 1 Hz");
            let step_after = sample_veprof_frame_locked(
                id_b,
                204,
                t_b1 + std::time::Duration::from_millis(1_500),
                ext_b2,
                || SharedFrameDrain::default(),
            )
            .expect("B 1500 ms tick");
            assert!(!step_after.veprof_1hz_due);

            freeze_veprof_host(id_b);
            vesuvite_perf_format::recorder::begin_drain_for(id_b)
                .expect("drain B")
                .finish("test")
                .expect("finish B");
            end_veprof_host(id_b);
            id_b
        };

        let closed = {
            let mut timers = PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner());
            close_fps_window_locked(&mut timers, 0, false, || {
                make_shared_drain(
                    2,
                    1_000_000,
                    0,
                    0,
                    0,
                    0,
                    PresentWaitSample::default(),
                    make_prep_drain(2, ("plan", 1_000), &[(PrepPhase::Plan, 1_000_000)]),
                )
            })
        };
        assert!(!closed.flush_shaders);
        let acc = closed.log_window.expect("single FPS window consumes full carry plus remainder");
        assert_eq!(acc.exec_calls, 10 + 3 + 7 + 4 + 2);
        assert_eq!(acc.prep_ns, 23_000_000);
        assert_eq!(acc.submit_ns, 4_200_000);
        assert_eq!(acc.submit_cpu_ns, 2_050_000);
        assert_eq!(acc.sync_ns, 6_800_000);
        assert_eq!(acc.reap_ns, 6_600_000);
        assert_eq!(
            acc.present_wait,
            PresentWaitSample { slot_ns: 5_900_000, lat_ns: 2_500_000, cap_ns: 1_000_000 }
        );
        assert_eq!(acc.prep_calls, 26);
        assert_eq!(acc.prep_phases_us[plan_idx], 11_000);
        assert_eq!(acc.prep_phases_us[refresh_idx], 6_000);
        assert_eq!(acc.prep_phases_us[side_idx], 4_000);
        assert_eq!(acc.prep_phases_us[ask_idx], 2_000);
        assert_eq!(acc.prep_longest_total_ns, 18_000_000, "longest is max across frames, never summed");
        assert_eq!(acc.prep_longest_phases_ns[side_idx], 18_000_000);
        assert_eq!(acc.prep_longest_phases_ns[refresh_idx], 0);
        {
            let mut timers = PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!timers.log_carry_active);
            let next_untimed = close_fps_window_locked(&mut timers, 0, false, || {
                panic!("untimed window must not take remainder through log carry")
            });
            assert!(next_untimed.log_window.is_none());
        }

        let id_c = id_b + 1;
        begin_veprof_host(id_c, vesuvite_perf_format::v1::RunHeader::default());
        {
            let mut timers = PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner());
            timers.log_carry.exec_calls = 9;
            timers.log_carry_active = true;
            let mut cap = CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner());
            cap.as_mut().unwrap().win.exec_calls = 5;
        }
        let stale_close = {
            let mut timers = PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner());
            close_fps_window_locked(&mut timers, id_a, true, || SharedFrameDrain::default())
        };
        assert!(!stale_close.flush_shaders, "stale fps_due must not flush newer session");
        assert_eq!(stale_close.log_window.unwrap().exec_calls, 9, "stale fps_due still advances shared log");
        assert_eq!(
            CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner()).as_ref().unwrap().win.exec_calls,
            5,
            "stale fps_due must not mutate newer session win"
        );
        end_veprof_host(id_c);
        assert!(PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner()).host_id.is_none());
        assert!(CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner()).is_none());

        let decoded_a = vesuvite_perf_format::read_capture_file(&path_a).expect("decode A").capture;
        let decoded_b = vesuvite_perf_format::read_capture_file(&path_b).expect("decode B").capture;
        assert_eq!(decoded_a.frames.len(), 2);
        assert_eq!(decoded_a.frames[0].frame_us, 0);
        assert_eq!(decoded_a.frames[1].draws, 40);
        assert_eq!(decoded_b.frames.len(), 2);
        assert_eq!(decoded_b.frames[0].frame_index, 200);
        assert_eq!(decoded_b.frames[0].frame_us, 0);
        assert_eq!(decoded_b.frames[0].draws, 0);
        assert_eq!(decoded_b.frames[0].exec_calls, 0);
        assert_eq!(decoded_b.frames[1].frame_index, 201);
        assert_eq!(decoded_b.frames[1].frame_us, 16_000);
        assert_eq!(decoded_b.frames[1].draws, 25);
        assert_eq!(decoded_b.frames[1].dispatches, 7);
        assert_eq!(decoded_b.frames[1].desc_writes, 50);
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum FakePoolState {
        Clean,
        RecordedUnclosed,
        PotentiallyLive,
        SettledUnread,
    }

    struct FakePresentLayer {
        pool_id: u32,
        session_id: u64,
        state: FakePoolState,
    }

    #[derive(Default)]
    struct FakeLayerHarness {
        active_session: u64,
        outstanding: std::collections::HashMap<(CmdListHandle, u64), (u32, u64, FakePoolState)>,
        live_tokens: usize,
        reads: Vec<u32>,
        destroys: Vec<u32>,
        quarantined: Vec<u32>,
        spares: Vec<u32>,
        attributed: Vec<(u64, u32)>,
        transitions: Vec<(u32, FakePoolState, FakePoolState)>,
        events: Vec<String>,
    }

    impl FakeLayerHarness {
        fn begin(&mut self, pool_id: u32, session_id: u64) -> FakePresentLayer {
            self.live_tokens += 1;
            self.transitions.push((pool_id, FakePoolState::Clean, FakePoolState::RecordedUnclosed));
            FakePresentLayer {
                pool_id,
                session_id,
                state: FakePoolState::RecordedUnclosed,
            }
        }

        fn close(&mut self, layer: &mut FakePresentLayer, _cmd: CmdListHandle) {
            assert_eq!(layer.state, FakePoolState::RecordedUnclosed);
            layer.state = FakePoolState::PotentiallyLive;
            self.transitions.push((layer.pool_id, FakePoolState::RecordedUnclosed, FakePoolState::PotentiallyLive));
            self.events.push(format!("close({})", layer.pool_id));
        }

        fn abort_unsubmitted(&mut self, mut layer: FakePresentLayer) {
            assert_eq!(layer.state, FakePoolState::PotentiallyLive);
            layer.state = FakePoolState::RecordedUnclosed;
            self.transitions.push((layer.pool_id, FakePoolState::PotentiallyLive, FakePoolState::RecordedUnclosed));
            self.destroys.push(layer.pool_id);
            self.live_tokens -= 1;
            self.events.push(format!("abort_unsubmitted({})", layer.pool_id));
        }

        fn submit_failed(&mut self, layer: FakePresentLayer) {
            assert_eq!(layer.state, FakePoolState::PotentiallyLive);
            self.quarantined.push(layer.pool_id);
            self.live_tokens -= 1;
            self.events.push(format!("submit_failed({})", layer.pool_id));
        }

        fn submitted(&mut self, layer: FakePresentLayer, cmd: CmdListHandle, fence: u64) {
            assert_eq!(layer.state, FakePoolState::PotentiallyLive);
            assert!(
                self.outstanding
                    .insert((cmd, fence), (layer.pool_id, layer.session_id, layer.state))
                    .is_none()
            );
            self.events.push(format!("submitted({},{fence})", layer.pool_id));
        }

        fn retire(&mut self, cmd: CmdListHandle, fence: u64) {
            let Some((pool_id, session_id, state)) = self.outstanding.remove(&(cmd, fence)) else {
                return;
            };
            assert_eq!(state, FakePoolState::PotentiallyLive);
            self.transitions.push((pool_id, FakePoolState::PotentiallyLive, FakePoolState::SettledUnread));
            self.reads.push(pool_id);
            self.transitions.push((pool_id, FakePoolState::SettledUnread, FakePoolState::Clean));
            if self.active_session != 0 && self.active_session == session_id {
                self.attributed.push((session_id, pool_id));
            }
            self.spares.push(pool_id);
            self.live_tokens -= 1;
            self.events.push(format!("retire({pool_id},{fence})"));
        }

        fn quarantine(&mut self, cmd: CmdListHandle, fence: u64) {
            let Some((pool_id, _session_id, state)) = self.outstanding.remove(&(cmd, fence)) else {
                return;
            };
            assert_eq!(state, FakePoolState::PotentiallyLive);
            self.quarantined.push(pool_id);
            self.live_tokens -= 1;
            self.events.push(format!("quarantine({pool_id},{fence})"));
        }
    }

    #[test]
    fn veprof_composite_retires_only_after_own_fence() {
        let _lock = crate::cardzones::veprof_test_lock();
        let _state = PresentStateGuard::new();

        let cmd0 = CmdListHandle::from_parts(101, 1);
        let cmd1 = CmdListHandle::from_parts(102, 1);
        let cmd2 = CmdListHandle::from_parts(103, 1);
        let plane0 = make_test_texture(901);
        let overlay0 = OwnedBuffer::new(BufferId::from_parts(902, 1));

        let pool = Mutex::new(PresentPool {
            slots: vec![
                PresentSlot {
                    cmd: cmd0,
                    fence_val: 42,
                    held_planes: vec![plane0.clone()],
                    held_overlay: vec![overlay0.clone()],
                },
                PresentSlot { cmd: cmd1, fence_val: 0, held_planes: Vec::new(), held_overlay: Vec::new() },
                PresentSlot { cmd: cmd2, fence_val: 0, held_planes: Vec::new(), held_overlay: Vec::new() },
            ],
            next: 0,
        });

        let harness = std::cell::RefCell::new(FakeLayerHarness {
            active_session: 10,
            ..FakeLayerHarness::default()
        });
        {
            let mut h = harness.borrow_mut();
            let mut l = h.begin(1, 10);
            h.close(&mut l, cmd0);
            h.submitted(l, cmd0, 42);
            h.transitions.clear();
            h.events.clear();
        }

        let err = prepare_present_slot_with(
            &pool,
            1,
            || panic!("existing slot must not allocate"),
            |f| {
                assert_eq!(f, 42);
                harness.borrow_mut().events.push(format!("wait({f})=false"));
                false
            },
            || None,
            |c, f| harness.borrow_mut().retire(c, f),
            |c, f| harness.borrow_mut().quarantine(c, f),
            |_| panic!("failed wait must not reopen cmd"),
            |_| panic!("failed wait must not discard slot"),
        );
        assert_eq!(err.err(), Some("present slot fence wait failed"));
        {
            let p = pool.lock().unwrap();
            assert_eq!(p.slots[0].cmd, cmd0);
            assert_eq!(p.slots[0].fence_val, 42);
            assert_eq!(p.slots[0].held_planes.len(), 1);
            assert_eq!(p.slots[0].held_planes[0].image, plane0.image);
            assert_eq!(p.slots[0].held_overlay.len(), 1);
            assert_eq!(p.slots[0].held_overlay[0], overlay0);
        }
        {
            let mut h = harness.borrow_mut();
            assert!(h.reads.is_empty());
            assert!(h.destroys.is_empty());
            assert!(h.quarantined.is_empty());
            assert!(h.spares.is_empty());
            assert_eq!(h.live_tokens, 1);
            assert_eq!(h.outstanding.get(&(cmd0, 42)), Some(&(1, 10, FakePoolState::PotentiallyLive)));
            h.retire(cmd0, 41);
            h.retire(cmd0, 43);
            h.retire(cmd1, 42);
            assert_eq!(h.outstanding.get(&(cmd0, 42)), Some(&(1, 10, FakePoolState::PotentiallyLive)));
            assert_eq!(h.live_tokens, 1);
            h.events.clear();
        }

        pool.lock().unwrap().next = 0;
        let prepared = prepare_present_slot_with(
            &pool,
            2,
            || panic!("reused slot must not allocate"),
            |f| {
                assert_eq!(f, 42);
                harness.borrow_mut().events.push(format!("wait({f})=true"));
                true
            },
            || None,
            |c, f| {
                let p = pool.lock().unwrap();
                assert_eq!(p.slots[0].held_planes.len(), 1, "retire must run before clearing held_planes");
                assert_eq!(p.slots[0].held_overlay.len(), 1, "retire must run before clearing held_overlay");
                drop(p);
                harness.borrow_mut().retire(c, f);
            },
            |_, _| panic!("settled wait must not quarantine"),
            |c| {
                let p = pool.lock().unwrap();
                assert!(p.slots[0].held_planes.is_empty(), "held_planes cleared before reopen");
                assert!(p.slots[0].held_overlay.is_empty(), "held_overlay cleared before reopen");
                drop(p);
                harness.borrow_mut().events.push(format!("open({})", c.index()));
                Ok(())
            },
            |_| panic!("open succeeded"),
        )
        .expect("reused slot settles and opens");
        assert_eq!(prepared.cmd, cmd0);
        {
            let h = harness.borrow();
            assert_eq!(
                h.transitions,
                vec![
                    (1, FakePoolState::PotentiallyLive, FakePoolState::SettledUnread),
                    (1, FakePoolState::SettledUnread, FakePoolState::Clean),
                ]
            );
            assert_eq!(h.reads, vec![1]);
            assert_eq!(h.spares, vec![1]);
            assert!(h.destroys.is_empty());
            assert!(h.quarantined.is_empty());
            assert_eq!(h.live_tokens, 0);
            assert_eq!(h.attributed, vec![(10, 1)]);
            assert_eq!(h.events, vec!["wait(42)=true", "retire(1,42)", "open(101)"]);
        }

        let layer_a = harness.borrow_mut().begin(2, 10);
        let fence_a = finish_composite_submit_with::<_, &str>(
            &pool,
            cmd0,
            2,
            Some(layer_a),
            std::slice::from_ref(&plane0),
            Some(vec![overlay0.clone()]),
            |l, c| harness.borrow_mut().close(l, c),
            |l| harness.borrow_mut().abort_unsubmitted(l),
            |l| harness.borrow_mut().submit_failed(l),
            |l, c, v| harness.borrow_mut().submitted(l, c, v),
            |_| Ok(()),
            |_| false,
            |_| Ok(()),
            |_| Ok(50),
            |_| panic!("submit succeeded"),
        )
        .expect("submit A composite");
        assert_eq!(fence_a, 50);
        assert_eq!(pool.lock().unwrap().slots[0].fence_val, 50);

        harness.borrow_mut().active_session = 20;
        pool.lock().unwrap().next = 0;
        let _ = prepare_present_slot_with(
            &pool,
            3,
            || panic!("reused slot"),
            |f| {
                assert_eq!(f, 50);
                true
            },
            || None,
            |c, f| harness.borrow_mut().retire(c, f),
            |_, _| panic!("settled"),
            |_| Ok(()),
            |_| panic!("open ok"),
        )
        .expect("retire A under B");
        {
            let h = harness.borrow();
            assert_eq!(h.reads, vec![1, 2]);
            assert_eq!(h.spares, vec![1, 2]);
            assert_eq!(h.attributed, vec![(10, 1)], "stale A layer must not attribute into B");
            assert_eq!(h.live_tokens, 0);
        }

        {
            let mut p = pool.lock().unwrap();
            p.slots[0].fence_val = 60;
            p.slots[0].held_planes = vec![plane0.clone()];
            p.slots[0].held_overlay = vec![overlay0.clone()];
            p.next = 0;
            let mut h = harness.borrow_mut();
            let mut l = h.begin(3, 20);
            h.close(&mut l, cmd0);
            h.submitted(l, cmd0, 60);
        }
        let term = prepare_present_slot_with(
            &pool,
            4,
            || panic!("existing slot"),
            |f| {
                assert_eq!(f, 60);
                false
            },
            || Some("VK_ERROR_DEVICE_LOST".to_owned()),
            |_, _| panic!("failed wait must not retire"),
            |c, f| harness.borrow_mut().quarantine(c, f),
            |_| panic!("failed wait must not reopen"),
            |_| panic!("failed wait must not discard"),
        );
        assert_eq!(term.err(), Some("present slot fence wait failed"));
        {
            let p = pool.lock().unwrap();
            assert_eq!(p.slots[0].cmd, cmd0);
            assert_eq!(p.slots[0].fence_val, 60);
            assert_eq!(p.slots[0].held_planes.len(), 1);
            assert_eq!(p.slots[0].held_overlay.len(), 1);
            let h = harness.borrow();
            assert_eq!(h.quarantined, vec![3]);
            assert_eq!(h.reads, vec![1, 2]);
            assert!(h.destroys.is_empty());
            assert_eq!(h.live_tokens, 0);
            assert!(h.outstanding.is_empty());
        }

        for (case_idx, (pool_id, expected_why)) in [
            (4u32, "close_cmd_list failed"),
            (5u32, "the composite's recording was poisoned"),
            (6u32, "swapchain_bind_writer failed"),
        ]
        .into_iter()
        .enumerate()
        {
            let abort_cmd = CmdListHandle::from_parts(200 + pool_id, 1);
            let abort_pool = Mutex::new(PresentPool {
                slots: vec![PresentSlot {
                    cmd: abort_cmd,
                    fence_val: 0,
                    held_planes: Vec::new(),
                    held_overlay: Vec::new(),
                }],
                next: 0,
            });
            let layer = harness.borrow_mut().begin(pool_id, 20);
            harness.borrow_mut().events.clear();
            harness.borrow_mut().transitions.clear();
            let res = finish_composite_submit_with::<_, &str>(
                &abort_pool,
                abort_cmd,
                10 + case_idx as u64,
                Some(layer),
                std::slice::from_ref(&plane0),
                Some(vec![overlay0.clone()]),
                |l, c| harness.borrow_mut().close(l, c),
                |l| harness.borrow_mut().abort_unsubmitted(l),
                |_| panic!("pre-submit abort must not call submit_failed"),
                |_, _, _| panic!("pre-submit abort must not call submitted"),
                |_| if case_idx == 0 { Err("close err") } else { Ok(()) },
                |_| case_idx == 1,
                |_| if case_idx == 2 { Err("bind err") } else { Ok(()) },
                |_| panic!("pre-submit abort must never call submit"),
                |c| {
                    discard_present_slot_from(&mut abort_pool.lock().unwrap(), c);
                    harness.borrow_mut().events.push(format!("cleanup({})", c.index()));
                },
            );
            assert_eq!(res.err(), Some(expected_why));
            assert!(abort_pool.lock().unwrap().slots.is_empty());
            let h = harness.borrow();
            assert_eq!(
                h.transitions,
                vec![
                    (pool_id, FakePoolState::RecordedUnclosed, FakePoolState::PotentiallyLive),
                    (pool_id, FakePoolState::PotentiallyLive, FakePoolState::RecordedUnclosed),
                ]
            );
            assert_eq!(
                h.events,
                vec![
                    format!("close({pool_id})"),
                    format!("cleanup({})", abort_cmd.index()),
                    format!("abort_unsubmitted({pool_id})"),
                ]
            );
            assert!(h.destroys.contains(&pool_id));
            assert!(!h.quarantined.contains(&pool_id));
            assert!(!h.spares.contains(&pool_id));
            assert_eq!(h.live_tokens, 0);
        }

        let err_cmd = CmdListHandle::from_parts(210, 1);
        let err_pool = Mutex::new(PresentPool {
            slots: vec![PresentSlot {
                cmd: err_cmd,
                fence_val: 0,
                held_planes: Vec::new(),
                held_overlay: Vec::new(),
            }],
            next: 0,
        });
        let err_layer = harness.borrow_mut().begin(7, 20);
        harness.borrow_mut().events.clear();
        let destroys_before = harness.borrow().destroys.len();
        let spares_before = harness.borrow().spares.len();
        let submit_err = finish_composite_submit_with::<_, &str>(
            &err_pool,
            err_cmd,
            20,
            Some(err_layer),
            std::slice::from_ref(&plane0),
            Some(vec![overlay0.clone()]),
            |l, c| harness.borrow_mut().close(l, c),
            |_| panic!("submit Err must never enter abort_unsubmitted"),
            |l| harness.borrow_mut().submit_failed(l),
            |_, _, _| panic!("submit failed"),
            |_| Ok(()),
            |_| false,
            |_| Ok(()),
            |_| Err("submit err"),
            |c| {
                discard_present_slot_from(&mut err_pool.lock().unwrap(), c);
                harness.borrow_mut().events.push(format!("cleanup({})", c.index()));
            },
        );
        assert_eq!(submit_err.err(), Some("present composite submit failed"));
        assert!(err_pool.lock().unwrap().slots.is_empty());
        {
            let h = harness.borrow();
            assert_eq!(h.events, vec!["close(7)", "submit_failed(7)", "cleanup(210)"]);
            assert_eq!(h.quarantined, vec![3, 7]);
            assert_eq!(h.destroys.len(), destroys_before);
            assert_eq!(h.spares.len(), spares_before);
            assert_eq!(h.live_tokens, 0);
        }

        let off_cmd = CmdListHandle::from_parts(301, 1);
        let off_pool = Mutex::new(PresentPool {
            slots: vec![PresentSlot {
                cmd: off_cmd,
                fence_val: 77,
                held_planes: vec![plane0.clone()],
                held_overlay: vec![overlay0.clone()],
            }],
            next: 0,
        });
        let off_fail = prepare_present_slot_with(
            &off_pool,
            30,
            || panic!("existing slot"),
            |f| {
                assert_eq!(f, 77);
                false
            },
            || None,
            |_, _| panic!("failed wait must not retire"),
            |_, _| panic!("non-terminal failed wait must not quarantine"),
            |_| panic!("failed wait with timing OFF must not reopen"),
            |_| panic!("failed wait with timing OFF must not discard"),
        );
        assert_eq!(off_fail.err(), Some("present slot fence wait failed"));
        {
            let p = off_pool.lock().unwrap();
            assert_eq!(p.slots[0].cmd, off_cmd);
            assert_eq!(p.slots[0].fence_val, 77);
            assert_eq!(p.slots[0].held_planes.len(), 1);
            assert_eq!(p.slots[0].held_overlay.len(), 1);
        }
        off_pool.lock().unwrap().next = 0;
        let off_ok = prepare_present_slot_with(
            &off_pool,
            31,
            || panic!("existing slot"),
            |f| {
                assert_eq!(f, 77);
                true
            },
            || None,
            |_, _| {},
            |_, _| {},
            |_| Ok(()),
            |_| panic!("open ok"),
        )
        .expect("timing OFF slot reopens after true wait");
        assert_eq!(off_ok.cmd, off_cmd);
        let off_submitted = finish_composite_submit_with::<FakePresentLayer, &str>(
            &off_pool,
            off_cmd,
            31,
            None,
            std::slice::from_ref(&plane0),
            Some(vec![overlay0.clone()]),
            |_, _| panic!("no layer when timing OFF"),
            |_| panic!("no layer"),
            |_| panic!("no layer"),
            |_, _, _| panic!("no layer"),
            |_| Ok(()),
            |_| false,
            |_| Ok(()),
            |_| Ok(88),
            |_| panic!("submit ok"),
        )
        .expect("timing OFF submit ok");
        assert_eq!(off_submitted, 88);
        assert_eq!(off_pool.lock().unwrap().slots[0].fence_val, 88);
    }

    #[test]
    fn veprof_frozen_present_cannot_enqueue_after_freeze() {
        let _lock = crate::cardzones::veprof_test_lock();
        let _state = PresentStateGuard::new();
        let dir = TempTestDir::new("freeze_present");
        let path_a = dir.path.join("freeze_a.veprof");
        let header_a = vesuvite_perf_format::v1::RunHeader::default();
        let prep_a = vesuvite_perf_format::recorder::prepare_file(
            open_capture_file(&path_a),
            path_a.clone(),
            header_a.clone(),
            |_| {},
        )
        .expect("prepare A");
        let id_a = prep_a.session_id();
        crate::cardzones::begin_capture(id_a, header_a);
        let guard_a = prep_a.activate().expect("activate A");

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (freeze_started_tx, freeze_started_rx) = std::sync::mpsc::channel();
        let freeze_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let freeze_done_present = Arc::clone(&freeze_done);
        let t0 = Instant::now();
        let ext = FrameExternalSnapshot {
            draws: 100,
            dispatches: 20,
            desc_writes: 50,
            in_flight: 1,
            world_3d: true,
            cpu: std::time::Duration::from_millis(3),
            card_ns: 10_000_000,
        };

        let present_thread = std::thread::spawn(move || {
            commit_veprof_frame_locked_with(
                id_a,
                42,
                t0,
                ext,
                SharedFrameDrain::default,
                vesuvite_perf_format::recorder::elapsed_ns_for,
                move |sid, frame, sample| {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    assert!(CAPTURE_PRESENT.try_lock().is_err());
                    assert!(!freeze_done_present.load(Ordering::Acquire));
                    crate::cardzones::commit_capture_frame(sid, frame, sample)
                },
            )
        });
        entered_rx.recv().unwrap();

        let freeze_done_thread = Arc::clone(&freeze_done);
        let freeze_thread = std::thread::spawn(move || {
            freeze_started_tx.send(()).unwrap();
            freeze_veprof_host(id_a);
            freeze_done_thread.store(true, Ordering::Release);
        });
        freeze_started_rx.recv().unwrap();
        assert!(CAPTURE_PRESENT.try_lock().is_err());
        assert!(!freeze_done.load(Ordering::Acquire));
        release_tx.send(()).unwrap();

        assert_eq!(present_thread.join().unwrap(), Some(true));
        freeze_thread.join().unwrap();
        assert!(freeze_done.load(Ordering::Acquire));

        assert_eq!(vesuvite_perf_format::recorder::session_id(), id_a);
        assert_eq!(
            commit_veprof_frame_locked_with(
                id_a,
                43,
                t0 + std::time::Duration::from_millis(16),
                ext,
                || panic!("frozen present must not drain shared counters"),
                |_| panic!("frozen present must not query elapsed_ns"),
                |_, _, _| panic!("frozen present must not commit frame"),
            ),
            None
        );

        let drain_a = vesuvite_perf_format::recorder::begin_drain_for(id_a).expect("drain A");
        crate::cardzones::end_capture(id_a);
        drain_a.finish("test").expect("finish A");
        drop(guard_a);

        let decoded = vesuvite_perf_format::read_capture_file(&path_a).expect("decode A");
        assert!(decoded.finished);
        assert_eq!(decoded.capture.frames.len(), 1);
        assert_eq!(decoded.capture.frames[0].frame_index, 42);
    }

    #[test]
    fn veprof_present_waits_for_producer_activation_before_advancing_1hz() {
        let _lock = crate::cardzones::veprof_test_lock();
        let _state = PresentStateGuard::new();
        let dir = TempTestDir::new("present-pre-activate");
        let path = dir.path.join("cap.veprof");
        let header = vesuvite_perf_format::v1::RunHeader::default();
        let prep = vesuvite_perf_format::recorder::prepare_file(
            open_capture_file(&path),
            path.clone(),
            header.clone(),
            |_| {},
        )
        .expect("prepare");
        let id = prep.session_id();
        crate::cardzones::prepare_capture(id, header);
        let guard = prep.activate().expect("activate recorder before producers");
        assert_eq!(vesuvite_perf_format::recorder::session_id(), id);
        assert!(!super::is_veprof_stats_active(id));

        let t0 = Instant::now();
        let ext = FrameExternalSnapshot {
            draws: 10,
            dispatches: 2,
            desc_writes: 20,
            in_flight: 1,
            world_3d: true,
            cpu: std::time::Duration::from_millis(3),
            card_ns: 10_000_000,
        };
        assert_eq!(
            commit_veprof_frame_locked_with(
                id,
                100,
                t0,
                ext,
                || panic!("pre-activation present must not drain counters"),
                |_| panic!("pre-activation present must not query elapsed_ns"),
                |_, _, _| panic!("pre-activation present must not commit frame"),
            ),
            None
        );
        {
            let cap = CAPTURE_PRESENT.lock().unwrap_or_else(|e| e.into_inner());
            let c = cap.as_ref().expect("provisional capture present");
            assert!(c.veprof_1hz_last.is_none(), "1 Hz clock must stay untouched before activation");
            assert!(!c.prev.initialized);
        }

        crate::cardzones::activate_capture(id);
        assert_eq!(
            commit_veprof_frame_locked_with(
                id,
                101,
                t0 + std::time::Duration::from_millis(16),
                ext,
                || SharedFrameDrain::default(),
                vesuvite_perf_format::recorder::elapsed_ns_for,
                crate::cardzones::commit_capture_frame,
            ),
            Some(true),
            "first present after producer activation must still fire the initial 1 Hz tick"
        );

        let _ = crate::cardzones::seal_capture(id);
        let drain = vesuvite_perf_format::recorder::begin_drain_for(id).expect("drain");
        crate::cardzones::end_capture(id);
        drain.finish("test").expect("finish");
        drop(guard);

        let decoded = vesuvite_perf_format::read_capture_file(&path).expect("decode");
        assert_eq!(decoded.capture.frames.len(), 1);
        assert_eq!(decoded.capture.frames[0].frame_index, 101);
    }
}

#[cfg(test)]
pub(super) mod fault_latch_tests {
    use super::*;
    use crate::host::linux::MockDomainBackend;
    use std::sync::atomic::{AtomicBool, AtomicU32};

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(in crate::host::linux) enum Poison {
        None,
        TitleLists,
        Helpers,
        Every,
    }

    /// A mock backend whose closed lists carry a latched recording fault on demand, logging what is submitted, discarded and shown.
    pub(in crate::host::linux) struct LatchBackend {
        inner: &'static MockDomainBackend,
        poison: Mutex<Poison>,
        next_helper: AtomicU32,
        helpers: Mutex<Vec<CmdListHandle>>,
        discarded: Mutex<Vec<CmdListHandle>>,
        destroyed: Mutex<Vec<CmdListHandle>>,
        submitted: Mutex<Vec<CmdListHandle>>,
        presents: AtomicUsize,
        fail_close: AtomicBool,
        fail_open: AtomicBool,
        opened: Mutex<Vec<CmdListHandle>>,
        fail_title_close: AtomicBool,
        texture_barriers: Mutex<Vec<(CmdListHandle, Vec<vesuvite_gpu_abi::TextureBarrier>)>>,
        /// Ranges zeroed, by buffer.
        pub(in crate::host::linux) zeroed: Mutex<Vec<(vesuvite_gpu_abi::BufferId, Vec<(u64, u64)>)>>,
    }

    impl LatchBackend {
        pub(in crate::host::linux) fn new() -> &'static Self {
            let inner = MockDomainBackend::new([0, 1, 2], true, false);
            inner.set_auto_signal_sync(true);
            Box::leak(Box::new(Self {
                inner,
                poison: Mutex::new(Poison::None),
                next_helper: AtomicU32::new(7000),
                helpers: Mutex::new(Vec::new()),
                discarded: Mutex::new(Vec::new()),
                destroyed: Mutex::new(Vec::new()),
                submitted: Mutex::new(Vec::new()),
                presents: AtomicUsize::new(0),
                fail_close: AtomicBool::new(false),
                fail_open: AtomicBool::new(false),
                opened: Mutex::new(Vec::new()),
                fail_title_close: AtomicBool::new(false),
                texture_barriers: Mutex::new(Vec::new()),
                zeroed: Mutex::new(Vec::new()),
            }))
        }

        pub(in crate::host::linux) fn set_fail_close(&self, fail: bool) {
            self.fail_close.store(fail, Ordering::Relaxed);
        }

        pub(in crate::host::linux) fn set_fail_open(&self, fail: bool) {
            self.fail_open.store(fail, Ordering::Relaxed);
        }

        /// The helper lists opened again, in order.
        pub(in crate::host::linux) fn opened(&self) -> Vec<CmdListHandle> {
            self.opened.lock().unwrap().clone()
        }

        pub(in crate::host::linux) fn fail_on_signal(&self, value: u64) {
            self.inner.fail_on_signal(value);
        }

        fn set_fail_title_close(&self, fail: bool) {
            self.fail_title_close.store(fail, Ordering::Relaxed);
        }

        fn texture_barriers(&self) -> Vec<(CmdListHandle, Vec<vesuvite_gpu_abi::TextureBarrier>)> {
            self.texture_barriers.lock().unwrap().clone()
        }

        pub(in crate::host::linux) fn destroyed(&self) -> Vec<CmdListHandle> {
            self.destroyed.lock().unwrap().clone()
        }

        pub(in crate::host::linux) fn poison(&self, poison: Poison) {
            *self.poison.lock().unwrap() = poison;
        }

        pub(in crate::host::linux) fn is_helper(&self, cmd: CmdListHandle) -> bool {
            self.helpers.lock().unwrap().contains(&cmd)
        }

        pub(in crate::host::linux) fn discarded(&self) -> Vec<CmdListHandle> {
            self.discarded.lock().unwrap().clone()
        }

        pub(in crate::host::linux) fn submitted(&self) -> Vec<CmdListHandle> {
            self.submitted.lock().unwrap().clone()
        }

        pub(in crate::host::linux) fn presents(&self) -> usize {
            self.presents.load(Ordering::SeqCst)
        }
    }

    #[test]
    fn present_device_loss_refuses_a_later_title_batch() {
        // A lost device or a reaper closes whatever capture session is open.
        let _capture = crate::cardzones::veprof_test_lock();
        use crate::host::linux::execute::Sender;
        use vesuvite_gpu_abi::BackendError;

        let backend = LatchBackend::new();
        let host = Host::create_with_backend(backend).expect("mock host");
        host.present_failed("swapchain_present", &BackendError::DeviceLost("mock lost".into()), 1);
        let title = HostList::new(CmdListHandle::from_parts(9499, 1));
        let _ = title.recording().cmd();
        assert!(host.execute_inner(ExecBatch::Borrowed(&[&title]), 0, crate::queues::GRAPHICS, Sender::Title).is_ok());
        assert!(backend.submitted().is_empty());
        assert_eq!(backend.discarded(), vec![title.unnamed()]);
        assert!(title.released());
        host.quiesce_for_shutdown();
    }

    mod delegate {
        use super::{LatchBackend, Poison};
        use vesuvite_gpu_abi::*;
        use std::path::Path;
        use std::sync::atomic::Ordering;

        impl HostBackend for LatchBackend {
            fn cmd_fault(&self, cmd: CmdListHandle) -> Option<CmdFault> {
                match *self.poison.lock().unwrap() {
                    Poison::None => None,
                    Poison::TitleLists => (!self.is_helper(cmd)).then_some(CmdFault::Present),
                    Poison::Helpers => self.is_helper(cmd).then_some(CmdFault::Present),
                    Poison::Every => Some(CmdFault::Present),
                }
            }
            fn cmd_zero_buffer(&self, _cmd: CmdListHandle, buffer: BufferId, ranges: &[(u64, u64)]) -> bool {
                self.zeroed.lock().unwrap().push((buffer, ranges.to_vec()));
                true
            }
            fn discard_cmd_list(&self, cmd: CmdListHandle) {
                self.discarded.lock().unwrap().push(cmd);
            }
            fn create_helper_cmd_list(&self, _queue: QueueKind) -> BackendResult<CmdListHandle> {
                let cmd = CmdListHandle::from_parts(self.next_helper.fetch_add(1, Ordering::Relaxed), 1);
                self.helpers.lock().unwrap().push(cmd);
                Ok(cmd)
            }
            fn queue_submit(&self, queue: QueueKind, lists: &[CmdListHandle], waits: &[(FenceHandle, u64)], signals: &[(FenceHandle, u64)]) -> BackendResult<()> {
                self.submitted.lock().unwrap().extend_from_slice(lists);
                self.inner.queue_submit(queue, lists, waits, signals)
            }
            fn queue_submit_reserved(&self, reserved: Vec<SubmitReservation>, lists: &[CmdListHandle], waits: &[(FenceHandle, u64)], signals: &[(FenceHandle, u64)]) -> BackendResult<()> {
                self.submitted.lock().unwrap().extend_from_slice(lists);
                self.inner.queue_submit_reserved(reserved, lists, waits, signals)
            }
            fn queue_submit_reserved_with_accept(&self, reserved: Vec<SubmitReservation>, lists: &[CmdListHandle], waits: &[(FenceHandle, u64)], signals: &[(FenceHandle, u64)], on_accepted: &mut dyn FnMut()) -> BackendResult<()> {
                self.submitted.lock().unwrap().extend_from_slice(lists);
                self.inner.queue_submit_reserved_with_accept(reserved, lists, waits, signals, on_accepted)
            }
            fn create_swapchain(&self, _width: u32, _height: u32, _format: DxgiFormat, _hdr10: bool) -> BackendResult<SwapchainHandle> {
                Ok(SwapchainHandle::from_parts(1, 1))
            }
            fn swapchain_acquire_next(&self, _swapchain: SwapchainHandle) -> BackendResult<(u32, ImageId)> {
                Ok((0, ImageId::from_parts(0x7500, 1)))
            }
            fn swapchain_present(&self, _swapchain: SwapchainHandle, _image_index: u32, _tearing: bool, _frame_id: u64) -> BackendResult<PresentStatus> {
                self.presents.fetch_add(1, Ordering::SeqCst);
                Ok(PresentStatus::Ok)
            }
            fn open_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> { self.inner.open_cmd_list(cmd) }
            fn capabilities(&self) -> DeviceCapabilities { self.inner.capabilities() }
            fn format_supports_rt_uav(&self, format: DxgiFormat) -> bool { self.inner.format_supports_rt_uav(format) }
            fn format_supports_typed_uav_load(&self, format: DxgiFormat) -> bool { self.inner.format_supports_typed_uav_load(format) }
            fn video_memory_info(&self) -> Option<VideoMemoryInfo> { self.inner.video_memory_info() }
            fn device_removed_reason(&self) -> Option<String> { self.inner.device_removed_reason() }
            fn set_buffer_debug_name(&self, buffer: BufferId, name: &str) { self.inner.set_buffer_debug_name(buffer, name) }
            fn set_image_debug_name(&self, image: ImageId, name: &str) { self.inner.set_image_debug_name(image, name) }
            fn set_pipeline_debug_name(&self, pipeline: PipelineId, name: &str) { self.inner.set_pipeline_debug_name(pipeline, name) }
            fn flush_debug_messages(&self) { self.inner.flush_debug_messages() }
            fn wait_idle(&self) { self.inner.wait_idle() }
            fn create_heap(&self, kind: MemoryKind, pool: MemoryPool, size: u64, allow_textures: bool) -> BackendResult<HeapId> { self.inner.create_heap(kind, pool, size, allow_textures) }
            fn destroy_heap(&self, heap: HeapId) { self.inner.destroy_heap(heap) }
            fn create_buffer(&self, kind: MemoryKind, pool: MemoryPool, size: u64, uav: bool, accel_struct: bool) -> BackendResult<BufferId> { self.inner.create_buffer(kind, pool, size, uav, accel_struct) }
            fn create_placed_buffer(&self, heap: HeapId, offset: u64, size: u64, uav: bool) -> BackendResult<BufferId> { self.inner.create_placed_buffer(heap, offset, size, uav) }
            fn create_reserved_buffer(&self, size: u64, initial_state: u32) -> BackendResult<BufferId> { self.inner.create_reserved_buffer(size, initial_state) }
            fn destroy_buffer(&self, buffer: BufferId) { self.inner.destroy_buffer(buffer) }
            fn buffer_gpu_address(&self, buffer: BufferId) -> u64 { self.inner.buffer_gpu_address(buffer) }
            fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8> { self.inner.buffer_mapped_ptr(buffer) }
            fn buffer_desc(&self, buffer: BufferId) -> ResourceDesc { self.inner.buffer_desc(buffer) }
            fn queue_bind_sparse(&self, queue: QueueKind, ops: &[SparseBindOp], wait_fence: Option<(FenceHandle, u64)>, signal_fence: Option<(FenceHandle, u64)>) -> BackendResult<()> { self.inner.queue_bind_sparse(queue, ops, wait_fence, signal_fence) }
            fn create_image(&self, pool: MemoryPool, desc: &ResourceDesc, initial_layout: u32, castable_formats: &[DxgiFormat], clear_value: Option<ClearValue>) -> BackendResult<ImageId> { self.inner.create_image(pool, desc, initial_layout, castable_formats, clear_value) }
            fn create_placed_image(&self, heap: HeapId, offset: u64, desc: &ResourceDesc, initial_layout: u32, castable_formats: &[DxgiFormat], clear_value: Option<ClearValue>) -> BackendResult<ImageId> { self.inner.create_placed_image(heap, offset, desc, initial_layout, castable_formats, clear_value) }
            fn alloc_streamed_image(&self, desc: &ResourceDesc, initial_state: u32, may_grow: bool) -> BackendResult<(ImageId, StreamedAllocInfo)> { self.inner.alloc_streamed_image(desc, initial_state, may_grow) }
            fn streamed_allocator_stats(&self) -> Option<StreamedStats> { self.inner.streamed_allocator_stats() }
            fn destroy_image(&self, image: ImageId) { self.inner.destroy_image(image) }
            fn image_desc(&self, image: ImageId) -> ResourceDesc { self.inner.image_desc(image) }
            fn resource_allocation_info(&self, desc: &ResourceDesc) -> (u64, u64) { self.inner.resource_allocation_info(desc) }
            fn alias_requirements(&self, desc: &ResourceDesc, castable_formats: &[DxgiFormat]) -> Option<(u64, u64, u32)> { self.inner.alias_requirements(desc, castable_formats) }
            fn copyable_footprints(&self, desc: &ResourceDesc, first_sub: u32, num_subs: u32, base_offset: u64, out: &mut [PlacedSubresourceFootprint]) -> u64 { self.inner.copyable_footprints(desc, first_sub, num_subs, base_offset, out) }
            fn create_descriptor_heap(&self, kind: DescHeapKind, count: u32) -> BackendResult<(DescHeapHandle, DescHeapInfo)> { self.inner.create_descriptor_heap(kind, count) }
            fn clear_final_slots(&self, slots: &[u32]) { self.inner.clear_final_slots(slots); }
            fn destroy_descriptor_heap(&self, heap: DescHeapHandle) { self.inner.destroy_descriptor_heap(heap) }
            fn write_cbv(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc) { self.inner.write_cbv(heap, slot, desc) }
            fn write_srv_buffer(&self, heap: DescHeapHandle, slot: u32, buffer: BufferId, desc: &BufferSrvDesc) { self.inner.write_srv_buffer(heap, slot, buffer, desc) }
            fn write_srv_image(&self, heap: DescHeapHandle, slot: u32, image: ImageId, desc: &ImageSrvDesc) { self.inner.write_srv_image(heap, slot, image, desc) }
            fn write_srv_accel_struct(&self, heap: DescHeapHandle, slot: u32, tlas_gpu_va: u64) -> bool { self.inner.write_srv_accel_struct(heap, slot, tlas_gpu_va) }
            fn write_uav_buffer(&self, heap: DescHeapHandle, slot: u32, buffer: BufferId, desc: &BufferUavDesc) { self.inner.write_uav_buffer(heap, slot, buffer, desc) }
            fn write_uav_image(&self, heap: DescHeapHandle, slot: u32, image: ImageId, desc: &ImageUavDesc) { self.inner.write_uav_image(heap, slot, image, desc) }
            fn write_null_srv(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) { self.inner.write_null_srv(heap, slot, dimension, format) }
            fn write_null_uav(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat) { self.inner.write_null_uav(heap, slot, dimension, format) }
            fn write_sampler(&self, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc) { self.inner.write_sampler(heap, slot, desc) }
            fn create_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<PipelineId> { self.inner.create_graphics_pipeline(desc) }
            fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> BackendResult<PipelineId> { self.inner.create_compute_pipeline(desc) }
            fn destroy_pipeline(&self, pipeline: PipelineId) { self.inner.destroy_pipeline(pipeline) }
            fn pipeline_cache_set_dir(&self, dir: &Path) { self.inner.pipeline_cache_set_dir(dir) }
            fn pipeline_cache_flush(&self) { self.inner.pipeline_cache_flush() }
            fn create_command_signature(&self, kind: IndirectKind, byte_stride: u32) -> BackendResult<CmdSigHandle> { self.inner.create_command_signature(kind, byte_stride) }
            fn destroy_command_signature(&self, sig: CmdSigHandle) { self.inner.destroy_command_signature(sig) }
            fn create_cmd_list(&self, queue: QueueKind, initially_open: bool) -> BackendResult<CmdListHandle> { self.inner.create_cmd_list(queue, initially_open) }
            fn close_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
                if self.fail_close.load(Ordering::Relaxed)
                    || (self.fail_title_close.load(Ordering::Relaxed) && !self.is_helper(cmd))
                {
                    return Err(BackendError::Other("injected close failure".into()));
                }
                self.inner.close_cmd_list(cmd)
            }
            fn destroy_cmd_list(&self, cmd: CmdListHandle) {
                self.destroyed.lock().unwrap().push(cmd);
                self.inner.destroy_cmd_list(cmd)
            }
            fn open_helper_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
                if self.fail_open.load(Ordering::Relaxed) {
                    return Err(BackendError::DeviceLost("a test's".to_owned()));
                }
                self.opened.lock().unwrap().push(cmd);
                self.inner.open_helper_cmd_list(cmd)
            }
            fn create_fence(&self, initial_value: u64) -> BackendResult<FenceHandle> { self.inner.create_fence(initial_value) }
            fn destroy_fence(&self, fence: FenceHandle) { self.inner.destroy_fence(fence) }
            fn fence_completed_value(&self, fence: FenceHandle) -> u64 { self.inner.fence_completed_value(fence) }
            fn fence_wait_cpu(&self, fence: FenceHandle, value: u64, timeout_ns: u64) -> BackendResult<bool> { self.inner.fence_wait_cpu(fence, value, timeout_ns) }
            fn reserve_submit(&self, queue: QueueKind) -> BackendResult<SubmitReservation> { self.inner.reserve_submit(queue) }
            fn queue_signal(&self, queue: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()> { self.inner.queue_signal(queue, fence, value) }
            fn queue_wait(&self, queue: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()> { self.inner.queue_wait(queue, fence, value) }
            fn queue_clock(&self, queue: QueueKind) -> Option<(u64, u64)> { self.inner.queue_clock(queue) }
            fn submitted_values(&self) -> [u64; 3] { self.inner.submitted_values() }
            fn completed_values(&self) -> [u64; 3] { self.inner.completed_values() }
            fn cmd_barrier(&self, cmd: CmdListHandle, globals: &[GlobalBarrier], textures: &[TextureBarrier], buffers: &[BufferBarrier]) {
                if !textures.is_empty() {
                    self.texture_barriers.lock().unwrap().push((cmd, textures.to_vec()));
                }
                self.inner.cmd_barrier(cmd, globals, textures, buffers)
            }
            fn cmd_legacy_barriers(&self, cmd: CmdListHandle, barriers: &[LegacyBarrier]) { self.inner.cmd_legacy_barriers(cmd, barriers) }
            fn cmd_set_render_targets(&self, cmd: CmdListHandle, color: &[(ImageId, RtvDesc)], depth: Option<(ImageId, DsvDesc)>) { self.inner.cmd_set_render_targets(cmd, color, depth) }
            fn cmd_clear_rtv(&self, cmd: CmdListHandle, image: ImageId, desc: &RtvDesc, rgba: [f32; 4], rects: &[Rect]) { self.inner.cmd_clear_rtv(cmd, image, desc, rgba, rects) }
            fn cmd_clear_dsv(&self, cmd: CmdListHandle, image: ImageId, desc: &DsvDesc, flags: u32, depth: f32, stencil: u8, rects: &[Rect]) { self.inner.cmd_clear_dsv(cmd, image, desc, flags, depth, stencil, rects) }
            fn cmd_set_viewports(&self, cmd: CmdListHandle, viewports: &[Viewport]) { self.inner.cmd_set_viewports(cmd, viewports) }
            fn cmd_set_scissors(&self, cmd: CmdListHandle, rects: &[Rect]) { self.inner.cmd_set_scissors(cmd, rects) }
            fn cmd_set_blend_factor(&self, cmd: CmdListHandle, factor: [f32; 4]) { self.inner.cmd_set_blend_factor(cmd, factor) }
            fn cmd_set_stencil_ref(&self, cmd: CmdListHandle, reference: u32) { self.inner.cmd_set_stencil_ref(cmd, reference) }
            fn cmd_set_depth_bounds(&self, cmd: CmdListHandle, min: f32, max: f32) { self.inner.cmd_set_depth_bounds(cmd, min, max) }
            fn cmd_set_primitive_topology(&self, cmd: CmdListHandle, topology: u32) { self.inner.cmd_set_primitive_topology(cmd, topology) }
            fn cmd_set_pipeline(&self, cmd: CmdListHandle, pipeline: PipelineId) { self.inner.cmd_set_pipeline(cmd, pipeline) }
            fn cmd_set_descriptor_heaps(&self, cmd: CmdListHandle, view_heap: Option<DescHeapHandle>, sampler_heap: Option<DescHeapHandle>) { self.inner.cmd_set_descriptor_heaps(cmd, view_heap, sampler_heap) }
            fn cmd_set_root_constants(&self, cmd: CmdListHandle, compute: bool, param_idx: u32, values: &[u32], dest_offset: u32) { self.inner.cmd_set_root_constants(cmd, compute, param_idx, values, dest_offset) }
            fn cmd_set_vertex_buffers(&self, cmd: CmdListHandle, start_slot: u32, views: &[VertexBufferView]) { self.inner.cmd_set_vertex_buffers(cmd, start_slot, views) }
            fn cmd_set_index_buffer(&self, cmd: CmdListHandle, view: Option<IndexBufferView>) { self.inner.cmd_set_index_buffer(cmd, view) }
            fn cmd_draw_instanced(&self, cmd: CmdListHandle, vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32) -> bool { self.inner.cmd_draw_instanced(cmd, vertex_count, instance_count, start_vertex, start_instance) }
            fn cmd_draw_indexed_instanced(&self, cmd: CmdListHandle, index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32) -> bool { self.inner.cmd_draw_indexed_instanced(cmd, index_count, instance_count, start_index, base_vertex, start_instance) }
            fn cmd_dispatch(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) { self.inner.cmd_dispatch(cmd, x, y, z) }
            fn cmd_dispatch_mesh(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) -> bool { self.inner.cmd_dispatch_mesh(cmd, x, y, z) }
            fn cmd_execute_indirect(&self, cmd: CmdListHandle, sig: CmdSigHandle, max_count: u32, arg_buf: BufferId, arg_offset: u64, count_buf: Option<(BufferId, u64)>) { self.inner.cmd_execute_indirect(cmd, sig, max_count, arg_buf, arg_offset, count_buf) }
            fn cmd_copy_buffer_region(&self, cmd: CmdListHandle, dst: BufferId, dst_offset: u64, src: BufferId, src_offset: u64, bytes: u64) { self.inner.cmd_copy_buffer_region(cmd, dst, dst_offset, src, src_offset, bytes) }
            fn cmd_copy_image_whole(&self, cmd: CmdListHandle, dst: ImageId, src: ImageId) { self.inner.cmd_copy_image_whole(cmd, dst, src) }
            fn cmd_copy_buffer_whole(&self, cmd: CmdListHandle, dst: BufferId, src: BufferId) { self.inner.cmd_copy_buffer_whole(cmd, dst, src) }
            fn cmd_copy_texture_region(&self, cmd: CmdListHandle, dst: &TextureCopyLocation, dst_xyz: [u32; 3], src: &TextureCopyLocation, src_box: Option<Box3d>) { self.inner.cmd_copy_texture_region(cmd, dst, dst_xyz, src, src_box) }
            fn cmd_resolve_subresource(&self, cmd: CmdListHandle, dst: ImageId, dst_sub: u32, src: ImageId, src_sub: u32, format: DxgiFormat) { self.inner.cmd_resolve_subresource(cmd, dst, dst_sub, src, src_sub, format) }
            fn cmd_write_buffer_immediate(&self, cmd: CmdListHandle, buffer: BufferId, offset: u64, value: u32, bottom_of_pipe: bool) { self.inner.cmd_write_buffer_immediate(cmd, buffer, offset, value, bottom_of_pipe) }
            fn create_query_pool(&self, kind: QueryKind, count: u32) -> BackendResult<QueryPoolHandle> { self.inner.create_query_pool(kind, count) }
            fn destroy_query_pool(&self, pool: QueryPoolHandle) { self.inner.destroy_query_pool(pool) }
            fn cmd_begin_query(&self, cmd: CmdListHandle, pool: QueryPoolHandle, kind: QueryKind, index: u32) { self.inner.cmd_begin_query(cmd, pool, kind, index) }
            fn cmd_end_query(&self, cmd: CmdListHandle, pool: QueryPoolHandle, kind: QueryKind, index: u32) { self.inner.cmd_end_query(cmd, pool, kind, index) }
            fn cmd_write_timestamp(&self, cmd: CmdListHandle, pool: QueryPoolHandle, index: u32) { self.inner.cmd_write_timestamp(cmd, pool, index) }
            fn cmd_resolve_query_data(&self, cmd: CmdListHandle, pool: QueryPoolHandle, kind: QueryKind, start: u32, count: u32, dst: BufferId, dst_offset: u64) { self.inner.cmd_resolve_query_data(cmd, pool, kind, start, count, dst, dst_offset) }
            fn cmd_sum_counts(&self, cmd: CmdListHandle, dst: BufferId, sums: &[CountSum], pieces: &[CountPiece]) -> bool { self.inner.cmd_sum_counts(cmd, dst, sums, pieces) }
            fn query_refusals(&self) -> QueryRefusals { self.inner.query_refusals() }
            fn cmd_begin_event(&self, cmd: CmdListHandle, name: &str) { self.inner.cmd_begin_event(cmd, name) }
            fn cmd_end_event(&self, cmd: CmdListHandle) { self.inner.cmd_end_event(cmd) }
            fn cmd_set_marker(&self, cmd: CmdListHandle, name: &str) { self.inner.cmd_set_marker(cmd, name) }
            fn cmd_clamp_indirect(&self, cmd: CmdListHandle, params: &IndirectClampParams, src_args_va: u64, count_va: u64, dst_args_va: u64, budget_va: u64) { self.inner.cmd_clamp_indirect(cmd, params, src_args_va, count_va, dst_args_va, budget_va) }
            fn cmd_card_compare(&self, cmd: CmdListHandle, desc: &CardComparePassDesc) { self.inner.cmd_card_compare(cmd, desc) }
            fn cmd_card_fetch(&self, cmd: CmdListHandle, desc: &CardFetchPassDesc) { self.inner.cmd_card_fetch(cmd, desc) }
            fn cmd_draw_depth_plane(&self, cmd: CmdListHandle, twin: ImageId, depth: ImageId, depth_format: DxgiFormat, sixteen_bit_steps: bool) { self.inner.cmd_draw_depth_plane(cmd, twin, depth, depth_format, sixteen_bit_steps) }
            fn cmd_present_plane(&self, cmd: CmdListHandle, back: ImageId, back_size: [u32; 2], back_format: DxgiFormat, src: ImageId, src_format: DxgiFormat, blend: bool, exposure_mul: f32, paper_white_nits: f32, flags: u32) { self.inner.cmd_present_plane(cmd, back, back_size, back_format, src, src_format, blend, exposure_mul, paper_white_nits, flags) }
            fn cmd_nis_sharpen(&self, cmd: CmdListHandle, src: ImageId, dst: ImageId, format: DxgiFormat, config_words: &[u32; 28], width: u32, height: u32, hdr: bool) -> BackendResult<()> { self.inner.cmd_nis_sharpen(cmd, src, dst, format, config_words, width, height, hdr) }
            fn cmd_rt_decode_indices(&self, cmd: CmdListHandle, triangles: u32, swap: bool, bias: u32, src_va: u64, dst_va: u64) { self.inner.cmd_rt_decode_indices(cmd, triangles, swap, bias, src_va, dst_va) }
            fn cmd_rt_decode_positions(&self, cmd: CmdListHandle, vertices: u32, stride: u32, header_va: u64, src_va: u64, dst_va: u64) { self.inner.cmd_rt_decode_positions(cmd, vertices, stride, header_va, src_va, dst_va) }
            fn cmd_rt_build_instances(&self, cmd: CmdListHandle, params: &RtInstancesPassDesc) { self.inner.cmd_rt_build_instances(cmd, params) }
            fn cmd_rt_copy_triangles(&self, cmd: CmdListHandle, params: &RtTrianglesPassDesc) { self.inner.cmd_rt_copy_triangles(cmd, params) }
            fn cmd_rt_copy_pool(&self, cmd: CmdListHandle, dst_offset: u32, src_offset: u32, dwords: u32, pool_va: u64) { self.inner.cmd_rt_copy_pool(cmd, dst_offset, src_offset, dwords, pool_va) }
            fn rt_prebuild_info(&self, inputs: &AccelStructInputs, flags: u32) -> BackendResult<AccelStructPrebuildInfo> { self.inner.rt_prebuild_info(inputs, flags) }
            fn create_accel_struct(&self, level: AccelStructLevel, buffer: BufferId, offset: u64, size: u64) -> BackendResult<AccelStructHandle> { self.inner.create_accel_struct(level, buffer, offset, size) }
            fn destroy_accel_struct(&self, accel: AccelStructHandle) { self.inner.destroy_accel_struct(accel) }
            fn accel_struct_gpu_address(&self, accel: AccelStructHandle) -> u64 { self.inner.accel_struct_gpu_address(accel) }
            fn cmd_build_accel_struct(&self, cmd: CmdListHandle, dst: AccelStructHandle, src: Option<AccelStructHandle>, inputs: &AccelStructInputs, flags: u32, scratch_va: u64, postbuild: Option<(BufferId, u64)>) { self.inner.cmd_build_accel_struct(cmd, dst, src, inputs, flags, scratch_va, postbuild) }
            fn cmd_copy_accel_struct(&self, cmd: CmdListHandle, dst: AccelStructHandle, src: AccelStructHandle, mode: AccelStructCopyMode) { self.inner.cmd_copy_accel_struct(cmd, dst, src, mode) }
            fn cmd_emit_accel_struct_postbuild_info(&self, cmd: CmdListHandle, accel: AccelStructHandle, kind: RtPostbuildInfoKind, dst: BufferId, dst_offset: u64) { self.inner.cmd_emit_accel_struct_postbuild_info(cmd, accel, kind, dst, dst_offset) }
            fn cmd_build_accel_structs(&self, cmd: CmdListHandle, builds: &[AccelStructBuild<'_>]) { self.inner.cmd_build_accel_structs(cmd, builds) }
            fn cmd_write_accel_struct_compacted_sizes(&self, cmd: CmdListHandle, accels: &[AccelStructHandle], dst: BufferId, dst_offset: u64) { self.inner.cmd_write_accel_struct_compacted_sizes(cmd, accels, dst, dst_offset) }
            fn hdr_display_info(&self) -> Option<[f32; 3]> { self.inner.hdr_display_info() }
            fn resize_swapchain(&self, swapchain: SwapchainHandle, width: u32, height: u32, format: DxgiFormat, hdr10: bool) -> BackendResult<()> { self.inner.resize_swapchain(swapchain, width, height, format, hdr10) }
            fn destroy_swapchain(&self, swapchain: SwapchainHandle) { self.inner.destroy_swapchain(swapchain) }
            fn swapchain_bind_writer(&self, swapchain: SwapchainHandle, image_index: u32, cmd: CmdListHandle) -> BackendResult<()> { self.inner.swapchain_bind_writer(swapchain, image_index, cmd) }
            fn swapchain_client_size(&self, swapchain: SwapchainHandle) -> Option<[u32; 2]> { self.inner.swapchain_client_size(swapchain) }
            fn swapchain_dpi(&self, swapchain: SwapchainHandle) -> Option<(u32, u32)> { self.inner.swapchain_dpi(swapchain) }
            fn swapchain_toggle_fullscreen(&self, swapchain: SwapchainHandle) { self.inner.swapchain_toggle_fullscreen(swapchain) }
            fn upscaler_prepare(&self) -> UpscalerCaps { self.inner.upscaler_prepare() }
            fn upscaler_create(&self, cmd: CmdListHandle, desc: &UpscalerCreateDesc) -> BackendResult<UpscalerHandle> { self.inner.upscaler_create(cmd, desc) }
            fn upscaler_evaluate(&self, cmd: CmdListHandle, handle: UpscalerHandle, eval: &UpscalerEvalDesc) -> BackendResult<()> { self.inner.upscaler_evaluate(cmd, handle, eval) }
            fn upscaler_destroy(&self, handle: UpscalerHandle) { self.inner.upscaler_destroy(handle) }
            fn framegen_caps(&self) -> FrameGenCaps { self.inner.framegen_caps() }
            fn framegen_create(&self, cmd: CmdListHandle, desc: &FrameGenCreateDesc) -> BackendResult<FrameGenHandle> { self.inner.framegen_create(cmd, desc) }
            fn framegen_evaluate(&self, cmd: CmdListHandle, handle: FrameGenHandle, eval: &FrameGenEvalDesc) -> BackendResult<()> { self.inner.framegen_evaluate(cmd, handle, eval) }
            fn framegen_destroy(&self, handle: FrameGenHandle) { self.inner.framegen_destroy(handle) }
            fn reflex_set_sleep_mode(&self, swapchain: Option<SwapchainHandle>, low_latency: bool, boost: bool, min_interval_us: u32) -> bool { self.inner.reflex_set_sleep_mode(swapchain, low_latency, boost, min_interval_us) }
            fn reflex_sleep(&self, swapchain: Option<SwapchainHandle>, frame_id: u64) -> bool { self.inner.reflex_sleep(swapchain, frame_id) }
            fn reflex_set_marker(&self, swapchain: Option<SwapchainHandle>, frame_id: u64, kind: LatencyMarkerKind) -> bool { self.inner.reflex_set_marker(swapchain, frame_id, kind) }
        }
    }

    fn poisoned_present_row() -> u64 {
        vesuvite_core::faults::snapshot()
            .iter()
            .find(|r| r.subsystem == "gpu.present" && r.name == "poisoned")
            .map_or(0, |r| r.count)
    }

    fn present(host: &Host, frame: u64) {
        let _ = host.present_image(ImageId::from_parts(0x7501, 1), 64, 64, DxgiFormat::R8G8B8A8_UNORM, frame);
    }

    fn pooled(host: &Host, cmd: CmdListHandle) -> bool {
        host.present_pool.lock().unwrap().slots.iter().any(|s| s.cmd == cmd)
    }

    #[test]
    fn a_clean_composite_is_submitted_and_shown() {
        let _lock = crate::cardzones::veprof_test_lock();
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        present(&host, 1);
        let composite = b.submitted().into_iter().find(|&c| !b.is_helper(c)).expect("control: the composite reaches queue_submit");
        assert!(pooled(&host, composite), "control: the composite keeps its present slot");
        assert_eq!(b.presents(), 1);
        assert!(b.discarded().is_empty());
        host.quiesce_for_shutdown();
    }

    #[test]
    fn a_poisoned_composite_is_discarded_and_never_submitted() {
        let _lock = crate::cardzones::veprof_test_lock();
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        b.poison(Poison::TitleLists);
        let failed = FAILED_SUBMITS.load(Ordering::Relaxed);
        let poisoned = POISONED_PRESENT.get();
        present(&host, 1);
        let discarded = b.discarded();
        let composite = discarded.iter().copied().find(|&c| !b.is_helper(c)).expect("the composite is discarded");
        assert!(!b.submitted().contains(&composite), "the poisoned composite never reaches queue_submit");
        assert!(!pooled(&host, composite), "the poisoned composite's present slot is dropped");
        let sent = b.submitted();
        assert!(!sent.is_empty() && sent.iter().all(|&c| b.is_helper(c)), "only the clean fallback DISPLAYED transition is sent");
        assert_eq!(b.presents(), 1, "the image is shown only through the fallback transition");
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed);
        assert!(POISONED_PRESENT.get() > poisoned);
        assert!(poisoned_present_row() > 0, "the X1 gpu.present/poisoned row is registered");
        host.quiesce_for_shutdown();
    }

    #[test]
    fn a_poisoned_fallback_transition_is_discarded_and_nothing_is_shown() {
        let _lock = crate::cardzones::veprof_test_lock();
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        b.poison(Poison::Every);
        present(&host, 1);
        let discarded = b.discarded();
        assert!(discarded.iter().any(|&c| !b.is_helper(c)), "the composite is discarded");
        assert!(discarded.iter().any(|&c| b.is_helper(c)), "the fallback DISPLAYED transition is discarded");
        assert!(b.submitted().is_empty(), "no poisoned list reaches queue_submit");
        assert_eq!(b.presents(), 0, "an image without a DISPLAYED transition is never shown");
        host.quiesce_for_shutdown();
    }

    #[test]
    fn a_poisoned_capture_transition_skips_the_capture() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let back = ImageId::from_parts(0x7502, 1);
        let clean = host.capture_transition(back, 1).expect("control: a clean capture transition is kept");
        host.backend.destroy_cmd_list(clean);
        assert!(b.discarded().is_empty());

        b.poison(Poison::Every);
        let failed = FAILED_SUBMITS.load(Ordering::Relaxed);
        assert_eq!(host.capture_transition(back, 2), None, "a poisoned capture transition is not handed to submit");
        assert_eq!(b.discarded().len(), 1);
        assert!(b.submitted().is_empty());
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn a_composite_that_does_not_close_gives_its_acquired_picture_back() {
        let _lock = crate::cardzones::veprof_test_lock();
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        b.set_fail_title_close(true);
        present(&host, 1);
        let sent = b.submitted();
        assert!(!sent.is_empty() && sent.iter().all(|&c| b.is_helper(c)), "only the fallback DISPLAYED transition is sent");
        assert_eq!(b.presents(), 1, "the acquired picture is returned, not leaked");
        let turned = [vesuvite_gpu_abi::BarrierLayout::UNDEFINED.0, vesuvite_gpu_abi::BarrierLayout::DISPLAYED.0];
        let back = ImageId::from_parts(0x7500, 1);
        assert!(
            b.texture_barriers().iter().any(|(cmd, list)| b.is_helper(*cmd) && list.iter().any(|t| t.image == back && t.layout == turned && t.discard)),
            "it is turned from UNDEFINED to DISPLAYED"
        );
        host.quiesce_for_shutdown();
    }
}
