//! Zero-alloc F9 HUD frametime recorder and background paint thread for HUD, .veprof badge, and hotkey hint layers.

mod badge;
mod compact;
mod detailed;
mod hint;
pub mod model;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::hostmem::{Place, POOLS};
use super::frame_split::{self, GpuTime, Limit};
use super::perf::{self, Size};
use super::ui::geom::IRect;
use super::ui::surface::{self, Frame, FramePool, OutputKey};
use super::{Layer, panels};

pub use model::{HudLabels, set_labels};
pub(crate) use model::labels;
use model::{HudSnapshot, PoolGroup, group_of};

const RECENT_CAP: usize = 128;
const BARS_LEN: usize = 120;
const MINUTE_CAP: usize = 16_384;
const PRESENT_SAMPLES: usize = 5;
const REFRESH: Duration = Duration::from_millis(250);
const HINT_DURATION: Duration = Duration::from_secs(6);
const NS_PER_SEC: u64 = 1_000_000_000;
const BADGE_HUD_GAP_PX: i32 = 8;
const RATE_OVER_MS: f32 = 1000.0;
const LOWS_OVER_MS: f64 = 60_000.0;
const WARM_MS: f64 = 2000.0;
const MIN_RATE_MS: f32 = 100.0;
const UNSET_SESSION: u32 = u32::MAX;

/// Fixed-capacity frametime recorder kept off the heap except for one lazily-allocated minute ring.
struct Recorder {
    session: u32,
    start: Option<Instant>,
    last_frame: Option<Instant>,
    last_publish: Option<Instant>,
    recent: [f32; RECENT_CAP],
    recent_head: usize,
    recent_len: usize,
    minute: Option<Box<[f32; MINUTE_CAP]>>,
    minute_head: usize,
    minute_len: usize,
    minute_ms: f64,
    presents: [Option<(Instant, u64)>; PRESENT_SAMPLES],
    presents_head: usize,
    presents_len: usize,
    presents_since: u32,
    hint_until: Option<Instant>,
}

impl Recorder {
    const fn new() -> Self {
        Self {
            session: UNSET_SESSION,
            start: None,
            last_frame: None,
            last_publish: None,
            recent: [0.0; RECENT_CAP],
            recent_head: 0,
            recent_len: 0,
            minute: None,
            minute_head: 0,
            minute_len: 0,
            minute_ms: 0.0,
            presents: [None; PRESENT_SAMPLES],
            presents_head: 0,
            presents_len: 0,
            presents_since: 0,
            hint_until: None,
        }
    }

    fn ensure_minute(&mut self) {
        if self.minute.is_none() {
            // Allocate directly on the heap via Vec to avoid placing 64 KiB on the stack in debug builds.
            let boxed: Box<[f32; MINUTE_CAP]> = vec![0.0f32; MINUTE_CAP]
                .into_boxed_slice()
                .try_into()
                .expect("exact minute ring length");
            self.minute = Some(boxed);
        }
    }

    fn ensure_session(&mut self, session: u32, now: Instant) {
        self.ensure_minute();
        if self.session == session {
            return;
        }
        self.session = session;
        self.start = Some(now);
        self.last_frame = None;
        self.last_publish = None;
        self.recent_head = 0;
        self.recent_len = 0;
        self.minute_head = 0;
        self.minute_len = 0;
        self.minute_ms = 0.0;
        self.presents_head = 0;
        self.presents_len = 0;
    }

    fn reset_off(&mut self) {
        self.session = UNSET_SESSION;
        self.start = None;
        self.last_frame = None;
        self.last_publish = None;
        self.recent_head = 0;
        self.recent_len = 0;
        self.minute_head = 0;
        self.minute_len = 0;
        self.minute_ms = 0.0;
        self.presents_head = 0;
        self.presents_len = 0;
        self.hint_until = None;
    }

    #[inline]
    fn push_recent(&mut self, ms: f32) {
        if self.recent_len == RECENT_CAP {
            self.recent_head = (self.recent_head + 1) & (RECENT_CAP - 1);
            self.recent_len -= 1;
        }
        let tail = (self.recent_head + self.recent_len) & (RECENT_CAP - 1);
        self.recent[tail] = ms;
        self.recent_len += 1;
    }

    #[inline]
    fn push_minute(&mut self, ms: f32) {
        let Some(buf) = self.minute.as_mut() else {
            return;
        };
        if self.minute_len == MINUTE_CAP {
            self.minute_ms = (self.minute_ms - f64::from(buf[self.minute_head])).max(0.0);
            self.minute_head = (self.minute_head + 1) & (MINUTE_CAP - 1);
            self.minute_len -= 1;
        }
        let tail = (self.minute_head + self.minute_len) & (MINUTE_CAP - 1);
        buf[tail] = ms;
        self.minute_len += 1;
        self.minute_ms += f64::from(ms);
        while self.minute_len > 1 {
            let oldest = f64::from(buf[self.minute_head]);
            if self.minute_ms - oldest >= LOWS_OVER_MS {
                self.minute_ms = (self.minute_ms - oldest).max(0.0);
                self.minute_head = (self.minute_head + 1) & (MINUTE_CAP - 1);
                self.minute_len -= 1;
            } else {
                break;
            }
        }
    }

    /// `switched`: frame generation's count of its own changes; the rate begins anew at each.
    fn push_present(&mut self, now: Instant, count: u64, switched: u32) {
        if std::mem::replace(&mut self.presents_since, switched) != switched {
            (self.presents_head, self.presents_len) = (0, 0);
        }
        if self.presents_len == PRESENT_SAMPLES {
            self.presents_head = (self.presents_head + 1) % PRESENT_SAMPLES;
            self.presents_len -= 1;
        }
        let tail = (self.presents_head + self.presents_len) % PRESENT_SAMPLES;
        self.presents[tail] = Some((now, count));
        self.presents_len += 1;
    }

    fn present_fps(&self) -> Option<f32> {
        if self.presents_len < 2 {
            return None;
        }
        let front = self.presents[self.presents_head]?;
        let back_idx = (self.presents_head + self.presents_len - 1) % PRESENT_SAMPLES;
        let back = self.presents[back_idx]?;
        if back.0 <= front.0 {
            return None;
        }
        let secs = back.0.duration_since(front.0).as_secs_f64();
        (secs > 0.0).then(|| (back.1.saturating_sub(front.1) as f64 / secs) as f32)
    }

    fn copy_minute_into(&self, out: &mut Vec<f32>) {
        out.clear();
        let Some(buf) = self.minute.as_ref() else {
            return;
        };
        if self.minute_len == 0 {
            return;
        }
        let first = (MINUTE_CAP - self.minute_head).min(self.minute_len);
        out.extend_from_slice(&buf[self.minute_head..self.minute_head + first]);
        let rem = self.minute_len - first;
        if rem > 0 {
            out.extend_from_slice(&buf[..rem]);
        }
    }

    fn snapshot_input(&self, size: Size, session: u32, force_repaint: bool) -> HudInput {
        let mut bars = [0.0f32; BARS_LEN];
        let bar_count = self.recent_len.min(BARS_LEN);
        if bar_count > 0 {
            let start = (self.recent_head + self.recent_len - bar_count) & (RECENT_CAP - 1);
            for (i, dst) in bars.iter_mut().take(bar_count).enumerate() {
                *dst = self.recent[(start + i) & (RECENT_CAP - 1)];
            }
        }
        let (mut n, mut sum) = (0u32, 0.0f32);
        for i in 0..self.recent_len {
            if sum >= RATE_OVER_MS {
                break;
            }
            let idx = (self.recent_head + self.recent_len - 1 - i) & (RECENT_CAP - 1);
            n += 1;
            sum += self.recent[idx];
        }
        let (fps, frame_ms) = if n > 0 && (sum >= MIN_RATE_MS || self.recent_len == RECENT_CAP) && sum > 0.0 {
            (n as f32 * 1000.0 / sum, sum / n as f32)
        } else {
            (0.0, 0.0)
        };
        HudInput {
            seq: 0,
            size,
            session,
            fps,
            frame_ms,
            present_fps: self.present_fps(),
            bars,
            bar_count: bar_count as u16,
            hint_until: self.hint_until,
            force_repaint,
        }
    }
}

/// Fixed-size handoff copied from the present thread into INPUT at 4 Hz with zero heap allocations.
#[derive(Clone, Copy)]
struct HudInput {
    seq: u64,
    size: Size,
    session: u32,
    fps: f32,
    frame_ms: f32,
    present_fps: Option<f32>,
    bars: [f32; BARS_LEN],
    bar_count: u16,
    hint_until: Option<Instant>,
    force_repaint: bool,
}

impl HudInput {
    const fn empty() -> Self {
        Self::off(UNSET_SESSION, false)
    }

    const fn off(session: u32, force_repaint: bool) -> Self {
        Self {
            seq: 0,
            size: Size::Off,
            session,
            fps: 0.0,
            frame_ms: 0.0,
            present_fps: None,
            bars: [0.0; BARS_LEN],
            bar_count: 0,
            hint_until: None,
            force_repaint,
        }
    }
}

static RECORDER: Mutex<Recorder> = Mutex::new(Recorder::new());
static INPUT: Mutex<HudInput> = Mutex::new(HudInput::empty());
static WAKE: Condvar = Condvar::new();
static PAINT_THREAD: AtomicBool = AtomicBool::new(false);

fn ensure_paint_thread() -> std::io::Result<()> {
    if !PAINT_THREAD.load(Ordering::Acquire)
        && PAINT_THREAD
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    {
        if let Err(err) = std::thread::Builder::new()
            .name("vesuvite-overlay-hud".into())
            .spawn(paint_loop)
        {
            PAINT_THREAD.store(false, Ordering::Release);
            tracing::error!(%err, "Failed to spawn overlay HUD paint thread");
            return Err(err);
        }
    }
    Ok(())
}

fn push_input(mut next: HudInput) {
    let mut slot = INPUT.lock().unwrap_or_else(|e| e.into_inner());
    next.seq = slot.seq.wrapping_add(1);
    next.force_repaint = next.force_repaint || slot.force_repaint;
    *slot = next;
    WAKE.notify_one();
}

/// Synchronizes the F9-independent recording badge with recorder start or stop.
pub fn notify_recording_change() -> std::io::Result<()> {
    let rec = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    let t = perf::toggles();
    let size = Size::of(t);
    let session = perf::session(t);
    let capture_id = vesuvite_perf_format::recorder::session_id();
    if capture_id == 0 {
        super::withdraw(Layer::Badge);
        if PAINT_THREAD.load(Ordering::Acquire) {
            let input = match size {
                Size::Off => HudInput::off(session, true),
                Size::Small | Size::Medium => rec.snapshot_input(size, session, true),
            };
            push_input(input);
        }
        return Ok(());
    }
    ensure_paint_thread()?;
    let input = match size {
        Size::Off => HudInput::off(session, true),
        Size::Small | Size::Medium => rec.snapshot_input(size, session, true),
    };
    push_input(input);
    Ok(())
}

/// Per-frame present hook: returns after one atomic load when Off, otherwise records frametimes with zero allocations.
pub(crate) fn frame() {
    let t = perf::toggles();
    if Size::of(t) == Size::Off {
        return;
    }
    let mut rec = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    let t = perf::toggles();
    let size = Size::of(t);
    if size == Size::Off {
        return;
    }
    let now = Instant::now();
    let session = perf::session(t);
    rec.ensure_session(session, now);
    if let Err(err) = ensure_paint_thread() {
        tracing::warn!(%err, "Overlay HUD paint thread unavailable on frame");
    }
    if let Some(last) = rec.last_frame.replace(now) {
        let ms = now.duration_since(last).as_secs_f32() * 1000.0;
        if ms.is_finite() && ms > 0.0 {
            rec.push_recent(ms);
            let elapsed_ms = rec.start.map_or(0.0, |s| now.duration_since(s).as_secs_f64() * 1000.0);
            if elapsed_ms >= WARM_MS {
                rec.push_minute(ms);
            }
        }
    }
    let repaint = super::take_repaint(Layer::Hud);
    let due = rec.last_publish.is_none_or(|at| now.duration_since(at) >= REFRESH);
    if !due && !repaint {
        return;
    }
    if due {
        rec.last_publish = Some(now);
        rec.push_present(now, perf::presents_count(), crate::dlssfg::switched());
    }
    let input = rec.snapshot_input(size, session, repaint);
    push_input(input);
}

/// Handles F9 / F10 HUD mode changes under the recorder lock to prevent stale publishes after Off.
pub(crate) fn sized(size: Size) {
    let mut rec = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    let t = perf::toggles();
    let current = Size::of(t);
    let session = perf::session(t);
    if size == Size::Off || current == Size::Off {
        rec.reset_off();
        super::withdraw(Layer::Hud);
        super::withdraw(Layer::Hint);
        let recording = vesuvite_perf_format::recorder::session_id() != 0;
        if !recording {
            super::withdraw(Layer::Badge);
        } else if let Err(err) = ensure_paint_thread() {
            tracing::warn!(%err, "Overlay HUD paint thread unavailable while recording");
        }
        if PAINT_THREAD.load(Ordering::Acquire) {
            push_input(HudInput::off(session, false));
        }
        return;
    }
    let now = Instant::now();
    rec.ensure_session(session, now);
    if let Err(err) = ensure_paint_thread() {
        tracing::warn!(%err, "Overlay HUD paint thread unavailable on size change");
    }
    let input = rec.snapshot_input(current, session, true);
    push_input(input);
}

/// Arms the 6-second transient hotkey hint bar whenever the HUD is visible (D6).
pub(crate) fn hint_now() {
    let mut rec = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    let t = perf::toggles();
    let current = Size::of(t);
    if current == Size::Off {
        rec.hint_until = None;
        super::withdraw(Layer::Hint);
        return;
    }
    let now = Instant::now();
    let session = perf::session(t);
    rec.ensure_session(session, now);
    rec.hint_until = Some(now + HINT_DURATION);
    if let Err(err) = ensure_paint_thread() {
        tracing::warn!(%err, "Overlay HUD paint thread unavailable for hotkey hint");
    }
    let input = rec.snapshot_input(current, session, false);
    push_input(input);
}

/// Integration-test hook exercised by tests/overlay_alloc.rs to verify zero allocations per recorded frame.
#[doc(hidden)]
pub fn record_frame(dt_ms: f32) {
    let mut rec = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    rec.push_recent(dt_ms);
    if rec.minute.is_some() {
        rec.push_minute(dt_ms);
    }
}

/// Quantized panel appearance settings captured alongside output key to detect live F10 tweaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PanelLookKey {
    sides: (bool, bool),
    opacity_pct: u8,
    scale_pct: u8,
    small_detail: bool,
}

impl PanelLookKey {
    fn current() -> Self {
        Self {
            sides: panels::sides(),
            opacity_pct: (panels::opacity() * 100.0).round().clamp(0.0, 100.0) as u8,
            scale_pct: (panels::scale() * 100.0).round().clamp(0.0, 255.0) as u8,
            small_detail: panels::shows(panels::Part::SmallDetail),
        }
    }
}

/// Rounded deduplication key for Layer::Hud so visually identical snapshots skip repainting (I6).
#[derive(Debug, Clone, PartialEq, Eq)]
struct HudKey {
    size: Size,
    output: OutputKey,
    look: PanelLookKey,
    lang: &'static str,
    labels: HudLabels,
    fps_int: u32,
    frame_ms_10: u32,
    screen_fps_int: Option<u32>,
    fg_times: u32,
    vram_used_10gb: u32,
    recording_active: bool,
    bar_count: u16,
    bars_q: [u16; BARS_LEN],
    lows_10: Option<[u32; 3]>,
    gpu_busy_int: Option<u16>,
    gpu_10: [Option<u32>; 2],
    limit: Option<Limit>,
    cpu_10: Option<[u32; 2]>,
    vram_target_10gb: u32,
    vram_budget_10gb: u32,
    vram_over_flags: u8,
    pools_mb: [u32; 5],
    commit_10gb: u32,
    pipelines_ready: u64,
    compiling: (u32, u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BadgeKey {
    session_id: u64,
    elapsed_sec: u64,
    output: OutputKey,
    look: PanelLookKey,
    lang: &'static str,
    placement: (i32, i32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HintKey {
    size: Size,
    output: OutputKey,
    opacity_pct: u8,
    scale_pct: u8,
    lang: &'static str,
}

fn round_tenths(v: f32) -> u32 {
    if v.is_finite() && v > 0.0 {
        (v * 10.0).round() as u32
    } else {
        0
    }
}

fn bytes_to_10gb(bytes: u64) -> u32 {
    ((bytes as f64 / f64::from(1u32 << 30)) * 10.0).round().max(0.0) as u32
}

fn is_hitch(ms: f32, median_ms: f32) -> bool {
    median_ms > 0.0 && ms > 1.5 * median_ms
}

fn quantize_bars(bars: &[f32; BARS_LEN], bar_count: u16, median_ms: f32) -> [u16; BARS_LEN] {
    let n = usize::from(bar_count).min(BARS_LEN);
    let longest = bars[..n].iter().copied().fold(0.0f32, f32::max);
    let top = longest.max(1000.0 / 30.0);
    let mut out = [0u16; BARS_LEN];
    for i in 0..n {
        let ms = bars[i];
        let h = ((ms / top) * 255.0).round().clamp(0.0, 255.0) as u16;
        let hitch = u16::from(is_hitch(ms, median_ms)) << 8;
        out[i] = h | hitch;
    }
    out
}

impl HudKey {
    fn from_snapshot(
        size: Size,
        s: &HudSnapshot,
        labels: &HudLabels,
        output: OutputKey,
        look: PanelLookKey,
        lang: &'static str,
    ) -> Self {
        let detailed = size == Size::Medium;
        let gpu = GpuTime::of(s.frame_ms, s.gpu_busy_pct, s.gpu_measured_ms);
        Self {
            size,
            output,
            look,
            lang,
            labels: if detailed { labels.clone() } else { HudLabels::default() },
            fps_int: if s.fps.is_finite() && s.fps > 0.0 { s.fps.round() as u32 } else { 0 },
            frame_ms_10: round_tenths(s.frame_ms),
            screen_fps_int: s.screen_fps.map(|v| if v.is_finite() && v > 0.0 { v.round() as u32 } else { 0 }),
            fg_times: s.fg_times,
            vram_used_10gb: bytes_to_10gb(s.vram_used),
            recording_active: s.recording_ms.is_some(),
            bar_count: if detailed { s.bar_count } else { 0 },
            bars_q: if detailed { quantize_bars(&s.bars, s.bar_count, s.median_ms) } else { [0; BARS_LEN] },
            lows_10: if detailed { s.lows.map(|l| l.map(round_tenths)) } else { None },
            gpu_busy_int: if detailed { s.gpu_busy_pct.map(|v| v.round().clamp(0.0, 100.0) as u16) } else { None },
            gpu_10: if detailed { [gpu.active_ms, gpu.waiting_ms].map(|v| v.map(round_tenths)) } else { [None; 2] },
            limit: if detailed { frame_split::limit(s.gpu_busy_pct) } else { None },
            cpu_10: if detailed { s.cpu.map(|c| [c.record_ms, c.submit_ms].map(round_tenths)) } else { None },
            vram_target_10gb: if detailed { bytes_to_10gb(s.vram_target) } else { 0 },
            vram_budget_10gb: if detailed { bytes_to_10gb(s.vram_budget) } else { 0 },
            vram_over_flags: if detailed {
                u8::from(s.vram_used > s.vram_target) | (u8::from(s.vram_used > s.vram_budget) << 1)
            } else {
                0
            },
            pools_mb: if detailed { s.pools.map(|b| (b >> 20).min(u64::from(u32::MAX)) as u32) } else { [0; 5] },
            commit_10gb: if detailed { bytes_to_10gb(s.commit_bytes) } else { 0 },
            pipelines_ready: if detailed { s.pipelines_ready } else { 0 },
            compiling: if detailed { s.compiling } else { (0, 0) },
        }
    }
}

fn median_of(bars: &[f32; BARS_LEN], bar_count: u16) -> f32 {
    let n = usize::from(bar_count).min(BARS_LEN);
    if n == 0 {
        return 0.0;
    }
    let mut sorted = [0.0f32; BARS_LEN];
    sorted[..n].copy_from_slice(&bars[..n]);
    sorted[..n].sort_by(f32::total_cmp);
    sorted[n / 2]
}

/// Card bytes by pool grouped for the panel; the heaps' free space and what `vram_used` holds beyond the pools and it go to Other.
fn grouped_pools(card_of: impl Fn(crate::hostmem::Pool) -> u64, heaps_free: u64, vram_used: u64) -> [u64; 5] {
    let mut pools = [0u64; 5];
    let mut named = heaps_free;
    for &pool in &POOLS {
        let bytes = card_of(pool);
        let slot = group_of(pool) as usize;
        pools[slot] = pools[slot].saturating_add(bytes);
        named = named.saturating_add(bytes);
    }
    let other = PoolGroup::Other as usize;
    pools[other] = pools[other].saturating_add(heaps_free).saturating_add(vram_used.saturating_sub(named));
    pools
}

fn pools_from_account(account: &crate::hostmem::Account, vram_used: u64) -> [u64; 5] {
    grouped_pools(|p| account.pools[p as usize][Place::Card as usize], account.free[Place::Card as usize], vram_used)
}

/// The backend's own device-memory pools, whole heaps included, so no heap free space is added beside them.
fn pools_from_backend(stats: &vesuvite_gpu_abi::VkMemoryStats, vram_used: u64) -> [u64; 5] {
    grouped_pools(|p| stats.pool_card[p.to_abi() as usize], 0, vram_used)
}

fn build_snapshot(input: &HudInput, minute_scratch: &[f32], look: PanelLookKey, recording_ms: Option<u64>) -> HudSnapshot {
    let (each, _, _) = perf::generation();
    let fg_times = if each > 1 { each } else { 0 };
    let screen_fps = if each > 1 { input.present_fps } else { None };
    let (vram_used, vram_target, vram_budget) =
        if let Some(g) = crate::host::host().and_then(|h| h.video_memory_groups()) {
            let budget = g[0][0];
            let used = g[0][1];
            let target = crate::cardmem::figures().map_or(budget, |f| f.target());
            (used, target, budget)
        } else {
            (0, 0, 0)
        };
    let pools = match crate::backend::backend().and_then(|b| b.memory_stats()) {
        Some(stats) => pools_from_backend(&stats, vram_used),
        None => pools_from_account(&crate::hostmem::now(), vram_used),
    };
    let commit_bytes = crate::host::private_bytes();
    let [made, loaded, making, waiting] = crate::pipeline::host_counts();
    let pipelines_ready = made.saturating_add(loaded);
    let compiling = if waiting > 0 {
        let queued = waiting.saturating_sub(making);
        (making.min(u64::from(u32::MAX)) as u32, queued.min(u64::from(u32::MAX)) as u32)
    } else {
        (0, 0)
    };
    let lows = perf::frame_lows(minute_scratch.iter().copied());
    HudSnapshot {
        fps: input.fps,
        frame_ms: input.frame_ms,
        screen_fps,
        fg_times,
        bars: input.bars,
        bar_count: input.bar_count,
        median_ms: median_of(&input.bars, input.bar_count),
        lows,
        gpu_busy_pct: perf::busy_pct(),
        gpu_measured_ms: perf::measured_ms(),
        cpu: frame_split::cpu_time(),
        vram_used,
        vram_target,
        vram_budget,
        pools,
        commit_bytes,
        pipelines_ready,
        compiling,
        recording_ms,
        small_detail: look.small_detail,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitAction {
    WaitIndefinitely,
    WaitFor(Duration),
    RunNow,
}

fn next_capture_second_deadline(sample_at: Instant, elapsed_ns: u64) -> Instant {
    let rem_ns = NS_PER_SEC - (elapsed_ns % NS_PER_SEC);
    sample_at + Duration::from_nanos(rem_ns)
}

fn next_wait_deadline(
    size: Size,
    wait_start: Instant,
    hint_until: Option<Instant>,
    capture_deadline: Option<Instant>,
) -> Option<Instant> {
    match size {
        Size::Off => capture_deadline,
        Size::Small | Size::Medium => {
            let mut dl = wait_start + REFRESH;
            if let Some(hint_dl) = hint_until {
                dl = dl.min(hint_dl);
            }
            if let Some(cap_dl) = capture_deadline {
                dl = dl.min(cap_dl);
            }
            Some(dl)
        }
    }
}

fn wait_action(deadline: Option<Instant>, now: Instant) -> WaitAction {
    match deadline {
        None => WaitAction::WaitIndefinitely,
        Some(dl) => match dl.checked_duration_since(now) {
            Some(rem) if !rem.is_zero() => WaitAction::WaitFor(rem),
            _ => WaitAction::RunNow,
        },
    }
}

fn rects_overlap(a: IRect, b: IRect) -> bool {
    !a.is_empty()
        && !b.is_empty()
        && a.x < b.right()
        && b.x < a.right()
        && a.y < b.bottom()
        && b.y < a.bottom()
}

fn fits_in_output(r: IRect, out: OutputKey) -> bool {
    r.x >= 0
        && r.y >= 0
        && r.right() <= out.width as i32
        && r.bottom() <= out.height as i32
}

fn resolve_badge_at(default_badge: IRect, hud_rect: Option<IRect>, out: OutputKey) -> (i32, i32) {
    let Some(hud) = hud_rect else {
        return (default_badge.x, default_badge.y);
    };
    if !rects_overlap(default_badge, hud) {
        return (default_badge.x, default_badge.y);
    }
    let below = IRect::new(
        default_badge.x,
        hud.bottom().saturating_add(BADGE_HUD_GAP_PX),
        default_badge.w,
        default_badge.h,
    );
    if fits_in_output(below, out) && !rects_overlap(below, hud) {
        return (below.x, below.y);
    }
    let max_x = (out.width as i32).saturating_sub(default_badge.w as i32).max(0);
    let max_y = (out.height as i32).saturating_sub(default_badge.h as i32).max(0);
    let right_x = default_badge.x.clamp(0, max_x);
    let left_x = (out.width as i32).saturating_sub(default_badge.right()).clamp(0, max_x);
    let top_y = default_badge.y.clamp(0, max_y);
    let bottom_y = (out.height as i32)
        .saturating_sub(default_badge.h as i32)
        .saturating_sub(top_y)
        .clamp(0, max_y);
    for (x, y) in [(left_x, top_y), (left_x, bottom_y), (right_x, bottom_y)] {
        let cand = IRect::new(x, y, default_badge.w, default_badge.h);
        if fits_in_output(cand, out) && !rects_overlap(cand, hud) {
            return (cand.x, cand.y);
        }
    }
    (left_x, top_y)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PaintTarget {
    size: Size,
    session: u32,
    capture_id: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PublishOutcome {
    Published,
    Stale { live_capture_id: u64 },
}

struct PaintedBatch {
    target: PaintTarget,
    hud_next: Option<(HudKey, Arc<Frame>)>,
    want_badge: bool,
    badge_next: Option<(BadgeKey, Arc<Frame>)>,
    want_hint: bool,
    hint_next: Option<(HintKey, Arc<Frame>)>,
}

/// Per-layer FramePools and deduplication keys owned exclusively by the HUD paint thread.
struct HudPainter {
    hud_pool: FramePool,
    badge_pool: FramePool,
    hint_pool: FramePool,
    last_hud: Option<HudKey>,
    last_hud_rect: Option<IRect>,
    last_badge: Option<BadgeKey>,
    badge_default_rect: Option<(OutputKey, u8, IRect)>,
    last_hint: Option<HintKey>,
    badge_shown: bool,
    hint_shown: bool,
}

impl HudPainter {
    fn new() -> Self {
        Self {
            hud_pool: FramePool::new(),
            badge_pool: FramePool::new(),
            hint_pool: FramePool::new(),
            last_hud: None,
            last_hud_rect: None,
            last_badge: None,
            badge_default_rect: None,
            last_hint: None,
            badge_shown: false,
            hint_shown: false,
        }
    }

    fn clear_hud_and_hint_keys(&mut self) {
        self.last_hud = None;
        self.last_hud_rect = None;
        self.last_hint = None;
        self.hint_shown = false;
    }

    fn clear_keys(&mut self) {
        self.clear_hud_and_hint_keys();
        self.last_badge = None;
        self.badge_shown = false;
    }

    fn paint_hud_if_changed(
        &mut self,
        size: Size,
        snapshot: &HudSnapshot,
        labels: &HudLabels,
        out: OutputKey,
        look: PanelLookKey,
        lang: &'static str,
        force: bool,
    ) -> Option<(HudKey, Arc<Frame>)> {
        let key = HudKey::from_snapshot(size, snapshot, labels, out, look, lang);
        if !force && self.last_hud.as_ref() == Some(&key) {
            return None;
        }
        let frame = {
            let f = self.hud_pool.begin();
            match size {
                Size::Small => compact::paint(snapshot, labels, out, f),
                Size::Medium => detailed::paint(snapshot, labels, out, f),
                Size::Off => return None,
            }
            self.hud_pool.finish()
        };
        Some((key, frame))
    }

    fn paint_badge_if_changed(
        &mut self,
        capture_id: u64,
        snapshot: &HudSnapshot,
        labels: &HudLabels,
        out: OutputKey,
        look: PanelLookKey,
        lang: &'static str,
        hud_rect: Option<IRect>,
        force: bool,
    ) -> Option<(BadgeKey, Arc<Frame>)> {
        if capture_id == 0 {
            return None;
        }
        let rec_ms = snapshot.recording_ms?;
        let elapsed_sec = rec_ms / 1000;
        if !force
            && let Some((cached_out, cached_scale, default_rect)) = self.badge_default_rect
            && cached_out == out
            && cached_scale == look.scale_pct
        {
            let placement = resolve_badge_at(default_rect, hud_rect, out);
            let key = BadgeKey {
                session_id: capture_id,
                elapsed_sec,
                output: out,
                look,
                lang,
                placement,
            };
            if self.last_badge.as_ref() == Some(&key) {
                return None;
            }
        }
        let (placement, frame) = {
            let f = self.badge_pool.begin();
            badge::paint(snapshot, labels, out, f);
            let default_rect = f.rect();
            self.badge_default_rect = Some((out, look.scale_pct, default_rect));
            let placement = resolve_badge_at(default_rect, hud_rect, out);
            f.at = placement;
            (placement, self.badge_pool.finish())
        };
        let key = BadgeKey {
            session_id: capture_id,
            elapsed_sec,
            output: out,
            look,
            lang,
            placement,
        };
        if !force && self.last_badge.as_ref() == Some(&key) {
            return None;
        }
        Some((key, frame))
    }

    fn paint_hint_if_changed(
        &mut self,
        size: Size,
        snapshot: &HudSnapshot,
        labels: &HudLabels,
        out: OutputKey,
        look: PanelLookKey,
        lang: &'static str,
        force: bool,
    ) -> Option<(HintKey, Arc<Frame>)> {
        let key = HintKey {
            size,
            output: out,
            opacity_pct: look.opacity_pct,
            scale_pct: look.scale_pct,
            lang,
        };
        if !force && self.last_hint.as_ref() == Some(&key) {
            return None;
        }
        let frame = {
            let f = self.hint_pool.begin();
            hint::paint(snapshot, labels, out, f);
            self.hint_pool.finish()
        };
        Some((key, frame))
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_batch(
        &mut self,
        target: PaintTarget,
        snapshot: &HudSnapshot,
        labels: &HudLabels,
        out: OutputKey,
        look: PanelLookKey,
        lang: &'static str,
        hint_until: Option<Instant>,
        now: Instant,
        force: (bool, bool, bool),
    ) -> PaintedBatch {
        let (force_hud, force_badge, force_hint) = force;
        let want_badge = target.capture_id != 0 && snapshot.recording_ms.is_some();
        if target.size == Size::Off {
            let badge_next = want_badge
                .then(|| self.paint_badge_if_changed(target.capture_id, snapshot, labels, out, look, lang, None, force_badge))
                .flatten();
            return PaintedBatch {
                target,
                hud_next: None,
                want_badge,
                badge_next,
                want_hint: false,
                hint_next: None,
            };
        }
        let hud_next = self.paint_hud_if_changed(target.size, snapshot, labels, out, look, lang, force_hud);
        let active_hud_rect = hud_next.as_ref().map(|(_, frame)| frame.rect()).or(self.last_hud_rect);
        let badge_next = want_badge
            .then(|| {
                self.paint_badge_if_changed(
                    target.capture_id,
                    snapshot,
                    labels,
                    out,
                    look,
                    lang,
                    active_hud_rect,
                    force_badge,
                )
            })
            .flatten();
        let want_hint = hint_until.is_some_and(|dl| now < dl);
        let hint_next = want_hint
            .then(|| self.paint_hint_if_changed(target.size, snapshot, labels, out, look, lang, force_hint))
            .flatten();
        PaintedBatch { target, hud_next, want_badge, badge_next, want_hint, hint_next }
    }

    fn publish_batch(
        &mut self,
        batch: PaintedBatch,
        live: PaintTarget,
        rec: &mut Recorder,
        publish_now: Instant,
    ) -> PublishOutcome {
        if live != batch.target {
            self.clear_keys();
            return PublishOutcome::Stale { live_capture_id: live.capture_id };
        }

        if batch.target.size == Size::Off {
            self.clear_hud_and_hint_keys();
        } else if let Some((key, frame)) = batch.hud_next {
            let rect = frame.rect();
            super::present_surface(Layer::Hud, frame);
            self.last_hud = Some(key);
            self.last_hud_rect = Some(rect);
        }

        if batch.want_badge {
            if let Some((key, frame)) = batch.badge_next {
                super::present_surface(Layer::Badge, frame);
                self.last_badge = Some(key);
                self.badge_shown = true;
            }
        } else if self.badge_shown {
            super::withdraw(Layer::Badge);
            self.last_badge = None;
            self.badge_shown = false;
        } else {
            self.last_badge = None;
        }

        if batch.target.size != Size::Off {
            if batch.want_hint {
                if let Some((key, frame)) = batch.hint_next
                    && rec.hint_until.is_some_and(|dl| publish_now < dl)
                {
                    super::present_surface(Layer::Hint, frame);
                    self.last_hint = Some(key);
                    self.hint_shown = true;
                }
            } else if rec.hint_until.is_none_or(|dl| publish_now >= dl) {
                rec.hint_until = None;
                if self.hint_shown {
                    super::withdraw(Layer::Hint);
                    self.last_hint = None;
                    self.hint_shown = false;
                }
                // Clear the expired deadline in INPUT so the condvar stops waking for an expired hint.
                let mut guard = INPUT.lock().unwrap_or_else(|e| e.into_inner());
                if guard.hint_until.is_some_and(|dl| publish_now >= dl) {
                    guard.hint_until = None;
                }
            }
        }

        PublishOutcome::Published
    }
}

fn paint_loop() {
    let mut painter = HudPainter::new();
    let mut minute_scratch = Vec::with_capacity(MINUTE_CAP);
    let mut seen_seq = 0u64;
    let mut capture_deadline: Option<Instant> = None;
    loop {
        let input = {
            let wait_start = Instant::now();
            let mut guard = INPUT.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if guard.seq != seen_seq {
                    break;
                }
                let deadline = next_wait_deadline(guard.size, wait_start, guard.hint_until, capture_deadline);
                match wait_action(deadline, Instant::now()) {
                    WaitAction::WaitIndefinitely => {
                        guard = WAKE.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                    WaitAction::WaitFor(rem) => {
                        let (g, _) = WAKE.wait_timeout(guard, rem).unwrap_or_else(|e| e.into_inner());
                        guard = g;
                    }
                    WaitAction::RunNow => break,
                }
            }
            seen_seq = guard.seq;
            let mut copy = *guard;
            guard.force_repaint = false;
            if copy.size == Size::Off {
                copy.hint_until = None;
            }
            copy
        };

        let capture_id = vesuvite_perf_format::recorder::session_id();
        let live_t = perf::toggles();
        let live_size = Size::of(live_t);
        let live_session = perf::session(live_t);
        if input.size == Size::Off && capture_id == 0 {
            if painter.badge_shown {
                let _rec = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
                if vesuvite_perf_format::recorder::session_id() == 0 {
                    super::withdraw(Layer::Badge);
                }
            }
            painter.clear_keys();
            capture_deadline = None;
            continue;
        }
        if live_size != input.size || live_session != input.session {
            painter.clear_keys();
            capture_deadline = None;
            continue;
        }

        let recording_ms = if capture_id != 0 {
            match vesuvite_perf_format::recorder::elapsed_ns_for(capture_id) {
                Some(ns) => {
                    let sample_at = Instant::now();
                    capture_deadline = Some(next_capture_second_deadline(sample_at, ns));
                    Some(ns / 1_000_000)
                }
                None => {
                    painter.clear_keys();
                    capture_deadline = None;
                    continue;
                }
            }
        } else {
            capture_deadline = None;
            None
        };

        let force = if input.size == Size::Off {
            (false, super::take_repaint(Layer::Badge) || input.force_repaint, false)
        } else {
            (
                super::take_repaint(Layer::Hud) || input.force_repaint,
                super::take_repaint(Layer::Badge) || input.force_repaint,
                super::take_repaint(Layer::Hint) || input.force_repaint,
            )
        };

        let out = surface::output();
        let look = PanelLookKey::current();
        let lang = vesuvite_core::i18n::language();
        let (hint_until, current_labels, snapshot) = if input.size == Size::Off {
            (None, HudLabels::default(), HudSnapshot { recording_ms, ..Default::default() })
        } else {
            let hint_until = {
                let rec = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
                rec.copy_minute_into(&mut minute_scratch);
                rec.hint_until
            };
            let current_labels = labels();
            let snapshot = build_snapshot(&input, &minute_scratch, look, recording_ms);
            (hint_until, current_labels, snapshot)
        };

        let target = PaintTarget { size: input.size, session: input.session, capture_id };
        let batch = painter.paint_batch(
            target,
            &snapshot,
            &current_labels,
            out,
            look,
            lang,
            hint_until,
            Instant::now(),
            force,
        );

        let mut rec = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
        let live_t = perf::toggles();
        let live = PaintTarget {
            size: Size::of(live_t),
            session: perf::session(live_t),
            capture_id: vesuvite_perf_format::recorder::session_id(),
        };
        if let PublishOutcome::Stale { live_capture_id } =
            painter.publish_batch(batch, live, &mut rec, Instant::now())
        {
            capture_deadline = if live_capture_id != 0 && live.size == input.size && live.session == input.session {
                Some(Instant::now())
            } else {
                None
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU64;

    use super::*;
    use crate::hostmem::Pool;

    fn recorder_with(frames: usize) -> Recorder {
        let mut r = Recorder::new();
        r.ensure_minute();
        for _ in 0..frames {
            r.push_minute(10.0);
        }
        r
    }

    #[test]
    fn low_needs_enough_frames() {
        let mut scratch = Vec::new();
        for n in [0usize, 1, 99] {
            recorder_with(n).copy_minute_into(&mut scratch);
            assert_eq!(perf::frame_lows(scratch.iter().copied()), None);
        }
        recorder_with(100).copy_minute_into(&mut scratch);
        assert!(perf::frame_lows(scratch.iter().copied()).is_some());

        let mut r = recorder_with(200);
        r.minute.as_mut().expect("minute ring")[0] = 90.0;
        r.copy_minute_into(&mut scratch);
        let lows = perf::frame_lows(scratch.iter().copied()).expect("200 frames produce lows");
        assert_eq!(1000.0 / lows[0], 20.0);
        assert_eq!(lows[1], 90.0);
        assert_eq!(lows[2], 90.0);
    }

    #[test]
    fn identical_snapshot_yields_no_new_generation() {
        let mut painter = HudPainter::new();
        let out = OutputKey::default();
        let look = PanelLookKey { sides: (false, false), opacity_pct: 80, scale_pct: 100, small_detail: true };
        let labels = HudLabels { profile: "Series X".into(), upscaler: "DLSS".into() };
        let mut snap = HudSnapshot {
            fps: 94.0,
            frame_ms: 10.6,
            vram_used: 8_900_000_000,
            vram_target: 10_000_000_000,
            vram_budget: 12_000_000_000,
            bar_count: 2,
            median_ms: 10.0,
            recording_ms: Some(12_400),
            ..Default::default()
        };
        snap.bars[0] = 10.0;
        snap.bars[1] = 16.0;

        let (k1, f1) = painter
            .paint_hud_if_changed(Size::Medium, &snap, &labels, out, look, "en", false)
            .expect("initial paint");
        painter.last_hud = Some(k1);
        let g1 = f1.generation;

        // Sub-display-precision jitter rounds to the same key and must not repaint or bump generation.
        let mut jittered = snap.clone();
        jittered.fps = 94.04;
        jittered.frame_ms = 10.61;
        assert!(painter.paint_hud_if_changed(Size::Medium, &jittered, &labels, out, look, "en", false).is_none());

        // Visible change repaints and advances generation.
        let mut changed = snap.clone();
        changed.fps = 95.0;
        let (k2, f2) = painter
            .paint_hud_if_changed(Size::Medium, &changed, &labels, out, look, "en", false)
            .expect("changed snapshot repaints");
        painter.last_hud = Some(k2);
        assert!(f2.generation > g1);

        // Badge dedupes within the same elapsed second and repaints on the next second.
        let (bk1, bf1) = painter
            .paint_badge_if_changed(1, &snap, &labels, out, look, "en", None, false)
            .expect("initial badge paint");
        painter.last_badge = Some(bk1);
        let mut same_sec = snap.clone();
        same_sec.recording_ms = Some(12_900);
        assert!(painter.paint_badge_if_changed(1, &same_sec, &labels, out, look, "en", None, false).is_none());
        let mut next_sec = snap.clone();
        next_sec.recording_ms = Some(13_000);
        let (_, bf2) = painter
            .paint_badge_if_changed(1, &next_sec, &labels, out, look, "en", None, false)
            .expect("next second repaints badge");
        assert!(bf2.generation > bf1.generation);

        // Hint dedupes while mode/output/look stay unchanged.
        let (hk1, _) = painter
            .paint_hint_if_changed(Size::Small, &snap, &labels, out, look, "en", false)
            .expect("initial hint paint");
        painter.last_hint = Some(hk1);
        assert!(painter.paint_hint_if_changed(Size::Small, &snap, &labels, out, look, "en", false).is_none());
        assert!(painter.paint_hint_if_changed(Size::Medium, &snap, &labels, out, look, "en", false).is_some());
    }

    #[test]
    fn hitch_threshold_marks_frames_above_one_point_five_median() {
        assert!(!is_hitch(15.0, 10.0));
        assert!(is_hitch(15.1, 10.0));
        assert!(!is_hitch(10.0, 0.0));
        let mut bars = [0.0f32; BARS_LEN];
        bars[0] = 10.0;
        bars[1] = 15.0;
        bars[2] = 15.1;
        let q = quantize_bars(&bars, 3, 10.0);
        assert_eq!(q[0] >> 8, 0);
        assert_eq!(q[1] >> 8, 0);
        assert_eq!(q[2] >> 8, 1);
    }

    #[test]
    fn pool_group_mapping_is_exhaustive_and_routes_heaps_free_and_unnamed_to_other() {
        for &pool in &POOLS {
            let expected = match pool {
                Pool::Streamed => PoolGroup::Streamed,
                Pool::Textures | Pool::Copies | Pool::FedHeap | Pool::AliasPool | Pool::Sharpen => PoolGroup::Textures,
                Pool::Geometry => PoolGroup::Geometry,
                Pool::RayTracing => PoolGroup::RayTracing,
                Pool::Bind | Pool::FrameGen | Pool::Upload | Pool::ReadBack | Pool::Diagnostics => PoolGroup::Other,
            };
            assert_eq!(group_of(pool), expected);
        }

        let mut pools = [[0u64; 2]; 13];
        pools[Pool::Streamed as usize][Place::Card as usize] = 100;
        pools[Pool::Textures as usize][Place::Card as usize] = 200;
        pools[Pool::Copies as usize][Place::Card as usize] = 50;
        pools[Pool::Geometry as usize][Place::Card as usize] = 300;
        pools[Pool::RayTracing as usize][Place::Card as usize] = 400;
        pools[Pool::Diagnostics as usize][Place::Card as usize] = 60;
        let account = crate::hostmem::Account { pools, free: [70, 0], streamed_free: 0 };
        // Named total is 1180; vram_used 1500 leaves 320 unnamed, both added to Other with Diagnostics (60).
        let grouped = pools_from_account(&account, 1500);
        assert_eq!(grouped[PoolGroup::Streamed as usize], 100);
        assert_eq!(grouped[PoolGroup::Textures as usize], 250);
        assert_eq!(grouped[PoolGroup::Geometry as usize], 300);
        assert_eq!(grouped[PoolGroup::RayTracing as usize], 400);
        assert_eq!(grouped[PoolGroup::Other as usize], 60 + 70 + 320);
    }

    #[test]
    fn backend_pools_count_ray_tracing_once_and_add_no_heap_free_space() {
        use vesuvite_gpu_abi::MemoryPool as M;
        let mut stats = vesuvite_gpu_abi::VkMemoryStats::default();
        stats.pool_card[M::Streamed as usize] = 100;
        stats.pool_card[M::Textures as usize] = 200;
        stats.pool_card[M::AliasPool as usize] = 30;
        stats.pool_card[M::RayTracing as usize] = 400;
        stats.pool_card[M::Upload as usize] = 10;
        stats.pool_pc[M::RayTracing as usize] = 999;
        let grouped = pools_from_backend(&stats, 1000);
        assert_eq!(grouped[PoolGroup::Streamed as usize], 100);
        assert_eq!(grouped[PoolGroup::Textures as usize], 230);
        assert_eq!(grouped[PoolGroup::RayTracing as usize], 400);
        assert_eq!(grouped[PoolGroup::Other as usize], 10 + (1000 - 740));
        assert_eq!(grouped.iter().sum::<u64>(), 1000, "the groups add up to the card's use, nothing twice");
    }

    #[test]
    fn recent_ring_keeps_newest_120_bars_in_oldest_first_order() {
        let mut r = Recorder::new();
        for i in 1..=150 {
            r.push_recent(i as f32);
        }
        let input = r.snapshot_input(Size::Medium, 0, false);
        assert_eq!(input.bar_count, BARS_LEN as u16);
        assert_eq!(input.bars[0], 31.0);
        assert_eq!(input.bars[BARS_LEN - 1], 150.0);
    }

    #[test]
    fn the_rate_of_presents_begins_anew_when_frame_generation_goes_on_or_off() {
        let mut r = Recorder::new();
        let t0 = Instant::now();
        let at = |i: u64| t0 + Duration::from_millis(i * 250);
        (0..4u64).for_each(|i| r.push_present(at(i), i * 15, 0));
        assert!((r.present_fps().expect("a rate") - 60.0).abs() < 0.1);
        r.push_present(at(4), 75, 2);
        assert_eq!(r.present_fps(), None, "off and on again between two samples");
        r.push_present(at(5), 105, 2);
        assert!((r.present_fps().expect("a rate") - 120.0).abs() < 0.1);
    }

    #[test]
    fn present_ring_wraps_and_computes_swapchain_rate() {
        let mut r = Recorder::new();
        let t0 = Instant::now();
        for i in 0..8u64 {
            r.push_present(t0 + Duration::from_millis(i * 250), i * 30, 0);
        }
        // Five samples cover 1.0 s (120 presents / 1.0 s = 120.0 fps).
        let rate = r.present_fps().expect("swapchain rate");
        assert!((rate - 120.0).abs() < 0.01, "expected ~120 fps, got {rate}");
    }

    #[test]
    fn record_frame_pushes_into_fixed_ring_without_panicking() {
        for _ in 0..1000 {
            record_frame(16.6);
        }
    }

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("vesuvite-hud-{tag}-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&path).expect("create test temp dir");
            Self { path }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    struct HudTestGuard {
        prev_size: Size,
        prev_corner: &'static str,
        prev_scale: u32,
        prev_opacity: u32,
        prev_small_detail: &'static str,
    }

    impl HudTestGuard {
        fn new() -> Self {
            let prev_corner = match panels::sides() {
                (false, false) => "top-left",
                (true, false) => "top-right",
                (false, true) => "bottom-left",
                (true, true) => "bottom-right",
            };
            Self {
                prev_size: perf::size(),
                prev_corner,
                prev_scale: (panels::scale() * 100.0).round() as u32,
                prev_opacity: (panels::opacity() * 100.0).round() as u32,
                prev_small_detail: if panels::shows(panels::Part::SmallDetail) { "1" } else { "0" },
            }
        }
    }

    impl Drop for HudTestGuard {
        fn drop(&mut self) {
            let active = vesuvite_perf_format::recorder::session_id();
            if active != 0
                && let Some(drain) = vesuvite_perf_format::recorder::begin_drain_for(active)
            {
                let _ = drain.finish("test-cleanup");
            }
            perf::set_size(Size::Off);
            let _ = notify_recording_change();
            panels::set("panel_corner", self.prev_corner);
            panels::set("panel_scale", &self.prev_scale.to_string());
            panels::set("panel_opacity", &self.prev_opacity.to_string());
            panels::set("panel_small_detail", self.prev_small_detail);
            for layer in [Layer::Hud, Layer::Badge, Layer::Hint, Layer::Menu, Layer::Top] {
                super::super::withdraw(layer);
            }
            perf::set_size(self.prev_size);
        }
    }

    fn layer_shown(layer: Layer) -> bool {
        super::super::SLOTS[layer as usize].shown.load(Ordering::Acquire)
    }

    fn layer_frame(layer: Layer) -> Option<Arc<Frame>> {
        let guard = super::super::SLOTS[layer as usize].panel.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some((_, super::super::Content::Surface(frame))) => Some(Arc::clone(frame)),
            _ => None,
        }
    }

    fn seed_unrelated_layers() -> (u64, u64) {
        let menu = Arc::new(Frame { output: OutputKey::default(), at: (20, 20), surface: super::super::ui::surface::Surface::new(8, 8), generation: 901 });
        let top = Arc::new(Frame { output: OutputKey::default(), at: (100, 10), surface: super::super::ui::surface::Surface::new(8, 8), generation: 902 });
        super::super::present_surface(Layer::Menu, menu);
        super::super::present_surface(Layer::Top, top);
        (901, 902)
    }

    fn assert_unrelated_layers((menu_gen, top_gen): (u64, u64)) {
        assert_eq!(layer_frame(Layer::Menu).map(|f| f.generation), Some(menu_gen));
        assert_eq!(layer_frame(Layer::Top).map(|f| f.generation), Some(top_gen));
    }

    fn start_temp_capture(dir: &std::path::Path, name: &str) -> vesuvite_perf_format::RecorderGuard {
        let path = dir.join(name);
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("claim capture file");
        vesuvite_perf_format::recorder::prepare_file(
            file,
            path,
            vesuvite_perf_format::v1::RunHeader::default(),
            |_| {},
        )
        .expect("prepare capture")
        .activate()
        .expect("activate capture")
    }

    fn stop_temp_capture(id: u64) {
        vesuvite_perf_format::recorder::begin_drain_for(id)
            .expect("begin drain")
            .finish("test")
            .expect("finish drain");
    }

    fn live_target_now() -> PaintTarget {
        let t = perf::toggles();
        PaintTarget {
            size: Size::of(t),
            session: perf::session(t),
            capture_id: vesuvite_perf_format::recorder::session_id(),
        }
    }

    #[test]
    fn veprof_badge_all_sizes_ticks_and_withdraws() {
        let _veprof = crate::cardzones::veprof_test_lock();
        let _f9 = perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = HudTestGuard::new();
        let dir = TestDir::new("badge-all-sizes");

        perf::set_size(Size::Off);
        for layer in [Layer::Hud, Layer::Badge, Layer::Hint] {
            super::super::withdraw(layer);
        }
        let unrelated = seed_unrelated_layers();

        let t0 = Instant::now();
        assert_eq!(next_wait_deadline(Size::Off, t0, None, None), None);
        assert_eq!(next_wait_deadline(Size::Off, t0, Some(t0 + Duration::from_secs(2)), None), None);
        assert_eq!(wait_action(None, t0), WaitAction::WaitIndefinitely);

        let dl_0 = next_capture_second_deadline(t0, 0);
        assert_eq!(dl_0, t0 + Duration::from_millis(1000));
        assert_eq!(next_wait_deadline(Size::Off, t0, None, Some(dl_0)), Some(dl_0));
        assert_eq!(wait_action(Some(dl_0), t0), WaitAction::WaitFor(Duration::from_millis(1000)));
        assert_eq!(wait_action(Some(dl_0), t0 + Duration::from_millis(400)), WaitAction::WaitFor(Duration::from_millis(600)));

        let dl_999 = next_capture_second_deadline(t0, 999_000_000);
        assert_eq!(dl_999, t0 + Duration::from_millis(1));
        assert_eq!(wait_action(Some(dl_999), t0), WaitAction::WaitFor(Duration::from_millis(1)));
        assert_eq!(wait_action(Some(dl_999), dl_999), WaitAction::RunNow);
        assert_eq!(wait_action(Some(dl_999), dl_999 + Duration::from_millis(5)), WaitAction::RunNow);

        let dl_1000 = next_capture_second_deadline(t0, 1_000_000_000);
        assert_eq!(dl_1000, t0 + Duration::from_millis(1000));

        for size in [Size::Small, Size::Medium] {
            assert_eq!(next_wait_deadline(size, t0, None, None), Some(t0 + REFRESH));
            assert_eq!(
                next_wait_deadline(size, t0, Some(t0 + Duration::from_secs(5)), Some(t0 + Duration::from_millis(80))),
                Some(t0 + Duration::from_millis(80))
            );
            assert_eq!(
                next_wait_deadline(size, t0, Some(t0 + Duration::from_millis(40)), Some(t0 + Duration::from_millis(80))),
                Some(t0 + Duration::from_millis(40))
            );
            assert_eq!(
                next_wait_deadline(size, t0, Some(t0 + Duration::from_secs(5)), Some(t0 + Duration::from_millis(900))),
                Some(t0 + REFRESH)
            );
        }

        let mut painter = HudPainter::new();
        let mut local_rec = Recorder::new();
        let out = OutputKey { width: 1920, height: 1080, squeeze: (4096, 4096) };
        let labels = HudLabels { profile: "Series X".into(), upscaler: "DLSS".into() };
        panels::set("panel_scale", "100");
        panels::set("panel_opacity", "50");
        panels::set("panel_small_detail", "1");
        panels::set("panel_corner", "top-left");
        let look_tl = PanelLookKey::current();

        let off_target = PaintTarget { size: Size::Off, session: 0, capture_id: 41 };
        let snap_0 = HudSnapshot { recording_ms: Some(0), ..Default::default() };
        let b0 = painter.paint_batch(off_target, &snap_0, &labels, out, look_tl, "en", None, t0, (false, false, false));
        assert!(b0.hud_next.is_none() && b0.hint_next.is_none() && b0.badge_next.is_some());
        assert_eq!(painter.publish_batch(b0, off_target, &mut local_rec, t0), PublishOutcome::Published);
        assert!(!layer_shown(Layer::Hud) && !layer_shown(Layer::Hint) && layer_shown(Layer::Badge));
        let badge_0 = layer_frame(Layer::Badge).expect("badge at 0 ms");
        let default_badge_at = badge_0.at;
        let gen_0 = badge_0.generation;

        let snap_999 = HudSnapshot { recording_ms: Some(999), ..Default::default() };
        let b999 = painter.paint_batch(off_target, &snap_999, &labels, out, look_tl, "en", None, t0, (false, false, false));
        assert!(b999.badge_next.is_none(), "999 ms stays in second 0 and dedups");
        assert_eq!(painter.publish_batch(b999, off_target, &mut local_rec, t0), PublishOutcome::Published);
        assert_eq!(layer_frame(Layer::Badge).map(|f| f.generation), Some(gen_0));

        let snap_1000 = HudSnapshot { recording_ms: Some(1_000), ..Default::default() };
        let b1000 = painter.paint_batch(off_target, &snap_1000, &labels, out, look_tl, "en", None, t0, (false, false, false));
        assert!(b1000.badge_next.is_some(), "1000 ms ticks badge to 00:01");
        assert_eq!(painter.publish_batch(b1000, off_target, &mut local_rec, t0), PublishOutcome::Published);
        let badge_1 = layer_frame(Layer::Badge).expect("badge at 1000 ms");
        assert!(badge_1.generation > gen_0);
        assert_eq!(badge_1.at, default_badge_at);

        let small_target = PaintTarget { size: Size::Small, session: 1, capture_id: 41 };
        let mut small_snap = HudSnapshot { fps: 60.0, frame_ms: 16.6, recording_ms: Some(1_000), ..Default::default() };
        let b_small_tl = painter.paint_batch(small_target, &small_snap, &labels, out, look_tl, "en", None, t0, (false, false, false));
        assert!(b_small_tl.hud_next.is_some() && b_small_tl.want_badge);
        assert_eq!(painter.publish_batch(b_small_tl, small_target, &mut local_rec, t0), PublishOutcome::Published);
        let compact_with_dot = layer_frame(Layer::Hud).expect("compact hud with dot");
        let compact_dot_w = compact_with_dot.surface.w;
        assert_eq!(layer_frame(Layer::Badge).map(|f| f.at), Some(default_badge_at));

        panels::set("panel_corner", "top-right");
        let look_tr = PanelLookKey::current();
        let b_small_tr = painter.paint_batch(small_target, &small_snap, &labels, out, look_tr, "en", None, t0, (false, false, false));
        assert!(b_small_tr.hud_next.is_some() && b_small_tr.badge_next.is_some());
        assert_eq!(painter.publish_batch(b_small_tr, small_target, &mut local_rec, t0), PublishOutcome::Published);
        let small_tr_rect = layer_frame(Layer::Hud).expect("top-right compact hud").rect();
        let badge_below_small = layer_frame(Layer::Badge).expect("shifted badge below compact").rect();
        assert_eq!(badge_below_small.y, small_tr_rect.bottom() + BADGE_HUD_GAP_PX);
        assert!(!rects_overlap(badge_below_small, small_tr_rect));
        assert!(fits_in_output(badge_below_small, out));

        small_snap.recording_ms = Some(2_000);
        let b_small_dedup = painter.paint_batch(small_target, &small_snap, &labels, out, look_tr, "en", None, t0, (false, false, false));
        assert!(b_small_dedup.hud_next.is_none(), "unchanged compact HUD dedups");
        assert!(b_small_dedup.badge_next.is_some(), "badge still ticks to 00:02");
        assert_eq!(painter.publish_batch(b_small_dedup, small_target, &mut local_rec, t0), PublishOutcome::Published);
        let badge_still_below = layer_frame(Layer::Badge).expect("badge after deduped HUD").rect();
        assert_eq!(badge_still_below.y, small_tr_rect.bottom() + BADGE_HUD_GAP_PX);
        assert!(!rects_overlap(badge_still_below, small_tr_rect));

        let med_target = PaintTarget { size: Size::Medium, session: 1, capture_id: 41 };
        let b_med_tr = painter.paint_batch(med_target, &small_snap, &labels, out, look_tr, "en", None, t0, (false, false, false));
        assert!(b_med_tr.hud_next.is_some() && b_med_tr.badge_next.is_some());
        assert_eq!(painter.publish_batch(b_med_tr, med_target, &mut local_rec, t0), PublishOutcome::Published);
        let med_tr_rect = layer_frame(Layer::Hud).expect("top-right detailed hud").rect();
        let badge_below_med = layer_frame(Layer::Badge).expect("badge below detailed").rect();
        assert_eq!(badge_below_med.y, med_tr_rect.bottom() + BADGE_HUD_GAP_PX);
        assert!(badge_below_med.y > badge_below_small.y);
        assert!(!rects_overlap(badge_below_med, med_tr_rect));
        assert!(fits_in_output(badge_below_med, out));

        let tight_out = OutputKey { width: 1280, height: 500, squeeze: (4096, 4096) };
        let b_med_tight = painter.paint_batch(med_target, &small_snap, &labels, tight_out, look_tr, "en", None, t0, (false, false, false));
        assert!(b_med_tight.hud_next.is_some() && b_med_tight.badge_next.is_some());
        assert_eq!(painter.publish_batch(b_med_tight, med_target, &mut local_rec, t0), PublishOutcome::Published);
        let tight_hud_rect = layer_frame(Layer::Hud).expect("tight detailed hud").rect();
        let tight_badge_rect = layer_frame(Layer::Badge).expect("opposite-corner badge").rect();
        assert!(!rects_overlap(tight_badge_rect, tight_hud_rect));
        assert!(fits_in_output(tight_badge_rect, tight_out));
        assert!(tight_badge_rect.x < tight_hud_rect.x);

        panels::set("panel_corner", "top-left");
        let small_stop_target = PaintTarget { size: Size::Small, session: 1, capture_id: 0 };
        let small_stop_snap = HudSnapshot { fps: 60.0, frame_ms: 16.6, recording_ms: None, ..Default::default() };
        let b_stop_small = painter.paint_batch(small_stop_target, &small_stop_snap, &labels, out, look_tl, "en", None, t0, (true, true, false));
        assert!(b_stop_small.hud_next.is_some() && !b_stop_small.want_badge);
        assert_eq!(painter.publish_batch(b_stop_small, small_stop_target, &mut local_rec, t0), PublishOutcome::Published);
        assert!(!layer_shown(Layer::Badge));
        assert!(painter.last_badge.is_none());
        let compact_without_dot = layer_frame(Layer::Hud).expect("compact hud without dot");
        assert!(compact_without_dot.surface.w < compact_dot_w, "compact pill drops oxide dot on stop");

        let med_active = painter.paint_batch(med_target, &small_snap, &labels, out, look_tl, "en", None, t0, (false, false, false));
        assert_eq!(painter.publish_batch(med_active, med_target, &mut local_rec, t0), PublishOutcome::Published);
        assert!(layer_shown(Layer::Badge));
        let med_stop_target = PaintTarget { size: Size::Medium, session: 1, capture_id: 0 };
        let b_stop_med = painter.paint_batch(med_stop_target, &small_stop_snap, &labels, out, look_tl, "en", None, t0, (true, true, false));
        assert_eq!(painter.publish_batch(b_stop_med, med_stop_target, &mut local_rec, t0), PublishOutcome::Published);
        assert!(!layer_shown(Layer::Badge) && layer_shown(Layer::Hud));
        assert!(painter.last_badge.is_none());

        let off_active = painter.paint_batch(off_target, &snap_1000, &labels, out, look_tl, "en", None, t0, (false, false, false));
        assert_eq!(painter.publish_batch(off_active, off_target, &mut local_rec, t0), PublishOutcome::Published);
        super::super::withdraw(Layer::Hud);
        let off_stop_target = PaintTarget { size: Size::Off, session: 0, capture_id: 0 };
        let off_stop_snap = HudSnapshot { recording_ms: None, ..Default::default() };
        let b_stop_off = painter.paint_batch(off_stop_target, &off_stop_snap, &labels, out, look_tl, "en", None, t0, (false, true, false));
        assert_eq!(painter.publish_batch(b_stop_off, off_stop_target, &mut local_rec, t0), PublishOutcome::Published);
        assert!(!layer_shown(Layer::Hud) && !layer_shown(Layer::Badge) && !layer_shown(Layer::Hint));
        assert_unrelated_layers(unrelated);

        let rec_a = start_temp_capture(&dir.path, "cycle-a.veprof");
        let id_a = rec_a.session_id();
        assert_ne!(id_a, 0);
        perf::set_size(Size::Off);
        notify_recording_change().expect("notify start while Off");
        assert_eq!(perf::size(), Size::Off, "recording start must never mutate F9 size");
        assert!(RECORDER.lock().unwrap_or_else(|e| e.into_inner()).hint_until.is_none());
        assert!(!layer_shown(Layer::Hint));
        {
            let slot = INPUT.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(slot.size, Size::Off);
            assert_eq!(slot.session, perf::session(perf::toggles()));
        }

        let t_before = vesuvite_perf_format::recorder::elapsed_ns_for(id_a).expect("elapsed active");
        perf::toggle();
        assert_eq!(perf::size(), Size::Small);
        perf::toggle();
        assert_eq!(perf::size(), Size::Medium);
        super::super::present_surface(Layer::Badge, badge_1);
        perf::toggle();
        assert_eq!(perf::size(), Size::Off);
        assert!(!layer_shown(Layer::Hud) && !layer_shown(Layer::Hint), "sized(Off) withdraws Hud and Hint");
        assert!(layer_shown(Layer::Badge), "sized(Off) keeps active Badge");
        let t_after = vesuvite_perf_format::recorder::elapsed_ns_for(id_a).expect("elapsed preserved across F9");
        assert!(t_after >= t_before);
        {
            let slot = INPUT.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(slot.size, Size::Off);
            assert_eq!(slot.session, perf::session(perf::toggles()));
        }

        stop_temp_capture(id_a);
        drop(rec_a);
        notify_recording_change().expect("notify stop while Off");
        assert!(!layer_shown(Layer::Badge));

        for mode in [Size::Small, Size::Medium] {
            perf::set_size(mode);
            let rec_mode = start_temp_capture(&dir.path, if mode == Size::Small { "stop-small.veprof" } else { "stop-med.veprof" });
            let id_mode = rec_mode.session_id();
            notify_recording_change().expect("notify start in visible mode");
            stop_temp_capture(id_mode);
            drop(rec_mode);
            notify_recording_change().expect("notify stop in visible mode");
            assert!(!layer_shown(Layer::Badge));
            assert_eq!(INPUT.lock().unwrap_or_else(|e| e.into_inner()).size, mode);
        }

        perf::set_size(Size::Off);
        assert_unrelated_layers(unrelated);
    }

    #[test]
    fn veprof_stale_paint_cannot_republish_after_stop() {
        let _veprof = crate::cardzones::veprof_test_lock();
        let _f9 = perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = HudTestGuard::new();
        let dir = TestDir::new("stale-paint");

        perf::set_size(Size::Off);
        for layer in [Layer::Hud, Layer::Badge, Layer::Hint] {
            super::super::withdraw(layer);
        }
        let unrelated = seed_unrelated_layers();

        let out = OutputKey::default();
        let look = PanelLookKey::current();
        let labels = HudLabels::default();
        let t0 = Instant::now();
        let mut painter = HudPainter::new();

        let rec_a = start_temp_capture(&dir.path, "stale-a.veprof");
        let id_a = rec_a.session_id();
        let target_a = live_target_now();
        assert_eq!(target_a.size, Size::Off);
        assert_eq!(target_a.capture_id, id_a);

        let snap_a0 = HudSnapshot { recording_ms: Some(0), ..Default::default() };
        let batch_a0 = painter.paint_batch(target_a, &snap_a0, &labels, out, look, "en", None, t0, (false, false, false));
        {
            let mut rec = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(painter.publish_batch(batch_a0, live_target_now(), &mut rec, t0), PublishOutcome::Published);
        }
        assert!(layer_shown(Layer::Badge));

        let snap_a1 = HudSnapshot { recording_ms: Some(1_200), ..Default::default() };
        let stale_batch_a = painter.paint_batch(target_a, &snap_a1, &labels, out, look, "en", None, t0, (false, false, false));
        assert!(stale_batch_a.badge_next.is_some());

        stop_temp_capture(id_a);
        drop(rec_a);
        notify_recording_change().expect("notify stop A");
        assert!(!layer_shown(Layer::Badge), "stop must withdraw badge before notify returns");

        {
            let mut rec = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
            let outcome = painter.publish_batch(stale_batch_a, live_target_now(), &mut rec, t0);
            assert_eq!(outcome, PublishOutcome::Stale { live_capture_id: 0 });
            assert!(!layer_shown(Layer::Badge), "stale A paint must not republish after stop");
            assert!(painter.last_badge.is_none());
            assert!(!painter.badge_shown);
        }

        let rec_a2 = start_temp_capture(&dir.path, "stale-a2.veprof");
        let id_a2 = rec_a2.session_id();
        let target_a2 = live_target_now();
        let snap_a2 = HudSnapshot { recording_ms: Some(300), ..Default::default() };
        let stale_batch_a2 = painter.paint_batch(target_a2, &snap_a2, &labels, out, look, "en", None, t0, (false, false, false));
        let gen_a2 = stale_batch_a2.badge_next.as_ref().expect("painted A2 badge").1.generation;

        stop_temp_capture(id_a2);
        drop(rec_a2);
        notify_recording_change().expect("notify stop A2");
        assert!(!layer_shown(Layer::Badge));

        let rec_b = start_temp_capture(&dir.path, "fresh-b.veprof");
        let id_b = rec_b.session_id();
        assert!(id_b > id_a2);
        let target_b = live_target_now();
        assert_eq!(target_b.capture_id, id_b);

        {
            let mut rec = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
            let outcome = painter.publish_batch(stale_batch_a2, live_target_now(), &mut rec, t0);
            assert_eq!(outcome, PublishOutcome::Stale { live_capture_id: id_b });
            assert_ne!(layer_frame(Layer::Badge).map(|f| f.generation), Some(gen_a2));
            assert!(painter.last_badge.is_none());

            let snap_b = HudSnapshot { recording_ms: Some(0), ..Default::default() };
            let batch_b = painter.paint_batch(target_b, &snap_b, &labels, out, look, "en", None, t0, (false, false, false));
            let gen_b = batch_b.badge_next.as_ref().expect("same-second B must paint").1.generation;
            assert_ne!(gen_b, gen_a2);
            assert_eq!(painter.publish_batch(batch_b, live_target_now(), &mut rec, t0), PublishOutcome::Published);
            assert_eq!(layer_frame(Layer::Badge).map(|f| f.generation), Some(gen_b));
        }

        let snap_c = HudSnapshot { recording_ms: Some(0), ..Default::default() };
        assert!(
            painter.paint_badge_if_changed(id_b + 1, &snap_c, &labels, out, look, "en", None, false).is_some(),
            "BadgeKey session_id prevents same-second dedup across captures"
        );

        perf::set_size(Size::Small);
        let target_small = live_target_now();
        let snap_small = HudSnapshot { fps: 60.0, frame_ms: 16.6, recording_ms: Some(100), ..Default::default() };
        let stale_small = painter.paint_batch(target_small, &snap_small, &labels, out, look, "en", None, t0, (true, false, false));
        assert!(stale_small.hud_next.is_some());
        perf::set_size(Size::Off);
        {
            let mut rec = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
            let outcome = painter.publish_batch(stale_small, live_target_now(), &mut rec, t0);
            assert_eq!(outcome, PublishOutcome::Stale { live_capture_id: id_b });
            assert!(!layer_shown(Layer::Hud), "stale Small paint must not publish after Off");
            assert!(painter.last_hud.is_none());
            assert!(painter.last_hud_rect.is_none());
        }

        stop_temp_capture(id_b);
        drop(rec_b);
        notify_recording_change().expect("notify stop B");
        assert!(!layer_shown(Layer::Badge));
        assert_unrelated_layers(unrelated);
    }
}
