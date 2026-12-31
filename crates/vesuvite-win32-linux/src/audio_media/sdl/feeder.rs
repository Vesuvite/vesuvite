use super::*;
use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;

pub(super) const FEEDER_RING_FRAMES: usize = 16_384;
const FEEDER_CHUNK_FRAMES: usize = 256;
const FEEDER_CALLBACK_CHUNK_FRAMES: usize = 512;
pub(super) const FEEDER_MIN_QUANTUM_FRAMES: usize = 2 * FEEDER_CALLBACK_CHUNK_FRAMES;
const FEEDER_FALLBACK_MS: u64 = 10;
const METER_QUEUE_CAP: usize = 4;
const METER_QUEUE_MASK: usize = METER_QUEUE_CAP - 1;
const _: () = assert!(METER_QUEUE_CAP.is_power_of_two());

static METER_SPAWN_FAILED: FaultCounter = FaultCounter::new(FaultKind::Fault, "audio", "meter_spawn_failed")
    .what("SDL audio feeder meter thread spawn failures");
static FEEDER_SPAWN_FAILED: FaultCounter = FaultCounter::new(FaultKind::Fault, "audio", "feeder_spawn_failed")
    .what("SDL audio feeder worker thread spawn failures");

#[cfg(test)]
thread_local! {
    static FAIL_FEEDER_SPAWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn spawn_feeder_worker(body: impl FnOnce() + Send + 'static) -> std::io::Result<JoinHandle<()>> {
    #[cfg(test)]
    if FAIL_FEEDER_SPAWN.with(|c| c.replace(false)) {
        return Err(std::io::Error::other("injected feeder worker spawn failure"));
    }
    std::thread::Builder::new().name("audio-bus-feeder".to_owned()).spawn(body)
}

pub(super) struct FeederConfig {
    pub(super) ring_frames: usize,
    pub(super) target_frames: usize,
    pub(super) low_water_frames: usize,
    pub(super) device_quantum_frames: usize,
    pub(super) fallback: Duration,
    pub(super) sched: Option<AudioThread>,
    pub(super) follow_bus_quantum: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct FeederSnapshot {
    pub(super) underruns: u64,
    pub(super) silent_frames: u64,
    pub(super) min_ring_frames: u64,
    pub(super) put_failures: u64,
    pub(super) ring_target_frames: u64,
}

impl FeederSnapshot {
    pub(super) fn faulted(&self) -> bool {
        self.underruns > 0 || self.put_failures > 0
    }
}

impl std::fmt::Display for FeederSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let min_ms = self.min_ring_frames as f64 * 1000.0 / f64::from(BUS_RATE);
        write!(
            f,
            "feeder_underruns {} silent_frames {} ring_min {} ({:.1} ms) ring_target {} put_failures {}",
            self.underruns,
            self.silent_frames,
            self.min_ring_frames,
            min_ms,
            self.ring_target_frames,
            self.put_failures
        )
    }
}

/// Consumer-side counters the SDL callback bumps with relaxed atomics; the feeder thread swaps them out once per meter window.
pub(super) struct FeederTelemetry {
    underruns: AtomicU64,
    silent_frames: AtomicU64,
    min_ring_frames: AtomicU64,
    put_failures: AtomicU64,
}

impl FeederTelemetry {
    const fn new() -> Self {
        Self {
            underruns: AtomicU64::new(0),
            silent_frames: AtomicU64::new(0),
            min_ring_frames: AtomicU64::new(u64::MAX),
            put_failures: AtomicU64::new(0),
        }
    }

    pub(super) fn take(&self, target_frames: u64, current_ring_frames: u64) -> FeederSnapshot {
        let min = self.min_ring_frames.swap(u64::MAX, Ordering::Relaxed);
        FeederSnapshot {
            underruns: self.underruns.swap(0, Ordering::Relaxed),
            silent_frames: self.silent_frames.swap(0, Ordering::Relaxed),
            min_ring_frames: if min == u64::MAX { current_ring_frames } else { min },
            put_failures: self.put_failures.swap(0, Ordering::Relaxed),
            ring_target_frames: target_frames,
        }
    }

    #[cfg(test)]
    pub(super) fn snapshot(&self, target_frames: u64, current_ring_frames: u64) -> FeederSnapshot {
        let min = self.min_ring_frames.load(Ordering::Relaxed);
        FeederSnapshot {
            underruns: self.underruns.load(Ordering::Relaxed),
            silent_frames: self.silent_frames.load(Ordering::Relaxed),
            min_ring_frames: if min == u64::MAX { current_ring_frames } else { min },
            put_failures: self.put_failures.load(Ordering::Relaxed),
            ring_target_frames: target_frames,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct BusReport {
    pub(super) window: MeterWindow,
    pub(super) feeder: FeederSnapshot,
}

impl std::fmt::Display for BusReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} frames {} {}", self.window, self.window.frames, self.feeder)
    }
}

/// Bounded lock-free SPSC handoff from the feeder thread to the meter thread; a full queue drops the report instead of blocking.
struct ReportQueue {
    buf: [UnsafeCell<MaybeUninit<BusReport>>; METER_QUEUE_CAP],
    head: AtomicUsize,
    tail: AtomicUsize,
    closed: AtomicBool,
}

// SAFETY: slots are only written by the single producer before publishing `head` and only read by the single consumer before releasing `tail`.
unsafe impl Sync for ReportQueue {}

impl ReportQueue {
    fn new() -> Self {
        Self {
            buf: std::array::from_fn(|_| UnsafeCell::new(MaybeUninit::uninit())),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
        }
    }

    /// # Safety: callers must serialize all `try_push` calls on a single producer thread.
    unsafe fn try_push(&self, report: BusReport) -> bool {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= METER_QUEUE_CAP {
            return false;
        }
        unsafe { (*self.buf[head & METER_QUEUE_MASK].get()).write(report) };
        self.head.store(head.wrapping_add(1), Ordering::Release);
        true
    }

    /// # Safety: callers must serialize all `pop` calls on a single consumer thread.
    unsafe fn pop(&self) -> Option<BusReport> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail == head {
            return None;
        }
        let report = unsafe { (*self.buf[tail & METER_QUEUE_MASK].get()).assume_init_read() };
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        Some(report)
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }
}

impl Drop for ReportQueue {
    fn drop(&mut self) {
        // SAFETY: `&mut self` proves no producer or consumer is still running.
        while unsafe { self.pop() }.is_some() {}
    }
}

fn close_meter(queue: &ReportQueue, meter: Option<&std::thread::Thread>) {
    queue.close();
    if let Some(m) = meter {
        m.unpark();
    }
}

/// Keeps a bounded cushion of mixed bus audio ahead of the SDL callback; the callback side takes no locks and never allocates.
pub(super) struct AsyncFeeder {
    ring: Arc<SpscRing>,
    published_frames: Arc<AtomicU64>,
    drained_frames: Arc<AtomicU64>,
    declick: UnsafeCell<EdgeDeclick>,
    #[cfg(debug_assertions)]
    draining: AtomicBool,
    telemetry: Arc<FeederTelemetry>,
    #[cfg(test)]
    target_frames: u64,
    stop: Arc<AtomicBool>,
    waker: Option<std::thread::Thread>,
    thread: Option<JoinHandle<()>>,
    report_queue: Arc<ReportQueue>,
    meter: Option<JoinHandle<()>>,
}

// SAFETY: `declick` is only touched by `drain_into`, whose unsafe contract confines it to a single consumer thread, matching `SpscRing`'s one-consumer contract.
unsafe impl Sync for AsyncFeeder {}

impl AsyncFeeder {
    #[cfg(test)]
    pub(super) fn start(
        cfg: FeederConfig,
        pull_fn: impl FnMut(&mut [f32]) -> Option<MeterWindow> + Send + 'static,
        ready_fn: impl Fn(u64) -> Option<u64> + Send + 'static,
        report_fn: impl FnMut(BusReport) + Send + 'static,
    ) -> Self {
        Self::start_with_commit(cfg, pull_fn, ready_fn, |_, _| {}, report_fn)
            .expect("meter thread spawns")
    }

    pub(super) fn start_with_commit(
        cfg: FeederConfig,
        mut pull_fn: impl FnMut(&mut [f32]) -> Option<MeterWindow> + Send + 'static,
        ready_fn: impl Fn(u64) -> Option<u64> + Send + 'static,
        mut commit_fn: impl FnMut(u64, u64) + Send + 'static,
        mut report_fn: impl FnMut(BusReport) + Send + 'static,
    ) -> std::io::Result<Self> {
        let ring = Arc::new(SpscRing::new(
            cfg.ring_frames.max(FEEDER_CHUNK_FRAMES) * BUS_CHANNELS,
        ));
        let max_frames = ring.capacity() / BUS_CHANNELS;
        let target_frames = cfg.target_frames.clamp(FEEDER_CHUNK_FRAMES, max_frames);
        let low_water = cfg.low_water_frames.min(max_frames);
        let device_quantum = cfg.device_quantum_frames.min(max_frames);
        let follow_bus_quantum = cfg.follow_bus_quantum;
        let fallback = cfg.fallback;
        let sched = cfg.sched;
        let published_frames = Arc::new(AtomicU64::new(0));
        let drained_frames = Arc::new(AtomicU64::new(0));
        let telemetry = Arc::new(FeederTelemetry::new());
        let stop = Arc::new(AtomicBool::new(false));
        let report_queue = Arc::new(ReportQueue::new());

        let m_queue = Arc::clone(&report_queue);
        let meter = std::thread::Builder::new()
            .name("audio-bus-meter".to_owned())
            .spawn(move || loop {
                let closed = m_queue.is_closed();
                // SAFETY: this meter thread is the queue's only consumer.
                while let Some(r) = unsafe { m_queue.pop() } {
                    report_fn(r);
                }
                if closed {
                    break;
                }
                std::thread::park();
            })
            .inspect_err(|err| {
                let nth = METER_SPAWN_FAILED.hit();
                if should_warn_pow2(nth) {
                    tracing::warn!(nth, %err, "audio bus meter thread spawn failed");
                }
            })?;
        let meter_waker = Some(meter.thread().clone());

        let t_ring = Arc::clone(&ring);
        let t_published = Arc::clone(&published_frames);
        let t_tel = Arc::clone(&telemetry);
        let t_stop = Arc::clone(&stop);
        let t_queue = Arc::clone(&report_queue);
        let t_meter = meter_waker.clone();
        let spawned = spawn_feeder_worker(move || {
                if let Some(t) = sched {
                    let _ = elevate_audio_thread(t);
                }
                let mut scratch = vec![0.0f32; FEEDER_CHUNK_FRAMES * BUS_CHANNELS];
                while !t_stop.load(Ordering::Acquire) {
                    loop {
                        if t_stop.load(Ordering::Acquire) {
                            break;
                        }
                        let quantum = if follow_bus_quantum {
                            device_quantum.max(bus_callback_quantum_frames(BUS_RATE) as usize)
                        } else {
                            device_quantum
                        };
                        let eff_target =
                            feeder_reserve_frames(target_frames, quantum).clamp(1, max_frames);
                        let eff_low_water = low_water.max(quantum).min(eff_target);
                        let ring_frames = t_ring.len() / BUS_CHANNELS;
                        let free_frames = t_ring.free() / BUS_CHANNELS;
                        let need = eff_target.saturating_sub(ring_frames).min(free_frames);
                        if need == 0 {
                            break;
                        }
                        let max_pull = need.min(FEEDER_CHUNK_FRAMES);
                        let n = if ring_frames < eff_low_water {
                            (eff_low_water - ring_frames).min(max_pull)
                        } else {
                            match ready_fn(max_pull as u64) {
                                None => max_pull,
                                Some(0) => 0,
                                Some(r) => (r as usize).min(max_pull),
                            }
                        };
                        if n == 0 {
                            break;
                        }
                        let samples = n * BUS_CHANNELS;
                        let window = pull_fn(&mut scratch[..samples]);
                        let pushed_samples = t_ring.push_slice(&scratch[..samples]);
                        let pushed_frames = (pushed_samples / BUS_CHANNELS) as u64;
                        let published_before = t_published.load(Ordering::Relaxed);
                        commit_fn(published_before, pushed_frames);
                        t_published.store(
                            published_before.saturating_add(pushed_frames),
                            Ordering::Release,
                        );
                        if let Some(window) = window {
                            let cur = (t_ring.len() / BUS_CHANNELS) as u64;
                            let feeder = t_tel.take(eff_target as u64, cur);
                            if window.reportable() || feeder.faulted() {
                                // SAFETY: this feeder thread is the queue's only producer.
                                if unsafe { t_queue.try_push(BusReport { window, feeder }) } {
                                    if let Some(m) = &t_meter {
                                        m.unpark();
                                    }
                                }
                            }
                        }
                    }
                    if t_stop.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::park_timeout(fallback);
                }
                close_meter(&t_queue, t_meter.as_ref());
            });
        let thread = match spawned {
            Ok(handle) => handle,
            Err(err) => {
                let nth = FEEDER_SPAWN_FAILED.hit();
                if should_warn_pow2(nth) {
                    tracing::warn!(nth, %err, "audio bus feeder thread spawn failed");
                }
                close_meter(&report_queue, meter_waker.as_ref());
                let _ = meter.join();
                return Err(err);
            }
        };
        let waker = Some(thread.thread().clone());
        let thread = Some(thread);

        Ok(Self {
            ring,
            published_frames,
            drained_frames,
            declick: UnsafeCell::new(EdgeDeclick::new(BUS_CHANNELS, EDGE_RAMP_FRAMES)),
            #[cfg(debug_assertions)]
            draining: AtomicBool::new(false),
            telemetry,
            #[cfg(test)]
            target_frames: target_frames as u64,
            stop,
            waker,
            thread,
            report_queue,
            meter: Some(meter),
        })
    }

    /// A feeder with no threads: `is_running` is false so the SDL callback pulls the bus directly.
    fn stopped() -> Self {
        Self {
            ring: Arc::new(SpscRing::new(FEEDER_CHUNK_FRAMES * BUS_CHANNELS)),
            published_frames: Arc::new(AtomicU64::new(0)),
            drained_frames: Arc::new(AtomicU64::new(0)),
            declick: UnsafeCell::new(EdgeDeclick::new(BUS_CHANNELS, EDGE_RAMP_FRAMES)),
            #[cfg(debug_assertions)]
            draining: AtomicBool::new(false),
            telemetry: Arc::new(FeederTelemetry::new()),
            #[cfg(test)]
            target_frames: 0,
            stop: Arc::new(AtomicBool::new(true)),
            waker: None,
            thread: None,
            report_queue: Arc::new(ReportQueue::new()),
            meter: None,
        }
    }

    pub(super) fn is_running(&self) -> bool {
        self.thread.is_some()
    }

    /// # Safety: callers must serialize all `drain_into` calls on a single consumer thread, matching `SpscRing`'s one-consumer contract.
    pub(super) unsafe fn drain_into(&self, dst: &mut [f32]) -> (usize, usize) {
        #[cfg(debug_assertions)]
        assert!(
            self.draining
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok(),
            "AsyncFeeder::drain_into called from two consumers at once"
        );
        let report = unsafe { (*self.declick.get()).drain(&self.ring, dst) };
        if report.read > 0 {
            self.drained_frames
                .fetch_add((report.read / BUS_CHANNELS) as u64, Ordering::Release);
        }
        #[cfg(debug_assertions)]
        self.draining.store(false, Ordering::Release);
        if report.underrun {
            self.telemetry.underruns.fetch_add(1, Ordering::Relaxed);
        }
        if report.silent > 0 {
            self.telemetry
                .silent_frames
                .fetch_add((report.silent / BUS_CHANNELS) as u64, Ordering::Relaxed);
        }
        let rem_frames = (self.ring.len() / BUS_CHANNELS) as u64;
        self.telemetry
            .min_ring_frames
            .fetch_min(rem_frames, Ordering::Relaxed);
        (report.read, report.silent)
    }

    pub(super) fn note_put_failure(&self) {
        self.telemetry.put_failures.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(super) fn snapshot(&self) -> FeederSnapshot {
        self.telemetry
            .snapshot(self.target_frames, (self.ring.len() / BUS_CHANNELS) as u64)
    }

    pub(super) fn queued_frames(&self) -> usize {
        self.ring.len() / BUS_CHANNELS
    }

    /// Returns `(drained_frames, published_frames)` ordered so published is read before drained, guaranteeing every frame in `[drained, published)` is live in the ring.
    pub(super) fn ring_window(&self) -> (u64, u64) {
        let published = self.published_frames.load(Ordering::Acquire);
        let drained = self.drained_frames.load(Ordering::Acquire);
        (drained, published)
    }

    /// Waits briefly at device startup until the ring reaches `min_frames` so the first callback does not underrun.
    pub(super) fn wait_primed(&self, min_frames: usize, timeout: Duration) {
        if !self.is_running() || min_frames == 0 {
            return;
        }
        let deadline = Instant::now() + timeout;
        while self.queued_frames() < min_frames && Instant::now() < deadline {
            std::thread::yield_now();
        }
    }

    pub(super) fn notify(&self) {
        if let Some(t) = &self.waker {
            t.unpark();
        }
    }

    pub(super) fn waker(&self) -> Option<std::thread::Thread> {
        self.waker.clone()
    }
}

impl Drop for AsyncFeeder {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.notify();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        let meter = self.meter.take();
        close_meter(&self.report_queue, meter.as_ref().map(|h| h.thread()));
        if let Some(handle) = meter {
            let _ = handle.join();
        }
    }
}

static BUS_FEEDER: OnceLock<AsyncFeeder> = OnceLock::new();
static CALLBACK_MAX_FRAMES: AtomicU64 = AtomicU64::new(0);

pub(super) fn ensure_bus_feeder(device_quantum: usize) -> &'static AsyncFeeder {
    BUS_FEEDER.get_or_init(|| {
        let target_frames = cushion_frames(BUS_RATE) as usize;
        let low_water_frames =
            (target_frames / 2).clamp(FEEDER_CHUNK_FRAMES, 2 * FEEDER_CALLBACK_CHUNK_FRAMES);
        let cfg = FeederConfig {
            ring_frames: FEEDER_RING_FRAMES,
            target_frames,
            low_water_frames,
            device_quantum_frames: device_quantum,
            fallback: Duration::from_millis(FEEDER_FALLBACK_MS),
            sched: Some(AudioThread::BusFeeder),
            follow_bus_quantum: true,
        };
        let started = AsyncFeeder::start_with_commit(
            cfg,
            |buf| BUS.pull(buf),
            |limit| BUS.ready_frames(limit),
            |base, n| BUS.commit_published(base, n),
            |r| tracing::info!("audio bus: {r}"),
        );
        let feeder = started.unwrap_or_else(|err| {
            tracing::warn!(%err, "audio bus feeder failed to start; falling back to callback pull");
            AsyncFeeder::stopped()
        });
        if let Some(w) = feeder.waker() {
            BUS.set_waker(w);
        }
        feeder
    })
}

/// Live `(drained_frames, published_frames)` window of the process-wide bus ring; `(0, 0)` before the feeder starts.
pub(in crate::audio_media) fn bus_ring_window() -> (u64, u64) {
    BUS_FEEDER.get().map_or((0, 0), AsyncFeeder::ring_window)
}

/// Records an observed or device-negotiated SDL callback quantum in bus frames.
pub(super) fn note_callback_quantum_frames(frames: u64) {
    if frames > 0 {
        CALLBACK_MAX_FRAMES.fetch_max(frames, Ordering::Relaxed);
    }
}

/// Shared device callback quantum in frames at `sample_rate`, defaulting to `FEEDER_MIN_QUANTUM_FRAMES` until queried or observed.
pub(in crate::audio_media) fn bus_callback_quantum_frames(sample_rate: u32) -> u64 {
    let q = CALLBACK_MAX_FRAMES.load(Ordering::Relaxed);
    let bus_q = if q == 0 { FEEDER_MIN_QUANTUM_FRAMES as u64 } else { q };
    (bus_q * u64::from(sample_rate) / u64::from(BUS_RATE)).max(1)
}

pub(super) unsafe extern "C" fn bus_callback(
    _userdata: *mut c_void,
    stream: *mut c_void,
    additional_amount: c_int,
    _total_amount: c_int,
) {
    let frames = (additional_amount.max(0) as usize).div_ceil(BUS_FRAME_BYTES);
    if frames == 0 {
        return;
    }
    thread_local! {
        static ELEVATED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    // SDL leaves this thread at an ordinary priority: on a busy PC it then comes too late now and then, a hole of one device quantum.
    if !ELEVATED.replace(true) {
        elevate_audio_thread(AudioThread::Device);
    }
    CALLBACK_MAX_FRAMES.fetch_max(frames as u64, Ordering::Relaxed);
    let Some(api) = load_sdl_audio() else {
        return;
    };
    let feeder = BUS_FEEDER.get();
    let running = feeder.filter(|f| f.is_running());
    let mut chunk = [0.0f32; FEEDER_CALLBACK_CHUNK_FRAMES * BUS_CHANNELS];
    let mut remaining = frames * BUS_CHANNELS;
    while remaining > 0 {
        let n = remaining.min(chunk.len());
        if let Some(f) = running {
            // SAFETY: SDL3 serializes audio stream callbacks for a single stream.
            let _ = unsafe { f.drain_into(&mut chunk[..n]) };
        } else {
            let _ = BUS.pull(&mut chunk[..n]);
        }
        let bytes = (n * std::mem::size_of::<f32>()) as c_int;
        let ok = unsafe { (api.put_audio_stream_data)(stream, chunk.as_ptr().cast(), bytes) };
        if !ok {
            if let Some(f) = feeder {
                f.note_put_failure();
            }
        }
        remaining -= n;
    }
    if let Some(f) = running {
        f.notify();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn running(m: &Mixer, channels: u16, rate: u32) -> usize {
        let id = m.open(channels, rate);
        m.set_running(id, true);
        id
    }

    fn test_cfg(ring_frames: usize, target_frames: usize) -> FeederConfig {
        FeederConfig {
            ring_frames,
            target_frames,
            low_water_frames: FEEDER_CHUNK_FRAMES,
            device_quantum_frames: 0,
            fallback: Duration::from_millis(FEEDER_FALLBACK_MS),
            sched: None,
            follow_bus_quantum: false,
        }
    }

    fn wait_queued(feeder: &AsyncFeeder, frames: usize, within: Duration) -> bool {
        let deadline = Instant::now() + within;
        while feeder.queued_frames() < frames {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    fn quiet_window() -> MeterWindow {
        MeterWindow {
            frames: u64::from(BUS_RATE),
            peak: 0.0,
            rms: 0.0,
            clipped: 0,
            non_finite: 0,
            min_gain: 1.0,
            active_sources: 0,
            open_sources: 0,
            underruns: 0,
            dropped_frames: 0,
        }
    }

    #[derive(Clone)]
    struct Stall {
        stalled: Arc<AtomicBool>,
        blocked: Arc<AtomicBool>,
        release: mpsc::Sender<()>,
    }

    impl Stall {
        fn engage(&self, feeder: &AsyncFeeder, chunk: &mut [f32]) {
            self.stalled.store(true, Ordering::Release);
            let _ = unsafe { feeder.drain_into(chunk) };
            feeder.notify();
            let deadline = Instant::now() + Duration::from_secs(2);
            while !self.blocked.load(Ordering::Acquire) {
                assert!(Instant::now() < deadline, "feeder never entered the stalled pull");
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        fn release(&self) {
            self.stalled.store(false, Ordering::Release);
            let _ = self.release.send(());
        }
    }

    struct StallGuard(Stall);

    impl Drop for StallGuard {
        fn drop(&mut self) {
            self.0.release();
        }
    }

    fn stallable_dc(
        level: f32,
        report_on_release: bool,
    ) -> (Stall, impl FnMut(&mut [f32]) -> Option<MeterWindow> + Send + 'static) {
        let stalled = Arc::new(AtomicBool::new(false));
        let blocked = Arc::new(AtomicBool::new(false));
        let (release, release_rx) = mpsc::channel::<()>();
        let p_stalled = Arc::clone(&stalled);
        let p_blocked = Arc::clone(&blocked);
        let pull = move |buf: &mut [f32]| {
            let mut window = None;
            if p_stalled.load(Ordering::Acquire) {
                p_blocked.store(true, Ordering::Release);
                let _ = release_rx.recv();
                p_blocked.store(false, Ordering::Release);
                if report_on_release {
                    window = Some(quiet_window());
                }
            }
            buf.fill(level);
            window
        };
        (
            Stall {
                stalled,
                blocked,
                release,
            },
            pull,
        )
    }

    #[test]
    fn async_feeder_drains_mixer_samples_without_corruption() {
        let mixer = Arc::new(Mixer::new());
        let id = running(&mixer, 2, 48_000);
        let input: Vec<f32> = (0..1_024)
            .flat_map(|i| {
                let v = (i as f32 + 1.0) / 2_048.0;
                [v, -v]
            })
            .collect();
        mixer.push(id, &input);
        let pull_mixer = Arc::clone(&mixer);
        let feeder = AsyncFeeder::start(
            test_cfg(4_096, 2_048),
            move |buf| pull_mixer.pull(buf),
            |_| None,
            |_| {},
        );
        assert!(wait_queued(&feeder, 1_024, Duration::from_secs(2)));
        let mut out = vec![0.0f32; input.len()];
        let (read, silence) = unsafe { feeder.drain_into(&mut out) };
        assert_eq!((read, silence), (input.len(), 0));
        let ramp = EDGE_RAMP_FRAMES * BUS_CHANNELS;
        assert_eq!(out[ramp..], input[ramp..]);
        assert!(out[..ramp].iter().zip(&input[..ramp]).all(|(o, i)| o.abs() <= i.abs() + 1e-6));
        drop(feeder);
    }

    #[test]
    fn async_feeder_underrun_pads_silence_and_recovers() {
        let feeder = AsyncFeeder::start(
            test_cfg(1_024, 512),
            |buf| {
                buf.fill(0.25);
                None
            },
            |_| None,
            |_| {},
        );
        assert!(wait_queued(&feeder, 512, Duration::from_secs(2)));
        let mut prime = vec![0.0f32; FEEDER_CHUNK_FRAMES * BUS_CHANNELS];
        let (read, silence) = unsafe { feeder.drain_into(&mut prime) };
        assert_eq!((read, silence), (prime.len(), 0));
        assert_eq!(feeder.snapshot().underruns, 0);

        let mut huge = vec![9.0f32; 4_096 * BUS_CHANNELS];
        let (_, silence) = unsafe { feeder.drain_into(&mut huge) };
        assert!(silence > 0);
        assert!(huge[huge.len() - 1_024..].iter().all(|s| *s == 0.0));
        let snap = feeder.snapshot();
        assert_eq!(snap.underruns, 1);
        assert!(snap.silent_frames > 0);

        feeder.notify();
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut recovered = false;
        while Instant::now() < deadline {
            let mut chunk = [0.0f32; 512];
            let (got, _) = unsafe { feeder.drain_into(&mut chunk) };
            if got > 0 && chunk[..got].iter().any(|&s| s == 0.25) {
                recovered = true;
                break;
            }
            feeder.notify();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(recovered, "feeder did not recover after underrun");
    }

    #[test]
    fn async_feeder_bounds_cushion_without_runaway_overrun() {
        let target = 1_024usize;
        let feeder = AsyncFeeder::start(
            test_cfg(8_192, target),
            |buf| {
                buf.fill(0.1);
                None
            },
            |_| None,
            |_| {},
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while feeder.queued_frames() < FEEDER_CHUNK_FRAMES && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        // Time for a feeder without a bound to run past the target.
        std::thread::sleep(Duration::from_millis(25));
        let queued = feeder.queued_frames();
        assert!(queued >= FEEDER_CHUNK_FRAMES, "feeder did not fill ring: {queued}");
        assert!(queued <= target, "feeder exceeded cushion target: {queued} > {target}");
    }

    #[test]
    fn async_feeder_clean_shutdown_and_drop_no_hang() {
        let start = Instant::now();
        for _ in 0..8 {
            let feeder = AsyncFeeder::start(
                test_cfg(1_024, 512),
                |buf| {
                    buf.fill(0.0);
                    None
                },
                |_| None,
                |_| {},
            );
            drop(feeder);
        }
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "feeder drop took too long: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn stalled_pull_reports_underruns_and_ramps_both_edges() {
        const LEVEL: f32 = 0.8;
        let target = 1_024usize;
        let (stall, pull) = stallable_dc(LEVEL, false);
        let feeder = AsyncFeeder::start(test_cfg(4_096, target), pull, |_| None, |_| {});
        let _guard = StallGuard(stall.clone());
        let mut recorded: Vec<f32> = Vec::new();
        let mut chunk = vec![0.0f32; FEEDER_CHUNK_FRAMES * BUS_CHANNELS];
        let steady = |s: &[f32]| s.iter().all(|v| (v - LEVEL).abs() <= 1e-6);

        assert!(wait_queued(&feeder, target, Duration::from_secs(2)));
        let mut primed = false;
        for _ in 0..64 {
            let _ = unsafe { feeder.drain_into(&mut chunk) };
            feeder.notify();
            recorded.extend_from_slice(&chunk);
            if steady(&chunk[chunk.len() - EDGE_RAMP_FRAMES * BUS_CHANNELS..]) {
                primed = true;
                break;
            }
        }
        assert!(primed, "feeder never reached a steady {LEVEL}");

        stall.engage(&feeder, &mut chunk);
        recorded.extend_from_slice(&chunk);
        let mut silenced = false;
        for _ in 0..256 {
            let _ = unsafe { feeder.drain_into(&mut chunk) };
            recorded.extend_from_slice(&chunk);
            if chunk.iter().all(|s| *s == 0.0) {
                silenced = true;
                break;
            }
        }
        assert!(silenced, "stalled feeder never ran dry");

        stall.release();
        feeder.notify();
        assert!(wait_queued(&feeder, target, Duration::from_secs(2)));
        let mut steady_frames = 0usize;
        for _ in 0..256 {
            let _ = unsafe { feeder.drain_into(&mut chunk) };
            feeder.notify();
            recorded.extend_from_slice(&chunk);
            for frame in chunk.chunks_exact(BUS_CHANNELS) {
                steady_frames = if steady(frame) { steady_frames + 1 } else { 0 };
            }
            if steady_frames >= EDGE_RAMP_FRAMES {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(steady_frames >= EDGE_RAMP_FRAMES, "feeder never recovered to {LEVEL}");

        let snap = feeder.snapshot();
        assert!(snap.underruns >= 1, "{snap:?}");
        assert!(snap.silent_frames > 0, "{snap:?}");
        assert!(recorded.iter().any(|s| *s == 0.0));
        assert!(recorded.iter().all(|s| s.abs() <= LEVEL + 1e-6));
        let max_step = recorded
            .windows(BUS_CHANNELS + 1)
            .map(|w| (w[BUS_CHANNELS] - w[0]).abs())
            .fold(0.0f32, f32::max);
        let limit = LEVEL / EDGE_RAMP_FRAMES as f32 + 1e-6;
        assert!(max_step <= limit, "edge step {max_step} exceeds ramp limit {limit}");
    }

    #[test]
    fn meter_report_carries_feeder_counters() {
        let target = 1_024usize;
        let (stall, pull) = stallable_dc(0.5, true);
        let (tx, rx) = mpsc::channel::<BusReport>();
        let feeder = AsyncFeeder::start(
            test_cfg(4_096, target),
            pull,
            |_| None,
            move |r| {
                let _ = tx.send(r);
            },
        );
        let _guard = StallGuard(stall.clone());
        assert!(wait_queued(&feeder, target, Duration::from_secs(2)));
        let mut chunk = vec![0.0f32; FEEDER_CHUNK_FRAMES * BUS_CHANNELS];
        stall.engage(&feeder, &mut chunk);
        let mut silenced = false;
        for _ in 0..256 {
            let _ = unsafe { feeder.drain_into(&mut chunk) };
            if chunk.iter().all(|s| *s == 0.0) {
                silenced = true;
                break;
            }
        }
        assert!(silenced, "stalled feeder never ran dry");
        stall.release();
        feeder.notify();

        let report = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("faulted window was not reported");
        assert!(!report.window.reportable());
        assert!(report.feeder.underruns >= 1, "{:?}", report.feeder);
        assert!(report.feeder.silent_frames > 0, "{:?}", report.feeder);
        assert_ne!(report.feeder.min_ring_frames, u64::MAX);
        assert_eq!(report.feeder.ring_target_frames, target as u64);
        assert!(format!("{report}").contains("feeder_underruns"));
    }

    #[test]
    fn notify_wakes_without_the_fallback() {
        let target = 1_024usize;
        let mut cfg = test_cfg(4_096, target);
        cfg.fallback = Duration::from_secs(10);
        let feeder = AsyncFeeder::start(
            cfg,
            |buf| {
                buf.fill(0.1);
                None
            },
            |_| None,
            |_| {},
        );
        assert!(wait_queued(&feeder, target, Duration::from_secs(2)));
        std::thread::sleep(Duration::from_millis(20));
        let mut chunk = vec![0.0f32; 2 * FEEDER_CHUNK_FRAMES * BUS_CHANNELS];
        let _ = unsafe { feeder.drain_into(&mut chunk) };
        assert!(feeder.queued_frames() < target);
        feeder.notify();
        assert!(
            wait_queued(&feeder, target, Duration::from_millis(200)),
            "notify did not wake the feeder: {} queued",
            feeder.queued_frames()
        );
    }

    #[test]
    fn gated_feeder_force_fills_only_to_low_water() {
        let pulls = Arc::new(AtomicUsize::new(0));
        let p_pulls = Arc::clone(&pulls);
        let mut cfg = test_cfg(4_096, 2_048);
        cfg.low_water_frames = 64;
        let feeder = AsyncFeeder::start(
            cfg,
            move |buf| {
                p_pulls.fetch_add(1, Ordering::Relaxed);
                buf.fill(0.1);
                None
            },
            |_| Some(0),
            |_| {},
        );
        assert!(wait_queued(&feeder, 64, Duration::from_secs(2)));
        std::thread::sleep(Duration::from_millis(40));
        feeder.notify();
        std::thread::sleep(Duration::from_millis(10));
        assert_eq!(feeder.queued_frames(), 64);
        assert_eq!(pulls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn partial_final_fill_reaches_non_chunk_multiple_target() {
        let target = 480usize;
        let feeder = AsyncFeeder::start(
            test_cfg(4_096, target),
            |buf| {
                buf.fill(0.1);
                None
            },
            |_| None,
            |_| {},
        );
        assert!(
            wait_queued(&feeder, target, Duration::from_secs(2)),
            "feeder stopped short of {target}: {} queued",
            feeder.queued_frames()
        );
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(feeder.queued_frames(), target);
    }

    #[test]
    fn low_cushion_covers_device_quantum_without_dropouts() {
        const LEVEL: f32 = 0.3;
        const QUANTUM: usize = FEEDER_MIN_QUANTUM_FRAMES;
        let mut cfg = test_cfg(4_096, 480);
        cfg.low_water_frames = 256;
        cfg.follow_bus_quantum = true;
        let feeder = AsyncFeeder::start(
            cfg,
            |buf| {
                buf.fill(LEVEL);
                None
            },
            |_| None,
            |_| {},
        );
        let mut chunk = vec![0.0f32; QUANTUM * BUS_CHANNELS];
        for pull in 0..3 {
            assert!(
                wait_queued(&feeder, QUANTUM, Duration::from_secs(2)),
                "pull {pull}: cushion never covered the {QUANTUM}-frame quantum: {} queued",
                feeder.queued_frames()
            );
            let (read, silent) = unsafe { feeder.drain_into(&mut chunk) };
            assert_eq!((read, silent), (chunk.len(), 0), "pull {pull}");
            if pull > 0 {
                assert!(chunk.iter().all(|s| (s - LEVEL).abs() <= 1e-6), "pull {pull}");
            }
            feeder.notify();
        }
        let snap = feeder.snapshot();
        assert_eq!(snap.underruns, 0, "{snap:?}");
        assert_eq!(snap.silent_frames, 0, "{snap:?}");
    }

    #[test]
    fn short_second_source_does_not_starve_a_1024_quantum_pull() {
        const QUANTUM: usize = FEEDER_MIN_QUANTUM_FRAMES;
        let mixer = Arc::new(Mixer::new());
        let healthy = mixer.open(2, BUS_RATE);
        let short = mixer.open(2, BUS_RATE);
        mixer.set_running(healthy, true);
        mixer.set_running(short, true);
        mixer.push(healthy, &vec![0.4f32; 3_840 * BUS_CHANNELS]);
        mixer.push(short, &vec![0.2f32; 256 * BUS_CHANNELS]);
        let mut cfg = test_cfg(4_096, 480);
        cfg.low_water_frames = 256;
        cfg.follow_bus_quantum = true;
        let m_pull = Arc::clone(&mixer);
        let m_ready = Arc::clone(&mixer);
        let feeder = AsyncFeeder::start(
            cfg,
            move |buf| m_pull.pull(buf),
            move |limit| m_ready.ready_frames(limit),
            |_| {},
        );
        let mut chunk = vec![0.0f32; QUANTUM * BUS_CHANNELS];
        for pull in 0..3 {
            assert!(
                wait_queued(&feeder, QUANTUM, Duration::from_secs(2)),
                "pull {pull}: feeder stalled at {} frames below {QUANTUM}",
                feeder.queued_frames()
            );
            let (read, silent) = unsafe { feeder.drain_into(&mut chunk) };
            assert_eq!((read, silent), (chunk.len(), 0), "pull {pull}");
            feeder.notify();
        }
        let snap = feeder.snapshot();
        assert_eq!(snap.underruns, 0, "{snap:?}");
        assert_eq!(snap.silent_frames, 0, "{snap:?}");
    }

    #[test]
    fn device_quantum_governs_startup_priming_and_refill_floor_for_2048_quanta() {
        const QUANTUM: usize = 2_048;
        let mixer = Arc::new(Mixer::new());
        let healthy = mixer.open(2, BUS_RATE);
        let short = mixer.open(2, BUS_RATE);
        mixer.set_running(healthy, true);
        mixer.set_running(short, true);
        mixer.push(healthy, &vec![0.4f32; 8_192 * BUS_CHANNELS]);
        mixer.push(short, &vec![0.2f32; 256 * BUS_CHANNELS]);
        let mut cfg = test_cfg(8_192, 480);
        cfg.low_water_frames = 256;
        cfg.device_quantum_frames = QUANTUM;
        let m_pull = Arc::clone(&mixer);
        let m_ready = Arc::clone(&mixer);
        let feeder = AsyncFeeder::start(
            cfg,
            move |buf| m_pull.pull(buf),
            move |limit| m_ready.ready_frames(limit),
            |_| {},
        );
        feeder.wait_primed(QUANTUM, Duration::from_secs(2));
        let mut chunk = vec![0.0f32; QUANTUM * BUS_CHANNELS];
        for pull in 0..3 {
            assert!(
                wait_queued(&feeder, QUANTUM, Duration::from_secs(2)),
                "pull {pull}: feeder stalled at {} frames below {QUANTUM}",
                feeder.queued_frames()
            );
            let (read, silent) = unsafe { feeder.drain_into(&mut chunk) };
            assert_eq!((read, silent), (chunk.len(), 0), "pull {pull}");
            feeder.notify();
        }
        let snap = feeder.snapshot();
        assert_eq!(snap.underruns, 0, "{snap:?}");
        assert_eq!(snap.silent_frames, 0, "{snap:?}");
    }

    #[test]
    fn shared_reserve_prevents_dropouts_over_120_callbacks_at_1024_and_2048_quanta() {
        for quantum in [1_024usize, 2_048] {
            let mixer = Arc::new(Mixer::new());
            let stream = running(&mixer, 2, BUS_RATE);
            let mut cfg = test_cfg(FEEDER_RING_FRAMES, 480);
            cfg.low_water_frames = 256;
            cfg.device_quantum_frames = quantum;
            let m_pull = Arc::clone(&mixer);
            let m_ready = Arc::clone(&mixer);
            let m_commit = Arc::clone(&mixer);
            let feeder = AsyncFeeder::start_with_commit(
                cfg,
                move |buf| m_pull.pull(buf),
                move |limit| m_ready.ready_frames(limit),
                move |base, n| m_commit.commit_published(base, n),
                |_| {},
            )
            .expect("meter thread spawns");
            let reserve = feeder_reserve_frames(480, quantum);
            feeder.wait_primed(reserve, Duration::from_secs(2));
            let t0 = Instant::now();
            let pacer_target = 480u64.max(pacer_min_target_frames(quantum as u64, 480));
            let mut pacer = CushionPacer::new(Duration::from_millis(10), 480, pacer_target, t0);
            pacer.set_dead_band(quantum as u64);
            let mut now = t0;
            while pacer.step(now, {
                let (fifo, ring) = mixer
                    .paced_source_frames(stream, || feeder.ring_window())
                    .expect("open");
                fifo + ring
            }) {
                mixer.push(stream, &vec![0.5f32; 480 * BUS_CHANNELS]);
                feeder.notify();
                now = pacer.deadline();
            }
            let mut chunk = vec![0.0f32; quantum * BUS_CHANNELS];
            let cb_period_us = (quantum as u64) * 1_000_000 / u64::from(BUS_RATE);
            let mut sim_us = now.saturating_duration_since(t0).as_micros() as u64;
            let mut next_cb_us = sim_us + cb_period_us;
            let mut callbacks = 0usize;
            while callbacks < 120 {
                sim_us += 500;
                let sim_now = t0 + Duration::from_micros(sim_us);
                if sim_now >= pacer.deadline() {
                    let (fifo, ring) = mixer
                        .paced_source_frames(stream, || feeder.ring_window())
                        .expect("open");
                    if pacer.step(sim_now, fifo + ring) {
                        mixer.push(stream, &vec![0.5f32; 480 * BUS_CHANNELS]);
                        feeder.notify();
                    }
                }
                if sim_us >= next_cb_us {
                    next_cb_us += cb_period_us;
                    assert!(
                        wait_queued(&feeder, quantum, Duration::from_secs(2)),
                        "quantum {quantum} cb {callbacks}: ring stalled at {}",
                        feeder.queued_frames()
                    );
                    let (read, silent) = unsafe { feeder.drain_into(&mut chunk) };
                    assert_eq!((read, silent), (chunk.len(), 0), "quantum {quantum} cb {callbacks}");
                    if callbacks >= 4 {
                        assert!(
                            chunk.iter().all(|s| (*s - 0.5).abs() <= 1e-6),
                            "quantum {quantum} cb {callbacks}: gap or silence inside steady-state callback"
                        );
                    }
                    feeder.notify();
                    let min_after = feeder_reserve_frames(480, quantum) - quantum;
                    let deadline = Instant::now() + Duration::from_millis(200);
                    while feeder.queued_frames() < min_after && Instant::now() < deadline {
                        std::thread::yield_now();
                    }
                    callbacks += 1;
                }
            }
            assert_eq!(mixer.meter_underruns(), 0, "quantum {quantum}: mixer underran");
            let snap = feeder.snapshot();
            assert_eq!(snap.underruns, 0, "quantum {quantum}: {snap:?}");
            assert_eq!(snap.silent_frames, 0, "quantum {quantum}: {snap:?}");
        }
    }

    #[test]
    fn coherent_pacing_read_never_double_counts_during_feeder_transfers() {
        let mixer = Arc::new(Mixer::new());
        let stream = running(&mixer, 2, BUS_RATE);
        mixer.push(stream, &vec![0.4f32; 288 * BUS_CHANNELS]);
        let mut cfg = test_cfg(4_096, 288);
        cfg.low_water_frames = 0;
        let m_pull = Arc::clone(&mixer);
        let m_ready = Arc::clone(&mixer);
        let m_commit = Arc::clone(&mixer);
        let feeder = AsyncFeeder::start_with_commit(
            cfg,
            move |buf| m_pull.pull(buf),
            move |limit| m_ready.ready_frames(limit),
            move |base, n| m_commit.commit_published(base, n),
            |_| {},
        )
        .expect("meter thread spawns");
        for _ in 0..2_000 {
            let (fifo, ring) = mixer
                .paced_source_frames(stream, || feeder.ring_window())
                .expect("open");
            assert!(
                fifo + ring <= 288,
                "double-counted transfer: fifo={fifo} ring={ring}"
            );
            std::thread::yield_now();
        }
        assert!(wait_queued(&feeder, 288, Duration::from_secs(2)));
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            let (fifo, ring) = mixer
                .paced_source_frames(stream, || feeder.ring_window())
                .expect("open");
            if (fifo, ring) == (0, 288) {
                break;
            }
            assert!(Instant::now() < deadline, "never converged to (0, 288): ({fifo}, {ring})");
            std::thread::yield_now();
        }
    }

    #[test]
    fn feeder_worker_spawn_failure_returns_err_counts_the_fault_and_stops_the_meter() {
        let before = FEEDER_SPAWN_FAILED.get();
        let probe = Arc::new(());
        let held = Arc::clone(&probe);
        FAIL_FEEDER_SPAWN.with(|f| f.set(true));
        let started = AsyncFeeder::start_with_commit(
            test_cfg(1_024, 512),
            |buf| {
                buf.fill(0.0);
                None
            },
            |_| None,
            |_, _| {},
            move |_| {
                let _ = &held;
            },
        );
        let err = started.err().expect("a failed worker spawn must fail the start");
        assert_eq!(err.to_string(), "injected feeder worker spawn failure");
        assert!(FEEDER_SPAWN_FAILED.get() > before);
        assert_eq!(Arc::strong_count(&probe), 1, "the already-spawned meter thread must be joined");
    }

    #[test]
    fn drop_with_long_fallback_is_prompt() {
        let mut cfg = test_cfg(1_024, 512);
        cfg.fallback = Duration::from_secs(10);
        let feeder = AsyncFeeder::start(
            cfg,
            |buf| {
                buf.fill(0.0);
                None
            },
            |_| None,
            |_| {},
        );
        assert!(wait_queued(&feeder, 512, Duration::from_secs(2)));
        std::thread::sleep(Duration::from_millis(20));
        let start = Instant::now();
        drop(feeder);
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "drop took {:?}",
            start.elapsed()
        );
    }
}
