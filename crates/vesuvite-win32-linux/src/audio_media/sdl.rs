use super::*;

mod feeder;
use feeder::*;
pub(super) use feeder::{bus_callback_quantum_frames, bus_ring_window};

pub(super) static SDL_AUDIO:OnceLock<Option<SdlAudioApi>> = OnceLock::new();
pub(super) static SDL_AUDIO_READY: AtomicBool = AtomicBool::new(false);
static SDL_QUERY_API: OnceLock<Option<SdlDeviceQueryApi>> = OnceLock::new();

struct SdlDeviceQueryApi {
    get_audio_stream_device: unsafe extern "C" fn(*mut c_void) -> u32,
    get_audio_device_format: unsafe extern "C" fn(u32, *mut SdlAudioSpec, *mut c_int) -> bool,
}

fn load_sdl_query_api() -> Option<&'static SdlDeviceQueryApi> {
    SDL_QUERY_API
        .get_or_init(|| unsafe {
            let candidates = [
                c"libSDL3.so.0",
                c"/usr/lib/libSDL3.so.0",
                c"libSDL3.so",
                c"/usr/lib/libSDL3.so",
            ];
            let mut handle = ptr::null_mut();
            for name in candidates {
                handle = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if !handle.is_null() {
                    break;
                }
            }
            if handle.is_null() {
                return None;
            }
            let p_dev = libc::dlsym(handle, c"SDL_GetAudioStreamDevice".as_ptr());
            let p_fmt = libc::dlsym(handle, c"SDL_GetAudioDeviceFormat".as_ptr());
            if p_dev.is_null() || p_fmt.is_null() {
                return None;
            }
            Some(SdlDeviceQueryApi {
                get_audio_stream_device: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut c_void) -> u32,
                >(p_dev),
                get_audio_device_format: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(u32, *mut SdlAudioSpec, *mut c_int) -> bool,
                >(p_fmt),
            })
        })
        .as_ref()
}

/// Queries the opened SDL playback device's negotiated callback quantum converted to bus frames.
fn sdl_stream_device_quantum(stream: *mut c_void) -> Option<usize> {
    let api = load_sdl_query_api()?;
    let dev = unsafe { (api.get_audio_stream_device)(stream) };
    if dev == 0 {
        return None;
    }
    let mut spec = SdlAudioSpec {
        format: 0,
        channels: 0,
        freq: 0,
    };
    let mut sample_frames: c_int = 0;
    let ok = unsafe { (api.get_audio_device_format)(dev, &mut spec, &mut sample_frames) };
    if !ok || sample_frames <= 0 || spec.freq <= 0 {
        return None;
    }
    Some(
        ((sample_frames as u64)
            .saturating_mul(u64::from(BUS_RATE))
            .div_ceil(spec.freq as u64)) as usize,
    )
}

fn hint_device_sample_frames() -> Option<usize> {
    std::env::var(DEVICE_SAMPLE_FRAMES_HINT)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
}

pub(super) fn load_sdl_audio() -> Option<&'static SdlAudioApi> {
    SDL_AUDIO
        .get_or_init(|| unsafe {
            let candidates = [
                c"libSDL3.so.0",
                c"/usr/lib/libSDL3.so.0",
                c"libSDL3.so",
                c"/usr/lib/libSDL3.so",
            ];
            let mut handle = ptr::null_mut();
            for name in candidates {
                handle = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if !handle.is_null() {
                    break;
                }
            }
            if handle.is_null() {
                return None;
            }
            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    let p = libc::dlsym(handle, concat!($name, "\0").as_ptr().cast());
                    if p.is_null() {
                        return None;
                    }
                    std::mem::transmute::<*mut c_void, $ty>(p)
                }};
            }
            Some(SdlAudioApi {
                init_subsystem: sym!("SDL_InitSubSystem", unsafe extern "C" fn(u32) -> bool),
                set_hint: sym!(
                    "SDL_SetHint",
                    unsafe extern "C" fn(*const c_char, *const c_char) -> bool
                ),
                open_audio_device_stream: sym!(
                    "SDL_OpenAudioDeviceStream",
                    unsafe extern "C" fn(
                        u32,
                        *const SdlAudioSpec,
                        *const c_void,
                        *mut c_void,
                    ) -> *mut c_void
                ),
                put_audio_stream_data: sym!(
                    "SDL_PutAudioStreamData",
                    unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> bool
                ),
                resume_audio_stream_device: sym!(
                    "SDL_ResumeAudioStreamDevice",
                    unsafe extern "C" fn(*mut c_void) -> bool
                ),
            })
        })
        .as_ref()
}

const DEVICE_SAMPLE_FRAMES_HINT: &str = "SDL_AUDIO_DEVICE_SAMPLE_FRAMES";
const DEFAULT_DEVICE_SAMPLE_FRAMES: &str = "512";

/// The device pull size VESUVITE asks for, or `None` when the user already chose one.
fn device_sample_frames_default(user_value: Option<&str>) -> Option<&'static str> {
    match user_value {
        Some(v) if !v.trim().is_empty() => None,
        _ => Some(DEFAULT_DEVICE_SAMPLE_FRAMES),
    }
}

fn apply_device_sample_frames_hint(api: &SdlAudioApi) {
    let user = std::env::var(DEVICE_SAMPLE_FRAMES_HINT).ok();
    let Some(frames) = device_sample_frames_default(user.as_deref()) else {
        return;
    };
    let name = std::ffi::CString::new(DEVICE_SAMPLE_FRAMES_HINT).unwrap_or_default();
    let value = std::ffi::CString::new(frames).unwrap_or_default();
    if !unsafe { (api.set_hint)(name.as_ptr(), value.as_ptr()) } {
        tracing::warn!(frames, "SDL rejected the audio device sample-frames hint");
    }
}

pub(super) fn ensure_sdl_audio() -> Option<&'static SdlAudioApi> {
    let api = load_sdl_audio()?;
    if SDL_AUDIO_READY.load(Ordering::Acquire) {
        return Some(api);
    }
    apply_device_sample_frames_hint(api);
    if unsafe { (api.init_subsystem)(SDL_INIT_AUDIO) } {
        SDL_AUDIO_READY.store(true, Ordering::Release);
        Some(api)
    } else {
        None
    }
}

pub(super) const BUS_RATE: u32 = 48_000;
const BUS_CHANNELS: usize = 2;
const BUS_FRAME_BYTES: usize = BUS_CHANNELS * std::mem::size_of::<f32>();
pub(super) const SOURCE_FIFO_SECONDS: usize = 2;
const LIMIT_CEILING: f32 = 1.0;
const LIMIT_RELEASE: f32 = 1.0 / (BUS_RATE as f32 * 0.050);
const METER_WINDOW_FRAMES: u64 = BUS_RATE as u64;
const SIDE_GAIN: f32 = std::f32::consts::FRAC_1_SQRT_2;
const EXACT_GRID: f64 = (1u64 << 20) as f64;
const SOURCE_FADE_FRAMES: usize = 128;

/// The stereo downmix a source gets until its owner sets one: rows are bus outputs (L then R), columns are source channels in WAVE order.
pub(super) fn default_matrix(channels: usize) -> Vec<f32> {
    let mut m = vec![0.0; channels * BUS_CHANNELS];
    match channels {
        1 => m.fill(SIDE_GAIN),
        _ => {
            for c in 0..channels {
                let (l, r) = match c {
                    0 => (1.0, 0.0),
                    1 => (0.0, 1.0),
                    2 => (SIDE_GAIN, SIDE_GAIN),
                    4 | 6 => (SIDE_GAIN, 0.0),
                    5 | 7 => (0.0, SIDE_GAIN),
                    _ => (0.0, 0.0),
                };
                m[c] = l;
                m[channels + c] = r;
            }
        }
    }
    m
}

struct SourceBuf {
    ring: RingBuf,
    pos: f64,
    primed: bool,
    matrix: Box<[f32]>,
    last_stereo: [f32; BUS_CHANNELS],
    fade_out_rem: usize,
    fade_in_pos: usize,
    ring_epoch: u64,
    ring_spans: VecDeque<(u64, u64)>,
}

impl SourceBuf {
    /// Emits one frame of the linear ramp from the last rendered stereo level down to silence.
    fn fade_out_step(&mut self, frame: &mut [f32]) {
        self.fade_out_rem -= 1;
        let gain = self.fade_out_rem as f32 / SOURCE_FADE_FRAMES as f32;
        frame[0] += self.last_stereo[0] * gain;
        frame[1] += self.last_stereo[1] * gain;
        if self.fade_out_rem == 0 {
            self.last_stereo = [0.0; BUS_CHANNELS];
        }
    }
}

struct SourceSlot {
    id: usize,
    channels: usize,
    rate: u32,
    cap_samples: usize,
    running: AtomicBool,
    paused: AtomicBool,
    gain_bits: AtomicU32,
    step_bits: AtomicU64,
    queued_samples: AtomicUsize,
    starved: AtomicBool,
    fading_out: AtomicBool,
    buf: Mutex<SourceBuf>,
}

impl SourceSlot {
    fn queued_frames(&self) -> u64 {
        (self.queued_samples.load(Ordering::Acquire) / self.channels) as u64
    }

    #[cfg(test)]
    fn active(&self) -> bool {
        !self.paused.load(Ordering::Acquire)
            && (self.running.load(Ordering::Acquire)
                || self.queued_samples.load(Ordering::Acquire) > 0)
    }

    fn lock_buf(&self) -> std::sync::MutexGuard<'_, SourceBuf> {
        self.buf.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Adds this source into the interleaved stereo `mix`, linearly resampled to the bus rate, ramping out over `SOURCE_FADE_FRAMES` on an underrun and back in on recovery; returns `(active, underran, rendered_span_with_epoch)`.
    fn render(&self, mix: &mut [f32]) -> (bool, bool, Option<(u64, u64, u64)>) {
        if self.paused.load(Ordering::Acquire) {
            return (false, false, None);
        }
        let running = self.running.load(Ordering::Acquire);
        if !running
            && self.queued_samples.load(Ordering::Acquire) == 0
            && !self.fading_out.load(Ordering::Acquire)
        {
            return (false, false, None);
        }
        let gain = f32::from_bits(self.gain_bits.load(Ordering::Relaxed));
        let step = f64::from_bits(self.step_bits.load(Ordering::Relaxed));
        let ch = self.channels;
        let mut guard = self.lock_buf();
        let buf = &mut *guard;
        let active = running || !buf.ring.is_empty() || buf.fade_out_rem > 0;
        let mut underran = false;
        let mut audio_start: Option<u64> = None;
        let mut audio_end = 0u64;
        let ring_len = buf.ring.len();
        for (n, frame) in mix.chunks_exact_mut(BUS_CHANNELS).enumerate() {
            if buf.fade_out_rem > 0 {
                buf.fade_out_step(frame);
                continue;
            }
            let i = buf.pos as usize;
            let frac = (buf.pos - i as f64) as f32;
            let need = if frac > 0.0 { i + 2 } else { i + 1 };
            if need * ch > ring_len {
                if running && buf.primed {
                    underran = true;
                    buf.primed = false;
                    buf.fade_in_pos = 0;
                    self.starved.store(true, Ordering::Release);
                    let level = buf.last_stereo;
                    if level != [0.0; BUS_CHANNELS] && level.iter().all(|v| v.is_finite()) {
                        buf.fade_out_rem = SOURCE_FADE_FRAMES;
                        buf.fade_out_step(frame);
                        continue;
                    }
                }
                buf.last_stereo = [0.0; BUS_CHANNELS];
                break;
            }
            let (mut l, mut r) = (0.0f32, 0.0f32);
            for c in 0..ch {
                let a = buf.ring.get(i * ch + c);
                let s = if frac > 0.0 {
                    a + (buf.ring.get((i + 1) * ch + c) - a) * frac
                } else {
                    a
                };
                let s = s * gain;
                let ml = buf.matrix[c];
                let mr = buf.matrix[ch + c];
                if ml != 0.0 {
                    l += s * ml;
                }
                if mr != 0.0 {
                    r += s * mr;
                }
            }
            if buf.fade_in_pos < SOURCE_FADE_FRAMES {
                buf.fade_in_pos += 1;
                let fg = buf.fade_in_pos as f32 / SOURCE_FADE_FRAMES as f32;
                l *= fg;
                r *= fg;
            }
            frame[0] += l;
            frame[1] += r;
            buf.last_stereo = [l, r];
            buf.pos += step;
            audio_start.get_or_insert(n as u64);
            audio_end = n as u64 + 1;
        }
        self.fading_out.store(buf.fade_out_rem > 0, Ordering::Release);
        let consumed = (buf.pos as usize).min(ring_len / ch);
        buf.ring.drop_front(consumed * ch);
        buf.pos -= consumed as f64;
        self.queued_samples.store(buf.ring.len(), Ordering::Release);
        let span = audio_start.map(|start_off| (start_off, audio_end, buf.ring_epoch));
        (active, underran, span)
    }
}

/// Bus frames `SourceSlot::render` emits from `queued` source frames before starving, capped at `limit`: frame `k` needs `ceil(pos + k * step) + 1` of them, so it fits while `pos + k * step <= queued - 1`.
fn frames_before_starving(pos: f64, step: f64, queued: usize, limit: u64) -> u64 {
    let last = queued as f64 - 1.0;
    if limit == 0 || queued == 0 || pos > last {
        return 0;
    }
    let on_grid = |v: f64| (v * EXACT_GRID).fract() == 0.0;
    if on_grid(pos) && on_grid(step) && last < EXACT_GRID {
        return (((last - pos) / step) as u64 + 1).min(limit);
    }
    let (mut p, mut frames) = (pos, 0u64);
    while p <= last && frames < limit {
        frames += 1;
        p += step;
    }
    frames
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct BusStats {
    pub peak: f32,
    pub clipped: u32,
    pub non_finite: u32,
    pub min_gain: f32,
}

/// Applies the master gain, silences non-finite samples, and holds the bus at full scale with an instant-attack, 50 ms-release gain limiter instead of clipping.
struct Limiter {
    reduction: f32,
}

impl Limiter {
    fn process(&mut self, mix: &mut [f32], master: f32) -> BusStats {
        let mut stats = BusStats {
            peak: 0.0,
            clipped: 0,
            non_finite: 0,
            min_gain: 1.0,
        };
        for frame in mix.chunks_exact_mut(BUS_CHANNELS) {
            let mut peak = 0.0f32;
            for s in frame.iter_mut() {
                *s *= master;
                if !s.is_finite() {
                    stats.non_finite += 1;
                    *s = 0.0;
                }
                if s.abs() > LIMIT_CEILING {
                    stats.clipped += 1;
                }
                peak = peak.max(s.abs());
            }
            stats.peak = stats.peak.max(peak);
            let target = if peak > LIMIT_CEILING {
                1.0 - LIMIT_CEILING / peak
            } else {
                0.0
            };
            if target > self.reduction {
                self.reduction = target;
            } else {
                self.reduction = target + (self.reduction - target) * (1.0 - LIMIT_RELEASE);
                if target == 0.0 && self.reduction < 1e-6 {
                    self.reduction = 0.0;
                }
            }
            if self.reduction != 0.0 {
                let gain = 1.0 - self.reduction;
                for s in frame.iter_mut() {
                    // The gain already holds the peak at the ceiling; the clamp only absorbs f32 rounding.
                    *s = (*s * gain).clamp(-LIMIT_CEILING, LIMIT_CEILING);
                }
                stats.min_gain = stats.min_gain.min(gain);
            }
        }
        stats
    }
}

/// One second of bus output: what the device actually played and how hard the limiter had to work.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct MeterWindow {
    pub frames: u64,
    pub peak: f32,
    pub rms: f32,
    pub clipped: u64,
    pub non_finite: u64,
    pub min_gain: f32,
    pub active_sources: usize,
    pub open_sources: usize,
    pub underruns: u64,
    pub dropped_frames: u64,
}

fn dbfs(v: f32) -> f32 {
    20.0 * v.log10()
}

impl std::fmt::Display for MeterWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "peak {:.1} dBFS ({:.3}) rms {:.1} dBFS clipped {} limit {:.1} dB sources {}/{} underruns {} dropped {} non_finite {}",
            dbfs(self.peak),
            self.peak,
            dbfs(self.rms),
            self.clipped,
            dbfs(self.min_gain),
            self.active_sources,
            self.open_sources,
            self.underruns,
            self.dropped_frames,
            self.non_finite
        )
    }
}

struct Meter {
    frames: u64,
    peak: f32,
    sum_sq: f64,
    clipped: u64,
    non_finite: u64,
    min_gain: f32,
    active_sources: usize,
    underruns: u64,
    dropped_frames: u64,
}

impl MeterWindow {
    pub(super) fn reportable(&self) -> bool {
        let audible = self.active_sources > 0 || self.peak > 0.0;
        audible || self.underruns > 0 || self.dropped_frames > 0 || self.non_finite > 0
    }
}

impl Meter {
    const fn new() -> Self {
        Self {
            frames: 0,
            peak: 0.0,
            sum_sq: 0.0,
            clipped: 0,
            non_finite: 0,
            min_gain: 1.0,
            active_sources: 0,
            underruns: 0,
            dropped_frames: 0,
        }
    }

    /// Folds one pull in and closes the window once a second of bus audio has played; the caller decides whether a closed window is worth reporting.
    fn add(
        &mut self,
        mix: &[f32],
        stats: BusStats,
        active: usize,
        open: usize,
    ) -> Option<MeterWindow> {
        self.frames += (mix.len() / BUS_CHANNELS) as u64;
        self.peak = self.peak.max(stats.peak);
        self.sum_sq += mix
            .iter()
            .map(|s| f64::from(*s) * f64::from(*s))
            .sum::<f64>();
        self.clipped += u64::from(stats.clipped);
        self.non_finite += u64::from(stats.non_finite);
        self.min_gain = self.min_gain.min(stats.min_gain);
        self.active_sources = self.active_sources.max(active);
        if self.frames < METER_WINDOW_FRAMES {
            return None;
        }
        let w = std::mem::replace(self, Self::new());
        let samples = w.frames * BUS_CHANNELS as u64;
        let window = MeterWindow {
            frames: w.frames,
            peak: w.peak,
            rms: (w.sum_sq / samples as f64).sqrt() as f32,
            clipped: w.clipped,
            non_finite: w.non_finite,
            min_gain: w.min_gain,
            active_sources: w.active_sources,
            open_sources: open,
            underruns: w.underruns,
            dropped_frames: w.dropped_frames,
        };
        Some(window)
    }
}

const SLOT_INDEX_BITS: u32 = 16;
const SLOT_INDEX_MASK: usize = (1 << SLOT_INDEX_BITS) - 1;

fn encode_source_id(index: usize, epoch: usize) -> usize {
    (epoch << SLOT_INDEX_BITS) | (index + 1)
}

fn decode_source_id(id: usize) -> Option<(usize, usize)> {
    let raw = id & SLOT_INDEX_MASK;
    if raw == 0 {
        return None;
    }
    Some((raw - 1, id >> SLOT_INDEX_BITS))
}

struct SlotEntry {
    epoch: usize,
    source: Option<Arc<SourceSlot>>,
}

struct SlotTable {
    entries: Vec<SlotEntry>,
    free_list: Vec<usize>,
    active_list: Vec<Arc<SourceSlot>>,
}

struct MixerOutput {
    limiter: Limiter,
    meter: Meter,
    active_scratch: Vec<Arc<SourceSlot>>,
    pending_spans: Vec<(Arc<SourceSlot>, u64, u64, u64)>,
}

/// The process-wide stereo mix bus: every voice is a source keyed by a nonzero id, and gain, matrix, limiting and metering happen only here.
pub(super) struct Mixer {
    slots: RwLock<SlotTable>,
    open_count: AtomicUsize,
    master_gain_bits: AtomicU32,
    dropped_frames: AtomicU64,
    output: Mutex<MixerOutput>,
    waker: OnceLock<std::thread::Thread>,
}

impl Mixer {
    pub(super) const fn new() -> Self {
        Self {
            slots: RwLock::new(SlotTable {
                entries: Vec::new(),
                free_list: Vec::new(),
                active_list: Vec::new(),
            }),
            open_count: AtomicUsize::new(0),
            master_gain_bits: AtomicU32::new(1.0f32.to_bits()),
            dropped_frames: AtomicU64::new(0),
            output: Mutex::new(MixerOutput {
                limiter: Limiter { reduction: 0.0 },
                meter: Meter::new(),
                active_scratch: Vec::new(),
                pending_spans: Vec::new(),
            }),
            waker: OnceLock::new(),
        }
    }

    /// Bus frames, at most `limit`, every running, unpaused, primed source can supply right now without an underrun; `None` when no source qualifies.
    /// A source that ran dry in the middle of its sound and waits for more gives 0 where no other can supply: silence mixed ahead for it would play as a hole of the whole reserve (50 ms) for a block that came 5 ms late.
    pub(super) fn ready_frames(&self, limit: u64) -> Option<u64> {
        let table = self.slots.read().unwrap_or_else(|e| e.into_inner());
        let mut min_ready = None;
        let mut ran_dry = false;
        for src in &table.active_list {
            if !src.running.load(Ordering::Acquire) || src.paused.load(Ordering::Acquire) {
                continue;
            }
            let buf = src.lock_buf();
            if !buf.primed {
                ran_dry |= buf.fade_in_pos == 0;
                continue;
            }
            let step = f64::from_bits(src.step_bits.load(Ordering::Relaxed));
            let queued = buf.ring.len() / src.channels;
            let f = (buf.fade_out_rem as u64)
                .saturating_add(frames_before_starving(buf.pos, step, queued, limit))
                .min(limit);
            if f == 0 {
                return Some(0);
            }
            min_ready = Some(min_ready.map_or(f, |m: u64| m.min(f)));
        }
        min_ready.or(ran_dry.then_some(0))
    }

    /// Returns whether the source underran since the last call, and clears the flag.
    #[cfg(test)]
    fn take_starved(&self, id: usize) -> bool {
        self.with_source(id, |src| src.starved.swap(false, Ordering::AcqRel))
            .unwrap_or(false)
    }

    /// Records the audio spans rendered by the previous `pull` once the feeder has published `published_frames` into the bus ring starting at `ring_base`, discarding spans invalidated by a reset.
    pub(super) fn commit_published(&self, ring_base: u64, published_frames: u64) {
        let mut output = self.output.lock().unwrap_or_else(|e| e.into_inner());
        if published_frames == 0 || output.pending_spans.is_empty() {
            output.pending_spans.clear();
            return;
        }
        let expire_before = ring_base.saturating_sub(FEEDER_RING_FRAMES as u64);
        for (src, start_off, end_off, epoch) in output.pending_spans.drain(..) {
            if start_off >= published_frames {
                continue;
            }
            let abs_start = ring_base.saturating_add(start_off);
            let abs_end = ring_base.saturating_add(end_off.min(published_frames));
            if abs_end <= abs_start {
                continue;
            }
            let mut buf = src.lock_buf();
            if buf.ring_epoch != epoch {
                continue;
            }
            while buf.ring_spans.front().is_some_and(|&(_, end)| end <= expire_before) {
                buf.ring_spans.pop_front();
            }
            if let Some(last) = buf.ring_spans.back_mut() {
                if last.1 == abs_start {
                    last.1 = abs_end;
                    continue;
                }
            }
            buf.ring_spans.push_back((abs_start, abs_end));
            while buf.ring_spans.len() > 128 {
                buf.ring_spans.pop_front();
            }
        }
    }

    /// Samples this source's FIFO frames and live published bus-ring credit under one queue lock so transfers between FIFO and ring are never double-counted or credited before publication.
    pub(super) fn paced_source_frames(
        &self,
        id: usize,
        ring_window: impl FnOnce() -> (u64, u64),
    ) -> Option<(u64, u64)> {
        self.with_source(id, |src| {
            let mut buf = src.lock_buf();
            let (ring_drained, ring_published) = ring_window();
            let fifo = (buf.ring.len() / src.channels) as u64;
            while buf.ring_spans.front().is_some_and(|&(_, end)| end <= ring_drained) {
                buf.ring_spans.pop_front();
            }
            let mut ring_credit = 0u64;
            for &(start, end) in &buf.ring_spans {
                let s = start.max(ring_drained);
                let e = end.min(ring_published);
                if e > s {
                    ring_credit = ring_credit.saturating_add(e - s);
                }
            }
            (fifo, ring_credit)
        })
    }

    pub(super) fn set_waker(&self, thread: std::thread::Thread) {
        let _ = self.waker.set(thread);
    }

    fn get_source(&self, id: usize) -> Option<Arc<SourceSlot>> {
        let (idx, epoch) = decode_source_id(id)?;
        let table = self.slots.read().unwrap_or_else(|e| e.into_inner());
        let entry = table.entries.get(idx)?;
        if entry.epoch == epoch {
            entry.source.clone()
        } else {
            None
        }
    }

    fn with_source<R>(&self, id: usize, f: impl FnOnce(&SourceSlot) -> R) -> Option<R> {
        let (idx, epoch) = decode_source_id(id)?;
        let table = self.slots.read().unwrap_or_else(|e| e.into_inner());
        let entry = table.entries.get(idx)?;
        if entry.epoch == epoch {
            entry.source.as_deref().map(f)
        } else {
            None
        }
    }

    /// Registers a stopped source of interleaved f32 frames at its own rate and channel count, with unity gain and `default_matrix`.
    pub(super) fn open(&self, channels: u16, sample_rate: u32) -> usize {
        let channels = usize::from(channels.max(1));
        let rate = sample_rate.max(8_000);
        let cap_samples = rate as usize * channels * SOURCE_FIFO_SECONDS;
        let step = f64::from(rate) / f64::from(BUS_RATE);
        let mut table = self.slots.write().unwrap_or_else(|e| e.into_inner());
        let idx = if let Some(free_idx) = table.free_list.pop() {
            free_idx
        } else {
            let idx = table.entries.len();
            table.entries.push(SlotEntry {
                epoch: 1,
                source: None,
            });
            idx
        };
        let epoch = table.entries[idx].epoch;
        let id = encode_source_id(idx, epoch);
        let src = Arc::new(SourceSlot {
            id,
            channels,
            rate,
            cap_samples,
            running: AtomicBool::new(false),
            paused: AtomicBool::new(false),
            gain_bits: AtomicU32::new(1.0f32.to_bits()),
            step_bits: AtomicU64::new(step.to_bits()),
            queued_samples: AtomicUsize::new(0),
            starved: AtomicBool::new(false),
            fading_out: AtomicBool::new(false),
            buf: Mutex::new(SourceBuf {
                ring: RingBuf::new(cap_samples),
                pos: 0.0,
                primed: false,
                matrix: default_matrix(channels).into_boxed_slice(),
                last_stereo: [0.0; BUS_CHANNELS],
                fade_out_rem: 0,
                fade_in_pos: SOURCE_FADE_FRAMES,
                ring_epoch: 0,
                ring_spans: VecDeque::new(),
            }),
        });
        table.entries[idx].source = Some(Arc::clone(&src));
        table.active_list.push(src);
        self.open_count.store(table.active_list.len(), Ordering::Release);
        id
    }

    /// Removes the source and discards whatever it still had queued; returns whether it existed.
    pub(super) fn close(&self, id: usize) -> bool {
        let Some((idx, epoch)) = decode_source_id(id) else {
            return false;
        };
        let mut table = self.slots.write().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = table.entries.get_mut(idx) else {
            return false;
        };
        if entry.epoch != epoch || entry.source.is_none() {
            return false;
        }
        entry.source = None;
        entry.epoch = entry.epoch.wrapping_add(1).max(1);
        table.free_list.push(idx);
        table.active_list.retain(|s| s.id != id);
        self.open_count.store(table.active_list.len(), Ordering::Release);
        true
    }

    pub(super) fn open_sources(&self) -> usize {
        self.open_count.load(Ordering::Acquire)
    }

    /// Queues whole interleaved frames; past two seconds of backlog the oldest frames are dropped and counted. Returns the frames accepted.
    pub(super) fn push(&self, id: usize, samples: &[f32]) -> u64 {
        let Some(src) = self.get_source(id) else {
            return 0;
        };
        let mut buf = src.lock_buf();
        let (frames, dropped) = Self::push_locked(&src, &mut buf, samples);
        drop(buf);
        self.after_push(frames, dropped);
        frames
    }

    /// Takes the source's starvation flag and lets `prepare` push any number of chunks, all under one hold of its queue lock so the mixer cannot starve it in between; returns whether the source exists.
    pub(super) fn push_checked(
        &self,
        id: usize,
        prepare: impl FnOnce(bool, &mut dyn FnMut(&[f32])),
    ) -> bool {
        let Some(src) = self.get_source(id) else {
            return false;
        };
        let mut buf = src.lock_buf();
        let starved = src.starved.swap(false, Ordering::AcqRel);
        let (mut total_frames, mut total_dropped) = (0u64, 0u64);
        prepare(starved, &mut |samples| {
            let (frames, dropped) = Self::push_locked(&src, &mut buf, samples);
            total_frames += frames;
            total_dropped += dropped;
        });
        drop(buf);
        self.after_push(total_frames, total_dropped);
        true
    }

    /// Appends the whole frames of `samples` to a locked source queue; returns `(frames accepted, oldest frames dropped)`.
    fn push_locked(src: &SourceSlot, buf: &mut SourceBuf, samples: &[f32]) -> (u64, u64) {
        let whole = samples.len() - samples.len() % src.channels;
        let dropped_samples = buf
            .ring
            .push_slice_bounded(&samples[..whole], src.cap_samples, src.channels);
        let dropped = dropped_samples / src.channels;
        if dropped > 0 {
            buf.pos = (buf.pos - dropped as f64).max(0.0);
        }
        src.queued_samples.store(buf.ring.len(), Ordering::Release);
        if src.running.load(Ordering::Acquire) && whole > 0 {
            buf.primed = true;
        }
        ((whole / src.channels) as u64, dropped as u64)
    }

    /// Under one hold of the source's queue lock, keeps the queued frames older than the caller's `owned` newest ones, discards those `owned` frames and lets `rebuild` push their replacement, passing how many of them the mixer already pulled; `None` when the source is gone.
    pub(super) fn rebuild_source_queue<R>(
        &self,
        id: usize,
        owned: u64,
        rebuild: impl FnOnce(u64, &mut dyn FnMut(&[f32])) -> R,
    ) -> Option<R> {
        let src = self.get_source(id)?;
        let mut buf = src.lock_buf();
        let queued = (buf.ring.len() / src.channels) as u64;
        let mut older = vec![0.0; queued.saturating_sub(owned) as usize * src.channels];
        buf.ring.copy_range(0, &mut older);
        buf.ring.clear();
        let (mut total_frames, mut total_dropped) = Self::push_locked(&src, &mut buf, &older);
        let result = rebuild(owned.saturating_sub(queued), &mut |samples| {
            let (frames, dropped) = Self::push_locked(&src, &mut buf, samples);
            total_frames += frames;
            total_dropped += dropped;
        });
        buf.primed = src.running.load(Ordering::Acquire) && !buf.ring.is_empty();
        drop(buf);
        self.after_push(total_frames, total_dropped);
        Some(result)
    }

    fn after_push(&self, frames: u64, dropped: u64) {
        if dropped > 0 {
            self.dropped_frames.fetch_add(dropped, Ordering::Relaxed);
        }
        if frames > 0 {
            if let Some(waker) = self.waker.get() {
                waker.unpark();
            }
        }
    }

    pub(super) fn queued_frames(&self, id: usize) -> Option<u64> {
        self.with_source(id, SourceSlot::queued_frames)
    }

    /// Discards the queued frames and returns how many there were.
    pub(super) fn clear(&self, id: usize) -> u64 {
        let Some(src) = self.get_source(id) else {
            return 0;
        };
        let mut buf = src.lock_buf();
        let frames = (buf.ring.len() / src.channels) as u64;
        buf.ring.clear();
        buf.pos = 0.0;
        buf.primed = false;
        buf.last_stereo = [0.0; BUS_CHANNELS];
        buf.fade_out_rem = 0;
        buf.fade_in_pos = SOURCE_FADE_FRAMES;
        buf.ring_epoch = buf.ring_epoch.wrapping_add(1);
        buf.ring_spans.clear();
        src.queued_samples.store(0, Ordering::Release);
        src.starved.store(false, Ordering::Release);
        src.fading_out.store(false, Ordering::Release);
        frames
    }

    /// A running source that runs dry is counted as an underrun; a stopped one plays out what it has queued and then goes idle.
    pub(super) fn set_running(&self, id: usize, running: bool) {
        let Some(src) = self.get_source(id) else {
            return;
        };
        let was_running = src.running.swap(running, Ordering::AcqRel);
        let mut buf = src.lock_buf();
        if running && !was_running {
            src.starved.store(false, Ordering::Release);
            buf.ring_epoch = buf.ring_epoch.wrapping_add(1);
            buf.ring_spans.clear();
        }
        buf.primed = running && !buf.ring.is_empty();
    }

    /// A paused source neither plays nor drains its queue until resumed, like a stopped WASAPI or XAudio2 voice.
    pub(super) fn set_paused(&self, id: usize, paused: bool) {
        self.with_source(id, |src| src.paused.store(paused, Ordering::Release));
    }

    /// Plays the source at `ratio` times its own rate, the XAudio2 frequency ratio; refuses non-finite or non-positive ratios.
    pub(super) fn set_speed(&self, id: usize, ratio: f32) -> bool {
        ratio.is_finite()
            && ratio > 0.0
            && self
                .with_source(id, |src| {
                    let step = f64::from(src.rate) * f64::from(ratio) / f64::from(BUS_RATE);
                    src.step_bits.store(step.to_bits(), Ordering::Relaxed);
                })
                .is_some()
    }

    pub(super) fn set_gain(&self, id: usize, gain: f32) -> bool {
        gain.is_finite()
            && self
                .with_source(id, |src| {
                    src.gain_bits.store(gain.to_bits(), Ordering::Relaxed);
                })
                .is_some()
    }

    /// Takes a stereo matrix laid out like `default_matrix`; refuses a wrong size or non-finite entries.
    pub(super) fn set_matrix(&self, id: usize, matrix: &[f32]) -> bool {
        if !matrix.iter().all(|m| m.is_finite()) {
            return false;
        }
        let Some(src) = self.get_source(id) else {
            return false;
        };
        if matrix.len() != src.channels * BUS_CHANNELS {
            return false;
        }
        let mut buf = src.lock_buf();
        buf.matrix.copy_from_slice(matrix);
        true
    }

    pub(super) fn set_master_gain(&self, gain: f32) -> bool {
        if !gain.is_finite() {
            return false;
        }
        self.master_gain_bits.store(gain.to_bits(), Ordering::Relaxed);
        true
    }

    /// Fills `out` with the next interleaved stereo bus frames and returns a meter window when one closes.
    pub(super) fn pull(&self, out: &mut [f32]) -> Option<MeterWindow> {
        out.fill(0.0);
        let mut output = self.output.lock().unwrap_or_else(|e| e.into_inner());
        let output = &mut *output;
        output.active_scratch.clear();
        output.pending_spans.clear();
        {
            let table = self.slots.read().unwrap_or_else(|e| e.into_inner());
            output.active_scratch.extend(table.active_list.iter().cloned());
        }
        let open = output.active_scratch.len();
        let mut active = 0;
        for src in &output.active_scratch {
            let (was_active, underran, span) = src.render(out);
            if was_active {
                active += 1;
            }
            if underran {
                output.meter.underruns += 1;
            }
            if let Some((start_off, end_off, epoch)) = span {
                output
                    .pending_spans
                    .push((Arc::clone(src), start_off, end_off, epoch));
            }
        }
        output.active_scratch.clear();
        let dropped = self.dropped_frames.swap(0, Ordering::Relaxed);
        output.meter.dropped_frames += dropped;
        let master = f32::from_bits(self.master_gain_bits.load(Ordering::Relaxed));
        let stats = output.limiter.process(out, master);
        output.meter.add(out, stats, active, open)
    }

    #[cfg(test)]
    fn meter_underruns(&self) -> u64 {
        self.output.lock().unwrap_or_else(|e| e.into_inner()).meter.underruns
    }

    #[cfg(test)]
    fn meter_clipped(&self) -> u64 {
        self.output.lock().unwrap_or_else(|e| e.into_inner()).meter.clipped
    }

    #[cfg(test)]
    fn meter_dropped_frames(&self) -> u64 {
        self.output.lock().unwrap_or_else(|e| e.into_inner()).meter.dropped_frames
            + self.dropped_frames.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    fn meter_frames(&self) -> u64 {
        self.output.lock().unwrap_or_else(|e| e.into_inner()).meter.frames
    }

    #[cfg(test)]
    fn source_active(&self, id: usize) -> bool {
        self.with_source(id, SourceSlot::active).unwrap_or(false)
    }
}

pub(super) static BUS: Mixer = Mixer::new();
static BUS_DEVICE: OnceLock<usize> = OnceLock::new();

fn bus_device() -> usize {
    *BUS_DEVICE.get_or_init(|| {
        let Some(api) = ensure_sdl_audio() else {
            tracing::warn!("audio bus: SDL audio is unavailable, all output is muted");
            return 0;
        };
        let spec = SdlAudioSpec {
            format: SDL_AUDIO_F32,
            channels: BUS_CHANNELS as c_int,
            freq: BUS_RATE as c_int,
        };
        let callback = bus_callback as unsafe extern "C" fn(*mut c_void, *mut c_void, c_int, c_int);
        let stream = unsafe {
            (api.open_audio_device_stream)(
                SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK,
                &spec,
                callback as *const c_void,
                ptr::null_mut(),
            )
        };
        if stream.is_null() {
            tracing::warn!("audio bus: SDL refused the playback device, all output is muted");
            return 0;
        }
        let queried_quantum = sdl_stream_device_quantum(stream);
        let device_quantum = queried_quantum
            .or_else(hint_device_sample_frames)
            .unwrap_or(FEEDER_MIN_QUANTUM_FRAMES);
        note_callback_quantum_frames(device_quantum as u64);
        let feeder = ensure_bus_feeder(device_quantum);
        let prime_target = feeder_reserve_frames(cushion_frames(BUS_RATE) as usize, device_quantum)
            .min(FEEDER_RING_FRAMES);
        feeder.wait_primed(prime_target, Duration::from_millis(20));
        let _ = unsafe { (api.resume_audio_stream_device)(stream) };
        tracing::info!(
            rate = BUS_RATE,
            channels = BUS_CHANNELS,
            device_quantum,
            "audio bus: opened the single SDL output stream"
        );
        stream as usize
    })
}

/// Registers a source on the process-wide bus, opening the one SDL device stream on first use; 0 means there is no audio output.
pub(super) fn open_output_source(channels: u16, sample_rate: u32) -> usize {
    if bus_device() == 0 {
        return 0;
    }
    let id = BUS.open(channels, sample_rate);
    tracing::info!(
        id,
        channels,
        sample_rate,
        sources = BUS.open_sources(),
        "audio bus: source opened"
    );
    id
}

pub(super) fn close_output_source(id: usize) {
    if id != 0 && BUS.close(id) {
        tracing::info!(id, sources = BUS.open_sources(), "audio bus: source closed");
    }
}

pub(super) fn signal_win32_event(handle: isize) {
    if handle == 0 || handle == -1 {
        return;
    }
    if let Some(addr) = crate::kernel_sync::resolve("SetEvent") {
        let set_event: unsafe extern "win64" fn(isize) -> i32 =
            unsafe { std::mem::transmute(addr) };
        let _ = unsafe { set_event(handle) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_pull_defaults_to_512_frames_but_respects_the_user() {
        assert_eq!(device_sample_frames_default(None), Some("512"));
        assert_eq!(device_sample_frames_default(Some("")), Some("512"));
        assert_eq!(device_sample_frames_default(Some("  ")), Some("512"));
        assert_eq!(device_sample_frames_default(Some("1024")), None);
    }

    fn pull(m: &Mixer, frames: usize) -> Vec<f32> {
        let mut out = vec![9.0; frames * BUS_CHANNELS];
        m.pull(&mut out);
        out
    }

    fn running(m: &Mixer, channels: u16, rate: u32) -> usize {
        let id = m.open(channels, rate);
        m.set_running(id, true);
        id
    }

    fn stereo(frames: usize, l: f32, r: f32) -> Vec<f32> {
        (0..frames).flat_map(|_| [l, r]).collect()
    }

    #[test]
    fn sources_get_distinct_ids_and_release_unregisters_them() {
        let m = Mixer::new();
        let (a, b) = (m.open(2, 48_000), m.open(1, 44_100));
        assert!(a != 0 && b != 0 && a != b);
        assert_eq!(m.open_sources(), 2);
        assert!(m.close(a));
        assert!(!m.close(a));
        assert_eq!(m.open_sources(), 1);
        assert_eq!(m.push(a, &[0.5, 0.5]), 0);
        assert_eq!(m.queued_frames(a), None);
        assert_eq!(m.queued_frames(b), Some(0));
    }

    #[test]
    fn released_source_stops_playing_immediately() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        m.push(id, &stereo(480, 0.5, 0.5));
        m.close(id);
        assert!(pull(&m, 480).iter().all(|s| *s == 0.0));
    }

    #[test]
    fn stopped_source_plays_out_its_queue_then_goes_idle_without_an_underrun() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        m.push(id, &stereo(100, 0.5, -0.5));
        m.set_running(id, false);
        let out = pull(&m, 200);
        assert!(out[..200].chunks_exact(2).all(|f| f == [0.5, -0.5]));
        assert!(out[200..].iter().all(|s| *s == 0.0));
        assert_eq!(m.queued_frames(id), Some(0));
        assert_eq!(m.meter_underruns(), 0);
        assert!(!m.source_active(id));
    }

    #[test]
    fn one_source_plays_once_at_unity_and_is_never_replayed() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        let input: Vec<f32> = (0..960).map(|i| (i as f32 * 0.013).sin() * 0.7).collect();
        m.push(id, &input);
        assert_eq!(pull(&m, 480), input);
        let last = [input[958], input[959]];
        for (k, f) in pull(&m, 480).chunks_exact(2).enumerate() {
            let g = SOURCE_FADE_FRAMES.saturating_sub(k + 1) as f32 / SOURCE_FADE_FRAMES as f32;
            assert_eq!(f, [last[0] * g, last[1] * g], "frame {k} is the declick tail, not replayed input");
        }
    }

    #[test]
    fn distinct_sources_sum_linearly_into_one_output() {
        let m = Mixer::new();
        let (a, b) = (running(&m, 2, 48_000), running(&m, 2, 48_000));
        m.push(a, &stereo(480, 0.25, 0.0));
        m.push(b, &stereo(480, 0.0, 0.5));
        assert!(pull(&m, 480).chunks_exact(2).all(|f| f == [0.25, 0.5]));
    }

    #[test]
    fn a_replacement_stream_does_not_stack_on_the_released_one() {
        let m = Mixer::new();
        let first = running(&m, 2, 48_000);
        m.push(first, &stereo(4800, 0.4, 0.4));
        pull(&m, 480);
        m.close(first);
        let second = running(&m, 2, 48_000);
        m.push(second, &stereo(480, 0.4, 0.4));
        assert!(pull(&m, 480).iter().all(|s| *s == 0.4));
    }

    #[test]
    fn lower_rate_sources_are_resampled_to_the_bus_rate() {
        let m = Mixer::new();
        let id = running(&m, 1, 24_000);
        m.set_matrix(id, &[1.0, 1.0]);
        m.push(id, &[0.5; 240]);
        let out = pull(&m, 478);
        assert!(out.iter().all(|s| (*s - 0.5).abs() < 1e-6));
        assert!(m.queued_frames(id).unwrap() <= 2);
    }

    #[test]
    fn gain_and_matrix_apply_once_and_bad_values_are_refused() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        assert!(m.set_gain(id, 0.5));
        assert!(m.set_matrix(id, &[0.0, 1.0, 1.0, 0.0]));
        assert!(!m.set_matrix(id, &[1.0, 0.0]));
        assert!(!m.set_matrix(id, &[f32::NAN, 0.0, 0.0, 1.0]));
        assert!(!m.set_gain(id, f32::INFINITY));
        assert!(!m.set_gain(id + 1, 1.0));
        m.push(id, &stereo(480, 0.8, 0.2));
        assert!(
            pull(&m, 480)
                .chunks_exact(2)
                .all(|f| (f[0] - 0.1).abs() < 1e-6 && (f[1] - 0.4).abs() < 1e-6)
        );
        assert!(m.set_master_gain(0.5));
        m.push(id, &stereo(480, 0.8, 0.2));
        assert!(
            pull(&m, 480)
                .chunks_exact(2)
                .all(|f| (f[0] - 0.05).abs() < 1e-6 && (f[1] - 0.2).abs() < 1e-6)
        );
    }

    #[test]
    fn paused_source_keeps_its_queue_and_resumes_where_it_stopped() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        m.push(id, &stereo(480, 0.5, 0.5));
        m.set_paused(id, true);
        assert!(pull(&m, 480).iter().all(|s| *s == 0.0));
        assert_eq!(m.queued_frames(id), Some(480));
        assert_eq!(m.meter_underruns(), 0);
        m.set_paused(id, false);
        assert!(pull(&m, 480).iter().all(|s| *s == 0.5));
        assert_eq!(m.queued_frames(id), Some(0));
    }

    #[test]
    fn speed_scales_the_playback_rate_and_refuses_bad_ratios() {
        let m = Mixer::new();
        let id = running(&m, 1, 48_000);
        m.set_matrix(id, &[1.0, 1.0]);
        let ramp: Vec<f32> = (0..400).map(|i| i as f32 / 400.0).collect();
        assert!(m.set_speed(id, 2.0));
        m.push(id, &ramp);
        let out = pull(&m, 100);
        assert_eq!(out[2 * 50], ramp[100]);
        assert_eq!(m.queued_frames(id), Some(200));
        assert!(!m.set_speed(id, 0.0));
        assert!(!m.set_speed(id, f32::NAN));
        assert!(!m.set_speed(id + 1, 1.0));
        assert!(m.set_speed(id, 1.0));
    }

    #[test]
    fn default_matrix_keeps_mono_constant_power_and_stereo_identity() {
        let mono = default_matrix(1);
        assert!((mono[0] * mono[0] + mono[1] * mono[1] - 1.0).abs() < 1e-6);
        assert_eq!(default_matrix(2), [1.0, 0.0, 0.0, 1.0]);
        let surround = default_matrix(6);
        assert_eq!(surround.len(), 12);
        assert_eq!((surround[3], surround[9]), (0.0, 0.0));
    }

    #[test]
    fn limiter_passes_in_range_audio_bit_exact() {
        let mut l = Limiter { reduction: 0.0 };
        let mut mix: Vec<f32> = (0..960).map(|i| (i as f32 * 0.01).sin() * 0.99).collect();
        let before = mix.clone();
        let stats = l.process(&mut mix, 1.0);
        assert_eq!(mix, before);
        assert_eq!(
            (stats.clipped, stats.non_finite, stats.min_gain),
            (0, 0, 1.0)
        );
    }

    #[test]
    fn limiter_bounds_overs_counts_them_and_recovers_to_unity() {
        let mut l = Limiter { reduction: 0.0 };
        let mut mix = vec![2.5, -3.0, f32::NAN, f32::INFINITY, 0.25, 1.0];
        let stats = l.process(&mut mix, 1.0);
        assert!(mix.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        assert_eq!((stats.clipped, stats.non_finite, stats.peak), (2, 2, 3.0));
        assert!((mix[1] + 1.0).abs() < 1e-6);
        assert!(stats.min_gain < 0.34);
        let mut quiet = vec![0.5; BUS_RATE as usize * 2];
        let stats = l.process(&mut quiet, 1.0);
        assert_eq!(stats.clipped, 0);
        assert_eq!(l.reduction, 0.0);
        assert!(quiet.iter().all(|s| *s <= 0.5));
    }

    #[test]
    fn many_full_scale_sources_stay_inside_full_scale_and_are_counted() {
        let m = Mixer::new();
        let ids: Vec<usize> = (0..16).map(|_| running(&m, 2, 48_000)).collect();
        for id in &ids {
            m.push(*id, &stereo(480, 1.0, -1.0));
        }
        let out = pull(&m, 480);
        assert!(out.iter().all(|s| s.abs() <= 1.0));
        assert_eq!(m.meter_clipped(), 960);
    }

    #[test]
    fn underrun_is_counted_once_per_starvation_while_running() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        pull(&m, 480);
        assert_eq!(
            m.meter_underruns(),
            0,
            "a source that never got data has not underrun"
        );
        m.push(id, &stereo(100, 0.1, 0.1));
        pull(&m, 480);
        pull(&m, 480);
        assert_eq!(m.meter_underruns(), 1);
        m.push(id, &stereo(100, 0.1, 0.1));
        pull(&m, 480);
        assert_eq!(m.meter_underruns(), 2);
    }

    #[test]
    fn backlog_past_two_seconds_drops_the_oldest_frames_and_counts_them() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        m.push(id, &stereo(96_000, 0.1, 0.1));
        m.push(id, &stereo(100, 0.2, 0.2));
        assert_eq!(m.queued_frames(id), Some(96_000));
        assert_eq!(m.meter_dropped_frames(), 100);
    }

    #[test]
    fn meter_closes_one_window_per_second_of_bus_audio() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        let _idle = m.open(2, 48_000);
        let mut windows = Vec::new();
        for _ in 0..100 {
            m.push(id, &stereo(480, 0.5, -0.25));
            let mut out = vec![0.0; 960];
            windows.extend(m.pull(&mut out));
        }
        assert_eq!(windows.len(), 1);
        let w = windows[0];
        assert_eq!(w.frames, 48_000);
        assert_eq!(
            (w.peak, w.clipped, w.underruns, w.dropped_frames),
            (0.5, 0, 0, 0)
        );
        assert_eq!((w.active_sources, w.open_sources), (1, 2));
        assert_eq!(w.min_gain, 1.0);
        let text = w.to_string();
        assert!(
            text.starts_with(
                "peak -6.0 dBFS (0.500) rms -8.1 dBFS clipped 0 limit 0.0 dB sources 1/2"
            ),
            "{text}"
        );
    }

    #[test]
    fn silent_sourceless_windows_are_not_reported() {
        let m = Mixer::new();
        let mut out = vec![0.0; BUS_RATE as usize * 2];
        let w = m.pull(&mut out).expect("window closes");
        assert!(!w.reportable());
        assert_eq!(w.frames, u64::from(BUS_RATE));
        assert_eq!(m.meter_frames(), 0);
    }

    fn ready_then_starve(channels: u16, rate: u32, queued: usize) -> u64 {
        let m = Mixer::new();
        let id = running(&m, channels, rate);
        m.push(id, &vec![0.25; queued * usize::from(channels)]);
        let ready = m.ready_frames(4_096).expect("a primed running source");
        pull(&m, ready as usize);
        assert!(!m.take_starved(id), "{rate} Hz x{channels}: ready_frames overestimated");
        assert_eq!(m.meter_underruns(), 0);
        pull(&m, 1);
        assert!(m.take_starved(id), "{rate} Hz x{channels}: ready_frames underestimated");
        ready
    }

    #[test]
    fn ready_frames_matches_render_without_starving() {
        let m = Mixer::new();
        assert_eq!(m.ready_frames(4_096), None);
        let id = running(&m, 1, 24_000);
        assert_eq!(m.ready_frames(4_096), None, "an empty source is not primed");
        m.push(id, &[0.5; 240]);
        assert_eq!(m.ready_frames(4_096), Some(479));
        m.set_paused(id, true);
        assert_eq!(m.ready_frames(4_096), None);
        m.set_paused(id, false);
        m.set_running(id, false);
        assert_eq!(m.ready_frames(4_096), None);
        assert_eq!(ready_then_starve(1, 24_000, 240), 479);
        assert_eq!(ready_then_starve(2, 48_000, 480), 480);
        assert_eq!(ready_then_starve(2, 48_000, 1), 1);
        let inexact = ready_then_starve(1, 44_100, 441);
        assert!((478..=480).contains(&inexact), "{inexact}");
        ready_then_starve(1, 16_000, 160);
    }

    #[test]
    fn ready_frames_is_the_minimum_over_running_primed_sources() {
        let m = Mixer::new();
        let (a, b) = (running(&m, 2, 48_000), running(&m, 2, 48_000));
        let _idle = running(&m, 2, 48_000);
        m.push(a, &stereo(480, 0.1, 0.1));
        m.push(b, &stereo(120, 0.1, 0.1));
        assert_eq!(m.ready_frames(4_096), Some(120));
    }

    #[test]
    fn ready_frames_is_bounded_by_limit_for_slow_speeds() {
        let m = Mixer::new();
        assert_eq!(m.ready_frames(0), None);
        let id = running(&m, 2, 48_000);
        m.push(id, &stereo(480, 0.1, 0.1));
        assert_eq!(m.ready_frames(256), Some(256), "exact-grid path");
        assert_eq!(m.ready_frames(0), Some(0));
        assert!(m.set_speed(id, 0.00001));
        assert_eq!(m.ready_frames(256), Some(256), "replay path");
        assert_eq!(frames_before_starving(0.0, 1e-9, 2, 256), 256);
        assert_eq!(frames_before_starving(0.0, 1.0, 480, 0), 0);
    }

    #[test]
    fn ready_frames_counts_the_pending_fade_out() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        m.push(id, &stereo(100, 0.5, 0.5));
        pull(&m, 164);
        assert_eq!(m.ready_frames(4_096), Some(0), "a source that ran dry gives nothing until its sound goes on: no silence is mixed ahead for it");
        m.push(id, &stereo(256, 0.5, 0.5));
        let rem = (SOURCE_FADE_FRAMES - 64) as u64;
        assert_eq!(m.ready_frames(4_096), Some(rem + 256));
        assert!(m.take_starved(id));
        pull(&m, (rem + 256) as usize);
        assert!(!m.take_starved(id));
        pull(&m, 1);
        assert!(m.take_starved(id));
    }

    #[test]
    fn mid_chunk_underrun_fades_out_and_recovers_without_step_pop() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        m.push(id, &stereo(100, 0.5, 0.5));
        let first = pull(&m, 256);
        assert!(first[..200].iter().all(|s| *s == 0.5), "pre-underrun audio is bit-exact");
        let fade_end = 2 * (100 + SOURCE_FADE_FRAMES - 1);
        assert_eq!(first[fade_end], 0.0);
        assert!(first[fade_end..].iter().all(|s| *s == 0.0));
        assert_eq!(m.meter_underruns(), 1);
        m.push(id, &stereo(256, 0.5, 0.5));
        let second = pull(&m, 256);
        assert!(second[2 * (SOURCE_FADE_FRAMES - 1)..].iter().all(|s| *s == 0.5));
        let left: Vec<f32> = first.iter().chain(&second).step_by(2).copied().collect();
        let max_step = left.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max);
        assert!(max_step <= 0.5 / SOURCE_FADE_FRAMES as f32 + 1e-6, "{max_step}");
        assert_eq!(m.meter_underruns(), 1);
    }

    #[test]
    fn stopping_mid_fade_still_finishes_the_ramp() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        m.push(id, &stereo(10, 0.5, 0.5));
        pull(&m, 20);
        m.set_running(id, false);
        let tail = pull(&m, SOURCE_FADE_FRAMES);
        assert!(tail[0] > 0.0 && tail[0] < 0.5);
        assert_eq!(tail[2 * (SOURCE_FADE_FRAMES - 11)], 0.0);
        assert!(pull(&m, 16).iter().all(|s| *s == 0.0));
        assert!(m.with_source(id, |s| !s.fading_out.load(Ordering::Acquire)).unwrap());
    }

    #[test]
    fn a_non_finite_last_frame_is_not_stretched_into_a_fade() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        m.push(id, &[f32::NAN, f32::INFINITY]);
        assert!(pull(&m, 256).iter().all(|s| *s == 0.0));
        assert_eq!(m.output.lock().unwrap().meter.non_finite, 2);
        assert_eq!(m.meter_underruns(), 1);
    }

    #[test]
    fn paced_source_frames_tracks_published_multi_spans_without_double_counting() {
        let m = Mixer::new();
        let mut published = 0u64;
        pull(&m, 2_784);
        m.commit_published(published, 2_784);
        published += 2_784;
        let id = running(&m, 2, 48_000);
        assert_eq!(m.paced_source_frames(id, || (0, published)), Some((0, 0)));
        m.push(id, &stereo(288, 0.5, 0.5));
        assert_eq!(m.paced_source_frames(id, || (0, published)), Some((288, 0)));
        pull(&m, 288);
        assert_eq!(
            m.paced_source_frames(id, || (0, published)),
            Some((0, 0)),
            "unpublished frames must not be credited before ring publication"
        );
        m.commit_published(published, 288);
        published += 288;
        assert_eq!(
            m.paced_source_frames(id, || (0, published)),
            Some((0, 288)),
            "preceding silence does not count"
        );
        pull(&m, 128);
        m.commit_published(published, 128);
        published += 128;
        m.push(id, &stereo(256, 0.5, 0.5));
        pull(&m, 256);
        m.commit_published(published, 256);
        published += 256;
        assert_eq!(
            m.paced_source_frames(id, || (2_784, published)),
            Some((0, 288 + 256)),
            "two live spans separated by a gap must both count without counting the gap"
        );
        assert_eq!(
            m.paced_source_frames(id, || (2_784 + 100, published)),
            Some((0, 188 + 256))
        );
        assert_eq!(m.paced_source_frames(id, || (published, published)), Some((0, 0)));
        assert_eq!(m.paced_source_frames(id + 1, || (0, published)), None);
        m.clear(id);
        assert_eq!(m.paced_source_frames(id, || (0, published)), Some((0, 0)));
    }

    #[test]
    fn clear_or_restart_between_pull_and_commit_discards_stale_pending_spans() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        m.push(id, &stereo(256, 0.5, 0.5));
        pull(&m, 256);
        m.clear(id);
        m.commit_published(0, 256);
        assert_eq!(
            m.paced_source_frames(id, || (0, 256)),
            Some((0, 0)),
            "pre-reset span must not survive clear"
        );
        m.push(id, &stereo(256, 0.5, 0.5));
        pull(&m, 256);
        m.set_running(id, false);
        m.set_running(id, true);
        m.commit_published(256, 256);
        assert_eq!(
            m.paced_source_frames(id, || (0, 512)),
            Some((0, 0)),
            "pre-restart span must not survive stop+start"
        );
        m.push(id, &stereo(256, 0.5, 0.5));
        pull(&m, 256);
        m.commit_published(512, 256);
        let cap = m.output.lock().unwrap().pending_spans.capacity();
        assert!(cap > 0, "pending_spans buffer must retain capacity across commits");
        for i in 0..32u64 {
            m.push(id, &stereo(256, 0.5, 0.5));
            pull(&m, 256);
            m.commit_published(768 + i * 256, 256);
            assert_eq!(m.output.lock().unwrap().pending_spans.capacity(), cap);
        }
    }

    #[test]
    fn push_checked_consumes_starved_and_pushes_under_one_lock() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        m.push(id, &stereo(100, 0.1, 0.1));
        pull(&m, 480);
        let src = m.get_source(id).expect("open source");
        let mut seen = None;
        assert!(m.push_checked(id, |starved, push| {
            seen = Some(starved);
            assert!(src.buf.try_lock().is_err(), "the queue stays locked across prepare");
            push(&stereo(10, 0.2, 0.2));
            push(&[0.2, 0.2, 0.2]);
            push(&stereo(5, 0.2, 0.2));
        }));
        assert_eq!(seen, Some(true));
        assert_eq!(m.queued_frames(id), Some(16));
        assert!(!m.take_starved(id));
        assert_eq!(m.ready_frames(4_096), Some(16), "push_checked primes a running source");
        assert!(m.push_checked(id, |starved, _| seen = Some(starved)));
        assert_eq!(seen, Some(false));
        let big = running(&m, 2, 48_000);
        assert!(m.push_checked(big, |_, push| {
            push(&stereo(96_000, 0.1, 0.1));
            push(&stereo(100, 0.1, 0.1));
        }));
        assert_eq!(m.meter_dropped_frames(), 100);
        m.close(big);
        assert!(!m.push_checked(big, |_, _| panic!("a stale id never prepares")));
        assert!(!m.push_checked(big + 1, |_, _| panic!("an unknown id never prepares")));
    }

    #[test]
    fn rebuild_source_queue_replaces_owned_frames_from_the_pull_cursor_under_one_lock() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        let marked = |values: &[f32]| values.iter().flat_map(|&v| [v, v]).collect::<Vec<f32>>();
        let left = |out: Vec<f32>| out.chunks_exact(2).map(|f| f[0]).collect::<Vec<f32>>();
        let ramp: Vec<f32> = (0..10).map(|i| i as f32 / 100.0).collect();
        m.push(id, &marked(&ramp));
        assert_eq!(left(pull(&m, 3)), ramp[..3]);
        let src = m.get_source(id).expect("open source");
        let consumed = m.rebuild_source_queue(id, 9, |consumed, push| {
            assert!(src.buf.try_lock().is_err(), "the queue stays locked across the rebuild");
            push(&marked(&[0.5, 0.51]));
            consumed
        });
        assert_eq!(consumed, Some(2), "9 owned frames minus the 7 still queued were already pulled");
        assert_eq!(left(pull(&m, 2)), [0.5, 0.51]);
        m.push(id, &marked(&ramp));
        let consumed = m.rebuild_source_queue(id, 4, |consumed, push| {
            push(&marked(&[0.7]));
            consumed
        });
        assert_eq!(consumed, Some(0));
        assert_eq!(m.queued_frames(id), Some(7), "the 6 frames older than the owned ones stay queued");
        let mut expected = ramp[..6].to_vec();
        expected.push(0.7);
        assert_eq!(left(pull(&m, 7)), expected);
        m.close(id);
        assert_eq!(m.rebuild_source_queue(id, 0, |_, _| panic!("a stale id never rebuilds")), None::<()>);
    }

    #[test]
    fn take_starved_is_set_once_per_starvation() {
        let m = Mixer::new();
        let id = running(&m, 2, 48_000);
        assert!(!m.take_starved(id));
        m.push(id, &stereo(100, 0.1, 0.1));
        pull(&m, 480);
        assert!(m.take_starved(id));
        assert!(!m.take_starved(id));
        pull(&m, 480);
        assert!(!m.take_starved(id), "an unprimed source does not starve again");
        m.push(id, &stereo(100, 0.1, 0.1));
        pull(&m, 480);
        m.clear(id);
        assert!(!m.take_starved(id), "clear drops a stale starvation");
        assert!(!m.take_starved(id + 1));
    }

    #[test]
    fn push_unparks_the_registered_waker() {
        let m = Arc::new(Mixer::new());
        let id = running(&m, 2, 48_000);
        m.set_waker(std::thread::current());
        let pusher = Arc::clone(&m);
        let helper = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            pusher.push(id, &stereo(10, 0.1, 0.1));
        });
        let start = Instant::now();
        std::thread::park_timeout(Duration::from_secs(5));
        let elapsed = start.elapsed();
        helper.join().expect("pusher panicked");
        assert!(elapsed < Duration::from_secs(1), "{elapsed:?}");
    }

    #[test]
    fn mixer_slot_reuse_rejects_stale_ids() {
        let m = Mixer::new();
        let first = m.open(2, 48_000);
        assert!(m.close(first));
        let second = m.open(2, 48_000);
        assert_ne!(first, second);
        assert_eq!(m.push(first, &[0.5, 0.5]), 0);
        assert_eq!(m.queued_frames(first), None);
        assert!(!m.set_gain(first, 0.5));
        assert_eq!(m.push(second, &[0.5, 0.5]), 1);
        assert_eq!(m.queued_frames(second), Some(1));
    }

    #[test]
    fn mixer_concurrent_push_and_pull_preserves_samples() {
        let m = Arc::new(Mixer::new());
        let id = running(&m, 2, 48_000);
        let prod_m = Arc::clone(&m);
        let total_frames = 4_800usize;
        let producer = std::thread::spawn(move || {
            for chunk in 0..(total_frames / 120) {
                let mut data = Vec::with_capacity(240);
                for i in 0..120 {
                    let v = ((chunk * 120 + i) % 100) as f32 / 200.0;
                    data.push(v);
                    data.push(-v);
                }
                prod_m.push(id, &data);
                std::thread::yield_now();
            }
        });
        let mut collected = Vec::with_capacity(total_frames * 2);
        let deadline = Instant::now() + Duration::from_secs(2);
        while collected.len() < total_frames * 2 && Instant::now() < deadline {
            let mut out = [0.0f32; 240];
            m.pull(&mut out);
            for frame in out.chunks_exact(2) {
                if frame != [0.0, 0.0] || !collected.is_empty() {
                    collected.extend_from_slice(frame);
                    if collected.len() == total_frames * 2 {
                        break;
                    }
                }
            }
        }
        producer.join().expect("producer panicked");
        assert!(collected.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        assert!(collected.iter().any(|s| *s != 0.0));
    }
}
