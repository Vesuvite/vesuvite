use super::*;
use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};

impl Drop for WasapiState {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        if let Ok(mut inner) = self.inner.lock() {
            close_output_source(std::mem::take(&mut inner.stream));
        }
    }
}

const SHARE_MODE_SHARED: u32 = 0;
const BUFFERFLAGS_SILENT: u32 = 0x2;

fn wasapi_buffer_frames(sample_rate: u32, hns_buffer_duration: i64) -> Result<u32, i32> {
    let dur_100ns = hns_buffer_duration.max(200_000) as u64;
    let frames = ((u64::from(sample_rate) * dur_100ns) / 10_000_000).max(480);
    if frames > u64::from(sample_rate) * SOURCE_FIFO_SECONDS as u64 {
        return Err(AUDCLNT_E_BUFFER_SIZE_ERROR);
    }
    Ok(frames as u32)
}

pub(super) fn wasapi_queued_frames(inner: &WasapiInner, bus: &Mixer) -> u32 {
    let queued = bus.queued_frames(inner.stream).unwrap_or(0);
    queued.min(u64::from(inner.buffer_frames)) as u32
}

fn wasapi_set_playing(bus: &Mixer, stream: usize, playing: bool) {
    bus.set_running(stream, playing);
    bus.set_paused(stream, !playing);
}

/// Hands out `frames` of staging, refusing what the not-yet-played backlog leaves no room for.
pub(super) fn wasapi_grant(
    inner: &mut WasapiInner,
    bus: &Mixer,
    frames: u32,
) -> Result<*mut u8, i32> {
    let free = inner
        .buffer_frames
        .saturating_sub(wasapi_queued_frames(inner, bus));
    if frames > free {
        return Err(AUDCLNT_E_BUFFER_TOO_LARGE);
    }
    let need = frames as usize * inner.format.frame_bytes();
    if inner.staging.len() < need {
        inner.staging.resize(need, 0);
    }
    Ok(inner.staging.as_mut_ptr())
}

/// Decodes `frames` of staging (or silence) onto the bus and counts them written; `frames` must not exceed the grant.
pub(super) fn wasapi_commit(
    state: &WasapiState,
    inner: &mut WasapiInner,
    bus: &Mixer,
    frames: u32,
    silent: bool,
) {
    if frames == 0 {
        return;
    }
    let format = inner.format;
    let sample_count = frames as usize * usize::from(format.channels);
    inner.decode_scratch.clear();
    inner.decode_scratch.reserve(sample_count);
    if silent {
        inner.decode_scratch.resize(sample_count, 0.0);
    } else {
        let bytes = frames as usize * format.frame_bytes();
        format.decode_into(&inner.staging[..bytes], &mut inner.decode_scratch);
    }
    state
        .frames_written
        .fetch_add(u64::from(frames), Ordering::Release);
    if inner.stream != 0 {
        bus.push(inner.stream, &inner.decode_scratch);
    }
}

/// Frames the device has actually played: everything written minus what is still queued.
pub(super) fn wasapi_position(state: &WasapiState, bus: &Mixer) -> u64 {
    let Ok(inner) = state.inner.lock() else {
        return state.frames_written.load(Ordering::Acquire);
    };
    let written = state.frames_written.load(Ordering::Acquire);
    written.saturating_sub(bus.queued_frames(inner.stream).unwrap_or(0))
}

pub(super) static AUDIO_CLIENT_VTBL: AudioClientVtbl = AudioClientVtbl {
    query_interface: ac_qi,
    add_ref: ac_add_ref,
    release: ac_release,
    initialize: ac_initialize,
    get_buffer_size: ac_get_buffer_size,
    get_stream_latency: ac_get_stream_latency,
    get_current_padding: ac_get_current_padding,
    is_format_supported: ac_is_format_supported,
    get_mix_format: ac_get_mix_format,
    get_device_period: ac_get_device_period,
    start: ac_start,
    stop: ac_stop,
    reset: ac_reset,
    set_event_handle: ac_set_event_handle,
    get_service: ac_get_service,
    is_offload_capable: ac_is_offload_capable,
    set_client_properties: ac_set_client_properties,
    get_buffer_size_limits: ac_get_buffer_size_limits,
    get_shared_mode_engine_period: ac_get_shared_mode_engine_period,
    get_current_shared_mode_engine_period: ac_get_current_shared_mode_engine_period,
    initialize_shared_audio_stream: ac_initialize_shared_audio_stream,
};

pub(super) unsafe extern "win64" fn ac_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || is_audio_client_iid(&id) {
            unsafe {
                *ppv = this;
                ac_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

pub(super) unsafe extern "win64" fn ac_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn ac_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut AudioClientObj) });
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn ac_initialize(
    this: *mut c_void,
    _share_mode: u32,
    _stream_flags: u32,
    hns_buffer_duration: i64,
    _hns_periodicity: i64,
    p_format: *const WaveFormatEx,
    _session_guid: *const [u8; 16],
) -> i32 {
    if p_format.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let fmt = match unsafe { read_wave_format(p_format) } {
        Ok(fmt) => fmt,
        Err(err) => {
            tracing::warn!(?err, "IAudioClient::Initialize: unsupported wave format");
            return AUDCLNT_E_UNSUPPORTED_FORMAT;
        }
    };
    let buffer_frames = match wasapi_buffer_frames(fmt.sample_rate, hns_buffer_duration) {
        Ok(frames) => frames,
        Err(hr) => return hr,
    };
    let Ok(mut inner) = obj.state.inner.lock() else {
        return E_FAIL;
    };
    if inner.stream != 0 {
        return AUDCLNT_E_ALREADY_INITIALIZED;
    }
    let stream = open_output_source(fmt.pcm.channels, fmt.sample_rate);
    BUS.set_paused(stream, true);
    tracing::debug!(share_mode = _share_mode, stream_flags = _stream_flags, hns_buffer_duration, ?fmt, buffer_frames, stream, "IAudioClient::Initialize");
    inner.stream = stream;
    inner.sample_rate = fmt.sample_rate;
    inner.format = fmt.pcm;
    inner.buffer_frames = buffer_frames;
    inner.staging.clear();
    inner
        .staging
        .resize(buffer_frames as usize * fmt.pcm.frame_bytes(), 0);
    inner.decode_scratch.clear();
    inner
        .decode_scratch
        .reserve(buffer_frames as usize * usize::from(fmt.pcm.channels));
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_buffer_size(this: *mut c_void, p_frames: *mut u32) -> i32 {
    if p_frames.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let frames = obj
        .state
        .inner
        .lock()
        .map(|i| i.buffer_frames)
        .unwrap_or(960);
    unsafe { *p_frames = frames };
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_stream_latency(_this: *mut c_void, phns: *mut i64) -> i32 {
    if phns.is_null() {
        return E_POINTER;
    }
    unsafe { *phns = 100_000 };
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_current_padding(this: *mut c_void, p_padding: *mut u32) -> i32 {
    if p_padding.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let padding = obj
        .state
        .inner
        .lock()
        .map(|inner| wasapi_queued_frames(&inner, &BUS))
        .unwrap_or(0);
    unsafe { *p_padding = padding };
    S_OK
}

pub(super) unsafe extern "win64" fn ac_is_format_supported(
    this: *mut c_void,
    share_mode: u32,
    p_format: *const WaveFormatEx,
    pp_closest: *mut *mut WaveFormatEx,
) -> i32 {
    if p_format.is_null() {
        return E_POINTER;
    }
    if !pp_closest.is_null() {
        unsafe { *pp_closest = ptr::null_mut() };
    }
    match unsafe { read_wave_format(p_format) } {
        Ok(_) => S_OK,
        Err(FormatError::Unsupported) if share_mode == SHARE_MODE_SHARED && !pp_closest.is_null() => {
            match unsafe { ac_get_mix_format(this, pp_closest) } {
                S_OK => S_FALSE,
                hr => hr,
            }
        }
        Err(_) => AUDCLNT_E_UNSUPPORTED_FORMAT,
    }
}

pub(super) unsafe extern "win64" fn ac_get_mix_format(
    _this: *mut c_void,
    pp_format: *mut *mut WaveFormatEx,
) -> i32 {
    if pp_format.is_null() {
        return E_POINTER;
    }
    let mem = unsafe { libc::malloc(std::mem::size_of::<WaveFormatExtensible>()) };
    if mem.is_null() {
        return E_POINTER;
    }
    let fmt = WaveFormatExtensible {
        format: WaveFormatEx {
            w_format_tag: 0xFFFE,
            n_channels: 2,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 48_000 * 8,
            n_block_align: 8,
            w_bits_per_sample: 32,
            cb_size: 22,
        },
        valid_bits_per_sample: 32,
        dw_channel_mask: 0x3,
        sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
    };
    unsafe {
        ptr::write_unaligned(mem as *mut WaveFormatExtensible, fmt);
        *pp_format = mem.cast();
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_device_period(
    _this: *mut c_void,
    p_default: *mut i64,
    p_min: *mut i64,
) -> i32 {
    if !p_default.is_null() {
        unsafe { *p_default = 100_000 };
    }
    if !p_min.is_null() {
        unsafe { *p_min = 30_000 };
    }
    S_OK
}

static PACER_SPAWN_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "audio", "pacer_spawn_failed").what("audio pacer thread spawn failures");

#[cfg(test)]
thread_local! {
    static FAIL_PACER_SPAWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Spawns a pacer thread, counting and warning on failure; callers cache the outcome so a failed pacer is never silently retried.
pub(super) fn spawn_pacer_thread(
    name: &str,
    body: impl FnOnce() + Send + 'static,
) -> std::io::Result<JoinHandle<()>> {
    #[cfg(test)]
    if FAIL_PACER_SPAWN.with(|c| c.replace(false)) {
        let err = std::io::Error::other("injected pacer spawn failure");
        note_pacer_spawn_failed(name, &err);
        return Err(err);
    }
    std::thread::Builder::new()
        .name(name.to_owned())
        .spawn(body)
        .inspect_err(|err| note_pacer_spawn_failed(name, err))
}

fn note_pacer_spawn_failed(name: &str, err: &std::io::Error) {
    let nth = PACER_SPAWN_FAILED.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(name, nth, %err, "audio pacer thread spawn failed");
    }
}

pub(super) unsafe extern "win64" fn ac_start(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let event_handle = obj.state.event_handle.load(Ordering::Acquire);
    tracing::debug!(event_handle, "IAudioClient::Start");
    if event_handle != 0 && !ensure_wasapi_event_pacer(&obj.state) {
        return E_OUTOFMEMORY;
    }
    obj.state.running.store(true, Ordering::Release);
    if let Ok(inner) = obj.state.inner.lock() {
        wasapi_set_playing(&BUS, inner.stream, true);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_stop(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    obj.state.running.store(false, Ordering::Release);
    if let Ok(inner) = obj.state.inner.lock() {
        wasapi_set_playing(&BUS, inner.stream, false);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_reset(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    if let Ok(inner) = obj.state.inner.lock() {
        BUS.clear(inner.stream);
        obj.state.frames_written.store(0, Ordering::Release);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_set_event_handle(this: *mut c_void, handle: isize) -> i32 {
    tracing::debug!(handle, "IAudioClient::SetEventHandle");
    let obj = unsafe { &*(this as *const AudioClientObj) };
    obj.state.event_handle.store(handle, Ordering::Release);
    if handle != 0 && obj.state.running.load(Ordering::Acquire) && !ensure_wasapi_event_pacer(&obj.state) {
        return E_OUTOFMEMORY;
    }
    S_OK
}

/// True when the pacer thread is running; one caller attempts the spawn while concurrent callers wait, and its outcome (a failure included) is cached for every later call.
pub(super) fn ensure_wasapi_event_pacer(state: &Arc<WasapiState>) -> bool {
    *state.pacer_ready.get_or_init(|| spawn_wasapi_pacer(state))
}

fn spawn_wasapi_pacer(state: &Arc<WasapiState>) -> bool {
    let weak: Weak<WasapiState> = Arc::downgrade(state);
    let (sample_rate, buffer_frames) = state
        .inner
        .lock()
        .map(|i| (i.sample_rate, u64::from(i.buffer_frames)))
        .unwrap_or((48_000, 960));
    let period_frames = (u64::from(sample_rate) / 100).max(1);
    let mut pacer = CushionPacer::new(
        Duration::from_millis(10),
        period_frames,
        buffer_frames.max(1),
        Instant::now(),
    );
    spawn_pacer_thread("wasapi-pacer", move || {
        loop {
            let Some(st) = weak.upgrade() else {
                break;
            };
            if st.closed.load(Ordering::Acquire) {
                break;
            }
            if st.running.load(Ordering::Acquire) {
                let queued = st
                    .inner
                    .lock()
                    .ok()
                    .filter(|inner| inner.stream != 0)
                    .map(|inner| u64::from(wasapi_queued_frames(&inner, &BUS)))
                    .unwrap_or(buffer_frames.saturating_sub(1));
                let h = st.event_handle.load(Ordering::Acquire);
                if pacer.step(Instant::now(), queued) && h != 0 {
                    signal_win32_event(h);
                }
            } else {
                pacer.idle(Instant::now());
            }
            drop(st);
            sleep_until(pacer.deadline());
        }
    })
    .is_ok()
}

pub(super) unsafe extern "win64" fn ac_is_offload_capable(
    _this: *mut c_void,
    _category: u32,
    pb_offload: *mut i32,
) -> i32 {
    if !pb_offload.is_null() {
        unsafe { *pb_offload = 0 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_set_client_properties(
    _this: *mut c_void,
    _props: *const c_void,
) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_buffer_size_limits(
    _this: *mut c_void,
    _p_format: *const WaveFormatEx,
    _event_driven: i32,
    phns_min: *mut i64,
    phns_max: *mut i64,
) -> i32 {
    if !phns_min.is_null() {
        unsafe { *phns_min = 30_000 };
    }
    if !phns_max.is_null() {
        unsafe { *phns_max = 1_000_000 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_shared_mode_engine_period(
    _this: *mut c_void,
    _p_format: *const WaveFormatEx,
    p_default: *mut u32,
    p_fundamental: *mut u32,
    p_min: *mut u32,
    p_max: *mut u32,
) -> i32 {
    if !p_default.is_null() {
        unsafe { *p_default = 480 };
    }
    if !p_fundamental.is_null() {
        unsafe { *p_fundamental = 480 };
    }
    if !p_min.is_null() {
        unsafe { *p_min = 480 };
    }
    if !p_max.is_null() {
        unsafe { *p_max = 480 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_current_shared_mode_engine_period(
    this: *mut c_void,
    pp_format: *mut *mut WaveFormatEx,
    p_current: *mut u32,
) -> i32 {
    if !pp_format.is_null() {
        let hr = unsafe { ac_get_mix_format(this, pp_format) };
        if hr != S_OK {
            return hr;
        }
    }
    if !p_current.is_null() {
        unsafe { *p_current = 480 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_initialize_shared_audio_stream(
    this: *mut c_void,
    stream_flags: u32,
    period_in_frames: u32,
    p_format: *const WaveFormatEx,
    session_guid: *const [u8; 16],
) -> i32 {
    let dur = (period_in_frames.max(480) as i64) * 10_000_000 / 48_000;
    unsafe { ac_initialize(this, 0, stream_flags, dur, 0, p_format, session_guid) }
}

pub(super) unsafe extern "win64" fn ac_get_service(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if riid.is_null() {
        unsafe { *ppv = ptr::null_mut() };
        return E_NOINTERFACE;
    }
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let id = unsafe { *riid };
    if id == IID_IAUDIO_RENDER_CLIENT {
        let rc = Box::new(AudioRenderClientObj {
            vtbl: &AUDIO_RENDER_CLIENT_VTBL,
            refs: AtomicU32::new(1),
            state: Arc::clone(&obj.state),
            granted: Mutex::new(None),
        });
        unsafe { *ppv = Box::into_raw(rc).cast() };
        S_OK
    } else if id == IID_IAUDIO_CLOCK {
        let clk = Box::new(AudioClockObj {
            vtbl: &AUDIO_CLOCK_VTBL,
            refs: AtomicU32::new(1),
            state: Arc::clone(&obj.state),
        });
        unsafe { *ppv = Box::into_raw(clk).cast() };
        S_OK
    } else {
        unsafe { *ppv = ptr::null_mut() };
        E_NOINTERFACE
    }
}

pub(super) static AUDIO_RENDER_CLIENT_VTBL: AudioRenderClientVtbl = AudioRenderClientVtbl {
    query_interface: arc_qi,
    add_ref: arc_add_ref,
    release: arc_release,
    get_buffer: arc_get_buffer,
    release_buffer: arc_release_buffer,
};

pub(super) unsafe extern "win64" fn arc_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || id == IID_IAUDIO_RENDER_CLIENT {
            unsafe {
                *ppv = this;
                arc_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

pub(super) unsafe extern "win64" fn arc_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioRenderClientObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn arc_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioRenderClientObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut AudioRenderClientObj) });
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn arc_get_buffer(
    this: *mut c_void,
    num_frames: u32,
    pp_data: *mut *mut u8,
) -> i32 {
    if pp_data.is_null() {
        return E_POINTER;
    }
    unsafe { *pp_data = ptr::null_mut() };
    let obj = unsafe { &*(this as *const AudioRenderClientObj) };
    let Ok(mut inner) = obj.state.inner.lock() else {
        return E_FAIL;
    };
    let mut granted = obj.granted.lock().unwrap_or_else(|e| e.into_inner());
    if granted.is_some() {
        return AUDCLNT_E_OUT_OF_ORDER;
    }
    match wasapi_grant(&mut inner, &BUS, num_frames) {
        Ok(data) => {
            *granted = Some(num_frames);
            unsafe { *pp_data = data };
            S_OK
        }
        Err(hr) => hr,
    }
}

pub(super) unsafe extern "win64" fn arc_release_buffer(this: *mut c_void, num_frames: u32, flags: u32) -> i32 {
    let obj = unsafe { &*(this as *const AudioRenderClientObj) };
    let Ok(mut inner) = obj.state.inner.lock() else {
        return E_FAIL;
    };
    let mut granted = obj.granted.lock().unwrap_or_else(|e| e.into_inner());
    let Some(max) = *granted else {
        return if num_frames == 0 { S_OK } else { AUDCLNT_E_OUT_OF_ORDER };
    };
    if num_frames > max {
        return AUDCLNT_E_INVALID_SIZE;
    }
    *granted = None;
    wasapi_commit(
        &obj.state,
        &mut inner,
        &BUS,
        num_frames,
        (flags & BUFFERFLAGS_SILENT) != 0,
    );
    S_OK
}

pub(super) static AUDIO_CLOCK_VTBL: AudioClockVtbl = AudioClockVtbl {
    query_interface: clk_qi,
    add_ref: clk_add_ref,
    release: clk_release,
    get_frequency: clk_get_frequency,
    get_position: clk_get_position,
    get_characteristics: clk_get_characteristics,
};

pub(super) unsafe extern "win64" fn clk_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || id == IID_IAUDIO_CLOCK {
            unsafe {
                *ppv = this;
                clk_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

pub(super) unsafe extern "win64" fn clk_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioClockObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn clk_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioClockObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut AudioClockObj) });
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn clk_get_frequency(this: *mut c_void, p_freq: *mut u64) -> i32 {
    if p_freq.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioClockObj) };
    let rate = obj
        .state
        .inner
        .lock()
        .map(|i| i.sample_rate as u64)
        .unwrap_or(48_000);
    unsafe { *p_freq = rate };
    S_OK
}

pub(super) unsafe extern "win64" fn clk_get_position(
    this: *mut c_void,
    p_pos: *mut u64,
    p_qpc: *mut u64,
) -> i32 {
    if p_pos.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioClockObj) };
    unsafe { *p_pos = wasapi_position(&obj.state, &BUS) };
    if !p_qpc.is_null() {
        unsafe { *p_qpc = mf_get_system_time() as u64 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn clk_get_characteristics(_this: *mut c_void, p_chars: *mut u32) -> i32 {
    if !p_chars.is_null() {
        unsafe { *p_chars = 1 };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    const INT32_STEREO: PcmFormat = PcmFormat {
        kind: SampleKind::Int,
        bits: 32,
        channels: 2,
    };

    fn state(stream: usize, format: PcmFormat, buffer_frames: u32) -> Arc<WasapiState> {
        Arc::new(WasapiState {
            inner: Mutex::new(WasapiInner {
                stream,
                sample_rate: 48_000,
                format,
                buffer_frames,
                staging: Vec::new(),
                decode_scratch: Vec::new(),
            }),
            running: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            pacer_ready: OnceLock::new(),
            event_handle: AtomicIsize::new(0),
            frames_written: AtomicU64::new(0),
        })
    }

    fn stream(bus: &Mixer, format: PcmFormat, buffer_frames: u32) -> (Arc<WasapiState>, usize) {
        let id = bus.open(format.channels, 48_000);
        bus.set_paused(id, true);
        (state(id, format, buffer_frames), id)
    }

    fn write(st: &WasapiState, bus: &Mixer, bytes: &[u8], silent: bool) -> Result<(), i32> {
        let mut inner = st.inner.lock().unwrap();
        let frames = (bytes.len() / inner.format.frame_bytes()) as u32;
        wasapi_grant(&mut inner, bus, frames)?;
        inner.staging[..bytes.len()].copy_from_slice(bytes);
        wasapi_commit(st, &mut inner, bus, frames, silent);
        Ok(())
    }

    fn pull(bus: &Mixer, frames: usize) -> Vec<f32> {
        let mut out = vec![9.0; frames * 2];
        bus.pull(&mut out);
        out
    }

    fn stereo_i32(frames: usize, l: i32, r: i32) -> Vec<u8> {
        (0..frames)
            .flat_map(|_| [l.to_le_bytes(), r.to_le_bytes()].concat())
            .collect()
    }

    #[test]
    fn int32_pcm_plays_at_its_true_level_not_as_reinterpreted_float() {
        let bus = Mixer::new();
        let (st, id) = stream(&bus, INT32_STEREO, 480);
        write(&st, &bus, &stereo_i32(100, 1 << 30, -(1 << 29)), false).unwrap();
        wasapi_set_playing(&bus, id, true);
        let out = pull(&bus, 100);
        assert!(out.chunks_exact(2).all(|f| f == [0.5, -0.25]));
    }

    #[test]
    fn nothing_plays_before_start_and_stop_keeps_the_queue() {
        let bus = Mixer::new();
        let (st, id) = stream(&bus, INT32_STEREO, 480);
        write(&st, &bus, &stereo_i32(100, 1 << 30, 1 << 30), false).unwrap();
        assert!(pull(&bus, 100).iter().all(|s| *s == 0.0));
        wasapi_set_playing(&bus, id, true);
        pull(&bus, 40);
        wasapi_set_playing(&bus, id, false);
        assert!(pull(&bus, 100).iter().all(|s| *s == 0.0));
        assert_eq!(bus.queued_frames(id), Some(60));
    }

    #[test]
    fn silent_flag_writes_zeros_even_for_unsigned_8_bit() {
        let bus = Mixer::new();
        let u8_stereo = PcmFormat {
            kind: SampleKind::Int,
            bits: 8,
            channels: 2,
        };
        let (st, id) = stream(&bus, u8_stereo, 480);
        write(&st, &bus, &[0u8; 20], true).unwrap();
        wasapi_set_playing(&bus, id, true);
        assert!(pull(&bus, 10).iter().all(|s| *s == 0.0));
        write(&st, &bus, &[0u8; 20], false).unwrap();
        assert!(pull(&bus, 10).iter().all(|s| *s == -1.0));
    }

    #[test]
    fn a_full_buffer_pushes_back_instead_of_dropping_frames() {
        let bus = Mixer::new();
        let (st, id) = stream(&bus, INT32_STEREO, 480);
        write(&st, &bus, &stereo_i32(480, 1 << 20, 1 << 20), false).unwrap();
        let mut inner = st.inner.lock().unwrap();
        assert_eq!(wasapi_queued_frames(&inner, &bus), 480);
        assert_eq!(wasapi_grant(&mut inner, &bus, 1), Err(AUDCLNT_E_BUFFER_TOO_LARGE));
        drop(inner);
        wasapi_set_playing(&bus, id, true);
        pull(&bus, 100);
        let mut inner = st.inner.lock().unwrap();
        assert!(wasapi_grant(&mut inner, &bus, 100).is_ok());
        assert_eq!(wasapi_grant(&mut inner, &bus, 101), Err(AUDCLNT_E_BUFFER_TOO_LARGE));
        assert_eq!(bus.queued_frames(id), Some(380));
    }

    #[test]
    fn position_is_written_minus_queued_and_reset_rewinds_it() {
        let bus = Mixer::new();
        let (st, id) = stream(&bus, INT32_STEREO, 960);
        write(&st, &bus, &stereo_i32(480, 1 << 20, 1 << 20), false).unwrap();
        assert_eq!(st.frames_written.load(Ordering::Acquire), 480);
        assert_eq!(wasapi_position(&st, &bus), 0);
        wasapi_set_playing(&bus, id, true);
        pull(&bus, 200);
        assert_eq!(wasapi_position(&st, &bus), 200);
        wasapi_set_playing(&bus, id, false);
        bus.clear(id);
        st.frames_written.store(0, Ordering::Release);
        assert_eq!(wasapi_position(&st, &bus), 0);
    }

    #[test]
    fn buffers_longer_than_the_mixer_backlog_are_refused_at_initialize() {
        assert_eq!(wasapi_buffer_frames(48_000, 100_000), Ok(960));
        assert_eq!(wasapi_buffer_frames(48_000, 300_000), Ok(1_440));
        assert_eq!(wasapi_buffer_frames(48_000, 20_000_000), Ok(96_000));
        assert_eq!(
            wasapi_buffer_frames(48_000, 20_100_000),
            Err(AUDCLNT_E_BUFFER_SIZE_ERROR)
        );
    }

    fn client() -> Box<AudioClientObj> {
        Box::new(AudioClientObj {
            vtbl: &AUDIO_CLIENT_VTBL,
            refs: AtomicU32::new(1),
            state: state(0, PcmFormat::STEREO_F32, 960),
        })
    }

    fn wave(tag: u16, bits: u16) -> WaveFormatEx {
        WaveFormatEx {
            w_format_tag: tag,
            n_channels: 2,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 48_000 * u32::from(bits / 4),
            n_block_align: bits / 4,
            w_bits_per_sample: bits,
            cb_size: 0,
        }
    }

    #[test]
    fn pacer_spawn_failure_fails_start() {
        let c = client();
        c.state.event_handle.store(1, Ordering::Release);
        let this = (&*c as *const AudioClientObj).cast_mut().cast();
        let before = PACER_SPAWN_FAILED.get();
        FAIL_PACER_SPAWN.with(|f| f.set(true));
        assert_eq!(unsafe { ac_start(this) }, E_OUTOFMEMORY);
        assert!(!c.state.running.load(Ordering::Acquire));
        assert!(PACER_SPAWN_FAILED.get() > before);
        assert_eq!(c.state.pacer_ready.get(), Some(&false));
        FAIL_PACER_SPAWN.with(|f| f.set(true));
        assert_eq!(unsafe { ac_start(this) }, E_OUTOFMEMORY);
        assert!(!c.state.running.load(Ordering::Acquire));
        assert!(FAIL_PACER_SPAWN.with(std::cell::Cell::get), "the cached failure must not attempt another spawn");
        FAIL_PACER_SPAWN.with(|f| f.set(false));
    }

    #[test]
    fn concurrent_starts_on_a_failed_pacer_spawn_all_see_out_of_memory() {
        let c = client();
        c.state.event_handle.store(1, Ordering::Release);
        let this = (&*c as *const AudioClientObj) as usize;
        let barrier = std::sync::Barrier::new(2);
        let results: Vec<i32> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        FAIL_PACER_SPAWN.with(|f| f.set(true));
                        barrier.wait();
                        unsafe { ac_start(this as *mut c_void) }
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        });
        assert_eq!(results, [E_OUTOFMEMORY, E_OUTOFMEMORY]);
        assert_eq!(c.state.pacer_ready.get(), Some(&false));
        assert!(!c.state.running.load(Ordering::Acquire));
    }

    #[test]
    fn initialize_rejects_unsupported_formats_with_the_wasapi_error() {
        let c = client();
        let this = (&*c as *const AudioClientObj).cast_mut().cast();
        let adpcm = wave(2, 16);
        let hr = unsafe { ac_initialize(this, 0, 0, 100_000, 0, &adpcm, ptr::null()) };
        assert_eq!(hr, AUDCLNT_E_UNSUPPORTED_FORMAT);
        let mut ext = WaveFormatExtensible {
            format: wave(0xFFFE, 32),
            valid_bits_per_sample: 32,
            dw_channel_mask: 3,
            sub_format: [0x42; 16],
        };
        ext.format.cb_size = 22;
        let hr = unsafe { ac_initialize(this, 0, 0, 100_000, 0, (&ext as *const WaveFormatExtensible).cast(), ptr::null()) };
        assert_eq!(hr, AUDCLNT_E_UNSUPPORTED_FORMAT);
        assert_eq!(unsafe { ac_initialize(this, 0, 0, 0, 0, ptr::null(), ptr::null()) }, E_POINTER);
        assert_eq!(c.state.inner.lock().unwrap().stream, 0);
    }

    #[test]
    fn is_format_supported_follows_share_mode_for_unsupported_formats() {
        let c = client();
        let this = (&*c as *const AudioClientObj).cast_mut().cast();
        let adpcm = wave(2, 16);
        let mut closest: *mut WaveFormatEx = ptr::null_mut();
        let hr = unsafe { ac_is_format_supported(this, 1, &adpcm, &mut closest) };
        assert_eq!((hr, closest.is_null()), (AUDCLNT_E_UNSUPPORTED_FORMAT, true));
        let hr = unsafe { ac_is_format_supported(this, 0, &adpcm, &mut closest) };
        assert_eq!(hr, S_FALSE);
        let suggested = unsafe { read_wave_format(closest) }.unwrap();
        assert_eq!(suggested.pcm, PcmFormat::STEREO_F32);
        unsafe { libc::free(closest.cast()) };
        let pcm = wave(1, 16);
        assert_eq!(unsafe { ac_is_format_supported(this, 0, &pcm, &mut closest) }, S_OK);
    }

    #[test]
    fn render_client_enforces_get_release_ordering_and_sizes() {
        let c = client();
        c.state.inner.lock().unwrap().buffer_frames = 480;
        let rc = AudioRenderClientObj {
            vtbl: &AUDIO_RENDER_CLIENT_VTBL,
            refs: AtomicU32::new(1),
            state: Arc::clone(&c.state),
            granted: Mutex::new(None),
        };
        let this = (&rc as *const AudioRenderClientObj).cast_mut().cast();
        let mut data: *mut u8 = ptr::null_mut();
        assert_eq!(unsafe { arc_release_buffer(this, 10, 0) }, AUDCLNT_E_OUT_OF_ORDER);
        assert_eq!(unsafe { arc_get_buffer(this, 481, &mut data) }, AUDCLNT_E_BUFFER_TOO_LARGE);
        assert!(data.is_null());
        assert_eq!(unsafe { arc_get_buffer(this, 240, &mut data) }, S_OK);
        assert!(!data.is_null());
        assert_eq!(unsafe { arc_get_buffer(this, 1, &mut data) }, AUDCLNT_E_OUT_OF_ORDER);
        assert_eq!(unsafe { arc_release_buffer(this, 241, 0) }, AUDCLNT_E_INVALID_SIZE);
        assert_eq!(unsafe { arc_release_buffer(this, 240, 0) }, S_OK);
        assert_eq!(c.state.frames_written.load(Ordering::Acquire), 240);
    }
}
