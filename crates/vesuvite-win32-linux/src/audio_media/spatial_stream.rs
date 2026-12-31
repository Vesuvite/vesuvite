use super::*;

mod held;
mod mix;
pub(in crate::audio_media) use held::HeldSilence;
use mix::*;
pub(in crate::audio_media) use mix::Declick;

#[cfg(test)]
mod tests;

pub(super) static SPATIAL_AUDIO_STREAM_VTBL: SpatialAudioStreamVtbl = SpatialAudioStreamVtbl {
    query_interface: sas_qi,
    add_ref: sas_add_ref,
    release: sas_release,
    get_available_dynamic_object_count: sas_get_available_dynamic_object_count,
    get_service: sas_get_service,
    start: sas_start,
    stop: sas_stop,
    reset: sas_reset,
    begin_updating_audio_objects: sas_begin_updating_audio_objects,
    end_updating_audio_objects: sas_end_updating_audio_objects,
    activate_spatial_audio_object: sas_activate_spatial_audio_object,
};

pub(super) unsafe extern "win64" fn sas_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || is_spatial_stream_iid(&id) {
            unsafe {
                *ppv = this;
                sas_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

pub(super) unsafe extern "win64" fn sas_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn sas_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut SpatialAudioStreamObj) });
    }
    prev - 1
}

pub(super) fn spatial_available_dynamic(inner: &SpatialAudioStreamInner) -> u32 {
    let active_dynamic = inner
        .objects
        .iter()
        .filter(|o| {
            o.lock()
                .map(|d| d.obj_type == AUDIO_OBJECT_TYPE_DYNAMIC && d.active)
                .unwrap_or(false)
        })
        .count() as u32;
    inner.max_dynamic.saturating_sub(active_dynamic)
}

pub(super) unsafe extern "win64" fn sas_get_available_dynamic_object_count(
    this: *mut c_void,
    value: *mut u32,
) -> i32 {
    if value.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let avail = obj
        .state
        .inner
        .lock()
        .map(|i| spatial_available_dynamic(&i))
        .unwrap_or(0);
    unsafe { *value = avail };
    S_OK
}

pub(super) unsafe extern "win64" fn sas_get_service(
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
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let id = unsafe { *riid };
    if id == IID_IAUDIO_CLOCK {
        let clk = Box::new(AudioClockObj {
            vtbl: &AUDIO_CLOCK_VTBL,
            refs: AtomicU32::new(1),
            state: Arc::clone(&obj.state.clock_state),
        });
        unsafe { *ppv = Box::into_raw(clk).cast() };
        S_OK
    } else {
        unsafe { *ppv = ptr::null_mut() };
        E_NOINTERFACE
    }
}

/// The title's sound is at least one block short of what is kept queued for the device.
static TITLE_SOUND_LATE: AtomicBool = AtomicBool::new(false);

/// Whether the title should mix its next block at once rather than wait first.
pub fn title_sound_is_late() -> bool {
    TITLE_SOUND_LATE.load(Ordering::Relaxed)
}

fn spatial_queued_frames(inner: &SpatialAudioStreamInner) -> Option<u64> {
    if inner.stream == 0 {
        return None;
    }
    BUS.queued_frames(inner.stream)
}

fn paced_frames(fifo: u64, ring_bus_frames: u64, sample_rate: u32) -> u64 {
    fifo.saturating_add(ring_bus_frames.saturating_mul(u64::from(sample_rate)) / u64::from(BUS_RATE))
}

/// Notes when a stopped stream's faded-out tail has played, after which the bus counts it idle.
fn note_if_drained(state: &SpatialAudioStreamState) {
    let Ok(mut inner) = state.inner.lock() else {
        return;
    };
    if !inner.pause_when_drained || state.running.load(Ordering::Acquire) {
        return;
    }
    if spatial_queued_frames(&inner).unwrap_or(0) > 0 {
        return;
    }
    inner.pause_when_drained = false;
    tracing::debug!(
        source = inner.stream,
        "spatial audio: stopped stream drained"
    );
}

/// True when the pacer thread is running; one caller attempts the spawn while concurrent callers wait, and its outcome (a failure included) is cached for every later call.
pub(super) fn ensure_spatial_audio_pacer(state: &Arc<SpatialAudioStreamState>) -> bool {
    *state.pacer_ready.get_or_init(|| spawn_spatial_audio_pacer(state))
}

fn spawn_spatial_audio_pacer(state: &Arc<SpatialAudioStreamState>) -> bool {
    let weak: Weak<SpatialAudioStreamState> = Arc::downgrade(state);
    let period = Duration::from_millis(state.period_ms);
    let period_frames = state
        .inner
        .lock()
        .map(|i| u64::from(i.frame_count))
        .unwrap_or(480);
    let sample_rate = state
        .clock_state
        .inner
        .lock()
        .map(|i| i.sample_rate)
        .unwrap_or(48_000);
    let initial_quantum = bus_callback_quantum_frames(sample_rate);
    let target_frames = cushion_frames(sample_rate)
        .max(period_frames)
        .max(pacer_min_target_frames(initial_quantum, period_frames));
    let mut pacer = CushionPacer::new(period, period_frames, target_frames, Instant::now())
        .adaptive(adaptive_cushion_cap_frames(sample_rate));
    pacer.set_dead_band(initial_quantum);
    spawn_pacer_thread("spatial-audio-pacer", move || {
        elevate_audio_thread(AudioThread::SpatialPacer);
        loop {
            let Some(st) = weak.upgrade() else {
                break;
            };
            if st.closed.load(Ordering::Acquire) {
                break;
            }
            if st.running.load(Ordering::Acquire) {
                let quantum = bus_callback_quantum_frames(sample_rate);
                pacer.set_dead_band(quantum);
                pacer.ensure_min_target(pacer_min_target_frames(quantum, period_frames));
                let queued = st
                    .inner
                    .lock()
                    .ok()
                    .and_then(|i| {
                        if i.stream == 0 {
                            return None;
                        }
                        let (fifo, stream_ring) =
                            BUS.paced_source_frames(i.stream, bus_ring_window)?;
                        Some(paced_frames(fifo, stream_ring, sample_rate))
                    })
                    .unwrap_or(pacer.target_frames().saturating_sub(1));
                let h = st.event_handle.load(Ordering::Acquire);
                let before = pacer.target_frames();
                let wake = pacer.step(Instant::now(), queued);
                TITLE_SOUND_LATE.store(queued + period_frames <= pacer.target_frames(), Ordering::Relaxed);
                if pacer.target_frames() != before {
                    tracing::info!(
                        from_ms = before * 1000 / u64::from(sample_rate),
                        to_ms = pacer.target_frames() * 1000 / u64::from(sample_rate),
                        "spatial audio: bus cushion underran, raising the target"
                    );
                }
                if wake && h != 0 {
                    signal_win32_event(h);
                }
            } else {
                pacer.idle(Instant::now());
                TITLE_SOUND_LATE.store(false, Ordering::Relaxed);
                note_if_drained(&st);
            }
            drop(st);
            sleep_until(pacer.deadline());
        }
    })
    .is_ok()
}

pub(super) unsafe extern "win64" fn sas_start(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let event_handle = obj.state.event_handle.load(Ordering::Acquire);
    if event_handle != 0 && !ensure_spatial_audio_pacer(&obj.state) {
        return E_OUTOFMEMORY;
    }
    obj.state.running.store(true, Ordering::Release);
    if let Ok(mut inner) = obj.state.inner.lock() {
        inner.pause_when_drained = false;
        BUS.set_running(inner.stream, true);
        tracing::debug!(
            event_handle,
            source = inner.stream,
            sources = BUS.open_sources(),
            "ISpatialAudioObjectRenderStream::Start"
        );
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sas_stop(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    obj.state.running.store(false, Ordering::Release);
    if let Ok(mut inner) = obj.state.inner.lock() {
        let stream = inner.stream;
        inner.declick.fade_out(|tail| {
            BUS.push(stream, tail);
        });
        BUS.set_running(stream, false);
        let queued = spatial_queued_frames(&inner).unwrap_or(0);
        inner.pause_when_drained = queued > 0;
        tracing::debug!(
            source = stream,
            queued,
            sources = BUS.open_sources(),
            "ISpatialAudioObjectRenderStream::Stop"
        );
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sas_reset(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    obj.state
        .clock_state
        .frames_written
        .store(0, Ordering::Release);
    if let Ok(mut inner) = obj.state.inner.lock() {
        inner.objects.clear();
        inner.mix_buf.fill(0.0);
        inner.held = HeldSilence::default();
        let stream = inner.stream;
        let queued = spatial_queued_frames(&inner).unwrap_or(0);
        let tail = inner.declick.fade_out_cleared(queued);
        let cleared = BUS.clear(stream);
        if let Some(tail) = tail {
            BUS.push(stream, &tail);
        }
        tracing::debug!(
            source = stream,
            cleared,
            "ISpatialAudioObjectRenderStream::Reset"
        );
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sas_begin_updating_audio_objects(
    this: *mut c_void,
    available_dynamic: *mut u32,
    frame_count_per_buffer: *mut u32,
) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let Ok(mut inner) = obj.state.inner.lock() else {
        return E_POINTER;
    };
    let avail = spatial_available_dynamic(&inner);
    let frames = inner.frame_count;
    inner.mix_buf.fill(0.0);
    if !available_dynamic.is_null() {
        unsafe { *available_dynamic = avail };
    }
    if !frame_count_per_buffer.is_null() {
        unsafe { *frame_count_per_buffer = frames };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sas_end_updating_audio_objects(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let Ok(mut inner) = obj.state.inner.lock() else {
        return S_OK;
    };
    let frames = inner.frame_count as usize;
    if inner.mix_buf.len() < frames * 2 {
        inner.mix_buf.resize(frames * 2, 0.0);
    }
    let inner = &mut *inner;
    for o in &inner.objects {
        let Ok(mut d) = o.lock() else {
            continue;
        };
        if !d.written {
            continue;
        }
        let (base_l, base_r) = bed_gains(d.obj_type);
        let count = d
            .eos_frames
            .map(|f| (f as usize).min(frames))
            .unwrap_or(frames)
            .min(d.samples.len());
        accumulate(&mut inner.mix_buf, &d.samples[..count], base_l * d.volume, base_r * d.volume);
        d.samples.fill(0.0);
        d.written = false;
    }
    inner
        .objects
        .retain(|o| o.lock().map(|d| !d.end_of_stream).unwrap_or(false));
    thread_local! {
        static ELEVATED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if inner.stream != 0 && !ELEVATED.replace(true) {
        elevate_audio_thread(AudioThread::TitleOutput);
    }
    let silent = inner.mix_buf.iter().all(|s| *s == 0.0);
    let queued = BUS
        .paced_source_frames(inner.stream, bus_ring_window)
        .map_or(0, |(fifo, ring)| paced_frames(fifo, ring, inner.sample_rate));
    let handed_on = inner.held.hand_on(silent, queued, frames as u64, Instant::now());
    if inner.stream != 0 && handed_on {
        let stream = inner.stream;
        BUS.push_checked(stream, |starved, push| {
            if starved {
                inner.declick.recover_from_underrun();
            }
            inner.declick.pass(&inner.mix_buf, |chunk| push(chunk));
        });
    }
    if handed_on {
        // The title's clock counts what plays: a block left out is not in it.
        obj.state
            .clock_state
            .frames_written
            .fetch_add(frames as u64, Ordering::Relaxed);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sas_activate_spatial_audio_object(
    this: *mut c_void,
    obj_type: u32,
    audio_object: *mut *mut c_void,
) -> i32 {
    if audio_object.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let Ok(mut inner) = obj.state.inner.lock() else {
        unsafe { *audio_object = ptr::null_mut() };
        return E_POINTER;
    };
    let data = Arc::new(Mutex::new(SpatialObjData {
        obj_type,
        active: true,
        end_of_stream: false,
        eos_frames: None,
        written: false,
        volume: 1.0,
        position: [0.0, 0.0, -1.0],
        samples: vec![0.0f32; inner.frame_count as usize],
    }));
    inner.objects.push(Arc::clone(&data));
    let item = Box::new(SpatialAudioObjectObj {
        vtbl: &SPATIAL_AUDIO_OBJECT_VTBL,
        refs: AtomicU32::new(1),
        data,
        stream: Arc::downgrade(&obj.state),
    });
    unsafe { *audio_object = Box::into_raw(item).cast() };
    S_OK
}

pub(super) static SPATIAL_AUDIO_OBJECT_VTBL: SpatialAudioObjectVtbl = SpatialAudioObjectVtbl {
    query_interface: sao_qi,
    add_ref: sao_add_ref,
    release: sao_release,
    get_buffer: sao_get_buffer,
    set_end_of_stream: sao_set_end_of_stream,
    is_active: sao_is_active,
    get_audio_object_type: sao_get_audio_object_type,
    set_position: sao_set_position,
    set_volume: sao_set_volume,
};

pub(super) unsafe extern "win64" fn sao_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN
            || id == IID_ISPATIAL_AUDIO_OBJECT_BASE
            || id == IID_ISPATIAL_AUDIO_OBJECT
        {
            unsafe {
                *ppv = this;
                sao_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

pub(super) unsafe extern "win64" fn sao_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn sao_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        let boxed = unsafe { Box::from_raw(this as *mut SpatialAudioObjectObj) };
        if let Some(stream) = boxed.stream.upgrade() {
            if let Ok(mut inner) = stream.inner.lock() {
                inner.objects.retain(|o| !Arc::ptr_eq(o, &boxed.data));
            }
        }
        drop(boxed);
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn sao_get_buffer(
    this: *mut c_void,
    buffer: *mut *mut u8,
    buffer_length: *mut u32,
) -> i32 {
    if buffer.is_null() || buffer_length.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    let Ok(mut d) = obj.data.lock() else {
        return E_POINTER;
    };
    d.written = true;
    unsafe {
        *buffer = d.samples.as_mut_ptr().cast::<u8>();
        *buffer_length = (d.samples.len() * std::mem::size_of::<f32>()) as u32;
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sao_set_end_of_stream(this: *mut c_void, frame_count: u32) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    if let Ok(mut d) = obj.data.lock() {
        d.active = false;
        d.end_of_stream = true;
        d.eos_frames = Some(frame_count);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sao_is_active(this: *mut c_void, is_active: *mut i32) -> i32 {
    if is_active.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    let active = obj.data.lock().map(|d| d.active).unwrap_or(false);
    unsafe { *is_active = if active { 1 } else { 0 } };
    S_OK
}

pub(super) unsafe extern "win64" fn sao_get_audio_object_type(
    this: *mut c_void,
    obj_type: *mut u32,
) -> i32 {
    if obj_type.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    let ty = obj.data.lock().map(|d| d.obj_type).unwrap_or(0);
    unsafe { *obj_type = ty };
    S_OK
}

pub(super) unsafe extern "win64" fn sao_set_position(this: *mut c_void, x: f32, y: f32, z: f32) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    if let Ok(mut d) = obj.data.lock() {
        d.position = [x, y, z];
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sao_set_volume(this: *mut c_void, volume: f32) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    if let Ok(mut d) = obj.data.lock() {
        d.volume = volume;
    }
    S_OK
}

