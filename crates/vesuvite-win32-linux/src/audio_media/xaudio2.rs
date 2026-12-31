use super::*;

static ENGINE_SPAWN_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "xaudio2", "engine_spawn_failed").what("XAudio2 engine thread spawn failures");
static EFFECT_IGNORED: FaultCounter =
    FaultCounter::new(FaultKind::Count, "xaudio2", "effect_ignored").what("XAudio2 effect calls accepted without DSP");
static FILTER_IGNORED: FaultCounter =
    FaultCounter::new(FaultKind::Count, "xaudio2", "filter_ignored").what("XAudio2 filter calls accepted without DSP");

#[cfg(test)]
thread_local! {
    static FAIL_ENGINE_SPAWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn spawn_xaudio2_engine_thread(state: &Arc<XAudio2EngineState>) -> std::io::Result<()> {
    #[cfg(test)]
    if FAIL_ENGINE_SPAWN.with(std::cell::Cell::get) {
        return Err(std::io::Error::other("injected engine thread spawn failure"));
    }
    let thread_state = Arc::clone(state);
    let handle = std::thread::Builder::new()
        .name("xaudio2-engine".to_owned())
        .spawn(move || {
            let _ = vesuvite_loader::linux::teb::init_thread_teb();
            let tid = unsafe { libc::syscall(libc::SYS_gettid) as u64 };
            thread_state.engine_tid.store(tid, Ordering::Release);
            let quantum = Duration::from_micros(XAUDIO2_QUANTUM_US);
            let mut deadline = Instant::now() + quantum;
            while !thread_state.closed.load(Ordering::Acquire) {
                sleep_until(deadline);
                let tick = advance_deadline(deadline, Instant::now(), quantum, XAUDIO2_MAX_CATCHUP_QUANTA);
                deadline = tick.next_deadline;
                if thread_state.running.load(Ordering::Acquire) {
                    for _ in 0..tick.due {
                        pump_xaudio2_quantum(&BUS, &thread_state);
                    }
                }
            }
            thread_state.engine_tid.store(0, Ordering::Release);
        })?;
    *state.thread_handle.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
    Ok(())
}

const XAUDIO2_LOOP_INFINITE: u32 = 255;
const XAUDIO2_MAX_LOOP_COUNT: u32 = 254;
const LOOP_PREFETCH_QUANTA: u64 = 8;

/// A run of play-region frames already on the bus and not yet retired by the pump.
pub(super) struct PushedRun {
    start: u64,
    frames: u64,
    loop_end: bool,
}

/// The validated play and loop regions of one submitted buffer, handed to the bus lazily so a long loop never expands in memory; frame positions are relative to the first retained frame, which precedes `PlayBegin` when the loop starts before it.
pub(super) struct BufferPlan {
    data: Vec<u8>,
    end: u64,
    loop_begin: u64,
    loop_end: u64,
    loops_left: u32,
    infinite: bool,
    cursor: u64,
}

impl BufferPlan {
    fn new(buf: &XAudio2Buffer, bytes: &[u8], frame_bytes: usize) -> Result<Self, i32> {
        let fb = frame_bytes.max(1);
        let total = (bytes.len() / fb) as u64;
        let play_begin = u64::from(buf.play_begin);
        let play_len = match (buf.play_length, play_begin) {
            (0, 0) => total,
            (0, _) => return Err(XAUDIO2_E_INVALID_CALL),
            (len, _) => u64::from(len),
        };
        let play_end = play_begin + play_len;
        if play_end > total {
            return Err(XAUDIO2_E_INVALID_CALL);
        }
        let (mut loop_begin, mut loop_end, mut loops_left, mut infinite) = (play_begin, play_begin, 0, false);
        if buf.loop_count == 0 {
            if buf.loop_begin != 0 || buf.loop_length != 0 {
                return Err(XAUDIO2_E_INVALID_CALL);
            }
        } else {
            if buf.loop_count > XAUDIO2_MAX_LOOP_COUNT && buf.loop_count != XAUDIO2_LOOP_INFINITE {
                return Err(XAUDIO2_E_INVALID_CALL);
            }
            let (begin, end) = match (buf.loop_length, buf.loop_begin) {
                (0, 0) => (play_begin, play_end),
                (0, _) => return Err(XAUDIO2_E_INVALID_CALL),
                (len, begin) => (u64::from(begin), u64::from(begin) + u64::from(len)),
            };
            if end <= play_begin || end > play_end {
                return Err(XAUDIO2_E_INVALID_CALL);
            }
            (loop_begin, loop_end) = (begin, end);
            infinite = buf.loop_count == XAUDIO2_LOOP_INFINITE;
            loops_left = if infinite { 0 } else { buf.loop_count };
        }
        let base = play_begin.min(loop_begin);
        Ok(Self {
            data: bytes[base as usize * fb..play_end as usize * fb].to_vec(),
            end: play_end - base,
            loop_begin: loop_begin - base,
            loop_end: loop_end - base,
            loops_left,
            infinite,
            cursor: play_begin - base,
        })
    }

    fn looping(&self) -> bool {
        self.infinite || self.loops_left > 0
    }

    fn exhausted(&self) -> bool {
        self.cursor >= self.end
    }

    /// Stops further wraps; `wrapped` is true when the cursor already jumped back to the loop start, so it resumes after the loop end instead.
    fn exit_loop(&mut self, wrapped: bool) {
        self.infinite = false;
        self.loops_left = 0;
        if wrapped {
            self.cursor = self.loop_end;
        }
    }

    /// The next contiguous run of at most `max` frames; a run that reaches the loop end wraps the cursor back to the loop start.
    fn next_run(&mut self, max: u64) -> Option<PushedRun> {
        if self.exhausted() || max == 0 {
            return None;
        }
        let looping = self.looping();
        let segment_end = if looping { self.loop_end } else { self.end };
        let start = self.cursor;
        let frames = (segment_end - start).min(max);
        self.cursor += frames;
        let loop_end = looping && self.cursor == self.loop_end;
        if loop_end {
            self.cursor = self.loop_begin;
            if !self.infinite {
                self.loops_left -= 1;
            }
        }
        Some(PushedRun { start, frames, loop_end })
    }

    fn run_bytes(&self, run: &PushedRun, frame_bytes: usize) -> &[u8] {
        let fb = frame_bytes.max(1);
        &self.data[run.start as usize * fb..(run.start + run.frames) as usize * fb]
    }
}

pub(super) struct QueuedVoiceBuffer {
    context: usize,
    started: bool,
    end_of_stream: bool,
    plan: BufferPlan,
    pushed: VecDeque<PushedRun>,
}

impl QueuedVoiceBuffer {
    fn drained(&self) -> bool {
        self.pushed.is_empty() && self.plan.exhausted()
    }
}

const MIN_FREQ_RATIO: f32 = 1.0 / 16_777_216.0;
const MAX_FREQ_RATIO_LIMIT: f32 = 1024.0;
const MAX_VOLUME: f32 = 16_777_216.0;
const MAX_OUTPUT_CHANNELS: u32 = 8;

fn voice_quantum_frames(sample_rate: u32, freq_ratio: f32) -> u64 {
    let base = (u64::from(sample_rate) * 256 / 48_000).max(1);
    ((base as f64 * f64::from(freq_ratio)).round() as u64).max(1)
}

/// The frames one pump may retire: none while the mixer is already more than four quanta ahead of what the voice has logically left to play.
fn gated_quantum_budget(quantum: u64, bus_queued: Option<u64>, logical_remaining: u64) -> u64 {
    match bus_queued {
        Some(queued) if queued > logical_remaining.saturating_add(quantum * 4) => 0,
        _ => quantum,
    }
}

fn clamp_volume(volume: f32) -> Option<f32> {
    volume
        .is_finite()
        .then(|| volume.clamp(-MAX_VOLUME, MAX_VOLUME))
}

/// Folds the source-major XAudio2 send levels and per-channel volumes into the bus matrix `[out * channels + in]`.
fn bus_matrix(channels: usize, volumes: &[f32], output: Option<&OutputMatrix>) -> Vec<f32> {
    let mut m = match output {
        None => default_matrix(channels),
        Some(o) => {
            let dst = o.dst_channels as usize;
            let fold = default_matrix(dst);
            let mut m = vec![0.0; channels * 2];
            for out in 0..2 {
                for c in 0..channels {
                    m[out * channels + c] = (0..dst)
                        .map(|d| fold[out * dst + d] * o.levels[dst * c + d])
                        .sum();
                }
            }
            m
        }
    };
    for out in 0..2 {
        for (c, volume) in volumes.iter().enumerate() {
            m[out * channels + c] *= volume;
        }
    }
    m
}

fn apply_voice_mix(bus: &Mixer, voice: &XAudio2SourceVoiceState, mix: &VoiceMix) {
    let id = voice.stream;
    let matrix = bus_matrix(voice.channels as usize, &mix.channel_volumes, mix.output.as_ref());
    bus.set_gain(id, mix.volume);
    bus.set_matrix(id, &matrix);
    bus.set_speed(id, mix.freq_ratio);
}

fn voice_mix(voice: &XAudio2SourceVoiceState) -> std::sync::MutexGuard<'_, VoiceMix> {
    voice.mix.lock().unwrap_or_else(|e| e.into_inner())
}

fn voice_set_volume(bus: &Mixer, voice: &XAudio2SourceVoiceState, volume: f32) -> i32 {
    let Some(volume) = clamp_volume(volume) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    let mut mix = voice_mix(voice);
    mix.volume = volume;
    apply_voice_mix(bus, voice, &mix);
    S_OK
}

fn voice_set_channel_volumes(bus: &Mixer, voice: &XAudio2SourceVoiceState, volumes: &[f32]) -> i32 {
    if volumes.len() != voice.channels as usize {
        return XAUDIO2_E_INVALID_CALL;
    }
    let Some(volumes) = volumes.iter().map(|v| clamp_volume(*v)).collect::<Option<Vec<_>>>() else {
        return XAUDIO2_E_INVALID_CALL;
    };
    let mut mix = voice_mix(voice);
    mix.channel_volumes = volumes;
    apply_voice_mix(bus, voice, &mix);
    S_OK
}

fn voice_set_output_matrix(
    bus: &Mixer,
    voice: &XAudio2SourceVoiceState,
    dst_channels: u32,
    levels: &[f32],
) -> i32 {
    let valid = (1..=MAX_OUTPUT_CHANNELS).contains(&dst_channels)
        && levels.len() == voice.channels as usize * dst_channels as usize
        && levels.iter().all(|l| l.is_finite());
    if !valid {
        return XAUDIO2_E_INVALID_CALL;
    }
    let mut mix = voice_mix(voice);
    mix.output = Some(OutputMatrix {
        dst_channels,
        levels: levels.to_vec(),
    });
    apply_voice_mix(bus, voice, &mix);
    S_OK
}

fn voice_set_freq_ratio(bus: &Mixer, voice: &XAudio2SourceVoiceState, ratio: f32) -> i32 {
    if !ratio.is_finite() {
        return XAUDIO2_E_INVALID_CALL;
    }
    let mut mix = voice_mix(voice);
    mix.freq_ratio = ratio.clamp(MIN_FREQ_RATIO, voice.max_freq_ratio);
    apply_voice_mix(bus, voice, &mix);
    S_OK
}

fn voice_set_playing(bus: &Mixer, voice: &XAudio2SourceVoiceState, playing: bool) {
    voice.started.store(playing, Ordering::Release);
    bus.set_running(voice.stream, playing);
    bus.set_paused(voice.stream, !playing);
}

/// Queues the buffer's PCM on the bus (when the voice has a decodable source) and returns the whole frames it holds.
fn voice_submit(bus: &Mixer, voice: &XAudio2SourceVoiceState, bytes: &[u8]) -> u64 {
    let frames = (bytes.len() / voice.frame_bytes.max(1)) as u64;
    if let Some(pcm) = voice.pcm
        && voice.stream != 0
    {
        let mut scratch = voice
            .decode_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        scratch.clear();
        scratch.reserve(frames as usize * usize::from(pcm.channels));
        pcm.decode_into(bytes, &mut scratch);
        bus.push(voice.stream, &scratch);
    }
    frames
}

fn voice_flush(bus: &Mixer, voice: &XAudio2SourceVoiceState) {
    bus.clear(voice.stream);
}

fn lock_queue(voice: &XAudio2SourceVoiceState) -> std::sync::MutexGuard<'_, VecDeque<QueuedVoiceBuffer>> {
    voice.queued_buffers.lock().unwrap_or_else(|e| e.into_inner())
}

/// Pushes play-region runs to the bus in queue order, keeping a looping buffer only a few quanta ahead of the pump.
fn refill_bus(bus: &Mixer, voice: &XAudio2SourceVoiceState, q: &mut VecDeque<QueuedVoiceBuffer>) {
    let freq_ratio = voice_mix(voice).freq_ratio;
    let target = voice_quantum_frames(voice.sample_rate, freq_ratio).saturating_mul(LOOP_PREFETCH_QUANTA);
    let mut ahead: u64 = q.iter().flat_map(|b| &b.pushed).map(|r| r.frames).sum();
    let mut added = 0u64;
    'fill: for buf in q.iter_mut() {
        while !buf.plan.exhausted() {
            let room = if buf.plan.looping() { target.saturating_sub(ahead) } else { u64::MAX };
            let Some(run) = buf.plan.next_run(room) else {
                break 'fill;
            };
            voice_submit(bus, voice, buf.plan.run_bytes(&run, voice.frame_bytes));
            ahead += run.frames;
            added += run.frames;
            buf.pushed.push_back(run);
        }
    }
    voice.logical_remaining.fetch_add(added, Ordering::AcqRel);
}

fn submit_buffer(bus: &Mixer, voice: &XAudio2SourceVoiceState, buf: &XAudio2Buffer, bytes: &[u8]) -> i32 {
    let plan = match BufferPlan::new(buf, bytes, voice.frame_bytes) {
        Ok(plan) => plan,
        Err(hr) => return hr,
    };
    let mut q = lock_queue(voice);
    q.push_back(QueuedVoiceBuffer {
        context: buf.p_context as usize,
        started: false,
        end_of_stream: (buf.flags & XAUDIO2_END_OF_STREAM) != 0,
        plan,
        pushed: VecDeque::new(),
    });
    refill_bus(bus, voice, &mut q);
    S_OK
}

fn pushed_frames<'a>(bufs: impl IntoIterator<Item = &'a QueuedVoiceBuffer>) -> u64 {
    bufs.into_iter().flat_map(|b| &b.pushed).map(|r| r.frames).sum()
}

/// Replaces the voice's `owned` unretired frames on the bus under the mixer's source lock: `rebuild` learns how many of them the mixer already pulled and pushes the PCM that must follow, while retired frames it has not pulled yet keep playing.
fn rebuild_voice_bus(
    bus: &Mixer,
    voice: &XAudio2SourceVoiceState,
    owned: u64,
    rebuild: impl FnOnce(u64, &mut dyn FnMut(&[u8])),
) {
    let mut rebuild = Some(rebuild);
    if let Some(pcm) = voice.pcm
        && voice.stream != 0
    {
        let mut scratch = voice
            .decode_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        bus.rebuild_source_queue(voice.stream, owned, |consumed, push| {
            if let Some(rebuild) = rebuild.take() {
                rebuild(consumed, &mut |bytes| {
                    scratch.clear();
                    pcm.decode_into(bytes, &mut scratch);
                    push(&scratch);
                });
            }
        });
    }
    if let Some(rebuild) = rebuild {
        rebuild(0, &mut |_| {});
    }
}

/// Pushes the part of `run` after the first `skip` frames (which the mixer already pulled) and shrinks `skip` by what the run absorbed.
fn push_unplayed(push: &mut dyn FnMut(&[u8]), plan: &BufferPlan, run: &PushedRun, frame_bytes: usize, skip: &mut u64) {
    if *skip >= run.frames {
        *skip -= run.frames;
        return;
    }
    let rest = PushedRun { start: run.start + *skip, frames: run.frames - *skip, loop_end: false };
    push(plan.run_bytes(&rest, frame_bytes));
    *skip = 0;
}

/// Drops every queued buffer except the one a started voice is playing and records their contexts for OnBufferEnd; a started voice's bus keeps what the mixer already pulled or the pump already retired and is rebuilt as the kept buffer's remaining frames.
fn flush_source_buffers(bus: &Mixer, voice: &XAudio2SourceVoiceState) {
    let mut q = lock_queue(voice);
    let started = voice.started.load(Ordering::Acquire);
    let keep_front = started && q.front().is_some_and(|b| b.started);
    let owned = pushed_frames(q.iter());
    let dropped = if keep_front { q.split_off(1) } else { std::mem::take(&mut *q) };
    if started {
        rebuild_voice_bus(bus, voice, owned, |consumed, push| {
            let mut skip = consumed;
            for buf in q.iter() {
                for run in &buf.pushed {
                    push_unplayed(push, &buf.plan, run, voice.frame_bytes, &mut skip);
                }
            }
        });
    } else {
        voice_flush(bus, voice);
    }
    voice.logical_remaining.store(pushed_frames(q.iter()), Ordering::Release);
    voice
        .flushed
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .extend(dropped.into_iter().map(|b| b.context));
}

/// Ends the looping buffer after the iteration the mixer is playing: its runs past the first loop end the mixer has not pulled past leave the queue, the loop tail follows that loop end, and the bus is rebuilt from the mixer's cursor under its source lock so no pulled frame replays.
fn exit_voice_loop(bus: &Mixer, voice: &XAudio2SourceVoiceState) {
    let mut q = lock_queue(voice);
    let Some((front, following)) = q.make_contiguous().split_first_mut() else {
        return;
    };
    if !front.pushed.iter().any(|r| r.loop_end) {
        front.plan.exit_loop(false);
        return;
    }
    let owned = pushed_frames(std::iter::once(&*front).chain(following.iter()));
    rebuild_voice_bus(bus, voice, owned, |consumed, push| {
        let mut end = 0u64;
        let wrap = front.pushed.iter().position(|r| {
            end += r.frames;
            r.loop_end && end > consumed
        });
        let (removed, tail) = match wrap {
            Some(wrap) => {
                let removed: u64 = front.pushed.drain(wrap + 1..).map(|r| r.frames).sum();
                front.plan.exit_loop(true);
                (removed, front.plan.next_run(u64::MAX))
            }
            None => {
                front.plan.exit_loop(false);
                (0, None)
            }
        };
        let tail_frames = tail.as_ref().map_or(0, |run| run.frames);
        front.pushed.extend(tail);
        let mut skip = consumed;
        for buf in std::iter::once(&*front).chain(following.iter()) {
            for run in &buf.pushed {
                push_unplayed(push, &buf.plan, run, voice.frame_bytes, &mut skip);
            }
        }
        let remaining = voice.logical_remaining.load(Ordering::Acquire);
        voice
            .logical_remaining
            .store(remaining.saturating_sub(removed) + tail_frames, Ordering::Release);
    });
}

fn voice_callback(voice: &XAudio2SourceVoiceState, call: impl FnOnce(&XAudio2VoiceCallbackVtbl, *mut c_void)) {
    if voice.destroyed.load(Ordering::Acquire) {
        return;
    }
    let cb = voice.callback.load(Ordering::Acquire);
    if cb == 0 {
        return;
    }
    let this = cb as *mut *const XAudio2VoiceCallbackVtbl;
    if let Some(vtbl) = unsafe { (*this).as_ref() } {
        call(vtbl, this.cast());
    }
}

fn deliver_flushed(voice: &XAudio2SourceVoiceState, flushed: &[usize]) {
    for &ctx in flushed {
        voice_callback(voice, |v, this| unsafe { (v.on_buffer_end)(this, ctx as *mut c_void) });
    }
}

/// One voice callback in the order its frames were traversed, so a buffer's end is always reported before the next buffer's start.
enum VoiceCallbackEvent {
    BufferStart(usize),
    LoopEnd(usize),
    BufferEnd(usize),
    StreamEnd,
}

fn deliver_event(voice: &XAudio2SourceVoiceState, event: VoiceCallbackEvent) {
    voice_callback(voice, |v, this| unsafe {
        match event {
            VoiceCallbackEvent::BufferStart(ctx) => (v.on_buffer_start)(this, ctx as *mut c_void),
            VoiceCallbackEvent::LoopEnd(ctx) => (v.on_loop_end)(this, ctx as *mut c_void),
            VoiceCallbackEvent::BufferEnd(ctx) => (v.on_buffer_end)(this, ctx as *mut c_void),
            VoiceCallbackEvent::StreamEnd => (v.on_stream_end)(this),
        }
    });
}

pub(super) fn pump_xaudio2_quantum(bus: &Mixer, state: &XAudio2EngineState) {
    {
        let _cb_guard = state.engine_cb_lock.lock().unwrap_or_else(|e| e.into_inner());
        let start_cbs: Vec<usize> = state
            .engine_callbacks
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        for cb in start_cbs {
            if cb != 0 {
                let cb_ptr = cb as *mut *const XAudio2EngineCallbackVtbl;
                let vtbl = unsafe { *cb_ptr };
                if !vtbl.is_null() {
                    unsafe { ((*vtbl).on_processing_pass_start)(cb_ptr.cast()) };
                }
            }
        }
    }

    let voices: Vec<Arc<XAudio2SourceVoiceState>> = state
        .source_voices
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    for voice in voices {
        let _voice_guard = voice.callback_lock.lock().unwrap_or_else(|e| e.into_inner());
        if voice.destroyed.load(Ordering::Acquire) {
            continue;
        }
        let flushed = std::mem::take(&mut *voice.flushed.lock().unwrap_or_else(|e| e.into_inner()));
        if !voice.started.load(Ordering::Acquire) {
            deliver_flushed(&voice, &flushed);
            continue;
        }
        let freq_ratio = voice.mix.lock().map(|m| m.freq_ratio).unwrap_or(1.0);
        let quantum_frames = voice_quantum_frames(voice.sample_rate, freq_ratio);
        let quantum_bytes = (quantum_frames as usize).saturating_mul(voice.frame_bytes) as u32;

        voice_callback(&voice, |v, this| unsafe { (v.on_voice_processing_pass_start)(this, quantum_bytes) });
        deliver_flushed(&voice, &flushed);

        let mut events = Vec::new();
        let mut frames_consumed = 0u64;
        {
            let mut q = lock_queue(&voice);
            let logical_remaining = voice.logical_remaining.load(Ordering::Acquire);
            let mut budget = gated_quantum_budget(quantum_frames, bus.queued_frames(voice.stream), logical_remaining);
            while let Some(front) = q.front_mut() {
                if !front.started {
                    front.started = true;
                    events.push(VoiceCallbackEvent::BufferStart(front.context));
                }
                if !front.drained() {
                    while budget > 0 {
                        let Some(run) = front.pushed.front_mut() else {
                            break;
                        };
                        let take = run.frames.min(budget);
                        run.start += take;
                        run.frames -= take;
                        budget -= take;
                        frames_consumed = frames_consumed.saturating_add(take);
                        if run.frames > 0 {
                            break;
                        }
                        if front.pushed.pop_front().is_some_and(|done| done.loop_end) {
                            events.push(VoiceCallbackEvent::LoopEnd(front.context));
                        }
                    }
                }
                if !front.drained() {
                    break;
                }
                if let Some(buf) = q.pop_front() {
                    events.push(VoiceCallbackEvent::BufferEnd(buf.context));
                    if buf.end_of_stream {
                        events.push(VoiceCallbackEvent::StreamEnd);
                    }
                }
            }
            if frames_consumed > 0 {
                let next_rem = logical_remaining.saturating_sub(frames_consumed);
                voice.logical_remaining.store(next_rem, Ordering::Release);
            }
            refill_bus(bus, &voice, &mut q);
        }

        if frames_consumed > 0 {
            voice
                .samples_played
                .fetch_add(frames_consumed, Ordering::Relaxed);
        }

        for event in events {
            deliver_event(&voice, event);
        }

        voice_callback(&voice, |v, this| unsafe { (v.on_voice_processing_pass_end)(this) });
    }

    {
        let _cb_guard = state.engine_cb_lock.lock().unwrap_or_else(|e| e.into_inner());
        let end_cbs: Vec<usize> = state
            .engine_callbacks
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        for cb in end_cbs {
            if cb != 0 {
                let cb_ptr = cb as *mut *const XAudio2EngineCallbackVtbl;
                let vtbl = unsafe { *cb_ptr };
                if !vtbl.is_null() {
                    unsafe { ((*vtbl).on_processing_pass_end)(cb_ptr.cast()) };
                }
            }
        }
    }
}

pub(super) static XAUDIO2_VTBL: XAudio2Vtbl = XAudio2Vtbl {
    query_interface: xa2_qi,
    add_ref: xa2_add_ref,
    release: xa2_release,
    register_for_callbacks: xa2_reg_cb,
    unregister_for_callbacks: xa2_unreg_cb,
    create_mastering_voice: xa2_create_mastering,
    create_submix_voice: xa2_create_submix,
    create_source_voice: xa2_create_source,
    start_engine: xa2_start_engine,
    stop_engine: xa2_stop_engine,
    commit_changes: xa2_commit_changes,
    get_performance_data: xa2_get_perf,
    set_debug_configuration: xa2_set_debug,
};

pub(super) unsafe extern "win64" fn xa2_qi(
    this: *mut c_void,
    _riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    unsafe {
        *ppv = this;
        xa2_add_ref(this);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn xa2_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn xa2_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        let boxed = unsafe { Box::from_raw(this as *mut XAudio2Obj) };
        boxed.state.running.store(false, Ordering::Release);
        boxed.state.closed.store(true, Ordering::Release);
        let handle = boxed
            .state
            .thread_handle
            .lock()
            .ok()
            .and_then(|mut slot| slot.take());
        if let Some(h) = handle {
            if h.thread().id() != std::thread::current().id() {
                let _ = h.join();
            }
        }
        drop(boxed);
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn xa2_reg_cb(this: *mut c_void, cb: *mut c_void) -> i32 {
    tracing::debug!(cb = cb as usize, "IXAudio2::RegisterForCallbacks");
    if cb.is_null() {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    if let Ok(mut list) = obj.state.engine_callbacks.lock() {
        let addr = cb as usize;
        if !list.contains(&addr) {
            list.push(addr);
        }
    }
    S_OK
}

pub(super) unsafe extern "win64" fn xa2_unreg_cb(this: *mut c_void, cb: *mut c_void) {
    if cb.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    if let Ok(mut list) = obj.state.engine_callbacks.lock() {
        let addr = cb as usize;
        list.retain(|&x| x != addr);
    }
    let cur_tid = unsafe { libc::syscall(libc::SYS_gettid) as u64 };
    if obj.state.engine_tid.load(Ordering::Acquire) != cur_tid {
        let _drain = obj
            .state
            .engine_cb_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
    }
}

pub(super) unsafe extern "win64" fn xa2_create_mastering(
    _this: *mut c_void,
    pp_voice: *mut *mut c_void,
    channels: u32,
    sample_rate: u32,
    _flags: u32,
    _device_id: *const u16,
    _effect_chain: *const c_void,
    _category: u32,
) -> i32 {
    if pp_voice.is_null() {
        return E_POINTER;
    }
    let ch = if channels == 0 { 2 } else { channels };
    let rate = if sample_rate == 0 {
        48_000
    } else {
        sample_rate
    };
    BUS.set_master_gain(1.0);
    unsafe { new_gain_voice(pp_voice, ch, rate, true) };
    S_OK
}

unsafe fn new_gain_voice(pp_voice: *mut *mut c_void, channels: u32, sample_rate: u32, master: bool) {
    let voice = Box::new(XAudio2MasteringVoiceObj {
        vtbl: &XAUDIO2_MASTERING_VTBL,
        channels,
        sample_rate,
        master,
        volume: Mutex::new(1.0),
    });
    unsafe { *pp_voice = Box::into_raw(voice).cast() };
}

pub(super) unsafe extern "win64" fn xa2_create_submix(
    _this: *mut c_void,
    pp_voice: *mut *mut c_void,
    channels: u32,
    sample_rate: u32,
    _flags: u32,
    _stage: u32,
    _send_list: *const c_void,
    _effect_chain: *const c_void,
) -> i32 {
    if pp_voice.is_null() {
        return E_POINTER;
    }
    let ch = if channels == 0 { 2 } else { channels };
    let rate = if sample_rate == 0 { 48_000 } else { sample_rate };
    unsafe { new_gain_voice(pp_voice, ch, rate, false) };
    S_OK
}

pub(super) unsafe extern "win64" fn xa2_create_source(
    this: *mut c_void,
    pp_voice: *mut *mut c_void,
    p_format: *const WaveFormatEx,
    _flags: u32,
    max_freq_ratio: f32,
    p_callback: *mut c_void,
    _send_list: *const c_void,
    _effect_chain: *const c_void,
) -> i32 {
    if pp_voice.is_null() {
        return E_POINTER;
    }
    if p_format.is_null() {
        return XAUDIO2_E_INVALID_CALL;
    }
    let engine = unsafe { &*(this as *const XAudio2Obj) };
    let base = unsafe { ptr::read_unaligned(p_format) };
    let (tag, channels, sample_rate, align) = (
        base.w_format_tag,
        base.n_channels,
        base.n_samples_per_sec,
        base.n_block_align,
    );
    let (pcm, stream, channels, sample_rate, frame_bytes) = match unsafe { read_wave_format(p_format) } {
        Ok(fmt) => {
            let stream = open_output_source(fmt.pcm.channels, fmt.sample_rate);
            BUS.set_paused(stream, true);
            (Some(fmt.pcm), stream, fmt.pcm.channels, fmt.sample_rate, fmt.pcm.frame_bytes())
        }
        Err(FormatError::Invalid) => return XAUDIO2_E_INVALID_CALL,
        Err(FormatError::Unsupported) => {
            tracing::warn!(tag, channels, sample_rate, "IXAudio2::CreateSourceVoice: format cannot be mixed, the voice will be silent");
            let frame_bytes = if align == 0 { usize::from(channels) * 2 } else { usize::from(align) };
            (None, 0, channels, sample_rate, frame_bytes)
        }
    };
    let max_freq_ratio = if max_freq_ratio.is_finite() {
        max_freq_ratio.clamp(MIN_FREQ_RATIO, MAX_FREQ_RATIO_LIMIT)
    } else {
        MAX_FREQ_RATIO_LIMIT
    };
    let voice_state = Arc::new(XAudio2SourceVoiceState {
        channels: u32::from(channels),
        sample_rate,
        frame_bytes,
        pcm,
        max_freq_ratio,
        stream,
        mix: Mutex::new(VoiceMix {
            volume: 1.0,
            channel_volumes: vec![1.0; usize::from(channels)],
            output: None,
            freq_ratio: 1.0,
        }),
        callback: AtomicUsize::new(p_callback as usize),
        started: AtomicBool::new(false),
        destroyed: AtomicBool::new(false),
        samples_played: AtomicU64::new(0),
        queued_buffers: Mutex::new(VecDeque::new()),
        flushed: Mutex::new(Vec::new()),
        logical_remaining: AtomicU64::new(0),
        decode_scratch: Mutex::new(Vec::with_capacity(usize::from(channels) * 512)),
        callback_lock: Mutex::new(()),
        engine: Arc::clone(&engine.state),
    });
    if let Ok(mut list) = engine.state.source_voices.lock() {
        list.push(Arc::clone(&voice_state));
    }
    let voice = Box::new(XAudio2SourceVoiceObj {
        vtbl: &XAUDIO2_SOURCE_VTBL,
        state: voice_state,
    });
    unsafe { *pp_voice = Box::into_raw(voice).cast() };
    S_OK
}

pub(super) unsafe extern "win64" fn xa2_start_engine(this: *mut c_void) -> i32 {
    tracing::debug!("IXAudio2::StartEngine");
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    obj.state.running.store(true, Ordering::Release);
    S_OK
}

pub(super) unsafe extern "win64" fn xa2_stop_engine(this: *mut c_void) {
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    obj.state.running.store(false, Ordering::Release);
}

pub(super) unsafe extern "win64" fn xa2_commit_changes(_this: *mut c_void, _op_set: u32) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn xa2_get_perf(_this: *mut c_void, p_perf: *mut c_void) {
    if !p_perf.is_null() {
        unsafe { ptr::write_bytes(p_perf.cast::<u8>(), 0, 64) };
    }
}

pub(super) unsafe extern "win64" fn xa2_set_debug(
    _this: *mut c_void,
    _cfg: *const c_void,
    _reserved: *mut c_void,
) {
}

pub(super) static XAUDIO2_MASTERING_VTBL: XAudio2MasteringVtbl = XAudio2MasteringVtbl {
    get_voice_details: mv_get_details,
    set_output_voices: voice_ok_1,
    set_effect_chain: voice_set_effect_chain,
    enable_effect: voice_toggle_effect,
    disable_effect: voice_toggle_effect,
    get_effect_state: voice_noop_effect_state,
    set_effect_parameters: voice_set_effect_parameters,
    get_effect_parameters: voice_ok_3,
    set_filter_parameters: voice_set_filter_parameters,
    get_filter_parameters: voice_noop_ptr,
    set_output_filter_parameters: voice_set_output_filter_parameters,
    get_output_filter_parameters: voice_noop_2ptr,
    set_volume: mv_set_volume,
    get_volume: mv_get_volume,
    set_channel_volumes: voice_ok_ch_vol,
    get_channel_volumes: voice_noop_ch_vol,
    set_output_matrix: voice_ok_matrix,
    get_output_matrix: voice_noop_matrix,
    destroy_voice: mv_destroy,
    get_channel_mask: mv_get_channel_mask,
};

pub(super) static XAUDIO2_SOURCE_VTBL: XAudio2SourceVtbl = XAudio2SourceVtbl {
    get_voice_details: sv_get_details,
    set_output_voices: voice_ok_1,
    set_effect_chain: voice_set_effect_chain,
    enable_effect: voice_toggle_effect,
    disable_effect: voice_toggle_effect,
    get_effect_state: voice_noop_effect_state,
    set_effect_parameters: voice_set_effect_parameters,
    get_effect_parameters: voice_ok_3,
    set_filter_parameters: voice_set_filter_parameters,
    get_filter_parameters: voice_noop_ptr,
    set_output_filter_parameters: voice_set_output_filter_parameters,
    get_output_filter_parameters: voice_noop_2ptr,
    set_volume: sv_set_volume,
    get_volume: sv_get_volume,
    set_channel_volumes: sv_set_channel_volumes,
    get_channel_volumes: sv_get_channel_volumes,
    set_output_matrix: sv_set_output_matrix,
    get_output_matrix: sv_get_output_matrix,
    destroy_voice: sv_destroy,
    start: sv_start,
    stop: sv_stop,
    submit_source_buffer: sv_submit_buffer,
    flush_source_buffers: sv_flush,
    discontinuity: sv_ok_0,
    exit_loop: sv_exit_loop,
    get_state: sv_get_state,
    set_frequency_ratio: sv_set_freq_ratio,
    get_frequency_ratio: sv_get_freq_ratio,
    set_source_sample_rate: sv_ok_1,
};

pub(super) unsafe extern "win64" fn voice_ok_1(_this: *mut c_void, _a: *const c_void) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn voice_set_effect_chain(_this: *mut c_void, chain: *const c_void) -> i32 {
    if !chain.is_null() {
        EFFECT_IGNORED.hit();
    }
    S_OK
}

pub(super) unsafe extern "win64" fn voice_toggle_effect(_this: *mut c_void, _index: u32, _op: u32) -> i32 {
    EFFECT_IGNORED.hit();
    S_OK
}

pub(super) unsafe extern "win64" fn voice_ok_3(_this: *mut c_void, _a: u32, _b: *mut c_void, _c: u32) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn voice_set_effect_parameters(
    _this: *mut c_void,
    _index: u32,
    params: *const c_void,
    _size: u32,
    _op: u32,
) -> i32 {
    if !params.is_null() {
        EFFECT_IGNORED.hit();
    }
    S_OK
}

pub(super) unsafe extern "win64" fn voice_set_filter_parameters(
    _this: *mut c_void,
    params: *const c_void,
    _op: u32,
) -> i32 {
    if !params.is_null() {
        FILTER_IGNORED.hit();
    }
    S_OK
}

pub(super) unsafe extern "win64" fn voice_set_output_filter_parameters(
    _this: *mut c_void,
    _dest: *mut c_void,
    params: *const c_void,
    _op: u32,
) -> i32 {
    if !params.is_null() {
        FILTER_IGNORED.hit();
    }
    S_OK
}

pub(super) unsafe extern "win64" fn voice_ok_ch_vol(
    _this: *mut c_void,
    _ch: u32,
    _vols: *const f32,
    _op: u32,
) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn voice_ok_matrix(
    _this: *mut c_void,
    _dest: *mut c_void,
    _src: u32,
    _dst: u32,
    _m: *const f32,
    _op: u32,
) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn voice_noop_effect_state(_this: *mut c_void, _idx: u32, enabled: *mut i32) {
    if !enabled.is_null() {
        unsafe { *enabled = 0 };
    }
}

pub(super) unsafe extern "win64" fn voice_noop_ptr(_this: *mut c_void, _p: *mut c_void) {}

pub(super) unsafe extern "win64" fn voice_noop_2ptr(_this: *mut c_void, _a: *mut c_void, _b: *mut c_void) {}

pub(super) unsafe extern "win64" fn voice_noop_ch_vol(_this: *mut c_void, ch: u32, vols: *mut f32) {
    if !vols.is_null() {
        for i in 0..ch as usize {
            unsafe { *vols.add(i) = 1.0 };
        }
    }
}

pub(super) unsafe extern "win64" fn voice_noop_matrix(
    _this: *mut c_void,
    _dest: *mut c_void,
    _src: u32,
    _dst: u32,
    _m: *mut f32,
) {
}

pub(super) unsafe extern "win64" fn mv_get_details(this: *mut c_void, details: *mut XAudio2VoiceDetails) {
    if details.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2MasteringVoiceObj) };
    unsafe {
        *details = XAudio2VoiceDetails {
            creation_flags: 0,
            active_flags: 0,
            input_channels: obj.channels,
            input_sample_rate: obj.sample_rate,
        };
    }
}

/// Only the mastering voice drives the bus master gain; a submix keeps its volume without touching it.
fn gain_voice_set_volume(bus: &Mixer, voice: &XAudio2MasteringVoiceObj, volume: f32) -> i32 {
    let Some(volume) = clamp_volume(volume) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    if let Ok(mut v) = voice.volume.lock() {
        *v = volume;
    }
    if voice.master {
        bus.set_master_gain(volume);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn mv_set_volume(this: *mut c_void, vol: f32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2MasteringVoiceObj) };
    gain_voice_set_volume(&BUS, obj, vol)
}

pub(super) unsafe extern "win64" fn mv_get_volume(this: *mut c_void, p_vol: *mut f32) {
    if p_vol.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2MasteringVoiceObj) };
    let vol = obj.volume.lock().map(|v| *v).unwrap_or(1.0);
    unsafe { *p_vol = vol };
}

pub(super) unsafe extern "win64" fn mv_destroy(this: *mut c_void) {
    let voice = unsafe { Box::from_raw(this as *mut XAudio2MasteringVoiceObj) };
    if voice.master {
        BUS.set_master_gain(1.0);
    }
}

pub(super) unsafe extern "win64" fn mv_get_channel_mask(_this: *mut c_void, p_mask: *mut u32) -> i32 {
    if !p_mask.is_null() {
        unsafe { *p_mask = 0x3 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sv_get_details(this: *mut c_void, details: *mut XAudio2VoiceDetails) {
    if details.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    unsafe {
        *details = XAudio2VoiceDetails {
            creation_flags: 0,
            active_flags: 0,
            input_channels: obj.state.channels,
            input_sample_rate: obj.state.sample_rate,
        };
    }
}

pub(super) unsafe extern "win64" fn sv_set_volume(this: *mut c_void, vol: f32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    voice_set_volume(&BUS, &obj.state, vol)
}

pub(super) unsafe extern "win64" fn sv_get_volume(this: *mut c_void, p_vol: *mut f32) {
    if p_vol.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    unsafe { *p_vol = voice_mix(&obj.state).volume };
}

pub(super) unsafe extern "win64" fn sv_set_channel_volumes(
    this: *mut c_void,
    channels: u32,
    vols: *const f32,
    _op: u32,
) -> i32 {
    if vols.is_null() {
        return XAUDIO2_E_INVALID_CALL;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    if channels != obj.state.channels {
        return XAUDIO2_E_INVALID_CALL;
    }
    let vols = unsafe { std::slice::from_raw_parts(vols, channels as usize) };
    voice_set_channel_volumes(&BUS, &obj.state, vols)
}

pub(super) unsafe extern "win64" fn sv_get_channel_volumes(this: *mut c_void, channels: u32, vols: *mut f32) {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    if vols.is_null() || channels != obj.state.channels {
        return;
    }
    let mix = voice_mix(&obj.state);
    for (i, v) in mix.channel_volumes.iter().enumerate() {
        unsafe { *vols.add(i) = *v };
    }
}

pub(super) unsafe extern "win64" fn sv_set_output_matrix(
    this: *mut c_void,
    _dest: *mut c_void,
    src_channels: u32,
    dst_channels: u32,
    levels: *const f32,
    _op: u32,
) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    let in_range = (1..=MAX_OUTPUT_CHANNELS).contains(&dst_channels);
    if levels.is_null() || src_channels != obj.state.channels || !in_range {
        return XAUDIO2_E_INVALID_CALL;
    }
    let levels = unsafe { std::slice::from_raw_parts(levels, (src_channels * dst_channels) as usize) };
    voice_set_output_matrix(&BUS, &obj.state, dst_channels, levels)
}

pub(super) unsafe extern "win64" fn sv_get_output_matrix(
    this: *mut c_void,
    _dest: *mut c_void,
    src_channels: u32,
    dst_channels: u32,
    levels: *mut f32,
) {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    if levels.is_null() || src_channels != obj.state.channels {
        return;
    }
    let mix = voice_mix(&obj.state);
    if let Some(o) = mix.output.as_ref().filter(|o| o.dst_channels == dst_channels) {
        for (i, l) in o.levels.iter().enumerate() {
            unsafe { *levels.add(i) = *l };
        }
    }
}

pub(super) unsafe extern "win64" fn sv_destroy(this: *mut c_void) {
    let obj = unsafe { Box::from_raw(this as *mut XAudio2SourceVoiceObj) };
    obj.state.destroyed.store(true, Ordering::Release);
    obj.state.started.store(false, Ordering::Release);
    obj.state.callback.store(0, Ordering::Release);
    obj.state.flushed.lock().unwrap_or_else(|e| e.into_inner()).clear();
    if let Ok(mut list) = obj.state.engine.source_voices.lock() {
        list.retain(|v| !Arc::ptr_eq(v, &obj.state));
    }
    let cur_tid = unsafe { libc::syscall(libc::SYS_gettid) as u64 };
    if obj.state.engine.engine_tid.load(Ordering::Acquire) != cur_tid {
        let _drain = obj
            .state
            .callback_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
    }
    close_output_source(obj.state.stream);
}

pub(super) unsafe extern "win64" fn sv_start(this: *mut c_void, _flags: u32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    voice_set_playing(&BUS, &obj.state, true);
    S_OK
}

pub(super) unsafe extern "win64" fn sv_stop(this: *mut c_void, _flags: u32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    voice_set_playing(&BUS, &obj.state, false);
    S_OK
}

pub(super) unsafe extern "win64" fn sv_submit_buffer(
    this: *mut c_void,
    p_buffer: *const XAudio2Buffer,
    _p_wmwa: *const c_void,
) -> i32 {
    if p_buffer.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    let buf = unsafe { &*p_buffer };
    let bytes = if buf.p_audio_data.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(buf.p_audio_data, buf.audio_bytes as usize) }
    };
    submit_buffer(&BUS, &obj.state, buf, bytes)
}

pub(super) unsafe extern "win64" fn sv_flush(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    flush_source_buffers(&BUS, &obj.state);
    S_OK
}

pub(super) unsafe extern "win64" fn sv_ok_0(_this: *mut c_void) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn sv_exit_loop(this: *mut c_void, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    exit_voice_loop(&BUS, &obj.state);
    S_OK
}

pub(super) unsafe extern "win64" fn sv_ok_1(_this: *mut c_void, _a: u32) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn sv_get_state(
    this: *mut c_void,
    p_state: *mut XAudio2VoiceState,
    _flags: u32,
) {
    if p_state.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    let (buffers_queued, current_ctx) = obj
        .state
        .queued_buffers
        .lock()
        .map(|q| {
            (
                q.len() as u32,
                q.front()
                    .map(|b| b.context as *mut c_void)
                    .unwrap_or(ptr::null_mut()),
            )
        })
        .unwrap_or((0, ptr::null_mut()));
    unsafe {
        *p_state = XAudio2VoiceState {
            p_current_buffer_context: current_ctx,
            buffers_queued,
            samples_played: obj.state.samples_played.load(Ordering::Relaxed),
        };
    }
}

pub(super) unsafe extern "win64" fn sv_set_freq_ratio(this: *mut c_void, ratio: f32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    voice_set_freq_ratio(&BUS, &obj.state, ratio)
}

pub(super) unsafe extern "win64" fn sv_get_freq_ratio(this: *mut c_void, p_ratio: *mut f32) {
    if p_ratio.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    unsafe { *p_ratio = voice_mix(&obj.state).freq_ratio };
}

pub(super) unsafe extern "win64" fn xaudio2_create(
    pp_xaudio2: *mut *mut c_void,
    flags: u32,
    processor: u32,
) -> i32 {
    tracing::debug!(flags, processor, "XAudio2Create");
    if pp_xaudio2.is_null() {
        return E_POINTER;
    }
    let state = Arc::new(XAudio2EngineState {
        running: AtomicBool::new(true),
        closed: AtomicBool::new(false),
        engine_tid: AtomicU64::new(0),
        engine_cb_lock: Mutex::new(()),
        engine_callbacks: Mutex::new(Vec::new()),
        source_voices: Mutex::new(Vec::new()),
        thread_handle: Mutex::new(None),
    });
    if let Err(err) = spawn_xaudio2_engine_thread(&state) {
        let count = ENGINE_SPAWN_FAILED.hit();
        if should_warn_pow2(count) {
            tracing::warn!(%err, count, "XAudio2Create: the engine thread could not be spawned");
        }
        return E_OUTOFMEMORY;
    }
    let obj = Box::new(XAudio2Obj {
        vtbl: &XAUDIO2_VTBL,
        refs: AtomicU32::new(1),
        state,
    });
    unsafe { *pp_xaudio2 = Box::into_raw(obj).cast() };
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    const S16_STEREO: PcmFormat = PcmFormat {
        kind: SampleKind::Int,
        bits: 16,
        channels: 2,
    };

    fn engine() -> Arc<XAudio2EngineState> {
        Arc::new(XAudio2EngineState {
            running: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            engine_tid: AtomicU64::new(0),
            engine_cb_lock: Mutex::new(()),
            engine_callbacks: Mutex::new(Vec::new()),
            source_voices: Mutex::new(Vec::new()),
            thread_handle: Mutex::new(None),
        })
    }

    fn voice(bus: &Mixer, pcm: PcmFormat, rate: u32) -> Arc<XAudio2SourceVoiceState> {
        voice_in(&engine(), bus, pcm, rate)
    }

    fn voice_in(engine: &Arc<XAudio2EngineState>, bus: &Mixer, pcm: PcmFormat, rate: u32) -> Arc<XAudio2SourceVoiceState> {
        let stream = bus.open(pcm.channels, rate);
        bus.set_paused(stream, true);
        Arc::new(XAudio2SourceVoiceState {
            channels: u32::from(pcm.channels),
            sample_rate: rate,
            frame_bytes: pcm.frame_bytes(),
            pcm: Some(pcm),
            max_freq_ratio: 2.0,
            stream,
            mix: Mutex::new(VoiceMix {
                volume: 1.0,
                channel_volumes: vec![1.0; usize::from(pcm.channels)],
                output: None,
                freq_ratio: 1.0,
            }),
            callback: AtomicUsize::new(0),
            started: AtomicBool::new(false),
            destroyed: AtomicBool::new(false),
            samples_played: AtomicU64::new(0),
            queued_buffers: Mutex::new(VecDeque::new()),
            flushed: Mutex::new(Vec::new()),
            logical_remaining: AtomicU64::new(0),
            decode_scratch: Mutex::new(Vec::new()),
            callback_lock: Mutex::new(()),
            engine: Arc::clone(engine),
        })
    }

    fn s16_stereo(frames: usize, l: i16, r: i16) -> Vec<u8> {
        (0..frames)
            .flat_map(|_| [l.to_le_bytes(), r.to_le_bytes()].concat())
            .collect()
    }

    fn pull(bus: &Mixer, frames: usize) -> Vec<f32> {
        let mut out = vec![9.0; frames * 2];
        bus.pull(&mut out);
        out
    }

    fn play(bus: &Mixer, v: &XAudio2SourceVoiceState, bytes: &[u8]) {
        voice_submit(bus, v, bytes);
        voice_set_playing(bus, v, true);
    }

    #[test]
    fn submit_converts_integer_pcm_to_unit_floats_and_counts_frames() {
        let bus = Mixer::new();
        let v = voice(&bus, S16_STEREO, 48_000);
        let frames = voice_submit(&bus, &v, &s16_stereo(100, 16_384, -16_384));
        assert_eq!(frames, 100);
        assert_eq!(bus.queued_frames(v.stream), Some(100));
        voice_set_playing(&bus, &v, true);
        assert!(pull(&bus, 100).chunks_exact(2).all(|f| f == [0.5, -0.5]));
    }

    #[test]
    fn source_volume_reaches_the_bus_gain() {
        let bus = Mixer::new();
        let v = voice(&bus, S16_STEREO, 48_000);
        assert_eq!(voice_set_volume(&bus, &v, 0.5), S_OK);
        play(&bus, &v, &s16_stereo(10, 16_384, 8_192));
        assert!(pull(&bus, 10).chunks_exact(2).all(|f| f == [0.25, 0.125]));
        assert_eq!(voice_set_volume(&bus, &v, f32::NAN), XAUDIO2_E_INVALID_CALL);
        assert_eq!(voice_mix(&v).volume, 0.5);
    }

    #[test]
    fn output_matrix_levels_are_source_major_and_fold_into_stereo() {
        let bus = Mixer::new();
        let v = voice(&bus, S16_STEREO, 48_000);
        assert_eq!(voice_set_output_matrix(&bus, &v, 2, &[1.0, 0.5, 0.0, 1.0]), S_OK);
        play(&bus, &v, &s16_stereo(10, 13_107, 6_554));
        let out = pull(&bus, 10);
        let (l, r) = (13_107.0 / 32_768.0, 6_554.0 / 32_768.0);
        assert!(out.chunks_exact(2).all(|f| (f[0] - l).abs() < 1e-6 && (f[1] - (0.5 * l + r)).abs() < 1e-6));
    }

    #[test]
    fn output_matrix_to_a_mono_destination_sums_into_both_sides() {
        let bus = Mixer::new();
        let v = voice(&bus, S16_STEREO, 48_000);
        assert_eq!(voice_set_output_matrix(&bus, &v, 1, &[1.0, 0.0]), S_OK);
        play(&bus, &v, &s16_stereo(10, 16_384, 16_384));
        let side = std::f32::consts::FRAC_1_SQRT_2 * 0.5;
        assert!(pull(&bus, 10).iter().all(|s| (*s - side).abs() < 1e-6));
    }

    #[test]
    fn channel_volumes_scale_each_source_channel_before_the_matrix() {
        let bus = Mixer::new();
        let v = voice(&bus, S16_STEREO, 48_000);
        assert_eq!(voice_set_channel_volumes(&bus, &v, &[1.0, 0.5]), S_OK);
        play(&bus, &v, &s16_stereo(10, 16_384, 16_384));
        assert!(pull(&bus, 10).chunks_exact(2).all(|f| f == [0.5, 0.25]));
        assert_eq!(voice_set_channel_volumes(&bus, &v, &[1.0]), XAUDIO2_E_INVALID_CALL);
    }

    #[test]
    fn bad_output_matrices_are_refused_and_leave_the_voice_unchanged() {
        let bus = Mixer::new();
        let v = voice(&bus, S16_STEREO, 48_000);
        assert_eq!(voice_set_output_matrix(&bus, &v, 2, &[1.0; 3]), XAUDIO2_E_INVALID_CALL);
        assert_eq!(voice_set_output_matrix(&bus, &v, 0, &[]), XAUDIO2_E_INVALID_CALL);
        assert_eq!(voice_set_output_matrix(&bus, &v, 2, &[f32::NAN; 4]), XAUDIO2_E_INVALID_CALL);
        assert!(voice_mix(&v).output.is_none());
    }

    #[test]
    fn mastering_volume_drives_the_bus_master_gain_but_a_submix_does_not() {
        let bus = Mixer::new();
        let v = voice(&bus, S16_STEREO, 48_000);
        let new = |master| XAudio2MasteringVoiceObj {
            vtbl: &XAUDIO2_MASTERING_VTBL,
            channels: 2,
            sample_rate: 48_000,
            master,
            volume: Mutex::new(1.0),
        };
        let (mastering, submix) = (new(true), new(false));
        assert_eq!(gain_voice_set_volume(&bus, &submix, 0.0), S_OK);
        play(&bus, &v, &s16_stereo(10, 16_384, 16_384));
        assert!(pull(&bus, 10).iter().all(|s| *s == 0.5));
        assert_eq!(gain_voice_set_volume(&bus, &mastering, 0.5), S_OK);
        voice_submit(&bus, &v, &s16_stereo(10, 16_384, 16_384));
        assert!(pull(&bus, 10).iter().all(|s| *s == 0.25));
        assert_eq!(*mastering.volume.lock().unwrap(), 0.5);
        assert_eq!(gain_voice_set_volume(&bus, &mastering, f32::INFINITY), XAUDIO2_E_INVALID_CALL);
    }

    #[test]
    fn frequency_ratio_changes_playback_speed_and_is_clamped_to_the_voice_maximum() {
        let bus = Mixer::new();
        let v = voice(&bus, PcmFormat { kind: SampleKind::Int, bits: 16, channels: 1 }, 48_000);
        assert!(bus.set_matrix(v.stream, &[1.0, 1.0]));
        let ramp: Vec<u8> = (0..400i16).flat_map(|i| (i * 50).to_le_bytes()).collect();
        voice_submit(&bus, &v, &ramp);
        assert_eq!(voice_set_freq_ratio(&bus, &v, 2.0), S_OK);
        voice_set_playing(&bus, &v, true);
        pull(&bus, 100);
        assert_eq!(bus.queued_frames(v.stream), Some(200));
        assert_eq!(voice_set_freq_ratio(&bus, &v, 8.0), S_OK);
        assert_eq!(voice_mix(&v).freq_ratio, 2.0);
        assert_eq!(voice_set_freq_ratio(&bus, &v, f32::NAN), XAUDIO2_E_INVALID_CALL);
        assert_eq!(voice_set_freq_ratio(&bus, &v, 0.0), S_OK);
        assert_eq!(voice_mix(&v).freq_ratio, MIN_FREQ_RATIO);
    }

    #[test]
    fn pump_budget_follows_the_frequency_ratio_and_gates_on_the_mixer_backlog() {
        assert_eq!(voice_quantum_frames(48_000, 1.0), 256);
        assert_eq!(voice_quantum_frames(24_000, 1.0), 128);
        assert_eq!(voice_quantum_frames(48_000, 2.0), 512);
        assert_eq!(voice_quantum_frames(48_000, MIN_FREQ_RATIO), 1);
        assert_eq!(gated_quantum_budget(256, None, 0), 256);
        assert_eq!(gated_quantum_budget(256, Some(1_024), 0), 256);
        assert_eq!(gated_quantum_budget(256, Some(1_025), 0), 0);
        assert_eq!(gated_quantum_budget(256, Some(5_000), 4_000), 256);
    }

    #[test]
    fn stop_pauses_without_losing_the_queue_and_flush_discards_it() {
        let bus = Mixer::new();
        let v = voice(&bus, S16_STEREO, 48_000);
        play(&bus, &v, &s16_stereo(100, 16_384, 16_384));
        pull(&bus, 30);
        voice_set_playing(&bus, &v, false);
        assert!(pull(&bus, 100).iter().all(|s| *s == 0.0));
        assert_eq!(bus.queued_frames(v.stream), Some(70));
        voice_flush(&bus, &v);
        assert_eq!(bus.queued_frames(v.stream), Some(0));
    }

    #[repr(C)]
    struct TestCb {
        vtbl: *const XAudio2VoiceCallbackVtbl,
        events: Mutex<Vec<(char, usize)>>,
    }

    fn log_event(this: *mut c_void, kind: char, ctx: *mut c_void) {
        unsafe { &*(this as *const TestCb) }.events.lock().unwrap().push((kind, ctx as usize));
    }

    unsafe extern "win64" fn cb_pass_start(_: *mut c_void, _: u32) {}
    unsafe extern "win64" fn cb_pass_end(_: *mut c_void) {}
    unsafe extern "win64" fn cb_stream_end(_: *mut c_void) {}
    unsafe extern "win64" fn cb_voice_error(_: *mut c_void, _: *mut c_void, _: i32) {}
    unsafe extern "win64" fn cb_buffer_start(this: *mut c_void, ctx: *mut c_void) {
        log_event(this, 'S', ctx);
    }
    unsafe extern "win64" fn cb_buffer_end(this: *mut c_void, ctx: *mut c_void) {
        log_event(this, 'E', ctx);
    }
    unsafe extern "win64" fn cb_loop_end(this: *mut c_void, ctx: *mut c_void) {
        log_event(this, 'L', ctx);
    }

    static TEST_CB_VTBL: XAudio2VoiceCallbackVtbl = XAudio2VoiceCallbackVtbl {
        on_voice_processing_pass_start: cb_pass_start,
        on_voice_processing_pass_end: cb_pass_end,
        on_stream_end: cb_stream_end,
        on_buffer_start: cb_buffer_start,
        on_buffer_end: cb_buffer_end,
        on_loop_end: cb_loop_end,
        on_voice_error: cb_voice_error,
    };

    struct Rig {
        bus: Mixer,
        engine: Arc<XAudio2EngineState>,
        voice: Arc<XAudio2SourceVoiceState>,
        cb: Box<TestCb>,
    }

    impl Rig {
        fn new() -> Self {
            let bus = Mixer::new();
            let engine = engine();
            let voice = voice_in(&engine, &bus, S16_STEREO, 48_000);
            let cb = Box::new(TestCb {
                vtbl: &TEST_CB_VTBL,
                events: Mutex::new(Vec::new()),
            });
            voice.callback.store(&*cb as *const TestCb as usize, Ordering::Release);
            engine.source_voices.lock().unwrap().push(Arc::clone(&voice));
            Self { bus, engine, voice, cb }
        }

        fn start(&self) {
            voice_set_playing(&self.bus, &self.voice, true);
        }

        fn submit(&self, buf: &XAudio2Buffer, bytes: &[u8]) -> i32 {
            submit_buffer(&self.bus, &self.voice, buf, bytes)
        }

        fn pump(&self) {
            pump_xaudio2_quantum(&self.bus, &self.engine);
        }

        fn run(&self, rounds: usize) -> Vec<f32> {
            let mut out = Vec::new();
            for _ in 0..rounds {
                self.pump();
                let ready = self.bus.queued_frames(self.voice.stream).unwrap_or(0).min(256) as usize;
                if ready > 0 {
                    out.extend(pull(&self.bus, ready));
                }
            }
            out
        }

        fn events(&self) -> Vec<(char, usize)> {
            self.cb.events.lock().unwrap().clone()
        }

        fn count(&self, kind: char) -> usize {
            self.events().iter().filter(|e| e.0 == kind).count()
        }

        fn queued(&self) -> usize {
            lock_queue(&self.voice).len()
        }
    }

    fn marked_frame(i: usize) -> i16 {
        ((i + 1) * 256) as i16
    }

    fn ramp(frames: usize) -> Vec<u8> {
        (0..frames)
            .flat_map(|i| [marked_frame(i).to_le_bytes(), marked_frame(i).to_le_bytes()].concat())
            .collect()
    }

    fn left_frames(out: &[f32]) -> Vec<usize> {
        out.chunks_exact(2).map(|f| (f[0] * 128.0).round() as usize - 1).collect()
    }

    fn buffer(bytes: &[u8], ctx: usize) -> XAudio2Buffer {
        XAudio2Buffer {
            flags: 0,
            audio_bytes: bytes.len() as u32,
            p_audio_data: bytes.as_ptr(),
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            p_context: ctx as *mut c_void,
        }
    }

    #[test]
    fn flush_delivers_on_buffer_end_for_each_flushed_buffer_on_engine_pump() {
        let rig = Rig::new();
        let data = ramp(10);
        for ctx in [0x10, 0x20, 0x30] {
            assert_eq!(rig.submit(&buffer(&data, ctx), &data), S_OK);
        }
        flush_source_buffers(&rig.bus, &rig.voice);
        assert_eq!(rig.queued(), 0);
        assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 0);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(0));
        assert!(rig.events().is_empty());
        rig.pump();
        assert_eq!(rig.events(), [('E', 0x10), ('E', 0x20), ('E', 0x30)]);
        rig.pump();
        assert_eq!(rig.events().len(), 3);

        let rig = Rig::new();
        let long = s16_stereo(2_000, 100, 100);
        for ctx in [1, 2, 3] {
            assert_eq!(rig.submit(&buffer(&long, ctx), &long), S_OK);
        }
        rig.start();
        rig.pump();
        flush_source_buffers(&rig.bus, &rig.voice);
        assert_eq!(rig.queued(), 1);
        assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 1_744);
        assert_eq!(
            rig.bus.queued_frames(rig.voice.stream),
            Some(2_000),
            "the 256 frames the pump retired but the mixer has not pulled still play"
        );
        rig.run(10);
        assert_eq!(rig.events(), [('S', 1), ('E', 2), ('E', 3), ('E', 1)]);
    }

    #[test]
    fn play_begin_length_slices_frames() {
        let rig = Rig::new();
        let data = ramp(100);
        let sliced = XAudio2Buffer { play_begin: 10, play_length: 20, ..buffer(&data, 1) };
        assert_eq!(rig.submit(&sliced, &data), S_OK);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(20));
        rig.start();
        assert_eq!(left_frames(&rig.run(1)), (10..30).collect::<Vec<_>>());
        assert_eq!(rig.events(), [('S', 1), ('E', 1)]);

        let to_end = XAudio2Buffer { play_begin: 90, play_length: 10, ..buffer(&data, 2) };
        assert_eq!(rig.submit(&to_end, &data), S_OK);
        assert_eq!(left_frames(&rig.run(1)), (90..100).collect::<Vec<_>>());

        for (begin, length) in [(101, 0), (90, 0), (1, 0), (90, 11), (0, 101)] {
            let bad = XAudio2Buffer { play_begin: begin, play_length: length, ..buffer(&data, 3) };
            assert_eq!(rig.submit(&bad, &data), XAUDIO2_E_INVALID_CALL);
        }
        assert_eq!(rig.queued(), 0);
    }

    #[test]
    fn finite_loop_count_repeats_region() {
        let rig = Rig::new();
        let data = ramp(8);
        let looped = XAudio2Buffer { loop_begin: 2, loop_length: 3, loop_count: 2, ..buffer(&data, 7) };
        assert_eq!(rig.submit(&looped, &data), S_OK);
        rig.start();
        assert_eq!(left_frames(&rig.run(1)), [0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 6, 7]);
        assert_eq!(rig.events(), [('S', 7), ('L', 7), ('L', 7), ('E', 7)]);

        let rig = Rig::new();
        let data = ramp(100);
        let long = XAudio2Buffer { loop_count: 254, ..buffer(&data, 8) };
        assert_eq!(rig.submit(&long, &data), S_OK);
        let prefetch = voice_quantum_frames(48_000, 1.0) * LOOP_PREFETCH_QUANTA;
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(prefetch));
    }

    #[test]
    fn infinite_loop_runs_until_exit_loop() {
        let rig = Rig::new();
        let data = ramp(8);
        let forever = XAudio2Buffer {
            loop_begin: 2,
            loop_length: 4,
            loop_count: XAUDIO2_LOOP_INFINITE,
            ..buffer(&data, 9)
        };
        assert_eq!(rig.submit(&forever, &data), S_OK);
        rig.start();
        let before = left_frames(&rig.run(20));
        assert_eq!(before.len(), 20 * 256);
        assert_eq!(before[..12], [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3]);
        assert_eq!(rig.count('E'), 0);
        assert_eq!(rig.queued(), 1);
        let prefetch = voice_quantum_frames(48_000, 1.0) * LOOP_PREFETCH_QUANTA;
        assert!(rig.bus.queued_frames(rig.voice.stream).unwrap() <= prefetch + 256);
        let loops_before = rig.count('L');
        assert!(loops_before >= 100);

        exit_voice_loop(&rig.bus, &rig.voice);
        let after = left_frames(&rig.run(30));
        assert_eq!(rig.count('E'), 1);
        assert_eq!(rig.queued(), 0);
        assert_eq!(rig.count('L') - loops_before, 1);
        assert_eq!(after, [4, 5, 6, 7]);
        assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 0);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(0));
    }

    #[test]
    fn exit_loop_right_after_submit_drops_every_prefetched_wrap() {
        let rig = Rig::new();
        let data = ramp(100);
        let forever = XAudio2Buffer {
            loop_begin: 20,
            loop_length: 80,
            loop_count: XAUDIO2_LOOP_INFINITE,
            ..buffer(&data, 4)
        };
        assert_eq!(rig.submit(&forever, &data), S_OK);
        exit_voice_loop(&rig.bus, &rig.voice);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(100));
        rig.start();
        let played = left_frames(&rig.run(4));
        assert_eq!(played, (0..100).collect::<Vec<_>>());
        assert_eq!(rig.events(), [('S', 4), ('L', 4), ('E', 4)]);
    }

    #[test]
    fn exit_loop_on_a_finite_loop_drops_the_prefetched_repeats() {
        let rig = Rig::new();
        let data = ramp(8);
        let looped = XAudio2Buffer { loop_begin: 2, loop_length: 3, loop_count: 200, ..buffer(&data, 5) };
        assert_eq!(rig.submit(&looped, &data), S_OK);
        rig.start();
        rig.run(1);
        exit_voice_loop(&rig.bus, &rig.voice);
        let after = left_frames(&rig.run(4));
        assert_eq!(after.last(), Some(&7));
        assert_eq!(rig.count('E'), 1);
        assert!(rig.count('L') <= 100);
    }

    #[test]
    fn exit_loop_preserves_prefetched_following_buffer_audio() {
        let rig = Rig::new();
        let data = ramp(8);
        let looped = XAudio2Buffer { loop_begin: 2, loop_length: 3, loop_count: 2, ..buffer(&data, 1) };
        let next: Vec<u8> = (10..14)
            .flat_map(|i| [marked_frame(i).to_le_bytes(), marked_frame(i).to_le_bytes()].concat())
            .collect();
        assert_eq!(rig.submit(&looped, &data), S_OK);
        assert_eq!(rig.submit(&buffer(&next, 2), &next), S_OK);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(18));
        exit_voice_loop(&rig.bus, &rig.voice);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(12));
        assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 12);
        rig.start();
        assert_eq!(left_frames(&rig.run(2)), [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13]);
        assert_eq!(rig.events(), [('S', 1), ('L', 1), ('E', 1), ('S', 2), ('E', 2)]);
        assert_eq!(rig.queued(), 0);
        assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 0);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(0));
    }

    #[test]
    fn exit_loop_does_not_replay_already_pulled_prefix_of_following_buffer() {
        let rig = Rig::new();
        let data = ramp(8);
        let looped = XAudio2Buffer { loop_begin: 2, loop_length: 3, loop_count: 2, ..buffer(&data, 1) };
        let next: Vec<u8> = (10..14)
            .flat_map(|i| [marked_frame(i).to_le_bytes(), marked_frame(i).to_le_bytes()].concat())
            .collect();
        assert_eq!(rig.submit(&looped, &data), S_OK);
        assert_eq!(rig.submit(&buffer(&next, 2), &next), S_OK);
        rig.start();
        let mut played = left_frames(&pull(&rig.bus, 16));
        assert_eq!(played, [0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 6, 7, 10, 11]);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(2));
        exit_voice_loop(&rig.bus, &rig.voice);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(2));
        assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 18, "both iterations already played");
        played.extend(left_frames(&rig.run(2)));
        assert_eq!(played, [0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13]);
        assert_eq!(rig.events(), [('S', 1), ('L', 1), ('L', 1), ('E', 1), ('S', 2), ('E', 2)]);
        assert_eq!(rig.queued(), 0);
        assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 0);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(0));
    }

    #[test]
    fn exit_loop_on_lone_finite_loop_after_tail_started_does_not_replay_tail() {
        let rig = Rig::new();
        let data = ramp(8);
        let looped = XAudio2Buffer { loop_begin: 2, loop_length: 3, loop_count: 2, ..buffer(&data, 1) };
        assert_eq!(rig.submit(&looped, &data), S_OK);
        rig.start();
        let mut played = left_frames(&pull(&rig.bus, 12));
        assert_eq!(played, [0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5]);
        exit_voice_loop(&rig.bus, &rig.voice);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(2));
        assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 14);
        played.extend(left_frames(&rig.run(2)));
        assert_eq!(played, [0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 6, 7]);
        assert_eq!(rig.events(), [('S', 1), ('L', 1), ('L', 1), ('E', 1)]);
        assert_eq!(rig.queued(), 0);
        assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 0);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(0));

        let rig = Rig::new();
        assert_eq!(rig.submit(&looped, &data), S_OK);
        rig.start();
        let mut played = left_frames(&pull(&rig.bus, 6));
        exit_voice_loop(&rig.bus, &rig.voice);
        assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 11);
        played.extend(left_frames(&rig.run(2)));
        assert_eq!(played, [0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7], "the playing iteration finishes, then the tail");
        assert_eq!(rig.events(), [('S', 1), ('L', 1), ('L', 1), ('E', 1)]);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(0));
    }

    #[test]
    fn exit_loop_under_source_lock_matches_exact_pull_boundary() {
        for round in 0..32 {
            let rig = Rig::new();
            let data = ramp(8);
            let looped = XAudio2Buffer { loop_begin: 2, loop_length: 3, loop_count: 254, ..buffer(&data, 1) };
            assert_eq!(rig.submit(&looped, &data), S_OK);
            rig.start();
            let barrier = std::sync::Barrier::new(2);
            let mut played = std::thread::scope(|s| {
                let puller = s.spawn(|| {
                    let mut out = left_frames(&pull(&rig.bus, 64 + round));
                    barrier.wait();
                    for _ in 0..300 {
                        if rig.bus.queued_frames(rig.voice.stream).unwrap_or(0) == 0 {
                            break;
                        }
                        out.extend(left_frames(&pull(&rig.bus, 1)));
                    }
                    out
                });
                barrier.wait();
                exit_voice_loop(&rig.bus, &rig.voice);
                puller.join().expect("puller thread")
            });
            played.extend(left_frames(&rig.run(4)));
            assert_eq!(played[..2], [0, 1]);
            assert_eq!(played[played.len() - 3..], [5, 6, 7]);
            let middle = &played[2..played.len() - 3];
            assert!(!middle.is_empty() && middle.len() % 3 == 0, "round {round}: {played:?}");
            assert!(middle.chunks_exact(3).all(|c| c == [2, 3, 4]), "round {round}: {played:?}");
            assert_eq!(rig.count('L'), middle.len() / 3, "round {round}");
            assert_eq!(rig.count('E'), 1);
            assert_eq!(rig.queued(), 0);
            assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 0);
            assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(0));
        }
    }

    #[test]
    fn flush_source_buffers_does_not_replay_already_pulled_prefix_of_front_buffer() {
        let rig = Rig::new();
        let data = ramp(8);
        let looped = XAudio2Buffer { loop_begin: 2, loop_length: 3, loop_count: 254, ..buffer(&data, 1) };
        let next: Vec<u8> = (10..14)
            .flat_map(|i| [marked_frame(i).to_le_bytes(), marked_frame(i).to_le_bytes()].concat())
            .collect();
        assert_eq!(rig.submit(&looped, &data), S_OK);
        assert_eq!(rig.submit(&buffer(&next, 2), &next), S_OK);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(774));
        rig.start();
        rig.pump();
        let mut played = left_frames(&pull(&rig.bus, 300));
        flush_source_buffers(&rig.bus, &rig.voice);
        assert_eq!(rig.queued(), 1);
        assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 770 - 256);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(470));
        played.extend(left_frames(&rig.run(4)));
        let expected: Vec<usize> = [0, 1]
            .into_iter()
            .chain(std::iter::repeat_n([2, 3, 4], 255).flatten())
            .chain([5, 6, 7])
            .collect();
        assert_eq!(played, expected);
        let ends: Vec<_> = rig.events().into_iter().filter(|e| e.0 != 'L').collect();
        assert_eq!(ends, [('S', 1), ('E', 2), ('E', 1)]);
        assert_eq!(rig.count('L'), 254);
        assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 0);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(0));
    }

    #[test]
    fn two_short_buffers_in_one_quantum_report_start_end_in_buffer_order() {
        let rig = Rig::new();
        let data = ramp(10);
        for ctx in [0xA, 0xB] {
            assert_eq!(rig.submit(&buffer(&data, ctx), &data), S_OK);
        }
        rig.start();
        rig.pump();
        assert_eq!(rig.events(), [('S', 0xA), ('E', 0xA), ('S', 0xB), ('E', 0xB)]);
    }

    #[test]
    fn looping_buffer_reports_loop_ends_between_its_start_and_end_before_the_next_buffer() {
        let rig = Rig::new();
        let data = ramp(8);
        let looped = XAudio2Buffer { loop_begin: 2, loop_length: 3, loop_count: 1, ..buffer(&data, 1) };
        assert_eq!(rig.submit(&looped, &data), S_OK);
        assert_eq!(rig.submit(&buffer(&data, 2), &data), S_OK);
        rig.start();
        rig.pump();
        assert_eq!(rig.events(), [('S', 1), ('L', 1), ('E', 1), ('S', 2), ('E', 2)]);
    }

    #[test]
    fn loop_before_play_begin_returns_to_the_loop_start_on_the_second_pass() {
        let rig = Rig::new();
        let data = ramp(100);
        let looped = XAudio2Buffer {
            play_begin: 10,
            play_length: 40,
            loop_begin: 5,
            loop_length: 20,
            loop_count: 1,
            ..buffer(&data, 6)
        };
        assert_eq!(rig.submit(&looped, &data), S_OK);
        rig.start();
        let expected: Vec<usize> = (10..25).chain(5..50).collect();
        assert_eq!(left_frames(&rig.run(1)), expected);
        assert_eq!(rig.events(), [('S', 6), ('L', 6), ('E', 6)]);
    }

    #[test]
    fn loop_length_zero_loops_the_play_region_and_needs_a_zero_loop_begin() {
        let rig = Rig::new();
        let data = ramp(100);
        let whole = XAudio2Buffer { play_begin: 10, play_length: 4, loop_count: 1, ..buffer(&data, 7) };
        assert_eq!(rig.submit(&whole, &data), S_OK);
        rig.start();
        let expected: Vec<usize> = (10..14).chain(10..14).collect();
        assert_eq!(left_frames(&rig.run(1)), expected);
        let shifted = XAudio2Buffer { play_begin: 10, play_length: 4, loop_count: 1, loop_begin: 11, ..buffer(&data, 8) };
        assert_eq!(rig.submit(&shifted, &data), XAUDIO2_E_INVALID_CALL);
    }

    #[test]
    fn loop_fields_must_be_zero_when_the_loop_count_is_zero() {
        let rig = Rig::new();
        let data = ramp(100);
        let begin = XAudio2Buffer { loop_begin: 1, ..buffer(&data, 1) };
        let length = XAudio2Buffer { loop_length: 1, ..buffer(&data, 1) };
        let both = XAudio2Buffer { loop_begin: 2, loop_length: 3, ..buffer(&data, 1) };
        for bad in [&begin, &length, &both] {
            assert_eq!(rig.submit(bad, &data), XAUDIO2_E_INVALID_CALL);
        }
        assert_eq!(rig.queued(), 0);
        assert_eq!(rig.submit(&buffer(&data, 1), &data), S_OK);
    }

    #[test]
    fn play_length_zero_with_a_nonzero_play_begin_is_invalid_call() {
        let rig = Rig::new();
        let data = ramp(100);
        let bad = XAudio2Buffer { play_begin: 10, ..buffer(&data, 1) };
        assert_eq!(rig.submit(&bad, &data), XAUDIO2_E_INVALID_CALL);
        let ok = XAudio2Buffer { play_begin: 10, play_length: 90, ..buffer(&data, 1) };
        assert_eq!(rig.submit(&ok, &data), S_OK);
    }

    #[test]
    fn invalid_loop_region_is_invalid_call() {
        let rig = Rig::new();
        let data = ramp(100);
        let cases = [
            XAudio2Buffer { play_begin: 20, loop_count: 1, loop_begin: 10, ..buffer(&data, 1) },
            XAudio2Buffer { loop_count: 1, loop_begin: 50, loop_length: 60, ..buffer(&data, 1) },
            XAudio2Buffer { play_begin: 10, play_length: 20, loop_count: 1, loop_begin: 25, loop_length: 10, ..buffer(&data, 1) },
            XAudio2Buffer { loop_count: 1, loop_begin: 100, ..buffer(&data, 1) },
            XAudio2Buffer { loop_count: 256, ..buffer(&data, 1) },
            XAudio2Buffer { play_begin: 10, play_length: 20, loop_count: 1, loop_begin: 2, loop_length: 8, ..buffer(&data, 1) },
            XAudio2Buffer { play_begin: 10, play_length: 20, loop_count: 1, loop_begin: 5, loop_length: 5, ..buffer(&data, 1) },
        ];
        for bad in &cases {
            assert_eq!(rig.submit(bad, &data), XAUDIO2_E_INVALID_CALL);
        }
        assert_eq!(rig.queued(), 0);
        assert_eq!(rig.voice.logical_remaining.load(Ordering::Acquire), 0);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(0));
        let valid = XAudio2Buffer { play_begin: 10, play_length: 20, loop_count: 1, loop_begin: 15, loop_length: 10, ..buffer(&data, 1) };
        assert_eq!(rig.submit(&valid, &data), S_OK);
        assert_eq!(rig.bus.queued_frames(rig.voice.stream), Some(30));
    }

    #[test]
    fn create_fails_when_engine_thread_cannot_spawn() {
        FAIL_ENGINE_SPAWN.with(|f| f.set(true));
        let before = ENGINE_SPAWN_FAILED.get();
        let mut failed: *mut c_void = ptr::null_mut();
        let hr = unsafe { xaudio2_create(&mut failed, 0, 0) };
        FAIL_ENGINE_SPAWN.with(|f| f.set(false));
        assert_eq!(hr, E_OUTOFMEMORY);
        assert!(failed.is_null());
        assert!(ENGINE_SPAWN_FAILED.get() > before);

        let mut engine: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { xaudio2_create(&mut engine, 0, 0) }, S_OK);
        let state = Arc::clone(&unsafe { &*(engine as *const XAudio2Obj) }.state);
        assert!(state.thread_handle.lock().unwrap().is_some());
        unsafe { xa2_release(engine) };
        assert!(state.closed.load(Ordering::Acquire));
        assert!(state.thread_handle.lock().unwrap().is_none());
        assert_eq!(state.engine_tid.load(Ordering::Acquire), 0);
    }

    #[test]
    fn a_format_the_mixer_cannot_play_gives_a_silent_voice_and_malformed_ones_fail() {
        let engine = unsafe {
            let mut e: *mut c_void = ptr::null_mut();
            assert_eq!(xaudio2_create(&mut e, 0, 0), S_OK);
            e
        };
        let wave = |tag: u16, channels: u16| WaveFormatEx {
            w_format_tag: tag,
            n_channels: channels,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 96_000,
            n_block_align: 4,
            w_bits_per_sample: 16,
            cb_size: 0,
        };
        let mut v: *mut c_void = ptr::null_mut();
        let make = |f: &WaveFormatEx, v: &mut *mut c_void| unsafe {
            xa2_create_source(engine, v, f, 0, 2.0, ptr::null_mut(), ptr::null(), ptr::null())
        };
        assert_eq!(make(&wave(1, 0), &mut v), XAUDIO2_E_INVALID_CALL);
        assert_eq!(make(&wave(2, 2), &mut v), S_OK);
        let obj = unsafe { &*(v as *const XAudio2SourceVoiceObj) };
        assert_eq!((obj.state.stream, obj.state.pcm), (0, None));
        assert_eq!(obj.state.frame_bytes, 4);
        assert_eq!(unsafe { sv_set_freq_ratio(v, 1.5, 0) }, S_OK);
        let levels = [1.0f32; 6];
        let set = |src, dst, p| unsafe { sv_set_output_matrix(v, ptr::null_mut(), src, dst, p, 0) };
        assert_eq!(set(3, 2, levels.as_ptr()), XAUDIO2_E_INVALID_CALL);
        assert_eq!(set(2, 0, levels.as_ptr()), XAUDIO2_E_INVALID_CALL);
        assert_eq!(set(2, 2, ptr::null()), XAUDIO2_E_INVALID_CALL);
        assert_eq!(set(2, 3, levels.as_ptr()), S_OK);
        unsafe { sv_destroy(v) };
        unsafe { xa2_release(engine) };
    }
}
