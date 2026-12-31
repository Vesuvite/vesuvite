use std::sync::OnceLock;
use std::time::{Duration, Instant};

const DEFAULT_CUSHION_MS: u64 = 65;
const MIN_CUSHION_MS: u64 = 10;
const MAX_CUSHION_MS: u64 = 200;
const ADAPTIVE_CUSHION_CAP_MS: u64 = 120;

fn parse_cushion_ms(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_CUSHION_MS)
        .clamp(MIN_CUSHION_MS, MAX_CUSHION_MS)
}

pub(super) fn cushion_ms() -> u64 {
    static CUSHION: OnceLock<u64> = OnceLock::new();
    *CUSHION.get_or_init(|| parse_cushion_ms(std::env::var("VSV_AUDIO_CUSHION_MS").ok().as_deref()))
}

pub(super) fn cushion_frames(sample_rate: u32) -> u64 {
    cushion_ms() * u64::from(sample_rate) / 1000
}

/// Upper bound the cushion may grow to after underruns; never below the configured cushion.
pub(super) fn adaptive_cushion_cap_frames(sample_rate: u32) -> u64 {
    (ADAPTIVE_CUSHION_CAP_MS * u64::from(sample_rate) / 1000).max(cushion_frames(sample_rate))
}

/// Shared bus-ring reserve policy: hold at least two device quanta so draining one quantum leaves a full quantum above the forced-fill floor.
pub(super) fn feeder_reserve_frames(configured_target: usize, quantum: usize) -> usize {
    configured_target.max(quantum.saturating_mul(2))
}

/// Shared spatial-pacer target floor: hold at least two device quanta plus one pacer period so the feeder always has fresh PCM ready for the next refill.
pub(super) fn pacer_min_target_frames(quantum_frames: u64, period_frames: u64) -> u64 {
    quantum_frames.saturating_mul(2).saturating_add(period_frames)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioThread {
    /// The thread the sound device calls us on.
    Device,
    BusFeeder,
    SpatialPacer,
    /// The title's own thread that mixes a block of 256 frames, 187.5 times a second.
    TitleMixer,
    /// The title's own thread that starts and stops its voices; the mixer waits for its locks.
    TitleEngine,
    /// The title's own thread that hands the mixed sound over.
    TitleOutput,
    /// The thread that decodes the title's XMA voices.
    VoiceDecoder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedOutcome {
    Fifo(i32),
    Nice(i32),
    Unchanged(Option<i32>),
}

impl std::fmt::Display for SchedOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fifo(prio) => write!(f, "SCHED_FIFO priority {prio}"),
            Self::Nice(nice) => write!(f, "nice {nice}"),
            Self::Unchanged(Some(nice)) => write!(f, "unchanged (nice {nice})"),
            Self::Unchanged(None) => write!(f, "unchanged (nice unavailable)"),
        }
    }
}

const TARGET_NICE: i32 = -11;

fn read_current_nice() -> Option<i32> {
    unsafe {
        *libc::__errno_location() = 0;
        let nice = libc::getpriority(libc::PRIO_PROCESS, 0);
        if nice == -1 && *libc::__errno_location() != 0 {
            None
        } else {
            Some(nice)
        }
    }
}

fn should_raise_nice(current: Option<i32>, target: i32) -> bool {
    current.is_none_or(|n| n > target)
}

/// Tries SCHED_FIFO for the calling thread, then an elevated nice that never lowers an already-higher inherited priority, and reports what stuck.
pub fn elevate_audio_thread(thread: AudioThread) -> SchedOutcome {
    let (name, prio) = match thread {
        AudioThread::Device => ("the sound device's callback", 13),
        AudioThread::BusFeeder => ("audio-bus-feeder", 12),
        AudioThread::SpatialPacer => ("spatial-audio-pacer", 10),
        AudioThread::TitleOutput => ("the title's sound output", 9),
        AudioThread::TitleMixer => ("the title's sound mixer", 8),
        AudioThread::TitleEngine => ("the title's sound engine", 6),
        AudioThread::VoiceDecoder => ("vesuvite XMA decoder", 7),
    };
    let param = libc::sched_param {
        sched_priority: prio,
    };
    let rt = unsafe {
        libc::sched_setscheduler(0, libc::SCHED_FIFO | libc::SCHED_RESET_ON_FORK, &param)
    };
    let outcome = if rt == 0 {
        SchedOutcome::Fifo(prio)
    } else {
        let cur = read_current_nice();
        if !should_raise_nice(cur, TARGET_NICE) {
            SchedOutcome::Unchanged(cur)
        } else if unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, TARGET_NICE) } == 0 {
            SchedOutcome::Nice(TARGET_NICE)
        } else {
            SchedOutcome::Unchanged(read_current_nice())
        }
    };
    tracing::info!(thread = name, sched = %outcome, "audio thread scheduling");
    outcome
}

pub(super) struct DeadlineTick {
    pub due: u32,
    pub next_deadline: Instant,
}

/// Counts the periods elapsed since `deadline`, never more than `max_due`; falling further behind resets the phase to `now + period` instead of bursting.
pub(super) fn advance_deadline(
    deadline: Instant,
    now: Instant,
    period: Duration,
    max_due: u32,
) -> DeadlineTick {
    let Some(late) = now.checked_duration_since(deadline) else {
        return DeadlineTick {
            due: 0,
            next_deadline: deadline,
        };
    };
    let period_ns = period.as_nanos().max(1);
    let elapsed = late.as_nanos() / period_ns + 1;
    if elapsed > u128::from(max_due) {
        return DeadlineTick {
            due: max_due,
            next_deadline: now + period,
        };
    }
    let due = elapsed as u32;
    DeadlineTick {
        due,
        next_deadline: deadline + period * due,
    }
}

pub(super) fn sleep_until(deadline: Instant) {
    let wait = deadline.saturating_duration_since(Instant::now());
    if !wait.is_zero() {
        std::thread::sleep(wait);
    }
}

pub(super) struct CushionPacer {
    period: Duration,
    catchup_tick: Duration,
    period_frames: u64,
    target_frames: u64,
    max_target_frames: u64,
    primed: bool,
    in_underrun: bool,
    deadline: Instant,
    dead_band_frames: u64,
    catching_up: bool,
}

impl CushionPacer {
    pub(super) fn new(period: Duration, period_frames: u64, target_frames: u64, now: Instant) -> Self {
        let catchup_tick = (period / 4).max(Duration::from_millis(1)).min(period);
        Self {
            period,
            catchup_tick,
            period_frames,
            target_frames,
            max_target_frames: target_frames,
            primed: false,
            in_underrun: false,
            deadline: now,
            dead_band_frames: 0,
            catching_up: false,
        }
    }

    pub(super) fn set_dead_band(&mut self, frames: u64) {
        self.dead_band_frames = frames;
    }

    /// Raises the target and adaptive cap when the negotiated device quantum requires a larger shared reserve.
    pub(super) fn ensure_min_target(&mut self, min_frames: u64) {
        if self.target_frames < min_frames {
            self.target_frames = min_frames;
        }
        if self.max_target_frames < min_frames {
            self.max_target_frames = min_frames;
        }
    }

    /// Lets the target grow by half after each underrun episode, never beyond `max_target_frames`.
    pub(super) fn adaptive(mut self, max_target_frames: u64) -> Self {
        self.max_target_frames = max_target_frames.max(self.target_frames);
        self
    }

    pub(super) fn deadline(&self) -> Instant {
        self.deadline
    }

    pub(super) fn target_frames(&self) -> u64 {
        self.target_frames
    }

    fn track_underrun(&mut self, queued_frames: u64) {
        if queued_frames >= self.period_frames {
            self.primed = true;
            self.in_underrun = false;
        } else if self.primed && !self.in_underrun {
            self.in_underrun = true;
            let grown = self.target_frames + self.target_frames / 2;
            self.target_frames = grown.min(self.max_target_frames);
        }
    }

    /// Keeps the phase while the stream is stopped and forgets the queue state, so the empty queue after a restart is not mistaken for an underrun.
    pub(super) fn idle(&mut self, now: Instant) {
        let tick = advance_deadline(self.deadline, now, self.period, 1);
        if tick.due > 0 {
            self.deadline = tick.next_deadline;
        }
        self.primed = false;
        self.in_underrun = false;
        self.catching_up = false;
    }

    /// Returns whether the client should be woken: only while the SDL queue is below the cushion target, and re-checked quickly while a full period short.
    pub(super) fn step(&mut self, now: Instant, queued_frames: u64) -> bool {
        self.track_underrun(queued_frames);
        let tick = advance_deadline(self.deadline, now, self.period, 1);
        if tick.due == 0 {
            return false;
        }
        let deficit = if self.catching_up {
            queued_frames.saturating_add(self.period_frames) <= self.target_frames
        } else {
            queued_frames
                .saturating_add(self.period_frames)
                .saturating_add(self.dead_band_frames)
                <= self.target_frames
        };
        self.catching_up = deficit;
        self.deadline = if deficit {
            now + self.catchup_tick
        } else {
            tick.next_deadline
        };
        queued_frames < self.target_frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PERIOD: Duration = Duration::from_millis(10);
    const PERIOD_FRAMES: u64 = 480;
    const TARGET: u64 = 1200;

    fn pacer(t0: Instant) -> CushionPacer {
        CushionPacer::new(PERIOD, PERIOD_FRAMES, TARGET, t0)
    }

    #[test]
    fn steady_cadence_has_no_drift_despite_late_wakeups() {
        let t0 = Instant::now();
        let mut p = pacer(t0);
        let mut queued = TARGET - 1;
        for n in 0..1000u32 {
            let jitter = Duration::from_micros(u64::from(n % 7) * 120);
            let now = t0 + PERIOD * n + jitter;
            assert!(p.step(now, queued), "tick {n} should wake the client");
            assert_eq!(p.deadline(), t0 + PERIOD * (n + 1));
            queued = TARGET - 1;
        }
    }

    #[test]
    fn early_wakeup_neither_signals_nor_moves_deadline() {
        let t0 = Instant::now();
        let mut p = pacer(t0);
        assert!(p.step(t0, 0));
        let deadline = p.deadline();
        assert!(!p.step(t0 + Duration::from_millis(1), 0));
        assert_eq!(p.deadline(), deadline);
    }

    #[test]
    fn spike_recovery_refills_cushion_with_catchup_ticks() {
        let t0 = Instant::now();
        let mut p = pacer(t0);
        assert!(p.step(t0, TARGET - 1));
        let spike_end = t0 + Duration::from_millis(35);
        assert!(p.step(spike_end, 0));
        let catchup = p.deadline().duration_since(spike_end);
        assert!(catchup < PERIOD, "deficit must re-check faster than one period");
        let mut now = p.deadline();
        let mut queued = PERIOD_FRAMES;
        let mut wakes = 0;
        while p.step(now, queued) {
            wakes += 1;
            queued += PERIOD_FRAMES;
            now = p.deadline();
            assert!(wakes < 10);
        }
        assert!(queued >= TARGET);
        assert!(wakes <= 3);
    }

    #[test]
    fn long_pause_resets_phase_without_burst() {
        let t0 = Instant::now();
        let mut p = pacer(t0);
        let resume = t0 + Duration::from_secs(5);
        assert!(!p.step(resume, TARGET));
        assert_eq!(p.deadline(), resume + PERIOD);
        let tick = advance_deadline(t0, resume, PERIOD, 4);
        assert_eq!(tick.due, 4);
        assert_eq!(tick.next_deadline, resume + PERIOD);
    }

    #[test]
    fn over_queued_stream_is_throttled() {
        let t0 = Instant::now();
        let mut p = pacer(t0);
        for n in 0..50u32 {
            let now = t0 + PERIOD * n;
            assert!(!p.step(now, TARGET + PERIOD_FRAMES * 5), "tick {n}");
            assert_eq!(p.deadline(), now + PERIOD);
        }
        assert!(p.step(t0 + PERIOD * 50, TARGET - 1));
    }

    #[test]
    fn advance_deadline_catches_up_bounded_ticks() {
        let t0 = Instant::now();
        let tick = advance_deadline(t0, t0 + Duration::from_millis(25), PERIOD, 8);
        assert_eq!(tick.due, 3);
        assert_eq!(tick.next_deadline, t0 + Duration::from_millis(30));
        let early = advance_deadline(t0 + PERIOD, t0, PERIOD, 8);
        assert_eq!(early.due, 0);
        assert_eq!(early.next_deadline, t0 + PERIOD);
    }

    #[test]
    fn cushion_frames_scales_with_rate() {
        assert_eq!(cushion_frames(48_000), cushion_ms() * 48);
    }

    #[test]
    fn default_cushion_covers_the_pipewire_quantum_with_headroom() {
        assert!(DEFAULT_CUSHION_MS >= 60);
        assert_eq!(parse_cushion_ms(None), DEFAULT_CUSHION_MS);
        assert!(DEFAULT_CUSHION_MS * 48 > 2 * 1024);
        assert!(DEFAULT_CUSHION_MS * 48 > 2048 + 480);
    }

    #[test]
    fn cushion_env_override_is_parsed_and_clamped() {
        assert_eq!(parse_cushion_ms(Some("40")), 40);
        assert_eq!(parse_cushion_ms(Some(" 90 ")), 90);
        assert_eq!(parse_cushion_ms(Some("1")), MIN_CUSHION_MS);
        assert_eq!(parse_cushion_ms(Some("5000")), MAX_CUSHION_MS);
        assert_eq!(parse_cushion_ms(Some("loud")), DEFAULT_CUSHION_MS);
        assert_eq!(parse_cushion_ms(Some("")), DEFAULT_CUSHION_MS);
    }

    #[test]
    fn adaptive_cap_never_drops_below_the_configured_cushion() {
        let cap = adaptive_cushion_cap_frames(48_000);
        assert!(cap >= cushion_frames(48_000));
        assert!(cap >= ADAPTIVE_CUSHION_CAP_MS * 48);
    }

    #[test]
    fn target_grows_once_per_underrun_episode_and_stops_at_the_cap() {
        let t0 = Instant::now();
        let mut p = CushionPacer::new(PERIOD, PERIOD_FRAMES, 1200, t0).adaptive(5760);
        let mut now = t0;
        let mut seen = vec![p.target_frames()];
        for _ in 0..8 {
            now += PERIOD;
            p.step(now, 2000);
            for _ in 0..3 {
                now += PERIOD;
                p.step(now, 0);
            }
            if seen.last() != Some(&p.target_frames()) {
                seen.push(p.target_frames());
            }
        }
        assert_eq!(seen, [1200, 1800, 2700, 4050, 5760]);
    }

    #[test]
    fn startup_and_restart_empty_queue_is_not_an_underrun() {
        let t0 = Instant::now();
        let mut p = CushionPacer::new(PERIOD, PERIOD_FRAMES, 1200, t0).adaptive(5760);
        for n in 0..5u32 {
            p.step(t0 + PERIOD * n, 0);
        }
        assert_eq!(p.target_frames(), 1200);
        p.step(t0 + PERIOD * 5, 2000);
        p.idle(t0 + PERIOD * 6);
        p.step(t0 + PERIOD * 7, 0);
        assert_eq!(p.target_frames(), 1200);
    }

    #[test]
    fn fixed_pacer_never_changes_its_target() {
        let t0 = Instant::now();
        let mut p = pacer(t0);
        p.step(t0, 2000);
        p.step(t0 + PERIOD, 0);
        assert_eq!(p.target_frames(), TARGET);
    }

    #[test]
    fn idle_keeps_the_phase_without_bursting() {
        let t0 = Instant::now();
        let mut p = pacer(t0);
        p.idle(t0);
        assert_eq!(p.deadline(), t0 + PERIOD);
        p.idle(t0 + Duration::from_secs(3));
        assert_eq!(p.deadline(), t0 + Duration::from_secs(3) + PERIOD);
    }

    const RATE_FRAMES_PER_MS: u64 = 48;
    const SIM_STEP_US: u64 = 500;
    const SIM_WARMUP_US: u64 = 300_000;
    const SIM_END_US: u64 = 3_000_000;

    struct SimOutcome {
        underruns: u32,
        final_target: u64,
    }

    fn simulate(pull: u64, stall: Option<(u64, u64)>, target: u64, cap: u64) -> SimOutcome {
        let t0 = Instant::now();
        let mut p = CushionPacer::new(PERIOD, PERIOD_FRAMES, target, t0).adaptive(cap);
        let (mut queued, mut pulls, mut underruns) = (target, 0u64, 0u32);
        let mut pending_wake = false;
        let mut t = 0u64;
        while t < SIM_END_US {
            t += SIM_STEP_US;
            let now = t0 + Duration::from_micros(t);
            while (pulls + 1) * pull * 1000 <= t * RATE_FRAMES_PER_MS {
                if queued >= pull {
                    queued -= pull;
                } else {
                    if t >= SIM_WARMUP_US {
                        underruns += 1;
                    }
                    queued = 0;
                }
                pulls += 1;
            }
            if now >= p.deadline() && p.step(now, queued) {
                pending_wake = true;
            }
            let stalled = stall.is_some_and(|(start, len)| t >= start && t < start + len);
            if pending_wake && !stalled {
                queued += PERIOD_FRAMES;
                pending_wake = false;
            }
        }
        SimOutcome {
            underruns,
            final_target: p.target_frames(),
        }
    }

    fn default_target() -> u64 {
        parse_cushion_ms(None) * RATE_FRAMES_PER_MS
    }

    #[test]
    fn default_cushion_sustains_zero_underruns_for_1024_and_2048_frame_pulls() {
        for pull in [512u64, 1024, 2048] {
            let out = simulate(pull, None, default_target(), default_target());
            assert_eq!(out.underruns, 0, "pull {pull}");
        }
    }

    #[test]
    fn default_cushion_survives_a_30ms_stall_at_every_phase() {
        for pull in [1024u64, 2048] {
            for offset_ms in 0..50u64 {
                let stall = Some((1_000_000 + offset_ms * 1000, 30_000));
                let out = simulate(pull, stall, default_target(), default_target());
                assert_eq!(out.underruns, 0, "pull {pull} stall offset {offset_ms} ms");
            }
        }
    }

    #[test]
    fn old_25ms_cushion_underran_against_a_2048_pull() {
        let out = simulate(2048, None, 25 * RATE_FRAMES_PER_MS, 25 * RATE_FRAMES_PER_MS);
        assert!(out.underruns > 20, "got {}", out.underruns);
    }

    #[test]
    fn adaptive_cushion_recovers_from_a_too_small_start() {
        let small = 25 * RATE_FRAMES_PER_MS;
        let cap = ADAPTIVE_CUSHION_CAP_MS * RATE_FRAMES_PER_MS;
        let out = simulate(2048, None, small, cap);
        assert!(out.final_target > small && out.final_target <= cap);
        assert!(out.underruns < 8, "got {}", out.underruns);
    }

    #[test]
    fn catchup_after_a_stall_keeps_waking_while_below_target() {
        let t0 = Instant::now();
        let target = default_target();
        let mut p = CushionPacer::new(PERIOD, PERIOD_FRAMES, target, t0);
        assert!(p.step(t0, target - 1));
        let mut now = t0 + Duration::from_millis(30);
        let mut queued = 0u64;
        let mut wakes = 0;
        while p.step(now, queued) {
            wakes += 1;
            let deficit = queued + PERIOD_FRAMES <= target;
            queued += PERIOD_FRAMES;
            assert!(!deficit || p.deadline() - now < PERIOD, "catch-up beat lost at {queued} frames");
            now = p.deadline();
            assert!(wakes < 20);
        }
        assert!(queued >= target);
    }

    const CAD_PERIOD_FRAMES: u64 = 480;
    const CAD_TARGET: u64 = 3_120;
    const CAD_STEP_US: u64 = 100;
    const CAD_WARMUP_US: u64 = 300_000;
    const CAD_END_US: u64 = 3_300_000;
    const CAD_CATCHUP_GAP_US: u64 = 9_000;

    struct CadenceOutcome {
        catchup_beats: u32,
        wakes: u32,
        underruns: u32,
        consumed: u64,
        recovery_us: Option<u64>,
    }

    fn simulate_cadence(quantum: u64, dead_band: u64, title_delay_us: u64) -> CadenceOutcome {
        run_cadence(quantum, dead_band, title_delay_us, None)
    }

    fn run_cadence(
        quantum: u64,
        dead_band: u64,
        title_delay_us: u64,
        stall: Option<(u64, u64)>,
    ) -> CadenceOutcome {
        let t0 = Instant::now();
        let mut p = CushionPacer::new(PERIOD, CAD_PERIOD_FRAMES, CAD_TARGET, t0);
        p.set_dead_band(dead_band);
        let mut out = CadenceOutcome {
            catchup_beats: 0,
            wakes: 0,
            underruns: 0,
            consumed: 0,
            recovery_us: None,
        };
        let (mut queued, mut pulls) = (CAD_TARGET, 0u64);
        let mut pending: Option<u64> = None;
        let mut last_wake: Option<u64> = None;
        let mut t = 0u64;
        while t < CAD_END_US {
            t += CAD_STEP_US;
            let now = t0 + Duration::from_micros(t);
            while (pulls + 1) * quantum * 1000 <= t * 48 {
                pulls += 1;
                if queued >= quantum {
                    queued -= quantum;
                    if t > CAD_WARMUP_US {
                        out.consumed += quantum;
                    }
                } else {
                    if t > CAD_WARMUP_US {
                        out.underruns += 1;
                    }
                    queued = 0;
                }
            }
            if now >= p.deadline() && p.step(now, queued) {
                if t > CAD_WARMUP_US {
                    out.wakes += 1;
                    if last_wake.is_some_and(|prev| t - prev < CAD_CATCHUP_GAP_US) {
                        out.catchup_beats += 1;
                    }
                }
                last_wake = Some(t);
                pending.get_or_insert(t + title_delay_us);
            }
            let stalled = stall.is_some_and(|(start, len)| t >= start && t < start + len);
            if !stalled && pending.is_some_and(|due| due <= t) {
                queued += CAD_PERIOD_FRAMES;
                pending = None;
            }
            if let Some((start, len)) = stall {
                let end = start + len;
                if t >= end && out.recovery_us.is_none() && queued >= CAD_TARGET - CAD_PERIOD_FRAMES {
                    out.recovery_us = Some(t - end);
                }
            }
        }
        out
    }

    #[test]
    fn zero_dead_band_matches_the_legacy_deficit_rule() {
        let t0 = Instant::now();
        for queued in (0..=CAD_TARGET + CAD_PERIOD_FRAMES).step_by(37) {
            let mut p = CushionPacer::new(PERIOD, CAD_PERIOD_FRAMES, CAD_TARGET, t0);
            let catchup = p.catchup_tick;
            assert_eq!(p.step(t0, queued), queued < CAD_TARGET, "queued {queued}");
            let legacy_deficit = queued + CAD_PERIOD_FRAMES <= CAD_TARGET;
            let expected = if legacy_deficit { t0 + catchup } else { t0 + PERIOD };
            assert_eq!(p.deadline(), expected, "queued {queued}");
            assert_eq!(p.catching_up, legacy_deficit, "queued {queued}");
        }
    }

    #[test]
    fn dead_band_latches_catchup_until_the_legacy_threshold() {
        let t0 = Instant::now();
        let dead_band = 1_000;
        let mut p = CushionPacer::new(PERIOD, CAD_PERIOD_FRAMES, CAD_TARGET, t0);
        p.set_dead_band(dead_band);
        let catchup = p.catchup_tick;
        let enter = CAD_TARGET - CAD_PERIOD_FRAMES - dead_band;
        let release = CAD_TARGET - CAD_PERIOD_FRAMES;

        assert!(p.step(t0, enter + 1));
        assert!(!p.catching_up);
        assert_eq!(p.deadline(), t0 + PERIOD);

        let mut now = p.deadline();
        assert!(p.step(now, enter));
        assert!(p.catching_up);
        assert_eq!(p.deadline(), now + catchup);

        for queued in [enter + 1, enter + 500, release - 1, release] {
            now = p.deadline();
            assert!(p.step(now, queued), "queued {queued}");
            assert!(p.catching_up, "queued {queued} must stay latched");
            assert_eq!(p.deadline(), now + catchup, "queued {queued}");
        }

        now = p.deadline();
        let before = p.deadline();
        assert!(p.step(now, release + 1));
        assert!(!p.catching_up);
        assert_eq!(p.deadline(), before + PERIOD);
    }

    #[test]
    fn idle_clears_the_catchup_latch() {
        let t0 = Instant::now();
        let mut p = CushionPacer::new(PERIOD, CAD_PERIOD_FRAMES, CAD_TARGET, t0);
        p.set_dead_band(512);
        p.step(t0, 0);
        assert!(p.catching_up);
        p.idle(t0 + PERIOD);
        assert!(!p.catching_up);
    }

    #[test]
    fn dead_band_cadence_has_no_catchup_beats_for_512_and_1024_quanta() {
        for quantum in [512u64, 1024] {
            for title_delay_us in [0u64, 2_000] {
                let out = simulate_cadence(quantum, quantum, title_delay_us);
                let ctx = format!("quantum {quantum} delay {title_delay_us}");
                assert_eq!(out.catchup_beats, 0, "{ctx}");
                assert_eq!(out.underruns, 0, "{ctx}");
                let expected = out.consumed as f64 / CAD_PERIOD_FRAMES as f64;
                assert!((f64::from(out.wakes) - expected).abs() <= 2.0, "{ctx}: wakes {} vs {expected}", out.wakes);
            }
        }
    }

    #[test]
    fn zero_dead_band_cadence_shows_the_catchup_beats() {
        for quantum in [512u64, 1024] {
            let out = simulate_cadence(quantum, 0, 0);
            assert!(out.catchup_beats > 0, "quantum {quantum}");
        }
    }

    #[test]
    fn dead_band_recovers_from_a_40ms_title_stall_with_catchup_beats() {
        for quantum in [512u64, 1024] {
            let out = run_cadence(quantum, quantum, 0, Some((1_000_000, 40_000)));
            assert!(out.catchup_beats > 0, "quantum {quantum}");
            let recovery = out.recovery_us.unwrap_or(u64::MAX);
            assert!(recovery <= 300_000, "quantum {quantum} recovery {recovery} us");
        }
    }

    #[test]
    fn unchanged_outcome_without_a_readable_nice_formats_cleanly() {
        let text = SchedOutcome::Unchanged(None).to_string();
        assert_eq!(text, "unchanged (nice unavailable)");
        assert!(!text.contains("-1"));
        assert_eq!(SchedOutcome::Unchanged(Some(-15)).to_string(), "unchanged (nice -15)");
    }

    #[test]
    fn nice_is_never_downgraded_from_a_higher_inherited_priority() {
        assert!(!should_raise_nice(Some(-15), TARGET_NICE));
        assert!(!should_raise_nice(Some(TARGET_NICE), TARGET_NICE));
        assert!(should_raise_nice(Some(0), TARGET_NICE));
        assert!(should_raise_nice(None, TARGET_NICE));
    }

    #[test]
    fn elevate_audio_thread_reports_an_outcome_without_panicking() {
        for thread in [AudioThread::BusFeeder, AudioThread::SpatialPacer] {
            let outcome = std::thread::spawn(move || elevate_audio_thread(thread))
                .join()
                .expect("elevation must not panic");
            assert!(!outcome.to_string().is_empty());
            assert!(matches!(
                outcome,
                SchedOutcome::Fifo(_) | SchedOutcome::Nice(_) | SchedOutcome::Unchanged(_)
            ));
        }
    }
}
