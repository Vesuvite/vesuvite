//! The F9 panel's frame times per side: what is measured of the CPU's and the GPU's part of a frame, and which one limits it.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The GPU waits more than this share of the frame: the CPU limits.
const CPU_LIMITS_ABOVE_PCT: f32 = 10.0;
/// The GPU waits less than this share of the frame: the GPU limits. In between, both do.
const GPU_LIMITS_BELOW_PCT: f32 = 5.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Limit {
    Cpu,
    Gpu,
    Both,
}

/// Decided by the GPU's idle share alone: a frame's last submission is near its end whichever side is slow, so the CPU's span does not tell.
pub(super) fn limit(gpu_busy_pct: Option<f32>) -> Option<Limit> {
    let waiting = 100.0 - gpu_busy_pct.filter(|p| p.is_finite())?.clamp(0.0, 100.0);
    Some(if waiting > CPU_LIMITS_ABOVE_PCT {
        Limit::Cpu
    } else if waiting < GPU_LIMITS_BELOW_PCT {
        Limit::Gpu
    } else {
        Limit::Both
    })
}

/// The GPU's milliseconds in a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct GpuTime {
    /// With a submission outstanding, or timestamped work when `measured`.
    pub active_ms: Option<f32>,
    pub measured: bool,
    /// With no submission outstanding.
    pub waiting_ms: Option<f32>,
}

impl GpuTime {
    pub fn of(frame_ms: f32, busy_pct: Option<f32>, measured_ms: Option<f32>) -> Self {
        let known = frame_ms.is_finite() && frame_ms > 0.0;
        let busy = busy_pct.filter(|p| known && p.is_finite()).map(|p| p.clamp(0.0, 100.0) / 100.0 * frame_ms);
        Self {
            active_ms: measured_ms.or(busy),
            measured: measured_ms.is_some(),
            waiting_ms: busy.map(|b| frame_ms - b),
        }
    }
}

/// The CPU's mean milliseconds in a frame from a present's end to the end of the last submission after it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CpuTime {
    /// Outside the layer's submissions: the title records, and any wait of its own is in here too.
    pub record_ms: f32,
    /// Inside them: preparing the lists and handing them to the driver or its submit thread.
    pub submit_ms: f32,
}

struct CpuFrames {
    presented: Option<Instant>,
    last_submit: Option<Instant>,
    submit: Duration,
    span_sum: Duration,
    submit_sum: Duration,
    frames: u32,
    /// The last frame's span, zero without a submission.
    last_span: Duration,
    shown: Option<CpuTime>,
}

impl CpuFrames {
    const fn new() -> Self {
        Self {
            presented: None,
            last_submit: None,
            submit: Duration::ZERO,
            span_sum: Duration::ZERO,
            submit_sum: Duration::ZERO,
            frames: 0,
            last_span: Duration::ZERO,
            shown: None,
        }
    }

    /// The execute lock keeps submissions apart, so their times add up without overlap.
    fn submitted(&mut self, began: Instant, ended: Instant) {
        let Some(presented) = self.presented else { return };
        if ended <= presented {
            return;
        }
        self.submit += ended.duration_since(began.max(presented));
        self.last_submit = self.last_submit.max(Some(ended));
    }

    fn presented(&mut self, at: Instant, window_ends: bool) {
        self.last_span = Duration::ZERO;
        if let (Some(start), Some(last)) = (self.presented.replace(at), self.last_submit.take()) {
            let span = last.saturating_duration_since(start);
            self.last_span = span;
            self.span_sum += span;
            self.submit_sum += self.submit.min(span);
            self.frames += 1;
        }
        self.submit = Duration::ZERO;
        if window_ends {
            let ms = |sum: Duration| (sum.as_secs_f64() * 1e3 / f64::from(self.frames)) as f32;
            self.shown = (self.frames > 0)
                .then(|| CpuTime { record_ms: ms(self.span_sum - self.submit_sum), submit_ms: ms(self.submit_sum) });
            (self.span_sum, self.submit_sum, self.frames) = (Duration::ZERO, Duration::ZERO, 0);
        }
    }
}

static CPU: Mutex<CpuFrames> = Mutex::new(CpuFrames::new());

fn cpu() -> std::sync::MutexGuard<'static, CpuFrames> {
    CPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// The layer prepared and sent one batch of the title's lists from `began` to `ended`.
pub(crate) fn submitted(began: Instant, ended: Instant) {
    cpu().submitted(began, ended);
}

/// A present ended at `at`; `window_ends` publishes the mean of the frames since the last window.
pub(crate) fn presented(at: Instant, window_ends: bool) {
    cpu().presented(at, window_ends);
}

/// The CPU's span in the frame the last present ended: from the present before to its last submission.
pub(crate) fn last_frame() -> Duration {
    cpu().last_span
}

pub(super) fn cpu_time() -> Option<CpuTime> {
    cpu().shown
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_limit_follows_the_gpus_idle_share() {
        let of = |busy| limit(Some(busy));
        assert_eq!([of(0.0), of(71.0), of(89.9)], [Some(Limit::Cpu); 3]);
        assert_eq!([of(90.0), of(93.0), of(95.0)], [Some(Limit::Both); 3]);
        assert_eq!([of(95.1), of(100.0), of(130.0)], [Some(Limit::Gpu); 3]);
        assert_eq!([limit(None), of(f32::NAN)], [None; 2]);
    }

    #[test]
    fn gpu_time_is_outstanding_and_idle_until_measured() {
        let t = GpuTime::of(40.0, Some(75.0), None);
        assert_eq!(t, GpuTime { active_ms: Some(30.0), measured: false, waiting_ms: Some(10.0) });
        let t = GpuTime::of(40.0, Some(75.0), Some(22.5));
        assert_eq!(t, GpuTime { active_ms: Some(22.5), measured: true, waiting_ms: Some(10.0) });
        let nothing = GpuTime { active_ms: None, measured: false, waiting_ms: None };
        assert_eq!([GpuTime::of(40.0, None, None), GpuTime::of(0.0, Some(75.0), None)], [nothing; 2]);
    }

    #[test]
    fn cpu_time_is_the_span_to_the_last_submission_split_by_submitting() {
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let mut f = CpuFrames::new();
        f.submitted(at(0), at(1));
        f.presented(at(10), true);
        assert_eq!((f.shown, f.last_span), (None, Duration::ZERO), "no whole frame yet");
        f.submitted(at(12), at(14));
        f.submitted(at(40), at(46));
        f.presented(at(50), false);
        f.submitted(at(48), at(52));
        f.submitted(at(70), at(76));
        f.presented(at(90), true);
        assert_eq!(f.last_span, Duration::from_millis(26));
        assert_eq!(f.shown, Some(CpuTime { record_ms: 23.0, submit_ms: 8.0 }), "means of 28 + 8 and 18 + 8");
        f.presented(at(130), true);
        assert_eq!(f.shown, None, "a window without a submission has no value, not zero");
        assert_eq!(f.last_span, Duration::ZERO);
    }
}
