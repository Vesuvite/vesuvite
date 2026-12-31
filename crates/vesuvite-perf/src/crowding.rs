//! What else the machine did while a recording ran: whether other programs took the CPU, and the card's clocks,
//! temperature and memory. The layer counts all of it in every capture.

use std::fmt::Write as _;

use serde::Serialize;
use vesuvite_perf_format::ReadCapture;

/// The threads that record the title's draws: what they wait, the frame waits.
const RECORDERS: &str = "recorders";
/// Alone on the machine they wait about 1% of their time; with builds running it was 6 to 15%.
const CROWDED_ABOVE_PCT: f64 = 3.0;

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct CpuCrowding {
    /// Milliseconds a frame, all recording threads together.
    pub queued_ms_per_frame: f64,
    /// Of the time they ran or wanted to.
    pub queued_pct: f64,
    pub crowded: bool,
}

/// The card while it was recorded; a part is null where the driver did not tell.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct CardState {
    pub clock_mhz: Option<Span>,
    pub memory_clock_mhz: Option<Span>,
    pub temperature_c: Option<Span>,
    pub power_w: Option<Span>,
    /// Of all other programs together.
    pub others_memory_mb: Option<Span>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct Span {
    pub min: u64,
    pub median: u64,
    pub max: u64,
}

impl Span {
    fn of(mut values: Vec<u64>) -> Option<Self> {
        values.sort_unstable();
        Some(Self { min: *values.first()?, median: values[values.len() / 2], max: *values.last()? })
    }
}

/// A counter's or gauge's values by time; empty if the capture has none of that name.
fn series(read: &ReadCapture, name: &str, group: Option<&str>) -> Vec<(u64, u64)> {
    let def = read.capture.counter_defs.iter().find(|d| {
        read.strings.resolve(d.name_id) == Some(name) && d.labels.get("group").map(String::as_str) == group
    });
    let Some(def) = def else { return Vec::new() };
    let value = |s: &vesuvite_perf_format::v1::CounterSample| Some((s.timestamp_ns, *s.raw_values.get(def.id as usize)?));
    let mut values: Vec<_> = read.capture.counter_samples.iter().filter_map(value).collect();
    values.sort_unstable();
    values
}

/// None for a capture without these counters, or too short for two readings of them.
pub fn cpu_crowding(read: &ReadCapture) -> Option<CpuCrowding> {
    let grown = |name: &str| {
        let values = series(read, name, Some(RECORDERS));
        let (first, last) = (values.first()?, values.last()?);
        Some((first.0, last.0, last.1.saturating_sub(first.1) as f64))
    };
    let ((from, to, queued), (_, _, run)) = (grown("sched.queued_ns")?, grown("sched.run_ns")?);
    let frames = read.capture.frames.iter().filter(|f| f.timestamp_ns > from && f.timestamp_ns <= to).count();
    if run == 0.0 || frames == 0 {
        return None;
    }
    let queued_pct = 100.0 * queued / (queued + run);
    Some(CpuCrowding { queued_ms_per_frame: queued / 1e6 / frames as f64, queued_pct, crowded: queued_pct > CROWDED_ABOVE_PCT })
}

/// None for a capture that names nothing of the card's state.
pub fn card_state(read: &ReadCapture) -> Option<CardState> {
    // A gauge is 0 until its first reading.
    let values = |name: &str| series(read, name, None).into_iter().filter(|v| v.1 > 0);
    let span = |name: &str| Span::of(values(name).map(|v| v.1).collect());
    let own = |at: u64| {
        let snaps = &read.capture.memory_snapshots;
        snaps.iter().min_by_key(|m| m.timestamp_ns.abs_diff(at)).map(|m| m.vram_mb)
    };
    let others = values("card.memory_used").filter_map(|(at, used)| Some(used.saturating_sub(own(at)?))).collect();
    let state = CardState {
        clock_mhz: span("card.clock"),
        memory_clock_mhz: span("card.memory_clock"),
        temperature_c: span("card.temperature"),
        power_w: Span::of(values("card.power").map(|v| v.1 / 1_000).collect()),
        others_memory_mb: Span::of(others),
    };
    (state != CardState::default()).then_some(state)
}

impl CpuCrowding {
    pub(crate) fn line(&self) -> String {
        format!("the title's recording threads waited {:.1} ms a frame for a CPU core ({:.1}% of their time)", self.queued_ms_per_frame, self.queued_pct)
    }

    pub(crate) fn warning(&self) -> Option<String> {
        self.crowded.then(|| format!("{}: other programs were using the CPU; do not compare CPU times or FPS with another recording", self.line()))
    }
}

impl CardState {
    /// Medians, with the lowest clock and the highest temperature.
    pub(crate) fn line(&self) -> String {
        let mut out = String::new();
        let mut part = |text: String| {
            let _ = write!(out, "{}{text}", if out.is_empty() { "" } else { ", " });
        };
        if let Some(c) = self.clock_mhz {
            part(format!("{} MHz (lowest {})", c.median, c.min));
        }
        if let Some(c) = self.memory_clock_mhz {
            part(format!("memory {} MHz", c.median));
        }
        if let Some(t) = self.temperature_c {
            part(format!("at most {} C", t.max));
        }
        if let Some(p) = self.power_w {
            part(format!("{} W", p.median));
        }
        if let Some(m) = self.others_memory_mb {
            part(format!("other programs held {} MB of its memory", m.median));
        }
        out
    }
}
