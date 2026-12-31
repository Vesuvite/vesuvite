//! One page on a camera flight's recording: frame, CPU and card times of each measured stretch.

use std::fmt::Write as _;

use serde::Serialize;
use vesuvite_perf_format::ReadCapture;
use vesuvite_perf_format::v1::{FrameSample, StretchPart};

use crate::stats::{low_fps_from_frame_us, unix_ms_to_ymd, us_to_ms};
use crate::window3d::frame_start_ns;

/// Fewer frames than this have no 1% low: it would be a single frame.
const LOW_LEAST: usize = 100;

#[derive(Debug, Clone, Default, Serialize)]
pub struct FrameTimes {
    pub frames: usize,
    pub seconds: f64,
    pub fps: f64,
    pub low_1_percent_fps: Option<f64>,
    pub worst_ms: f64,
    pub cpu_ms: Option<f64>,
    pub card_ms: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct StretchTimes {
    pub name: String,
    #[serde(flatten)]
    pub times: FrameTimes,
    pub loaded_bytes: u64,
    pub loading_ms: u64,
    pub started_loading: bool,
    /// Frames shown inside it that the recording does not hold.
    pub missing_frames: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct FlightReport {
    pub name: String,
    pub date: String,
    pub gpu: String,
    pub driver: String,
    pub save: String,
    pub script: String,
    pub commit: String,
    pub build: String,
    pub stretches: Vec<StretchTimes>,
    pub all: FrameTimes,
    pub crowding: Option<crate::CpuCrowding>,
    pub card_state: Option<crate::CardState>,
    pub dropped_messages: u64,
    /// False for a recording cut off before its end.
    pub finished: bool,
}

/// The measured stretches of a recording; none if no flight was recorded.
pub fn flight_report(read: &ReadCapture) -> FlightReport {
    let cap = &read.capture;
    let header = cap.headers.last().cloned().unwrap_or_default();
    let flag = |key: &str| header.env_flags.get(key).cloned().unwrap_or_default();
    let mut frames: Vec<&FrameSample> = cap.frames.iter().filter(|f| f.frame_us > 0).collect();
    frames.sort_by_key(|f| f.timestamp_ns);
    let mut all = Vec::new();
    let mut stretches = Vec::new();
    for s in cap.stretches.iter().filter(|s| s.part() == StretchPart::Measured) {
        // A frame that began before the stretch is the cut's, not the stretch's.
        let within: Vec<&FrameSample> =
            frames.iter().copied().filter(|f| frame_start_ns(f) >= s.start_ns && f.timestamp_ns <= s.end_ns).collect();
        let span = match (within.first(), within.last()) {
            (Some(a), Some(b)) => (b.frame_index + 1).saturating_sub(a.frame_index),
            _ => 0,
        };
        stretches.push(StretchTimes {
            name: read.strings.resolve_or(s.name_id, "?").to_owned(),
            times: times(&within),
            loaded_bytes: s.loaded_bytes,
            loading_ms: s.loading_ms,
            started_loading: s.started_loading,
            missing_frames: span.saturating_sub(within.len() as u64),
        });
        all.extend(within);
    }
    FlightReport {
        name: flag("scene"),
        date: unix_ms_to_ymd(header.start_unix_ms),
        gpu: header.gpu_name.clone(),
        driver: header.driver_version.clone(),
        save: flag("scene_save").chars().take(16).collect(),
        script: flag("scene_script"),
        commit: header.git_commit.chars().take(12).collect(),
        build: flag("scene_build"),
        all: times(&all),
        stretches,
        crowding: crate::cpu_crowding(read),
        card_state: crate::card_state(read),
        dropped_messages: cap.footers.last().map_or(0, |f| f.dropped_messages),
        finished: read.finished && !read.truncated,
    }
}

fn times(frames: &[&FrameSample]) -> FrameTimes {
    let us: Vec<u64> = frames.iter().map(|f| f.frame_us).collect();
    let total: u64 = us.iter().sum();
    if total == 0 {
        return FrameTimes::default();
    }
    let count = us.len() as f64;
    // Recordings from before these fields have them zero in every frame.
    let mean = |of: fn(&FrameSample) -> u64| {
        let sum: u64 = frames.iter().map(|f| of(f)).sum();
        (sum > 0).then(|| us_to_ms(sum) / count)
    };
    FrameTimes {
        frames: us.len(),
        seconds: total as f64 / 1e6,
        fps: count * 1e6 / total as f64,
        low_1_percent_fps: (us.len() >= LOW_LEAST).then(|| low_fps_from_frame_us(&us, 0.01)),
        worst_ms: us_to_ms(us.iter().copied().max().unwrap_or(0)),
        cpu_ms: mean(|f| f.cpu_us),
        card_ms: mean(|f| f.card_us),
    }
}

/// The report as a page of text, or why there is none.
pub fn format_flight(report: &FlightReport) -> Result<String, String> {
    if report.stretches.is_empty() {
        return Err("the recording has no measured stretch: it is not of a camera flight, or that ended early".to_owned());
    }
    let mut out = String::new();
    let or_dash = |s: &str| if s.is_empty() { "-".to_owned() } else { s.to_owned() };
    let _ = writeln!(out, "Camera flight  {}, {}", or_dash(&report.name), report.date);
    let _ = writeln!(out, "Card           {}, driver {}", or_dash(&report.gpu), or_dash(&report.driver));
    if let Some(card) = &report.card_state {
        let _ = writeln!(out, "               {}", card.line());
    }
    let _ = writeln!(out, "vesuvite           commit {}, build {}", or_dash(&report.commit), or_dash(&report.build));
    let _ = writeln!(out, "Start          save {}, route {}", or_dash(&report.save), or_dash(&report.script));
    let _ = writeln!(out);
    let width = report.stretches.iter().map(|s| s.name.chars().count()).chain(["all stretches".len()]).max().unwrap_or(0);
    let _ = writeln!(
        out,
        "{:<width$}  {:>5}  {:>7}  {:>6}  {:>8}  {:>6}  {:>7}  {:>7}  loading",
        "stretch", "s", "avg FPS", "1% low", "worst ms", "CPU ms", "card ms", "new MB"
    );
    let cell = |v: Option<f64>| v.map_or_else(|| "n/a".to_owned(), |v| format!("{v:.1}"));
    let mut row = |name: &str, t: &FrameTimes, loaded: u64, loading: &str| {
        let _ = writeln!(
            out,
            "{name:<width$}  {:>5.1}  {:>7.1}  {:>6}  {:>8.1}  {:>6}  {:>7}  {:>7.1}  {loading}",
            t.seconds,
            t.fps,
            cell(t.low_1_percent_fps),
            t.worst_ms,
            cell(t.cpu_ms),
            cell(t.card_ms),
            loaded as f64 / 1e6,
        );
    };
    for s in &report.stretches {
        row(&s.name, &s.times, s.loaded_bytes, &loading(s));
    }
    row("all stretches", &report.all, report.stretches.iter().map(|s| s.loaded_bytes).sum(), "");
    let notes = notes(report);
    if !notes.is_empty() {
        let _ = writeln!(out);
        for note in notes {
            let _ = writeln!(out, "WARNING: {note}");
        }
    }
    let _ = writeln!(
        out,
        "\nCPU ms: from one frame shown to the last work sent for the next, the CPU's waits included.\n\
         card ms: with work of ours on the card. The two overlap. 1% low: mean of the slowest 1% of frames.\n\
         new MB: textures and geometry loaded on the way. loading: its seconds with more than 1 MB of them.\n\
         Holds, cuts and the cool-down are not in any number."
    );
    Ok(out)
}

fn loading(s: &StretchTimes) -> String {
    match (s.started_loading, s.loading_ms) {
        (false, 0) => "-".to_owned(),
        (false, ms) => format!("{:.1} s", ms as f64 / 1e3),
        (true, 0) => "at its start".to_owned(),
        (true, ms) => format!("at its start, {:.1} s", ms as f64 / 1e3),
    }
}

fn notes(report: &FlightReport) -> Vec<String> {
    let mut notes: Vec<String> = report.crowding.iter().filter_map(crate::CpuCrowding::warning).collect();
    for s in &report.stretches {
        if s.started_loading {
            notes.push(format!("{} began before its place had loaded; do not compare it", s.name));
        }
        if s.loading_ms > 0 {
            notes.push(format!("{}: loading was still busy for {:.1} s of it", s.name, s.loading_ms as f64 / 1e3));
        }
        if s.times.frames == 0 {
            notes.push(format!("{} has no whole frame", s.name));
        }
        if s.missing_frames > 0 {
            notes.push(format!("{}: {} frames are not in the recording", s.name, s.missing_frames));
        }
    }
    if report.dropped_messages > 0 {
        notes.push(format!("the recorder lost {} messages", report.dropped_messages));
    }
    if !report.finished {
        notes.push("the recording was cut off before its end".to_owned());
    }
    notes
}
