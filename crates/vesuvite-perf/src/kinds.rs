use std::fmt::Write;

use serde::Serialize;
use vesuvite_perf_format::card_rows::{BarrierRow, CardKind};
use vesuvite_perf_format::v1::ShaderTimingEntry;

use crate::stats::us_to_ms;
use crate::window3d::{fmt_3d, per_frame};

/// The card's time in one kind of work, over all matched blocks and per 3D frame.
#[derive(Debug, Clone, Default, Serialize)]
pub struct KindEntry {
    pub kind: String,
    pub gpu_ms_total: f64,
    pub ms_per_3d_frame: f64,
    pub invocations_per_frame: f64,
}

/// The counts are per 3D frame, or per frame of all matched blocks without one.
#[derive(Debug, Clone, Default, Serialize)]
pub struct KindReport {
    pub entries: Vec<KindEntry>,
    /// Barriers, clears and copies have rows of their own; false in captures from before they had.
    pub split: bool,
    pub barriers_per_frame: f64,
    pub barriers_all_commands_per_frame: f64,
    pub barriers_layout_per_frame: f64,
    pub overlapped_per_frame: f64,
    pub shader_stretches_per_frame: f64,
}

/// A count over all blocks and over those of 3D frames.
#[derive(Clone, Copy, Default)]
struct Both {
    all: u64,
    in_3d: u64,
}

impl Both {
    fn add(&mut self, n: u64, in_3d: bool) {
        self.all = self.all.saturating_add(n);
        if in_3d {
            self.in_3d = self.in_3d.saturating_add(n);
        }
    }
}

#[derive(Default)]
pub(crate) struct KindTotals {
    us: [Both; CardKind::COUNT],
    count: [Both; CardKind::COUNT],
    all_commands: Both,
    layout: Both,
    overlapped: Both,
}

impl KindTotals {
    pub(crate) fn add(&mut self, row: &str, entry: &ShaderTimingEntry, in_3d: bool) {
        let kind = CardKind::of(row) as usize;
        self.us[kind].add(entry.gpu_us_total, in_3d);
        self.count[kind].add(entry.invocations, in_3d);
        self.overlapped.add(entry.overlapped, in_3d);
        if let Some(b) = BarrierRow::of(row) {
            self.all_commands.add(if b.all_commands { entry.invocations } else { 0 }, in_3d);
            self.layout.add(if b.layout { entry.invocations } else { 0 }, in_3d);
        }
    }

    pub(crate) fn report(&self, frames_3d: u64, total_frames: u64) -> KindReport {
        let per = |n: Both| if frames_3d > 0 { per_frame(n.in_3d as f64, frames_3d) } else { per_frame(n.all as f64, total_frames) };
        let count = |k: CardKind| self.count[k as usize];
        let entries = CardKind::ALL
            .into_iter()
            .filter(|&k| count(k).all > 0)
            .map(|k| KindEntry {
                kind: k.name().to_owned(),
                gpu_ms_total: us_to_ms(self.us[k as usize].all),
                ms_per_3d_frame: per_frame(us_to_ms(self.us[k as usize].in_3d), frames_3d),
                invocations_per_frame: per(count(k)),
            })
            .collect();
        KindReport {
            entries,
            split: [CardKind::Barriers, CardKind::Clears, CardKind::Copies].into_iter().any(|k| count(k).all > 0),
            barriers_per_frame: per(count(CardKind::Barriers)),
            barriers_all_commands_per_frame: per(self.all_commands),
            barriers_layout_per_frame: per(self.layout),
            overlapped_per_frame: per(self.overlapped),
            shader_stretches_per_frame: per(count(CardKind::Compute)) + per(count(CardKind::Draws)),
        }
    }
}

pub(crate) fn write_kinds(out: &mut String, report: &KindReport, frames_3d: u64, approx: bool) {
    let _ = writeln!(out, "By kind of work:");
    let _ = writeln!(out, "  {:<24}{:>11}  {:>11}  {:>13}", "Kind", "3D ms/frame", "GPU Total", "Invocs/frame");
    for e in &report.entries {
        let _ = writeln!(
            out,
            "  {:<24}{:>11}  {:>8.2} ms  {:>13.1}",
            e.kind,
            fmt_3d(e.ms_per_3d_frame, frames_3d, approx),
            e.gpu_ms_total,
            e.invocations_per_frame
        );
    }
    if !report.split {
        let _ = writeln!(
            out,
            "No barrier, clear or copy has a row here: the capture is older than the split, and shader rows also hold what was recorded behind them."
        );
        return;
    }
    let _ = writeln!(
        out,
        "Barrier commands per frame: {:.1}, with ALL_COMMANDS on a side {:.1}, changing an image layout {:.1}",
        report.barriers_per_frame, report.barriers_all_commands_per_frame, report.barriers_layout_per_frame
    );
    let _ = writeln!(
        out,
        "Shader stretches per frame: {:.1}, begun with no barrier since the shader before {:.1} (those run together; the time between the two is not split exactly)",
        report.shader_stretches_per_frame, report.overlapped_per_frame
    );
}
