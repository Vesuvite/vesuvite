use std::fmt::Write;

use serde::Serialize;
use vesuvite_perf_format::ReadCapture;

use crate::header::mode_mismatches;
use crate::stats::{fmt_pct_change, fmt_signed_f64, fmt_u64_commas, unix_ms_to_ymd};
use crate::summary::{SummaryReport, summarize};
use crate::window::FrameWindow;

#[derive(Debug, Clone, Serialize)]
pub struct DiffRow {
    pub metric: String,
    pub unit: String,
    pub base: f64,
    pub cand: f64,
    pub delta: f64,
    pub pct_change: String,
    pub decimals: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiffReport {
    pub label: String,
    pub base: SummaryReport,
    pub cand: SummaryReport,
    pub rows: Vec<DiffRow>,
    pub ledger_row: String,
    pub mode_mismatches: Vec<String>,
}

fn make_row(metric: impl Into<String>, unit: &str, base: f64, cand: f64, decimals: usize) -> DiffRow {
    DiffRow {
        metric: metric.into(),
        unit: unit.to_string(),
        base,
        cand,
        delta: cand - base,
        pct_change: fmt_pct_change(base, cand),
        decimals,
    }
}

pub fn diff_captures(
    base_cap: &ReadCapture,
    cand_cap: &ReadCapture,
    window: Option<&FrameWindow>,
    label: Option<&str>,
) -> DiffReport {
    let base = summarize(base_cap, window);
    let cand = summarize(cand_cap, window);
    let run_label = label.unwrap_or("candidate").to_string();

    let mut rows = vec![
        make_row("Whole-3D FPS", "fps", base.whole_3d.fps, cand.whole_3d.fps, 2),
        make_row(
            "Steady-Tail FPS",
            "fps",
            base.steady_tail.fps,
            cand.steady_tail.fps,
            2,
        ),
        make_row(
            "frame_ms p50 (tail)",
            "ms",
            base.steady_tail.frame_ms_p50,
            cand.steady_tail.frame_ms_p50,
            2,
        ),
        make_row(
            "frame_ms p95 (tail)",
            "ms",
            base.steady_tail.frame_ms_p95,
            cand.steady_tail.frame_ms_p95,
            2,
        ),
        make_row(
            "frame_ms p99 (tail)",
            "ms",
            base.steady_tail.frame_ms_p99,
            cand.steady_tail.frame_ms_p99,
            2,
        ),
        make_row(
            "prep_ms p50 (tail)",
            "ms",
            base.steady_tail.prep_ms_p50,
            cand.steady_tail.prep_ms_p50,
            2,
        ),
    ];

    let mut phase_shifts: Vec<(&str, f64, f64)> = base
        .steady_tail
        .prep_phases
        .iter()
        .zip(cand.steady_tail.prep_phases.iter())
        .map(|(b, c)| (b.name.as_str(), b.mean_ms, c.mean_ms))
        .filter(|(_, b, c)| (c - b).abs() >= 0.005)
        .collect();
    phase_shifts.sort_by(|a, b| (b.2 - b.1).abs().total_cmp(&(a.2 - a.1).abs()));
    for (name, b, c) in phase_shifts.into_iter().take(5) {
        rows.push(make_row(format!("prep.{name} mean"), "ms", b, c, 3));
    }

    rows.extend([
        make_row(
            "Peak VRAM",
            "MiB",
            base.memory.vram_peak_mb as f64,
            cand.memory.vram_peak_mb as f64,
            0,
        ),
        make_row(
            "Median VRAM",
            "MiB",
            base.memory.vram_median_mb,
            cand.memory.vram_median_mb,
            1,
        ),
        make_row(
            "Peak RSS",
            "MiB",
            base.memory.rss_peak_mb as f64,
            cand.memory.rss_peak_mb as f64,
            0,
        ),
        make_row(
            "Median RSS",
            "MiB",
            base.memory.rss_median_mb,
            cand.memory.rss_median_mb,
            1,
        ),
        make_row(
            "anon_huge_mb (med)",
            "MiB",
            base.memory.anon_huge_median_mb,
            cand.memory.anon_huge_median_mb,
            1,
        ),
        make_row(
            "slabs",
            "",
            base.memory.slabs as f64,
            cand.memory.slabs as f64,
            0,
        ),
        make_row(
            "slab_used_mb",
            "MiB",
            base.memory.slab_used_mb as f64,
            cand.memory.slab_used_mb as f64,
            0,
        ),
        make_row(
            "set0.upload_grows",
            "",
            base.subsystems.vk_set0_upload.upload_grows as f64,
            cand.subsystems.vk_set0_upload.upload_grows as f64,
            0,
        ),
        make_row(
            "lto.swapped",
            "",
            base.subsystems.lto.swapped as f64,
            cand.subsystems.lto.swapped as f64,
            0,
        ),
        make_row(
            "lto.link_ms",
            "ms",
            base.subsystems.lto.link_ms as f64,
            cand.subsystems.lto.link_ms as f64,
            0,
        ),
        make_row(
            "placed.count",
            "",
            base.memory.placed.count as f64,
            cand.memory.placed.count as f64,
            0,
        ),
        make_row(
            "placed.mb",
            "MiB",
            base.memory.placed.mb as f64,
            cand.memory.placed.mb as f64,
            0,
        ),
        make_row(
            "small_sends",
            "MB/frame",
            bytes_per_frame_mb(
                base.subsystems.transfers.small_sends_bytes,
                if window.is_some() {
                    base.steady_tail.frame_count
                } else {
                    base_cap.capture.frames.len()
                },
            ),
            bytes_per_frame_mb(
                cand.subsystems.transfers.small_sends_bytes,
                if window.is_some() {
                    cand.steady_tail.frame_count
                } else {
                    cand_cap.capture.frames.len()
                },
            ),
            2,
        ),
        make_row(
            "readbacks",
            "MB/frame",
            bytes_per_frame_mb(
                base.subsystems.transfers.readbacks_bytes,
                if window.is_some() {
                    base.steady_tail.frame_count
                } else {
                    base_cap.capture.frames.len()
                },
            ),
            bytes_per_frame_mb(
                cand.subsystems.transfers.readbacks_bytes,
                if window.is_some() {
                    cand.steady_tail.frame_count
                } else {
                    cand_cap.capture.frames.len()
                },
            ),
            2,
        ),
    ]);

    let mode_mismatches = mode_mismatches(&base.header, &cand.header);
    let ledger_row = build_ledger_row(&base, &cand, &run_label);
    DiffReport {
        label: run_label,
        base,
        cand,
        rows,
        ledger_row,
        mode_mismatches,
    }
}

fn bytes_per_frame_mb(bytes: u64, frames: usize) -> f64 {
    if frames == 0 {
        0.0
    } else {
        (bytes as f64) / (1024.0 * 1024.0) / (frames as f64)
    }
}

fn build_ledger_row(base: &SummaryReport, cand: &SummaryReport, label: &str) -> String {
    let h = &cand.header;
    let date = unix_ms_to_ymd(h.start_unix_ms);
    let run_col = format!("**{label}**");
    let commit_col = if h.git_commit.is_empty() {
        "—".to_string()
    } else {
        let short: String = h.git_commit.chars().take(8).collect();
        format!("`{short}`")
    };

    let flags = h.ledger_flags();
    let flags_col = if flags.is_empty() {
        "—".to_string()
    } else {
        flags.join(", ")
    };

    let fps_col = format!(
        "`{:.2}` whole 3D / `{:.2}` tail",
        cand.whole_3d.fps, cand.steady_tail.fps
    );
    let frame_col = format!(
        "Whole 3D: `{:.2} / {:.2} / {:.2}` · Tail: `{:.2} / {:.2} / {:.2}`",
        cand.whole_3d.frame_ms_p50,
        cand.whole_3d.frame_ms_p95,
        cand.whole_3d.frame_ms_p99,
        cand.steady_tail.frame_ms_p50,
        cand.steady_tail.frame_ms_p95,
        cand.steady_tail.frame_ms_p99
    );
    let prep_col = format!(
        "`{:.2}` whole / `{:.2}` tail",
        cand.whole_3d.prep_ms_p50, cand.steady_tail.prep_ms_p50
    );
    let vram_col = if cand.memory.vram_peak_mb > 0 {
        format!("`{} MiB`", fmt_u64_commas(cand.memory.vram_peak_mb))
    } else {
        "—".to_string()
    };
    let rss_col = if cand.memory.rss_peak_mb > 0 {
        format!("`{} MiB` RSS peak", fmt_u64_commas(cand.memory.rss_peak_mb))
    } else {
        "—".to_string()
    };

    let mut notes = Vec::new();
    let fps_delta = cand.steady_tail.fps - base.steady_tail.fps;
    notes.push(format!(
        "tail FPS `{:.2}→{:.2}` ({})",
        base.steady_tail.fps,
        cand.steady_tail.fps,
        fmt_signed_f64(fps_delta, 2)
    ));
    if base.memory.vram_peak_mb != cand.memory.vram_peak_mb {
        let v_delta = cand.memory.vram_peak_mb as f64 - base.memory.vram_peak_mb as f64;
        notes.push(format!(
            "VRAM `{}→{} MiB` ({} MiB)",
            fmt_u64_commas(base.memory.vram_peak_mb),
            fmt_u64_commas(cand.memory.vram_peak_mb),
            fmt_signed_f64(v_delta, 0)
        ));
    }
    if base.subsystems.vk_set0_upload.upload_grows != cand.subsystems.vk_set0_upload.upload_grows
        || cand.subsystems.vk_set0_upload.upload_grows > 0
    {
        notes.push(format!(
            "`upload_grows` `{}→{}`",
            base.subsystems.vk_set0_upload.upload_grows,
            cand.subsystems.vk_set0_upload.upload_grows
        ));
    }
    if cand.memory.slabs > 0 || base.memory.slabs > 0 {
        notes.push(format!(
            "`slabs` `{}→{}` (`{}→{} MiB`)",
            base.memory.slabs,
            cand.memory.slabs,
            base.memory.slab_used_mb,
            cand.memory.slab_used_mb
        ));
    }
    if cand.memory.placed.count > 0 || base.memory.placed.count > 0 {
        notes.push(format!(
            "`placed` `{}→{}` (`{}→{} MiB`)",
            base.memory.placed.count,
            cand.memory.placed.count,
            base.memory.placed.mb,
            cand.memory.placed.mb
        ));
    }
    if cand.subsystems.lto.swapped > 0 || base.subsystems.lto.swapped > 0 {
        notes.push(format!(
            "`lto` `{}→{}` swapped (`{}→{} ms`)",
            base.subsystems.lto.swapped,
            cand.subsystems.lto.swapped,
            base.subsystems.lto.link_ms,
            cand.subsystems.lto.link_ms
        ));
    }

    format!(
        "| {date} | {run_col} | {commit_col} | {flags_col} | {fps_col} | {frame_col} | {prep_col} | {vram_col} | {rss_col} | {} |",
        notes.join("; ")
    )
}

fn mismatch_warning(report: &DiffReport) -> Option<String> {
    (!report.mode_mismatches.is_empty()).then(|| {
        format!(
            "WARNING: capture modes differ, so the deltas include their cost: {}",
            report.mode_mismatches.join("; ")
        )
    })
}

pub fn format_diff_table(report: &DiffReport) -> String {
    let name_w = report
        .rows
        .iter()
        .map(|r| r.metric.len())
        .max()
        .unwrap_or(6)
        .max(6);
    let mut out = String::new();
    if let Some(warning) = mismatch_warning(report) {
        let _ = writeln!(out, "{warning}");
    }
    let _ = writeln!(
        out,
        "{:<name_w$}  {:>14}  {:>14}  {:>14}  {:>10}",
        "Metric", "Base", "Candidate", "Delta", "% Change"
    );
    let _ = writeln!(
        out,
        "{:-<name_w$}  {:-<14}  {:-<14}  {:-<14}  {:-<10}",
        "", "", "", "", ""
    );
    for r in &report.rows {
        let base_s = format_val(r.base, r.decimals, &r.unit);
        let cand_s = format_val(r.cand, r.decimals, &r.unit);
        let delta_s = format_delta(r.delta, r.decimals, &r.unit);
        let _ = writeln!(
            out,
            "{:<name_w$}  {:>14}  {:>14}  {:>14}  {:>10}",
            r.metric, base_s, cand_s, delta_s, r.pct_change
        );
    }
    out
}

pub fn format_diff_markdown(report: &DiffReport) -> String {
    let mut out = String::new();
    if let Some(warning) = mismatch_warning(report) {
        let _ = writeln!(out, "> {warning}\n");
    }
    let _ = writeln!(out, "| Metric | Base | Candidate | Delta | % Change |");
    let _ = writeln!(out, "|---|---:|---:|---:|---:|");
    for r in &report.rows {
        let base_s = format_val(r.base, r.decimals, &r.unit);
        let cand_s = format_val(r.cand, r.decimals, &r.unit);
        let delta_s = format_delta(r.delta, r.decimals, &r.unit);
        let _ = writeln!(
            out,
            "| {} | `{}` | `{}` | `{}` | `{}` |",
            r.metric, base_s, cand_s, delta_s, r.pct_change
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Date | Gate / Run | Commit | Mode & Flags | FPS (Steady) | `frame_ms` p50 / p95 / p99 | `prep_ms` p50 | Peak VRAM (`nvidia-smi`) | Memory (RSS / Commit) | Key Verification & Notes |"
    );
    let _ = writeln!(out, "|---|---|---|---|---:|---|---:|---:|---:|---|");
    let _ = writeln!(out, "{}", report.ledger_row);
    out
}

fn format_val(v: f64, decimals: usize, unit: &str) -> String {
    if unit.is_empty() {
        format!("{v:.*}", decimals)
    } else {
        format!("{v:.*} {unit}", decimals)
    }
}

fn format_delta(delta: f64, decimals: usize, unit: &str) -> String {
    let s = fmt_signed_f64(delta, decimals);
    if unit.is_empty() {
        s
    } else {
        format!("{s} {unit}")
    }
}
