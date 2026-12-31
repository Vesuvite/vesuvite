use std::collections::HashMap;
use std::fmt::Write;

use serde::Serialize;
use vesuvite_perf_format::ReadCapture;
use vesuvite_perf_format::v1::QueueKind;

use crate::kinds::{KindReport, KindTotals, write_kinds};
use crate::stats::us_to_ms;
use crate::window::FrameWindow;
use crate::window3d::{Cover, FrameSlots, RankScope, fmt_3d, per_frame, window_note};

#[derive(Debug, Clone, Default, Serialize)]
pub struct ShaderRankEntry {
    pub rank: usize,
    pub shader: String,
    pub queue: String,
    pub gpu_us_total: u64,
    pub gpu_ms_total: f64,
    pub avg_gpu_ms_per_frame: f64,
    pub pct_gpu_time: f64,
    pub invocations: u64,
    pub longest_us: u64,
    pub longest_ms: f64,
    pub gpu_ms_3d_total: f64,
    pub ms_per_3d_frame: f64,
    /// Of `invocations`, those that began with no barrier since the shader before them.
    pub overlapped: u64,
}

/// The `_3d` fields cover `blocks_3d` only and are zero when `frames_3d` is zero.
#[derive(Debug, Clone, Default, Serialize)]
pub struct TopShadersReport {
    pub blocks_matched: usize,
    pub total_frames: u64,
    pub total_gpu_us: u64,
    pub unique_shaders: usize,
    pub ranked_by: RankScope,
    pub blocks_3d: usize,
    pub frames_3d: u64,
    pub gpu_ms_3d_total: f64,
    pub gpu_ms_per_3d_frame: f64,
    pub approx: bool,
    pub kinds: KindReport,
    pub entries: Vec<ShaderRankEntry>,
}

#[derive(Default)]
struct Accum {
    gpu_us_total: u64,
    gpu_us_3d: u64,
    invocations: u64,
    longest_us: u64,
    overlapped: u64,
}

fn queue_name(kind: QueueKind) -> &'static str {
    match kind {
        QueueKind::Direct => "direct",
        QueueKind::Compute => "compute",
        QueueKind::Copy => "copy",
        QueueKind::Layer => "layer",
        QueueKind::Unspecified => "unspecified",
    }
}

/// Ranks by 3D ms/frame, or by total GPU time in `window` when one is given.
pub fn top_shaders(
    read: &ReadCapture,
    top_n: usize,
    window: Option<&FrameWindow>,
) -> TopShadersReport {
    let scope = if window.is_some() {
        RankScope::All
    } else {
        RankScope::ThreeD
    };
    rank_shaders(read, top_n, window, scope)
}

pub(crate) fn rank_shaders(
    read: &ReadCapture,
    top_n: usize,
    window: Option<&FrameWindow>,
    wanted: RankScope,
) -> TopShadersReport {
    let cap = &read.capture;
    let blocks: Vec<&_> = cap
        .shader_timings
        .iter()
        .filter(|b| window.is_none_or(|w| w.matches_shader_block(b, &cap.frames)))
        .collect();

    if blocks.is_empty() {
        return TopShadersReport::default();
    }

    let slots = FrameSlots::by_index(&cap.frames);
    let covers: Vec<Cover> = blocks
        .iter()
        .map(|b| match (b.frame_start, b.frame_end) {
            (0, 0) => Cover::default(),
            (first, last) => slots.cover_collected(first, last),
        })
        .collect();
    let sel = slots.select_3d(&covers);
    let ranked_by = if sel.frames > 0 { wanted } else { RankScope::All };

    let mut kinds = KindTotals::default();
    let mut total_frames = 0u64;
    let mut map: HashMap<(String, &'static str), Accum> = HashMap::new();
    for (block, &in_3d) in blocks.iter().zip(&sel.in_3d) {
        let span = if block.frame_end >= block.frame_start && block.frame_end > 0 {
            block.frame_end - block.frame_start + 1
        } else {
            1
        };
        total_frames = total_frames.saturating_add(span);
        for entry in &block.entries {
            let shader = read
                .strings
                .resolve(entry.shader_name_id)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("<unknown:#{}>", entry.shader_name_id));
            kinds.add(&shader, entry, in_3d);
            let queue = queue_name(entry.queue_kind());
            let acc = map.entry((shader, queue)).or_default();
            acc.gpu_us_total = acc.gpu_us_total.saturating_add(entry.gpu_us_total);
            if in_3d {
                acc.gpu_us_3d = acc.gpu_us_3d.saturating_add(entry.gpu_us_total);
            }
            acc.invocations = acc.invocations.saturating_add(entry.invocations);
            acc.longest_us = acc.longest_us.max(entry.longest_us);
            acc.overlapped = acc.overlapped.saturating_add(entry.overlapped);
        }
    }

    let total_gpu_us: u64 = map.values().map(|a| a.gpu_us_total).sum();
    let gpu_ms_3d_total = us_to_ms(map.values().map(|a| a.gpu_us_3d).sum());
    let unique_shaders = map.len();
    let frames_div = total_frames.max(1) as f64;

    let mut ranked: Vec<((String, &'static str), Accum)> = map.into_iter().collect();
    ranked.sort_by(|a, b| {
        let in_scope = |acc: &Accum| match ranked_by {
            RankScope::ThreeD => acc.gpu_us_3d,
            RankScope::All => acc.gpu_us_total,
        };
        in_scope(&b.1)
            .cmp(&in_scope(&a.1))
            .then_with(|| b.1.gpu_us_total.cmp(&a.1.gpu_us_total))
            .then_with(|| a.0.0.cmp(&b.0.0))
            .then_with(|| a.0.1.cmp(b.0.1))
    });

    let entries: Vec<ShaderRankEntry> = ranked
        .into_iter()
        .take(top_n)
        .enumerate()
        .map(|(idx, ((shader, queue), acc))| {
            let gpu_ms_total = us_to_ms(acc.gpu_us_total);
            let pct_gpu_time = if total_gpu_us > 0 {
                acc.gpu_us_total as f64 * 100.0 / total_gpu_us as f64
            } else {
                0.0
            };
            ShaderRankEntry {
                rank: idx + 1,
                shader,
                queue: queue.to_string(),
                gpu_us_total: acc.gpu_us_total,
                gpu_ms_total,
                avg_gpu_ms_per_frame: gpu_ms_total / frames_div,
                pct_gpu_time,
                invocations: acc.invocations,
                longest_us: acc.longest_us,
                longest_ms: us_to_ms(acc.longest_us),
                gpu_ms_3d_total: us_to_ms(acc.gpu_us_3d),
                ms_per_3d_frame: per_frame(us_to_ms(acc.gpu_us_3d), sel.frames),
                overlapped: acc.overlapped,
            }
        })
        .collect();

    TopShadersReport {
        blocks_matched: blocks.len(),
        total_frames,
        total_gpu_us,
        unique_shaders,
        ranked_by,
        blocks_3d: sel.blocks,
        frames_3d: sel.frames,
        gpu_ms_3d_total,
        gpu_ms_per_3d_frame: per_frame(gpu_ms_3d_total, sel.frames),
        approx: sel.approx,
        kinds: kinds.report(sel.frames, total_frames),
        entries,
    }
}

const APPROX_NOTE: &str = "approx: no timed block is proven 3D only, because it or the frames just before it \
include loading or missing frames; loading work may be counted and the figures read high";
const GPU_TIME_NOTE: &str = "GPU times are the rows' time summed over all queues, so they can exceed wall time. \
Work counts in the frame its GPU result came back, up to a few frames after it was submitted.";

fn gpu_3d_text(report: &TopShadersReport) -> String {
    if report.frames_3d == 0 {
        return "n/a (no 3D frames in the timed blocks)".to_string();
    }
    format!(
        "{} ms/frame over {} frames ({} of {} blocks, {:.2} ms){}",
        fmt_3d(report.gpu_ms_per_3d_frame, report.frames_3d, report.approx),
        report.frames_3d,
        report.blocks_3d,
        report.blocks_matched,
        report.gpu_ms_3d_total,
        if report.approx { " [approx]" } else { "" },
    )
}

pub fn format_top_shaders_table(
    report: &TopShadersReport,
    window: Option<&FrameWindow>,
) -> String {
    if report.entries.is_empty() {
        return "No shader timing blocks found.\n".to_string();
    }
    let name_w = report
        .entries
        .iter()
        .map(|e| e.shader.len())
        .max()
        .unwrap_or(6)
        .max(6);
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Blocks: {}   Frames: {}   Shader time, all queues: {:.2} ms   Unique Shaders: {}",
        report.blocks_matched,
        report.total_frames,
        us_to_ms(report.total_gpu_us),
        report.unique_shaders
    );
    if let Some(note) = window_note(window) {
        let _ = writeln!(out, "{note}");
    }
    let _ = writeln!(out, "3D GPU: {}", gpu_3d_text(report));
    if report.approx {
        let _ = writeln!(out, "{APPROX_NOTE}");
    }
    let _ = writeln!(out, "{GPU_TIME_NOTE}");
    write_kinds(&mut out, &report.kinds, report.frames_3d, report.approx);
    let _ = writeln!(
        out,
        "Ranked by: {}",
        match report.ranked_by {
            RankScope::ThreeD => "3D ms/frame",
            RankScope::All => "GPU total of all matched blocks",
        }
    );
    let _ = writeln!(
        out,
        "{:>4}  {:<name_w$}  {:<8}  {:>11}  {:>11}  {:>12}  {:>7}  {:>10}  {:>10}",
        "Rank", "Shader", "Queue", "3D ms/frame", "GPU Total", "All ms/frame", "% GPU", "Invocs", "Longest"
    );
    let _ = writeln!(
        out,
        "{:-<4}  {:-<name_w$}  {:-<8}  {:-<11}  {:-<11}  {:-<12}  {:-<7}  {:-<10}  {:-<10}",
        "", "", "", "", "", "", "", "", ""
    );
    for e in &report.entries {
        let _ = writeln!(
            out,
            "{:>4}  {:<name_w$}  {:<8}  {:>11}  {:>8.2} ms  {:>12.3}  {:>6.2}%  {:>10}  {:>7.3} ms",
            e.rank,
            e.shader,
            e.queue,
            fmt_3d(e.ms_per_3d_frame, report.frames_3d, report.approx),
            e.gpu_ms_total,
            e.avg_gpu_ms_per_frame,
            e.pct_gpu_time,
            e.invocations,
            e.longest_ms
        );
    }
    out
}

pub(crate) fn write_summary_section(
    out: &mut String,
    report: &TopShadersReport,
    window: Option<&FrameWindow>,
) {
    let _ = writeln!(out, "\n--- GPU Shaders ---");
    if let Some(note) = window_note(window) {
        let _ = writeln!(out, "{note}");
    }
    let _ = writeln!(out, "GPU 3D:       {}", gpu_3d_text(report));
    if report.approx {
        let _ = writeln!(out, "              {APPROX_NOTE}");
    }
    let _ = writeln!(
        out,
        "GPU total:    {:.2} ms shader time, all queues, over {} frames ({} blocks, {} shaders)",
        us_to_ms(report.total_gpu_us),
        report.total_frames,
        report.blocks_matched,
        report.unique_shaders
    );
    let _ = writeln!(out, "{GPU_TIME_NOTE}");
    write_kinds(out, &report.kinds, report.frames_3d, report.approx);
    let _ = writeln!(
        out,
        "{}",
        match report.ranked_by {
            RankScope::ThreeD => "Top Shaders (3D window):",
            RankScope::All => "Top Shaders (GPU total, no 3D frames timed):",
        }
    );
    for e in &report.entries {
        let _ = writeln!(
            out,
            "  {}. {} [{}]  3D {} ms/frame  total {:.2} ms",
            e.rank,
            e.shader,
            e.queue,
            fmt_3d(e.ms_per_3d_frame, report.frames_3d, report.approx),
            e.gpu_ms_total
        );
    }
}
