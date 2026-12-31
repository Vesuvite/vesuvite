use std::borrow::Cow;
use std::fmt::Write;

use crate::top_cpu::{CpuFunctionEntry, CpuThreadEntry, TopCpuReport};
use crate::window::FrameWindow;
use crate::window3d::{RankScope, fmt_3d, window_note};

const ON_CPU_NOTE: &str =
    "On-CPU leaf samples: time a thread spends blocked or waiting does not appear.";
const APPROX_NOTE: &str = "approx: no CPU block is proven 3D only, because it touches loading or missing frames; \
loading work may be counted and the figures read high";
const MAX_NAME_CHARS: usize = 72;

/// Why there is nothing to rank, or `None` when samples matched.
fn no_samples_text(r: &TopCpuReport) -> Option<&'static str> {
    if r.total_samples > 0 {
        None
    } else if r.blocks_recorded > 0 && r.blocks_matched == 0 {
        Some("No CPU samples in this --window; the capture has CPU samples outside it.")
    } else if r.profiler_enabled || r.blocks_recorded > 0 {
        Some("No CPU samples: the CPU profiler was on but recorded none. Check the run log for why, then record again with `vesuvite run --veprof <PATH> --cpu-profile`.")
    } else {
        Some("No CPU samples in this capture. Record with `vesuvite run --veprof <PATH> --cpu-profile`.")
    }
}

fn clip(s: &str) -> Cow<'_, str> {
    if s.chars().count() <= MAX_NAME_CHARS {
        return Cow::Borrowed(s);
    }
    let mut out: String = s.chars().take(MAX_NAME_CHARS - 1).collect();
    out.push('…');
    Cow::Owned(out)
}

fn symbol_text(e: &CpuFunctionEntry) -> Cow<'_, str> {
    if e.symbol.is_empty() {
        Cow::Owned(format!("+{:#x}", e.function_offset))
    } else {
        clip(&e.symbol)
    }
}

fn or_unnamed(s: &str) -> &str {
    if s.is_empty() { "<unnamed>" } else { s }
}

fn width<'a>(cells: impl Iterator<Item = Cow<'a, str>>, header: &str) -> usize {
    cells
        .map(|c| c.chars().count())
        .max()
        .unwrap_or(0)
        .max(header.len())
}

fn threads_text(e: &CpuFunctionEntry) -> String {
    let main = clip(or_unnamed(&e.main_thread));
    match e.other_threads {
        0 => main.into_owned(),
        n => format!("{main} +{n}"),
    }
}

fn scope_text(r: &TopCpuReport) -> &'static str {
    match r.ranked_by {
        RankScope::ThreeD => "samples in the 3D window",
        RankScope::All => "samples of all matched blocks",
    }
}

fn cpu_3d_text(r: &TopCpuReport) -> String {
    if r.frames_3d == 0 {
        return "n/a (no 3D frames in the sampled blocks)".to_string();
    }
    format!(
        "{} ms/frame over {} frames ({} of {} blocks, {} samples){}",
        fmt_3d(r.cpu_ms_per_3d_frame, r.frames_3d, r.approx),
        r.frames_3d,
        r.blocks_3d,
        r.blocks_matched,
        r.samples_3d,
        if r.approx { " [approx]" } else { "" },
    )
}

fn write_header(out: &mut String, r: &TopCpuReport, window: Option<&FrameWindow>) {
    let hz = match r.hz {
        0 => "unknown".to_string(),
        hz => format!("{hz} Hz"),
    };
    let _ = writeln!(
        out,
        "Rate: {hz}   Blocks: {}   Samples: {}   Frames: {}   Lost samples: {}   Threads unavailable: {}",
        r.blocks_matched, r.total_samples, r.total_frames, r.lost_samples, r.threads_unavailable
    );
    if let Some(note) = window_note(window) {
        let _ = writeln!(out, "{note}");
    }
    let _ = writeln!(
        out,
        "Total CPU: {:.2} ms   3D CPU, all threads: {}",
        r.total_cpu_ms,
        cpu_3d_text(r)
    );
    if r.approx {
        let _ = writeln!(out, "{APPROX_NOTE}");
    }
    let _ = writeln!(out, "Ranked by: {}", scope_text(r));
    let _ = writeln!(out, "{ON_CPU_NOTE}");
}

fn write_functions(out: &mut String, r: &TopCpuReport, entries: &[CpuFunctionEntry], indent: &str) {
    let sym_w = width(entries.iter().map(symbol_text), "Symbol");
    let mod_w = width(entries.iter().map(|e| clip(or_unnamed(&e.module))), "Module");
    let thr_w = width(entries.iter().map(|e| threads_text(e).into()), "Threads");
    let _ = writeln!(
        out,
        "{indent}{:>4}  {:<sym_w$}  {:<mod_w$}  {:<thr_w$}  {:>12}  {:>11}  {:>9}",
        "Rank", "Symbol", "Module", "Threads", "CPU Total", "3D ms/frame", "% Samples"
    );
    for e in entries {
        let _ = writeln!(
            out,
            "{indent}{:>4}  {:<sym_w$}  {:<mod_w$}  {:<thr_w$}  {:>9.2} ms  {:>11}  {:>8.2}%",
            e.rank,
            symbol_text(e),
            clip(or_unnamed(&e.module)),
            threads_text(e),
            e.cpu_ms_total,
            fmt_3d(e.ms_per_3d_frame, r.frames_3d, r.approx),
            e.pct_samples
        );
    }
}

fn thread_text(t: &CpuThreadEntry, r: &TopCpuReport) -> String {
    format!(
        "{} ({} {}): 3D {} ms/frame, total {:.2} ms, {:.2}% of samples",
        clip(or_unnamed(&t.thread)),
        t.tids,
        if t.tids == 1 { "tid" } else { "tids" },
        fmt_3d(t.ms_per_3d_frame, r.frames_3d, r.approx),
        t.cpu_ms_total,
        t.pct_samples
    )
}

pub fn format_top_cpu_text(
    r: &TopCpuReport,
    by_thread: bool,
    window: Option<&FrameWindow>,
) -> String {
    if let Some(why) = no_samples_text(r) {
        let mut out = format!("{why}\n");
        if r.lost_samples > 0 || r.threads_unavailable > 0 {
            let _ = writeln!(
                out,
                "Lost samples: {}   Threads unavailable: {}",
                r.lost_samples, r.threads_unavailable
            );
        }
        return out;
    }
    let mut out = String::new();
    write_header(&mut out, r, window);
    if by_thread {
        for t in &r.threads {
            let _ = writeln!(out, "\n#{} {}", t.rank, thread_text(t, r));
            write_functions(&mut out, r, &t.functions, "  ");
        }
    } else {
        write_functions(&mut out, r, &r.entries, "");
    }
    out
}

pub(crate) fn write_summary_section(
    out: &mut String,
    r: &TopCpuReport,
    window: Option<&FrameWindow>,
) {
    let _ = writeln!(out, "\n--- Top CPU Hotspots ---");
    write_header(out, r, window);
    let _ = writeln!(out, "Top Threads:");
    for t in &r.threads {
        let _ = writeln!(out, "  {}. {}", t.rank, thread_text(t, r));
    }
    let _ = writeln!(out, "Top Functions:");
    write_functions(out, r, &r.entries, "  ");
}
