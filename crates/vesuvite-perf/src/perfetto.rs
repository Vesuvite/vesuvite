use std::fs;
use std::path::Path;

use serde::Serialize;
use serde_json::{Value, json};
use vesuvite_perf_format::v1::FrameSample;
use vesuvite_perf_format::{PREP_PHASE_NAMES, ReadCapture};

use crate::window::{FrameWindow, filter_by_time_or_all};

const PID_VESUVITE: u32 = 1;
const TID_FRAME: u32 = 1;
const TID_PREP: u32 = 2;
const TID_SHADERS: u32 = 3;
const TID_MEMORY: u32 = 4;
const TID_SUBSYSTEMS: u32 = 5;

#[derive(Serialize)]
struct TraceFile {
    #[serde(rename = "traceEvents")]
    trace_events: Vec<TraceEvent>,
    #[serde(rename = "displayTimeUnit")]
    display_time_unit: &'static str,
}

#[derive(Serialize)]
struct TraceEvent {
    ph: &'static str,
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    cat: Option<&'static str>,
    pid: u32,
    tid: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    ts: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dur: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    s: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    args: Option<Value>,
}

fn meta_event(name: &'static str, tid: u32, label: &str) -> TraceEvent {
    TraceEvent {
        ph: "M",
        name: name.to_string(),
        cat: None,
        pid: PID_VESUVITE,
        tid,
        ts: None,
        dur: None,
        s: None,
        args: Some(json!({ "name": label })),
    }
}

pub fn export_perfetto(
    read: &ReadCapture,
    window: Option<&FrameWindow>,
) -> anyhow::Result<Vec<u8>> {
    let cap = &read.capture;
    let frames: Vec<&FrameSample> = match window {
        Some(w) => w.filter_frames(&cap.frames),
        None => cap.frames.iter().collect(),
    };
    let mems = filter_by_time_or_all(&cap.memory_snapshots, window, &cap.frames, |m| {
        m.timestamp_ns
    });
    let subs = filter_by_time_or_all(&cap.subsystem_snapshots, window, &cap.frames, |s| {
        s.timestamp_ns
    });

    let base_ns = compute_base_ns(&frames, &mems, &subs);

    let mut events = vec![
        meta_event("process_name", 0, "Vesuvite"),
        meta_event("thread_name", TID_FRAME, "Frame"),
        meta_event("thread_name", TID_PREP, "Prep Phases"),
        meta_event("thread_name", TID_SHADERS, "GPU Shaders"),
        meta_event("thread_name", TID_MEMORY, "Memory"),
        meta_event("thread_name", TID_SUBSYSTEMS, "Subsystems"),
    ];

    let mut synthetic_cursor_us = 0u64;
    let mut last_frame_end_us = 0u64;
    for f in &frames {
        let frame_dur = f.frame_us;
        let start_us = if f.timestamp_ns > 0 {
            let end_us = f.timestamp_ns.saturating_sub(base_ns) / 1000;
            end_us.saturating_sub(frame_dur).max(last_frame_end_us)
        } else {
            let s = synthetic_cursor_us.max(last_frame_end_us);
            synthetic_cursor_us = s.saturating_add(frame_dur.max(1));
            s
        };
        let frame_end = start_us.saturating_add(frame_dur);
        last_frame_end_us = frame_end;

        events.push(TraceEvent {
            ph: "X",
            name: format!("Frame #{}", f.frame_index),
            cat: Some("frame"),
            pid: PID_VESUVITE,
            tid: TID_FRAME,
            ts: Some(start_us),
            dur: Some(frame_dur),
            s: None,
            args: Some(json!({
                "frame_index": f.frame_index,
                "draws": f.draws,
                "dispatches": f.dispatches,
                "desc_writes": f.desc_writes,
                "exec_calls": f.exec_calls,
                "in_flight": f.in_flight,
            })),
        });

        let mut stage_cursor = start_us;
        let prep_start = stage_cursor;
        let mut prep_end = prep_start;
        for (stage_name, stage_us) in [
            ("prep", f.prep_us),
            ("submit", f.submit_us),
            ("sync", f.sync_us),
            ("reap", f.reap_us),
            ("present_wait", f.present_wait_us),
        ] {
            if stage_us > 0 {
                let dur = if frame_dur > 0 {
                    stage_us.min(frame_end.saturating_sub(stage_cursor))
                } else {
                    stage_us
                };
                if dur > 0 {
                    events.push(TraceEvent {
                        ph: "X",
                        name: stage_name.to_string(),
                        cat: Some("frame.stage"),
                        pid: PID_VESUVITE,
                        tid: TID_FRAME,
                        ts: Some(stage_cursor),
                        dur: Some(dur),
                        s: None,
                        args: None,
                    });
                    stage_cursor = stage_cursor.saturating_add(dur);
                    if stage_name == "prep" {
                        prep_end = stage_cursor;
                    }
                }
            }
        }

        if let Some(phases) = &f.prep_phases {
            let arr = phases.to_array();
            let prep_limit = if prep_end > prep_start {
                prep_end
            } else if frame_dur > 0 {
                frame_end
            } else {
                u64::MAX
            };
            let mut phase_cursor = prep_start;
            for (idx, &phase_us) in arr.iter().enumerate() {
                if phase_us > 0 {
                    let dur = phase_us.min(prep_limit.saturating_sub(phase_cursor));
                    if dur > 0 {
                        events.push(TraceEvent {
                            ph: "X",
                            name: PREP_PHASE_NAMES[idx].to_string(),
                            cat: Some("prep"),
                            pid: PID_VESUVITE,
                            tid: TID_PREP,
                            ts: Some(phase_cursor),
                            dur: Some(dur),
                            s: None,
                            args: Some(json!({ "frame_index": f.frame_index })),
                        });
                        phase_cursor = phase_cursor.saturating_add(dur);
                    }
                }
            }
        }
    }

    for block in cap
        .shader_timings
        .iter()
        .filter(|b| window.is_none_or(|w| w.matches_shader_block(b, &cap.frames)))
    {
        let mut cursor_us = if block.timestamp_ns > 0 {
            block.timestamp_ns.saturating_sub(base_ns) / 1000
        } else {
            0
        };
        let mut entries: Vec<&_> = block.entries.iter().collect();
        entries.sort_by_key(|a| std::cmp::Reverse(a.gpu_us_total));
        for entry in entries.into_iter().take(20) {
            if entry.gpu_us_total == 0 {
                continue;
            }
            let shader_name = read
                .strings
                .resolve(entry.shader_name_id)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("<unknown:#{}>", entry.shader_name_id));
            events.push(TraceEvent {
                ph: "X",
                name: shader_name,
                cat: Some("gpu.shader"),
                pid: PID_VESUVITE,
                tid: TID_SHADERS,
                ts: Some(cursor_us),
                dur: Some(entry.gpu_us_total),
                s: None,
                args: Some(json!({
                    "window_id": block.window_id,
                    "frame_start": block.frame_start,
                    "frame_end": block.frame_end,
                    "invocations": entry.invocations,
                    "longest_us": entry.longest_us,
                })),
            });
            cursor_us = cursor_us.saturating_add(entry.gpu_us_total);
        }
    }

    for m in &mems {
        let ts = m.timestamp_ns.saturating_sub(base_ns) / 1000;
        let placed_mb = m.placed.as_ref().map_or(0, |p| p.mb);
        events.push(TraceEvent {
            ph: "C",
            name: "Memory".to_string(),
            cat: Some("memory"),
            pid: PID_VESUVITE,
            tid: TID_MEMORY,
            ts: Some(ts),
            dur: None,
            s: None,
            args: Some(json!({
                "vram_mb": m.vram_mb,
                "rss_mb": m.rss_mb,
                "slab_used_mb": m.slab_used_mb,
                "placed_mb": placed_mb,
            })),
        });
    }

    for s in &subs {
        let ts = s.timestamp_ns.saturating_sub(base_ns) / 1000;
        let set0_holds = s.vk_set0_upload.as_ref().map_or(0, |u| u.holds);
        let upload_grows = s.vk_set0_upload.as_ref().map_or(0, |u| u.upload_grows);
        let lto_swapped = s.lto.as_ref().map_or(0, |l| l.swapped);
        events.push(TraceEvent {
            ph: "C",
            name: "Subsystems".to_string(),
            cat: Some("subsystems"),
            pid: PID_VESUVITE,
            tid: TID_SUBSYSTEMS,
            ts: Some(ts),
            dur: None,
            s: None,
            args: Some(json!({
                "set0_holds": set0_holds,
                "upload_grows": upload_grows,
                "lto_swapped": lto_swapped,
            })),
        });
    }

    for sf in cap
        .slow_frames
        .iter()
        .filter(|sf| window.is_none_or(|w| w.matches_slow_frame(sf, &cap.frames)))
    {
        let ts = sf.timestamp_ns.saturating_sub(base_ns) / 1000;
        let reason = read
            .strings
            .resolve_or(sf.trigger_reason_id, "unknown")
            .to_string();
        events.push(TraceEvent {
            ph: "i",
            name: format!("SlowFrame #{} ({reason})", sf.frame_index),
            cat: Some("slow_frame"),
            pid: PID_VESUVITE,
            tid: TID_FRAME,
            ts: Some(ts),
            dur: None,
            s: Some("p"),
            args: Some(json!({
                "frame_index": sf.frame_index,
                "frame_us": sf.frame_us,
                "threshold_us": sf.threshold_us,
                "trigger_reason": reason,
                "trigger_prep_us": sf.trigger_prep_us,
                "trigger_sync_us": sf.trigger_sync_us,
                "trigger_present_wait_us": sf.trigger_present_wait_us,
                "trigger_desc_writes": sf.trigger_desc_writes,
            })),
        });
    }

    let trace = TraceFile {
        trace_events: events,
        display_time_unit: "ms",
    };
    Ok(serde_json::to_vec_pretty(&trace)?)
}

pub fn export_perfetto_to_file(
    read: &ReadCapture,
    window: Option<&FrameWindow>,
    out: &Path,
) -> anyhow::Result<()> {
    let bytes = export_perfetto(read, window)?;
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(out, bytes)?;
    Ok(())
}

fn compute_base_ns(
    frames: &[&FrameSample],
    mems: &[&vesuvite_perf_format::v1::MemorySnapshot],
    subs: &[&vesuvite_perf_format::v1::SubsystemSnapshot],
) -> u64 {
    let mut min_ns = u64::MAX;
    for f in frames {
        if f.timestamp_ns > 0 {
            min_ns = min_ns.min(f.timestamp_ns);
        }
    }
    for m in mems {
        if m.timestamp_ns > 0 {
            min_ns = min_ns.min(m.timestamp_ns);
        }
    }
    for s in subs {
        if s.timestamp_ns > 0 {
            min_ns = min_ns.min(s.timestamp_ns);
        }
    }
    if min_ns == u64::MAX { 0 } else { min_ns }
}
