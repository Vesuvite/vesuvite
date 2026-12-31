use std::fmt::Write;

use serde::Serialize;
use vesuvite_perf_format::v1::{
    FramePhase, FrameSample, MemorySnapshot, SubsystemSnapshot,
};
use vesuvite_perf_format::{PREP_PHASE_NAMES, ReadCapture};

use crate::stats::{DistStats, fmt_u64_commas, low_fps_from_frame_us, us_to_ms};
use crate::inputs::InputSummary;
use crate::shaders::{TopShadersReport, rank_shaders};
use crate::top_cpu::{CpuLimits, TopCpuReport, rank_cpu};
use crate::window::{FrameWindow, filter_by_time_or_all, last_before_window};
use crate::window3d::RankScope;

pub use crate::header::{HeaderSummary, merge_headers};

const GPU_SHADERS: usize = 5;
const CPU_LIMITS: CpuLimits = CpuLimits {
    functions: 10,
    threads: 3,
    functions_per_thread: 0,
};

#[derive(Debug, Clone, Default, Serialize)]
pub struct PrepPhaseStat {
    pub name: String,
    pub mean_ms: f64,
    pub p50_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct FrameGroupStats {
    pub label: String,
    pub frame_count: usize,
    pub frame_start: u64,
    pub frame_end: u64,
    pub fps: f64,
    pub frame_ms_p50: f64,
    pub frame_ms_p95: f64,
    pub frame_ms_p99: f64,
    pub frame_ms_max: f64,
    pub low_1pct_fps: f64,
    pub low_0_1pct_fps: f64,
    pub prep_ms_p50: f64,
    pub prep_ms_p95: f64,
    pub prep_ms_mean: f64,
    pub prep_phases: Vec<PrepPhaseStat>,
    pub submit_ms_p50: f64,
    pub submit_ms_p95: f64,
    pub sync_ms_p50: f64,
    pub sync_ms_p95: f64,
    pub reap_ms_p50: f64,
    pub reap_ms_p95: f64,
    pub present_wait_ms_p50: f64,
    pub present_wait_ms_p95: f64,
    pub mean_draws: f64,
    pub mean_dispatches: f64,
    pub mean_desc_writes: f64,
    pub mean_exec_calls: f64,
    pub mean_in_flight: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct VkMemSummary {
    pub streamed_mb: u64,
    pub textures_mb: u64,
    pub copies_mb: u64,
    pub fed_heap_mb: u64,
    pub ray_tracing_mb: u64,
    pub bind_mb: u64,
    pub upload_mb: u64,
    pub read_back_mb: u64,
    pub alias_pool_mb: u64,
    pub other_mb: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct PlacedSummary {
    pub count: u64,
    pub mb: u64,
    pub made: u64,
    pub placed: u64,
    pub taken_out: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct MemorySummary {
    pub sample_count: usize,
    pub vram_peak_mb: u64,
    pub vram_median_mb: f64,
    pub vram_budget_mb: u64,
    pub rss_peak_mb: u64,
    pub rss_median_mb: f64,
    pub pss_peak_mb: u64,
    pub pss_median_mb: f64,
    pub anon_peak_mb: u64,
    pub anon_median_mb: f64,
    pub anon_huge_peak_mb: u64,
    pub anon_huge_median_mb: f64,
    pub title_va_peak_mb: u64,
    pub title_va_median_mb: f64,
    pub vkmem: VkMemSummary,
    pub slabs: u64,
    pub slab_used_mb: u64,
    pub slab_spare_mb: u64,
    pub placed: PlacedSummary,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Set0Summary {
    pub holds: u64,
    pub wait_ns_max: u64,
    pub held_ns_max: u64,
    pub staged_batches: u64,
    pub staged_bytes: u64,
    pub upload_grows: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct LtoSummary {
    pub queued: u64,
    pub swapped: u64,
    pub failed: u64,
    pub dropped_full: u64,
    pub link_ms: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct BarrierSiteSummary {
    pub site: String,
    pub calls: u64,
    pub ended_pass: u64,
    pub back_to_back: u64,
    pub img: u64,
    pub buf: u64,
    pub mem: u64,
    pub lay: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct TransferSummary {
    pub small_sends_count: u64,
    pub small_sends_bytes: u64,
    pub readbacks_count: u64,
    pub readbacks_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SubsystemSummary {
    pub sample_count: usize,
    pub vk_set0_upload: Set0Summary,
    pub lto: LtoSummary,
    pub top_barrier_sites: Vec<BarrierSiteSummary>,
    pub transfers: TransferSummary,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SlowFrameSummary {
    pub frame_index: u64,
    pub frame_ms: f64,
    pub threshold_ms: f64,
    pub trigger_reason: String,
    pub trigger_prep_ms: f64,
    pub trigger_sync_ms: f64,
    pub trigger_present_wait_ms: f64,
    pub trigger_desc_writes: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SummaryReport {
    pub header: HeaderSummary,
    /// Null for a capture without the threads' counters.
    pub crowding: Option<crate::CpuCrowding>,
    /// Null for a capture that names nothing of the card's state.
    pub card_state: Option<crate::CardState>,
    pub whole_3d: FrameGroupStats,
    pub steady_tail: FrameGroupStats,
    pub memory: MemorySummary,
    pub subsystems: SubsystemSummary,
    pub slow_frames: Vec<SlowFrameSummary>,
    /// Null unless the capture has shader timings in the window.
    pub gpu: Option<TopShadersReport>,
    /// Null unless the capture has CPU samples in the window.
    pub cpu: Option<TopCpuReport>,
    /// Null unless the capture was asked to record pipeline inputs.
    pub inputs: Option<InputSummary>,
}

pub fn summarize(read: &ReadCapture, window: Option<&FrameWindow>) -> SummaryReport {
    let cap = &read.capture;
    let header = HeaderSummary::new(read);

    let three_d_frames: Vec<&FrameSample> = {
        let f3d: Vec<&FrameSample> = cap
            .frames
            .iter()
            .filter(|f| f.phase() == FramePhase::FramePhase3d)
            .collect();
        if f3d.is_empty() {
            cap.frames.iter().collect()
        } else {
            f3d
        }
    };

    let whole_3d = compute_frame_group("Whole-3D", &three_d_frames);

    let steady_tail = if let Some(w) = window {
        let windowed = w.filter_frames(&cap.frames);
        compute_frame_group(&format!("Window ({w})"), &windowed)
    } else {
        let tail_len = ((three_d_frames.len() as f64) * 0.25).ceil() as usize;
        let tail_len = tail_len.max(usize::from(!three_d_frames.is_empty()));
        let start = three_d_frames.len().saturating_sub(tail_len);
        compute_frame_group("Steady-Tail (last 25%)", &three_d_frames[start..])
    };

    let mem_snaps = filter_by_time_or_all(&cap.memory_snapshots, window, &cap.frames, |m| {
        m.timestamp_ns
    });
    let memory = compute_memory_summary(&mem_snaps);

    let sub_snaps = filter_by_time_or_all(&cap.subsystem_snapshots, window, &cap.frames, |s| {
        s.timestamp_ns
    });
    let sub_baseline = last_before_window(&cap.subsystem_snapshots, window, &cap.frames, |s| {
        s.timestamp_ns
    });
    let subsystems = compute_subsystem_summary(&sub_snaps, sub_baseline, read);

    let mut slow_candidates: Vec<&_> = cap
        .slow_frames
        .iter()
        .filter(|sf| window.is_none_or(|w| w.matches_slow_frame(sf, &cap.frames)))
        .collect();
    slow_candidates.sort_by(|a, b| {
        b.frame_us
            .cmp(&a.frame_us)
            .then_with(|| a.frame_index.cmp(&b.frame_index))
    });
    let slow_frames: Vec<SlowFrameSummary> = slow_candidates
        .into_iter()
        .take(5)
        .map(|sf| SlowFrameSummary {
            frame_index: sf.frame_index,
            frame_ms: us_to_ms(sf.frame_us),
            threshold_ms: us_to_ms(sf.threshold_us),
            trigger_reason: read
                .strings
                .resolve_or(sf.trigger_reason_id, "unknown")
                .to_string(),
            trigger_prep_ms: us_to_ms(sf.trigger_prep_us),
            trigger_sync_ms: us_to_ms(sf.trigger_sync_us),
            trigger_present_wait_ms: us_to_ms(sf.trigger_present_wait_us),
            trigger_desc_writes: sf.trigger_desc_writes,
        })
        .collect();

    let gpu = rank_shaders(read, GPU_SHADERS, window, RankScope::ThreeD);
    let cpu = rank_cpu(read, window, RankScope::ThreeD, CPU_LIMITS);

    SummaryReport {
        header,
        crowding: crate::cpu_crowding(read),
        card_state: crate::card_state(read),
        inputs: InputSummary::new(read),
        whole_3d,
        steady_tail,
        memory,
        subsystems,
        slow_frames,
        gpu: (!gpu.entries.is_empty()).then_some(gpu),
        cpu: (cpu.total_samples > 0).then_some(cpu),
    }
}

fn compute_frame_group(label: &str, frames: &[&FrameSample]) -> FrameGroupStats {
    if frames.is_empty() {
        return FrameGroupStats {
            label: label.to_string(),
            prep_phases: PREP_PHASE_NAMES
                .iter()
                .map(|&name| PrepPhaseStat {
                    name: name.to_string(),
                    mean_ms: 0.0,
                    p50_ms: 0.0,
                })
                .collect(),
            ..FrameGroupStats::default()
        };
    }

    let frame_start = frames.iter().map(|f| f.frame_index).min().unwrap_or(0);
    let frame_end = frames.iter().map(|f| f.frame_index).max().unwrap_or(0);
    let frame_us: Vec<u64> = frames.iter().map(|f| f.frame_us).collect();
    let frame_ms: Vec<f64> = frames.iter().map(|f| us_to_ms(f.frame_us)).collect();
    let frame_stats = DistStats::from_samples(&frame_ms);
    let mean_us = frame_us.iter().map(|&v| v as f64).sum::<f64>() / frame_us.len() as f64;
    let fps = if mean_us > 0.0 {
        1_000_000.0 / mean_us
    } else {
        0.0
    };

    let prep_ms: Vec<f64> = frames.iter().map(|f| us_to_ms(f.prep_us)).collect();
    let prep_stats = DistStats::from_samples(&prep_ms);
    let submit_stats = DistStats::from_samples(
        &frames
            .iter()
            .map(|f| us_to_ms(f.submit_us))
            .collect::<Vec<_>>(),
    );
    let sync_stats = DistStats::from_samples(
        &frames
            .iter()
            .map(|f| us_to_ms(f.sync_us))
            .collect::<Vec<_>>(),
    );
    let reap_stats = DistStats::from_samples(
        &frames
            .iter()
            .map(|f| us_to_ms(f.reap_us))
            .collect::<Vec<_>>(),
    );
    let present_stats = DistStats::from_samples(
        &frames
            .iter()
            .map(|f| us_to_ms(f.present_wait_us))
            .collect::<Vec<_>>(),
    );

    let mut phase_samples: [Vec<f64>; 14] = std::array::from_fn(|_| Vec::with_capacity(frames.len()));
    for f in frames {
        let arr = f
            .prep_phases
            .as_ref()
            .map(|p| p.to_array())
            .unwrap_or([0; 14]);
        for i in 0..14 {
            phase_samples[i].push(us_to_ms(arr[i]));
        }
    }
    let prep_phases: Vec<PrepPhaseStat> = PREP_PHASE_NAMES
        .iter()
        .enumerate()
        .map(|(i, &name)| {
            let st = DistStats::from_samples(&phase_samples[i]);
            PrepPhaseStat {
                name: name.to_string(),
                mean_ms: st.mean,
                p50_ms: st.p50,
            }
        })
        .collect();

    let n = frames.len() as f64;
    FrameGroupStats {
        label: label.to_string(),
        frame_count: frames.len(),
        frame_start,
        frame_end,
        fps,
        frame_ms_p50: frame_stats.p50,
        frame_ms_p95: frame_stats.p95,
        frame_ms_p99: frame_stats.p99,
        frame_ms_max: frame_stats.max,
        low_1pct_fps: low_fps_from_frame_us(&frame_us, 0.01),
        low_0_1pct_fps: low_fps_from_frame_us(&frame_us, 0.001),
        prep_ms_p50: prep_stats.p50,
        prep_ms_p95: prep_stats.p95,
        prep_ms_mean: prep_stats.mean,
        prep_phases,
        submit_ms_p50: submit_stats.p50,
        submit_ms_p95: submit_stats.p95,
        sync_ms_p50: sync_stats.p50,
        sync_ms_p95: sync_stats.p95,
        reap_ms_p50: reap_stats.p50,
        reap_ms_p95: reap_stats.p95,
        present_wait_ms_p50: present_stats.p50,
        present_wait_ms_p95: present_stats.p95,
        mean_draws: frames.iter().map(|f| f.draws as f64).sum::<f64>() / n,
        mean_dispatches: frames.iter().map(|f| f.dispatches as f64).sum::<f64>() / n,
        mean_desc_writes: frames.iter().map(|f| f.desc_writes as f64).sum::<f64>() / n,
        mean_exec_calls: frames.iter().map(|f| f.exec_calls as f64).sum::<f64>() / n,
        mean_in_flight: frames.iter().map(|f| f.in_flight as f64).sum::<f64>() / n,
    }
}

fn compute_memory_summary(snaps: &[&MemorySnapshot]) -> MemorySummary {
    if snaps.is_empty() {
        return MemorySummary::default();
    }
    let vram = DistStats::from_samples(&snaps.iter().map(|m| m.vram_mb as f64).collect::<Vec<_>>());
    let rss = DistStats::from_samples(&snaps.iter().map(|m| m.rss_mb as f64).collect::<Vec<_>>());
    let pss = DistStats::from_samples(&snaps.iter().map(|m| m.pss_mb as f64).collect::<Vec<_>>());
    let anon = DistStats::from_samples(&snaps.iter().map(|m| m.anon_mb as f64).collect::<Vec<_>>());
    let anon_huge = DistStats::from_samples(
        &snaps
            .iter()
            .map(|m| m.anon_huge_mb as f64)
            .collect::<Vec<_>>(),
    );
    let title_va = DistStats::from_samples(
        &snaps
            .iter()
            .map(|m| m.title_va_mb as f64)
            .collect::<Vec<_>>(),
    );

    let last = snaps[snaps.len() - 1];
    let vkmem = last
        .vkmem
        .as_ref()
        .map(|v| VkMemSummary {
            streamed_mb: v.streamed_mb,
            textures_mb: v.textures_mb,
            copies_mb: v.copies_mb,
            fed_heap_mb: v.fed_heap_mb,
            ray_tracing_mb: v.ray_tracing_mb,
            bind_mb: v.bind_mb,
            upload_mb: v.upload_mb,
            read_back_mb: v.read_back_mb,
            alias_pool_mb: v.alias_pool_mb,
            other_mb: v.other_mb,
        })
        .unwrap_or_default();
    let placed = last
        .placed
        .as_ref()
        .map(|p| PlacedSummary {
            count: p.count,
            mb: p.mb,
            made: p.made,
            placed: p.placed,
            taken_out: p.taken_out,
        })
        .unwrap_or_default();

    MemorySummary {
        sample_count: snaps.len(),
        vram_peak_mb: vram.max.round() as u64,
        vram_median_mb: vram.p50,
        vram_budget_mb: snaps.iter().map(|m| m.vram_budget_mb).max().unwrap_or(0),
        rss_peak_mb: rss.max.round() as u64,
        rss_median_mb: rss.p50,
        pss_peak_mb: pss.max.round() as u64,
        pss_median_mb: pss.p50,
        anon_peak_mb: anon.max.round() as u64,
        anon_median_mb: anon.p50,
        anon_huge_peak_mb: anon_huge.max.round() as u64,
        anon_huge_median_mb: anon_huge.p50,
        title_va_peak_mb: title_va.max.round() as u64,
        title_va_median_mb: title_va.p50,
        vkmem,
        slabs: last.slabs,
        slab_used_mb: last.slab_used_mb,
        slab_spare_mb: last.slab_spare_mb,
        placed,
    }
}

fn compute_subsystem_summary(
    snaps: &[&SubsystemSnapshot],
    baseline: Option<&SubsystemSnapshot>,
    read: &ReadCapture,
) -> SubsystemSummary {
    let Some(last) = snaps.last() else {
        return SubsystemSummary::default();
    };
    let base_set0 = baseline.and_then(|b| b.vk_set0_upload.as_ref());
    let wait_ns_max = snaps
        .iter()
        .filter_map(|s| s.vk_set0_upload.as_ref().map(|u| u.wait_ns_max))
        .max()
        .unwrap_or(0);
    let held_ns_max = snaps
        .iter()
        .filter_map(|s| s.vk_set0_upload.as_ref().map(|u| u.held_ns_max))
        .max()
        .unwrap_or(0);
    let vk_set0_upload = last
        .vk_set0_upload
        .as_ref()
        .map(|s| Set0Summary {
            holds: s.holds.saturating_sub(base_set0.map_or(0, |b| b.holds)),
            wait_ns_max,
            held_ns_max,
            staged_batches: s
                .staged_batches
                .saturating_sub(base_set0.map_or(0, |b| b.staged_batches)),
            staged_bytes: s
                .staged_bytes
                .saturating_sub(base_set0.map_or(0, |b| b.staged_bytes)),
            upload_grows: s
                .upload_grows
                .saturating_sub(base_set0.map_or(0, |b| b.upload_grows)),
        })
        .unwrap_or_default();
    let base_lto = baseline.and_then(|b| b.lto.as_ref());
    let lto = last
        .lto
        .as_ref()
        .map(|l| LtoSummary {
            queued: l.queued.saturating_sub(base_lto.map_or(0, |b| b.queued)),
            swapped: l.swapped.saturating_sub(base_lto.map_or(0, |b| b.swapped)),
            failed: l.failed.saturating_sub(base_lto.map_or(0, |b| b.failed)),
            dropped_full: l
                .dropped_full
                .saturating_sub(base_lto.map_or(0, |b| b.dropped_full)),
            link_ms: l.link_ms.saturating_sub(base_lto.map_or(0, |b| b.link_ms)),
        })
        .unwrap_or_default();
    let base_tr = baseline.and_then(|b| b.transfers.as_ref());
    let transfers = last
        .transfers
        .as_ref()
        .map(|t| TransferSummary {
            small_sends_count: t
                .small_sends_count
                .saturating_sub(base_tr.map_or(0, |b| b.small_sends_count)),
            small_sends_bytes: t
                .small_sends_bytes
                .saturating_sub(base_tr.map_or(0, |b| b.small_sends_bytes)),
            readbacks_count: t
                .readbacks_count
                .saturating_sub(base_tr.map_or(0, |b| b.readbacks_count)),
            readbacks_bytes: t
                .readbacks_bytes
                .saturating_sub(base_tr.map_or(0, |b| b.readbacks_bytes)),
        })
        .unwrap_or_default();

    let mut base_sites = std::collections::HashMap::new();
    if let Some(base) = baseline {
        for b in &base.barrier_sites {
            base_sites.insert(b.site_name_id, b);
        }
    }
    let mut sites: Vec<BarrierSiteSummary> = last
        .barrier_sites
        .iter()
        .map(|b| {
            let prev = base_sites.get(&b.site_name_id).copied();
            BarrierSiteSummary {
                site: read
                    .strings
                    .resolve_or(b.site_name_id, "unknown")
                    .to_string(),
                calls: b.calls.saturating_sub(prev.map_or(0, |p| p.calls)),
                ended_pass: b
                    .ended_pass
                    .saturating_sub(prev.map_or(0, |p| p.ended_pass)),
                back_to_back: b
                    .back_to_back
                    .saturating_sub(prev.map_or(0, |p| p.back_to_back)),
                img: b.img.saturating_sub(prev.map_or(0, |p| p.img)),
                buf: b.buf.saturating_sub(prev.map_or(0, |p| p.buf)),
                mem: b.mem.saturating_sub(prev.map_or(0, |p| p.mem)),
                lay: b.lay.saturating_sub(prev.map_or(0, |p| p.lay)),
            }
        })
        .filter(|s| s.calls > 0)
        .collect();
    sites.sort_by(|a, b| b.calls.cmp(&a.calls).then_with(|| a.site.cmp(&b.site)));
    sites.truncate(10);

    SubsystemSummary {
        sample_count: snaps.len(),
        vk_set0_upload,
        lto,
        top_barrier_sites: sites,
        transfers,
    }
}

pub fn format_summary_text(report: &SummaryReport, window: Option<&FrameWindow>) -> String {
    let mut out = String::new();
    let h = &report.header;
    let status = match (h.finished, h.truncated) {
        (true, false) => "finished",
        (true, true) => "finished (truncated)",
        (false, true) => "truncated (no footer)",
        (false, false) => "incomplete (no footer)",
    };

    let _ = writeln!(out, "=== Vesuvite Capture Summary ===");
    let _ = writeln!(
        out,
        "Commit:       {}   Build: {}",
        non_empty(&h.git_commit),
        non_empty(&h.build_profile)
    );
    let _ = writeln!(
        out,
        "GPU:          {}   Driver: {}   Vulkan: {}",
        non_empty(&h.gpu_name),
        non_empty(&h.driver_version),
        non_empty(&h.vulkan_version)
    );
    let _ = writeln!(
        out,
        "Platform:     {}/{}   Display: {}",
        non_empty(&h.os),
        non_empty(&h.arch),
        non_empty(&h.display_mode)
    );
    let _ = writeln!(out, "Flags:        {}", h.flags_text());
    if let Some(warning) = h.forensics_warning() {
        let _ = writeln!(out, "WARNING:      {warning}");
    }
    let _ = writeln!(
        out,
        "Status:       {}   dropped_messages={}",
        status, h.dropped_messages
    );

    if let Some(card) = &report.card_state {
        let _ = writeln!(out, "Card state:   {}", card.line());
    }
    if let Some(crowding) = &report.crowding {
        let _ = writeln!(out, "CPU wait:     {}", crowding.line());
        if let Some(warning) = crowding.warning() {
            let _ = writeln!(out, "WARNING:      {warning}");
        }
    }

    format_frame_group(&mut out, &report.whole_3d);
    format_frame_group(&mut out, &report.steady_tail);
    if let Some(gpu) = &report.gpu {
        crate::shaders::write_summary_section(&mut out, gpu, window);
    }
    if let Some(cpu) = &report.cpu {
        crate::top_cpu_text::write_summary_section(&mut out, cpu, window);
    }
    if let Some(inputs) = &report.inputs {
        inputs.write(&mut out);
    }

    let m = &report.memory;
    let _ = writeln!(out, "\n--- Memory ({} snapshots) ---", m.sample_count);
    let _ = writeln!(
        out,
        "VRAM:         peak {} MiB  median {:.1} MiB  (budget {} MiB)",
        fmt_u64_commas(m.vram_peak_mb),
        m.vram_median_mb,
        fmt_u64_commas(m.vram_budget_mb)
    );
    let _ = writeln!(
        out,
        "RSS / PSS:    RSS peak {} MiB (med {:.1})   PSS peak {} MiB (med {:.1})",
        fmt_u64_commas(m.rss_peak_mb),
        m.rss_median_mb,
        fmt_u64_commas(m.pss_peak_mb),
        m.pss_median_mb
    );
    let _ = writeln!(
        out,
        "Anon / VA:    anon peak {} MiB (med {:.1})   anon_huge peak {} MiB (med {:.1})   title_va peak {} MiB (med {:.1})",
        fmt_u64_commas(m.anon_peak_mb),
        m.anon_median_mb,
        fmt_u64_commas(m.anon_huge_peak_mb),
        m.anon_huge_median_mb,
        fmt_u64_commas(m.title_va_peak_mb),
        m.title_va_median_mb
    );
    let v = &m.vkmem;
    let _ = writeln!(
        out,
        "vkmem pools:  Streamed={} Textures={} Copies={} FedHeap={} RayTracing={} Bind={} Upload={} ReadBack={} AliasPool={} MiB",
        v.streamed_mb,
        v.textures_mb,
        v.copies_mb,
        v.fed_heap_mb,
        v.ray_tracing_mb,
        v.bind_mb,
        v.upload_mb,
        v.read_back_mb,
        v.alias_pool_mb
    );
    let _ = writeln!(
        out,
        "Slabs:        {} slabs   used={} MiB   spare={} MiB",
        m.slabs, m.slab_used_mb, m.slab_spare_mb
    );
    let p = &m.placed;
    let _ = writeln!(
        out,
        "Placed ReBAR: count={}  mb={}  made={}  placed={}  taken_out={}",
        p.count, p.mb, p.made, p.placed, p.taken_out
    );

    let s = &report.subsystems;
    let _ = writeln!(out, "\n--- Subsystems ({} snapshots) ---", s.sample_count);
    let u = &s.vk_set0_upload;
    let _ = writeln!(
        out,
        "set0 upload:  holds={}  wait_max={:.2} us  held_max={:.2} us  staged_batches={}  staged_bytes={}  upload_grows={}",
        u.holds,
        u.wait_ns_max as f64 / 1000.0,
        u.held_ns_max as f64 / 1000.0,
        u.staged_batches,
        u.staged_bytes,
        u.upload_grows
    );
    let l = &s.lto;
    let _ = writeln!(
        out,
        "LTO:          queued={}  swapped={}  failed={}  dropped_full={}  link_ms={}",
        l.queued, l.swapped, l.failed, l.dropped_full, l.link_ms
    );
    let t = &s.transfers;
    let _ = writeln!(
        out,
        "Transfers:    small_sends={} ({:.2} MiB)   readbacks={} ({:.2} MiB)",
        t.small_sends_count,
        t.small_sends_bytes as f64 / (1024.0 * 1024.0),
        t.readbacks_count,
        t.readbacks_bytes as f64 / (1024.0 * 1024.0)
    );
    if !s.top_barrier_sites.is_empty() {
        let _ = writeln!(out, "Top Barrier Sites:");
        for b in &s.top_barrier_sites {
            let _ = writeln!(
                out,
                "  {:<28} calls={:<8} ended_pass={:<6} b2b={:<6} img={} buf={} mem={} lay={}",
                b.site, b.calls, b.ended_pass, b.back_to_back, b.img, b.buf, b.mem, b.lay
            );
        }
    }

    if !report.slow_frames.is_empty() {
        let _ = writeln!(out, "\n--- Top Slow Frames ---");
        for sf in &report.slow_frames {
            let _ = writeln!(
                out,
                "  frame #{:<6} {:.2} ms (thr {:.2} ms)  reason={:<18} prep={:.2} ms  sync={:.2} ms  present_wait={:.2} ms  desc_writes={}",
                sf.frame_index,
                sf.frame_ms,
                sf.threshold_ms,
                sf.trigger_reason,
                sf.trigger_prep_ms,
                sf.trigger_sync_ms,
                sf.trigger_present_wait_ms,
                sf.trigger_desc_writes
            );
        }
    }

    out
}

fn format_frame_group(out: &mut String, g: &FrameGroupStats) {
    let _ = writeln!(
        out,
        "\n--- {} ({} frames, #{}..#{}) ---",
        g.label, g.frame_count, g.frame_start, g.frame_end
    );
    let _ = writeln!(
        out,
        "FPS:          {:.2}   1% low: {:.2}   0.1% low: {:.2}",
        g.fps, g.low_1pct_fps, g.low_0_1pct_fps
    );
    let _ = writeln!(
        out,
        "frame_ms:     p50={:.2}  p95={:.2}  p99={:.2}  max={:.2}",
        g.frame_ms_p50, g.frame_ms_p95, g.frame_ms_p99, g.frame_ms_max
    );
    let _ = writeln!(
        out,
        "prep_ms:      p50={:.2}  p95={:.2}  mean={:.2}",
        g.prep_ms_p50, g.prep_ms_p95, g.prep_ms_mean
    );
    let _ = writeln!(
        out,
        "Stages (p50/p95 ms): submit={:.2}/{:.2}  sync={:.2}/{:.2}  reap={:.2}/{:.2}  present_wait={:.2}/{:.2}",
        g.submit_ms_p50,
        g.submit_ms_p95,
        g.sync_ms_p50,
        g.sync_ms_p95,
        g.reap_ms_p50,
        g.reap_ms_p95,
        g.present_wait_ms_p50,
        g.present_wait_ms_p95
    );
    let _ = writeln!(
        out,
        "Workloads (mean):    draws={:.1}  dispatches={:.1}  desc_writes={:.1}  exec_calls={:.1}  in_flight={:.2}",
        g.mean_draws,
        g.mean_dispatches,
        g.mean_desc_writes,
        g.mean_exec_calls,
        g.mean_in_flight
    );
    let _ = writeln!(out, "Prep phases (mean / p50 ms):");
    for chunk in g.prep_phases.chunks(2) {
        if chunk.len() == 2 {
            let _ = writeln!(
                out,
                "  {:<14} {:>6.3} / {:>6.3} ms     {:<14} {:>6.3} / {:>6.3} ms",
                chunk[0].name,
                chunk[0].mean_ms,
                chunk[0].p50_ms,
                chunk[1].name,
                chunk[1].mean_ms,
                chunk[1].p50_ms
            );
        } else {
            let _ = writeln!(
                out,
                "  {:<14} {:>6.3} / {:>6.3} ms",
                chunk[0].name, chunk[0].mean_ms, chunk[0].p50_ms
            );
        }
    }
}

fn non_empty(s: &str) -> &str {
    if s.is_empty() { "—" } else { s }
}
