use std::fmt::Write;

use anyhow::bail;
use clap::ValueEnum;
use serde::Serialize;
use vesuvite_perf_format::v1::{FrameSample, MemorySnapshot, SubsystemSnapshot};
use vesuvite_perf_format::{PREP_PHASE_NAMES, ReadCapture};

use crate::stats::{DistStats, us_to_ms};
use crate::window::{FrameWindow, filter_by_time_or_all};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum QueryFormat {
    Table,
    Csv,
    Json,
}

#[derive(Debug, Clone, Serialize)]
pub struct MetricRow {
    pub metric: String,
    pub count: usize,
    pub min: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
    pub mean: f64,
    pub last: f64,
}

pub fn query_metrics(
    read: &ReadCapture,
    metrics: &[String],
    window: Option<&FrameWindow>,
) -> anyhow::Result<Vec<MetricRow>> {
    if metrics.is_empty() {
        bail!("at least one --metric must be specified");
    }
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

    let mut rows = Vec::with_capacity(metrics.len());
    for raw in metrics {
        let name = raw.trim();
        let samples = extract_metric(name, &frames, &mems, &subs)?;
        let st = DistStats::from_samples(&samples);
        rows.push(MetricRow {
            metric: name.to_string(),
            count: st.count,
            min: st.min,
            p50: st.p50,
            p95: st.p95,
            p99: st.p99,
            max: st.max,
            mean: st.mean,
            last: st.last,
        });
    }
    Ok(rows)
}

fn extract_metric(
    name: &str,
    frames: &[&FrameSample],
    mems: &[&MemorySnapshot],
    subs: &[&SubsystemSnapshot],
) -> anyhow::Result<Vec<f64>> {
    if let Some(phase_name) = name.strip_prefix("prep.") {
        let Some(idx) = PREP_PHASE_NAMES.iter().position(|&p| p == phase_name) else {
            bail!(
                "unknown prep phase '{name}'; valid prep.<phase> names: {}",
                PREP_PHASE_NAMES.join(", ")
            );
        };
        return Ok(frames
            .iter()
            .map(|f| {
                let arr = f
                    .prep_phases
                    .as_ref()
                    .map(|p| p.to_array())
                    .unwrap_or([0; 14]);
                us_to_ms(arr[idx])
            })
            .collect());
    }

    if let Some(pool) = name.strip_prefix("vkmem.") {
        return extract_vkmem_pool(name, pool, mems);
    }

    match name {
        "frame_ms" => Ok(frames.iter().map(|f| us_to_ms(f.frame_us)).collect()),
        "fps" => Ok(frames
            .iter()
            .map(|f| {
                if f.frame_us > 0 {
                    1_000_000.0 / f.frame_us as f64
                } else {
                    0.0
                }
            })
            .collect()),
        "prep_ms" => Ok(frames.iter().map(|f| us_to_ms(f.prep_us)).collect()),
        "submit_ms" => Ok(frames.iter().map(|f| us_to_ms(f.submit_us)).collect()),
        "sync_ms" => Ok(frames.iter().map(|f| us_to_ms(f.sync_us)).collect()),
        "reap_ms" => Ok(frames.iter().map(|f| us_to_ms(f.reap_us)).collect()),
        "present_wait_ms" => Ok(frames.iter().map(|f| us_to_ms(f.present_wait_us)).collect()),
        "in_flight" => Ok(frames.iter().map(|f| f.in_flight as f64).collect()),
        "exec_calls" => Ok(frames.iter().map(|f| f.exec_calls as f64).collect()),
        "desc_writes" => Ok(frames.iter().map(|f| f.desc_writes as f64).collect()),
        "draws" => Ok(frames.iter().map(|f| f.draws as f64).collect()),
        "dispatches" => Ok(frames.iter().map(|f| f.dispatches as f64).collect()),

        "vram_mb" => Ok(mems.iter().map(|m| m.vram_mb as f64).collect()),
        "vram_budget_mb" => Ok(mems.iter().map(|m| m.vram_budget_mb as f64).collect()),
        "rss_mb" => Ok(mems.iter().map(|m| m.rss_mb as f64).collect()),
        "pss_mb" => Ok(mems.iter().map(|m| m.pss_mb as f64).collect()),
        "anon_mb" => Ok(mems.iter().map(|m| m.anon_mb as f64).collect()),
        "anon_huge_mb" => Ok(mems.iter().map(|m| m.anon_huge_mb as f64).collect()),
        "title_va_mb" => Ok(mems.iter().map(|m| m.title_va_mb as f64).collect()),
        "non_local_mb" => Ok(mems.iter().map(|m| m.non_local_mb as f64).collect()),
        "slabs" => Ok(mems.iter().map(|m| m.slabs as f64).collect()),
        "slab_used_mb" => Ok(mems.iter().map(|m| m.slab_used_mb as f64).collect()),
        "slab_spare_mb" => Ok(mems.iter().map(|m| m.slab_spare_mb as f64).collect()),
        "slab_spare_count" => Ok(mems.iter().map(|m| m.slab_spare_count as f64).collect()),

        "placed.count" => Ok(mems
            .iter()
            .map(|m| m.placed.as_ref().map_or(0, |p| p.count) as f64)
            .collect()),
        "placed.mb" => Ok(mems
            .iter()
            .map(|m| m.placed.as_ref().map_or(0, |p| p.mb) as f64)
            .collect()),
        "placed.made" => Ok(mems
            .iter()
            .map(|m| m.placed.as_ref().map_or(0, |p| p.made) as f64)
            .collect()),
        "placed.placed" => Ok(mems
            .iter()
            .map(|m| m.placed.as_ref().map_or(0, |p| p.placed) as f64)
            .collect()),
        "placed.taken_out" => Ok(mems
            .iter()
            .map(|m| m.placed.as_ref().map_or(0, |p| p.taken_out) as f64)
            .collect()),
        "placed.alive_count" => Ok(mems
            .iter()
            .map(|m| m.placed.as_ref().map_or(0, |p| p.alive_count) as f64)
            .collect()),
        "placed.alive_mb" => Ok(mems
            .iter()
            .map(|m| m.placed.as_ref().map_or(0, |p| p.alive_mb) as f64)
            .collect()),

        "set0.holds" => Ok(subs
            .iter()
            .map(|s| s.vk_set0_upload.as_ref().map_or(0, |u| u.holds) as f64)
            .collect()),
        "set0.wait_max_us" => Ok(subs
            .iter()
            .map(|s| s.vk_set0_upload.as_ref().map_or(0, |u| u.wait_ns_max) as f64 / 1000.0)
            .collect()),
        "set0.held_max_us" => Ok(subs
            .iter()
            .map(|s| s.vk_set0_upload.as_ref().map_or(0, |u| u.held_ns_max) as f64 / 1000.0)
            .collect()),
        "set0.staged_batches" => Ok(subs
            .iter()
            .map(|s| s.vk_set0_upload.as_ref().map_or(0, |u| u.staged_batches) as f64)
            .collect()),
        "set0.staged_bytes" => Ok(subs
            .iter()
            .map(|s| s.vk_set0_upload.as_ref().map_or(0, |u| u.staged_bytes) as f64)
            .collect()),
        "set0.upload_grows" => Ok(subs
            .iter()
            .map(|s| s.vk_set0_upload.as_ref().map_or(0, |u| u.upload_grows) as f64)
            .collect()),

        "lto.queued" => Ok(subs
            .iter()
            .map(|s| s.lto.as_ref().map_or(0, |l| l.queued) as f64)
            .collect()),
        "lto.swapped" => Ok(subs
            .iter()
            .map(|s| s.lto.as_ref().map_or(0, |l| l.swapped) as f64)
            .collect()),
        "lto.failed" => Ok(subs
            .iter()
            .map(|s| s.lto.as_ref().map_or(0, |l| l.failed) as f64)
            .collect()),
        "lto.dropped_full" => Ok(subs
            .iter()
            .map(|s| s.lto.as_ref().map_or(0, |l| l.dropped_full) as f64)
            .collect()),
        "lto.link_ms" => Ok(subs
            .iter()
            .map(|s| s.lto.as_ref().map_or(0, |l| l.link_ms) as f64)
            .collect()),

        "transfers.small_sends_count" => Ok(subs
            .iter()
            .map(|s| s.transfers.as_ref().map_or(0, |t| t.small_sends_count) as f64)
            .collect()),
        "transfers.small_sends_bytes" => Ok(subs
            .iter()
            .map(|s| s.transfers.as_ref().map_or(0, |t| t.small_sends_bytes) as f64)
            .collect()),
        "transfers.readbacks_count" => Ok(subs
            .iter()
            .map(|s| s.transfers.as_ref().map_or(0, |t| t.readbacks_count) as f64)
            .collect()),
        "transfers.readbacks_bytes" => Ok(subs
            .iter()
            .map(|s| s.transfers.as_ref().map_or(0, |t| t.readbacks_bytes) as f64)
            .collect()),

        _ => bail!(
            "unknown metric '{name}'. Valid metrics: frame_ms, fps, prep_ms, submit_ms, sync_ms, reap_ms, present_wait_ms, in_flight, exec_calls, desc_writes, draws, dispatches, prep.<phase>, vram_mb, vram_budget_mb, rss_mb, pss_mb, anon_mb, anon_huge_mb, title_va_mb, slabs, slab_used_mb, slab_spare_mb, placed.<count|mb|made|placed|taken_out>, vkmem.<pool>, set0.<holds|wait_max_us|held_max_us|staged_batches|staged_bytes|upload_grows>, lto.<queued|swapped|failed|dropped_full|link_ms>, transfers.<small_sends_count|small_sends_bytes|readbacks_count|readbacks_bytes>"
        ),
    }
}

fn extract_vkmem_pool(
    full_name: &str,
    pool: &str,
    mems: &[&MemorySnapshot],
) -> anyhow::Result<Vec<f64>> {
    let key = pool.to_ascii_lowercase().replace('_', "");
    let extractor: fn(&vesuvite_perf_format::v1::VkMemPools) -> u64 = match key.as_str() {
        "streamed" => |v| v.streamed_mb,
        "textures" => |v| v.textures_mb,
        "copies" => |v| v.copies_mb,
        "fedheap" => |v| v.fed_heap_mb,
        "raytracing" => |v| v.ray_tracing_mb,
        "bind" => |v| v.bind_mb,
        "upload" => |v| v.upload_mb,
        "readback" => |v| v.read_back_mb,
        "aliaspool" => |v| v.alias_pool_mb,
        "other" => |v| v.other_mb,
        _ => bail!(
            "unknown vkmem pool '{full_name}'; valid pools: Streamed, Textures, Copies, FedHeap, RayTracing, Bind, Upload, ReadBack, AliasPool, Other"
        ),
    };
    Ok(mems
        .iter()
        .map(|m| m.vkmem.as_ref().map_or(0, extractor) as f64)
        .collect())
}

pub fn format_query(rows: &[MetricRow], format: QueryFormat) -> anyhow::Result<String> {
    match format {
        QueryFormat::Json => Ok(serde_json::to_string_pretty(rows)?),
        QueryFormat::Csv => {
            let mut out = String::from("metric,count,min,p50,p95,p99,max,mean,last\n");
            for r in rows {
                let _ = writeln!(
                    out,
                    "{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
                    r.metric, r.count, r.min, r.p50, r.p95, r.p99, r.max, r.mean, r.last
                );
            }
            Ok(out)
        }
        QueryFormat::Table => {
            let name_w = rows
                .iter()
                .map(|r| r.metric.len())
                .max()
                .unwrap_or(6)
                .max(6);
            let mut out = String::new();
            let _ = writeln!(
                out,
                "{:<name_w$}  {:>6}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}",
                "Metric", "Count", "Min", "p50", "p95", "p99", "Max", "Mean", "Last"
            );
            let _ = writeln!(
                out,
                "{:-<name_w$}  {:-<6}  {:-<10}  {:-<10}  {:-<10}  {:-<10}  {:-<10}  {:-<10}  {:-<10}",
                "", "", "", "", "", "", "", "", ""
            );
            for r in rows {
                let _ = writeln!(
                    out,
                    "{:<name_w$}  {:>6}  {:>10.3}  {:>10.3}  {:>10.3}  {:>10.3}  {:>10.3}  {:>10.3}  {:>10.3}",
                    r.metric, r.count, r.min, r.p50, r.p95, r.p99, r.max, r.mean, r.last
                );
            }
            Ok(out)
        }
    }
}
