#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::checkpoint::{CheckpointStore, PipelineRecord, VerdictKind};
use super::manifest::{PipelineKind, PlaytestEntry, PlaytestManifest, hex16};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerdictCounts {
    pub total: usize,
    pub exact: usize,
    pub order_only: usize,
    pub inert: usize,
    pub vendor_fp_tolerated: usize,
    pub divergent: usize,
    pub unstable: usize,
    pub loop_cap: usize,
    pub failed: usize,
    pub gpu_hang: usize,
    pub unadmitted: usize,
    pub missing: usize,
}

impl VerdictCounts {
    pub fn record_verdict(&mut self, verdict: Option<VerdictKind>) {
        self.total += 1;
        match verdict {
            Some(VerdictKind::Exact) => self.exact += 1,
            Some(VerdictKind::OrderOnly) => self.order_only += 1,
            Some(VerdictKind::Inert) => self.inert += 1,
            Some(VerdictKind::VendorFpTolerated) => self.vendor_fp_tolerated += 1,
            Some(VerdictKind::Divergent) => self.divergent += 1,
            Some(VerdictKind::Unstable) => self.unstable += 1,
            Some(VerdictKind::LoopCap) => self.loop_cap += 1,
            Some(VerdictKind::Failed) => self.failed += 1,
            Some(VerdictKind::GpuHang) => self.gpu_hang += 1,
            Some(VerdictKind::Unadmitted) => self.unadmitted += 1,
            None => self.missing += 1,
        }
    }

    pub fn add_assign(&mut self, other: &VerdictCounts) {
        self.total += other.total;
        self.exact += other.exact;
        self.order_only += other.order_only;
        self.inert += other.inert;
        self.vendor_fp_tolerated += other.vendor_fp_tolerated;
        self.divergent += other.divergent;
        self.unstable += other.unstable;
        self.loop_cap += other.loop_cap;
        self.failed += other.failed;
        self.gpu_hang += other.gpu_hang;
        self.unadmitted += other.unadmitted;
        self.missing += other.missing;
    }

    pub fn accounted_sum(&self) -> usize {
        self.exact
            + self.order_only
            + self.inert
            + self.vendor_fp_tolerated
            + self.divergent
            + self.unstable
            + self.loop_cap
            + self.failed
            + self.gpu_hang
            + self.unadmitted
            + self.missing
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KindAccounting {
    pub kind: PipelineKind,
    pub counts: VerdictCounts,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DivergentEntry {
    pub id: String,
    pub kind: PipelineKind,
    pub label: String,
    pub verdict: VerdictKind,
    pub rank: Option<usize>,
    pub gpu_us_total: u64,
    pub gpu_ms_total: f64,
    pub pct_gpu_time: f64,
    pub invocations: u64,
    pub first_hash: String,
    pub pixel_hash: Option<String>,
    pub split_class: Option<String>,
    pub rtx32_eq_radv64: Option<bool>,
    pub rtx32_eq_radv32: Option<bool>,
    pub radv64_eq_radv32: Option<bool>,
    pub max_ulp: Option<u64>,
    pub max_abs_diff: Option<f64>,
    pub has_nan_or_inf_diff: bool,
    pub has_huge_hdr_diff: bool,
    pub has_zero_vs_nonzero: bool,
    pub has_sign_flip: bool,
    pub first_diff_region: Option<String>,
    pub concrete_samples: Vec<String>,
    pub unstable_modes: Vec<String>,
    pub feature_tags: Vec<String>,
    pub reason: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureBucket {
    pub verdict: VerdictKind,
    pub reason: String,
    pub count: usize,
    pub total_gpu_us: u64,
    pub example_ids: Vec<String>,
    pub example_hashes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VendorFpSample {
    pub id: String,
    pub kind: PipelineKind,
    pub rank: Option<usize>,
    pub gpu_us_total: u64,
    pub max_ulp: Option<u64>,
    pub max_abs_diff: Option<f64>,
    pub reason: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VendorFpSummary {
    pub count: usize,
    pub max_ulp: Option<u64>,
    pub max_abs_diff: Option<f64>,
    pub top_samples: Vec<VendorFpSample>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReportSummary {
    pub source_path: String,
    pub total_frames: u64,
    pub total_gpu_us: u64,
    pub layer_entries_count: usize,
    pub sentinel_entries_count: usize,
    pub manifest_entries_total: usize,
    pub manifest_replacements_total: usize,
    pub by_kind: Vec<KindAccounting>,
    pub playtest_totals: VerdictCounts,
    pub replacement_totals: VerdictCounts,
    pub grand_totals: VerdictCounts,
    pub extra_checkpoint_records: usize,
    pub stale_records_dropped: usize,
    pub divergent_and_unstable: Vec<DivergentEntry>,
    pub failure_buckets: Vec<FailureBucket>,
    pub vendor_fp_summary: VendorFpSummary,
}

impl ReportSummary {
    /// What fails the replay; `executed` is false for a report-only run, which may cover a partial checkpoint.
    pub fn blocking_failures(&self, executed: bool) -> Vec<String> {
        let g = &self.grand_totals;
        if g.total == 0 {
            return vec!["no entries selected".to_owned()];
        }
        let mut blocking: Vec<String> = [
            ("divergent", g.divergent),
            ("unstable", g.unstable),
            ("loop_cap", g.loop_cap),
            ("failed", g.failed),
            ("gpu_hang", g.gpu_hang),
            ("missing", if executed { g.missing } else { 0 }),
        ]
        .into_iter()
        .filter(|&(_, n)| n > 0)
        .map(|(name, n)| format!("{name}={n}"))
        .collect();
        if executed && blocking.is_empty() && g.exact + g.order_only + g.vendor_fp_tolerated == 0 {
            blocking.push(format!("no entry compared any written output (inert={} unadmitted={})", g.inert, g.unadmitted));
        }
        blocking
    }

    pub fn coverage_line(&self) -> String {
        let g = &self.grand_totals;
        format!(
            "not compared: unadmitted={}/{total} missing={}/{total}; compared but wrote nothing: inert={}/{total}; stale checkpoint records dropped: {}",
            g.unadmitted,
            g.missing,
            g.inert,
            self.stale_records_dropped,
            total = g.total,
        )
    }
}

fn verdict_sort_key(v: VerdictKind) -> u8 {
    match v {
        VerdictKind::GpuHang => 0,
        VerdictKind::Failed => 1,
        VerdictKind::LoopCap => 2,
        VerdictKind::Unadmitted => 3,
        VerdictKind::Divergent => 4,
        VerdictKind::Unstable => 5,
        VerdictKind::VendorFpTolerated => 6,
        VerdictKind::Inert => 7,
        VerdictKind::OrderOnly => 8,
        VerdictKind::Exact => 9,
    }
}

fn hash_label_for_entry(entry: &PlaytestEntry, rec: Option<&PipelineRecord>) -> String {
    if let Some(r) = rec {
        match &r.pixel_hash {
            Some(p) => format!("{}+{}", r.first_hash, p),
            None => r.first_hash.clone(),
        }
    } else {
        match entry.pixel_hash {
            Some(p) => format!("{}+{}", hex16(entry.first_hash), hex16(p)),
            None => hex16(entry.first_hash),
        }
    }
}

pub fn build_summary(manifest: &PlaytestManifest, checkpoint: &CheckpointStore) -> ReportSummary {
    let mut counts_by_kind: HashMap<PipelineKind, VerdictCounts> = PipelineKind::ALL
        .into_iter()
        .map(|k| (k, VerdictCounts::default()))
        .collect();

    let mut manifest_ids: HashSet<&str> = HashSet::new();
    let mut divergent_and_unstable: Vec<DivergentEntry> = Vec::new();
    let mut bucket_entries: BTreeMap<(u8, VerdictKind, String), Vec<(&PlaytestEntry, &PipelineRecord)>> =
        BTreeMap::new();
    let mut vendor_fp_samples: Vec<VendorFpSample> = Vec::new();
    let mut vendor_fp_count = 0usize;
    let mut vendor_fp_max_ulp: Option<u64> = None;
    let mut vendor_fp_max_abs: Option<f64> = None;

    for entry in manifest.entries.iter().chain(manifest.replacements.iter()) {
        manifest_ids.insert(entry.id.as_str());
        let rec = checkpoint.get(&entry.id);
        let verdict = rec.map(|r| r.verdict);
        counts_by_kind
            .entry(entry.kind)
            .or_default()
            .record_verdict(verdict);

        let Some(rec) = rec else {
            continue;
        };

        match rec.verdict {
            VerdictKind::Divergent | VerdictKind::Unstable => {
                divergent_and_unstable.push(DivergentEntry {
                    id: rec.id.clone(),
                    kind: rec.kind,
                    label: entry.label.clone(),
                    verdict: rec.verdict,
                    rank: entry.rank.or(rec.rank),
                    gpu_us_total: entry.gpu_us_total.max(rec.gpu_us_total),
                    gpu_ms_total: entry.gpu_ms_total,
                    pct_gpu_time: entry.pct_gpu_time,
                    invocations: entry.invocations.max(rec.invocations),
                    first_hash: rec.first_hash.clone(),
                    pixel_hash: rec.pixel_hash.clone(),
                    split_class: rec.diff.split_class.clone(),
                    rtx32_eq_radv64: rec.diff.rtx32_eq_radv64,
                    rtx32_eq_radv32: rec.diff.rtx32_eq_radv32,
                    radv64_eq_radv32: rec.diff.radv64_eq_radv32,
                    max_ulp: rec.diff.max_ulp,
                    max_abs_diff: rec.diff.max_abs_diff,
                    has_nan_or_inf_diff: rec.diff.has_nan_or_inf_diff,
                    has_huge_hdr_diff: rec.diff.has_huge_hdr_diff,
                    has_zero_vs_nonzero: rec.diff.has_zero_vs_nonzero,
                    has_sign_flip: rec.diff.has_sign_flip,
                    first_diff_region: rec.diff.first_diff_region.clone(),
                    concrete_samples: rec.diff.concrete_samples.clone(),
                    unstable_modes: rec.diff.unstable_modes.clone(),
                    feature_tags: rec.feature_tags.clone(),
                    reason: rec.reason.clone(),
                    detail: rec.detail.clone(),
                });
            }
            VerdictKind::Failed
            | VerdictKind::GpuHang
            | VerdictKind::Unadmitted
            | VerdictKind::LoopCap => {
                let reason_key = if rec.reason.trim().is_empty() {
                    "(unspecified)".to_owned()
                } else {
                    rec.reason.trim().to_owned()
                };
                bucket_entries
                    .entry((verdict_sort_key(rec.verdict), rec.verdict, reason_key))
                    .or_default()
                    .push((entry, rec));
            }
            VerdictKind::VendorFpTolerated => {
                vendor_fp_count += 1;
                if let Some(u) = rec.diff.max_ulp {
                    vendor_fp_max_ulp = Some(vendor_fp_max_ulp.map_or(u, |prev| prev.max(u)));
                }
                if let Some(a) = rec.diff.max_abs_diff
                    && a.is_finite()
                {
                    vendor_fp_max_abs = Some(vendor_fp_max_abs.map_or(a, |prev| prev.max(a)));
                }
                vendor_fp_samples.push(VendorFpSample {
                    id: rec.id.clone(),
                    kind: rec.kind,
                    rank: entry.rank.or(rec.rank),
                    gpu_us_total: entry.gpu_us_total.max(rec.gpu_us_total),
                    max_ulp: rec.diff.max_ulp,
                    max_abs_diff: rec.diff.max_abs_diff,
                    reason: rec.reason.clone(),
                });
            }
            VerdictKind::Exact | VerdictKind::OrderOnly | VerdictKind::Inert => {}
        }
    }

    let extra_checkpoint_records = checkpoint
        .all_records()
        .iter()
        .filter(|r| !manifest_ids.contains(r.id.as_str()))
        .count();

    divergent_and_unstable.sort_by(|a, b| {
        a.rank
            .unwrap_or(usize::MAX)
            .cmp(&b.rank.unwrap_or(usize::MAX))
            .then_with(|| b.gpu_us_total.cmp(&a.gpu_us_total))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut failure_buckets: Vec<FailureBucket> = bucket_entries
        .into_iter()
        .map(|((_, verdict, reason), mut items)| {
            items.sort_by(|(ea, _), (eb, _)| {
                ea.rank
                    .unwrap_or(usize::MAX)
                    .cmp(&eb.rank.unwrap_or(usize::MAX))
                    .then_with(|| eb.gpu_us_total.cmp(&ea.gpu_us_total))
                    .then_with(|| ea.id.cmp(&eb.id))
            });
            let total_gpu_us: u64 = items.iter().map(|(e, _)| e.gpu_us_total).sum();
            let example_ids: Vec<String> = items.iter().take(10).map(|(e, _)| e.id.clone()).collect();
            let example_hashes: Vec<String> = items
                .iter()
                .take(10)
                .map(|(e, r)| hash_label_for_entry(e, Some(r)))
                .collect();
            FailureBucket {
                verdict,
                reason,
                count: items.len(),
                total_gpu_us,
                example_ids,
                example_hashes,
            }
        })
        .collect();
    failure_buckets.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| verdict_sort_key(a.verdict).cmp(&verdict_sort_key(b.verdict)))
            .then_with(|| a.reason.cmp(&b.reason))
    });

    vendor_fp_samples.sort_by(|a, b| {
        b.max_ulp
            .unwrap_or(0)
            .cmp(&a.max_ulp.unwrap_or(0))
            .then_with(|| {
                b.max_abs_diff
                    .unwrap_or(0.0)
                    .total_cmp(&a.max_abs_diff.unwrap_or(0.0))
            })
            .then_with(|| a.id.cmp(&b.id))
    });
    vendor_fp_samples.truncate(15);

    let mut by_kind = Vec::with_capacity(PipelineKind::ALL.len());
    let mut playtest_totals = VerdictCounts::default();
    let mut replacement_totals = VerdictCounts::default();
    let mut grand_totals = VerdictCounts::default();

    for kind in PipelineKind::ALL {
        let counts = counts_by_kind.remove(&kind).unwrap_or_default();
        if kind.is_replacement() {
            replacement_totals.add_assign(&counts);
        } else {
            playtest_totals.add_assign(&counts);
        }
        grand_totals.add_assign(&counts);
        by_kind.push(KindAccounting { kind, counts });
    }

    ReportSummary {
        source_path: manifest.source_path.clone(),
        total_frames: manifest.total_frames,
        total_gpu_us: manifest.total_gpu_us,
        layer_entries_count: manifest.layer_entries.len(),
        sentinel_entries_count: manifest.sentinel_entries.len(),
        manifest_entries_total: manifest.entries.len(),
        manifest_replacements_total: manifest.replacements.len(),
        by_kind,
        playtest_totals,
        replacement_totals,
        grand_totals,
        extra_checkpoint_records,
        stale_records_dropped: checkpoint.stale_dropped(),
        divergent_and_unstable,
        failure_buckets,
        vendor_fp_summary: VendorFpSummary {
            count: vendor_fp_count,
            max_ulp: vendor_fp_max_ulp,
            max_abs_diff: vendor_fp_max_abs,
            top_samples: vendor_fp_samples,
        },
    }
}

fn md_row(label: &str, c: &VerdictCounts) -> String {
    format!(
        "| {label} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
        c.total,
        c.exact,
        c.order_only,
        c.inert,
        c.vendor_fp_tolerated,
        c.divergent,
        c.unstable,
        c.loop_cap,
        c.failed,
        c.gpu_hang,
        c.unadmitted,
        c.missing
    )
}

fn format_split_flags(d: &DivergentEntry) -> String {
    let mut parts = Vec::new();
    if let Some(cls) = &d.split_class {
        parts.push(cls.clone());
    }
    let fmt_b = |name: &str, v: Option<bool>| -> Option<String> {
        v.map(|b| format!("{name}={}", if b { "eq" } else { "diff" }))
    };
    if let Some(s) = fmt_b("rtx32==radv64", d.rtx32_eq_radv64) {
        parts.push(s);
    }
    if let Some(s) = fmt_b("rtx32==radv32", d.rtx32_eq_radv32) {
        parts.push(s);
    }
    if let Some(s) = fmt_b("radv64==radv32", d.radv64_eq_radv32) {
        parts.push(s);
    }
    if parts.is_empty() {
        "-".to_owned()
    } else {
        parts.join(", ")
    }
}

pub fn render_markdown(summary: &ReportSummary) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Playtest Dual-GPU Differential Replay Report\n");
    let _ = writeln!(out, "- **Source:** `{}`", summary.source_path);
    let _ = writeln!(
        out,
        "- **Playtest totals:** {} frames, {:.2} ms GPU time, {} playtest pipelines, {} replacements ({} layer + {} sentinel non-pipeline entries)",
        summary.total_frames,
        summary.total_gpu_us as f64 / 1000.0,
        summary.manifest_entries_total,
        summary.manifest_replacements_total,
        summary.layer_entries_count,
        summary.sentinel_entries_count
    );
    let _ = writeln!(out, "- **Coverage:** {}", summary.coverage_line());
    if summary.extra_checkpoint_records > 0 {
        let _ = writeln!(
            out,
            "- **Extra checkpoint records outside active manifest:** {}",
            summary.extra_checkpoint_records
        );
    }
    let _ = writeln!(out);

    let _ = writeln!(out, "## Accounting Breakdown\n");
    let _ = writeln!(
        out,
        "| Pipeline Kind | Total | EXACT | ORDER_ONLY | INERT | VENDOR_FP | DIVERGENT | UNSTABLE | LOOP_CAP | FAILED | GPU_HANG | UNADMITTED | MISSING |"
    );
    let _ = writeln!(
        out,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    for row in &summary.by_kind {
        out.push_str(&md_row(row.kind.as_str(), &row.counts));
    }
    out.push_str(&md_row("**Playtest total**", &summary.playtest_totals));
    out.push_str(&md_row("**Replacement total**", &summary.replacement_totals));
    out.push_str(&md_row("**Grand total**", &summary.grand_totals));
    let _ = writeln!(out);

    let _ = writeln!(
        out,
        "## Divergent & Unstable Pipelines ({})\n",
        summary.divergent_and_unstable.len()
    );
    if summary.divergent_and_unstable.is_empty() {
        let _ = writeln!(out, "None.\n");
    } else {
        for (idx, d) in summary.divergent_and_unstable.iter().enumerate() {
            let rank_str = d
                .rank
                .map(|r| format!("#{r}"))
                .unwrap_or_else(|| "unranked".to_owned());
            let hash_str = match &d.pixel_hash {
                Some(p) => format!("{}+{}", d.first_hash, p),
                None => d.first_hash.clone(),
            };
            let _ = writeln!(
                out,
                "### {}. `{}` ({}, {}, {}, {:.3} ms / {:.3}% GPU, {} invs)",
                idx + 1,
                d.id,
                d.verdict.as_str(),
                d.kind.as_str(),
                rank_str,
                d.gpu_us_total as f64 / 1000.0,
                d.pct_gpu_time,
                d.invocations
            );
            let _ = writeln!(out, "- **Hash:** `{hash_str}` (`{}`)", d.label);
            let _ = writeln!(out, "- **3-way split:** {}", format_split_flags(d));
            let mut metric_bits = Vec::new();
            if let Some(u) = d.max_ulp {
                metric_bits.push(format!("max_ulp={u}"));
            }
            if let Some(a) = d.max_abs_diff {
                metric_bits.push(format!("max_abs_diff={a:.6e}"));
            }
            if d.has_nan_or_inf_diff {
                metric_bits.push("nan_or_inf".to_owned());
            }
            if d.has_huge_hdr_diff {
                metric_bits.push("huge_hdr".to_owned());
            }
            if d.has_zero_vs_nonzero {
                metric_bits.push("zero_vs_nonzero".to_owned());
            }
            if d.has_sign_flip {
                metric_bits.push("sign_flip".to_owned());
            }
            if let Some(reg) = &d.first_diff_region {
                metric_bits.push(format!("first_diff_region={reg}"));
            }
            if !metric_bits.is_empty() {
                let _ = writeln!(out, "- **Diff metrics:** {}", metric_bits.join(", "));
            }
            if !d.unstable_modes.is_empty() {
                let _ = writeln!(out, "- **Unstable modes:** {}", d.unstable_modes.join(", "));
            }
            if !d.feature_tags.is_empty() {
                let _ = writeln!(out, "- **Features:** {}", d.feature_tags.join(", "));
            }
            let _ = writeln!(out, "- **Reason:** {}", d.reason);
            if !d.concrete_samples.is_empty() {
                let _ = writeln!(out, "- **Concrete samples:**");
                for sample in &d.concrete_samples {
                    let _ = writeln!(out, "  - `{sample}`");
                }
            }
            if !d.detail.is_empty() {
                let _ = writeln!(out, "- **Detail:** {}", d.detail);
            }
            let _ = writeln!(out);
        }
    }

    let _ = writeln!(
        out,
        "## Failed / GPU Hang / Unadmitted / Loop Cap Buckets ({})\n",
        summary.failure_buckets.len()
    );
    if summary.failure_buckets.is_empty() {
        let _ = writeln!(out, "None.\n");
    } else {
        let _ = writeln!(
            out,
            "| Verdict | Count | GPU Time (ms) | Reason | Example Hashes |"
        );
        let _ = writeln!(out, "|---|---:|---:|---|---|");
        for b in &summary.failure_buckets {
            let examples = b
                .example_hashes
                .iter()
                .take(5)
                .map(|h| format!("`{h}`"))
                .collect::<Vec<_>>()
                .join(", ");
            let safe_reason = b.reason.replace('|', "\\|").replace('\n', " ");
            let _ = writeln!(
                out,
                "| {} | {} | {:.3} | {} | {} |",
                b.verdict.as_str(),
                b.count,
                b.total_gpu_us as f64 / 1000.0,
                safe_reason,
                examples
            );
        }
        let _ = writeln!(out);
    }

    let _ = writeln!(
        out,
        "## Vendor FP Tolerated Summary ({})\n",
        summary.vendor_fp_summary.count
    );
    if summary.vendor_fp_summary.count == 0 {
        let _ = writeln!(out, "None.\n");
    } else {
        let ulp_str = summary
            .vendor_fp_summary
            .max_ulp
            .map(|u| u.to_string())
            .unwrap_or_else(|| "-".to_owned());
        let abs_str = summary
            .vendor_fp_summary
            .max_abs_diff
            .map(|a| format!("{a:.6e}"))
            .unwrap_or_else(|| "-".to_owned());
        let _ = writeln!(
            out,
            "- **Count:** {}, **Max ULP:** {}, **Max Abs Diff:** {}\n",
            summary.vendor_fp_summary.count, ulp_str, abs_str
        );
        if !summary.vendor_fp_summary.top_samples.is_empty() {
            let _ = writeln!(out, "| ID | Kind | Rank | Max ULP | Max Abs Diff | Reason |");
            let _ = writeln!(out, "|---|---|---:|---:|---:|---|");
            for s in &summary.vendor_fp_summary.top_samples {
                let rank_str = s
                    .rank
                    .map(|r| r.to_string())
                    .unwrap_or_else(|| "-".to_owned());
                let u = s
                    .max_ulp
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".to_owned());
                let a = s
                    .max_abs_diff
                    .map(|v| format!("{v:.6e}"))
                    .unwrap_or_else(|| "-".to_owned());
                let safe_reason = s.reason.replace('|', "\\|").replace('\n', " ");
                let _ = writeln!(
                    out,
                    "| `{}` | {} | {} | {} | {} | {} |",
                    s.id,
                    s.kind.as_str(),
                    rank_str,
                    u,
                    a,
                    safe_reason
                );
            }
            let _ = writeln!(out);
        }
    }

    out
}

fn ensure_parent(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            format!("failed to create report directory {}: {e}", parent.display())
        })?;
    }
    Ok(())
}

pub fn write_reports(
    manifest: &PlaytestManifest,
    checkpoint: &CheckpointStore,
    json_path: &Path,
    md_path: &Path,
) -> Result<ReportSummary, String> {
    let summary = build_summary(manifest, checkpoint);

    ensure_parent(json_path)?;
    let json_text = serde_json::to_string_pretty(&summary)
        .map_err(|e| format!("failed to serialize playtest JSON report: {e}"))?;
    std::fs::write(json_path, json_text)
        .map_err(|e| format!("failed to write JSON report {}: {e}", json_path.display()))?;

    ensure_parent(md_path)?;
    let md_text = render_markdown(&summary);
    std::fs::write(md_path, md_text)
        .map_err(|e| format!("failed to write Markdown report {}: {e}", md_path.display()))?;

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::checkpoint::DiffMetrics;
    use super::super::run_key::RunKey;

    fn run_key(binary: &str) -> RunKey {
        RunKey::new(binary.to_owned(), &[], &BTreeMap::new())
    }

    fn make_entry(id: &str, kind: PipelineKind, rank: Option<usize>, gpu_us: u64) -> PlaytestEntry {
        PlaytestEntry {
            id: id.to_owned(),
            kind,
            label: id.to_owned(),
            rank,
            gpu_us_total: gpu_us,
            gpu_ms_total: gpu_us as f64 / 1000.0,
            pct_gpu_time: 1.0,
            invocations: 10,
            longest_us: 100,
            first_hash: 0x1111_2222_3333_4444,
            pixel_hash: None,
            is_replaced_in_playtest: false,
            replacement_spv_path: None,
        }
    }

    fn make_record(entry: &PlaytestEntry, verdict: VerdictKind, reason: &str) -> PipelineRecord {
        PipelineRecord {
            id: entry.id.clone(),
            kind: entry.kind,
            label: entry.label.clone(),
            rank: entry.rank,
            gpu_us_total: entry.gpu_us_total,
            invocations: entry.invocations,
            first_hash: hex16(entry.first_hash),
            pixel_hash: entry.pixel_hash.map(hex16),
            verdict,
            reason: reason.to_owned(),
            selected_seed: Some(1),
            written_regions: 1,
            written_region_names: Vec::new(),
            total_regions: 1,
            pixel_contributed: false,
            depth_contributed: false,
            uav_contributed: true,
            stage_tap_contributed: false,
            loop_cap_hits: 0,
            elapsed_ms: 5,
            diff: DiffMetrics::default(),
            feature_tags: vec!["wave_ops".to_owned()],
            modes_run: vec!["rtx32".to_owned(), "radv64".to_owned(), "radv32".to_owned()],
            detail: String::new(),
        }
    }

    #[test]
    fn report_conserves_counts_ranks_divergences_and_buckets_failures() {
        let e1 = make_entry("cs:0000000000000001", PipelineKind::Compute, Some(10), 5000);
        let e2 = make_entry("cs:0000000000000002", PipelineKind::Compute, Some(2), 9000);
        let e3 = make_entry("vs_ps:0000000000000003+0000000000000004", PipelineKind::VertexPixel, Some(5), 4000);
        let e4 = make_entry("ms:0000000000000005", PipelineKind::MeshDepthOnly, Some(8), 2000);
        let r1 = make_entry("rep_cs:0000000000000006", PipelineKind::ReplaceCompute, None, 100);
        let r2 = make_entry("rep_ps:0000000000000007+0000000000000008", PipelineKind::ReplacePixel, Some(20), 300);

        let manifest = PlaytestManifest {
            source_path: "unit.json".to_owned(),
            total_frames: 60,
            total_gpu_us: 20400,
            layer_entries: vec!["layer: a".to_owned()],
            sentinel_entries: vec!["list start, before a draw or dispatch".to_owned()],
            entries: vec![e1.clone(), e2.clone(), e3.clone(), e4.clone()],
            replacements: vec![r1.clone(), r2.clone()],
        };

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "vesuvite_playtest_report_{}_{nanos}",
            std::process::id()
        ));
        let ckpt_path = dir.join("progress.jsonl");
        let json_path = dir.join("report.json");
        let md_path = dir.join("report.md");

        let mut ckpt = CheckpointStore::open_with_options(&ckpt_path, &run_key("current"), false, true).unwrap();
        let mut rec_e1 = make_record(&e1, VerdictKind::Divergent, "rtx_vs_radv");
        rec_e1.diff.max_ulp = Some(128);
        rec_e1.diff.concrete_samples = vec!["uav[0]: rtx=1.0 radv64=2.0".to_owned()];
        ckpt.record(rec_e1).unwrap();

        let rec_e2 = make_record(&e2, VerdictKind::Unstable, "radv32_nondet");
        ckpt.record(rec_e2).unwrap();

        let mut rec_e3 = make_record(&e3, VerdictKind::VendorFpTolerated, "1ulp_fma");
        rec_e3.diff.max_ulp = Some(2);
        rec_e3.diff.max_abs_diff = Some(1e-6);
        ckpt.record(rec_e3).unwrap();

        let rec_r1 = make_record(&r1, VerdictKind::Unadmitted, "raytracing_unsupported");
        ckpt.record(rec_r1).unwrap();

        let mut rec_r2 = make_record(&r2, VerdictKind::Exact, "exact_zero_writes");
        rec_r2.written_regions = 0;
        ckpt.record(rec_r2).unwrap();

        let summary = write_reports(&manifest, &ckpt, &json_path, &md_path).expect("write reports");

        assert_eq!(summary.playtest_totals.total, 4);
        assert_eq!(summary.playtest_totals.missing, 1);
        assert_eq!(summary.playtest_totals.accounted_sum(), 4);
        assert_eq!(summary.replacement_totals.total, 2);
        assert_eq!(summary.replacement_totals.accounted_sum(), 2);
        assert_eq!(summary.replacement_totals.inert, 1);
        assert_eq!(summary.replacement_totals.exact, 0);
        assert_eq!(summary.grand_totals.total, 6);
        assert_eq!(summary.grand_totals.accounted_sum(), 6);
        for row in &summary.by_kind {
            assert_eq!(row.counts.accounted_sum(), row.counts.total);
        }

        assert_eq!(summary.divergent_and_unstable.len(), 2);
        assert_eq!(summary.divergent_and_unstable[0].id, e2.id);
        assert_eq!(summary.divergent_and_unstable[1].id, e1.id);

        assert_eq!(summary.failure_buckets.len(), 1);
        assert_eq!(summary.failure_buckets[0].verdict, VerdictKind::Unadmitted);
        assert_eq!(summary.failure_buckets[0].count, 1);

        assert_eq!(summary.vendor_fp_summary.count, 1);
        assert_eq!(summary.vendor_fp_summary.max_ulp, Some(2));

        assert!(json_path.is_file());
        assert!(md_path.is_file());
        let md = std::fs::read_to_string(&md_path).unwrap();
        assert!(md.contains("Divergent & Unstable Pipelines (2)"));
        assert!(md.contains("raytracing_unsupported"));
        assert!(md.contains("unadmitted=1/6 missing=1/6"));
        assert!(md.contains("inert=1/6"));
        assert!(md.contains("| replace_pixel | 1 | 0 | 0 | 1 | 0 |"));
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
        assert_eq!(json["grand_totals"]["inert"], 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn one_entry_manifest(entry: &PlaytestEntry) -> PlaytestManifest {
        PlaytestManifest {
            source_path: "unit.json".to_owned(),
            total_frames: 1,
            total_gpu_us: 100,
            layer_entries: Vec::new(),
            sentinel_entries: Vec::new(),
            entries: vec![entry.clone()],
            replacements: Vec::new(),
        }
    }

    #[test]
    fn blocking_failures_block_on_loop_cap() {
        let entry = make_entry("cs:0000000000000099", PipelineKind::Compute, Some(1), 100);
        let manifest = one_entry_manifest(&entry);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let ckpt_path = std::env::temp_dir().join(format!(
            "vesuvite_playtest_report_loopcap_{}_{nanos}.jsonl",
            std::process::id()
        ));
        let mut ckpt = CheckpointStore::open_with_options(&ckpt_path, &run_key("current"), false, true).unwrap();
        let mut rec = make_record(&entry, VerdictKind::LoopCap, "loop_cap(rtx32)");
        rec.loop_cap_hits = 1;
        ckpt.record(rec).unwrap();
        let summary = build_summary(&manifest, &ckpt);
        let _ = std::fs::remove_file(&ckpt_path);
        assert_eq!(summary.grand_totals.loop_cap, 1);
        assert_eq!(summary.blocking_failures(true), ["loop_cap=1"]);
        assert_eq!(summary.blocking_failures(false), ["loop_cap=1"]);
    }

    #[test]
    fn every_verdict_is_accepted_nonblocking_or_blocking_as_specified() {
        let entry = make_entry("cs:0000000000000098", PipelineKind::Compute, Some(1), 100);
        let mut summary = build_summary_of(&entry, None);
        assert_eq!(summary.blocking_failures(true), ["missing=1"]);
        assert!(summary.blocking_failures(false).is_empty(), "a report-only run may be partial");
        for verdict in VerdictKind::ALL {
            summary = build_summary_of(&entry, Some(verdict));
            let nonblocking = verdict.is_accepted()
                || matches!(verdict, VerdictKind::Inert | VerdictKind::Unadmitted);
            assert_eq!(summary.blocking_failures(false).is_empty(), nonblocking, "{verdict:?}");
            assert_eq!(summary.blocking_failures(true).is_empty(), verdict.is_accepted(), "a run of only {verdict:?} compared nothing");
            assert_eq!(summary.grand_totals.accounted_sum(), 1, "{verdict:?}");
        }
        for verdict in [VerdictKind::Inert, VerdictKind::Unadmitted] {
            summary = build_summary_of(&entry, Some(verdict));
            summary.grand_totals.record_verdict(Some(VerdictKind::Exact));
            assert!(summary.blocking_failures(true).is_empty(), "{verdict:?} beside a real comparison");
        }
        summary.grand_totals = VerdictCounts::default();
        assert_eq!(summary.blocking_failures(false), ["no entries selected"]);
    }

    #[test]
    fn stale_records_are_counted_and_never_reported_as_results() {
        let entry = make_entry("cs:0000000000000097", PipelineKind::Compute, Some(1), 100);
        let path = unique_temp_path("stale");
        let mut old = CheckpointStore::open_with_options(&path, &run_key("old"), false, true).unwrap();
        old.record(make_record(&entry, VerdictKind::Exact, "ok")).unwrap();
        drop(old);
        let ckpt = CheckpointStore::open_with_options(&path, &run_key("current"), false, false).unwrap();
        let _ = std::fs::remove_file(&path);
        let summary = build_summary(&one_entry_manifest(&entry), &ckpt);
        assert_eq!((summary.grand_totals.exact, summary.grand_totals.missing), (0, 1));
        assert_eq!(summary.stale_records_dropped, 1);
        assert!(summary.coverage_line().contains("stale checkpoint records dropped: 1"));
    }

    fn unique_temp_path(tag: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "vesuvite_playtest_report_{tag}_{}_{nanos}.jsonl",
            std::process::id()
        ))
    }

    fn build_summary_of(entry: &PlaytestEntry, verdict: Option<VerdictKind>) -> ReportSummary {
        let path = unique_temp_path("verdict");
        let mut ckpt = CheckpointStore::open_with_options(&path, &run_key("current"), false, true).unwrap();
        if let Some(verdict) = verdict {
            let mut rec = make_record(entry, verdict, "unit");
            rec.written_regions = usize::from(verdict != VerdictKind::Inert);
            ckpt.record(rec).unwrap();
        }
        let _ = std::fs::remove_file(&path);
        build_summary(&one_entry_manifest(entry), &ckpt)
    }
}
