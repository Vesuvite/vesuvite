#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::manifest::PipelineKind;
use super::run_key::{RunKey, StaleReason};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum VerdictKind {
    Exact,
    OrderOnly,
    /// The modes agree and no output region changed, so the replay observed nothing.
    Inert,
    VendorFpTolerated,
    Divergent,
    Unstable,
    LoopCap,
    Failed,
    GpuHang,
    Unadmitted,
}

impl VerdictKind {
    pub const ALL: [VerdictKind; 10] = [
        VerdictKind::Exact,
        VerdictKind::OrderOnly,
        VerdictKind::Inert,
        VerdictKind::VendorFpTolerated,
        VerdictKind::Divergent,
        VerdictKind::Unstable,
        VerdictKind::LoopCap,
        VerdictKind::Failed,
        VerdictKind::GpuHang,
        VerdictKind::Unadmitted,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "EXACT",
            Self::OrderOnly => "ORDER_ONLY",
            Self::Inert => "INERT",
            Self::VendorFpTolerated => "VENDOR_FP_TOLERATED",
            Self::Divergent => "DIVERGENT",
            Self::Unstable => "UNSTABLE",
            Self::LoopCap => "LOOP_CAP",
            Self::Failed => "FAILED",
            Self::GpuHang => "GPU_HANG",
            Self::Unadmitted => "UNADMITTED",
        }
    }

    /// The one place `Inert` is assigned: agreement over zero written regions is not a match.
    pub fn settled(self, written_regions: usize) -> Self {
        match self {
            Self::Exact | Self::OrderOnly if written_regions == 0 => Self::Inert,
            v => v,
        }
    }

    pub fn is_accepted(self) -> bool {
        matches!(
            self,
            Self::Exact | Self::OrderOnly | Self::VendorFpTolerated
        )
    }

    pub fn is_retryable_failure(self) -> bool {
        matches!(self, Self::Failed | Self::GpuHang | Self::Unadmitted)
    }

    pub fn is_failure_or_bucketed(self) -> bool {
        matches!(
            self,
            Self::Failed | Self::GpuHang | Self::Unadmitted | Self::LoopCap
        )
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DiffMetrics {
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineRecord {
    pub id: String,
    pub kind: PipelineKind,
    pub label: String,
    pub rank: Option<usize>,
    pub gpu_us_total: u64,
    pub invocations: u64,
    pub first_hash: String,
    pub pixel_hash: Option<String>,
    pub verdict: VerdictKind,
    pub reason: String,
    pub selected_seed: Option<u64>,
    pub written_regions: usize,
    #[serde(default)]
    pub written_region_names: Vec<String>,
    pub total_regions: usize,
    pub pixel_contributed: bool,
    pub depth_contributed: bool,
    pub uav_contributed: bool,
    pub stage_tap_contributed: bool,
    pub loop_cap_hits: usize,
    pub elapsed_ms: u64,
    pub diff: DiffMetrics,
    pub feature_tags: Vec<String>,
    pub modes_run: Vec<String>,
    pub detail: String,
}

/// One checkpoint line; a line written before run keys existed has none.
#[derive(Serialize, Deserialize)]
struct StoredRecord {
    run_key: Option<RunKey>,
    #[serde(flatten)]
    record: PipelineRecord,
}

pub struct CheckpointStore {
    path: PathBuf,
    run_key: RunKey,
    records: BTreeMap<String, PipelineRecord>,
    stale_dropped: usize,
    writer: BufWriter<File>,
    retry_failed: bool,
}

fn env_retry_failed() -> bool {
    std::env::var("VSV_PLAYTEST_RETRY_FAILED").ok().as_deref() == Some("1")
}

fn stale_warning(path: &Path, stale: &BTreeMap<String, StaleReason>) -> Option<String> {
    if stale.is_empty() {
        return None;
    }
    let mut by_reason: BTreeMap<StaleReason, usize> = BTreeMap::new();
    for &reason in stale.values() {
        *by_reason.entry(reason).or_default() += 1;
    }
    let reasons: Vec<String> = by_reason
        .iter()
        .map(|(reason, n)| format!("{n} with {}", reason.as_str()))
        .collect();
    Some(format!(
        "[playtest_replay] WARNING: dropped {} stale record(s) in {}: {}",
        stale.len(),
        path.display(),
        reasons.join(", ")
    ))
}

impl CheckpointStore {
    pub fn open(path: &Path, run_key: &RunKey) -> Result<Self, String> {
        Self::open_with_options(path, run_key, env_retry_failed(), false)
    }

    pub fn open_fresh(path: &Path, run_key: &RunKey) -> Result<Self, String> {
        Self::open_with_options(path, run_key, env_retry_failed(), true)
    }

    pub fn open_with_options(
        path: &Path,
        run_key: &RunKey,
        retry_failed: bool,
        truncate: bool,
    ) -> Result<Self, String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create checkpoint directory {}: {e}",
                    parent.display()
                )
            })?;
        }

        let mut records: BTreeMap<String, PipelineRecord> = BTreeMap::new();
        let mut stale: BTreeMap<String, StaleReason> = BTreeMap::new();
        let mut truncate_to: Option<u64> = None;

        if !truncate && path.exists() {
            let bytes = std::fs::read(path).map_err(|e| {
                format!("failed to read checkpoint {}: {e}", path.display())
            })?;
            let mut offset = 0usize;
            let mut last_valid_end = 0usize;
            while offset < bytes.len() {
                let rel_nl = bytes[offset..].iter().position(|&b| b == b'\n');
                let (line_bytes, next_offset, has_newline) = match rel_nl {
                    Some(pos) => (&bytes[offset..offset + pos], offset + pos + 1, true),
                    None => (&bytes[offset..], bytes.len(), false),
                };
                let line_str = std::str::from_utf8(line_bytes);
                let is_last_line = next_offset >= bytes.len();
                let trimmed = line_str.map(str::trim);

                match trimmed {
                    Ok("") => {
                        if has_newline {
                            last_valid_end = next_offset;
                        }
                    }
                    Ok(s) => match serde_json::from_str::<StoredRecord>(s) {
                        Ok(StoredRecord { run_key: stored_key, record: rec }) => {
                            match run_key.stale_reason(stored_key.as_ref()) {
                                None => {
                                    stale.remove(&rec.id);
                                    records.insert(rec.id.clone(), rec);
                                }
                                Some(reason) if !records.contains_key(&rec.id) => {
                                    stale.insert(rec.id, reason);
                                }
                                Some(_) => {}
                            }
                            last_valid_end = next_offset;
                            if !has_newline {
                                // Ensure future appends start on a fresh line without mutating valid JSON.
                                truncate_to = None;
                            }
                        }
                        Err(err) if is_last_line => {
                            eprintln!(
                                "[playtest_replay] ignoring torn trailing checkpoint line in {}: {err}",
                                path.display()
                            );
                            truncate_to = Some(last_valid_end as u64);
                        }
                        Err(err) => {
                            return Err(format!(
                                "corrupt JSONL line at byte offset {offset} in {}: {err}",
                                path.display()
                            ));
                        }
                    },
                    Err(err) if is_last_line => {
                        eprintln!(
                            "[playtest_replay] ignoring non-UTF8 torn trailing line in {}: {err}",
                            path.display()
                        );
                        truncate_to = Some(last_valid_end as u64);
                    }
                    Err(err) => {
                        return Err(format!(
                            "non-UTF8 checkpoint line at byte offset {offset} in {}: {err}",
                            path.display()
                        ));
                    }
                }
                offset = next_offset;
            }
        }

        if let Some(valid_len) = truncate_to {
            let f = OpenOptions::new()
                .write(true)
                .open(path)
                .map_err(|e| format!("failed to open {} for torn-tail repair: {e}", path.display()))?;
            f.set_len(valid_len).map_err(|e| {
                format!(
                    "failed to truncate torn tail in {} to {valid_len}: {e}",
                    path.display()
                )
            })?;
        }

        let needs_leading_newline = !truncate
            && truncate_to.is_none()
            && path
                .metadata()
                .map(|m| m.len() > 0)
                .unwrap_or(false)
            && std::fs::read(path)
                .map(|b| b.last().copied() != Some(b'\n'))
                .unwrap_or(false);

        let mut file = if truncate {
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(path)
        } else {
            OpenOptions::new().create(true).append(true).open(path)
        }
        .map_err(|e| format!("failed to open checkpoint {} for write: {e}", path.display()))?;

        if needs_leading_newline {
            file.write_all(b"\n")
                .map_err(|e| format!("failed to terminate checkpoint {}: {e}", path.display()))?;
            file.flush()
                .map_err(|e| format!("failed to flush checkpoint {}: {e}", path.display()))?;
        }

        if let Some(warning) = stale_warning(path, &stale) {
            eprintln!("{warning}");
        }

        Ok(Self {
            path: path.to_path_buf(),
            run_key: run_key.clone(),
            records,
            stale_dropped: stale.len(),
            writer: BufWriter::new(file),
            retry_failed,
        })
    }

    pub fn get(&self, id: &str) -> Option<&PipelineRecord> {
        self.records.get(id)
    }

    pub fn should_skip(&self, id: &str) -> bool {
        let Some(existing) = self.records.get(id) else {
            return false;
        };
        if self.retry_failed && existing.verdict.is_retryable_failure() {
            return false;
        }
        true
    }

    /// Settles the verdict, stores the record under this run's key and returns it as stored.
    pub fn record(&mut self, mut rec: PipelineRecord) -> Result<&PipelineRecord, String> {
        rec.verdict = rec.verdict.settled(rec.written_regions);
        let stored = StoredRecord {
            run_key: Some(self.run_key.clone()),
            record: rec,
        };
        let id = stored.record.id.clone();
        let line = serde_json::to_string(&stored)
            .map_err(|e| format!("failed to serialize checkpoint record {id}: {e}"))?;
        self.writer
            .write_all(line.as_bytes())
            .and_then(|_| self.writer.write_all(b"\n"))
            .and_then(|_| self.writer.flush())
            .map_err(|e| format!("failed to append checkpoint {}: {e}", self.path.display()))?;
        self.records.insert(id.clone(), stored.record);
        Ok(&self.records[&id])
    }

    /// Pipelines whose records found on open all carried another run key or none.
    pub fn stale_dropped(&self) -> usize {
        self.stale_dropped
    }

    pub fn all_records(&self) -> Vec<PipelineRecord> {
        self.records.values().cloned().collect()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_record(id: &str, verdict: VerdictKind, reason: &str) -> PipelineRecord {
        PipelineRecord {
            id: id.to_owned(),
            kind: PipelineKind::Compute,
            label: format!("compute {id}"),
            rank: Some(1),
            gpu_us_total: 1000,
            invocations: 10,
            first_hash: "0000000000000001".to_owned(),
            pixel_hash: None,
            verdict,
            reason: reason.to_owned(),
            selected_seed: Some(42),
            written_regions: 1,
            written_region_names: Vec::new(),
            total_regions: 1,
            pixel_contributed: false,
            depth_contributed: false,
            uav_contributed: true,
            stage_tap_contributed: false,
            loop_cap_hits: 0,
            elapsed_ms: 12,
            diff: DiffMetrics::default(),
            feature_tags: vec!["uav".to_owned()],
            modes_run: vec!["rtx32".to_owned(), "radv64".to_owned(), "radv32".to_owned()],
            detail: String::new(),
        }
    }

    fn run_key(binary: &str) -> RunKey {
        RunKey::new(binary.to_owned(), &[], &BTreeMap::new())
    }

    fn stored_line(run_key: Option<RunKey>, record: &PipelineRecord) -> String {
        let record = record.clone();
        serde_json::to_string(&StoredRecord { run_key, record }).unwrap() + "\n"
    }

    fn temp_checkpoint_path(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "vesuvite_playtest_ckpt_{tag}_{}_{nanos}.jsonl",
            std::process::id()
        ))
    }

    #[test]
    fn resumes_over_torn_tail_and_overrides_earlier_record() {
        let path = temp_checkpoint_path("torn_tail");
        let rec1 = sample_record("cs:0000000000000001", VerdictKind::Failed, "compile_err");
        let rec2 = sample_record("cs:0000000000000001", VerdictKind::Exact, "ok");
        let rec3 = sample_record("cs:0000000000000002", VerdictKind::Divergent, "mismatch");

        let key = run_key("current");
        let mut initial = stored_line(Some(key.clone()), &rec1);
        initial.push_str(&stored_line(Some(key.clone()), &rec2));
        initial.push('\n');
        initial.push_str("{\"id\":\"cs:truncated\",\"verdict\":\"EXA");
        std::fs::write(&path, initial).unwrap();

        let mut store = CheckpointStore::open_with_options(&path, &key, false, false).expect("open");
        assert_eq!(store.len(), 1);
        assert_eq!(
            store.get("cs:0000000000000001").unwrap().verdict,
            VerdictKind::Exact
        );
        assert!(store.should_skip("cs:0000000000000001"));
        assert!(!store.should_skip("cs:0000000000000002"));

        store.record(rec3).expect("append after torn tail");
        drop(store);

        let reopened = CheckpointStore::open_with_options(&path, &key, false, false).expect("reopen");
        assert_eq!(reopened.len(), 2);
        assert_eq!(
            reopened.get("cs:0000000000000002").unwrap().verdict,
            VerdictKind::Divergent
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn retry_failed_flag_controls_should_skip() {
        let path = temp_checkpoint_path("retry");
        let key = run_key("current");
        let mut store = CheckpointStore::open_with_options(&path, &key, true, true).expect("open");
        store
            .record(sample_record("cs:exact", VerdictKind::Exact, "ok"))
            .unwrap();
        store
            .record(sample_record("cs:fail", VerdictKind::Failed, "boom"))
            .unwrap();
        store
            .record(sample_record("cs:hang", VerdictKind::GpuHang, "hang"))
            .unwrap();
        store
            .record(sample_record("cs:unadmitted", VerdictKind::Unadmitted, "rt"))
            .unwrap();
        store
            .record(sample_record("cs:div", VerdictKind::Divergent, "diff"))
            .unwrap();

        assert!(store.should_skip("cs:exact"));
        assert!(store.should_skip("cs:div"));
        assert!(!store.should_skip("cs:fail"));
        assert!(!store.should_skip("cs:hang"));
        assert!(!store.should_skip("cs:unadmitted"));

        let no_retry = CheckpointStore::open_with_options(&path, &key, false, false).expect("reopen");
        assert!(no_retry.should_skip("cs:fail"));
        assert!(no_retry.should_skip("cs:hang"));
        assert!(no_retry.should_skip("cs:unadmitted"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn agreement_over_zero_written_regions_settles_as_inert() {
        for green in [VerdictKind::Exact, VerdictKind::OrderOnly] {
            assert_eq!(green.settled(0), VerdictKind::Inert);
            assert_eq!(green.settled(1), green);
        }
        for v in VerdictKind::ALL {
            if !matches!(v, VerdictKind::Exact | VerdictKind::OrderOnly) {
                assert_eq!(v.settled(0), v);
            }
        }
        assert!(!VerdictKind::Inert.is_accepted());
        assert!(!VerdictKind::Inert.is_retryable_failure());

        let path = temp_checkpoint_path("inert");
        let key = run_key("current");
        let mut store = CheckpointStore::open_with_options(&path, &key, false, true).expect("open");
        let mut rec = sample_record("cs:inert", VerdictKind::Exact, "exact_zero_writes");
        rec.written_regions = 0;
        assert_eq!(store.record(rec).unwrap().verdict, VerdictKind::Inert);
        drop(store);
        let reopened = CheckpointStore::open_with_options(&path, &key, false, false).expect("reopen");
        let _ = std::fs::remove_file(&path);
        assert_eq!(reopened.get("cs:inert").unwrap().verdict, VerdictKind::Inert);
    }

    #[test]
    fn only_records_of_the_same_run_key_are_reused() {
        let path = temp_checkpoint_path("run_key");
        let key = run_key("current");
        let rec = |id: &str| sample_record(id, VerdictKind::Exact, "ok");
        let legacy = serde_json::to_string(&rec("cs:legacy")).unwrap() + "\n";
        assert!(!legacy.contains("run_key"));
        let lines = [
            stored_line(Some(key.clone()), &rec("cs:same")),
            stored_line(Some(run_key("rebuilt")), &rec("cs:rebuilt")),
            legacy,
            stored_line(Some(run_key("rebuilt")), &rec("cs:rerun")),
            stored_line(Some(key.clone()), &rec("cs:rerun")),
        ];
        std::fs::write(&path, lines.concat()).unwrap();

        let mut store = CheckpointStore::open_with_options(&path, &key, false, false).expect("open");
        assert!(store.should_skip("cs:same"));
        assert!(store.should_skip("cs:rerun"));
        for stale in ["cs:rebuilt", "cs:legacy"] {
            assert!(!store.should_skip(stale), "{stale}");
            assert!(store.get(stale).is_none(), "{stale}");
        }
        assert_eq!((store.len(), store.stale_dropped()), (2, 2));

        store.record(rec("cs:legacy")).expect("rerun a dropped record");
        drop(store);
        let reopened = CheckpointStore::open_with_options(&path, &key, false, false).expect("reopen");
        let _ = std::fs::remove_file(&path);
        assert!(reopened.should_skip("cs:legacy"));
        assert_eq!((reopened.len(), reopened.stale_dropped()), (3, 1));
    }

    #[test]
    fn stale_warning_states_the_count_and_each_reason() {
        let path = Path::new("progress.jsonl");
        assert_eq!(stale_warning(path, &BTreeMap::new()), None);
        let stale = [
            ("a".to_owned(), StaleReason::NoKey),
            ("b".to_owned(), StaleReason::Binary),
            ("c".to_owned(), StaleReason::Binary),
        ];
        let warning = stale_warning(path, &stale.into()).unwrap();
        assert!(warning.contains("dropped 3 stale record(s)"), "{warning}");
        assert!(warning.contains("1 with no run key"), "{warning}");
        assert!(warning.contains("2 with another test binary"), "{warning}");
    }
}
