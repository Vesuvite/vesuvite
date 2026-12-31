use crate::device::DeviceId;
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct GpuProfile {
    pub id: DeviceId,
    pub mesh_shader: bool,
    pub wave_modes: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum StageBucket {
    MsPair,
    VsPair,
    MsSingle,
    VsSingle,
    PsSingle,
}

impl StageBucket {
    pub fn is_mesh(self) -> bool {
        matches!(self, Self::MsPair | Self::MsSingle)
    }

    pub fn is_single_stage(self) -> bool {
        matches!(self, Self::MsSingle | Self::VsSingle | Self::PsSingle)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::MsPair => "Ms+Ps",
            Self::VsPair => "Vs+Ps",
            Self::MsSingle => "Ms",
            Self::VsSingle => "Vs",
            Self::PsSingle => "Ps",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SkipReason {
    MissingMeshShaderExt,
    UnsupportedDeviceCapability,
    DepthCompareSamplerHeap,
    VsFetchOrSubgroupPin,
    RayTracingStructures,
    NonStaticSampler,
    TableIsolationUnproven,
    ZeroCoverage,
    Unexpected(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrepError {
    Excluded { reason: SkipReason, detail: String },
    Failed(String),
}

impl PrepError {
    pub fn excluded(reason: SkipReason, detail: impl Into<String>) -> Self {
        Self::Excluded {
            reason,
            detail: detail.into(),
        }
    }

    pub fn failed(detail: impl Into<String>) -> Self {
        Self::Failed(detail.into())
    }
}

impl std::fmt::Display for PrepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Excluded { reason, detail } => write!(f, "{}: {detail}", reason.label()),
            Self::Failed(detail) => f.write_str(detail),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Admission {
    pub failures: Vec<String>,
    pub exclusions: BTreeMap<SkipReason, Vec<String>>,
}

impl Admission {
    pub fn fail(&mut self, detail: impl Into<String>) {
        self.failures.push(detail.into());
    }

    pub fn exclude(&mut self, reason: SkipReason, detail: impl Into<String>) {
        let detail = detail.into();
        let entry = self.exclusions.entry(reason).or_default();
        if !entry.contains(&detail) {
            entry.push(detail);
        }
    }

    pub fn merge(&mut self, other: Self) {
        self.failures.extend(other.failures);
        for (reason, details) in other.exclusions {
            for d in details {
                self.exclude(reason.clone(), d);
            }
        }
    }

    pub fn absorb<T>(&mut self, res: Result<T, PrepError>) -> Option<T> {
        match res {
            Ok(v) => return Some(v),
            Err(PrepError::Failed(detail)) => self.fail(detail),
            Err(PrepError::Excluded { reason, detail }) => self.exclude(reason, detail),
        }
        None
    }

    pub fn format_exclusions(&self) -> String {
        if self.exclusions.is_empty() {
            return "admitted".into();
        }
        self.exclusions
            .iter()
            .map(|(r, ds)| format!("{} ({})", r.label(), ds.join("; ")))
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub fn merge_wave_pair(&mut self, label: &str, w32: Self, w64: Self) {
        if !w32.failures.is_empty() || !w64.failures.is_empty() {
            for f in w32.failures {
                self.fail(format!("{label} wave32: {f}"));
            }
            for f in w64.failures {
                self.fail(format!("{label} wave64: {f}"));
            }
            return;
        }
        let r32: Vec<&SkipReason> = w32.exclusions.keys().collect();
        let r64: Vec<&SkipReason> = w64.exclusions.keys().collect();
        if r32 != r64 {
            self.fail(format!(
                "{label} asymmetric wave exclusion: wave32=[{}] vs wave64=[{}]",
                w32.format_exclusions(),
                w64.format_exclusions()
            ));
            return;
        }
        for (reason, d32) in w32.exclusions {
            let d64 = &w64.exclusions[&reason];
            let s32 = d32.join("; ");
            let s64 = d64.join("; ");
            let detail = if s32 == s64 {
                s32
            } else {
                format!("wave32={s32}; wave64={s64}")
            };
            self.exclude(reason, detail);
        }
    }

    pub fn into_result(self) -> Result<(), PrepError> {
        if !self.failures.is_empty() {
            return Err(PrepError::failed(self.failures.join("; ")));
        }
        let mut iter = self.exclusions.into_iter();
        if let Some((reason, details)) = iter.next() {
            let mut parts = vec![details.join("; ")];
            for (extra_reason, extra_details) in iter {
                parts.push(format!(
                    "{}: {}",
                    extra_reason.label(),
                    extra_details.join("; ")
                ));
            }
            return Err(PrepError::excluded(reason, parts.join("; ")));
        }
        Ok(())
    }
}

impl SkipReason {
    pub fn is_allowed(&self, gpu: &GpuProfile, bucket: StageBucket) -> bool {
        match self {
            Self::MissingMeshShaderExt => bucket.is_mesh() && !gpu.mesh_shader,
            Self::UnsupportedDeviceCapability
            | Self::DepthCompareSamplerHeap
            | Self::RayTracingStructures
            | Self::NonStaticSampler
            | Self::TableIsolationUnproven => true,
            Self::VsFetchOrSubgroupPin => {
                matches!(bucket, StageBucket::VsPair | StageBucket::VsSingle)
            }
            Self::ZeroCoverage | Self::Unexpected(_) => false,
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::MissingMeshShaderExt => "missing_mesh_shader_ext".into(),
            Self::UnsupportedDeviceCapability => "unsupported_device_cap".into(),
            Self::DepthCompareSamplerHeap => "depth_compare_sampler_heap".into(),
            Self::VsFetchOrSubgroupPin => "vs_fetch_or_subgroup_pin".into(),
            Self::RayTracingStructures => "ray_tracing_structures".into(),
            Self::NonStaticSampler => "non_static_sampler".into(),
            Self::TableIsolationUnproven => "table_isolation_unproven".into(),
            Self::ZeroCoverage => "zero_coverage".into(),
            Self::Unexpected(why) => format!("unexpected({why})"),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BucketLedger {
    pub expected: usize,
    pub executed: usize,
    pub compared: usize,
    pub zero_coverage: usize,
    pub skipped: usize,
    pub failed: usize,
    pub pre_draw_failed: usize,
    pub pixel_compared: usize,
    pub stage_tap_compared: usize,
    pub skips: BTreeMap<SkipReason, usize>,
}

impl BucketLedger {
    fn add_assign(&mut self, other: &Self) {
        self.expected += other.expected;
        self.executed += other.executed;
        self.compared += other.compared;
        self.zero_coverage += other.zero_coverage;
        self.skipped += other.skipped;
        self.failed += other.failed;
        self.pre_draw_failed += other.pre_draw_failed;
        self.pixel_compared += other.pixel_compared;
        self.stage_tap_compared += other.stage_tap_compared;
        for (reason, &count) in &other.skips {
            *self.skips.entry(reason.clone()).or_default() += count;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailureRecord {
    pub gpu: String,
    pub bucket: StageBucket,
    pub label: String,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuLedger {
    pub profile: GpuProfile,
    pub buckets: BTreeMap<StageBucket, BucketLedger>,
    pub failures: Vec<FailureRecord>,
}

impl GpuLedger {
    pub fn totals(&self) -> BucketLedger {
        let mut total = BucketLedger::default();
        for b in self.buckets.values() {
            total.add_assign(b);
        }
        total
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OracleLedger {
    pub gpus: Vec<GpuLedger>,
}

impl OracleLedger {
    pub fn new(profiles: Vec<GpuProfile>) -> Self {
        Self {
            gpus: profiles
                .into_iter()
                .map(|profile| GpuLedger {
                    profile,
                    buckets: BTreeMap::new(),
                    failures: Vec::new(),
                })
                .collect(),
        }
    }

    pub fn set_expected(&mut self, bucket: StageBucket, expected: usize) {
        for gpu in &mut self.gpus {
            gpu.buckets.entry(bucket).or_default().expected = expected;
        }
    }

    pub fn add_expected(&mut self, bucket: StageBucket, delta: usize) {
        for gpu in &mut self.gpus {
            gpu.buckets.entry(bucket).or_default().expected += delta;
        }
    }

    pub fn record_compared(
        &mut self,
        gpu_index: usize,
        bucket: StageBucket,
        pixel: bool,
        stage_tap: bool,
    ) {
        let b = self.gpus[gpu_index].buckets.entry(bucket).or_default();
        b.executed += 1;
        b.compared += 1;
        if pixel {
            b.pixel_compared += 1;
        }
        if stage_tap {
            b.stage_tap_compared += 1;
        }
    }

    pub fn record_compared_all(&mut self, bucket: StageBucket, pixel: bool, stage_tap: bool) {
        for i in 0..self.gpus.len() {
            self.record_compared(i, bucket, pixel, stage_tap);
        }
    }

    pub fn record_zero_coverage(&mut self, gpu_index: usize, bucket: StageBucket) {
        let b = self.gpus[gpu_index].buckets.entry(bucket).or_default();
        b.executed += 1;
        b.zero_coverage += 1;
    }

    pub fn record_zero_coverage_all(&mut self, bucket: StageBucket) {
        for i in 0..self.gpus.len() {
            self.record_zero_coverage(i, bucket);
        }
    }

    pub fn record_skipped(&mut self, gpu_index: usize, bucket: StageBucket, reason: SkipReason) {
        let b = self.gpus[gpu_index].buckets.entry(bucket).or_default();
        b.skipped += 1;
        *b.skips.entry(reason).or_default() += 1;
    }

    pub fn record_skipped_all(&mut self, bucket: StageBucket, reason: SkipReason) {
        for i in 0..self.gpus.len() {
            self.record_skipped(i, bucket, reason.clone());
        }
    }

    pub fn record_failed(
        &mut self,
        gpu_index: usize,
        bucket: StageBucket,
        label: impl Into<String>,
        detail: impl Into<String>,
    ) {
        let gpu = &mut self.gpus[gpu_index];
        let b = gpu.buckets.entry(bucket).or_default();
        b.executed += 1;
        b.failed += 1;
        gpu.failures.push(FailureRecord {
            gpu: gpu.profile.id.name.clone(),
            bucket,
            label: label.into(),
            detail: detail.into(),
        });
    }

    pub fn record_failed_all(
        &mut self,
        bucket: StageBucket,
        label: impl Into<String>,
        detail: impl Into<String>,
    ) {
        let label = label.into();
        let detail = detail.into();
        for i in 0..self.gpus.len() {
            self.record_failed(i, bucket, label.clone(), detail.clone());
        }
    }

    pub fn record_pre_draw_failed(
        &mut self,
        gpu_index: usize,
        bucket: StageBucket,
        label: impl Into<String>,
        detail: impl Into<String>,
    ) {
        let gpu = &mut self.gpus[gpu_index];
        let b = gpu.buckets.entry(bucket).or_default();
        b.pre_draw_failed += 1;
        gpu.failures.push(FailureRecord {
            gpu: gpu.profile.id.name.clone(),
            bucket,
            label: label.into(),
            detail: detail.into(),
        });
    }

    pub fn record_pre_draw_failed_all(
        &mut self,
        bucket: StageBucket,
        label: impl Into<String>,
        detail: impl Into<String>,
    ) {
        let label = label.into();
        let detail = detail.into();
        for i in 0..self.gpus.len() {
            self.record_pre_draw_failed(i, bucket, label.clone(), detail.clone());
        }
    }

    pub fn validate(&self, required_buckets: &[StageBucket]) -> Vec<String> {
        let mut errors = Vec::new();
        if self.gpus.is_empty() {
            errors.push("accounting ledger has no GPUs".into());
            return errors;
        }
        for gpu in &self.gpus {
            let name = &gpu.profile.id.name;
            for (&bucket, b) in &gpu.buckets {
                if b.executed + b.skipped + b.pre_draw_failed != b.expected {
                    errors.push(format!(
                        "[{name}] {}: accounting mismatch executed({}) + skipped({}) + pre_draw_failed({}) != expected({})",
                        bucket.label(),
                        b.executed,
                        b.skipped,
                        b.pre_draw_failed,
                        b.expected
                    ));
                }
                if b.compared + b.zero_coverage + b.failed != b.executed {
                    errors.push(format!(
                        "[{name}] {}: execution accounting mismatch compared({}) + zero_coverage({}) + failed({}) != executed({})",
                        bucket.label(),
                        b.compared,
                        b.zero_coverage,
                        b.failed,
                        b.executed
                    ));
                }
                if b.zero_coverage > 0 && !bucket.is_single_stage() {
                    errors.push(format!(
                        "[{name}] {}: {} zero-coverage draw(s) are not allowed outside single-stage sweeps",
                        bucket.label(),
                        b.zero_coverage
                    ));
                }
                let skip_sum: usize = b.skips.values().sum();
                if skip_sum != b.skipped {
                    errors.push(format!(
                        "[{name}] {}: skip breakdown sum({}) != skipped({})",
                        bucket.label(),
                        skip_sum,
                        b.skipped
                    ));
                }
                for (reason, &count) in &b.skips {
                    if count > 0 && !reason.is_allowed(&gpu.profile, bucket) {
                        errors.push(format!(
                            "[{name}] {}: unexpected skip {} x{count} (mesh_shader={})",
                            bucket.label(),
                            reason.label(),
                            gpu.profile.mesh_shader
                        ));
                    }
                }
                if b.failed + b.pre_draw_failed > 0 && gpu.failures.iter().all(|f| f.bucket != bucket)
                {
                    errors.push(format!(
                        "[{name}] {}: {} failed draw(s) without failure details",
                        bucket.label(),
                        b.failed + b.pre_draw_failed
                    ));
                }
            }
            let total = gpu.totals();
            if total.executed + total.skipped + total.pre_draw_failed != total.expected {
                errors.push(format!(
                    "[{name}] OVERALL: accounting mismatch executed({}) + skipped({}) + pre_draw_failed({}) != expected({})",
                    total.executed, total.skipped, total.pre_draw_failed, total.expected
                ));
            }
            for &req in required_buckets {
                let applicable = !req.is_mesh() || gpu.profile.mesh_shader;
                if !applicable {
                    continue;
                }
                let compared = gpu.buckets.get(&req).map_or(0, |b| b.compared);
                if compared == 0 {
                    errors.push(format!(
                        "[{name}] {}: 0 compared draws on applicable GPU (mesh_shader={})",
                        req.label(),
                        gpu.profile.mesh_shader
                    ));
                }
            }
            for f in &gpu.failures {
                errors.push(format!(
                    "[{}] {} {}: {}",
                    f.gpu,
                    f.bucket.label(),
                    f.label,
                    f.detail
                ));
            }
        }
        errors
    }

    pub fn format_report(&self) -> String {
        let mut lines = vec!["=== Per-GPU Accounting Ledger ===".to_string()];
        for gpu in &self.gpus {
            lines.push(format!(
                "GPU[{}] {} (mesh_shader={}, waves={:?}):",
                gpu.profile.id.index,
                gpu.profile.id.name,
                gpu.profile.mesh_shader,
                gpu.profile.wave_modes
            ));
            for (&bucket, b) in &gpu.buckets {
                let skips = if b.skips.is_empty() {
                    "none".to_string()
                } else {
                    b.skips
                        .iter()
                        .map(|(r, c)| format!("{}={c}", r.label()))
                        .collect::<Vec<_>>()
                        .join(",")
                };
                lines.push(format!(
                    "  {:<7}: expected={} executed={} compared={} (pixel={}, stage_tap={}) zero_cov={} skipped={} failed={} pre_draw_failed={} skips=[{skips}]",
                    bucket.label(),
                    b.expected,
                    b.executed,
                    b.compared,
                    b.pixel_compared,
                    b.stage_tap_compared,
                    b.zero_coverage,
                    b.skipped,
                    b.failed,
                    b.pre_draw_failed
                ));
            }
            let t = gpu.totals();
            lines.push(format!(
                "  OVERALL: expected={} executed={} compared={} (pixel={}, stage_tap={}) zero_cov={} skipped={} failed={} pre_draw_failed={}",
                t.expected,
                t.executed,
                t.compared,
                t.pixel_compared,
                t.stage_tap_compared,
                t.zero_coverage,
                t.skipped,
                t.failed,
                t.pre_draw_failed
            ));
        }
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(index: usize, name: &str, mesh_shader: bool, waves: &[u32]) -> GpuProfile {
        GpuProfile {
            id: DeviceId {
                index,
                uuid: [index as u8 + 1; 16],
                name: name.into(),
            },
            mesh_shader,
            wave_modes: waves.to_vec(),
        }
    }

    #[test]
    fn ledger_passes_valid_dual_gpu_run_and_formats_report() {
        let mut ledger = OracleLedger::new(vec![
            profile(0, "RTX 4090", true, &[32]),
            profile(1, "RADV", true, &[64, 32]),
        ]);
        ledger.set_expected(StageBucket::MsPair, 4);
        ledger.set_expected(StageBucket::VsPair, 3);
        ledger.record_compared_all(StageBucket::MsPair, false, true);
        ledger.record_compared_all(StageBucket::MsPair, true, true);
        ledger.record_skipped_all(StageBucket::MsPair, SkipReason::DepthCompareSamplerHeap);
        ledger.record_skipped_all(StageBucket::MsPair, SkipReason::UnsupportedDeviceCapability);
        ledger.record_compared_all(StageBucket::VsPair, true, true);
        ledger.record_compared_all(StageBucket::VsPair, false, true);
        ledger.record_skipped_all(StageBucket::VsPair, SkipReason::VsFetchOrSubgroupPin);

        assert_eq!(
            ledger.validate(&[StageBucket::MsPair, StageBucket::VsPair]),
            Vec::<String>::new()
        );
        let report = ledger.format_report();
        assert!(report.contains("RTX 4090"), "{report}");
        assert!(report.contains("RADV"), "{report}");
        assert!(report.contains("Ms+Ps"), "{report}");
        assert!(report.contains("Vs+Ps"), "{report}");
        assert!(
            report.contains("OVERALL: expected=7 executed=4 compared=4 (pixel=2, stage_tap=4) zero_cov=0 skipped=3 failed=0 pre_draw_failed=0"),
            "{report}"
        );
    }

    #[test]
    fn ledger_rejects_zero_compared_mesh_or_vertex_pairs_on_capable_gpu() {
        let mut ms_zero = OracleLedger::new(vec![profile(0, "RTX 4090", true, &[32])]);
        ms_zero.set_expected(StageBucket::MsPair, 2);
        ms_zero.set_expected(StageBucket::VsPair, 1);
        ms_zero.record_skipped_all(StageBucket::MsPair, SkipReason::DepthCompareSamplerHeap);
        ms_zero.record_skipped_all(StageBucket::MsPair, SkipReason::UnsupportedDeviceCapability);
        ms_zero.record_compared_all(StageBucket::VsPair, false, true);
        let errs = ms_zero.validate(&[StageBucket::MsPair, StageBucket::VsPair]);
        assert!(
            errs.iter().any(|e| e.contains("Ms+Ps: 0 compared draws")),
            "{errs:?}"
        );

        let mut vs_zero = OracleLedger::new(vec![profile(0, "RADV", true, &[64, 32])]);
        vs_zero.set_expected(StageBucket::MsPair, 1);
        vs_zero.set_expected(StageBucket::VsPair, 1);
        vs_zero.record_compared_all(StageBucket::MsPair, false, true);
        vs_zero.record_skipped_all(StageBucket::VsPair, SkipReason::VsFetchOrSubgroupPin);
        let errs = vs_zero.validate(&[StageBucket::MsPair, StageBucket::VsPair]);
        assert!(
            errs.iter().any(|e| e.contains("Vs+Ps: 0 compared draws")),
            "{errs:?}"
        );
    }

    #[test]
    fn ledger_allows_missing_mesh_ext_only_on_non_mesh_gpu_and_still_requires_vs() {
        let mut non_mesh = OracleLedger::new(vec![profile(0, "LegacyGPU", false, &[32])]);
        non_mesh.set_expected(StageBucket::MsPair, 2);
        non_mesh.set_expected(StageBucket::VsPair, 1);
        non_mesh.record_skipped_all(StageBucket::MsPair, SkipReason::MissingMeshShaderExt);
        non_mesh.record_skipped_all(StageBucket::MsPair, SkipReason::MissingMeshShaderExt);
        non_mesh.record_compared_all(StageBucket::VsPair, false, true);
        assert_eq!(
            non_mesh.validate(&[StageBucket::MsPair, StageBucket::VsPair]),
            Vec::<String>::new()
        );

        let mut bad_vs = OracleLedger::new(vec![profile(0, "LegacyGPU", false, &[32])]);
        bad_vs.set_expected(StageBucket::VsPair, 1);
        bad_vs.record_skipped_all(StageBucket::VsPair, SkipReason::MissingMeshShaderExt);
        let errs = bad_vs.validate(&[StageBucket::VsPair]);
        assert!(errs.iter().any(|e| e.contains("unexpected skip missing_mesh_shader_ext")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("Vs+Ps: 0 compared draws")), "{errs:?}");

        let mut capable_bad = OracleLedger::new(vec![profile(0, "RTX 4090", true, &[32])]);
        capable_bad.set_expected(StageBucket::MsPair, 1);
        capable_bad.record_skipped_all(StageBucket::MsPair, SkipReason::MissingMeshShaderExt);
        let errs = capable_bad.validate(&[StageBucket::MsPair]);
        assert!(
            errs.iter().any(|e| e.contains("unexpected skip missing_mesh_shader_ext")),
            "{errs:?}"
        );
        assert!(errs.iter().any(|e| e.contains("Ms+Ps: 0 compared draws")), "{errs:?}");
    }

    #[test]
    fn ledger_rejects_accounting_sum_mismatch_unexpected_skips_and_failures() {
        let mut sum_bad = OracleLedger::new(vec![profile(0, "RTX 4090", true, &[32])]);
        sum_bad.set_expected(StageBucket::MsPair, 3);
        sum_bad.record_compared_all(StageBucket::MsPair, false, true);
        sum_bad.record_skipped_all(StageBucket::MsPair, SkipReason::DepthCompareSamplerHeap);
        let errs = sum_bad.validate(&[StageBucket::MsPair]);
        assert!(
            errs.iter().any(|e| e.contains("accounting mismatch executed(1) + skipped(1) + pre_draw_failed(0) != expected(3)")),
            "{errs:?}"
        );

        for bad_skip in [
            SkipReason::ZeroCoverage,
            SkipReason::Unexpected("boom".into()),
            SkipReason::VsFetchOrSubgroupPin,
        ] {
            let mut l = OracleLedger::new(vec![profile(0, "RADV", true, &[64, 32])]);
            l.set_expected(StageBucket::MsPair, 2);
            l.record_compared_all(StageBucket::MsPair, false, true);
            l.record_skipped_all(StageBucket::MsPair, bad_skip.clone());
            let errs = l.validate(&[StageBucket::MsPair]);
            assert!(
                errs.iter().any(|e| e.contains("unexpected skip")),
                "bad_skip={bad_skip:?}: {errs:?}"
            );
        }

        let mut failed = OracleLedger::new(vec![profile(0, "RTX 4090", true, &[32])]);
        failed.set_expected(StageBucket::MsPair, 2);
        failed.record_compared_all(StageBucket::MsPair, false, true);
        failed.record_failed_all(
            StageBucket::MsPair,
            "first a6a6702e5c2a8ba9 + pixel 43fc2af1f70920f1",
            "VENDOR SPLIT stage_tap=[Position[row=0].x0=3f800000/3f800001/3f800001]",
        );
        let errs = failed.validate(&[StageBucket::MsPair]);
        assert!(
            errs.iter().any(|e| e.contains("RTX 4090") && e.contains("a6a6702e5c2a8ba9") && e.contains("VENDOR SPLIT")),
            "{errs:?}"
        );
    }

    #[test]
    fn ledger_tracks_radv_only_seed_probe_failure_and_single_stage_zero_coverage() {
        let mut l = OracleLedger::new(vec![
            profile(0, "RTX 4090", true, &[32]),
            profile(1, "RADV", true, &[64, 32]),
        ]);
        l.set_expected(StageBucket::MsPair, 2);
        l.record_compared_all(StageBucket::MsPair, true, true);
        l.record_failed(1, StageBucket::MsPair, "pair B", "RADV seed probe failed");
        l.record_pre_draw_failed(0, StageBucket::MsPair, "pair B", "not executed on RTX");
        let rtx = &l.gpus[0].buckets[&StageBucket::MsPair];
        let radv = &l.gpus[1].buckets[&StageBucket::MsPair];
        assert_eq!((rtx.executed, rtx.failed, rtx.pre_draw_failed), (1, 0, 1));
        assert_eq!((radv.executed, radv.failed, radv.pre_draw_failed), (2, 1, 0));
        let errs = l.validate(&[StageBucket::MsPair]);
        assert!(!errs.iter().any(|e| e.contains("accounting mismatch")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("RADV seed probe failed")), "{errs:?}");

        let mut single = OracleLedger::new(vec![profile(0, "RTX 4090", true, &[32])]);
        single.set_expected(StageBucket::PsSingle, 2);
        single.record_zero_coverage_all(StageBucket::PsSingle);
        single.record_compared_all(StageBucket::PsSingle, true, false);
        let b = &single.gpus[0].buckets[&StageBucket::PsSingle];
        assert_eq!((b.executed, b.zero_coverage, b.skipped, b.compared), (2, 1, 0, 1));
        assert_eq!(single.validate(&[StageBucket::PsSingle]), Vec::<String>::new());

        let mut pair_zero = OracleLedger::new(vec![profile(0, "RTX 4090", true, &[32])]);
        pair_zero.set_expected(StageBucket::MsPair, 2);
        pair_zero.record_zero_coverage_all(StageBucket::MsPair);
        pair_zero.record_compared_all(StageBucket::MsPair, true, true);
        let errs = pair_zero.validate(&[StageBucket::MsPair]);
        assert!(errs.iter().any(|e| e.contains("zero-coverage draw(s) are not allowed")), "{errs:?}");
    }
}
