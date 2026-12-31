use std::fmt::Write;

use serde::Serialize;
use vesuvite_perf_format::ReadCapture;
use vesuvite_perf_format::v1::RunHeader;

const BREADCRUMB_ENV_FLAGS: [&str; 2] = ["VSV_VK_BREADCRUMBS", "VSV_D3D12_DRED"];

#[derive(Debug, Clone, Default, Serialize)]
pub struct HeaderSummary {
    pub git_commit: String,
    pub gpu_name: String,
    pub driver_version: String,
    pub vulkan_version: String,
    pub os: String,
    pub arch: String,
    pub card_budget_mb: u32,
    pub placed_arenas: bool,
    pub card_times: bool,
    pub display_mode: String,
    pub start_unix_ms: u64,
    pub build_profile: String,
    pub finished: bool,
    pub truncated: bool,
    pub dropped_messages: u64,
    pub stop_reason: String,
    pub salvaged_fields: usize,
    pub capture_inputs: bool,
    pub capture_inputs_filter: Vec<String>,
    pub breadcrumbs: bool,
    pub cpu_profile: bool,
    pub cpu_profile_hz: u32,
}

impl HeaderSummary {
    pub(crate) fn new(read: &ReadCapture) -> Self {
        let hdr = merge_headers(&read.capture.headers);
        let footer = read.capture.footers.last();
        let inputs = hdr.pipeline_inputs.as_ref().filter(|p| p.enabled);
        Self {
            capture_inputs: inputs.is_some(),
            capture_inputs_filter: inputs.map(|p| p.hash_filter.clone()).unwrap_or_default(),
            breadcrumbs: hdr.breadcrumbs || breadcrumbs_from_env(&hdr),
            cpu_profile: hdr.cpu_profile,
            cpu_profile_hz: hdr.cpu_profile_hz,
            git_commit: hdr.git_commit,
            gpu_name: hdr.gpu_name,
            driver_version: hdr.driver_version,
            vulkan_version: hdr.vulkan_version,
            os: hdr.os,
            arch: hdr.arch,
            card_budget_mb: hdr.card_budget_mb,
            placed_arenas: hdr.placed_arenas,
            card_times: hdr.card_times,
            display_mode: hdr.display_mode,
            start_unix_ms: hdr.start_unix_ms,
            build_profile: hdr.build_profile,
            finished: read.finished,
            truncated: read.truncated,
            dropped_messages: footer.map_or(0, |f| f.dropped_messages),
            stop_reason: footer.map(|f| f.stop_reason.clone()).unwrap_or_default(),
            salvaged_fields: read.salvaged_fields,
        }
    }

    /// Capture modes as name and value, in the order the Flags line shows them.
    fn modes(&self) -> [(&'static str, String); 4] {
        let mut inputs = self.capture_inputs.to_string();
        if !self.capture_inputs_filter.is_empty() {
            let _ = write!(inputs, " (filter: {})", self.capture_inputs_filter.join(", "));
        }
        let mut cpu = self.cpu_profile.to_string();
        if self.cpu_profile && self.cpu_profile_hz > 0 {
            let _ = write!(cpu, " ({} Hz)", self.cpu_profile_hz);
        }
        [
            ("card_times", self.card_times.to_string()),
            ("capture_inputs", inputs),
            ("breadcrumbs", self.breadcrumbs.to_string()),
            ("cpu_profile", cpu),
        ]
    }

    pub(crate) fn flags_text(&self) -> String {
        let mut out = format!(
            "card_budget_mb={}  placed_arenas={}",
            self.card_budget_mb, self.placed_arenas
        );
        for (name, value) in self.modes() {
            let _ = write!(out, "  {name}={value}");
        }
        out
    }

    pub(crate) fn forensics_warning(&self) -> Option<String> {
        let on: Vec<&str> = [
            (self.capture_inputs, "capture_inputs"),
            (self.breadcrumbs, "breadcrumbs"),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
        .collect();
        (!on.is_empty()).then(|| {
            format!(
                "forensics capture ({}): its frame times are not a clean perf measurement",
                on.join(", ")
            )
        })
    }

    pub(crate) fn ledger_flags(&self) -> Vec<String> {
        let mut flags = Vec::new();
        if !self.display_mode.is_empty() {
            flags.push(self.display_mode.clone());
        }
        if self.card_budget_mb > 0 {
            flags.push(format!("`--card-budget={}`", self.card_budget_mb));
        }
        if self.placed_arenas {
            flags.push("`VSV_PLACED_ARENAS=1`".to_string());
        }
        if self.card_times {
            flags.push("`VSV_CARD_TIMES=1`".to_string());
        }
        if self.capture_inputs {
            flags.push(match self.capture_inputs_filter.len() {
                0 => "`capture_inputs`".to_string(),
                n => format!("`capture_inputs` ({n} hash filter)"),
            });
        }
        if self.breadcrumbs {
            flags.push("`breadcrumbs`".to_string());
        }
        if self.cpu_profile {
            flags.push(match self.cpu_profile_hz {
                0 => "`cpu_profile`".to_string(),
                hz => format!("`cpu_profile={hz}Hz`"),
            });
        }
        flags
    }
}

pub(crate) fn mode_mismatches(base: &HeaderSummary, cand: &HeaderSummary) -> Vec<String> {
    base.modes()
        .into_iter()
        .zip(cand.modes())
        .filter(|((_, b), (_, c))| b != c)
        .map(|((name, b), (_, c))| format!("{name} base={b} candidate={c}"))
        .collect()
}

// Only diagnostics builds compile breadcrumbs in; elsewhere the env flag did nothing.
fn breadcrumbs_from_env(hdr: &RunHeader) -> bool {
    hdr.build_profile == "diagnostics"
        && BREADCRUMB_ENV_FLAGS
            .iter()
            .any(|&name| hdr.env_flags.get(name).is_some_and(|v| v == "1"))
}

pub fn merge_headers(headers: &[RunHeader]) -> RunHeader {
    let mut merged = RunHeader::default();
    for h in headers {
        if !h.git_commit.is_empty() {
            merged.git_commit = h.git_commit.clone();
        }
        if !h.gpu_name.is_empty() {
            merged.gpu_name = h.gpu_name.clone();
        }
        if !h.driver_version.is_empty() {
            merged.driver_version = h.driver_version.clone();
        }
        if !h.vulkan_version.is_empty() {
            merged.vulkan_version = h.vulkan_version.clone();
        }
        if !h.os.is_empty() {
            merged.os = h.os.clone();
        }
        if !h.arch.is_empty() {
            merged.arch = h.arch.clone();
        }
        if h.card_budget_mb > 0 {
            merged.card_budget_mb = h.card_budget_mb;
        }
        if h.placed_arenas {
            merged.placed_arenas = true;
        }
        if h.card_times {
            merged.card_times = true;
        }
        if !h.display_mode.is_empty() {
            merged.display_mode = h.display_mode.clone();
        }
        if h.start_unix_ms > 0 {
            merged.start_unix_ms = h.start_unix_ms;
        }
        if !h.build_profile.is_empty() {
            merged.build_profile = h.build_profile.clone();
        }
        for (k, v) in &h.env_flags {
            merged.env_flags.insert(k.clone(), v.clone());
        }
        if let Some(pi) = &h.pipeline_inputs {
            merged.pipeline_inputs = Some(pi.clone());
        }
        if h.breadcrumbs {
            merged.breadcrumbs = true;
        }
        if h.cpu_profile {
            merged.cpu_profile = true;
        }
        if h.cpu_profile_hz > 0 {
            merged.cpu_profile_hz = h.cpu_profile_hz;
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use vesuvite_perf_format::StringTable;
    use vesuvite_perf_format::v1::{Capture, PipelineInputConfig};

    use super::*;

    fn summary(header: RunHeader) -> HeaderSummary {
        HeaderSummary::new(&ReadCapture {
            capture: Capture {
                headers: vec![header],
                ..Capture::default()
            },
            strings: StringTable::new(),
            truncated: false,
            finished: true,
            salvaged_fields: 0,
        })
    }

    #[test]
    fn merge_headers_carries_the_profiler_modes() {
        let on = RunHeader {
            breadcrumbs: true,
            cpu_profile: true,
            cpu_profile_hz: 997,
            ..RunHeader::default()
        };
        for headers in [
            [on.clone(), RunHeader::default()],
            [RunHeader::default(), on],
        ] {
            let merged = merge_headers(&headers);
            assert!(merged.breadcrumbs && merged.cpu_profile);
            assert_eq!(merged.cpu_profile_hz, 997);
        }
    }

    #[test]
    fn old_captures_derive_breadcrumbs_only_in_diagnostics_builds() {
        let old = |build: &str, flag: &str, value: &str| {
            summary(RunHeader {
                build_profile: build.into(),
                env_flags: [(flag.to_owned(), value.to_owned())].into(),
                ..RunHeader::default()
            })
            .breadcrumbs
        };
        assert!(old("diagnostics", "VSV_VK_BREADCRUMBS", "1"));
        assert!(old("diagnostics", "VSV_D3D12_DRED", "1"));
        assert!(!old("diagnostics", "VSV_VK_BREADCRUMBS", "0"));
        assert!(!old("diagnostics", "VSV_VK_STATS", "1"));
        assert!(!old("release", "VSV_VK_BREADCRUMBS", "1"));
        assert!(!old("", "VSV_D3D12_DRED", "1"));
    }

    #[test]
    fn disabled_pipeline_inputs_are_not_a_forensics_mode() {
        let off = summary(RunHeader {
            pipeline_inputs: Some(PipelineInputConfig {
                hash_filter: vec!["deadbeef".into()],
                ..PipelineInputConfig::default()
            }),
            ..RunHeader::default()
        });
        assert!(!off.capture_inputs && off.capture_inputs_filter.is_empty());
        assert_eq!(off.forensics_warning(), None);
    }

    #[test]
    fn merge_headers_projects_pipeline_inputs() {
        assert_eq!(merge_headers(&[]).pipeline_inputs, None);

        let cfg1 = PipelineInputConfig {
            enabled: true,
            max_samples_per_pipeline: 3,
            max_pass_bytes: 10 << 20,
            max_staging_pool_bytes: 64 << 20,
            max_host_backlog_bytes: 128 << 20,
            hash_filter: vec!["deadbeef".into(), "cafebabe".into()],
            pair_selection: String::new(),
        };
        let cfg2 = PipelineInputConfig {
            enabled: false,
            max_samples_per_pipeline: 8,
            max_pass_bytes: 20 << 20,
            max_staging_pool_bytes: 96 << 20,
            max_host_backlog_bytes: 256 << 20,
            hash_filter: vec!["01234567".into()],
            pair_selection: String::new(),
        };

        let h_with_cfg1 = RunHeader {
            pipeline_inputs: Some(cfg1.clone()),
            ..RunHeader::default()
        };
        let h_with_none = RunHeader::default();
        let h_with_cfg2 = RunHeader {
            pipeline_inputs: Some(cfg2.clone()),
            ..RunHeader::default()
        };

        let merged_single = merge_headers(std::slice::from_ref(&h_with_cfg1));
        assert_eq!(merged_single.pipeline_inputs, Some(cfg1.clone()));

        let merged_preserved = merge_headers(&[h_with_cfg1.clone(), h_with_none]);
        assert_eq!(merged_preserved.pipeline_inputs, Some(cfg1));

        let merged_override = merge_headers(&[h_with_cfg1, h_with_cfg2]);
        assert_eq!(merged_override.pipeline_inputs, Some(cfg2));
    }
}
