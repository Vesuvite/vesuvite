//! The denominator of a native run that never opened a GPU. Its kind keeps it from being read as an executed report.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use super::super::diff::SweepCaptureInfo;
use super::super::types::CaseId;
use super::bind::BindingNotes;
use super::report::{OracleTotals, RefusedOpcodes, SkipRecord, tally_opcodes, tally_skips};
use super::tier::{PlannedRewrite, RewrittenPlan};

pub const PLAN_REPORT_SCHEMA_VERSION: u32 = 3;
pub const PLAN_REPORT_KIND: &str = "pm4_oracle_plan_only_nothing_executed";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlannedCase {
    pub case_id: CaseId,
    /// 16 hex digits.
    pub shader_hash: String,
    pub dispatch_kind: String,
    /// The groups of each native dispatch; empty for a skipped case.
    pub groups: Vec<[u32; 3]>,
    pub skip: Option<SkipRecord>,
    pub binding: Option<BindingNotes>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanReport {
    pub schema_version: u32,
    pub report_kind: String,
    pub captures: Vec<SweepCaptureInfo>,
    pub shader_catalog_sha256: String,
    pub only_filters: Vec<String>,
    pub totals: OracleTotals,
    /// Cases a native run would submit.
    pub bindable: usize,
    pub skip_counts: BTreeMap<String, usize>,
    pub refused_opcodes: RefusedOpcodes,
    pub distinct_shaders: BTreeSet<String>,
    pub distinct_bindable_shaders: BTreeSet<String>,
    /// Translation or attestation failures that name no captured case.
    pub unattributed_hard_failures: Vec<String>,
    pub cases: Vec<PlannedCase>,
    /// The second tier, which no number above counts.
    pub rewritten_mad: RewrittenPlan,
}

/// The skips of one tier that keep a native run from passing whatever it computes.
pub(super) fn failing_skips(skip_counts: &BTreeMap<String, usize>) -> impl Iterator<Item = String> {
    ["translation_failed", "replay_plan"].into_iter().filter_map(|k| skip_counts.get(k).map(|n| format!("{n} {k} case(s)")))
}

/// The skipped cases of one tier by reason, then its bindable ones.
pub(super) fn write_plan_cases<'a>(out: &mut String, cases: impl Iterator<Item = &'a PlannedCase> + Clone) {
    let skips = || cases.clone().filter_map(|c| c.skip.as_ref());
    for (reason, opcodes) in tally_opcodes(skips()) {
        let _ = writeln!(out, "first refused instruction, {reason}: {opcodes:?}");
    }
    for (reason, n) in tally_skips(skips()) {
        let _ = writeln!(out, "skipped {reason}: {n}");
        for (c, s) in cases.clone().filter_map(|c| Some((c, c.skip.as_ref()?))).filter(|(_, s)| s.reason == reason) {
            let _ = writeln!(out, "  {}: {}", c.case_id, s.detail);
        }
    }
    let bound = || cases.clone().filter_map(|c| Some((c, c.binding.as_ref()?)));
    let nulls = bound().filter(|(_, b)| !b.null_views.is_empty()).count();
    let _ = writeln!(out, "bindable cases with a null view the capture does not prove, whose agreement will be no pass: {nulls}");
    for (c, b) in bound() {
        let _ = writeln!(out, "bindable {} shader={} {} {:?} {b:?}", c.case_id, c.shader_hash, c.dispatch_kind, c.groups);
    }
}

impl PlanReport {
    /// Refuses cases that do not add up to `totals`, and a second tier that is not exactly their candidates.
    pub fn new(
        captures: Vec<SweepCaptureInfo>,
        shader_catalog_sha256: String,
        only_filters: Vec<String>,
        totals: OracleTotals,
        cases: Vec<PlannedCase>,
        rewritten_mad: Vec<PlannedRewrite>,
    ) -> Result<Self, String> {
        let skips = || cases.iter().filter_map(|c| c.skip.as_ref());
        let hashes = |bindable: bool| {
            cases.iter().filter(|c| !bindable || c.skip.is_none()).map(|c| c.shader_hash.clone()).collect::<BTreeSet<_>>()
        };
        let skip_counts = tally_skips(skips());
        let not_admitted: usize = ["not_admitted", "translation_failed"].iter().filter_map(|k| skip_counts.get(*k)).sum();
        let distinct: BTreeSet<_> = cases.iter().map(|c| &c.case_id).collect();
        if cases.len() != totals.total_compute || distinct.len() != cases.len() || totals.eligible + not_admitted != cases.len() {
            return Err(format!("{} cases ({} distinct, {not_admitted} not admitted) for {totals:?}", cases.len(), distinct.len()));
        }
        let rewritten_mad = RewrittenPlan::new(&cases, rewritten_mad)?;
        Ok(Self {
            schema_version: PLAN_REPORT_SCHEMA_VERSION,
            report_kind: PLAN_REPORT_KIND.to_owned(),
            captures,
            shader_catalog_sha256,
            only_filters,
            totals,
            bindable: cases.iter().filter(|c| c.skip.is_none()).count(),
            refused_opcodes: tally_opcodes(skips()),
            skip_counts,
            distinct_shaders: hashes(false),
            distinct_bindable_shaders: hashes(true),
            unattributed_hard_failures: Vec::new(),
            cases,
            rewritten_mad,
        })
    }

    pub fn with_unattributed_hard_failures(mut self, failures: Vec<String>) -> Self {
        self.unattributed_hard_failures = failures;
        self
    }

    /// Why a native run of this plan could not pass whatever it computes.
    pub fn failure_reasons(&self) -> Vec<String> {
        let unattributed = self.unattributed_hard_failures.iter().map(|e| format!("hard failure of no known case: {e}"));
        failing_skips(&self.skip_counts).chain(unattributed).chain(self.rewritten_mad.failure_reasons()).collect()
    }

    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let OracleTotals { total_samples, total_compute, eligible } = self.totals;
        let _ = writeln!(out, "=== PLAN ONLY: no GPU was opened and nothing ran ({} v{}) ===", self.report_kind, self.schema_version);
        for c in &self.captures {
            let _ = writeln!(out, "capture {} = {} (sha256={}, {} samples)", c.tag, c.path, c.sha256, c.samples);
        }
        let _ = writeln!(out, "samples: total={total_samples} compute={total_compute} admitted={eligible} bindable={}", self.bindable);
        let _ = writeln!(
            out,
            "distinct compute shaders: {} captured, {} bindable",
            self.distinct_shaders.len(),
            self.distinct_bindable_shaders.len()
        );
        write_plan_cases(&mut out, self.cases.iter());
        self.rewritten_mad.write_summary(&mut out);
        for r in self.failure_reasons() {
            let _ = writeln!(out, "FAILURE: {r}");
        }
        out
    }
}
