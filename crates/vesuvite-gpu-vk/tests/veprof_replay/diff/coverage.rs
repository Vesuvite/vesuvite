//! The part of a diff sweep's verdict that asks whether it tested anything: exclusions and inert cases.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::super::types::{CaseId, ExclusionReason};
use super::budget::{ExclusionBudget, exclusions_largest_first};
use super::{CaseDiffVerdict, DiffSweepReport};

const MAX_INERT_SHOWN: usize = 20;

impl DiffSweepReport {
    pub fn with_exclusion_budget(mut self, budget: ExclusionBudget) -> Self {
        self.exclusion_budget = budget;
        self
    }

    pub fn with_only_excluded_matches(mut self, matches: BTreeMap<ExclusionReason, Vec<CaseId>>) -> Self {
        self.only_excluded_matches = Some(matches);
        self
    }

    /// A full sweep answers for every exclusion, a filtered one for every excluded sample its filter names.
    pub(super) fn exclusion_failures(&self) -> Vec<String> {
        if self.only_filters.is_empty() {
            return self.exclusion_budget.violations(&self.admission_summary);
        }
        let Some(matched) = &self.only_excluded_matches else {
            return vec![format!("VSV_VEPROF_ONLY={:?} was never checked against the excluded samples", self.only_filters)];
        };
        matched
            .iter()
            .filter_map(|(reason, ids)| {
                let first = ids.first()?;
                Some(format!("VSV_VEPROF_ONLY={:?} matches {} sample(s) excluded for {reason}, first {first}", self.only_filters, ids.len()))
            })
            .collect()
    }

    pub(super) fn all_inert_failure(&self) -> Option<String> {
        let all = !self.cases.is_empty() && self.cases.iter().all(|c| c.verdict == CaseDiffVerdict::Inert);
        all.then(|| format!("all {} executed case(s) are inert: no target changed any output", self.cases.len()))
    }

    pub(super) fn write_admission(&self, out: &mut String) {
        let summary = &self.admission_summary;
        let admitted: usize = summary.admitted_by_stage_combo.values().sum();
        let excluded: usize = summary.excluded_by_reason.values().sum();
        let _ = writeln!(out, "admission: admitted {admitted}/{} excluded={excluded}", summary.total_samples);
        for (reason, count) in exclusions_largest_first(summary) {
            let _ = writeln!(out, "  excluded {reason}: {count} (budget {})", self.exclusion_budget.of(reason));
        }
        let budget = serde_json::to_string(&self.exclusion_budget).unwrap_or_else(|e| format!("unprintable: {e}"));
        let _ = writeln!(out, "declared exclusion budget: {budget} (unnamed reasons have budget 0)");
        if !self.only_filters.is_empty() {
            let _ = writeln!(
                out,
                "filtered diagnostic run: exclusions outside the filter do not fail it, and the budget does not excuse those inside it"
            );
        }
    }

    pub(super) fn write_inert(&self, out: &mut String) {
        let inert = self.cases.iter().filter(|c| c.verdict == CaseDiffVerdict::Inert);
        for c in inert.take(MAX_INERT_SHOWN) {
            let _ = writeln!(out, "  inert: {} ({}, {}): no target changed any output", c.case_id, c.stage_combo.as_str(), c.dispatch_kind);
        }
        if self.inert_cases > MAX_INERT_SHOWN {
            let _ = writeln!(out, "  inert: {} more in the JSON report", self.inert_cases - MAX_INERT_SHOWN);
        }
    }
}

#[cfg(test)]
#[path = "coverage_tests.rs"]
pub mod tests;
