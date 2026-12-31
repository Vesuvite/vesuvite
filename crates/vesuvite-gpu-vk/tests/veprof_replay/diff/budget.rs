//! How many captured samples of each exclusion reason a diff sweep may leave unreplayed: none, unless the run declares otherwise.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::super::types::{AdmissionSummaryManifest, ExclusionReason};

pub const ENV_VEPROF_EXCLUSION_BUDGET: &str = "VSV_VEPROF_EXCLUSION_BUDGET";

/// The declared budget per reason; a reason it does not name has budget zero.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ExclusionBudget(BTreeMap<ExclusionReason, usize>);

impl ExclusionBudget {
    pub fn from_process_env() -> Result<Self, String> {
        match std::env::var(ENV_VEPROF_EXCLUSION_BUDGET) {
            Ok(raw) => Self::parse(&raw),
            Err(std::env::VarError::NotPresent) => Ok(Self::default()),
            Err(std::env::VarError::NotUnicode(raw)) => Err(format!("{ENV_VEPROF_EXCLUSION_BUDGET} is not valid UTF-8: {raw:?}")),
        }
    }

    /// Parses `reason=n,reason=n`.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let mut budgets = BTreeMap::new();
        for token in raw.split(',').map(str::trim) {
            let bad = |why: String| format!("{ENV_VEPROF_EXCLUSION_BUDGET} token {token:?} {why} in {raw:?}");
            let (reason, n) = token.split_once('=').ok_or_else(|| bad("is not reason=n".to_owned()))?;
            let (reason, n) = (reason.trim(), n.trim());
            let reason = ExclusionReason::try_from(reason.to_owned()).map_err(|e| bad(format!("has an {e}")))?;
            // `usize::from_str` also takes a leading `+`.
            let count = Some(n)
                .filter(|n| n.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|n| n.parse::<usize>().ok())
                .ok_or_else(|| bad(format!("has a bad count {n:?}")))?;
            if budgets.insert(reason, count).is_some() {
                return Err(bad(format!("repeats reason {reason}")));
            }
        }
        Ok(Self(budgets))
    }

    pub fn of(&self, reason: ExclusionReason) -> usize {
        self.0.get(&reason).copied().unwrap_or(0)
    }

    /// One failure per reason excluded more often than its budget allows, largest count first.
    pub fn violations(&self, summary: &AdmissionSummaryManifest) -> Vec<String> {
        exclusions_largest_first(summary)
            .into_iter()
            .filter(|&(reason, count)| count > self.of(reason))
            .map(|(reason, count)| format!("exclusion budget exceeded for {reason}: {count} > budget {}", self.of(reason)))
            .collect()
    }
}

pub fn exclusions_largest_first(summary: &AdmissionSummaryManifest) -> Vec<(ExclusionReason, usize)> {
    let mut reasons: Vec<_> = summary.excluded_by_reason.iter().map(|(&reason, &count)| (reason, count)).collect();
    reasons.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    reasons
}

#[cfg(test)]
#[path = "budget_tests.rs"]
mod tests;
