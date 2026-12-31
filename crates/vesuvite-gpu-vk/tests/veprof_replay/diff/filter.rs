//! Which captured samples `VSV_VEPROF_ONLY` names, admitted or excluded.

use std::collections::BTreeMap;

use vesuvite_perf_format::v1::ShaderStageKind;

use super::super::types::{CaseId, ExclusionReason, SampleDisposition, StageCombo, StageRole, stage_kind_tag};

/// Whether one filter token names a sample: its full case id, a prefix of it, or its stage combo.
pub fn only_filter_matches(filter: &str, id: &CaseId, combo: Option<StageCombo>) -> bool {
    id.0.starts_with(filter) || combo.is_some_and(|c| c.as_str() == filter)
}

/// The stage tags of a case id, such as `["vs", "ps"]`.
pub fn stage_tags(id: &CaseId) -> Vec<&str> {
    let tuple = id.0.split_once(':').map_or(id.0.as_str(), |(_, rest)| rest);
    let tuple = tuple.rsplit_once('#').map_or(tuple, |(t, _)| t);
    tuple.split('+').map(|s| s.split_once('.').map_or(s, |(tag, _)| tag)).collect()
}

/// The combo of a sample's stages, by the rule admission uses; an excluded sample's disposition does not record it.
pub fn stage_combo_of(id: &CaseId) -> Option<StageCombo> {
    use ShaderStageKind as K;
    let role = |tag: &str| {
        let kind = [K::Compute, K::Vertex, K::Mesh, K::Geometry, K::Pixel].into_iter().find(|&k| stage_kind_tag(k) == tag)?;
        StageRole::from_proto(kind)
    };
    let roles: Vec<StageRole> = stage_tags(id).into_iter().map(role).collect::<Option<_>>()?;
    StageCombo::from_roles(&roles)
}

/// Every excluded sample that some filter token names, by exclusion reason.
pub fn excluded_filter_matches(
    dispositions: &BTreeMap<CaseId, SampleDisposition>,
    filters: &[String],
) -> BTreeMap<ExclusionReason, Vec<CaseId>> {
    let mut matched: BTreeMap<ExclusionReason, Vec<CaseId>> = BTreeMap::new();
    for (id, disposition) in dispositions {
        if let SampleDisposition::Excluded { reason } = disposition
            && filters.iter().any(|f| only_filter_matches(f, id, stage_combo_of(id)))
        {
            matched.entry(*reason).or_default().push(id.clone());
        }
    }
    matched
}

#[cfg(test)]
#[path = "filter_tests.rs"]
mod tests;
