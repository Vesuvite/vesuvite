use super::*;

fn id(s: &str) -> CaseId {
    CaseId(s.into())
}

#[test]
fn stage_combo_is_read_from_the_case_id() {
    for (case, combo) in [
        ("cap0:cs.0000000000000010#0", Some(StageCombo::Compute)),
        ("cap0:vs.0000000000000010+ps.0000000000000011#4", Some(StageCombo::VertexPixel)),
        ("sweep1:ms.0000000000000010+ps.0000000000000011#0", Some(StageCombo::MeshPixel)),
        ("cap0:vs.0000000000000010#0", Some(StageCombo::VertexOnly)),
        ("cap0:ms.0000000000000010#0", Some(StageCombo::MeshOnly)),
        ("cap0:vs.0000000000000010+gs.0000000000000012+ps.0000000000000011#0", None),
        ("cap0:other.0000000000000010#0", None),
    ] {
        assert_eq!(stage_combo_of(&id(case)), combo, "{case}");
    }
}

#[test]
fn filters_find_excluded_samples_by_id_prefix_and_combo() {
    let excluded = |reason| SampleDisposition::Excluded { reason };
    let dispositions = BTreeMap::from([
        (id("cap0:cs.0000000000000010#0"), SampleDisposition::Admitted { stage_combo: StageCombo::Compute, dispatch_kind: "Dispatch".into() }),
        (id("cap0:cs.0000000000000010#1"), excluded(ExclusionReason::TruncatedByPassCap)),
        (id("cap0:cs.0000000000000020#0"), excluded(ExclusionReason::HasUnsupportedBindings)),
        (id("cap0:vs.0000000000000030#0"), excluded(ExclusionReason::HasUnsupportedBindings)),
    ]);
    let matches = |filters: &[&str]| -> Vec<String> {
        let filters: Vec<String> = filters.iter().map(|f| f.to_string()).collect();
        excluded_filter_matches(&dispositions, &filters).into_values().flatten().map(|c| c.0).collect()
    };
    assert!(matches(&["cap0:cs.0000000000000010#0"]).is_empty(), "an admitted sample is not an exclusion");
    assert_eq!(matches(&["cap0:cs.0000000000000010"]), ["cap0:cs.0000000000000010#1"]);
    assert_eq!(matches(&["vertex_only"]), ["cap0:vs.0000000000000030#0"]);
    assert_eq!(matches(&["compute"]).len(), 2);
    assert_eq!(matches(&["compute", "cap0:"]).len(), 3, "two tokens naming one sample count it once");
}
