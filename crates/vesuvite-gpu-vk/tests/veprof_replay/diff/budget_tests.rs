use super::*;

fn summary(excluded: &[(ExclusionReason, usize)]) -> AdmissionSummaryManifest {
    AdmissionSummaryManifest { excluded_by_reason: excluded.iter().copied().collect(), ..AdmissionSummaryManifest::default() }
}

#[test]
fn budget_parses_reasons_including_dynamic_state_and_defaults_to_zero() {
    let budget = ExclusionBudget::parse(" has_unsupported_bindings=12 , missing_dynamic_state.stencil_ref = 3,no_observable_outputs=0").unwrap();
    assert_eq!(budget.of(ExclusionReason::HasUnsupportedBindings), 12);
    assert_eq!(budget.of(ExclusionReason::try_from("missing_dynamic_state.stencil_ref".to_owned()).unwrap()), 3);
    assert_eq!(budget.of(ExclusionReason::NoObservableOutputs), 0);
    assert_eq!(budget.of(ExclusionReason::TruncatedByPassCap), 0);
    let json = serde_json::to_string(&budget).unwrap();
    assert!(json.contains("\"has_unsupported_bindings\":12"), "{json}");
    assert_eq!(serde_json::from_str::<ExclusionBudget>(&json).unwrap(), budget);
}

#[test]
fn bad_budget_strings_are_errors() {
    for (raw, needle) in [
        ("", "is not reason=n"),
        ("has_unsupported_bindings", "is not reason=n"),
        ("has_unsupported_bindings=1,", "is not reason=n"),
        ("has_unsupported_bindings=1,,no_observable_outputs=1", "is not reason=n"),
        ("no_such_reason=1", "unknown exclusion reason"),
        ("=1", "unknown exclusion reason"),
        ("HasUnsupportedBindings=1", "unknown exclusion reason"),
        ("has_unsupported_bindings=", "bad count"),
        ("has_unsupported_bindings=-1", "bad count"),
        ("has_unsupported_bindings=+1", "bad count"),
        ("has_unsupported_bindings=1.5", "bad count"),
        ("has_unsupported_bindings=all", "bad count"),
        ("has_unsupported_bindings=1=2", "bad count"),
        ("has_unsupported_bindings=99999999999999999999999", "bad count"),
        ("has_unsupported_bindings=1,has_unsupported_bindings=1", "repeats reason"),
    ] {
        let err = ExclusionBudget::parse(raw).unwrap_err();
        assert!(err.contains(ENV_VEPROF_EXCLUSION_BUDGET) && err.contains(needle), "{raw:?}: {err}");
    }
}

#[test]
fn violations_name_reason_count_and_budget_largest_first() {
    let excluded = summary(&[
        (ExclusionReason::TruncatedByPassCap, 2),
        (ExclusionReason::HasUnsupportedBindings, 5),
        (ExclusionReason::UnprovenBufferShift, 9),
    ]);
    let budget = ExclusionBudget::parse("unproven_buffer_shift=9,has_unsupported_bindings=4").unwrap();
    assert_eq!(
        budget.violations(&excluded),
        [
            "exclusion budget exceeded for has_unsupported_bindings: 5 > budget 4",
            "exclusion budget exceeded for truncated_by_pass_cap: 2 > budget 0",
        ]
    );
    let order: Vec<usize> = exclusions_largest_first(&excluded).into_iter().map(|(_, n)| n).collect();
    assert_eq!(order, [9, 5, 2]);
}
