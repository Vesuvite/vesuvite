pub const ALLOW_DIVERGENCE_ENV: &str = "VSV_PLAYTEST_ALLOW_DIVERGENCE";
pub const REMOVED_FAIL_ENV: &str = "VSV_PLAYTEST_FAIL_ON_DIVERGENCE";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateOutcome {
    Pass,
    Suppressed(String),
    Fail(String),
}

pub fn gate_outcome(blocking: &[String], allow_divergence: bool) -> GateOutcome {
    if blocking.is_empty() {
        return GateOutcome::Pass;
    }
    let found = blocking.join(", ");
    if allow_divergence {
        GateOutcome::Suppressed(format!(
            "WARNING: {ALLOW_DIVERGENCE_ENV}=1 suppresses a FAILED playtest replay ({found})"
        ))
    } else {
        GateOutcome::Fail(format!(
            "playtest replay found blocking failures ({found}); {ALLOW_DIVERGENCE_ENV}=1 reports them without failing"
        ))
    }
}

/// The note to print for the removed variable, or the error when its value asked for a run that does not fail.
pub fn removed_fail_env(value: Option<&str>) -> Result<Option<String>, String> {
    match value.map(str::trim) {
        None => Ok(None),
        Some("1") => Ok(Some(format!(
            "{REMOVED_FAIL_ENV} was removed: the replay fails on blocking failures by default"
        ))),
        Some(other) => Err(format!(
            "{REMOVED_FAIL_ENV}={other:?} was removed: the replay fails by default; set {ALLOW_DIVERGENCE_ENV}=1 to report blocking failures without failing"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocking_failures_fail_by_default_and_opt_out_warns() {
        assert_eq!(gate_outcome(&[], false), GateOutcome::Pass);
        assert_eq!(gate_outcome(&[], true), GateOutcome::Pass);
        let blocking = ["divergent=2".to_owned(), "missing=1".to_owned()];
        let GateOutcome::Fail(msg) = gate_outcome(&blocking, false) else {
            panic!("blocking failures must fail by default");
        };
        assert!(msg.contains("divergent=2, missing=1"), "{msg}");
        let GateOutcome::Suppressed(msg) = gate_outcome(&blocking, true) else {
            panic!("the opt-out must report what it suppresses");
        };
        assert!(msg.contains("WARNING") && msg.contains("divergent=2, missing=1"), "{msg}");
    }

    #[test]
    fn removed_variable_with_a_false_value_names_its_replacement() {
        assert_eq!(removed_fail_env(None), Ok(None));
        assert!(removed_fail_env(Some("1")).unwrap().is_some());
        for value in ["0", "false", "off", ""] {
            let err = removed_fail_env(Some(value)).unwrap_err();
            assert!(err.contains(ALLOW_DIVERGENCE_ENV), "{value:?}: {err}");
        }
    }
}
