use std::fmt::{Display, Write as _};
use std::sync::Mutex;

use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Absent {
    NotThisBuild,
    Disabled(&'static str),
    Refused(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum HookState {
    Armed,
    Absent(Absent),
    Unreported,
}

static REFUSED: FaultCounter = FaultCounter::new(FaultKind::Fault, "hooks", "refused")
    .what("hooks the title build refused to arm");
static ARMED: FaultCounter =
    FaultCounter::new(FaultKind::Count, "hooks", "armed").what("hooks armed");
static ABSENT: FaultCounter = FaultCounter::new(FaultKind::Count, "hooks", "absent")
    .what("hooks absent by design");

static MANIFEST: Mutex<Vec<(&'static str, HookState)>> = Mutex::new(Vec::new());

pub(crate) fn record(feature: &'static str, state: HookState) {
    match &state {
        HookState::Absent(Absent::Refused(reason)) => {
            let n = REFUSED.hit();
            if should_warn_pow2(n) {
                tracing::warn!(feature, reason = %reason, n, "hook refused");
            }
        }
        HookState::Armed => {
            ARMED.hit();
        }
        HookState::Absent(_) => {
            ABSENT.hit();
        }
        HookState::Unreported => {}
    }
    let mut entries = MANIFEST.lock().unwrap_or_else(|e| e.into_inner());
    match entries.iter_mut().find(|(name, _)| *name == feature) {
        Some(slot) => slot.1 = state,
        None => entries.push((feature, state)),
    }
}

pub(crate) fn record_result<E: Display>(feature: &'static str, r: Result<(), E>) -> bool {
    match r {
        Ok(()) => {
            record(feature, HookState::Armed);
            true
        }
        Err(e) => {
            record(feature, HookState::Absent(Absent::Refused(e.to_string())));
            false
        }
    }
}

/// Refuses to start the title once a hook batch's rollback left its image partly patched, whichever installer hit it.
pub(crate) fn check_fatal() -> anyhow::Result<()> {
    check_fatal_with(vesuvite_loader::rollback_failure())
}

fn check_fatal_with(rollback_failure: Option<&str>) -> anyhow::Result<()> {
    match rollback_failure {
        None => Ok(()),
        Some(reason) => Err(anyhow::anyhow!(
            "aborting startup: incomplete hook patch rollback left title image partially modified: {reason}"
        )),
    }
}

fn describe(state: &HookState) -> (&'static str, String) {
    match state {
        HookState::Armed => ("armed", String::new()),
        HookState::Absent(Absent::NotThisBuild) => ("absent", "not this build".to_owned()),
        HookState::Absent(Absent::Disabled(why)) => ("disabled", (*why).to_owned()),
        HookState::Absent(Absent::Refused(why)) => ("refused", why.clone()),
        HookState::Unreported => ("unreported", "owned by vesuvite-hle (no install status yet)".to_owned()),
    }
}

pub(crate) fn report() -> String {
    let mut rows = MANIFEST.lock().unwrap_or_else(|e| e.into_inner()).clone();
    rows.sort_by_key(|(feature, _)| *feature);
    let rows: Vec<(&str, &str, String)> = rows
        .iter()
        .map(|(feature, state)| {
            let (label, reason) = describe(state);
            (*feature, label, reason)
        })
        .collect();
    let width = rows
        .iter()
        .map(|(feature, ..)| feature.len())
        .chain(["hook".len()])
        .max()
        .unwrap_or(0);
    let mut out = String::new();
    let _ = writeln!(out, "{:<width$}  {:<10}  reason", "hook", "state");
    for (feature, label, reason) in &rows {
        let _ = writeln!(out, "{feature:<width$}  {label:<10}  {reason}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The counters and the manifest are process-wide.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn state_of(feature: &str) -> Option<HookState> {
        let entries = MANIFEST.lock().unwrap_or_else(|e| e.into_inner());
        entries
            .iter()
            .find(|(name, _)| *name == feature)
            .map(|(_, state)| state.clone())
    }

    #[test]
    fn check_fatal_aborts_when_rollback_failed() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        assert!(check_fatal_with(None).is_ok());
        let error = check_fatal_with(Some("op 1 at 0x1000: 1 site(s) not restored")).unwrap_err();
        let text = error.to_string();
        assert!(text.starts_with("aborting startup"), "{text}");
        assert!(text.contains("op 1 at 0x1000"), "{text}");
    }

    #[test]
    fn record_result_maps_ok_and_err() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        assert!(record_result("test.result.ok", Ok::<(), String>(())));
        assert_eq!(state_of("test.result.ok"), Some(HookState::Armed));

        assert!(!record_result("test.result.err", Err("boom")));
        assert_eq!(
            state_of("test.result.err"),
            Some(HookState::Absent(Absent::Refused("boom".to_owned())))
        );
    }

    #[test]
    fn report_lists_each_feature_once_sorted() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        record("test.report.b", HookState::Armed);
        record("test.report.a", HookState::Absent(Absent::NotThisBuild));
        record("test.report.b", HookState::Absent(Absent::Disabled("off")));
        let text = report();
        let lines: Vec<&str> = text
            .lines()
            .filter(|l| l.starts_with("test.report."))
            .collect();
        assert_eq!(lines.len(), 2, "{text}");
        assert!(lines[0].starts_with("test.report.a"), "{text}");
        assert!(lines[1].starts_with("test.report.b"), "{text}");
        assert!(
            lines[1].contains("disabled") && lines[1].contains("off"),
            "{text}"
        );
        assert!(text.starts_with("hook"), "{text}");
    }

    #[test]
    fn recording_twice_keeps_last_state() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        record("test.twice", HookState::Unreported);
        record("test.twice", HookState::Armed);
        assert_eq!(state_of("test.twice"), Some(HookState::Armed));
        let count = MANIFEST
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|(name, _)| *name == "test.twice")
            .count();
        assert_eq!(count, 1);
    }

    #[test]
    fn unreported_is_not_counted_absent_or_refused() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let (absent, refused) = (ABSENT.get(), REFUSED.get());
        record("test.unreported", HookState::Unreported);
        assert_eq!(ABSENT.get(), absent);
        assert_eq!(REFUSED.get(), refused);
        assert_eq!(state_of("test.unreported"), Some(HookState::Unreported));
        let text = report();
        let line = text.lines().find(|l| l.starts_with("test.unreported")).expect("row");
        assert!(line.contains("unreported") && !line.contains("absent"), "{text}");
    }

    #[test]
    fn refused_increments_the_fault_counter() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = REFUSED.get();
        record(
            "test.refused",
            HookState::Absent(Absent::Refused("no".to_owned())),
        );
        assert!(REFUSED.get() > before);
        let armed = ARMED.get();
        record("test.refused.armed", HookState::Armed);
        assert!(ARMED.get() > armed);
        let absent = ABSENT.get();
        record(
            "test.refused.absent",
            HookState::Absent(Absent::NotThisBuild),
        );
        assert!(ABSENT.get() > absent);
    }
}
