//! Two sweeps over one recording as one verdict. The first runs the game's own modules, in which a loop that is cut off shows nowhere; the second has the same programs translated with the loop report, so it watches the loops and proves nothing of the modules.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use super::super::types::{CaseId, TargetId};
use super::{CaseDiffEntry, CaseDiffVerdict, DiffSweepReport};

/// `1`: the second turn of [`DiffSweepReport`]s that are read together.
pub const ENV_WATCH_LOOPS: &str = "VSV_REPLAY_WATCH_LOOPS";
/// The reports of the first and the second turn, separated by a colon.
pub const ENV_TURNS: &str = "VSV_VEPROF_DIFF_TURNS";

pub fn watch_loops(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!("{ENV_WATCH_LOOPS} is 0 or 1, got {other:?}")),
    }
}

/// The verdict of a case whose loops were watched in a run that gave other bytes.
const NOT_PROVEN: &str = "NotProven";

/// What both turns say together. It is clean only without `failures` and `not_proven`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Joined {
    /// Cases by the verdict that counts: the first turn's, or the second's where the first had a loop nobody watched.
    pub verdicts: BTreeMap<String, usize>,
    /// Cases whose loops only the second turn watched.
    pub watched_later: usize,
    /// Cases in which a card gave other bytes in the second turn.
    pub other_bytes: Vec<CaseId>,
    /// Those of them whose loops only the second turn watched: it watched another run, so of the first turn's loops nobody knows. No fault either, as a program may differ from itself.
    pub not_proven: Vec<CaseId>,
    pub failures: Vec<String>,
}

fn cases<'r>(turn: &str, report: &'r DiffSweepReport, failures: &mut Vec<String>) -> BTreeMap<&'r CaseId, &'r CaseDiffEntry> {
    let mut all = BTreeMap::new();
    for case in &report.cases {
        if all.insert(&case.case_id, case).is_some() {
            failures.push(format!("{turn} turn: {} stands there twice", case.case_id));
        }
    }
    all
}

/// Why a turn is red by itself; a first one is not for loops nobody watched.
fn own_failures(report: &DiffSweepReport, first: bool) -> Vec<String> {
    let forgiven = report.loops_not_watched_failure().filter(|_| first);
    let said: BTreeSet<String> = report.failure_reasons(None).into_iter().chain(report.cert_verdict_failures.iter().cloned()).collect();
    said.into_iter().filter(|why| Some(why) != forgiven.as_ref()).collect()
}

pub fn join(first: &DiffSweepReport, second: &DiffSweepReport) -> Joined {
    let mut out = Joined::default();
    let failures = &mut out.failures;
    for (turn, report, watches) in [("first", first, false), ("second", second, true)] {
        if report.watches_loops != watches {
            failures.push(format!("the {turn} report is of a run with {ENV_WATCH_LOOPS}={}", u8::from(report.watches_loops)));
        }
        failures.extend(own_failures(report, !watches).into_iter().map(|why| format!("{turn} turn: {why}")));
    }
    let digests = |r: &DiffSweepReport| r.captures.iter().map(|c| (c.tag.clone(), c.byte_len, c.sha256.clone())).collect::<Vec<_>>();
    for (what, same) in [
        ("report versions", first.schema_version == second.schema_version),
        ("recordings", digests(first) == digests(second)),
        ("catalogs", (&first.shader_catalog_sha256, &first.pipeline_catalog_sha256) == (&second.shader_catalog_sha256, &second.pipeline_catalog_sha256)),
        ("float contracts", first.float_contracts == second.float_contracts),
        ("filters", first.only_filters == second.only_filters),
        ("admissions", first.admission_summary == second.admission_summary),
    ] {
        if !same {
            failures.push(format!("the two turns are of different {what}"));
        }
    }
    let (one, two) = (cases("first", first, failures), cases("second", second, failures));
    for id in one.keys().filter(|id| !two.contains_key(*id)) {
        failures.push(format!("{id} is missing in the second turn"));
    }
    for id in two.keys().filter(|id| !one.contains_key(*id)) {
        failures.push(format!("{id} is missing in the first turn"));
    }
    let (mut inert, mut both) = (0, 0);
    for (id, a) in &one {
        let Some(b) = two.get(id) else { continue };
        both += 1;
        let later = a.verdict == CaseDiffVerdict::LoopsNotWatched;
        out.watched_later += usize::from(later);
        let bytes = |c: &CaseDiffEntry| c.targets.iter().map(|(&target, t)| (target, t.output_blake3.clone())).collect::<BTreeMap<TargetId, _>>();
        let other_bytes = bytes(a) != bytes(b);
        let verdict = if later { b.verdict } else { a.verdict };
        let proves = matches!(verdict, CaseDiffVerdict::ExactMatch | CaseDiffVerdict::WithinTolerance | CaseDiffVerdict::Inert);
        let name = if later && other_bytes && proves {
            out.not_proven.push((*id).clone());
            NOT_PROVEN.to_owned()
        } else {
            inert += usize::from(verdict == CaseDiffVerdict::Inert);
            format!("{verdict:?}")
        };
        *out.verdicts.entry(name).or_default() += 1;
        for (turn, verdict, may) in [("first", a.verdict, later), ("second", b.verdict, false)] {
            let clean = matches!(verdict, CaseDiffVerdict::ExactMatch | CaseDiffVerdict::WithinTolerance | CaseDiffVerdict::Inert);
            if !clean && !may {
                failures.push(format!("{id} is {verdict:?} in the {turn} turn"));
            }
        }
        if other_bytes {
            out.other_bytes.push((*id).clone());
        }
    }
    if both == 0 {
        failures.push("no case is in both turns".into());
    } else if inert == both {
        failures.push(format!("all {both} cases are inert: no target changed any output"));
    }
    out
}

impl Joined {
    pub fn text(&self) -> String {
        let mut out = String::new();
        let whole = match (self.failures.is_empty(), self.not_proven.is_empty()) {
            (false, _) => "RED",
            (true, false) => "NOT PROVEN",
            (true, true) => "CLEAN",
        };
        let _ = writeln!(out, "=== both turns together: {whole} ===");
        let _ = writeln!(out, "cases: {:?}; {} of them had loops only the second turn watched", self.verdicts, self.watched_later);
        if !self.other_bytes.is_empty() {
            let _ = writeln!(out, "NOTE: {} cases gave other bytes in the second turn than in the first, so there the watched run is not the same run: {:?}", self.other_bytes.len(), self.other_bytes);
        }
        if !self.not_proven.is_empty() {
            let _ = writeln!(out, "NOT PROVEN: {} cases with loops the first turn did not watch, and the second gave other bytes: {:?}", self.not_proven.len(), self.not_proven);
        }
        for why in &self.failures {
            let _ = writeln!(out, "  red: {why}");
        }
        out
    }
}

/// The reports `value` of [`ENV_TURNS`] names, joined.
pub fn read(value: &str) -> Result<Joined, String> {
    let paths = value.split_once(':').filter(|(a, b)| !a.is_empty() && !b.is_empty() && !b.contains(':')).ok_or_else(|| format!("{ENV_TURNS} is <first report>:<second report>, got {value:?}"))?;
    let report = |path: &str| -> Result<DiffSweepReport, String> {
        let text = std::fs::read_to_string(Path::new(path)).map_err(|e| format!("{path}: {e}"))?;
        serde_json::from_str(&text).map_err(|e| format!("{path} is no sweep report: {e}"))
    };
    Ok(join(&report(paths.0)?, &report(paths.1)?))
}

#[cfg(test)]
#[path = "turns_tests.rs"]
mod tests;
