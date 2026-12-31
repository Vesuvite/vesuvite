//! The cases of all turns together: one line of JSON each, and what they cover.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::super::records::judge::{DO_THEY_FIT, verdicts};
use super::super::session_coverage::SessionPipelines;
use super::super::types::CaseId;
use super::verdict::Verdict;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Line {
    /// The capture's file name and the case in it: the same in every turn, whatever other captures it loads.
    pub case: String,
    #[serde(flatten)]
    pub verdict: Verdict,
    /// Invocations of the last stage, helper lanes included where the card counts them: not the pixels a draw covers.
    #[serde(default, rename = "last_stage_invocations", alias = "shaded")]
    pub shaded: Option<u64>,
    #[serde(default)]
    pub outputs: usize,
    /// Bytes the work changed, of all the outputs hold.
    #[serde(default)]
    pub written: [u64; 2],
    /// Outputs the work left as they were; equal, and no proof.
    #[serde(default)]
    pub untouched: Vec<String>,
    /// What the case shows less of than the game: a cleared depth target, padded constants.
    #[serde(default)]
    pub notes: Vec<String>,
    /// Card time of the lists' and of the records' form.
    #[serde(default)]
    pub ms: Option<[f64; 2]>,
    /// Registers and code size of each stage of both forms, as the driver says them.
    #[serde(default)]
    pub code: Option<[String; 2]>,
    /// BLAKE3 of the SPIR-V words the driver got, of every stage of both forms: a proof holds for these bytes alone.
    #[serde(default)]
    pub modules: Vec<String>,
    /// Whether they were made with the loop report, which the game's are not.
    #[serde(default)]
    pub loop_report: Option<bool>,
    /// The form everything above was found out in; empty in results from before the forms were said, which are of the old one.
    #[serde(default)]
    pub form: String,
}

impl Line {
    pub fn bare(case: String, verdict: Verdict) -> Self {
        Self { case, verdict, shaded: None, outputs: 0, written: [0; 2], untouched: Vec::new(), notes: Vec::new(), ms: None, code: None, modules: Vec::new(), loop_report: None, form: String::new() }
    }

    /// The stages with their hashes, as `ms.<hash>+ps.<hash>`.
    pub fn tuple(&self) -> &str {
        tuple_of(&self.case)
    }
}

/// `<file>:<stages>#<n>` for the case `sweep<i>:<stages>#<n>` of `file`.
pub fn stable_name(file: &str, id: &CaseId) -> String {
    let rest = id.0.split_once(':').map_or(id.0.as_str(), |(_, rest)| rest);
    format!("{file}:{rest}")
}

pub fn tuple_of(case: &str) -> &str {
    let rest = case.rsplit_once(':').map_or(case, |(_, rest)| rest);
    rest.rsplit_once('#').map_or(rest, |(tuple, _)| tuple)
}

pub fn programs(tuple: &str) -> impl Iterator<Item = u64> + '_ {
    tuple.split('+').filter_map(|s| u64::from_str_radix(s.split_once('.').map_or(s, |(_, hash)| hash), 16).ok())
}

/// The hashes a file names, in any notation around 16 hexadecimal digits, line by line.
pub fn hashes_by_line(text: &str) -> Vec<Vec<u64>> {
    let hashes = |line: &str| -> Vec<u64> {
        let words = line.split(|c: char| !c.is_ascii_alphanumeric());
        words.filter(|w| w.len() == 16).filter_map(|w| u64::from_str_radix(w, 16).ok()).collect()
    };
    text.lines().filter(|l| !l.trim_start().starts_with('#')).map(hashes).filter(|l| !l.is_empty()).collect()
}

/// The last line of each case; an unreadable line is an error, since its case would silently run again or be lost.
pub fn read(path: &Path) -> Result<BTreeMap<String, Line>, String> {
    let text = match std::fs::read_to_string(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        text => text.map_err(|e| format!("{}: {e}", path.display()))?,
    };
    let mut lines = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        let line: Line = serde_json::from_str(line).map_err(|e| format!("{} line {}: {e}", path.display(), i + 1))?;
        lines.insert(line.case.clone(), line);
    }
    Ok(lines)
}

/// Written case by case, so a turn that is cut off keeps what it proved.
pub fn append(path: &Path, line: &Line) -> Result<(), String> {
    let text = serde_json::to_string(line).map_err(|e| e.to_string())? + "\n";
    let open = std::fs::OpenOptions::new().create(true).append(true).open(path);
    open.and_then(|mut f| f.write_all(text.as_bytes())).map_err(|e| format!("{}: {e}", path.display()))
}

/// What the cases are measured against; each part may be missing, which the summary says.
#[derive(Clone, Debug, Default)]
pub struct Against {
    pub captured: usize,
    pub waiting: usize,
    pub drawn: Option<BTreeSet<u64>>,
    pub session: Option<SessionPipelines>,
}

/// The reason without the shaders and numbers that make each case's its own.
fn group(why: &str) -> String {
    let mut out = String::new();
    for word in why.split_inclusive(|c: char| !c.is_ascii_alphanumeric()).take(40) {
        let (body, end) = word.split_at(word.trim_end_matches(|c: char| !c.is_ascii_alphanumeric()).len());
        let hex = body.len() == 16 && body.bytes().all(|b| b.is_ascii_hexdigit());
        let number = !body.is_empty() && body.trim_start_matches("0x").bytes().all(|b| b.is_ascii_hexdigit()) && body.bytes().any(|b| b.is_ascii_digit());
        out += if hex { "<shader>" } else if number { "<n>" } else { body };
        out += end;
    }
    out
}

pub fn summary(lines: &BTreeMap<String, Line>, against: &Against) -> String {
    let mut out = String::new();
    let by = |keep: &dyn Fn(&Line) -> bool| lines.values().filter(|l| keep(l)).count();
    let not_run = by(&|l| matches!(l.verdict, Verdict::NotRun { .. }));
    let ran = lines.len() - not_run;
    let _ = writeln!(out, "cases: {ran} ran, {not_run} not run, {} waiting, of {} captured", against.waiting, against.captured);
    for form in lines.values().filter(|l| !matches!(l.verdict, Verdict::NotRun { .. })).map(|l| l.form.as_str()).collect::<BTreeSet<_>>() {
        let _ = writeln!(out, "form: {}", if form.is_empty() { "not said, so the old one" } else { form });
    }
    let said = |l: &Line| match &l.verdict {
        Verdict::Failed { why } => l.notes.iter().chain([why]).cloned().collect::<Vec<_>>(),
        _ => l.notes.clone(),
    };
    let said: Vec<(&str, String)> = lines.values().flat_map(|l| said(l).into_iter().map(|said| (l.case.as_str(), said))).collect();
    out += &verdicts(said.iter().map(|(case, said)| (*case, said.as_str())));
    let _ = writeln!(out, "{DO_THEY_FIT}");
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for l in lines.values() {
        *counts.entry(l.verdict.name()).or_default() += 1;
    }
    let _ = writeln!(out, "verdicts: {counts:?}");
    let partly = by(&|l| l.verdict.proves() && !l.untouched.is_empty());
    let _ = writeln!(out, "of the proven cases {partly} have outputs the work left untouched, which prove nothing");
    let unwatched = by(&|l| matches!(l.verdict, Verdict::LoopsNotWatched { .. }));
    if unwatched != 0 {
        let _ = writeln!(out, "loops not watched in {unwatched} cases: their outputs agree, and a loop cut off alike in both forms would not show; a run with {}=1 and results of its own watches them", super::super::types::ENV_LOOP_REPORT);
    }

    let proven: BTreeSet<&str> = lines.values().filter(|l| l.verdict.proves()).map(Line::tuple).collect();
    let hashes: BTreeSet<u64> = proven.iter().flat_map(|t| programs(t)).collect();
    match &against.drawn {
        Some(drawn) => {
            let covered = hashes.intersection(drawn).count();
            let _ = writeln!(out, "drawn programs proven: {covered} of {} ({:.1}%)", drawn.len(), 100.0 * covered as f64 / drawn.len().max(1) as f64);
        }
        None => {
            let _ = writeln!(out, "programs proven: {}; no list of drawn programs was given, so their share is unknown", hashes.len());
        }
    }
    match &against.session {
        Some(session) => {
            let total: f64 = session.pipelines.iter().map(|p| p.gpu_ms).sum();
            let ms: f64 = session.pipelines.iter().filter(|p| proven.contains(p.tuple.as_str())).map(|p| p.gpu_ms).sum();
            let _ = writeln!(out, "card time of the proven pipelines: {ms:.3} of {total:.3} ms ({:.1}%)", 100.0 * ms / total.max(f64::MIN_POSITIVE));
        }
        None => {
            let _ = writeln!(out, "share of card time unknown: no timed session was given");
        }
    }
    let mut reasons: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    for l in lines.values() {
        if let Verdict::NotRun { why } | Verdict::Empty { why } = &l.verdict {
            reasons.entry(format!("{}: {}", l.verdict.name(), group(why))).or_default().push(&l.case);
        }
    }
    let mut reasons: Vec<_> = reasons.into_iter().collect();
    reasons.sort_by_key(|(_, cases)| std::cmp::Reverse(cases.len()));
    for (why, cases) in reasons {
        let _ = writeln!(out, "{:>6}  {why}  (first {})", cases.len(), cases[0]);
    }
    for l in lines.values().filter(|l| l.verdict.is_fault()) {
        let _ = writeln!(out, "{} {}: {:?}", l.verdict.name(), l.case, l.verdict);
    }
    let timed: Vec<(&Line, [f64; 2])> = lines.values().filter_map(|l| Some((l, l.ms?))).collect();
    if !timed.is_empty() {
        let sum = |k: usize| timed.iter().map(|(_, ms)| ms[k]).sum::<f64>();
        let _ = writeln!(out, "times of {} cases, lists -> records: {:.3} -> {:.3} ms together", timed.len(), sum(0), sum(1));
        for (l, [lists, records]) in &timed {
            let _ = writeln!(out, "{lists:>9.4} -> {records:>9.4} ms  {:>+6.1}%  {}", 100.0 * (records / lists - 1.0), l.case);
            if let Some([lists, records]) = &l.code {
                let _ = writeln!(out, "             lists   {lists}\n             records {records}");
            }
        }
    }
    out
}
