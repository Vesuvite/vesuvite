//! What two forms of one case prove: every byte of every output, no tolerance.

use serde::{Deserialize, Serialize};

use super::super::diff::TypedOutput;
use super::super::executor::RunOutput;

/// Where two runs first differ.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Difference {
    pub output: String,
    pub first_byte: usize,
    pub bytes: usize,
    pub of: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum Verdict {
    /// Every byte equal, and the work did something.
    Equal,
    /// Both forms left everything as it was, so nothing was proven.
    Empty { why: String },
    /// The lists differ from themselves; with one workgroup at a time, or in each of `writers` modules with one writer, they do not, and the records agree with them.
    Race {
        lists: Difference,
        writers: Option<u32>,
    },
    Differs { what: Difference, groups_alone: bool },
    /// The outputs agree (`otherwise`: the verdict they would have), but the program has a loop and no report of its limit: one cut off alike in both forms would not show.
    LoopsNotWatched { otherwise: String },
    /// The lists differ from themselves, and no run with a single writer settled it.
    Unsettled { lists: Difference, why: String },
    /// Nothing was compared: one form alone was run.
    Ran { why: String },
    NotRun { why: String },
    Failed { why: String },
}

impl Verdict {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Equal => "equal",
            Self::Empty { .. } => "EMPTY",
            Self::Race { .. } => "race",
            Self::Differs { .. } => "DIFFERS",
            Self::LoopsNotWatched { .. } => "LOOPS NOT WATCHED",
            Self::Unsettled { .. } => "UNSETTLED",
            Self::Ran { .. } => "ran",
            Self::NotRun { .. } => "not run",
            Self::Failed { .. } => "FAILED",
        }
    }

    /// Whether the case proves its programs equal.
    pub fn proves(&self) -> bool {
        matches!(self, Self::Equal | Self::Race { .. })
    }

    /// Whether the outputs of both forms agree, be a loop cut off in both or not: enough to time them, and no proof.
    pub fn agrees(&self) -> bool {
        self.proves() || matches!(self, Self::LoopsNotWatched { .. })
    }

    /// The verdict where `watched` says whether the loops of the programs were.
    pub fn with_loops(self, watched: bool) -> Self {
        if watched || !self.proves() { self } else { Self::LoopsNotWatched { otherwise: self.name().to_owned() } }
    }

    pub fn is_fault(&self) -> bool {
        matches!(self, Self::Differs { .. } | Self::Unsettled { .. } | Self::Failed { .. })
    }
}

pub fn difference(a: &[TypedOutput], b: &[TypedOutput]) -> Option<Difference> {
    if a.len() != b.len() {
        return Some(Difference { output: format!("{} outputs against {}", a.len(), b.len()), first_byte: 0, bytes: 0, of: 0 });
    }
    a.iter().zip(b).find_map(|(a, b)| {
        let shape = |o: &TypedOutput| (o.key.clone(), o.class, o.format, o.aspect, o.bytes.len());
        if shape(a) != shape(b) {
            return Some(Difference { output: format!("{} against {}", a.key, b.key), first_byte: 0, bytes: a.bytes.len().abs_diff(b.bytes.len()), of: a.bytes.len() });
        }
        if a.bytes == b.bytes {
            return None;
        }
        let differ = || a.bytes.iter().zip(&b.bytes).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i);
        Some(Difference { output: a.key.clone(), first_byte: differ().next()?, bytes: differ().count(), of: a.bytes.len() })
    })
}

/// What makes a run worthless whatever it wrote.
pub(super) fn complaint(run: &RunOutput) -> Option<String> {
    (!run.loop_report_zero || !run.faults_zero).then(|| format!("the shader reported loop caps={} faults={}", !run.loop_report_zero, !run.faults_zero))
}

pub(super) fn empty(run: &RunOutput) -> Option<String> {
    match run.shaded {
        None => Some("nobody counted what was shaded".into()),
        Some(0) => Some("nothing was shaded: a count of 0".into()),
        Some(_) if !run.changed_from_baseline => Some("every output is as the run found it".into()),
        Some(_) => None,
    }
}

/// The first of `more` further runs whose outputs are not those of `first`, and its number among all runs, of which two were equal.
pub fn unlike(first: &RunOutput, more: usize, mut run: impl FnMut() -> Result<RunOutput, String>) -> Result<Option<(usize, RunOutput)>, String> {
    for n in 3..3 + more {
        let other = run()?;
        if difference(&first.outputs, &other.outputs).is_some() {
            return Ok(Some((n, other)));
        }
    }
    Ok(None)
}

/// `alone` runs lists, lists and records with one workgroup at a time, and is asked only where the lists differ from themselves.
pub fn judge(lists: &[RunOutput; 2], records: &[RunOutput; 2], alone: impl FnOnce() -> Result<[RunOutput; 3], String>) -> Verdict {
    if let Some(why) = lists.iter().chain(records).find_map(complaint) {
        return Verdict::Failed { why };
    }
    let [a, b] = lists;
    if let Some(own) = difference(&a.outputs, &b.outputs) {
        let [a, b, records] = match alone() {
            Ok(runs) => runs,
            Err(why) => return Verdict::Unsettled { lists: own, why },
        };
        if let Some(why) = [&a, &b, &records].into_iter().find_map(complaint) {
            return Verdict::Failed { why };
        }
        if let Some(d) = difference(&a.outputs, &b.outputs) {
            return Verdict::Unsettled { lists: own, why: format!("one workgroup at a time they still do, at {} byte {}", d.output, d.first_byte) };
        }
        return match difference(&a.outputs, &records.outputs) {
            Some(what) => Verdict::Differs { what, groups_alone: true },
            None => empty(&a).map_or(Verdict::Race { lists: own, writers: None }, |why| Verdict::Empty { why }),
        };
    }
    match records.iter().find_map(|r| difference(&a.outputs, &r.outputs)) {
        Some(what) => Verdict::Differs { what, groups_alone: false },
        None => empty(a).map_or(Verdict::Equal, |why| Verdict::Empty { why }),
    }
}
