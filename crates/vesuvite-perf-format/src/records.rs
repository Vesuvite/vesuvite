//! What a capture says of a draw whose shaders read records in the title's own tables.

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::v1;

/// Words of push data.
pub const PUSH_WORDS: usize = 64;
/// Root parameters of one draw. A root signature holds 64 words, and none of them takes less than one.
pub const MAX_ROOTS: usize = 64;
/// Bytes of a stage's push plan: 64 words of 9 bytes, 64 roots of 4 and the head are well below.
pub const MAX_PLAN_BYTES: usize = 4096;
/// Empty entries and places of one draw.
pub const MAX_NULLS: usize = 4096;
/// Places one draw picks.
pub const MAX_PICKED: usize = 65_536;
/// Entries that all tables of one draw are recorded with.
pub const MAX_TABLE_ENTRIES: usize = 65_536;
/// Words of a record.
pub const RECORD_WORDS: usize = 8;

/// Why `records` does not describe a draw of `stages` stages.
pub(crate) fn fault(records: &v1::RecordsBindSnapshot, stages: &[v1::StageInputSnapshot]) -> Option<String> {
    if records.revision == 0 {
        return Some("records: no revision".into());
    }
    if records.push.len() != PUSH_WORDS {
        return Some(format!("records: {} words of push data, not {PUSH_WORDS}", records.push.len()));
    }
    if records.first_end > records.pixel_start || records.pixel_start as usize > PUSH_WORDS {
        return Some(format!("records: push data of the first stage ends at {}, of the pixel stage begins at {}", records.first_end, records.pixel_start));
    }
    if records.roots.len() > MAX_ROOTS || !records.roots.is_sorted_by(|a, b| a.slot < b.slot) {
        return Some(format!("records: {} root parameters, or not in order of their slots", records.roots.len()));
    }
    for root in &records.roots {
        let good = match v1::RootParameterKind::try_from(root.kind) {
            Ok(v1::RootParameterKind::Constants) => root.title_address == 0 && root.constants.len() <= PUSH_WORDS,
            Ok(v1::RootParameterKind::Table | v1::RootParameterKind::View) => root.constants.is_empty(),
            Ok(v1::RootParameterKind::Unset) => root.title_address == 0 && root.constants.is_empty(),
            Ok(v1::RootParameterKind::Unspecified) | Err(_) => false,
        };
        if !good {
            return Some(format!("records: root parameter {} does not fit its kind {}", root.slot, root.kind));
        }
    }
    if records.modules.len() != stages.len() || records.modules.iter().zip(stages).any(|(module, stage)| module.stage != stage.stage) {
        return Some("records: the modules are not those of the stages".into());
    }
    if records.nulls.len() > MAX_NULLS || records.nulls.iter().any(|null| !stages.iter().any(|stage| stage.stage == null.stage)) {
        return Some(format!("records: {} empty entries, or one of a stage the draw has not", records.nulls.len()));
    }
    if records.picked.len() > MAX_PICKED || !records.picked.is_sorted_by(|a, b| a.place < b.place) || records.picked.iter().any(|picked| picked.words.len() != RECORD_WORDS) {
        return Some(format!("records: {} picked places, not in order, or one without its {RECORD_WORDS} words", records.picked.len()));
    }
    if let Some(why) = tables_fault(records) {
        return Some(why);
    }
    let bad = |m: &v1::StageModuleSnapshot| m.module_sha256.len() != 32 || m.push_plan_sha256.len() != 32 || m.push_plan.len() > MAX_PLAN_BYTES || crate::hash::content_hash(&m.push_plan)[..] != m.push_plan_sha256[..];
    if let Some(module) = records.modules.iter().find(|m| bad(m)) {
        return Some(format!("records: the module of stage {} has no hash, or a push plan that is not the one its hash is of", module.stage));
    }
    None
}

fn tables_fault(records: &v1::RecordsBindSnapshot) -> Option<String> {
    use v1::BoundTableKind::{Nulls, Unknown, Unspecified};
    if records.tables.len() > MAX_ROOTS || !records.tables.is_sorted_by(|a, b| a.root_slot < b.root_slot) {
        return Some(format!("records: {} tables, or not in order of their root slots", records.tables.len()));
    }
    if records.tables.iter().map(|table| table.entries.len()).sum::<usize>() > MAX_TABLE_ENTRIES {
        return Some(format!("records: more than {MAX_TABLE_ENTRIES} entries in tables"));
    }
    let bad = |table: &v1::BoundTable| {
        let kind = v1::BoundTableKind::try_from(table.kind).unwrap_or(Unspecified);
        kind == Unspecified || (matches!(kind, Nulls | Unknown) && !table.entries.is_empty()) || !table.entries.is_sorted_by(|a, b| a.entry < b.entry) || table.entries.iter().any(|entry| entry.words.len() != RECORD_WORDS)
    };
    records.tables.iter().find(|table| bad(table)).map(|table| format!("records: the table of root slot {} has no kind, or entries that do not fit it", table.root_slot))
}

/// What became of a draw on records that a capture asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordsDraw {
    Asked,
    Refused,
}

/// Why a capture keeps no draw of a program on records that it wanted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProgramLost {
    /// A module reads the title's view heap at a place that cannot be named.
    ModuleRefused,
    /// No probe could be made, or none could be read.
    ProbeFailed,
    CodeMissing,
}

/// The counts of one session.
#[derive(Debug, Default)]
pub(crate) struct Counts {
    /// Each once, however many draws there were.
    lost: Mutex<BTreeSet<(ProgramLost, u64)>>,
    asked: AtomicU64,
    whole: AtomicU64,
    incomplete: AtomicU64,
    refused: AtomicU64,
}

impl Counts {
    pub(crate) fn draw(&self, what: RecordsDraw) {
        match what {
            RecordsDraw::Asked => &self.asked,
            RecordsDraw::Refused => &self.refused,
        }
        .fetch_add(1, Relaxed);
    }

    pub(crate) fn written(&self, whole: bool) {
        if whole { &self.whole } else { &self.incomplete }.fetch_add(1, Relaxed);
    }

    pub(crate) fn lose(&self, program: u64, why: ProgramLost) {
        self.lost.lock().unwrap_or_else(|e| e.into_inner()).insert((why, program));
    }

    pub(crate) fn report(&self) -> Option<v1::RecordsCaptureReport> {
        let [asked, whole, incomplete, refused] = [&self.asked, &self.whole, &self.incomplete, &self.refused].map(|count| count.load(Relaxed));
        let [modules_refused, probes_failed, code_missing] = {
            let lost = self.lost.lock().unwrap_or_else(|e| e.into_inner());
            [ProgramLost::ModuleRefused, ProgramLost::ProbeFailed, ProgramLost::CodeMissing].map(|why| lost.iter().filter(|lost| lost.0 == why).count() as u64)
        };
        (asked + whole + incomplete + refused + modules_refused + probes_failed + code_missing != 0)
            .then_some(v1::RecordsCaptureReport { asked, whole, incomplete, refused, modules_refused, probes_failed, code_missing })
    }
}
