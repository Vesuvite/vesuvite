use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use vesuvite_shader::FloatContract;

use super::manifest::*;
use super::types::*;
use crate::gpu::VK_PIPELINE_CACHE_HEADER_V1_LEN;

const RESET_WORKING_TEXTURE_CASE: &str = "cap1:cs.6daa342503914b24#2";
const V2_RESET_WORKING_TEXTURE_RADV_BLAKE3: &str =
    "20c67d2f0281ccc5e41bfb43434220bb0a4c7e41e29fa196bb9e84eb7f252337";
const V2_FULL_SUBGROUP_CASES: [&str; 2] = ["cap0:cs.b83629b90cd2b7bc#0", "cap1:cs.6f3102255ddcda63#2"];

fn is_radv(target: TargetId) -> bool {
    matches!(target, TargetId::RadvW64 | TargetId::RadvW32)
}

/// The frozen (v1-era) golden, except the two verified v2 differences on RADV (v1 float-on-R32_UINT UB; v1 never set full subgroups).
fn effective_target_golden<'a>(case: &CaseId, target: TargetId, golden: &'a GoldenTargetEntry) -> Cow<'a, GoldenTargetEntry> {
    if !is_radv(target) {
        return Cow::Borrowed(golden);
    }
    if case.0 == RESET_WORKING_TEXTURE_CASE {
        let mut entry = golden.clone();
        entry.output_blake3 = V2_RESET_WORKING_TEXTURE_RADV_BLAKE3.to_owned();
        return Cow::Owned(entry);
    }
    if V2_FULL_SUBGROUP_CASES.contains(&case.0.as_str()) {
        let mut entry = golden.clone();
        entry.stage_waves.insert(
            StageRole::Compute,
            StageWaveEvidence::Pinned { wave: target.expected_wave(), full_subgroups: true },
        );
        return Cow::Owned(entry);
    }
    Cow::Borrowed(golden)
}

/// The golden a (case, target) is held to, with the verified v2 RADV overrides applied; always the `Exact` output.
pub fn accepted_golden<'a>(manifest: &'a GoldenManifest, case: &CaseId, target: TargetId) -> Option<Cow<'a, GoldenTargetEntry>> {
    manifest.cases.get(case).and_then(|c| c.targets.get(&target)).map(|g| effective_target_golden(case, target, g))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowState {
    Pending,
    Executed(CaseExecutionResult),
    PreExecFailed(String),
    UnexpectedSkipped(String),
}

impl RowState {
    fn label(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Executed(_) => "executed",
            Self::PreExecFailed(_) => "pre_exec_failed",
            Self::UnexpectedSkipped(_) => "unexpected_skipped",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ReplayLedger {
    pub frozen_plan: FrozenCoveragePlan,
    pub targets: BTreeSet<TargetId>,
    pub rows: BTreeMap<(CaseId, TargetId), RowState>,
    pub cold_warm: BTreeMap<(CaseId, TargetId), ColdWarmProofResult>,
    pub cold_warm_failures: Vec<String>,
    /// The float contract every row on a target was translated and attested under.
    pub float_contracts: BTreeMap<TargetId, FloatContract>,
    pub nv_observation: BTreeMap<(CaseId, TargetId), NvObservationEvidence>,
    pub nv_observation_failures: Vec<String>,
    pub recording_errors: Vec<String>,
    pub loop_report_instrumented: bool,
    pub loop_limit: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TargetAcceptance {
    pub float_contract: FloatContract,
    pub executed: usize,
    pub compared: usize,
    pub changed: usize,
    /// Compared `NvObservation` rows accepted through a typed diff rather than digest equality.
    pub typed_diffed: usize,
    pub witnesses_verified: usize,
    pub cold_blob_bytes: u64,
    pub warm_blob_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedAcceptanceSummary {
    pub total_samples: usize,
    pub admitted: usize,
    pub excluded: usize,
    pub per_target: BTreeMap<TargetId, TargetAcceptance>,
}

impl fmt::Display for VerifiedAcceptanceSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "veprof live replay acceptance: total_samples={} admitted={} excluded={}",
            self.total_samples, self.admitted, self.excluded
        )?;
        for (target, a) in &self.per_target {
            write!(
                f,
                "\n  {target} ({:?}): executed={} compared={} changed={} typed_diffed={} cache_witnesses={} cold_blob_bytes={} warm_blob_bytes={}",
                a.float_contract,
                a.executed,
                a.compared,
                a.changed,
                a.typed_diffed,
                a.witnesses_verified,
                a.cold_blob_bytes,
                a.warm_blob_bytes
            )?;
        }
        Ok(())
    }
}

#[derive(Default)]
struct RowTally {
    pending: usize,
    pre_exec_failed: usize,
    unexpected_skipped: usize,
    executed: usize,
    compared: usize,
    changed: usize,
    typed_diffed: usize,
}

#[derive(Default)]
struct WaveTally {
    compared: usize,
    changed: usize,
}

fn evidence_wave(evidence: &StageWaveEvidence) -> Option<u32> {
    match evidence {
        StageWaveEvidence::FixedHardware { wave } | StageWaveEvidence::Pinned { wave, .. } => {
            Some(*wave)
        }
        StageWaveEvidence::Unpinned { .. } => None,
    }
}

fn admissible_wave(target: TargetId, wave: u32) -> bool {
    let host = target.expected_wave();
    wave == host || (host == 64 && wave == 32)
}

fn has_wave_evidence(
    stage_waves: &BTreeMap<StageRole, StageWaveEvidence>,
    wave: u32,
) -> bool {
    stage_waves.values().any(|e| evidence_wave(e) == Some(wave))
}

pub fn expected_wave_roles(candidate: &Stage1Candidate) -> BTreeSet<StageRole> {
    let mut roles: BTreeSet<StageRole> = candidate.stage_combo.roles().iter().copied().collect();
    if candidate.rect_list_gs_needed {
        roles.insert(StageRole::Geometry);
    }
    roles
}

/// Whether `row` is an accepted output: `Exact` needs the golden digest; `NvObservation` needs `evidence` whose current same-device `Exact` run passes the full golden check, plus a passing typed diff from a clean rerun when the row is off the golden.
fn accept_output(
    case: &CaseId,
    target: TargetId,
    row: &CaseExecutionResult,
    expected_roles: Option<&BTreeSet<StageRole>>,
    golden: &GoldenTargetEntry,
    contract: Option<FloatContract>,
    evidence: Option<&NvObservationEvidence>,
) -> Result<(), Vec<String>> {
    let at = format!("{case} on {target}");
    let on_golden = row.output_blake3 == golden.output_blake3;
    let ev = match contract {
        None => return Err(vec![format!("{at}: no float contract recorded for {target}")]),
        Some(FloatContract::Exact) if on_golden => return Ok(()),
        Some(FloatContract::Exact) => {
            return Err(vec![format!("{at}: output_blake3 {} != golden {}", row.output_blake3, golden.output_blake3)]);
        }
        Some(FloatContract::NvObservation) => evidence.ok_or_else(|| {
            vec![format!("{at}: NvObservation row has no same-device Exact attestation (output_blake3 {})", row.output_blake3)]
        })?,
    };
    let mut errors = Vec::new();
    if ev.case_id != *case || ev.target != target {
        errors.push(format!("{at}: typed-diff evidence is for {} on {}", ev.case_id, ev.target));
    }
    let mut exact_errors = Vec::new();
    check_row(case, target, &ev.exact, expected_roles, Some(golden), Some(FloatContract::Exact), None, &mut exact_errors);
    errors.extend(exact_errors.into_iter().map(|e| format!("exact reference: {e}")));
    match (&ev.typed, on_golden) {
        (None, true) => {}
        (Some(_), true) => errors.push(format!("{at}: row already matches the Exact golden; no typed diff may stand in for it")),
        (None, false) => errors.push(format!(
            "{at}: NvObservation output_blake3 {} != Exact golden {} and no typed-diff evidence was recorded",
            row.output_blake3, golden.output_blake3
        )),
        (Some(t), false) => check_typed(&at, case, target, row, expected_roles, &ev.exact, t, &mut errors),
    }
    if errors.is_empty() { Ok(()) } else { Err(errors) }
}

/// The typed rerun must be the row's readback, executed clean, and within the typed tolerance of `exact`.
#[allow(clippy::too_many_arguments)]
fn check_typed(
    at: &str,
    case: &CaseId,
    target: TargetId,
    row: &CaseExecutionResult,
    expected_roles: Option<&BTreeSet<StageRole>>,
    exact: &CaseExecutionResult,
    t: &TypedNvObservation,
    errors: &mut Vec<String>,
) {
    if (&t.nvobs.output_blake3, t.nvobs.total_output_bytes) != (&row.output_blake3, row.total_output_bytes) {
        errors.push(format!(
            "{at}: typed-diff evidence diffed nvobs {} ({} B) but the row is {} ({} B)",
            t.nvobs.output_blake3, t.nvobs.total_output_bytes, row.output_blake3, row.total_output_bytes
        ));
    }
    let mut run_errors = Vec::new();
    check_execution(case, target, &t.nvobs, expected_roles, &mut run_errors);
    errors.extend(run_errors.into_iter().map(|e| format!("typed nvobs rerun: {e}")));
    if !t.diff.passed() {
        errors.push(format!("{at}: typed NvObservation-vs-Exact diff failed: {}", t.diff.failures.join(" | ")));
    }
    if t.diff.total_elements == 0 {
        errors.push(format!("{at}: typed NvObservation-vs-Exact diff compared no elements"));
    }
    if t.diff.exact_bytes_match {
        errors.push(format!(
            "{at}: typed diff claims byte-identical readbacks yet nvobs {} != exact {}",
            t.nvobs.output_blake3, exact.output_blake3
        ));
    }
}

/// One execution's binding to its row, its stage roles and waves, and its clean status (repeats, loop cap, faults).
fn check_execution(
    case: &CaseId,
    target: TargetId,
    result: &CaseExecutionResult,
    expected_roles: Option<&BTreeSet<StageRole>>,
    errors: &mut Vec<String>,
) {
    let at = format!("{case} on {target}");
    if result.case_id != *case || result.target != target {
        errors.push(format!("{at}: row holds the result for {} on {}", result.case_id, result.target));
    }
    match expected_roles {
        None => errors.push(format!("{at}: executed row for a case that is not admitted")),
        Some(want) => {
            let have: BTreeSet<StageRole> = result.stage_waves.keys().copied().collect();
            if have != *want {
                errors.push(format!("{at}: stage_waves roles {have:?} != expected {want:?}"));
            }
        }
    }
    for (flag, name) in [
        (result.repeats_matched, "repeats_matched"),
        (result.loop_report_zero, "loop_report_zero"),
        (result.faults_zero, "faults_zero"),
        (result.loop_report_instrumented, "loop_report_instrumented"),
    ] {
        if !flag {
            errors.push(format!("{at}: {name} is false"));
        }
    }
    for (role, evidence) in &result.stage_waves {
        if let Some(wave) = evidence_wave(evidence)
            && !admissible_wave(target, wave)
        {
            errors.push(format!(
                "{at}: stage_waves {role:?} reports wave {wave}, not admissible on host wave {}",
                target.expected_wave()
            ));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_row(
    case: &CaseId,
    target: TargetId,
    result: &CaseExecutionResult,
    expected_roles: Option<&BTreeSet<StageRole>>,
    golden: Option<&GoldenTargetEntry>,
    contract: Option<FloatContract>,
    evidence: Option<&NvObservationEvidence>,
    errors: &mut Vec<String>,
) -> bool {
    let before = errors.len();
    let at = format!("{case} on {target}");
    check_execution(case, target, result, expected_roles, errors);
    match golden {
        None => errors.push(format!("{at}: no golden entry in manifest")),
        Some(g) => {
            if let Err(e) = accept_output(case, target, result, expected_roles, g, contract, evidence) {
                errors.extend(e);
            }
            if result.total_output_bytes != g.total_output_bytes {
                errors.push(format!(
                    "{at}: total_output_bytes {} != golden {}",
                    result.total_output_bytes, g.total_output_bytes
                ));
            }
            if result.stage_waves != g.stage_waves {
                errors.push(format!(
                    "{at}: stage_waves {:?} != golden {:?}",
                    result.stage_waves, g.stage_waves
                ));
            }
        }
    }
    errors.len() == before
}

impl ReplayLedger {
    pub fn from_frozen_plan(
        plan: FrozenCoveragePlan,
        targets: &[TargetId],
        float_contracts: BTreeMap<TargetId, FloatContract>,
        loop_report_instrumented: bool,
        loop_limit: u32,
    ) -> Self {
        let targets: BTreeSet<TargetId> = targets.iter().copied().collect();
        let rows = plan
            .admitted
            .iter()
            .flat_map(|sample| {
                targets
                    .iter()
                    .map(move |&t| ((sample.candidate.case_id.clone(), t), RowState::Pending))
            })
            .collect();
        Self {
            frozen_plan: plan,
            targets,
            rows,
            cold_warm: BTreeMap::new(),
            cold_warm_failures: Vec::new(),
            float_contracts,
            nv_observation: BTreeMap::new(),
            nv_observation_failures: Vec::new(),
            recording_errors: Vec::new(),
            loop_report_instrumented,
            loop_limit,
        }
    }

    fn set_row(&mut self, case_id: &CaseId, target: TargetId, what: &str, state: RowState) {
        match self.rows.get_mut(&(case_id.clone(), target)) {
            None => self
                .recording_errors
                .push(format!("{what}: unknown row {case_id} on {target}")),
            Some(slot) if matches!(slot, RowState::Pending) => *slot = state,
            Some(existing) => self.recording_errors.push(format!(
                "{what}: duplicate record for {case_id} on {target} (row already {})",
                existing.label()
            )),
        }
    }

    pub fn record_execution(&mut self, result: CaseExecutionResult) {
        let (case_id, target) = (result.case_id.clone(), result.target);
        self.set_row(&case_id, target, "record_execution", RowState::Executed(result));
    }

    pub fn record_pre_exec_failure(&mut self, case_id: &CaseId, target: TargetId, reason: String) {
        self.set_row(case_id, target, "record_pre_exec_failure", RowState::PreExecFailed(reason));
    }

    pub fn record_unexpected_skip(&mut self, case_id: &CaseId, target: TargetId, reason: String) {
        self.set_row(case_id, target, "record_unexpected_skip", RowState::UnexpectedSkipped(reason));
    }

    pub fn record_cold_warm(&mut self, proof: ColdWarmProofResult) {
        let key = (proof.case_id.clone(), proof.target);
        if !self.rows.contains_key(&key) {
            self.recording_errors.push(format!(
                "record_cold_warm: unknown row {} on {}",
                proof.case_id, proof.target
            ));
            return;
        }
        match self.cold_warm.entry(key) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(proof);
            }
            std::collections::btree_map::Entry::Occupied(_) => {
                self.recording_errors.push(format!(
                    "record_cold_warm: duplicate cold/warm proof for {} on {}",
                    proof.case_id, proof.target
                ));
            }
        }
    }

    pub fn record_cold_warm_failure(&mut self, case_id: &CaseId, target: TargetId, reason: String) {
        self.cold_warm_failures
            .push(format!("{case_id} on {target}: {reason}"));
    }

    pub fn record_nv_observation(&mut self, evidence: NvObservationEvidence) {
        let key = (evidence.case_id.clone(), evidence.target);
        if !self.rows.contains_key(&key) {
            self.recording_errors
                .push(format!("record_nv_observation: unknown row {} on {}", key.0, key.1));
        } else if self.nv_observation.insert(key.clone(), evidence).is_some() {
            self.recording_errors
                .push(format!("record_nv_observation: duplicate typed-diff evidence for {} on {}", key.0, key.1));
        }
    }

    pub fn record_nv_observation_failure(&mut self, case_id: &CaseId, target: TargetId, reason: String) {
        self.nv_observation_failures.push(format!("{case_id} on {target}: {reason}"));
    }

    fn expected_roles(&self, case: &CaseId) -> Option<BTreeSet<StageRole>> {
        self.frozen_plan
            .admitted
            .iter()
            .find(|s| s.candidate.case_id == *case)
            .map(|s| expected_wave_roles(&s.candidate))
    }

    /// The output digest cold and warm cache runs must both reproduce: the golden under `Exact`, the accepted main-row output under `NvObservation`.
    fn witness_digest(&self, case: &CaseId, target: TargetId, golden: &GoldenTargetEntry) -> Result<(String, &'static str), String> {
        match self.float_contracts.get(&target) {
            None => Err(format!("no float contract recorded for {target}")),
            Some(FloatContract::Exact) => Ok((golden.output_blake3.clone(), "golden")),
            Some(&contract @ FloatContract::NvObservation) => {
                let Some(RowState::Executed(row)) = self.rows.get(&(case.clone(), target)) else {
                    return Err("no executed NvObservation main row to accept".into());
                };
                let roles = self.expected_roles(case);
                let evidence = self.nv_observation.get(&(case.clone(), target));
                accept_output(case, target, row, roles.as_ref(), golden, Some(contract), evidence)
                    .map(|()| (row.output_blake3.clone(), "accepted NvObservation"))
                    .map_err(|e| format!("NvObservation main row is not accepted ({})", e.join("; ")))
            }
        }
    }

    fn verify_float_contracts(&self, errors: &mut Vec<String>) {
        for target in &self.targets {
            match self.float_contracts.get(target) {
                None => errors.push(format!("{target}: no float contract recorded")),
                Some(FloatContract::NvObservation) if is_radv(*target) => {
                    errors.push(format!("{target}: RADV must translate under FloatContract::Exact, not NvObservation"));
                }
                Some(_) => {}
            }
        }
        for target in self.float_contracts.keys().filter(|t| !self.targets.contains(t)) {
            errors.push(format!("{target}: float contract recorded for a target outside the ledger"));
        }
        errors.extend(self.nv_observation_failures.iter().map(|f| format!("typed-diff failure: {f}")));
        for (case, target) in self.nv_observation.keys() {
            let at = format!("typed-diff evidence for {case} on {target}");
            if self.float_contracts.get(target) != Some(&FloatContract::NvObservation) {
                errors.push(format!("{at}: target is not running FloatContract::NvObservation"));
            }
            if !matches!(self.rows.get(&(case.clone(), *target)), Some(RowState::Executed(_))) {
                errors.push(format!("{at}: no executed row to back"));
            }
        }
    }

    pub fn verify_acceptance(
        &self,
        manifest: &GoldenManifest,
    ) -> Result<VerifiedAcceptanceSummary, Vec<String>> {
        let mut errors = Vec::new();
        if let Err(e) = manifest.validate() {
            errors.push(format!("golden manifest invalid: {e}"));
        }
        errors.extend(self.recording_errors.iter().map(|e| format!("recording error: {e}")));

        let required: BTreeSet<TargetId> = REQUIRED_TARGETS.into_iter().collect();
        if self.targets != required {
            errors.push(format!(
                "target set {:?} != required {required:?}",
                self.targets
            ));
        }

        self.verify_pinned_inputs(manifest, &mut errors);
        self.verify_float_contracts(&mut errors);
        self.verify_coverage(manifest, &mut errors);
        let mut per_target = self.verify_rows(manifest, &mut errors);
        self.verify_witnesses(manifest, &mut per_target, &mut errors);

        if !errors.is_empty() {
            return Err(errors);
        }
        let plan = &self.frozen_plan;
        Ok(VerifiedAcceptanceSummary {
            total_samples: plan.total_samples,
            admitted: plan.admitted.len(),
            excluded: plan.excluded_counts.values().sum(),
            per_target,
        })
    }

    fn verify_pinned_inputs(&self, manifest: &GoldenManifest, errors: &mut Vec<String>) {
        if manifest.pinned_inputs != expected_pinned_inputs() {
            errors.push(format!(
                "pinned_inputs {:?} != expected {:?}",
                manifest.pinned_inputs,
                expected_pinned_inputs()
            ));
        }
        if manifest.translation_switches != expected_translation_switches() {
            errors.push(format!(
                "translation_switches {:?} != expected {:?}",
                manifest.translation_switches,
                expected_translation_switches()
            ));
        }
        if !self.loop_report_instrumented {
            errors.push("live loop_report_instrumented is false".into());
        }
        let default_limit = vesuvite_shader::emit::DEFAULT_LOOP_LIMIT;
        if self.loop_limit != default_limit {
            errors.push(format!("live loop_limit {} != DEFAULT_LOOP_LIMIT {default_limit}", self.loop_limit));
        }
    }

    fn verify_coverage(&self, manifest: &GoldenManifest, errors: &mut Vec<String>) {
        let plan = &self.frozen_plan;
        if plan.total_samples != manifest.admission_summary.total_samples {
            errors.push(format!(
                "total_samples {} != golden {}",
                plan.total_samples, manifest.admission_summary.total_samples
            ));
        }
        if plan.dispositions != manifest.dispositions {
            let drifted: Vec<String> = plan
                .dispositions
                .iter()
                .filter(|(id, d)| manifest.dispositions.get(*id) != Some(*d))
                .map(|(id, _)| id.to_string())
                .chain(
                    manifest
                        .dispositions
                        .keys()
                        .filter(|id| !plan.dispositions.contains_key(*id))
                        .map(ToString::to_string),
                )
                .collect();
            errors.push(format!(
                "dispositions drifted from golden for {} case(s): {drifted:?}",
                drifted.len()
            ));
        }
        if plan.excluded_counts != manifest.admission_summary.excluded_by_reason {
            errors.push(format!(
                "excluded_counts {:?} != golden {:?}",
                plan.excluded_counts, manifest.admission_summary.excluded_by_reason
            ));
        }
        let admitted: BTreeSet<&CaseId> =
            plan.admitted.iter().map(|s| &s.candidate.case_id).collect();
        let golden: BTreeSet<&CaseId> = manifest.cases.keys().collect();
        for id in admitted.difference(&golden) {
            errors.push(format!("extra case {id}: admitted live but absent from golden manifest"));
        }
        for id in golden.difference(&admitted) {
            errors.push(format!("missing case {id}: in golden manifest but not admitted live"));
        }
        for sample in &plan.admitted {
            let id = &sample.candidate.case_id;
            if let Some(case) = manifest.cases.get(id)
                && case.stage_combo != sample.candidate.stage_combo
            {
                errors.push(format!(
                    "case {id} stage combo {} != golden {}",
                    sample.candidate.stage_combo.as_str(),
                    case.stage_combo.as_str()
                ));
            }
        }
    }

    fn verify_rows(
        &self,
        manifest: &GoldenManifest,
        errors: &mut Vec<String>,
    ) -> BTreeMap<TargetId, TargetAcceptance> {
        let mut tallies: BTreeMap<TargetId, RowTally> =
            self.targets.iter().map(|&t| (t, RowTally::default())).collect();
        let mut by_combo: BTreeMap<(StageCombo, TargetId), usize> = BTreeMap::new();
        let mut by_wave: BTreeMap<TargetId, WaveTally> = BTreeMap::new();
        let admitted: BTreeMap<&CaseId, &Stage1Candidate> = self
            .frozen_plan
            .admitted
            .iter()
            .map(|s| (&s.candidate.case_id, &s.candidate))
            .collect();

        for ((case, target), state) in &self.rows {
            let tally = tallies.entry(*target).or_default();
            match state {
                RowState::Pending => tally.pending += 1,
                RowState::PreExecFailed(reason) => {
                    tally.pre_exec_failed += 1;
                    errors.push(format!("{case} on {target}: pre_exec_failed: {reason}"));
                }
                RowState::UnexpectedSkipped(reason) => {
                    tally.unexpected_skipped += 1;
                    errors.push(format!("{case} on {target}: unexpected_skipped: {reason}"));
                }
                RowState::Executed(result) => {
                    tally.executed += 1;
                    let golden = accepted_golden(manifest, case, *target);
                    let candidate = admitted.get(case).copied();
                    let expected_roles = candidate.map(expected_wave_roles);
                    let contract = self.float_contracts.get(target).copied();
                    let evidence = self.nv_observation.get(&(case.clone(), *target));
                    if !check_row(case, *target, result, expected_roles.as_ref(), golden.as_deref(), contract, evidence, errors) {
                        continue;
                    }
                    tally.compared += 1;
                    tally.typed_diffed += usize::from(golden.is_some_and(|g| g.output_blake3 != result.output_blake3));
                    let changed = result.changed_from_baseline;
                    tally.changed += usize::from(changed);
                    if let Some(c) = candidate {
                        *by_combo.entry((c.stage_combo, *target)).or_insert(0) += 1;
                    }
                    if has_wave_evidence(&result.stage_waves, target.expected_wave()) {
                        let w = by_wave.entry(*target).or_default();
                        w.compared += 1;
                        w.changed += usize::from(changed);
                    }
                }
            }
        }

        let expected_admitted = self.frozen_plan.admitted.len();
        for (target, t) in &tallies {
            if t.pending > 0 {
                errors.push(format!(
                    "{target}: {} pending row(s) left unrecorded (executed={} pre_exec_failed={} unexpected_skipped={} expected={expected_admitted})",
                    t.pending, t.executed, t.pre_exec_failed, t.unexpected_skipped
                ));
            } else if t.executed + t.pre_exec_failed + t.unexpected_skipped != expected_admitted {
                errors.push(format!(
                    "{target}: conservation mismatch: executed={} + pre_exec_failed={} + unexpected_skipped={} != expected={expected_admitted}",
                    t.executed, t.pre_exec_failed, t.unexpected_skipped
                ));
            }
        }

        for target in REQUIRED_TARGETS {
            let (compared, changed, executed) = tallies
                .get(&target)
                .map_or((0, 0, 0), |t| (t.compared, t.changed, t.executed));
            if compared == 0 {
                errors.push(format!("{target}: compared == 0 (executed={executed})"));
            } else if changed == 0 {
                errors.push(format!("{target}: changed == 0 (compared={compared})"));
            }
            let wave = target.expected_wave();
            let w = by_wave.get(&target);
            if w.is_none_or(|w| w.compared == 0) {
                errors.push(format!(
                    "{target} wave{wave}: compared == 0 among rows with fixed/pinned wave{wave} evidence"
                ));
            } else if w.is_some_and(|w| w.changed == 0) {
                errors.push(format!(
                    "{target} wave{wave}: changed == 0 among rows with fixed/pinned wave{wave} evidence"
                ));
            }
            for combo in manifest.cases.values().map(|c| c.stage_combo).collect::<BTreeSet<_>>() {
                if by_combo.get(&(combo, target)).copied().unwrap_or(0) == 0 {
                    errors.push(format!(
                        "stage combo {} on {target}: compared == 0",
                        combo.as_str()
                    ));
                }
            }
        }

        tallies
            .into_iter()
            .map(|(target, t)| {
                (
                    target,
                    TargetAcceptance {
                        float_contract: self.float_contracts.get(&target).copied().unwrap_or_default(),
                        executed: t.executed,
                        compared: t.compared,
                        changed: t.changed,
                        typed_diffed: t.typed_diffed,
                        ..TargetAcceptance::default()
                    },
                )
            })
            .collect()
    }

    fn verify_witnesses(
        &self,
        manifest: &GoldenManifest,
        per_target: &mut BTreeMap<TargetId, TargetAcceptance>,
        errors: &mut Vec<String>,
    ) {
        errors.extend(
            self.cold_warm_failures
                .iter()
                .map(|f| format!("cold/warm failure: {f}")),
        );
        let mut combo_has_full_change: BTreeSet<StageCombo> = BTreeSet::new();
        for (case_id, case) in &manifest.cases {
            let all_changed = REQUIRED_TARGETS.iter().all(|&t| {
                matches!(
                    self.rows.get(&(case_id.clone(), t)),
                    Some(RowState::Executed(r)) if r.changed_from_baseline
                )
            });
            if all_changed {
                combo_has_full_change.insert(case.stage_combo);
            }
        }
        let mut any_witness_changed_all_targets = false;
        for (combo, id) in &manifest.cache_witness_ids {
            let Some(case) = manifest.cases.get(id).filter(|c| c.stage_combo == *combo) else {
                errors.push(format!(
                    "cache witness {id} is not an admitted {} case in the golden manifest",
                    combo.as_str()
                ));
                continue;
            };
            let combo_requires_change = combo_has_full_change.contains(combo);
            let mut witness_changed_all_targets = true;
            for target in REQUIRED_TARGETS {
                let at = format!("cache witness {id} ({}) on {target}", combo.as_str());
                let Some(proof) = self.cold_warm.get(&(id.clone(), target)) else {
                    witness_changed_all_targets = false;
                    errors.push(format!("{at}: no cold/warm proof recorded"));
                    continue;
                };
                let before = errors.len();
                if proof.case_id != *id || proof.target != target {
                    errors.push(format!("{at}: proof is for {} on {}", proof.case_id, proof.target));
                }
                if proof.stage_combo != *combo {
                    errors.push(format!(
                        "{at}: proof stage combo {} != {}",
                        proof.stage_combo.as_str(),
                        combo.as_str()
                    ));
                }
                for (bytes, name) in [(proof.cold_blob_bytes, "cold_blob_bytes"), (proof.warm_blob_bytes, "warm_blob_bytes")] {
                    if bytes <= VK_PIPELINE_CACHE_HEADER_V1_LEN {
                        errors.push(format!(
                            "{at}: {name} {bytes} holds no pipeline data past the {VK_PIPELINE_CACHE_HEADER_V1_LEN}-byte header"
                        ));
                    }
                }
                if proof.cold_blake3 != proof.warm_blake3 {
                    errors.push(format!(
                        "{at}: cold_blake3 != warm_blake3 ({} vs {})",
                        proof.cold_blake3, proof.warm_blake3
                    ));
                }
                if let Some(golden) = case.targets.get(&target).map(|g| effective_target_golden(id, target, g)) {
                    match self.witness_digest(id, target, &golden) {
                        Ok((accepted, label)) => {
                            for (digest, name) in [(&proof.cold_blake3, "cold_blake3"), (&proof.warm_blake3, "warm_blake3")] {
                                if *digest != accepted {
                                    errors.push(format!("{at}: {name} {digest} != {label} output_blake3 {accepted}"));
                                }
                            }
                        }
                        Err(e) => errors.push(format!("{at}: no accepted output to bind cold/warm digests to: {e}")),
                    }
                    if proof.total_output_bytes != golden.total_output_bytes {
                        errors.push(format!(
                            "{at}: total_output_bytes {} != golden {}",
                            proof.total_output_bytes, golden.total_output_bytes
                        ));
                    }
                    if proof.stage_waves != golden.stage_waves {
                        errors.push(format!(
                            "{at}: stage_waves {:?} != golden {:?}",
                            proof.stage_waves, golden.stage_waves
                        ));
                    }
                }
                if let Some(RowState::Executed(main_row)) = self.rows.get(&(id.clone(), target))
                    && proof.changed_from_baseline != main_row.changed_from_baseline
                {
                    errors.push(format!(
                        "{at}: changed_from_baseline {} != main execution {}",
                        proof.changed_from_baseline, main_row.changed_from_baseline
                    ));
                }
                if combo_requires_change && !proof.changed_from_baseline {
                    errors.push(format!("{at}: changed_from_baseline is false"));
                }
                for (flag, name) in [
                    (proof.warm_cache_hit_feedback, "warm_cache_hit_feedback"),
                    (proof.empty_cache_negative_control_ok, "empty_cache_negative_control_ok"),
                    (proof.uuid_tamper_rejected, "uuid_tamper_rejected"),
                ] {
                    if !flag {
                        errors.push(format!("{at}: {name} is false"));
                    }
                }
                if !proof.changed_from_baseline || errors.len() > before {
                    witness_changed_all_targets = false;
                }
                if errors.len() == before {
                    let a = per_target.entry(target).or_default();
                    a.witnesses_verified += 1;
                    a.cold_blob_bytes += proof.cold_blob_bytes as u64;
                    a.warm_blob_bytes += proof.warm_blob_bytes as u64;
                }
            }
            if witness_changed_all_targets {
                any_witness_changed_all_targets = true;
            }
        }
        if !any_witness_changed_all_targets {
            errors.push(format!(
                "no cache witness proved changed_from_baseline == true on all of {REQUIRED_TARGETS:?}"
            ));
        }
        let witness_ids: BTreeSet<&CaseId> = manifest.cache_witness_ids.values().collect();
        for (case_id, target) in self.cold_warm.keys() {
            if !witness_ids.contains(case_id) {
                errors.push(format!(
                    "cold/warm proof recorded for {case_id} on {target}, which is not a manifest cache witness"
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::diff::{OutputClass, TypedOutput, compare_outputs};
    use super::super::manifest::test_fixtures::*;
    use super::*;

    type Results = BTreeMap<(CaseId, TargetId), CaseExecutionResult>;

    struct Harness {
        fx: Fixture,
        manifest: GoldenManifest,
        ledger: ReplayLedger,
    }

    impl Harness {
        fn row(&mut self, id: &CaseId, target: TargetId) -> &mut CaseExecutionResult {
            match self.ledger.rows.get_mut(&(id.clone(), target)) {
                Some(RowState::Executed(r)) => r,
                other => panic!("row {id} on {target} is not executed: {other:?}"),
            }
        }

        fn proof(&mut self, id: &CaseId, target: TargetId) -> &mut ColdWarmProofResult {
            self.ledger
                .cold_warm
                .get_mut(&(id.clone(), target))
                .expect("proof recorded")
        }

        fn errors(&self) -> Vec<String> {
            self.ledger.verify_acceptance(&self.manifest).unwrap_err()
        }

        fn assert_rejects(&self, needle: &str) {
            let errors = self.errors();
            assert!(
                errors.iter().any(|e| e.contains(needle)),
                "no error contains {needle:?}: {errors:#?}"
            );
        }
    }

    fn proof_from(
        result: &CaseExecutionResult,
        combo: StageCombo,
        cold_blob_bytes: usize,
    ) -> ColdWarmProofResult {
        ColdWarmProofResult {
            case_id: result.case_id.clone(),
            target: result.target,
            stage_combo: combo,
            cold_blake3: result.output_blake3.clone(),
            warm_blake3: result.output_blake3.clone(),
            total_output_bytes: result.total_output_bytes,
            changed_from_baseline: result.changed_from_baseline,
            cold_blob_bytes,
            warm_blob_bytes: cold_blob_bytes / 2,
            warm_cache_hit_feedback: true,
            empty_cache_negative_control_ok: true,
            uuid_tamper_rejected: true,
            stage_waves: result.stage_waves.clone(),
        }
    }

    fn blank_ledger(fx: &Fixture, targets: &[TargetId]) -> ReplayLedger {
        ReplayLedger::from_frozen_plan(
            fx.plan.clone(),
            targets,
            targets.iter().map(|&t| (t, FloatContract::Exact)).collect(),
            true,
            vesuvite_shader::emit::DEFAULT_LOOP_LIMIT,
        )
    }

    fn harness_with(mutate: impl FnOnce(&mut Results)) -> Harness {
        let mut fx = fixture();
        mutate(&mut fx.results);
        let manifest = build_golden_manifest(
            &fx.plan,
            &fx.results,
            fx.witnesses.clone(),
            true,
            vesuvite_shader::emit::DEFAULT_LOOP_LIMIT,
        )
        .expect("manifest builds");
        let mut ledger = blank_ledger(&fx, &REQUIRED_TARGETS);
        for result in fx.results.values() {
            ledger.record_execution(result.clone());
        }
        for (&combo, id) in &fx.witnesses {
            for target in REQUIRED_TARGETS {
                ledger.record_cold_warm(proof_from(&fx.results[&(id.clone(), target)], combo, 4096));
            }
        }
        Harness { fx, manifest, ledger }
    }

    fn harness() -> Harness {
        harness_with(|_| {})
    }

    #[test]
    fn happy_path_verifies_and_summarizes() {
        let h = harness();
        assert!(h.ledger.recording_errors.is_empty());
        let summary = h.ledger.verify_acceptance(&h.manifest).unwrap();
        assert_eq!(
            (summary.total_samples, summary.admitted, summary.excluded),
            (4, 3, 1)
        );
        for target in REQUIRED_TARGETS {
            let a = summary.per_target[&target];
            let changed = if target == TargetId::RadvW32 { 2 } else { 3 };
            assert_eq!((a.executed, a.compared, a.changed), (3, 3, changed), "{target}");
            assert_eq!(a.witnesses_verified, 2);
            assert_eq!((a.cold_blob_bytes, a.warm_blob_bytes), (8192, 4096));
        }
        let text = summary.to_string();
        assert!(text.contains("total_samples=4") && text.contains("radv_w32 (Exact): executed=3"), "{text}");
    }

    #[test]
    fn every_admitted_case_target_pair_starts_pending() {
        let fx = fixture();
        let ledger = blank_ledger(&fx, &REQUIRED_TARGETS);
        assert_eq!(ledger.rows.len(), 3 * REQUIRED_TARGETS.len());
        assert!(ledger.rows.values().all(|s| *s == RowState::Pending));
        assert!(!ledger.rows.keys().any(|(id, _)| *id == fx.excluded));
    }

    #[test]
    fn rejects_missing_required_target() {
        let fx = fixture();
        let mut ledger = blank_ledger(&fx, &[TargetId::Rtx4090W32, TargetId::RadvW64]);
        for result in fx.results.values() {
            ledger.record_execution(result.clone());
        }
        assert!(!ledger.recording_errors.is_empty());
        let manifest = fixture_manifest(&fx);
        let errors = ledger.verify_acceptance(&manifest).unwrap_err();
        assert!(errors.iter().any(|e| e.contains("target set")), "{errors:#?}");
        assert!(errors.iter().any(|e| e.contains("radv_w32: compared == 0")), "{errors:#?}");
    }

    #[test]
    fn rejects_pending_rows() {
        let fx = fixture();
        let manifest = fixture_manifest(&fx);
        let mut ledger = blank_ledger(&fx, &REQUIRED_TARGETS);
        let skipped_key = (fx.vs_ps.clone(), TargetId::RadvW64);
        for (key, result) in &fx.results {
            if *key != skipped_key {
                ledger.record_execution(result.clone());
            }
        }
        for (&combo, id) in &fx.witnesses {
            for target in REQUIRED_TARGETS {
                ledger.record_cold_warm(proof_from(&fx.results[&(id.clone(), target)], combo, 4096));
            }
        }
        let errors = ledger.verify_acceptance(&manifest).unwrap_err();
        assert!(
            errors.iter().any(|e| e.contains("radv_w64: 1 pending row(s)")),
            "{errors:#?}"
        );
    }

    #[test]
    fn rejects_duplicate_and_unknown_recordings() {
        let mut h = harness();
        let dup = h.fx.results[&(h.fx.vs_ps.clone(), TargetId::RadvW32)].clone();
        h.ledger.record_execution(dup.clone());
        h.ledger
            .record_pre_exec_failure(&h.fx.vs_ps.clone(), TargetId::RadvW32, "late".into());
        h.ledger
            .record_unexpected_skip(&h.fx.vs_ps.clone(), TargetId::RadvW32, "late".into());
        assert_eq!(h.ledger.recording_errors.len(), 3);
        assert!(h.ledger.recording_errors.iter().all(|e| e.contains("duplicate")));
        h.assert_rejects("recording error");
        assert!(matches!(
            h.ledger.rows[&(h.fx.vs_ps.clone(), TargetId::RadvW32)],
            RowState::Executed(_)
        ));

        let mut h = harness();
        let mut unknown = h.fx.results[&(h.fx.vs_ps.clone(), TargetId::RadvW32)].clone();
        unknown.case_id = h.fx.excluded.clone();
        h.ledger.record_execution(unknown);
        h.ledger
            .record_pre_exec_failure(&h.fx.excluded.clone(), TargetId::RadvW32, "x".into());
        h.ledger
            .record_unexpected_skip(&h.fx.excluded.clone(), TargetId::RadvW32, "x".into());
        assert_eq!(h.ledger.recording_errors.len(), 3);
        assert!(h.ledger.recording_errors.iter().all(|e| e.contains("unknown row")));
        h.assert_rejects("recording error");
        assert!(!h.ledger.rows.keys().any(|(id, _)| *id == h.fx.excluded));
    }

    #[test]
    fn rejects_duplicate_and_unknown_cold_warm_recordings() {
        let mut h = harness();
        let witness = h.fx.cs_witness.clone();
        let dup = h.ledger.cold_warm[&(witness.clone(), TargetId::RadvW64)].clone();
        h.ledger.record_cold_warm(dup.clone());
        assert!(h.ledger.recording_errors[0].contains("duplicate cold/warm"));
        h.assert_rejects("recording error");

        let mut h = harness();
        let mut unknown = dup;
        unknown.case_id = h.fx.excluded.clone();
        h.ledger.record_cold_warm(unknown);
        assert!(h.ledger.recording_errors[0].contains("unknown row"));
        h.assert_rejects("recording error");
    }

    #[test]
    fn rejects_pre_exec_failed_and_unexpected_skipped_rows() {
        let fx = fixture();
        let manifest = fixture_manifest(&fx);
        for skip in [false, true] {
            let mut ledger = blank_ledger(&fx, &REQUIRED_TARGETS);
            for (key, result) in &fx.results {
                if *key == (fx.vs_ps.clone(), TargetId::RadvW64) {
                    let reason = "why".to_owned();
                    if skip {
                        ledger.record_unexpected_skip(&key.0, key.1, reason);
                    } else {
                        ledger.record_pre_exec_failure(&key.0, key.1, reason);
                    }
                } else {
                    ledger.record_execution(result.clone());
                }
            }
            for (&combo, id) in &fx.witnesses {
                for target in REQUIRED_TARGETS {
                    ledger.record_cold_warm(proof_from(&fx.results[&(id.clone(), target)], combo, 4096));
                }
            }
            let errors = ledger.verify_acceptance(&manifest).unwrap_err();
            let needle = if skip { "unexpected_skipped: why" } else { "pre_exec_failed: why" };
            assert!(errors.iter().any(|e| e.contains(needle)), "{errors:#?}");
        }
    }

    #[test]
    fn rejects_targets_with_no_compared_rows() {
        let mut h = harness();
        let ids: Vec<CaseId> = h.fx.plan.admitted.iter().map(|s| s.candidate.case_id.clone()).collect();
        for id in &ids {
            h.ledger
                .rows
                .insert((id.clone(), TargetId::RadvW32), RowState::PreExecFailed("gone".into()));
        }
        h.assert_rejects("radv_w32: compared == 0");
        h.assert_rejects("radv_w32 wave32: compared == 0");
        h.assert_rejects("stage combo vertex_pixel on radv_w32: compared == 0");
    }

    #[test]
    fn rejects_targets_with_no_changed_rows() {
        let mut h = harness();
        let ids: Vec<CaseId> = h.fx.plan.admitted.iter().map(|s| s.candidate.case_id.clone()).collect();
        for id in &ids {
            h.row(id, TargetId::RadvW64).changed_from_baseline = false;
        }
        h.assert_rejects("radv_w64: changed == 0");
        h.assert_rejects("radv_w64 wave64: changed == 0");
    }

    #[test]
    fn rejects_pinned_wave_without_changed_evidence() {
        let vs_ps = fixture().vs_ps;
        let mut h = harness_with(|results| {
            for role in StageCombo::VertexPixel.roles() {
                results
                    .get_mut(&(vs_ps.clone(), TargetId::RadvW64))
                    .unwrap()
                    .stage_waves
                    .insert(*role, StageWaveEvidence::Unpinned { min_wave: 32, max_wave: 64 });
            }
        });
        assert!(h.ledger.verify_acceptance(&h.manifest).is_ok());
        let compute_ids = [h.fx.cs_unchanged_on_w32.clone(), h.fx.cs_witness.clone()];
        for id in &compute_ids {
            h.row(id, TargetId::RadvW64).changed_from_baseline = false;
        }
        h.assert_rejects("radv_w64 wave64: changed == 0");
        assert!(!h.errors().iter().any(|e| e.contains("radv_w64: changed == 0")));
    }

    #[test]
    fn rejects_targets_without_any_pinned_wave_evidence() {
        let ids: Vec<CaseId> = fixture().plan.admitted.iter().map(|s| s.candidate.case_id.clone()).collect();
        let h = harness_with(|results| {
            for id in &ids {
                for evidence in results
                    .get_mut(&(id.clone(), TargetId::RadvW64))
                    .unwrap()
                    .stage_waves
                    .values_mut()
                {
                    *evidence = StageWaveEvidence::Unpinned { min_wave: 32, max_wave: 64 };
                }
            }
        });
        h.assert_rejects("radv_w64 wave64: compared == 0");
    }

    fn compute_pin(wave: u32) -> BTreeMap<StageRole, StageWaveEvidence> {
        BTreeMap::from([(
            StageRole::Compute,
            StageWaveEvidence::Pinned { wave, full_subgroups: true },
        )])
    }

    fn pin_in_golden(id: &CaseId, target: TargetId, wave: u32) -> Harness {
        let id = id.clone();
        harness_with(move |results| {
            results.get_mut(&(id, target)).unwrap().stage_waves = compute_pin(wave);
        })
    }

    #[test]
    fn rejects_rows_reporting_the_wrong_wave() {
        let fx = fixture();
        for (target, wave) in [(TargetId::RadvW32, 64), (TargetId::RadvW64, 16), (TargetId::Rtx4090W32, 64)] {
            let h = pin_in_golden(&fx.cs_witness, target, wave);
            let errors = h.errors();
            assert!(
                errors.iter().any(|e| e.contains(&format!(
                    "reports wave {wave}, not admissible on host wave {}",
                    target.expected_wave()
                ))),
                "{target} wave{wave}: {errors:#?}"
            );
            assert!(!errors.iter().any(|e| e.contains("!= golden")), "{errors:#?}");
        }
    }

    #[test]
    fn native_wave32_pin_on_radv_w64_passes_when_it_matches_golden() {
        let fx = fixture();
        let h = pin_in_golden(&fx.cs_unchanged_on_w32, TargetId::RadvW64, 32);
        assert_eq!(
            h.manifest.cases[&fx.cs_unchanged_on_w32].targets[&TargetId::RadvW64].stage_waves,
            compute_pin(32)
        );
        assert_eq!(h.fx.results[&(fx.cs_witness.clone(), TargetId::RadvW64)].stage_waves, compute_pin(64));
        assert!(h.fx.results[&(fx.cs_witness.clone(), TargetId::RadvW64)].changed_from_baseline);
        let summary = h.ledger.verify_acceptance(&h.manifest).unwrap();
        assert_eq!(summary.per_target[&TargetId::RadvW64].compared, 3);
    }

    #[test]
    fn native_wave32_pin_on_radv_w64_still_must_match_golden() {
        let mut h = harness();
        let id = h.fx.cs_witness.clone();
        h.row(&id, TargetId::RadvW64).stage_waves = compute_pin(32);
        h.assert_rejects("stage_waves");
        assert!(!h.errors().iter().any(|e| e.contains("not admissible")));
    }

    #[test]
    fn radv_w64_fails_closed_when_every_case_pins_wave32() {
        let ids: Vec<CaseId> = fixture().plan.admitted.iter().map(|s| s.candidate.case_id.clone()).collect();
        let h = harness_with(|results| {
            for id in &ids {
                for evidence in results
                    .get_mut(&(id.clone(), TargetId::RadvW64))
                    .unwrap()
                    .stage_waves
                    .values_mut()
                {
                    *evidence = StageWaveEvidence::Pinned { wave: 32, full_subgroups: false };
                }
            }
        });
        let errors = h.errors();
        assert!(
            errors.iter().any(|e| e.contains("radv_w64 wave64: compared == 0")),
            "{errors:#?}"
        );
        assert!(!errors.iter().any(|e| e.contains("not admissible")), "{errors:#?}");
        assert!(!errors.iter().any(|e| e.contains("radv_w64: compared == 0")), "{errors:#?}");
    }

    #[test]
    fn rejects_unstable_faulting_or_uninstrumented_rows() {
        for name in [
            "repeats_matched",
            "loop_report_zero",
            "faults_zero",
            "loop_report_instrumented",
        ] {
            let mut h = harness();
            let id = h.fx.vs_ps.clone();
            let row = h.row(&id, TargetId::Rtx4090W32);
            match name {
                "repeats_matched" => row.repeats_matched = false,
                "loop_report_zero" => row.loop_report_zero = false,
                "faults_zero" => row.faults_zero = false,
                _ => row.loop_report_instrumented = false,
            }
            h.assert_rejects(&format!("{name} is false"));
        }
    }

    #[test]
    fn rejects_live_or_manifest_loop_report_drift() {
        let mut h = harness();
        h.ledger.loop_report_instrumented = false;
        h.assert_rejects("live loop_report_instrumented is false");

        let mut h = harness();
        h.manifest.loop_report_instrumented = false;
        h.assert_rejects("golden manifest invalid: golden manifest was recorded without loop-report instrumentation");

        let mut h = harness();
        h.ledger.loop_limit += 1;
        h.assert_rejects("live loop_limit");

        let mut h = harness();
        h.manifest.loop_limit += 1;
        h.assert_rejects("golden manifest invalid: golden manifest loop_limit");
    }

    #[test]
    fn rejects_golden_output_mismatches() {
        let mut h = harness();
        let id = h.fx.cs_witness.clone();
        h.row(&id, TargetId::Rtx4090W32).output_blake3 = "00".repeat(32);
        h.assert_rejects("output_blake3");

        let mut h = harness();
        h.row(&id, TargetId::RadvW32).total_output_bytes += 1;
        h.assert_rejects("total_output_bytes");

        let mut h = harness();
        h.row(&id, TargetId::RadvW32).stage_waves.clear();
        h.assert_rejects("stage_waves");

        let mut h = harness();
        let entry = h
            .manifest
            .cases
            .get_mut(&h.fx.vs_ps)
            .unwrap()
            .targets
            .get_mut(&TargetId::RadvW64)
            .unwrap();
        entry.output_blake3 = "ff".repeat(32);
        h.assert_rejects("output_blake3");
    }

    #[test]
    fn rejects_pinned_input_and_translation_switch_drift() {
        let mut h = harness();
        h.manifest.translation_switches.insert("VSV_SHADER_LOOP_LIMIT".into(), Some("1".into()));
        h.assert_rejects("translation_switches");

        let mut h = harness();
        h.manifest.translation_switches.insert("VSV_NOT_A_SWITCH".into(), None);
        h.assert_rejects("translation_switches");

        let mut h = harness();
        h.manifest.translation_switches.insert(ENV_LOOP_REPORT.into(), None);
        h.assert_rejects("translation_switches");

        let mut h = harness();
        h.manifest.pinned_inputs.shader_catalog.byte_len += 1;
        h.assert_rejects("pinned_inputs");

        let mut h = harness();
        h.manifest.pinned_inputs.captures.clear();
        h.assert_rejects("pinned_inputs");
    }

    #[test]
    fn rejects_invalid_manifest_and_wrong_schema() {
        let mut h = harness();
        h.manifest.schema_version += 1;
        h.assert_rejects("golden manifest invalid");
        let mut h = harness();
        h.manifest.admission_summary.total_samples += 1;
        h.assert_rejects("golden manifest invalid");
    }

    #[test]
    fn rejects_disposition_and_exclusion_drift() {
        let mut h = harness();
        h.ledger.frozen_plan.total_samples += 1;
        h.assert_rejects("total_samples");

        let mut h = harness();
        h.ledger
            .frozen_plan
            .excluded_counts
            .insert(ExclusionReason::NoObservableOutputs, 1);
        h.assert_rejects("excluded_counts");

        let mut h = harness();
        let excluded = h.fx.excluded.clone();
        h.ledger.frozen_plan.dispositions.insert(
            excluded,
            SampleDisposition::Excluded { reason: ExclusionReason::NoObservableOutputs },
        );
        h.assert_rejects("dispositions drifted");
    }

    #[test]
    fn rejects_newly_excluded_and_extra_cases() {
        let mut h = harness();
        let gone = h.fx.cs_unchanged_on_w32.clone();
        h.ledger.frozen_plan.admitted.retain(|s| s.candidate.case_id != gone);
        h.ledger.frozen_plan.dispositions.insert(
            gone.clone(),
            SampleDisposition::Excluded { reason: ExclusionReason::NoObservableOutputs },
        );
        h.ledger.rows.retain(|(id, _), _| *id != gone);
        h.assert_rejects(&format!("missing case {gone}"));
        h.assert_rejects("dispositions drifted");

        let mut h = harness();
        let mut extra = h.ledger.frozen_plan.admitted[0].clone();
        extra.candidate.case_id = h.fx.excluded.clone();
        h.ledger.frozen_plan.admitted.push(extra);
        let excluded = h.fx.excluded.clone();
        h.assert_rejects(&format!("extra case {excluded}"));
    }

    #[test]
    fn rejects_stage_combo_disagreeing_with_golden() {
        let mut h = harness();
        let id = h.fx.vs_ps.clone();
        h.ledger
            .frozen_plan
            .admitted
            .iter_mut()
            .find(|s| s.candidate.case_id == id)
            .unwrap()
            .candidate
            .stage_combo = StageCombo::MeshPixel;
        h.assert_rejects("stage combo mesh_pixel != golden vertex_pixel");
    }

    #[test]
    fn rejects_missing_or_foreign_cache_witnesses() {
        let mut h = harness();
        h.manifest.cache_witness_ids.remove(&StageCombo::VertexPixel);
        h.assert_rejects("golden manifest invalid: stage combo vertex_pixel has golden cases but no cache witness");

        let mut h = harness();
        let vs_ps = h.fx.vs_ps.clone();
        h.manifest.cache_witness_ids.insert(StageCombo::Compute, vs_ps);
        h.assert_rejects("golden manifest invalid");
        h.assert_rejects("is not an admitted compute case");

        let mut h = harness();
        let witness = h.fx.cs_witness.clone();
        h.manifest.cache_witness_ids.insert(StageCombo::MeshOnly, witness);
        h.assert_rejects("golden manifest invalid");
    }

    #[test]
    fn rejects_missing_cold_warm_proof_and_recorded_failures() {
        let mut h = harness();
        let witness = h.fx.vs_ps.clone();
        h.ledger.cold_warm.remove(&(witness, TargetId::RadvW32));
        h.assert_rejects("no cold/warm proof recorded");

        let mut h = harness();
        let witness = h.fx.vs_ps.clone();
        h.ledger
            .record_cold_warm_failure(&witness, TargetId::RadvW64, "pipeline cache write failed".into());
        h.assert_rejects("cold/warm failure: ");
    }

    #[test]
    fn rejects_cold_warm_proof_for_a_non_witness_case() {
        let mut h = harness();
        let extra = h.fx.cs_unchanged_on_w32.clone();
        assert!(!h.manifest.cache_witness_ids.values().any(|id| *id == extra));
        let result = h.fx.results[&(extra.clone(), TargetId::RadvW64)].clone();
        h.ledger.record_cold_warm(proof_from(&result, StageCombo::Compute, 4096));
        assert!(h.ledger.recording_errors.is_empty());
        h.assert_rejects(&format!(
            "cold/warm proof recorded for {extra} on {}, which is not a manifest cache witness",
            TargetId::RadvW64
        ));
    }

    #[test]
    fn rejects_unchanged_cache_witness_when_combo_or_all_witnesses_lack_change() {
        let mut h = harness();
        let witness = h.fx.cs_witness.clone();
        h.proof(&witness, TargetId::Rtx4090W32).changed_from_baseline = false;
        h.assert_rejects("changed_from_baseline is false");

        let mut h = harness();
        let vs_ps = h.fx.vs_ps.clone();
        for target in REQUIRED_TARGETS {
            h.row(&vs_ps, target).changed_from_baseline = false;
            h.proof(&vs_ps, target).changed_from_baseline = false;
        }
        assert!(
            h.ledger.verify_acceptance(&h.manifest).is_ok(),
            "unchanged combo witness passes when another combo has a changing witness"
        );

        let cs = h.fx.cs_witness.clone();
        for target in REQUIRED_TARGETS {
            h.row(&cs, target).changed_from_baseline = false;
            h.proof(&cs, target).changed_from_baseline = false;
        }
        h.assert_rejects("no cache witness proved changed_from_baseline == true on all of");

        let mut h = harness();
        let cs = h.fx.cs_witness.clone();
        let vs_ps = h.fx.vs_ps.clone();
        let cs_other = h.fx.cs_unchanged_on_w32.clone();
        for target in REQUIRED_TARGETS {
            h.row(&cs_other, target).changed_from_baseline = false;
        }
        for target in [TargetId::RadvW64, TargetId::RadvW32] {
            h.row(&cs, target).changed_from_baseline = false;
            h.proof(&cs, target).changed_from_baseline = false;
        }
        h.row(&vs_ps, TargetId::Rtx4090W32).changed_from_baseline = false;
        h.proof(&vs_ps, TargetId::Rtx4090W32).changed_from_baseline = false;
        h.assert_rejects("no cache witness proved changed_from_baseline == true on all of");
    }

    #[test]
    fn rejects_cold_warm_digest_disagreement() {
        let mut h = harness();
        let witness = h.fx.cs_witness.clone();
        h.proof(&witness, TargetId::RadvW64).warm_blake3 = "11".repeat(32);
        h.assert_rejects("cold_blake3 != warm_blake3");

        let mut h = harness();
        let p = h.proof(&witness, TargetId::RadvW64);
        p.cold_blake3 = "22".repeat(32);
        p.warm_blake3 = "22".repeat(32);
        h.assert_rejects("!= golden output_blake3");

        let mut h = harness();
        h.proof(&witness, TargetId::RadvW64).total_output_bytes += 1;
        h.assert_rejects("total_output_bytes");

        let mut h = harness();
        h.proof(&witness, TargetId::RadvW64).stage_waves.clear();
        h.assert_rejects("stage_waves");

        let mut h = harness();
        h.proof(&witness, TargetId::RadvW64).stage_combo = StageCombo::VertexPixel;
        h.assert_rejects("proof stage combo");
    }

    #[test]
    fn exact_cold_warm_digests_that_agree_on_wrong_bytes_are_rejected_on_every_target() {
        for target in REQUIRED_TARGETS {
            let mut h = harness();
            assert_eq!(h.ledger.float_contracts[&target], FloatContract::Exact);
            let witness = h.fx.cs_witness.clone();
            let p = h.proof(&witness, target);
            p.cold_blake3 = "33".repeat(32);
            p.warm_blake3 = "33".repeat(32);
            let errors = h.errors();
            for name in ["cold_blake3", "warm_blake3"] {
                assert!(
                    errors.iter().any(|e| e.contains(&format!("{name} {}", "33".repeat(32))) && e.contains("!= golden output_blake3")),
                    "{target} {name}: {errors:#?}"
                );
            }
        }
    }

    const NV: TargetId = TargetId::Rtx4090W32;

    fn nv_digest() -> String {
        "4e".repeat(32)
    }

    fn f32_output(v: f32) -> Vec<TypedOutput> {
        vec![TypedOutput {
            key: "rt0".into(),
            class: OutputClass::ColorAttachment,
            format: ash::vk::Format::R32_SFLOAT,
            aspect: ash::vk::ImageAspectFlags::COLOR,
            bytes: v.to_le_bytes().to_vec(),
        }]
    }

    fn typed_diff(nvobs: f32) -> super::super::diff::TypedDiffSummary {
        compare_outputs(&f32_output(1.0), &f32_output(nvobs))
    }

    /// Harness whose RTX rows run `NvObservation`, each attested by a same-device Exact run equal to its golden.
    fn nv_attested_harness() -> Harness {
        let mut h = harness();
        h.ledger.float_contracts.insert(NV, FloatContract::NvObservation);
        let rows: Vec<CaseExecutionResult> = h
            .ledger
            .rows
            .iter()
            .filter_map(|((_, t), r)| match r {
                RowState::Executed(r) if *t == NV => Some(r.clone()),
                _ => None,
            })
            .collect();
        for exact in rows {
            h.ledger.record_nv_observation(NvObservationEvidence { case_id: exact.case_id.clone(), target: NV, exact, typed: None });
        }
        h
    }

    /// [`nv_attested_harness`] with `id` reading back `nv_digest()`, and a clean typed rerun diffing `nvobs` against its Exact run.
    fn nv_harness(id_of: impl Fn(&Fixture) -> CaseId, nvobs: Option<f32>) -> (Harness, CaseId) {
        let mut h = nv_attested_harness();
        let id = id_of(&h.fx);
        h.row(&id, NV).output_blake3 = nv_digest();
        if let Some(v) = nvobs {
            let nvobs = h.row(&id, NV).clone();
            evidence(&mut h, &id).typed = Some(TypedNvObservation { nvobs, diff: typed_diff(v) });
        }
        (h, id)
    }

    fn typed<'a>(h: &'a mut Harness, id: &CaseId) -> &'a mut TypedNvObservation {
        evidence(h, id).typed.as_mut().expect("typed rerun recorded")
    }

    fn evidence<'a>(h: &'a mut Harness, id: &CaseId) -> &'a mut NvObservationEvidence {
        h.ledger.nv_observation.get_mut(&(id.clone(), NV)).expect("evidence recorded")
    }

    fn one_ulp_above_one() -> f32 {
        f32::from_bits(1.0f32.to_bits() + 1)
    }

    #[test]
    fn nv_observation_rows_equal_to_the_exact_golden_take_the_fast_path() {
        let h = nv_attested_harness();
        let summary = h.ledger.verify_acceptance(&h.manifest).unwrap();
        let a = summary.per_target[&NV];
        assert_eq!((a.float_contract, a.compared, a.typed_diffed), (FloatContract::NvObservation, 3, 0));
        assert!(summary.to_string().contains("rtx4090_w32 (NvObservation)"), "{summary}");
        assert_eq!(summary.per_target[&TargetId::RadvW64].float_contract, FloatContract::Exact);
    }

    #[test]
    fn nv_observation_row_off_golden_is_accepted_only_through_a_passing_typed_diff() {
        let (h, _) = nv_harness(|fx| fx.cs_unchanged_on_w32.clone(), None);
        h.assert_rejects("no typed-diff evidence was recorded");

        let (h, _) = nv_harness(|fx| fx.cs_unchanged_on_w32.clone(), Some(one_ulp_above_one()));
        let summary = h.ledger.verify_acceptance(&h.manifest).unwrap();
        assert_eq!((summary.per_target[&NV].compared, summary.per_target[&NV].typed_diffed), (3, 1));

        let (h, _) = nv_harness(|fx| fx.cs_unchanged_on_w32.clone(), Some(1.05));
        h.assert_rejects("typed NvObservation-vs-Exact diff failed");
        let (h, _) = nv_harness(|fx| fx.cs_unchanged_on_w32.clone(), Some(f32::NAN));
        h.assert_rejects("new NaN");
        let (h, _) = nv_harness(|fx| fx.cs_unchanged_on_w32.clone(), Some(1.0));
        h.assert_rejects("claims byte-identical readbacks");
    }

    #[test]
    fn nv_observation_evidence_must_bind_the_row_and_an_exact_rerun_equal_to_golden() {
        let id_of = |fx: &Fixture| fx.cs_unchanged_on_w32.clone();
        let ulp = Some(one_ulp_above_one());
        let (mut h, id) = nv_harness(id_of, ulp);
        typed(&mut h, &id).nvobs.output_blake3 = "55".repeat(32);
        h.assert_rejects("typed-diff evidence diffed nvobs");

        let (mut h, id) = nv_harness(id_of, ulp);
        evidence(&mut h, &id).exact.output_blake3 = "66".repeat(32);
        h.assert_rejects("exact reference: ");
        h.assert_rejects(&format!("output_blake3 {} != golden", "66".repeat(32)));

        let (mut h, id) = nv_harness(id_of, ulp);
        evidence(&mut h, &id).exact.total_output_bytes += 4;
        h.assert_rejects("exact reference: ");

        let (mut h, id) = nv_harness(id_of, ulp);
        evidence(&mut h, &id).exact.repeats_matched = false;
        h.assert_rejects("exact reference: ");

        let (mut h, id) = nv_harness(id_of, ulp);
        evidence(&mut h, &id).exact.case_id = h.fx.vs_ps.clone();
        h.assert_rejects("exact reference: ");

        let (mut h, id) = nv_harness(id_of, ulp);
        evidence(&mut h, &id).target = TargetId::RadvW64;
        h.assert_rejects("typed-diff evidence is for");

        let (mut h, id) = nv_harness(id_of, ulp);
        typed(&mut h, &id).diff.total_elements = 0;
        h.assert_rejects("compared no elements");
    }

    /// F527: the typed rerun whose bytes were diffed must itself have run clean, even when its bytes match the row.
    #[test]
    fn faulted_loop_capped_or_unstable_typed_reruns_are_rejected_even_with_matching_bytes() {
        let id_of = |fx: &Fixture| fx.cs_unchanged_on_w32.clone();
        let ulp = Some(one_ulp_above_one());
        let (h, _) = nv_harness(id_of, ulp);
        h.ledger.verify_acceptance(&h.manifest).unwrap();
        let breaks: [(fn(&mut CaseExecutionResult), &str); 5] = [
            (|r| r.faults_zero = false, "faults_zero is false"),
            (|r| r.loop_report_zero = false, "loop_report_zero is false"),
            (|r| r.repeats_matched = false, "repeats_matched is false"),
            (|r| r.loop_report_instrumented = false, "loop_report_instrumented is false"),
            (|r| r.target = TargetId::RadvW64, "row holds the result for"),
        ];
        for (break_run, needle) in breaks {
            let (mut h, id) = nv_harness(id_of, ulp);
            let nvobs = &mut typed(&mut h, &id).nvobs;
            break_run(nvobs);
            assert_eq!(nvobs.output_blake3, nv_digest(), "bytes still match the row");
            h.assert_rejects(&format!("typed nvobs rerun: {} on {NV}: {needle}", id));
        }
    }

    /// F532: a golden-matching `NvObservation` row still needs the current same-device Exact run, equal to the golden.
    #[test]
    fn golden_matching_nv_observation_rows_require_a_current_exact_attestation() {
        let mut h = nv_attested_harness();
        let id = h.fx.cs_unchanged_on_w32.clone();
        h.ledger.nv_observation.remove(&(id.clone(), NV));
        h.assert_rejects(&format!("{id} on {NV}: NvObservation row has no same-device Exact attestation"));

        let mut h = nv_attested_harness();
        let id = h.fx.cs_unchanged_on_w32.clone();
        evidence(&mut h, &id).exact.output_blake3 = "66".repeat(32);
        h.assert_rejects(&format!("exact reference: {id} on {NV}: output_blake3 {} != golden", "66".repeat(32)));

        let mut h = nv_attested_harness();
        let id = h.fx.cs_unchanged_on_w32.clone();
        evidence(&mut h, &id).exact.faults_zero = false;
        h.assert_rejects("exact reference: ");
    }

    #[test]
    fn exact_targets_never_accept_typed_diffs_and_radv_never_runs_nv_observation() {
        let (mut h, id) = nv_harness(|fx| fx.cs_unchanged_on_w32.clone(), Some(one_ulp_above_one()));
        h.ledger.float_contracts.insert(NV, FloatContract::Exact);
        h.assert_rejects("output_blake3");
        h.assert_rejects("target is not running FloatContract::NvObservation");
        assert!(typed(&mut h, &id).diff.passed());

        let mut h = harness();
        let id = h.fx.cs_unchanged_on_w32.clone();
        let exact = h.row(&id, TargetId::RadvW64).clone();
        h.row(&id, TargetId::RadvW64).output_blake3 = nv_digest();
        let nvobs = h.row(&id, TargetId::RadvW64).clone();
        h.ledger.record_nv_observation(NvObservationEvidence {
            case_id: id.clone(),
            target: TargetId::RadvW64,
            exact,
            typed: Some(TypedNvObservation { nvobs, diff: typed_diff(one_ulp_above_one()) }),
        });
        h.assert_rejects(&format!("output_blake3 {} != golden", nv_digest()));
        h.assert_rejects("target is not running FloatContract::NvObservation");

        for target in [TargetId::RadvW64, TargetId::RadvW32] {
            let mut h = harness();
            h.ledger.float_contracts.insert(target, FloatContract::NvObservation);
            h.assert_rejects("RADV must translate under FloatContract::Exact");
        }

        let mut h = harness();
        h.ledger.float_contracts.remove(&NV);
        h.assert_rejects("rtx4090_w32: no float contract recorded");

        let mut h = nv_attested_harness();
        let id = h.fx.cs_unchanged_on_w32.clone();
        let nvobs = h.row(&id, NV).clone();
        evidence(&mut h, &id).typed = Some(TypedNvObservation { nvobs, diff: typed_diff(one_ulp_above_one()) });
        h.assert_rejects("row already matches the Exact golden");
    }

    #[test]
    fn nv_observation_evidence_recording_rejects_duplicates_unknown_rows_and_failures() {
        let (mut h, id) = nv_harness(|fx| fx.cs_unchanged_on_w32.clone(), Some(one_ulp_above_one()));
        let dup = evidence(&mut h, &id).clone();
        h.ledger.record_nv_observation(dup.clone());
        assert!(h.ledger.recording_errors[0].contains("duplicate typed-diff evidence"));
        h.assert_rejects("recording error");

        let (mut h, _) = nv_harness(|fx| fx.cs_unchanged_on_w32.clone(), Some(one_ulp_above_one()));
        h.ledger.record_nv_observation(NvObservationEvidence { case_id: h.fx.excluded.clone(), ..dup });
        assert!(h.ledger.recording_errors[0].contains("unknown row"));

        let (mut h, id) = nv_harness(|fx| fx.cs_unchanged_on_w32.clone(), Some(one_ulp_above_one()));
        h.ledger.record_nv_observation_failure(&id, NV, "exact reference translation failed".into());
        h.assert_rejects("typed-diff failure: ");
    }

    #[test]
    fn nv_observation_cold_warm_digests_must_equal_the_accepted_nv_observation_output() {
        let witness = |fx: &Fixture| fx.cs_witness.clone();
        let ulp = Some(one_ulp_above_one());
        let (mut h, id) = nv_harness(witness, ulp);
        let golden = h.proof(&id, NV).cold_blake3.clone();
        assert_ne!(golden, nv_digest());
        h.assert_rejects(&format!("cold_blake3 {golden} != accepted NvObservation output_blake3 {}", nv_digest()));
        h.assert_rejects(&format!("warm_blake3 {golden} != accepted NvObservation output_blake3"));

        for wrong in ["77".repeat(32), golden.clone()] {
            let (mut h, id) = nv_harness(witness, ulp);
            let p = h.proof(&id, NV);
            p.cold_blake3 = wrong.clone();
            p.warm_blake3 = wrong.clone();
            h.assert_rejects(&format!("cold_blake3 {wrong} != accepted NvObservation output_blake3"));
            h.assert_rejects(&format!("warm_blake3 {wrong} != accepted NvObservation output_blake3"));
        }

        let (mut h, id) = nv_harness(witness, ulp);
        let p = h.proof(&id, NV);
        p.cold_blake3 = nv_digest();
        p.warm_blake3 = nv_digest();
        let summary = h.ledger.verify_acceptance(&h.manifest).unwrap();
        assert_eq!((summary.per_target[&NV].witnesses_verified, summary.per_target[&NV].typed_diffed), (2, 1));

        h.proof(&id, NV).warm_blake3 = golden.clone();
        h.assert_rejects("cold_blake3 != warm_blake3");
        h.assert_rejects(&format!("warm_blake3 {golden} != accepted NvObservation output_blake3"));

        for nvobs in [None, Some(1.05)] {
            let (mut h, id) = nv_harness(witness, nvobs);
            let p = h.proof(&id, NV);
            p.cold_blake3 = nv_digest();
            p.warm_blake3 = nv_digest();
            h.assert_rejects("no accepted output to bind cold/warm digests to: NvObservation main row is not accepted");
        }

        let (mut h, id) = nv_harness(witness, ulp);
        let p = h.proof(&id, NV);
        p.cold_blake3 = nv_digest();
        p.warm_blake3 = nv_digest();
        h.ledger.rows.insert((id.clone(), NV), RowState::PreExecFailed("gone".into()));
        h.assert_rejects("no executed NvObservation main row to accept");
    }

    #[test]
    fn rejects_cache_blobs_holding_only_the_header() {
        let header = crate::gpu::VK_PIPELINE_CACHE_HEADER_V1_LEN;
        for (cold, warm, needle) in [
            (header, header + 1, "cold_blob_bytes 32"),
            (0, header + 1, "cold_blob_bytes 0"),
            (header + 1, header, "warm_blob_bytes 32"),
            (header + 1, 0, "warm_blob_bytes 0"),
        ] {
            let mut h = harness();
            let witness = h.fx.cs_witness.clone();
            let p = h.proof(&witness, TargetId::RadvW64);
            p.cold_blob_bytes = cold;
            p.warm_blob_bytes = warm;
            h.assert_rejects(needle);
        }
        let mut h = harness();
        let witness = h.fx.cs_witness.clone();
        let p = h.proof(&witness, TargetId::RadvW64);
        p.cold_blob_bytes = header + 1;
        p.warm_blob_bytes = header + 1;
        assert!(h.ledger.verify_acceptance(&h.manifest).is_ok());
    }

    #[test]
    fn rejects_proofs_and_rows_recorded_under_another_identity() {
        let mut h = harness();
        let witness = h.fx.cs_witness.clone();
        h.proof(&witness, TargetId::RadvW64).stage_combo = StageCombo::MeshOnly;
        h.assert_rejects("proof stage combo mesh_only != compute");

        let mut h = harness();
        let other = h.fx.cs_unchanged_on_w32.clone();
        h.proof(&witness, TargetId::RadvW64).case_id = other.clone();
        h.assert_rejects(&format!("proof is for {other} on radv_w64"));

        let mut h = harness();
        h.proof(&witness, TargetId::RadvW64).target = TargetId::RadvW32;
        h.assert_rejects("proof is for");

        let mut h = harness();
        h.row(&witness, TargetId::Rtx4090W32).case_id = other.clone();
        h.assert_rejects(&format!("row holds the result for {other} on rtx4090_w32"));

        let mut h = harness();
        h.row(&witness, TargetId::Rtx4090W32).target = TargetId::RadvW64;
        h.assert_rejects("row holds the result for");
    }

    #[test]
    fn stage_wave_roles_must_match_combo_and_generated_geometry() {
        let mut h = harness();
        let id = h.fx.vs_ps.clone();
        h.row(&id, TargetId::Rtx4090W32)
            .stage_waves
            .insert(StageRole::Geometry, StageWaveEvidence::FixedHardware { wave: 32 });
        h.assert_rejects("stage_waves roles");

        let mut h = harness();
        h.ledger
            .frozen_plan
            .admitted
            .iter_mut()
            .find(|s| s.candidate.case_id == id)
            .unwrap()
            .candidate
            .rect_list_gs_needed = true;
        let errors = h.errors();
        for target in REQUIRED_TARGETS {
            assert!(
                errors.iter().any(|e| e.contains(&format!("{id} on {target}: stage_waves roles"))),
                "{target}: {errors:#?}"
            );
        }

        let mut h = harness();
        h.row(&id, TargetId::RadvW64)
            .stage_waves
            .insert(StageRole::Geometry, StageWaveEvidence::FixedHardware { wave: 16 });
        let errors = h.errors();
        assert!(errors.iter().any(|e| e.contains("Geometry reports wave 16")), "{errors:#?}");

        let mut candidate = h.ledger.frozen_plan.admitted[0].candidate.clone();
        candidate.stage_combo = StageCombo::VertexPixel;
        candidate.rect_list_gs_needed = true;
        assert_eq!(
            expected_wave_roles(&candidate),
            BTreeSet::from([StageRole::Vertex, StageRole::Geometry, StageRole::Pixel])
        );
    }

    #[test]
    fn rejects_cache_feedback_negative_control_and_uuid_tamper_failures() {
        for name in [
            "warm_cache_hit_feedback",
            "empty_cache_negative_control_ok",
            "uuid_tamper_rejected",
        ] {
            let mut h = harness();
            let witness = h.fx.vs_ps.clone();
            let proof = h.proof(&witness, TargetId::RadvW32);
            match name {
                "warm_cache_hit_feedback" => proof.warm_cache_hit_feedback = false,
                "empty_cache_negative_control_ok" => proof.empty_cache_negative_control_ok = false,
                _ => proof.uuid_tamper_rejected = false,
            }
            h.assert_rejects(&format!("{name} is false"));
        }
    }

    #[test]
    fn collects_every_violation_instead_of_stopping_at_the_first() {
        let mut h = harness();
        let witness = h.fx.cs_witness.clone();
        h.row(&witness, TargetId::RadvW64).repeats_matched = false;
        h.proof(&witness, TargetId::RadvW32).uuid_tamper_rejected = false;
        h.ledger.loop_limit += 1;
        h.manifest.translation_switches.insert("VSV_SHADER_LOOP_LIMIT".into(), Some("1".into()));
        let errors = h.errors();
        for needle in [
            "repeats_matched is false",
            "uuid_tamper_rejected is false",
            "live loop_limit",
            "translation_switches",
        ] {
            assert!(errors.iter().any(|e| e.contains(needle)), "{needle}: {errors:#?}");
        }
    }

    const FROZEN_RESET_WORKING_TEXTURE_RADV_BLAKE3: &str =
        "de3459c493a25849d8b75fa45ebf2fbaffa23c7b15b4de6aa869a5085bbe6084";
    const RADV: [TargetId; 2] = [TargetId::RadvW64, TargetId::RadvW32];

    fn full_subgroups(target: TargetId, full_subgroups: bool) -> BTreeMap<StageRole, StageWaveEvidence> {
        BTreeMap::from([(
            StageRole::Compute,
            StageWaveEvidence::Pinned { wave: target.expected_wave(), full_subgroups },
        )])
    }

    /// Harness whose compute case carries a real captured id and frozen (v1-era) RADV golden values.
    fn frozen_case_harness(as_witness: bool, id: &str, frozen_hash: Option<&str>, frozen_full_subgroups: bool) -> (Harness, CaseId) {
        let mut fx = fixture();
        let from = if as_witness { fx.cs_witness.clone() } else { fx.cs_unchanged_on_w32.clone() };
        let to = CaseId(id.to_owned());
        let rekey = |case: &mut CaseId| {
            if *case == from {
                *case = to.clone();
            }
        };
        let dispositions = std::mem::take(&mut fx.plan.dispositions);
        fx.plan.dispositions = dispositions
            .into_iter()
            .map(|(k, v)| (if k == from { to.clone() } else { k }, v))
            .collect();
        for sample in &mut fx.plan.admitted {
            rekey(&mut sample.candidate.case_id);
        }
        fx.plan.admitted.sort_by(|a, b| a.candidate.case_id.cmp(&b.candidate.case_id));
        for case in fx.plan.cache_witness_ids.values_mut().chain(fx.witnesses.values_mut()) {
            rekey(case);
        }
        let results = std::mem::take(&mut fx.results);
        fx.results = results
            .into_iter()
            .map(|((mut case, target), mut r)| {
                rekey(&mut case);
                rekey(&mut r.case_id);
                if case == to && is_radv(target) {
                    if let Some(hash) = frozen_hash {
                        r.output_blake3 = hash.to_owned();
                    }
                    r.stage_waves = full_subgroups(target, frozen_full_subgroups);
                }
                ((case, target), r)
            })
            .collect();
        rekey(&mut fx.cs_witness);
        rekey(&mut fx.cs_unchanged_on_w32);
        let manifest = fixture_manifest(&fx);
        let mut ledger = blank_ledger(&fx, &REQUIRED_TARGETS);
        for result in fx.results.values() {
            ledger.record_execution(result.clone());
        }
        for (&combo, id) in &fx.witnesses {
            for target in REQUIRED_TARGETS {
                ledger.record_cold_warm(proof_from(&fx.results[&(id.clone(), target)], combo, 4096));
            }
        }
        (Harness { fx, manifest, ledger }, to)
    }

    fn set_output(h: &mut Harness, id: &CaseId, target: TargetId, hash: &str) {
        h.row(id, target).output_blake3 = hash.to_owned();
        if let Some(p) = h.ledger.cold_warm.get_mut(&(id.clone(), target)) {
            p.cold_blake3 = hash.to_owned();
            p.warm_blake3 = hash.to_owned();
        }
    }

    fn set_waves(h: &mut Harness, id: &CaseId, target: TargetId, waves: BTreeMap<StageRole, StageWaveEvidence>) {
        h.row(id, target).stage_waves = waves.clone();
        if let Some(p) = h.ledger.cold_warm.get_mut(&(id.clone(), target)) {
            p.stage_waves = waves;
        }
    }

    fn reset_texture_harness() -> (Harness, CaseId) {
        let (h, id) =
            frozen_case_harness(true, RESET_WORKING_TEXTURE_CASE, Some(FROZEN_RESET_WORKING_TEXTURE_RADV_BLAKE3), true);
        assert!(h.ledger.cold_warm.contains_key(&(id.clone(), TargetId::RadvW64)), "case is the compute witness");
        (h, id)
    }

    fn accepts(h: &Harness) -> bool {
        h.ledger.verify_acceptance(&h.manifest).is_ok()
    }

    fn rejects(h: &Harness, needle: &str) -> bool {
        h.ledger
            .verify_acceptance(&h.manifest)
            .is_err_and(|errors| errors.iter().any(|e| e.contains(needle)))
    }

    #[test]
    fn v2_reset_working_texture_requires_the_exact_r32_uint_hash_on_radv() {
        let (mut h, id) = reset_texture_harness();
        assert!(rejects(&h, "output_blake3"), "frozen v1-era hash must not pass under v2");
        assert!(rejects(&h, "cold_blake3"), "frozen v1-era witness hash must not pass under v2");
        for target in RADV {
            set_output(&mut h, &id, target, V2_RESET_WORKING_TEXTURE_RADV_BLAKE3);
        }
        assert!(accepts(&h));
        for target in RADV {
            for wrong in [FROZEN_RESET_WORKING_TEXTURE_RADV_BLAKE3.to_owned(), "00".repeat(32)] {
                set_output(&mut h, &id, target, &wrong);
                assert!(rejects(&h, "output_blake3"), "{target} {wrong}");
                assert!(rejects(&h, "cold_blake3"), "{target} {wrong}");
                set_output(&mut h, &id, target, V2_RESET_WORKING_TEXTURE_RADV_BLAKE3);
            }
        }
        h.row(&id, TargetId::RadvW64).total_output_bytes += 1;
        assert!(rejects(&h, "total_output_bytes"));
        h.row(&id, TargetId::RadvW64).total_output_bytes -= 1;
        set_waves(&mut h, &id, TargetId::RadvW32, full_subgroups(TargetId::RadvW32, false));
        assert!(rejects(&h, "stage_waves"));
    }

    #[test]
    fn v2_reset_working_texture_cold_warm_proof_uses_the_same_effective_golden() {
        let (mut h, id) = reset_texture_harness();
        for target in RADV {
            h.row(&id, target).output_blake3 = V2_RESET_WORKING_TEXTURE_RADV_BLAKE3.to_owned();
        }
        assert!(rejects(&h, "cold_blake3 de3459c4"));
        for target in RADV {
            set_output(&mut h, &id, target, V2_RESET_WORKING_TEXTURE_RADV_BLAKE3);
        }
        assert!(accepts(&h));
    }

    #[test]
    fn v2_reset_working_texture_override_never_reaches_rtx_or_other_ordinals() {
        let (mut h, id) = reset_texture_harness();
        for target in RADV {
            set_output(&mut h, &id, target, V2_RESET_WORKING_TEXTURE_RADV_BLAKE3);
        }
        let frozen = h.row(&id, TargetId::Rtx4090W32).output_blake3.clone();
        set_output(&mut h, &id, TargetId::Rtx4090W32, V2_RESET_WORKING_TEXTURE_RADV_BLAKE3);
        assert_ne!(frozen, V2_RESET_WORKING_TEXTURE_RADV_BLAKE3);
        assert!(rejects(&h, "output_blake3"));

        let (mut h, id) = frozen_case_harness(
            true,
            "cap1:cs.6daa342503914b24#1",
            Some(FROZEN_RESET_WORKING_TEXTURE_RADV_BLAKE3),
            true,
        );
        for target in RADV {
            set_output(&mut h, &id, target, V2_RESET_WORKING_TEXTURE_RADV_BLAKE3);
        }
        assert!(rejects(&h, "output_blake3"));
    }

    #[test]
    fn v2_full_subgroup_cases_require_exact_wave_hash_and_full_subgroups_true() {
        for case in V2_FULL_SUBGROUP_CASES {
            let (mut h, id) = frozen_case_harness(false, case, None, false);
            assert!(rejects(&h, "stage_waves"), "{case}: frozen false must not pass under v2");
            for target in RADV {
                set_waves(&mut h, &id, target, full_subgroups(target, true));
            }
            assert!(accepts(&h), "{case}");
            for target in RADV {
                set_waves(&mut h, &id, target, full_subgroups(target, false));
                assert!(rejects(&h, "stage_waves"), "{case} {target}");
                let other_wave = if target.expected_wave() == 64 { 32 } else { 64 };
                set_waves(
                    &mut h,
                    &id,
                    target,
                    BTreeMap::from([(StageRole::Compute, StageWaveEvidence::Pinned { wave: other_wave, full_subgroups: true })]),
                );
                assert!(rejects(&h, "stage_waves"), "{case} {target}");
                set_waves(&mut h, &id, target, full_subgroups(target, true));
                set_output(&mut h, &id, target, &"00".repeat(32));
                assert!(rejects(&h, "output_blake3"), "{case} {target}");
                let frozen = h.manifest.cases[&id].targets[&target].output_blake3.clone();
                set_output(&mut h, &id, target, &frozen);
                assert!(accepts(&h), "{case} {target}");
            }
            h.row(&id, TargetId::RadvW64).total_output_bytes += 1;
            assert!(rejects(&h, "total_output_bytes"), "{case}");
        }
    }

    #[test]
    fn v2_keeps_every_other_case_fail_closed() {
        let mut h = harness();
        assert!(accepts(&h));
        let ids: Vec<CaseId> = h.fx.plan.admitted.iter().map(|s| s.candidate.case_id.clone()).collect();
        for id in &ids {
            for target in RADV {
                let saved = h.row(id, target).clone();
                h.row(id, target).output_blake3 = V2_RESET_WORKING_TEXTURE_RADV_BLAKE3.to_owned();
                assert!(rejects(&h, "output_blake3"), "{id} {target}");
                *h.row(id, target) = saved.clone();
                h.row(id, target).stage_waves.values_mut().for_each(|e| {
                    *e = StageWaveEvidence::Pinned { wave: target.expected_wave(), full_subgroups: !matches!(e, StageWaveEvidence::Pinned { full_subgroups: true, .. }) };
                });
                assert!(rejects(&h, "stage_waves"), "{id} {target}");
                *h.row(id, target) = saved;
            }
        }
        assert!(accepts(&h));
    }

    #[test]
    fn effective_golden_is_borrowed_unless_a_v2_override_applies() {
        let golden = GoldenTargetEntry {
            output_blake3: "ab".repeat(32),
            total_output_bytes: 8,
            stage_waves: full_subgroups(TargetId::RadvW64, false),
        };
        let cases = [RESET_WORKING_TEXTURE_CASE, V2_FULL_SUBGROUP_CASES[0], V2_FULL_SUBGROUP_CASES[1], "cap0:cs.other#0"];
        let owned = |case: &str, target| {
            matches!(effective_target_golden(&CaseId(case.to_owned()), target, &golden), Cow::Owned(_))
        };
        for target in REQUIRED_TARGETS {
            for case in cases {
                assert_eq!(owned(case, target), is_radv(target) && case != "cap0:cs.other#0", "{case} {target}");
            }
        }
    }
}
