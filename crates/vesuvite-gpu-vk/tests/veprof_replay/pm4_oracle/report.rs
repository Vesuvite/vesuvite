//! Compares native `gfx1036` outputs with every `v2` target and reports the verdicts over exact denominators.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use super::super::diff::{
    CaseDiffVerdict, DIFF_PAIRS, FLOAT_MAX_ULP, SweepCaptureInfo, TargetRun, TargetRunSummary, TypedOutput, build_case_diff_entry,
};
use super::super::types::{CaseId, REQUIRED_TARGETS, StageCombo, TargetId};
use super::SkipReason;
use super::bind::BindingNotes;
use super::compare::{Agreement, OutputComparison, OutputViews, ReadbackComparison, WordDifference, compare_readbacks};
use super::tier::{OracleTier, RewrittenCase, RewrittenReport, Stop};

pub const ORACLE_REPORT_SCHEMA_VERSION: u32 = 3;
pub const ORACLE_REPORT_KIND: &str = "pm4_oracle";
const MAX_SKIPS_SHOWN: usize = 20;

/// What the native run of one compute sample produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeOutcome {
    /// `outputs` are in the canonical key order of `TargetRun::Executed`; `stable` is false when two native runs differed.
    Executed { outputs: Vec<TypedOutput>, stable: bool },
    Skipped(SkipReason),
    Failed(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OracleVerdict {
    ExactMatch,
    WithinTolerance,
    /// Every `v2` target is clean and they agree with each other, but native disagrees with at least one: suspect the translation.
    V2VsNativeDivergent,
    /// The `v2` targets disagree among themselves.
    NativeAndV2Split,
    /// The two sides agree, but both ran with a null in place of a view the capture does not prove null, whose reads were
    /// invented and whose writes nobody compared.
    UnprovenNullView,
    /// Two native runs differed, so native is no ground truth here.
    NativeUnstable,
    /// Every `v2` target ran cleanly but some repeat of one differed from its first, while native repeated itself. Execution
    /// order may explain it, but so may a translation that races where the guest does not, so it fails the run.
    V2Unstable,
    /// Nothing observable was written on either side; agreement proves nothing.
    Inert,
    Skipped,
    /// A `v2` target failed to translate or attest, so there is nothing to compare; an unsupported shader is only `Skipped`.
    TranslationFailed,
    NativeFailed,
    /// A `v2` target did not run, faulted or hit its loop cap.
    V2Failed,
}

impl OracleVerdict {
    pub const ALL: [Self; 12] = [
        Self::ExactMatch,
        Self::WithinTolerance,
        Self::V2VsNativeDivergent,
        Self::NativeAndV2Split,
        Self::UnprovenNullView,
        Self::NativeUnstable,
        Self::V2Unstable,
        Self::Inert,
        Self::Skipped,
        Self::TranslationFailed,
        Self::NativeFailed,
        Self::V2Failed,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExactMatch => "exact_match",
            Self::WithinTolerance => "within_tolerance",
            Self::V2VsNativeDivergent => "v2_vs_native_divergent",
            Self::NativeAndV2Split => "native_and_v2_split",
            Self::UnprovenNullView => "unproven_null_view",
            Self::NativeUnstable => "native_unstable",
            Self::V2Unstable => "v2_unstable",
            Self::Inert => "inert",
            Self::Skipped => "skipped",
            Self::TranslationFailed => "translation_failed",
            Self::NativeFailed => "native_failed",
            Self::V2Failed => "v2_failed",
        }
    }

    pub const fn is_divergent(self) -> bool {
        matches!(self, Self::V2VsNativeDivergent | Self::NativeAndV2Split)
    }

    /// Whether one such case makes the run fail.
    pub const fn is_failure(self) -> bool {
        self.is_divergent() || matches!(self, Self::TranslationFailed | Self::NativeFailed | Self::V2Failed | Self::V2Unstable)
    }

    /// Whether the native program ran to completion.
    pub const fn executed(self) -> bool {
        !matches!(self, Self::Skipped | Self::TranslationFailed | Self::NativeFailed)
    }

    /// Whether the case compared written native outputs with clean `v2` outputs.
    pub const fn conclusive(self) -> bool {
        matches!(self, Self::ExactMatch | Self::WithinTolerance) || self.is_divergent()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkipRecord {
    /// `SkipReason::key()`.
    pub reason: String,
    pub detail: String,
}

/// How often each instruction was the first one the oracle refuses in a case's program, by skip reason and mnemonic.
pub type RefusedOpcodes = BTreeMap<String, BTreeMap<String, usize>>;

pub fn tally_opcodes<'a>(skips: impl Iterator<Item = &'a SkipRecord>) -> RefusedOpcodes {
    let mut counts = RefusedOpcodes::new();
    for (s, mnemonic) in skips.filter_map(|s| Some((s, s.refused_opcode()?))) {
        *counts.entry(s.reason.clone()).or_default().entry(mnemonic.to_owned()).or_default() += 1;
    }
    counts
}

pub fn tally_skips<'a>(skips: impl Iterator<Item = &'a SkipRecord>) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for skip in skips {
        *counts.entry(skip.reason.clone()).or_default() += 1;
    }
    counts
}

impl SkipRecord {
    pub fn of(reason: &SkipReason) -> Self {
        let text = reason.to_string();
        let detail = text.strip_prefix(reason.key()).and_then(|t| t.strip_prefix(": ")).unwrap_or(&text).to_owned();
        Self { reason: reason.key().to_owned(), detail }
    }

    /// The first instruction the scan refused, when that is why the case was skipped.
    pub fn refused_opcode(&self) -> Option<&str> {
        let refused = matches!(self.reason.as_str(), "forbidden_instruction" | "gfx1036_unsupported_opcode");
        refused.then(|| self.detail.split_once(" at ").map_or(self.detail.as_str(), |(name, _)| name))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V2PairComparison {
    pub lhs: TargetId,
    pub rhs: TargetId,
    pub comparison: ReadbackComparison,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OracleCase {
    pub case_id: CaseId,
    /// 16 hex digits.
    pub shader_hash: String,
    pub dispatch_kind: String,
    pub verdict: OracleVerdict,
    /// Present for `Skipped` and `TranslationFailed` cases.
    pub skip: Option<SkipRecord>,
    /// What the native binding rests on; `None` when it was not bound.
    pub binding: Option<BindingNotes>,
    pub native_error: Option<String>,
    pub targets: BTreeMap<TargetId, TargetRunSummary>,
    /// The diff sweep's own bit-exact-buffer verdict over the `v2` targets; `None` when none ran.
    pub v2_strict_verdict: Option<CaseDiffVerdict>,
    /// Native is the `lhs` of each comparison.
    pub native_vs: BTreeMap<TargetId, ReadbackComparison>,
    pub v2_pairs: Vec<V2PairComparison>,
}

impl OracleCase {
    pub fn native_agrees_with(&self) -> Vec<TargetId> {
        self.native_vs.iter().filter(|(_, c)| c.agreement != Agreement::Divergent).map(|(&t, _)| t).collect()
    }

    /// Whether some native agreement holds only under the untyped-word float heuristic.
    pub fn relies_on_float_plausible_words(&self) -> bool {
        self.native_vs.values().flat_map(|c| &c.outputs).any(OutputComparison::relies_on_float_plausible_words)
    }

    /// The outputs only one side wrote, as `(sides, comparison)`.
    fn one_sided_writes(&self, native: &'static str) -> impl Iterator<Item = ([&'static str; 2], &OutputComparison)> {
        let native = self.native_vs.iter().map(move |(t, c)| ([native, t.as_str()], c));
        let pairs = self.v2_pairs.iter().map(|p| ([p.lhs.as_str(), p.rhs.as_str()], &p.comparison));
        native.chain(pairs).flat_map(|(sides, c)| c.outputs.iter().map(move |o| (sides, o))).filter(|(_, o)| o.one_sided_write.is_some())
    }
}

/// What the judgement of a case needs besides its runs.
#[derive(Clone, Debug, Default)]
pub struct CaseInputs {
    /// The bytes of every native output before the dispatch, by key.
    pub initial: BTreeMap<String, Vec<u8>>,
    pub views: OutputViews,
    /// `None` when the case was not bound.
    pub binding: Option<BindingNotes>,
}

fn equals_initial(outputs: &[TypedOutput], initial: &BTreeMap<String, Vec<u8>>) -> Result<bool, String> {
    let mut unchanged = true;
    for o in outputs {
        let before = initial.get(&o.key).ok_or_else(|| format!("no initial bytes supplied for native output {}", o.key))?;
        if before.len() != o.bytes.len() {
            return Err(format!("native output {} has {} bytes but {} initial bytes", o.key, o.bytes.len(), before.len()));
        }
        unchanged &= *before == o.bytes;
    }
    Ok(unchanged)
}

/// Why the `v2` runs are no usable side of a comparison.
fn unusable_v2(runs: &BTreeMap<TargetId, TargetRun>) -> Option<OracleVerdict> {
    let clean = |t: &TargetId| match runs.get(t) {
        Some(TargetRun::Executed { result: r, .. }) if r.loop_report_zero && r.faults_zero => Some(r.repeats_matched),
        _ => None,
    };
    match REQUIRED_TARGETS.iter().map(clean).collect::<Option<Vec<bool>>>() {
        None => Some(OracleVerdict::V2Failed),
        Some(repeatable) => repeatable.contains(&false).then_some(OracleVerdict::V2Unstable),
    }
}

fn executed_verdict(
    outputs: &[TypedOutput],
    unchanged: bool,
    stable: bool,
    runs: &BTreeMap<TargetId, TargetRun>,
    case: &OracleCase,
) -> OracleVerdict {
    match unusable_v2(runs) {
        Some(OracleVerdict::V2Unstable) if !stable => return OracleVerdict::NativeUnstable,
        Some(verdict) => return verdict,
        None if !stable => return OracleVerdict::NativeUnstable,
        None => {}
    }
    let observable = |outs: &[TypedOutput]| outs.iter().any(|o| !o.bytes.is_empty());
    let mut v2 = runs.values().filter_map(|r| match r {
        TargetRun::Executed { result, outputs } => Some((result, outputs)),
        TargetRun::PreExecFailed(_) | TargetRun::ExecFailed(_) => None,
    });
    if !observable(outputs) && v2.clone().all(|(_, o)| !observable(o)) {
        return OracleVerdict::Inert;
    }
    if case.v2_pairs.iter().any(|p| p.comparison.agreement == Agreement::Divergent) {
        return OracleVerdict::NativeAndV2Split;
    }
    match case.native_vs.values().map(|c| c.agreement).max() {
        None | Some(Agreement::Divergent) => OracleVerdict::V2VsNativeDivergent,
        Some(_) if unchanged && v2.all(|(r, _)| !r.changed_from_baseline) => OracleVerdict::Inert,
        Some(_) if case.binding.as_ref().is_some_and(|b| !b.null_views.is_empty()) => OracleVerdict::UnprovenNullView,
        Some(Agreement::Exact) => OracleVerdict::ExactMatch,
        Some(Agreement::WithinTolerance) => OracleVerdict::WithinTolerance,
    }
}

/// Judges one compute sample.
pub fn build_case(
    case_id: CaseId,
    shader_hash: u64,
    dispatch_kind: String,
    native: &NativeOutcome,
    inputs: &CaseInputs,
    runs: &BTreeMap<TargetId, TargetRun>,
) -> OracleCase {
    let CaseInputs { initial, views, binding } = inputs;
    let strict = build_case_diff_entry(case_id.clone(), StageCombo::Compute, dispatch_kind.clone(), runs);
    let mut case = OracleCase {
        case_id,
        shader_hash: format!("{shader_hash:016x}"),
        dispatch_kind,
        verdict: OracleVerdict::NativeFailed,
        skip: None,
        binding: binding.clone(),
        native_error: None,
        targets: strict.targets,
        v2_strict_verdict: (!runs.is_empty()).then_some(strict.verdict),
        native_vs: BTreeMap::new(),
        v2_pairs: Vec::new(),
    };
    let (outputs, stable) = match native {
        NativeOutcome::Skipped(reason) => {
            let failed = matches!(reason, SkipReason::TranslationFailed(_));
            case.verdict = if failed { OracleVerdict::TranslationFailed } else { OracleVerdict::Skipped };
            case.skip = Some(SkipRecord::of(reason));
            return case;
        }
        NativeOutcome::Failed(e) => {
            case.native_error = Some(e.clone());
            return case;
        }
        NativeOutcome::Executed { outputs, stable } => (outputs, *stable),
    };
    let unchanged = match equals_initial(outputs, initial) {
        Ok(unchanged) => unchanged,
        Err(e) => {
            case.native_error = Some(e);
            return case;
        }
    };
    let v2_outputs = |t: TargetId| match runs.get(&t) {
        Some(TargetRun::Executed { outputs, .. }) => Some(outputs.as_slice()),
        _ => None,
    };
    case.native_vs = runs.keys().filter_map(|&t| Some((t, compare_readbacks(outputs, v2_outputs(t)?, initial, views)))).collect();
    case.v2_pairs = DIFF_PAIRS
        .iter()
        .filter_map(|&(lhs, rhs)| {
            let (Some(a), Some(b)) = (v2_outputs(lhs), v2_outputs(rhs)) else { return None };
            Some(V2PairComparison { lhs, rhs, comparison: compare_readbacks(a, b, initial, views) })
        })
        .collect();
    case.verdict = executed_verdict(outputs, unchanged, stable, runs, &case);
    case
}

/// Sample counts taken from admission, independently of the cases they must add up with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OracleTotals {
    pub total_samples: usize,
    pub total_compute: usize,
    /// Compute samples admitted by the replay harness.
    pub eligible: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OracleReport {
    pub schema_version: u32,
    pub report_kind: String,
    pub captures: Vec<SweepCaptureInfo>,
    pub shader_catalog_sha256: String,
    pub device_identity: String,
    pub totals: OracleTotals,
    pub executed: usize,
    pub skipped: usize,
    pub translation_failed: usize,
    pub native_failed: usize,
    pub skip_counts: BTreeMap<String, usize>,
    pub refused_opcodes: RefusedOpcodes,
    pub verdict_counts: BTreeMap<OracleVerdict, usize>,
    pub distinct_shaders_executed: BTreeSet<String>,
    pub divergent_cases: Vec<CaseId>,
    /// Whether the kernel told this run about faulting addresses; empty until [`OracleReport::with_native_run`].
    pub vm_fault_reporting: String,
    /// The untouched case whose fault or hang ended native submission.
    pub stopped_after: Option<String>,
    /// Translation or attestation failures that name no captured case.
    pub unattributed_hard_failures: Vec<String>,
    pub cases: Vec<OracleCase>,
    /// The second tier, which no number above counts.
    pub rewritten_mad: RewrittenReport,
}

pub(super) fn tally_verdicts<'a>(cases: impl Iterator<Item = &'a OracleCase> + Clone) -> BTreeMap<OracleVerdict, usize> {
    OracleVerdict::ALL.into_iter().map(|v| (v, cases.clone().filter(|c| c.verdict == v).count())).collect()
}

pub(super) fn skips<'a>(cases: impl Iterator<Item = &'a OracleCase>) -> impl Iterator<Item = &'a SkipRecord> {
    cases.filter(|c| c.verdict == OracleVerdict::Skipped).filter_map(|c| c.skip.as_ref())
}

pub(super) fn divergent_ids<'a>(cases: impl Iterator<Item = &'a OracleCase>) -> Vec<CaseId> {
    cases.filter(|c| c.verdict.is_divergent()).map(|c| c.case_id.clone()).collect()
}

pub(super) fn executed_shaders<'a>(cases: impl Iterator<Item = &'a OracleCase>) -> BTreeSet<String> {
    cases.filter(|c| c.verdict.executed()).map(|c| c.shader_hash.clone()).collect()
}

/// Every verdict and skip of one tier that fails the run, whatever the rest of the tier shows.
pub(super) fn case_failures<'a>(stopped_after: Option<&str>, cases: impl Iterator<Item = &'a OracleCase> + Clone) -> Vec<String> {
    let mut reasons: Vec<String> = stopped_after.iter().map(|c| format!("native submission ended after {c}")).collect();
    let failing = tally_verdicts(cases.clone()).into_iter().filter(|&(v, n)| n > 0 && v.is_failure());
    reasons.extend(failing.map(|(v, n)| format!("{n} {} case(s)", v.as_str())));
    if let Some(n) = tally_skips(skips(cases)).get("replay_plan") {
        reasons.push(format!("{n} admitted case(s) without a replay plan"));
    }
    reasons
}

/// Why the cases of one tier prove nothing: unstable, inert and unproven-null cases alone are not failures, but a run without
/// one conclusive case is.
pub(super) fn proves_nothing<'a>(cases: impl Iterator<Item = &'a OracleCase> + Clone) -> Option<String> {
    match cases.clone().filter(|c| c.verdict.executed()).count() {
        0 => Some("zero cases executed natively".to_owned()),
        _ if cases.clone().any(|c| c.verdict.conclusive()) => None,
        n => Some(format!("none of the {n} executed case(s) is conclusive")),
    }
}

fn write_words(out: &mut String, words: &[WordDifference], sides: [&str; 2]) {
    let [l, r] = sides;
    for d in words {
        let (a, b) = (f32::from_bits(d.lhs), f32::from_bits(d.rhs));
        let _ = writeln!(out, "        +{:#x}: {l}={:#010x} ({a:e}) {r}={:#010x} ({b:e})", d.byte_offset, d.lhs, d.rhs);
    }
}

fn write_comparison(out: &mut String, lhs: &str, rhs: &str, c: &ReadbackComparison) {
    let _ = writeln!(out, "    {lhs} vs {rhs}: {:?}", c.agreement);
    for f in &c.structural_failures {
        let _ = writeln!(out, "      {f}");
    }
    for o in c.outputs.iter().filter(|o| o.agreement == Agreement::Divergent) {
        let _ = writeln!(out, "      output {}", o.key);
        let Some(b) = &o.buffer else {
            let _ = writeln!(out, "        typed: {}", o.strict);
            write_words(out, &o.first_differences, [lhs, rhs]);
            continue;
        };
        for v in b.differing_typed_views.iter().filter(|v| !v.summary.passed()) {
            let _ = writeln!(out, "        {:?} view of {} bytes: {}", v.format, v.byte_len, v.summary);
        }
        if b.unviewed_differences > 0 {
            let _ = writeln!(out, "        {} differing byte(s) under no captured view", b.unviewed_differences);
        }
        let w = &b.untyped_words;
        if w.float_plausible + w.divergent == 0 {
            write_words(out, &o.first_differences, [lhs, rhs]);
            continue;
        }
        let _ = writeln!(
            out,
            "        untyped words: exact={} float_plausible={} divergent={} {:?} worst_ulp plausible={} divergent={:?}",
            w.exact, w.float_plausible, w.divergent, w.divergent_by_kind, w.worst_float_plausible_ulp, w.worst_divergent_f32_ulp
        );
        write_words(out, &w.first_divergent, [lhs, rhs]);
    }
}

/// The verdict counts of one tier and the detail of every case that needs a look.
pub(super) fn write_cases<'a>(out: &mut String, tier: OracleTier, cases: impl Iterator<Item = &'a OracleCase> + Clone) {
    let native = tier.native_label();
    for (v, n) in tally_verdicts(cases.clone()) {
        let _ = writeln!(out, "  {:<24} {n:>6}", v.as_str());
    }
    let by_heuristic = |c: &&OracleCase| c.verdict == OracleVerdict::WithinTolerance && c.relies_on_float_plausible_words();
    let heuristic: Vec<&OracleCase> = cases.clone().filter(by_heuristic).collect();
    let _ = writeln!(out, "within_tolerance only by the untyped float-plausible word heuristic: {}", heuristic.len());
    for c in heuristic {
        let words = || c.native_vs.values().flat_map(|r| &r.outputs).filter_map(|o| Some(&o.buffer.as_ref()?.untyped_words));
        let plausible = words().map(|w| w.float_plausible).max().unwrap_or(0);
        let beyond = words().map(|w| w.float_plausible_beyond_max_ulp).max().unwrap_or(0);
        let worst = words().map(|w| w.worst_float_plausible_ulp).max().unwrap_or(0);
        let _ = writeln!(
            out,
            "  {} shader={}: worst output has {plausible} float-plausible word(s), {beyond} beyond {FLOAT_MAX_ULP} ULP, worst {worst} ULP",
            c.case_id, c.shader_hash
        );
    }
    for (sides, o) in cases.clone().flat_map(|c| c.one_sided_writes(native).map(move |(s, o)| ((c, s), o))) {
        let ((c, [lhs, rhs]), w) = (sides, o.one_sided_write.expect("a filtered output"));
        let (wrote, silent) = if w.written_by_lhs { (lhs, rhs) } else { (rhs, lhs) };
        let size = if w.within_tolerance { "BELOW tolerance" } else { "beyond tolerance" };
        let _ = writeln!(out, "one-sided write {} {}: {wrote} wrote, {silent} left the initial bytes; {size}", c.case_id, o.key);
    }
    for (reason, n) in tally_skips(skips(cases.clone())) {
        let _ = writeln!(out, "skipped {reason}: {n}");
        let matching = cases.clone().filter_map(|c| Some((c, c.skip.as_ref().filter(|s| s.reason == reason)?)));
        for (c, s) in matching.take(MAX_SKIPS_SHOWN) {
            let _ = writeln!(out, "  {}: {}", c.case_id, s.detail);
        }
        if n > MAX_SKIPS_SHOWN {
            let _ = writeln!(out, "  ... {} more in the JSON report", n - MAX_SKIPS_SHOWN);
        }
    }
    for (reason, opcodes) in tally_opcodes(skips(cases.clone())) {
        let _ = writeln!(out, "first refused instruction, {reason}: {opcodes:?}");
    }
    for c in cases.clone() {
        match c.verdict {
            OracleVerdict::NativeFailed => {
                let _ = writeln!(out, "native_failed {}: {}", c.case_id, c.native_error.as_deref().unwrap_or("no error recorded"));
            }
            OracleVerdict::V2Failed => {
                let _ = writeln!(out, "v2_failed {}: {:?}", c.case_id, c.targets);
            }
            OracleVerdict::TranslationFailed => {
                let _ = writeln!(out, "translation_failed {}: {}", c.case_id, c.skip.as_ref().map_or("no error recorded", |s| &s.detail));
            }
            OracleVerdict::V2Unstable => {
                let unstable: Vec<_> = c.targets.iter().filter(|(_, r)| r.repeats_matched == Some(false)).map(|(t, _)| t.as_str()).collect();
                let _ = writeln!(out, "v2_unstable {} shader={}: repeats differ on {unstable:?}", c.case_id, c.shader_hash);
            }
            OracleVerdict::UnprovenNullView => {
                let nulls = c.binding.as_ref().map_or(&[][..], |b| &b.null_views);
                let _ = writeln!(out, "unproven_null_view {} shader={}: {nulls:?}", c.case_id, c.shader_hash);
            }
            OracleVerdict::NativeUnstable => {
                let _ = writeln!(out, "native_unstable {} shader={}", c.case_id, c.shader_hash);
            }
            _ => {}
        }
    }
    for c in cases.filter(|c| c.verdict.is_divergent()) {
        let agrees: Vec<&str> = c.native_agrees_with().into_iter().map(TargetId::as_str).collect();
        let _ = writeln!(
            out,
            "{} {} shader={} ({}) {native} agrees with {agrees:?}",
            c.verdict.as_str().to_uppercase(),
            c.case_id,
            c.shader_hash,
            c.dispatch_kind
        );
        for (t, r) in c.native_vs.iter().filter(|(_, r)| r.agreement == Agreement::Divergent) {
            write_comparison(out, native, t.as_str(), r);
        }
        for p in c.v2_pairs.iter().filter(|p| p.comparison.agreement == Agreement::Divergent) {
            write_comparison(out, p.lhs.as_str(), p.rhs.as_str(), &p.comparison);
        }
    }
}

impl OracleReport {
    /// Tallies `cases` and refuses totals they do not add up to.
    pub fn new(
        captures: Vec<SweepCaptureInfo>,
        shader_catalog_sha256: String,
        device_identity: String,
        totals: OracleTotals,
        cases: Vec<OracleCase>,
        rewritten_mad: Vec<RewrittenCase>,
    ) -> Result<Self, String> {
        let count = |f: fn(OracleVerdict) -> bool| cases.iter().filter(|c| f(c.verdict)).count();
        let report = Self {
            schema_version: ORACLE_REPORT_SCHEMA_VERSION,
            report_kind: ORACLE_REPORT_KIND.to_owned(),
            captures,
            shader_catalog_sha256,
            device_identity,
            totals,
            executed: count(OracleVerdict::executed),
            skipped: count(|v| v == OracleVerdict::Skipped),
            translation_failed: count(|v| v == OracleVerdict::TranslationFailed),
            native_failed: count(|v| v == OracleVerdict::NativeFailed),
            skip_counts: tally_skips(skips(cases.iter())),
            refused_opcodes: tally_opcodes(skips(cases.iter())),
            verdict_counts: tally_verdicts(cases.iter()),
            distinct_shaders_executed: executed_shaders(cases.iter()),
            divergent_cases: divergent_ids(cases.iter()),
            vm_fault_reporting: String::new(),
            stopped_after: None,
            unattributed_hard_failures: Vec::new(),
            cases,
            rewritten_mad: RewrittenReport::new(rewritten_mad),
        };
        let errors = report.denominator_errors();
        if errors.is_empty() { Ok(report) } else { Err(format!("inconsistent PM4 oracle report: {}", errors.join("; "))) }
    }

    pub fn with_native_run(mut self, vm_fault_reporting: String, stopped: Option<Stop>) -> Self {
        self.vm_fault_reporting = vm_fault_reporting;
        match stopped {
            Some(Stop { tier: OracleTier::Untouched, after }) => self.stopped_after = Some(after),
            Some(Stop { tier: OracleTier::RewrittenMad, after }) => self.rewritten_mad.stopped_after = Some(after),
            None => {}
        }
        self
    }

    pub fn with_unattributed_hard_failures(mut self, failures: Vec<String>) -> Self {
        self.unattributed_hard_failures = failures;
        self
    }

    /// Every way the recorded numbers fail to add up; also covers a report read back from JSON.
    pub fn denominator_errors(&self) -> Vec<String> {
        let mut errors = Vec::new();
        let OracleTotals { total_samples, total_compute, eligible } = self.totals;
        if self.schema_version != ORACLE_REPORT_SCHEMA_VERSION || self.report_kind != ORACLE_REPORT_KIND {
            errors.push(format!("unexpected report {:?} schema v{}", self.report_kind, self.schema_version));
        }
        if total_compute > total_samples {
            errors.push(format!("total_compute {total_compute} > total_samples {total_samples}"));
        }
        let (skipped, untranslated, failed, executed) = (self.skipped, self.translation_failed, self.native_failed, self.executed);
        if skipped + untranslated + failed + executed != total_compute {
            errors.push(format!(
                "skipped {skipped} + translation_failed {untranslated} + failed {failed} + executed {executed} != total_compute {total_compute}"
            ));
        }
        let not_admitted = self.skip_counts.get("not_admitted").copied().unwrap_or(0);
        if eligible + not_admitted + untranslated != total_compute {
            errors.push(format!(
                "eligible {eligible} + not_admitted {not_admitted} + translation_failed {untranslated} != total_compute {total_compute}"
            ));
        }
        let verdicts: usize = self.verdict_counts.values().sum();
        if verdicts != self.cases.len() || self.verdict_counts != tally_verdicts(self.cases.iter()) {
            errors.push(format!("verdict counts {:?} do not tally the {} recorded cases", self.verdict_counts, self.cases.len()));
        }
        let of = |v: OracleVerdict| self.verdict_counts.get(&v).copied().unwrap_or(0);
        let counted = [of(OracleVerdict::Skipped), of(OracleVerdict::TranslationFailed), of(OracleVerdict::NativeFailed)];
        if counted != [skipped, untranslated, failed] || executed + skipped + untranslated + failed != verdicts {
            errors.push(format!("skipped {skipped} / failed {failed} / executed {executed} do not match the verdict counts"));
        }
        if self.skip_counts.values().sum::<usize>() != skipped || self.skip_counts != tally_skips(skips(self.cases.iter())) {
            errors.push(format!("skip counts {:?} do not tally {skipped} skipped case(s)", self.skip_counts));
        }
        if self.refused_opcodes != tally_opcodes(skips(self.cases.iter())) {
            errors.push(format!("refused opcodes {:?} do not tally the skipped cases", self.refused_opcodes));
        }
        if self.divergent_cases != divergent_ids(self.cases.iter()) || self.distinct_shaders_executed != executed_shaders(self.cases.iter()) {
            errors.push("divergent or distinct-shader list does not match the recorded cases".to_owned());
        }
        let mut seen = BTreeSet::new();
        for c in &self.cases {
            if !seen.insert(&c.case_id) {
                errors.push(format!("case {} is recorded twice", c.case_id));
            }
            if c.skip.is_some() != matches!(c.verdict, OracleVerdict::Skipped | OracleVerdict::TranslationFailed) {
                errors.push(format!("case {} is {} with skip record {:?}", c.case_id, c.verdict.as_str(), c.skip));
            }
        }
        errors.extend(self.rewritten_mad.denominator_errors(&self.cases));
        errors
    }

    /// Why this run is not a pass, for either tier.
    pub fn failure_reasons(&self) -> Vec<String> {
        let mut reasons = self.denominator_errors();
        reasons.extend(case_failures(self.stopped_after.as_deref(), self.cases.iter()));
        reasons.extend(self.unattributed_hard_failures.iter().map(|e| format!("hard failure of no known case: {e}")));
        reasons.extend(proves_nothing(self.cases.iter()));
        reasons.extend(self.rewritten_mad.failure_reasons());
        reasons
    }

    pub fn has_failures(&self) -> bool {
        !self.failure_reasons().is_empty()
    }

    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("serialize PM4 oracle report: {e}"))
    }

    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let OracleTotals { total_samples, total_compute, eligible } = self.totals;
        let _ = writeln!(out, "=== native PM4 oracle (schema v{}) on {} ===", self.schema_version, self.device_identity);
        for c in &self.captures {
            let _ = writeln!(out, "capture {} = {} ({} bytes, sha256={}, {} samples)", c.tag, c.path, c.byte_len, c.sha256, c.samples);
        }
        let _ = writeln!(out, "shader catalog sha256={}", self.shader_catalog_sha256);
        let _ = writeln!(out, "samples: total={total_samples} compute={total_compute} eligible={eligible}");
        let _ = writeln!(
            out,
            "native: executed={}/{total_compute} skipped={} translation_failed={} failed={} distinct_shaders_executed={}",
            self.executed,
            self.skipped,
            self.translation_failed,
            self.native_failed,
            self.distinct_shaders_executed.len()
        );
        let _ = writeln!(out, "GPUVM fault reporting: {}", self.vm_fault_reporting);
        write_cases(&mut out, OracleTier::Untouched, self.cases.iter());
        self.rewritten_mad.write_summary(&mut out, &self.cases);
        for r in self.failure_reasons() {
            let _ = writeln!(out, "FAILURE: {r}");
        }
        out
    }
}

#[cfg(test)]
#[path = "report_tests.rs"]
pub(super) mod tests;
