//! The second oracle tier: shaders refused for `v_mad_f32` and its kin, run after a binary rewrite into `v_mul_f32` and
//! `v_add_f32`. Its numbers stand beside the untouched tier's and are never added into them.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use super::super::types::{CaseId, REQUIRED_TARGETS};
use super::SkipReason;
use super::compare::{Agreement, ReadbackComparison};
use super::plan_report::{PlannedCase, failing_skips, write_plan_cases};
use super::report::{
    OracleCase, OracleVerdict, RefusedOpcodes, SkipRecord, case_failures, divergent_ids, executed_shaders, proves_nothing, skips, tally_opcodes,
    tally_skips, tally_verdicts, write_cases,
};
use super::rewrite::RewriteStats;

pub const REWRITTEN_LABEL: &str = "BINARY-REWRITTEN code: v_mad_f32/v_mac_f32/v_madak_f32 replaced by v_mul_f32+v_add_f32; not untouched silicon truth";
/// The opcodes whose refusal by the untouched scan makes a case a candidate.
const REWRITTEN_OPCODES: [&str; 3] = ["v_mad_f32", "v_mac_f32", "v_madak_f32"];

/// Which machine code the native side of a comparison ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OracleTier {
    /// The captured bytes as they are.
    Untouched,
    RewrittenMad,
}

impl OracleTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Untouched => "untouched",
            Self::RewrittenMad => "rewritten_mad",
        }
    }

    /// The native side's name in a printed comparison.
    pub const fn native_label(self) -> &'static str {
        match self {
            Self::Untouched => "native",
            Self::RewrittenMad => "native_rewritten_mad",
        }
    }
}

/// The fault or hang that ended native submission for both tiers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stop {
    pub tier: OracleTier,
    pub after: String,
}

/// Whether the untouched tier's `skip` makes its case a candidate of this tier.
pub fn is_candidate(skip: &SkipRecord) -> bool {
    skip.reason == SkipReason::UnsupportedOpcode(String::new()).key() && skip.refused_opcode().is_some_and(|op| REWRITTEN_OPCODES.contains(&op))
}

fn rewritten_reason(reason: impl std::fmt::Display) -> String {
    format!("{}: {reason}", OracleTier::RewrittenMad.as_str())
}

/// What the denominators need of one case of either report.
struct Row<'a> {
    id: &'a CaseId,
    shader: &'a str,
    skip: Option<&'a SkipRecord>,
    bound: bool,
}

impl<'a> Row<'a> {
    fn judged(c: &'a OracleCase) -> Self {
        Self { id: &c.case_id, shader: &c.shader_hash, skip: c.skip.as_ref(), bound: c.binding.is_some() }
    }

    fn planned(c: &'a PlannedCase) -> Self {
        Self { id: &c.case_id, shader: &c.shader_hash, skip: c.skip.as_ref(), bound: c.binding.is_some() }
    }
}

/// Every candidate among the `untouched` cases must be one row of the tier, and no row may claim a step it skipped.
fn row_errors<'a>(untouched: impl Iterator<Item = Row<'a>>, tier: impl Iterator<Item = (Option<&'a RewriteStats>, Row<'a>)>) -> Vec<String> {
    let mut errors = Vec::new();
    let mut missing: BTreeMap<&CaseId, &str> =
        untouched.filter(|r| r.skip.is_some_and(is_candidate)).map(|r| (r.id, r.shader)).collect();
    for (rewrite, r) in tier {
        if missing.remove(r.id) != Some(r.shader) {
            errors.push(format!("case {} shader={} is recorded twice or is no untouched candidate", r.id, r.shader));
        }
        if rewrite.is_some_and(|s| s.v_mad_f32 + s.v_mac_f32 + s.v_madak_f32 == 0) {
            errors.push(format!("case {} counts as rewritten with no rewritten instruction", r.id));
        }
        if r.bound && rewrite.is_none() {
            errors.push(format!("case {} is bound without a rewrite", r.id));
        }
        if !r.bound && r.skip.is_none() {
            errors.push(format!("case {} is neither bound nor skipped", r.id));
        }
    }
    errors.extend(missing.keys().map(|id| format!("untouched candidate {id} is missing from the tier")));
    errors
}

/// One candidate, judged like an untouched case.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RewrittenCase {
    /// `None` when the rewriter or the launch checks after it refused the shader.
    pub rewrite: Option<RewriteStats>,
    pub case: OracleCase,
}

/// The tier's section of an executed report. Every candidate is skipped, `native_failed` or executed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RewrittenReport {
    pub tier: OracleTier,
    pub label: String,
    /// Untouched cases skipped for one of the rewritten opcodes.
    pub candidates: usize,
    pub rewritten: usize,
    pub bound: usize,
    pub executed: usize,
    pub skipped: usize,
    pub native_failed: usize,
    pub skip_counts: BTreeMap<String, usize>,
    pub refused_opcodes: RefusedOpcodes,
    pub verdict_counts: BTreeMap<OracleVerdict, usize>,
    pub exact_match: usize,
    pub within_tolerance: usize,
    pub divergent: usize,
    pub distinct_shaders: BTreeSet<String>,
    pub distinct_shaders_executed: BTreeSet<String>,
    pub divergent_cases: Vec<CaseId>,
    /// The rewritten case whose fault or hang ended native submission.
    pub stopped_after: Option<String>,
    pub cases: Vec<RewrittenCase>,
}

fn judged(cases: &[RewrittenCase]) -> impl Iterator<Item = &OracleCase> + Clone {
    cases.iter().map(|c| &c.case)
}

impl RewrittenReport {
    /// Tallies `cases`; [`RewrittenReport::denominator_errors`] judges them.
    pub(super) fn new(cases: Vec<RewrittenCase>) -> Self {
        let count = |f: fn(OracleVerdict) -> bool| judged(&cases).filter(|c| f(c.verdict)).count();
        Self {
            tier: OracleTier::RewrittenMad,
            label: REWRITTEN_LABEL.to_owned(),
            candidates: cases.len(),
            rewritten: cases.iter().filter(|c| c.rewrite.is_some()).count(),
            bound: judged(&cases).filter(|c| c.binding.is_some()).count(),
            executed: count(OracleVerdict::executed),
            skipped: count(|v| v == OracleVerdict::Skipped),
            native_failed: count(|v| v == OracleVerdict::NativeFailed),
            skip_counts: tally_skips(skips(judged(&cases))),
            refused_opcodes: tally_opcodes(skips(judged(&cases))),
            verdict_counts: tally_verdicts(judged(&cases)),
            exact_match: count(|v| v == OracleVerdict::ExactMatch),
            within_tolerance: count(|v| v == OracleVerdict::WithinTolerance),
            divergent: count(OracleVerdict::is_divergent),
            distinct_shaders: judged(&cases).map(|c| c.shader_hash.clone()).collect(),
            distinct_shaders_executed: executed_shaders(judged(&cases)),
            divergent_cases: divergent_ids(judged(&cases)),
            stopped_after: None,
            cases,
        }
    }

    /// Every way the tier fails to add up on its own or with the `untouched` cases it was drawn from.
    pub(super) fn denominator_errors(&self, untouched: &[OracleCase]) -> Vec<String> {
        let mut errors = Vec::new();
        if self.tier != OracleTier::RewrittenMad || self.label != REWRITTEN_LABEL {
            errors.push(format!("the section calls itself {:?} {:?}", self.tier, self.label));
        }
        let Self { candidates, skipped, native_failed, executed, .. } = *self;
        if skipped + native_failed + executed != candidates {
            errors.push(format!("skipped {skipped} + native_failed {native_failed} + executed {executed} != candidates {candidates}"));
        }
        let counts = |r: Self| Self { stopped_after: None, cases: Vec::new(), ..r };
        if counts(self.clone()) != counts(Self::new(self.cases.clone())) {
            errors.push(format!("the counts do not tally the {} recorded cases", self.cases.len()));
        }
        let skip_and_verdict_disagree = |c: &&OracleCase| c.skip.is_some() != (c.verdict == OracleVerdict::Skipped);
        for c in judged(&self.cases).filter(skip_and_verdict_disagree) {
            errors.push(format!("case {} is {} with skip record {:?}", c.case_id, c.verdict.as_str(), c.skip));
        }
        let rows = self.cases.iter().map(|c| (c.rewrite.as_ref(), Row::judged(&c.case)));
        errors.extend(row_errors(untouched.iter().map(Row::judged), rows));
        errors.into_iter().map(rewritten_reason).collect()
    }

    /// Why the tier fails the run although its denominators may add up; having no candidate is no failure.
    pub(super) fn failure_reasons(&self) -> Vec<String> {
        let mut reasons = case_failures(self.stopped_after.as_deref(), judged(&self.cases));
        if self.candidates > 0 {
            reasons.extend(proves_nothing(judged(&self.cases)));
        }
        reasons.into_iter().map(rewritten_reason).collect()
    }

    pub(super) fn write_summary(&self, out: &mut String, untouched: &[OracleCase]) {
        write_heading(out, &self.label);
        let _ = writeln!(
            out,
            "candidates={} rewritten={} bound={} executed={} skipped={} native_failed={} distinct_shaders={} distinct_shaders_executed={}",
            self.candidates,
            self.rewritten,
            self.bound,
            self.executed,
            self.skipped,
            self.native_failed,
            self.distinct_shaders.len(),
            self.distinct_shaders_executed.len()
        );
        if self.candidates > 0 {
            self.write_table(out);
            write_cases(out, OracleTier::RewrittenMad, judged(&self.cases));
        }
        let native = |cases: &[&OracleCase]| {
            let conclusive = cases.iter().filter(|c| c.verdict.conclusive()).count();
            let shaders = executed_shaders(cases.iter().copied());
            (format!("executed={} conclusive={conclusive} shaders={}", cases.iter().filter(|c| c.verdict.executed()).count(), shaders.len()), shaders)
        };
        let (before, untouched_shaders) = native(&untouched.iter().collect::<Vec<_>>());
        let (added, shaders) = native(&judged(&self.cases).collect::<Vec<_>>());
        let total = untouched.len();
        let _ = writeln!(out, "coverage before, tier untouched:     {before} of {total} compute cases");
        let _ = writeln!(
            out,
            "coverage after, tier rewritten_mad: {added} on top, so {} of {total} compute cases and {} shaders ran in some tier",
            self.executed + untouched.iter().filter(|c| c.verdict.executed()).count(),
            untouched_shaders.union(&shaders).count()
        );
    }

    fn write_table(&self, out: &mut String) {
        let against = REQUIRED_TARGETS.map(|t| format!("vs {}", t.as_str()));
        let header = ["case", "shader", "rewritten ops", "verdict"].map(str::to_owned).into_iter().chain(against);
        let rows = self.cases.iter().map(|RewrittenCase { rewrite, case }| {
            let verdict = match &case.skip {
                Some(s) => format!("skipped: {}", s.reason),
                None => case.verdict.as_str().to_owned(),
            };
            let agreement = REQUIRED_TARGETS.map(|t| case.native_vs.get(&t).map_or("-".to_owned(), agreement_cell));
            [case.case_id.0.clone(), case.shader_hash.clone(), rewrite_cell(rewrite.as_ref()), verdict].into_iter().chain(agreement).collect()
        });
        let _ = writeln!(out, "{} vs each v2 target, with the worst difference:", OracleTier::RewrittenMad.native_label());
        write_columns(out, &std::iter::once(header.collect()).chain(rows).collect::<Vec<_>>());
    }
}

fn write_heading(out: &mut String, label: &str) {
    let _ = writeln!(out, "\n=== tier {}: {label} ===", OracleTier::RewrittenMad.as_str());
}

fn write_columns(out: &mut String, rows: &[Vec<String>]) {
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
    let widths: Vec<usize> = (0..columns).map(|i| rows.iter().filter_map(|r| r.get(i)).map(|c| c.chars().count()).max().unwrap_or(0)).collect();
    for row in rows {
        let cells: Vec<String> = row.iter().zip(&widths).map(|(c, &w)| format!("{c:<w$}")).collect();
        let _ = writeln!(out, "  {}", cells.join(" | ").trim_end());
    }
}

fn rewrite_cell(stats: Option<&RewriteStats>) -> String {
    stats.map_or("none".to_owned(), |s| format!("mad={} mac={} madak={}", s.v_mad_f32, s.v_mac_f32, s.v_madak_f32))
}

/// The agreement of one comparison and its worst difference in each unit it was measured in.
fn agreement_cell(c: &ReadbackComparison) -> String {
    let mut cell = match c.agreement {
        Agreement::Exact => return "exact".to_owned(),
        Agreement::WithinTolerance => "within".to_owned(),
        Agreement::Divergent => "DIVERGENT".to_owned(),
    };
    let buffers = || c.outputs.iter().filter_map(|o| o.buffer.as_ref());
    let words = || buffers().map(|b| &b.untyped_words);
    let images = c.outputs.iter().filter(|o| o.buffer.is_none()).map(|o| &o.strict);
    let typed = || images.clone().chain(buffers().flat_map(|b| &b.differing_typed_views).map(|v| &v.summary));
    let ulp = words().map(|w| w.worst_float_plausible_ulp.max(w.worst_divergent_f32_ulp.unwrap_or(0))).max().unwrap_or(0);
    let relative = typed().map(|s| s.max_rel_err).fold(0.0, f64::max);
    let lsb = typed().map(|s| s.max_lsb_err).max().unwrap_or(0);
    let divergent: u64 = words().map(|w| w.divergent).sum();
    let unviewed: u64 = buffers().map(|b| b.unviewed_differences).sum();
    let one_sided = c.outputs.iter().filter(|o| o.one_sided_write.is_some()).count();
    let parts = [
        (ulp > 0, format!("{ulp} ulp")),
        (relative > 0.0, format!("rel {relative:.1e}")),
        (lsb > 0, format!("{lsb} lsb")),
        (divergent > 0, format!("{divergent} divergent word(s)")),
        (unviewed > 0, format!("{unviewed} unviewed byte(s)")),
        (one_sided > 0, format!("{one_sided} one-sided write(s)")),
        (!c.structural_failures.is_empty(), "other outputs".to_owned()),
    ];
    for (_, part) in parts.iter().filter(|(shown, _)| *shown) {
        let _ = write!(cell, ", {part}");
    }
    cell
}

/// One candidate of a plan that never ran.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlannedRewrite {
    /// `None` when the rewriter or the launch checks after it refused the shader.
    pub rewrite: Option<RewriteStats>,
    pub case: PlannedCase,
}

/// The tier's section of a plan-only report. Every candidate is skipped or bindable.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RewrittenPlan {
    pub tier: OracleTier,
    pub label: String,
    /// Untouched cases skipped for one of the rewritten opcodes.
    pub candidates: usize,
    pub rewritten: usize,
    /// Cases a native run would submit.
    pub bindable: usize,
    pub skip_counts: BTreeMap<String, usize>,
    pub refused_opcodes: RefusedOpcodes,
    pub distinct_shaders: BTreeSet<String>,
    pub distinct_bindable_shaders: BTreeSet<String>,
    pub cases: Vec<PlannedRewrite>,
}

impl RewrittenPlan {
    /// Refuses cases that are not exactly the candidates among the `untouched` ones.
    pub(super) fn new(untouched: &[PlannedCase], cases: Vec<PlannedRewrite>) -> Result<Self, String> {
        let rows = cases.iter().map(|c| (c.rewrite.as_ref(), Row::planned(&c.case)));
        let mut errors = row_errors(untouched.iter().map(Row::planned), rows);
        errors.extend(cases.iter().map(|c| &c.case).filter(|c| c.binding.is_some() && c.skip.is_some()).map(|c| format!("case {} is bound and skipped", c.case_id)));
        if !errors.is_empty() {
            return Err(rewritten_reason(errors.join("; ")));
        }
        let skips = || cases.iter().filter_map(|c| c.case.skip.as_ref());
        let bindable = || cases.iter().filter(|c| c.case.skip.is_none());
        Ok(Self {
            tier: OracleTier::RewrittenMad,
            label: REWRITTEN_LABEL.to_owned(),
            candidates: cases.len(),
            rewritten: cases.iter().filter(|c| c.rewrite.is_some()).count(),
            bindable: bindable().count(),
            skip_counts: tally_skips(skips()),
            refused_opcodes: tally_opcodes(skips()),
            distinct_shaders: cases.iter().map(|c| c.case.shader_hash.clone()).collect(),
            distinct_bindable_shaders: bindable().map(|c| c.case.shader_hash.clone()).collect(),
            cases,
        })
    }

    pub(super) fn failure_reasons(&self) -> Vec<String> {
        failing_skips(&self.skip_counts).map(rewritten_reason).collect()
    }

    pub(super) fn write_summary(&self, out: &mut String) {
        write_heading(out, &self.label);
        let _ = writeln!(
            out,
            "candidates={} rewritten={} bindable={} distinct_shaders={} distinct_bindable_shaders={}",
            self.candidates,
            self.rewritten,
            self.bindable,
            self.distinct_shaders.len(),
            self.distinct_bindable_shaders.len()
        );
        for PlannedRewrite { rewrite, case } in &self.cases {
            let _ = writeln!(out, "candidate {} shader={} rewritten ops: {}", case.case_id, case.shader_hash, rewrite_cell(rewrite.as_ref()));
        }
        write_plan_cases(out, self.cases.iter().map(|c| &c.case));
    }
}

#[cfg(test)]
#[path = "tier_tests.rs"]
mod tests;
