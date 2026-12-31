//! Which pipelines of a timed session have inputs the replay admits, which do not, and why; needs no GPU.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde::Serialize;
use vesuvite_perf_format::ReadCapture;
use vesuvite_perf_format::v1::{self, BindingSourceKind, ShaderStageKind};

use super::admit::{check_user_data_for_mode, role_proto, slot_allowed_for_heap_and_samplers, unsupported_is_required_for_diff};
use super::capture::{LoadedCapture, binding_source_label, unsupported_reason_label};
use super::catalog::ShaderCatalog;
use super::types::*;

/// The timed capture whose pipelines `veprof_session_coverage` asks about.
pub const ENV_VEPROF_SESSION: &str = "VSV_VEPROF_SESSION";
/// Over every slot of a D3D12 shader-visible view heap (1,000,000 descriptors at most).
const ANY_HEAP_SLOT: u32 = 999_999;
const MAX_DETAILS: usize = 3;

pub type Translated = BTreeMap<(CaseId, TargetId), TranslationOutcome>;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SessionPipeline {
    pub tuple: String,
    pub stages: Vec<(StageRole, u64)>,
    pub gpu_ms: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SessionPipelines {
    pub pipelines: Vec<SessionPipeline>,
    /// Timed names that are no pipeline: the layer's own passes and list starts.
    pub not_pipelines: Vec<String>,
}

/// `compute <h>`, `draws: vertex <h> + pixel <h>`, ... as `cardzones::pipeline` and `targets_name` print them.
pub fn parse_session_name(name: &str) -> Option<Vec<(StageRole, u64)>> {
    let body = name.strip_prefix("draws: ").unwrap_or(name);
    let mut stages = Vec::new();
    for part in body.split(" + ") {
        let (stage, hash) = part.trim().split_once(' ')?;
        let role = match stage {
            "compute" => StageRole::Compute,
            "vertex" => StageRole::Vertex,
            "mesh" => StageRole::Mesh,
            "pixel" => StageRole::Pixel,
            "geometry" => StageRole::Geometry,
            _ => return None,
        };
        let hash = (hash.len() == 16).then(|| u64::from_str_radix(hash, 16).ok()).flatten()?;
        stages.push((role, hash));
    }
    (!stages.is_empty()).then_some(stages)
}

fn tuple_of(stages: &[(StageRole, u64)]) -> String {
    let parts: Vec<String> = stages.iter().map(|&(r, h)| format!("{}.{h:016x}", stage_kind_tag(role_proto(r)))).collect();
    parts.join("+")
}

pub fn tuple_of_case(id: &CaseId) -> &str {
    let body = id.0.split_once(':').map_or(id.0.as_str(), |(_, b)| b);
    body.rsplit_once('#').map_or(body, |(t, _)| t)
}

pub fn session_pipelines(read: &ReadCapture) -> SessionPipelines {
    let mut us: BTreeMap<&str, u64> = BTreeMap::new();
    for e in read.capture.shader_timings.iter().flat_map(|b| &b.entries) {
        if let Some(name) = read.strings.resolve(e.shader_name_id) {
            *us.entry(name).or_default() += e.gpu_us_total;
        }
    }
    let mut out = SessionPipelines::default();
    for (name, us) in us {
        match parse_session_name(name) {
            Some(stages) => out.pipelines.push(SessionPipeline { tuple: tuple_of(&stages), stages, gpu_ms: us as f64 / 1000.0 }),
            None => out.not_pipelines.push(name.to_owned()),
        }
    }
    out.pipelines.sort_by(|a, b| b.gpu_ms.total_cmp(&a.gpu_ms).then_with(|| a.tuple.cmp(&b.tuple)));
    out
}

/// What the captures hold for one stage tuple.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TupleEvidence {
    pub admitted: usize,
    pub excluded: BTreeMap<String, usize>,
    /// The unsupported bindings some stage reads, as `source reason detail`.
    pub blocking_bindings: BTreeMap<String, usize>,
}

impl TupleEvidence {
    fn main_reason(&self) -> Option<&str> {
        self.excluded.iter().max_by_key(|&(k, n)| (*n, std::cmp::Reverse(k))).map(|(k, _)| k.as_str())
    }
}

pub type Evidence = BTreeMap<String, TupleEvidence>;

/// Adds one capture's diff-mode dispositions to `evidence`; captures can be loaded and dropped one at a time.
pub fn add_evidence(
    evidence: &mut Evidence,
    captures: &[(&str, &LoadedCapture)],
    candidates: &[Stage1Candidate],
    plan: &FrozenCoveragePlan,
    translated: &Translated,
) {
    for (id, d) in &plan.dispositions {
        let e = evidence.entry(tuple_of_case(id).to_owned()).or_default();
        match d {
            SampleDisposition::Admitted { .. } => e.admitted += 1,
            SampleDisposition::Excluded { reason } => *e.excluded.entry(reason.key()).or_default() += 1,
        }
    }
    for c in candidates {
        if !matches!(plan.dispositions.get(&c.case_id), Some(SampleDisposition::Excluded { .. })) {
            continue;
        }
        let read = &captures[c.capture_index].1.read;
        let sample = &read.capture.pipeline_inputs[c.capture_sample_ordinal];
        let sets: Vec<&TranslatedStageSet> = REQUIRED_TARGETS
            .iter()
            .filter_map(|&t| match translated.get(&(c.case_id.clone(), t)) {
                Some(TranslationOutcome::Ok(set)) => Some(set),
                _ => None,
            })
            .collect();
        let e = evidence.entry(tuple_of_case(&c.case_id).to_owned()).or_default();
        for u in &sample.unsupported_bindings {
            if !unsupported_is_required_for_diff(u, sample, &sets, c.graphics_state.as_ref()) {
                continue;
            }
            let reason = v1::UnsupportedBindingReason::try_from(u.reason).unwrap_or_default();
            let source = BindingSourceKind::try_from(u.source).unwrap_or_default();
            let detail = read.strings.resolve(u.detail_id).unwrap_or("?");
            let key = format!("{} {} {detail}", binding_source_label(source), unsupported_reason_label(reason));
            *e.blocking_bindings.entry(key).or_default() += 1;
        }
    }
}

/// A stage-1 candidate for `p` as if a capture held a clean sample with every heap slot, to ask what the harness itself refuses.
fn assumed_candidate(p: &SessionPipeline) -> Option<Stage1Candidate> {
    let roles: Vec<StageRole> = p.stages.iter().map(|&(r, _)| r).collect();
    Some(Stage1Candidate {
        case_id: CaseId(format!("static:{}#0", p.tuple)),
        capture_index: 0,
        capture_tag: "static".to_owned(),
        capture_sample_ordinal: 0,
        pipeline_id: 0,
        stage_combo: StageCombo::from_roles(&roles)?,
        dispatch_kind: 0,
        stage_hashes: p.stages.clone(),
        quad_mask_needed: false,
        dual_src_blend: false,
        rect_list_gs_needed: false,
        graphics_state: None,
        viewport_extent: None,
        heap_layout: ReplayHeapLayout::for_max_heap_slot(Some(ANY_HEAP_SLOT)).ok()?,
    })
}

/// What a pipeline needs of a capture, and what the harness refuses however good the capture is.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct StaticNeeds {
    pub blocker: Option<String>,
    /// It indexes `ResourceDescriptorHeap`, so the recorder must run its slot probe first.
    pub needs_heap_probe: bool,
    pub needs_sampler_heap: bool,
}

fn assumed_sample(role: StageRole, r: &TranslatedStageRequirements) -> v1::PipelineInputSample {
    let inline = if role == StageRole::Compute { vesuvite_shader::emit_spirv::INLINE_USER_DATA_CS } else { vesuvite_shader::emit_spirv::INLINE_USER_DATA_GFX };
    v1::PipelineInputSample {
        quad_bits: 0xf,
        stages: vec![v1::StageInputSnapshot {
            stage: role_proto(role) as i32,
            user_data: vec![0; r.user_data_dwords as usize],
            inline_dwords: r.user_data_dwords.min(inline),
            ..Default::default()
        }],
        bindings: [(BindingSourceKind::SamplerHeap, v1::ResourceKind::Sampler), (BindingSourceKind::ResourceHeap, v1::ResourceKind::Buffer)]
            .into_iter()
            .map(|(source, kind)| v1::BoundResourceInput {
                stage: role_proto(role) as i32,
                source: source as i32,
                resource_kind: kind as i32,
                sampler_words: if kind == v1::ResourceKind::Sampler { vec![0; 13] } else { Vec::new() },
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    }
}

fn stage_blocker(m: &TranslatedStageModule, layout: ReplayHeapLayout) -> Option<String> {
    let r = &m.requirements;
    if r.uses_rtas {
        return Some("reads an acceleration structure".to_owned());
    }
    if r.uses_global_memory_or_pool {
        return Some("reads guest memory by address".to_owned());
    }
    let slot = r.proven_set0_slots.iter().find_map(|&(binding, slot)| {
        let e = slot_allowed_for_heap_and_samplers(binding, slot, r, ReplayMode::Diff, layout, true, true).err()?;
        Some(format!("{}: set 0 binding {binding} is read at {slot:?}", e.key()))
    });
    slot.or_else(|| {
        let e = check_user_data_for_mode(m.role, r, &assumed_sample(m.role, r), ReplayMode::Diff).err()?;
        Some(format!("{}: user data {:?}", e.key(), r.user_data.iter().map(|u| u.root).collect::<Vec<_>>()))
    })
}

/// [`StaticNeeds`] of each pipeline by tuple; `translate` is one batch translation over the assumed candidates.
pub fn static_needs(
    pipelines: &[SessionPipeline],
    shaders: &ShaderCatalog,
    translate: impl FnOnce(&[Stage1Candidate]) -> Translated,
) -> BTreeMap<String, StaticNeeds> {
    let mut out: BTreeMap<String, StaticNeeds> = BTreeMap::new();
    let mut candidates = Vec::new();
    for p in pipelines {
        let missing = p.stages.iter().find(|&&(_, h)| shaders.get(h).is_none());
        let blocker = match (missing, assumed_candidate(p)) {
            (Some(&(_, h)), _) => Some(format!("shader {h:016x} is not in the shader catalog")),
            (None, None) => Some(ExclusionReason::UnsupportedStageCombo.key()),
            (None, Some(c)) => {
                candidates.push(c);
                None
            }
        };
        out.insert(p.tuple.clone(), StaticNeeds { blocker, ..Default::default() });
    }
    let translated = translate(&candidates);
    for c in &candidates {
        let needs = out.get_mut(tuple_of_case(&c.case_id)).expect("a candidate comes from a pipeline");
        for target in REQUIRED_TARGETS {
            match translated.get(&(c.case_id.clone(), target)) {
                Some(TranslationOutcome::Ok(set)) => {
                    for m in &set.stages {
                        let heap = &m.requirements.diff_heap_compat;
                        needs.needs_heap_probe |= m.requirements.dynamic_heap_unsafe && (!heap.diff_only_allowed || heap.null_clamped_heap_reads > 0);
                        needs.needs_sampler_heap |= m.requirements.sampler_heap_dynamic || m.requirements.uses_dynamic_sampler_heap;
                        if needs.blocker.is_none() {
                            needs.blocker = stage_blocker(m, c.heap_layout);
                        }
                    }
                }
                Some(TranslationOutcome::Unsupported(e) | TranslationOutcome::HardFailure(e)) => {
                    needs.blocker.get_or_insert_with(|| format!("translation: {e}"));
                }
                None => {
                    needs.blocker.get_or_insert_with(|| format!("no translation for {target}"));
                }
            }
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum Verdict {
    /// `samples` samples pass every admission check.
    Replayable { samples: usize },
    /// A capture holds it, but no sample is admitted.
    Recorded { reason: String, blocking_bindings: Vec<String> },
    /// The harness refuses the shader itself, recorded or not.
    HarnessRefuses { reason: String },
    NotRecorded,
}

impl Verdict {
    fn group(&self) -> String {
        match self {
            Self::Replayable { .. } => "replayable".to_owned(),
            Self::Recorded { reason, .. } => format!("recorded, not replayable: {reason}"),
            Self::HarnessRefuses { reason } => format!("harness refuses the shader: {reason}"),
            Self::NotRecorded => "not recorded in these captures".to_owned(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CoverageRow {
    pub tuple: String,
    pub names: String,
    pub gpu_ms: f64,
    pub needs: StaticNeeds,
    #[serde(flatten)]
    pub verdict: Verdict,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SessionCoverage {
    pub rows: Vec<CoverageRow>,
    pub not_pipelines: usize,
    /// Tuples the captures hold that the session never timed.
    pub outside_session: usize,
}

fn verdict_of(evidence: Option<&TupleEvidence>, needs: &StaticNeeds) -> Verdict {
    if let Some(e) = evidence.filter(|e| e.admitted > 0) {
        return Verdict::Replayable { samples: e.admitted };
    }
    // Translation refusals of the assumed sample are weaker evidence than a real sample's own reason.
    if let Some(e) = evidence
        && let Some(reason) = e.main_reason()
    {
        let mut top: Vec<(&String, &usize)> = e.blocking_bindings.iter().collect();
        top.sort_by_key(|&(k, n)| (std::cmp::Reverse(*n), k));
        let blocking_bindings = top.into_iter().take(MAX_DETAILS).map(|(k, n)| format!("{k} x{n}")).collect();
        return Verdict::Recorded { reason: reason.to_owned(), blocking_bindings };
    }
    match &needs.blocker {
        Some(reason) => Verdict::HarnessRefuses { reason: reason.clone() },
        None => Verdict::NotRecorded,
    }
}

pub fn session_coverage(
    session: &SessionPipelines,
    evidence: &Evidence,
    needs: &BTreeMap<String, StaticNeeds>,
    name_of: impl Fn(u64) -> Option<String>,
) -> SessionCoverage {
    let rows: Vec<CoverageRow> = session
        .pipelines
        .iter()
        .map(|p| {
            let needs = needs.get(&p.tuple).cloned().unwrap_or_default();
            let names: Vec<String> = p.stages.iter().map(|&(_, h)| name_of(h).unwrap_or_else(|| "?".to_owned())).collect();
            CoverageRow { tuple: p.tuple.clone(), names: names.join(" + "), gpu_ms: p.gpu_ms, verdict: verdict_of(evidence.get(&p.tuple), &needs), needs }
        })
        .collect();
    let timed: BTreeSet<&str> = rows.iter().map(|r| r.tuple.as_str()).collect();
    let outside_session = evidence.keys().filter(|t| !timed.contains(t.as_str())).count();
    SessionCoverage { rows, not_pipelines: session.not_pipelines.len(), outside_session }
}

impl SessionCoverage {
    /// Counts per verdict and reason, most pipelines first, then every row `list` keeps.
    pub fn format_report(&self, list: impl Fn(&CoverageRow) -> bool) -> String {
        let mut out = String::new();
        let total = self.rows.len();
        let total_ms: f64 = self.rows.iter().map(|r| r.gpu_ms).sum();
        let mut groups: BTreeMap<String, (usize, f64)> = BTreeMap::new();
        for r in &self.rows {
            let g = groups.entry(r.verdict.group()).or_default();
            g.0 += 1;
            g.1 += r.gpu_ms;
        }
        let _ = writeln!(out, "=== session coverage: {total} pipelines ({} timed names are no pipeline) ===", self.not_pipelines);
        let mut ranked: Vec<_> = groups.into_iter().collect();
        ranked.sort_by(|a, b| b.1.0.cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
        for (group, (n, ms)) in ranked {
            let _ = writeln!(out, "{n:>6} / {total}  {:>5.1}% GPU time  {group}", 100.0 * ms / total_ms.max(f64::MIN_POSITIVE));
        }
        let probes = self.rows.iter().filter(|r| r.needs.needs_heap_probe).count();
        let samplers = self.rows.iter().filter(|r| r.needs.needs_sampler_heap).count();
        let _ = writeln!(out, "need the heap-slot probe: {probes}; read SamplerDescriptorHeap: {samplers}; recorded tuples outside the session: {}", self.outside_session);
        for r in self.rows.iter().filter(|r| list(r)) {
            let _ = write!(out, "{:>10.3} ms  {}  [{}]  {}", r.gpu_ms, r.tuple, r.names, r.verdict.group());
            match &r.verdict {
                Verdict::Replayable { samples } => {
                    let _ = write!(out, " ({samples} sample(s))");
                }
                Verdict::Recorded { blocking_bindings, .. } if !blocking_bindings.is_empty() => {
                    let _ = write!(out, " ({})", blocking_bindings.join("; "));
                }
                _ => {}
            }
            let _ = writeln!(out, "{}", if r.needs.needs_heap_probe { "  +probe" } else { "" });
        }
        out
    }
}

#[cfg(test)]
#[path = "session_coverage_tests.rs"]
mod tests;
