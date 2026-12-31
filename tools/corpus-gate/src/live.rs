use crate::ledger::{check_no_duplicate_json_keys, v2_pinned_refusal};
use crate::parity::{
    Counts6, GateId, GateReport, GateStatus, Issue, LIVE_SCHEMA_VERSION, LiveEntry, LiveSet,
    LiveTag, Observation, Outcome, PARITY_WAVES, Severity, live_key, stage_name,
};
use vesuvite_shader::{CompilerProvenance, HwStage};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const EXPECTED_LIVE_TOTAL: usize = 36;
pub const EXPECTED_LIVE_PS: usize = 9;
pub const PINNED_LIVE_NON_F13_RT_HASH: u64 = 0x07c9_3bfb_77fe_cebb;

fn validate_live_set(live: &LiveSet, enforce_production_counts: bool) -> Result<(), String> {
    if live.schema != LIVE_SCHEMA_VERSION {
        return Err(format!(
            "unexpected live-set schema {:?}, expected {:?}",
            live.schema, LIVE_SCHEMA_VERSION
        ));
    }
    if enforce_production_counts {
        if live.expected_total != EXPECTED_LIVE_TOTAL {
            return Err(format!(
                "live-set expected_total={} != required {}",
                live.expected_total, EXPECTED_LIVE_TOTAL
            ));
        }
        if live.expected_live_ps != EXPECTED_LIVE_PS {
            return Err(format!(
                "live-set expected_live_ps={} != required {}",
                live.expected_live_ps, EXPECTED_LIVE_PS
            ));
        }
    }
    if live.entries.len() != live.expected_total {
        return Err(format!(
            "live-set entries.len()={} != expected_total={}",
            live.entries.len(),
            live.expected_total
        ));
    }
    let mut seen = BTreeSet::new();
    let mut live_ps_count = 0usize;
    for entry in &live.entries {
        if !seen.insert(entry.title_be) {
            return Err(format!("duplicate live-set hash {:016x}", entry.title_be));
        }
        if entry.tag == LiveTag::LivePsHeapDims {
            if entry.stage != HwStage::Ps {
                return Err(format!(
                    "live_ps_heap_dims entry {:016x} has stage {}, expected Ps",
                    entry.title_be,
                    stage_name(entry.stage)
                ));
            }
            if entry.expected_non_f13_refusal.is_some() {
                return Err(format!(
                    "live_ps_heap_dims entry {:016x} cannot carry expected_non_f13_refusal",
                    entry.title_be
                ));
            }
            live_ps_count += 1;
        }
        if let Some(ref exp) = entry.expected_non_f13_refusal {
            if (entry.title_be, entry.stage) != (PINNED_LIVE_NON_F13_RT_HASH, HwStage::Cs) {
                return Err(format!(
                    "live-set entry {:016x} ({}) cannot carry expected_non_f13_refusal (only {:016x} Cs is pinned)",
                    entry.title_be,
                    stage_name(entry.stage),
                    PINNED_LIVE_NON_F13_RT_HASH
                ));
            }
            if exp.variant != "Unsupported" || exp.reason.trim().is_empty() {
                return Err(format!(
                    "live-set entry {:016x} has invalid expected_non_f13_refusal",
                    entry.title_be
                ));
            }
            let lower = exp.reason.to_ascii_lowercase();
            if lower.contains("heap") || lower.contains("untyped") || lower.contains("dim") {
                return Err(format!(
                    "live-set entry {:016x} cannot pin an F13 heap-dims refusal reason: {}",
                    entry.title_be, exp.reason
                ));
            }
        }
    }
    if live_ps_count != live.expected_live_ps {
        return Err(format!(
            "live-set live_ps_heap_dims count {} != expected_live_ps {}",
            live_ps_count, live.expected_live_ps
        ));
    }
    Ok(())
}

pub fn load_live_set_str(input: &str) -> Result<LiveSet, String> {
    check_no_duplicate_json_keys(input)?;
    let live: LiveSet =
        serde_json::from_str(input).map_err(|e| format!("failed to parse live-set JSON: {e}"))?;
    validate_live_set(&live, true)?;
    Ok(live)
}

pub fn load_live_set_unchecked_str(input: &str) -> Result<LiveSet, String> {
    check_no_duplicate_json_keys(input)?;
    let live: LiveSet =
        serde_json::from_str(input).map_err(|e| format!("failed to parse live-set JSON: {e}"))?;
    validate_live_set(&live, false)?;
    Ok(live)
}

pub fn load_live_set(path: &Path) -> Result<LiveSet, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read live-set {}: {e}", path.display()))?;
    load_live_set_str(&text).map_err(|e| format!("invalid live-set {}: {e}", path.display()))
}

fn live_issue(
    code: &str,
    key: Option<String>,
    title_be: Option<u64>,
    digest_le: Option<u64>,
    wave: Option<u32>,
    stage: Option<HwStage>,
    message: String,
) -> Issue {
    Issue {
        gate: GateId::G4Live,
        sub_gate: None,
        code: code.to_string(),
        severity: Severity::Error,
        key,
        title_be,
        digest_le,
        wave,
        stage,
        message,
    }
}

fn pinned_non_f13_refusal(entry: &LiveEntry) -> Option<(&'static str, &'static str, usize)> {
    entry.expected_non_f13_refusal.as_ref()?;
    v2_pinned_refusal(entry.title_be)
}

pub fn verify_live(
    _compiler: CompilerProvenance,
    live_set: &LiveSet,
    observations: &[Observation],
    corpus_stages: &BTreeMap<u64, HwStage>,
) -> (GateReport, Vec<Issue>) {
    let mut issues = Vec::new();
    let mut unique_entries: Vec<&LiveEntry> = Vec::with_capacity(live_set.entries.len());
    let mut live_hashes = BTreeSet::new();

    for entry in &live_set.entries {
        if !live_hashes.insert(entry.title_be) {
            issues.push(live_issue(
                "duplicate_live_entry",
                None,
                Some(entry.title_be),
                None,
                None,
                Some(entry.stage),
                format!("duplicate live-set entry for hash {:016x}", entry.title_be),
            ));
            continue;
        }
        unique_entries.push(entry);
    }

    let mut obs_map: BTreeMap<(u64, u32), &Observation> = BTreeMap::new();
    for obs in observations {
        if !live_hashes.contains(&obs.key.id.title_be) {
            continue;
        }
        let k = (obs.key.id.title_be, obs.key.wave);
        if obs_map.insert(k, obs).is_some() {
            issues.push(live_issue(
                "duplicate_observation",
                Some(live_key(obs.key.id.title_be, obs.key.wave)),
                Some(obs.key.id.title_be),
                Some(obs.key.id.digest_le),
                Some(obs.key.wave),
                obs.stage,
                format!(
                    "duplicate live observation for ({:016x}, w{})",
                    obs.key.id.title_be, obs.key.wave
                ),
            ));
        }
    }

    let mut counts = Counts6::default();
    let mut known_refused = 0u64;
    let mut skipped_keys = Vec::new();
    let mut live_expected = 0u64;
    let mut live_compared = 0u64;
    let mut corpus_expected = 0u64;
    let mut corpus_compared = 0u64;

    for entry in unique_entries {
        let is_live_ps = entry.tag == LiveTag::LivePsHeapDims;
        let allowed_non_f13 =
            (entry.title_be, entry.stage) == (PINNED_LIVE_NON_F13_RT_HASH, HwStage::Cs);
        if entry.expected_non_f13_refusal.is_some() && !allowed_non_f13 {
            issues.push(live_issue(
                "unpinned_non_f13_refusal",
                None,
                Some(entry.title_be),
                None,
                None,
                Some(entry.stage),
                format!(
                    "live witness {:016x} ({}) cannot carry expected_non_f13_refusal (only {:016x} Cs is pinned)",
                    entry.title_be,
                    stage_name(entry.stage),
                    PINNED_LIVE_NON_F13_RT_HASH
                ),
            ));
        }
        let corpus_stage = corpus_stages.get(&entry.title_be).copied();
        if let Some(st) = corpus_stage
            && st != entry.stage
        {
            issues.push(live_issue(
                "stage_mismatch",
                None,
                Some(entry.title_be),
                None,
                None,
                Some(st),
                format!(
                    "live witness {:016x} has corpus stage {}, expected {}",
                    entry.title_be,
                    stage_name(st),
                    stage_name(entry.stage)
                ),
            ));
        }

        for wave in PARITY_WAVES {
            counts.expected += 1;
            if is_live_ps {
                live_expected += 1;
            } else {
                corpus_expected += 1;
            }
            let key_str = live_key(entry.title_be, wave);

            if corpus_stage.is_none() {
                issues.push(live_issue(
                    "missing_live_hash",
                    Some(key_str.clone()),
                    Some(entry.title_be),
                    None,
                    Some(wave),
                    Some(entry.stage),
                    format!("live witness {:016x} (w{wave}) missing from corpus", entry.title_be),
                ));
            }

            let Some(&obs) = obs_map.get(&(entry.title_be, wave)) else {
                counts.skipped += 1;
                skipped_keys.push(key_str.clone());
                if corpus_stage.is_some() {
                    issues.push(live_issue(
                        "missing_live_wave",
                        Some(key_str),
                        Some(entry.title_be),
                        None,
                        Some(wave),
                        Some(entry.stage),
                        format!("live witness {:016x} missing w{wave} observation", entry.title_be),
                    ));
                }
                continue;
            };

            counts.executed += 1;
            let digest_le = Some(obs.key.id.digest_le);
            if let Some(st) = obs.stage
                && st != entry.stage
            {
                issues.push(live_issue(
                    "stage_mismatch",
                    Some(key_str.clone()),
                    Some(entry.title_be),
                    digest_le,
                    Some(wave),
                    Some(st),
                    format!(
                        "live witness {:016x} w{wave} observation stage {}, expected {}",
                        entry.title_be,
                        stage_name(st),
                        stage_name(entry.stage)
                    ),
                ));
            }

            match &obs.outcome {
                Outcome::Refused(info) => {
                    counts.refused += 1;
                    let pinned_exp = pinned_non_f13_refusal(entry).filter(|_| allowed_non_f13);
                    if let Some((variant, reason, offset)) = pinned_exp
                        && info.variant == variant
                        && info.reason == reason
                        && info.offset == offset
                    {
                        known_refused += 1;
                    } else if let Some((variant, reason, offset)) = pinned_exp {
                        issues.push(live_issue(
                            "live_refusal_mismatch",
                            Some(key_str),
                            Some(entry.title_be),
                            digest_le,
                            Some(wave),
                            obs.stage.or(Some(entry.stage)),
                            format!(
                                "F13 witness {:016x} w{wave} refusal {} ({}) @{} != pinned {} ({}) @{}",
                                entry.title_be,
                                info.variant,
                                info.reason,
                                info.offset,
                                variant,
                                reason,
                                offset
                            ),
                        ));
                    } else {
                        issues.push(live_issue(
                            "live_refused",
                            Some(key_str),
                            Some(entry.title_be),
                            digest_le,
                            Some(wave),
                            obs.stage.or(Some(entry.stage)),
                            format!(
                                "F13 live witness {:016x} w{wave} refused: {} ({}) at offset {}",
                                entry.title_be, info.variant, info.reason, info.offset
                            ),
                        ));
                    }
                }
                Outcome::Faulted(info) => {
                    counts.faulted += 1;
                    issues.push(live_issue(
                        "live_faulted",
                        Some(key_str),
                        Some(entry.title_be),
                        digest_le,
                        Some(wave),
                        obs.stage.or(Some(entry.stage)),
                        format!(
                            "F13 live witness {:016x} w{wave} faulted ({:?}): {}",
                            entry.title_be, info.kind, info.message
                        ),
                    ));
                }
                Outcome::Emitted(facts) => {
                    counts.compared += 1;
                    if entry.expected_non_f13_refusal.is_some() {
                        issues.push(live_issue(
                            "stale_live_refusal_success",
                            Some(key_str.clone()),
                            Some(entry.title_be),
                            digest_le,
                            Some(wave),
                            Some(facts.stage),
                            format!(
                                "F13 witness {:016x} w{wave} now emits SPIR-V; remove stale expected_non_f13_refusal",
                                entry.title_be
                            ),
                        ));
                    }
                    if is_live_ps {
                        live_compared += 1;
                    } else {
                        corpus_compared += 1;
                    }
                    if facts.stage != entry.stage {
                        issues.push(live_issue(
                            "stage_mismatch",
                            Some(key_str.clone()),
                            Some(entry.title_be),
                            digest_le,
                            Some(wave),
                            Some(facts.stage),
                            format!(
                                "F13 live witness {:016x} w{wave} emitted stage {}, expected {}",
                                entry.title_be,
                                stage_name(facts.stage),
                                stage_name(entry.stage)
                            ),
                        ));
                    }
                    if facts.word_count < 5 {
                        issues.push(live_issue(
                            "invalid_live_module",
                            Some(key_str.clone()),
                            Some(entry.title_be),
                            digest_le,
                            Some(wave),
                            Some(facts.stage),
                            format!(
                                "F13 live witness {:016x} w{wave} emitted invalid SPIR-V ({} words)",
                                entry.title_be, facts.word_count
                            ),
                        ));
                    }
                    if is_live_ps {
                        // Where a view starts stands in the slot word of its record, so there is no list of shifts to ask for.
                        if facts.push_plan.as_ref().is_none_or(|plan| plan.roots.is_empty() || (plan.words.is_empty() && plan.persistent.is_none())) {
                            issues.push(live_issue(
                                "missing_push_plan",
                                Some(key_str.clone()),
                                Some(entry.title_be),
                                digest_le,
                                Some(wave),
                                Some(facts.stage),
                                format!("live PS witness {:016x} w{wave} has no push plan, or one that names no view", entry.title_be),
                            ));
                        }
                        if facts.view_map.record_size_queries == 0 {
                            issues.push(live_issue(
                                "missing_heap_dims_query",
                                Some(key_str),
                                Some(entry.title_be),
                                digest_le,
                                Some(wave),
                                Some(facts.stage),
                                format!(
                                    "live PS witness {:016x} w{wave} asks none of its own images for size, levels or samples",
                                    entry.title_be
                                ),
                            ));
                        }
                    }
                }
            }
        }
    }

    let violations = issues.iter().filter(|i| i.severity == Severity::Error).count() as u64;
    let status = if counts.balanced()
        && violations == 0
        && counts.faulted == 0
        && counts.refused == known_refused
        && counts.skipped == 0
    {
        GateStatus::Pass
    } else {
        GateStatus::Fail
    };

    let mut metrics = BTreeMap::new();
    metrics.insert("live_expected".into(), serde_json::json!(live_expected));
    metrics.insert("live_compared".into(), serde_json::json!(live_compared));
    metrics.insert("corpus_expected".into(), serde_json::json!(corpus_expected));
    metrics.insert("corpus_compared".into(), serde_json::json!(corpus_compared));
    metrics.insert("known_non_f13_refusals".into(), serde_json::json!(known_refused));

    let report = GateReport {
        gate: GateId::G4Live,
        status,
        counts,
        violations,
        known_refused,
        known_exclusions: Vec::new(),
        skipped_keys,
        sub_gates: Vec::new(),
        metrics,
    };
    (report, issues)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::asks_extents;
    use vesuvite_shader::emit_spirv::types::{SET_BINDLESS, op};
    use crate::parity::{
        AccessKind, FaultInfo, FaultKind, ModuleFacts, ModuleKey, RefusalInfo, ShaderId, ViewMap,
    };
    use crate::scan::Counts;
    use vesuvite_gpu_abi::push_plan::{RootKind, Side, StagePlan, Wanted, What, place_roots};
    use crate::spirv::{MAGIC, MAX_VERSION};
    use vesuvite_shader::emit_spirv::types::{
        BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, cap, dec, dim, exec_mode,
        exec_model, img_fmt, storage,
    };
    use vesuvite_shader::emit_spirv::{FormBase, LocalWaves, SpirvForm};

    fn real_live_v1_path() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("baselines/live-v1.json")
    }

    fn plan(wanted: Vec<Wanted>) -> StagePlan {
        let roots = if wanted.is_empty() { Vec::new() } else { place_roots([(1, RootKind::Table)]).expect("roots") };
        StagePlan::seal(Side::Pixel, roots, wanted, None, 0).expect("a plan")
    }

    fn reads_native_heap_dims(view_map: &ViewMap) -> bool {
        view_map.uses.iter().any(asks_extents)
    }

    fn make_facts(stage: HwStage, word_count: u32) -> Box<ModuleFacts> {
        Box::new(ModuleFacts {
            compiler: vesuvite_shader::CompilerProvenance::V2,
            stage,
            word_count,
            dead_latches: 0,
            counts: Counts::default(),
            form: SpirvForm {
                base: FormBase::Plain,
                local: LocalWaves::Off,
                lane_pairs: false,
                wave_wide: false,
                console_branches: false,
                stall_guard_off: false,
            },
            workgroup_size: (stage == HwStage::Cs).then_some([64, 1, 1]),
            required_subgroup_size: None,
            mesh_info: None,
            static_sampler_count: 0,
            half_views: Vec::new(),
            push_plan: (stage == HwStage::Ps).then(|| plan(vec![Wanted { slot: 1, entry: 0, what: What::Slot }])),
            view_map: ViewMap::default(),
            distinct_table_cross_type_pairs: 0,
        })
    }

    fn build_passing_fixture(live: &LiveSet) -> (Vec<Observation>, BTreeMap<u64, HwStage>) {
        let mut corpus_stages = BTreeMap::new();
        let mut observations = Vec::new();
        for entry in &live.entries {
            corpus_stages.insert(entry.title_be, entry.stage);
            let mut facts = make_facts(entry.stage, 128);
            if entry.tag == LiveTag::LivePsHeapDims {
                facts.view_map.uses.push(heap_query_use(op::IMAGE_QUERY_SIZE_LOD));
                facts.view_map.record_size_queries = 1;
            }
            for wave in PARITY_WAVES {
                let outcome = match &entry.expected_non_f13_refusal {
                    Some(_) => {
                        let (variant, reason, offset) = v2_pinned_refusal(entry.title_be)
                            .expect("expected_non_f13_refusal entry must carry a V2 pin");
                        Outcome::Refused(crate::parity::RefusalInfo {
                            variant: variant.into(),
                            reason: reason.into(),
                            offset,
                            profile_id: format!("linux-w{wave}-v2"),
                        })
                    }
                    None => Outcome::Emitted(facts.clone()),
                };
                observations.push(Observation {
                    key: ModuleKey {
                        id: ShaderId { title_be: entry.title_be, digest_le: entry.title_be ^ 7 },
                        wave,
                    },
                    stage: Some(entry.stage),
                    outcome,
                    descriptor_issues: Vec::new(),
                    feature_issues: Vec::new(),
                });
            }
        }
        (observations, corpus_stages)
    }

    #[test]
    fn load_real_live_v1_baseline_and_all_72_pass() {
        let live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        assert_eq!(live.schema, LIVE_SCHEMA_VERSION);
        assert_eq!(live.entries.len(), 36);
        let live_ps: Vec<&LiveEntry> =
            live.entries.iter().filter(|e| e.tag == LiveTag::LivePsHeapDims).collect();
        assert_eq!(live_ps.len(), 9);
        let cs_entries: Vec<&LiveEntry> =
            live.entries.iter().filter(|e| e.stage == HwStage::Cs).collect();
        assert_eq!(cs_entries.len(), 1);
        assert_eq!(cs_entries[0].title_be, 0x07c9_3bfb_77fe_cebb);
        assert!(live.entries.windows(2).all(|w| w[0].title_be < w[1].title_be));

        let (observations, corpus_stages) = build_passing_fixture(&live);
        let (report, issues) = verify_live(CompilerProvenance::V2, &live, &observations, &corpus_stages);
        assert!(issues.is_empty(), "unexpected issues: {issues:?}");
        assert_eq!(report.status, GateStatus::Pass);
        assert!(report.counts.balanced());
        assert_eq!(report.counts.expected, 72);
        assert_eq!(report.counts.compared, 70);
        assert_eq!(report.counts.refused, 2);
        assert_eq!(report.known_refused, 2);
        assert_eq!(report.counts.faulted, 0);
        assert_eq!(report.counts.skipped, 0);
        assert_eq!(report.metrics["live_expected"], 18);
        assert_eq!(report.metrics["live_compared"], 18);
        assert_eq!(report.metrics["corpus_expected"], 54);
        assert_eq!(report.metrics["corpus_compared"], 52);
        assert_eq!(report.metrics["known_non_f13_refusals"], 2);
    }

    #[test]
    fn non_f13_pinned_refusal_drift_and_stale_success_fail_closed() {
        let live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let (mut obs_drift, stages) = build_passing_fixture(&live);
        for o in &mut obs_drift {
            if o.key.id.title_be == 0x07c9_3bfb_77fe_cebb && o.key.wave == 32 {
                o.outcome = Outcome::Refused(crate::parity::RefusalInfo {
                    variant: "Unsupported".into(),
                    reason: "HEAP_DIMS_UNTYPED".into(),
                    offset: 12,
                    profile_id: "linux-w32-v2".into(),
                });
            }
        }
        let (rep_drift, iss_drift) = verify_live(CompilerProvenance::V2, &live, &obs_drift, &stages);
        assert_eq!(rep_drift.status, GateStatus::Fail);
        assert!(iss_drift.iter().any(|i| i.code == "live_refusal_mismatch"));

        let (mut obs_stale, stages2) = build_passing_fixture(&live);
        for o in &mut obs_stale {
            if o.key.id.title_be == 0x07c9_3bfb_77fe_cebb && o.key.wave == 32 {
                o.outcome = Outcome::Emitted(make_facts(HwStage::Cs, 128));
            }
        }
        let (rep_stale, iss_stale) = verify_live(CompilerProvenance::V2, &live, &obs_stale, &stages2);
        assert_eq!(rep_stale.status, GateStatus::Fail);
        assert!(iss_stale.iter().any(|i| i.code == "stale_live_refusal_success"));
    }

    #[test]
    fn missing_one_hash_fails() {
        let live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let (mut observations, mut corpus_stages) = build_passing_fixture(&live);
        let dropped = live.entries[0].title_be;
        corpus_stages.remove(&dropped);
        observations.retain(|o| o.key.id.title_be != dropped);
        let (report, issues) = verify_live(CompilerProvenance::V2, &live, &observations, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(report.counts.balanced());
        assert_eq!(report.counts.skipped, 2);
        assert!(issues.iter().any(|i| i.code == "missing_live_hash"));
    }

    #[test]
    fn wrong_stage_fails() {
        let live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let (observations, mut corpus_stages) = build_passing_fixture(&live);
        let target = live.entries[0].title_be;
        corpus_stages.insert(target, HwStage::Vs);
        let (report, issues) = verify_live(CompilerProvenance::V2, &live, &observations, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "stage_mismatch"));
    }

    #[test]
    fn duplicate_hash_and_duplicate_json_key_fail() {
        let mut live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let dup_entry = live.entries[0].clone();
        live.entries[1] = dup_entry;
        let dup_json = serde_json::to_string(&live).expect("serialize");
        let err = load_live_set_str(&dup_json).unwrap_err();
        assert!(err.contains("duplicate live-set hash"), "{err}");

        let (observations, corpus_stages) = build_passing_fixture(&live);
        let (report, issues) = verify_live(CompilerProvenance::V2, &live, &observations, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "duplicate_live_entry"));

        let raw = std::fs::read_to_string(real_live_v1_path()).expect("read");
        let dup_key_json =
            raw.replacen("\"expected_total\": 36", "\"expected_total\": 36, \"expected_total\": 36", 1);
        assert!(load_live_set_str(&dup_key_json).is_err());
    }

    #[test]
    fn absent_wave_fails() {
        let live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let (mut observations, corpus_stages) = build_passing_fixture(&live);
        let target = live.entries[0].title_be;
        observations.retain(|o| !(o.key.id.title_be == target && o.key.wave == 64));
        let (report, issues) = verify_live(CompilerProvenance::V2, &live, &observations, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(report.counts.balanced());
        assert_eq!(report.counts.skipped, 1);
        assert!(issues.iter().any(|i| i.code == "missing_live_wave"));
    }

    #[test]
    fn injected_refusal_fails() {
        let live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let (mut observations, corpus_stages) = build_passing_fixture(&live);
        observations[0].outcome = Outcome::Refused(RefusalInfo {
            profile_id: "linux-w32-v1".into(),
            variant: "Unsupported".into(),
            reason: "heap_dims_untyped".into(),
            offset: 24,
        });
        let (report, issues) = verify_live(CompilerProvenance::V2, &live, &observations, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert_eq!(report.counts.refused, 3);
        assert_eq!(report.known_refused, 2);
        assert!(issues.iter().any(|i| i.code == "live_refused"));
    }

    #[test]
    fn invalid_module_fails() {
        let live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let (mut observations, corpus_stages) = build_passing_fixture(&live);
        observations[0].outcome = Outcome::Faulted(FaultInfo {
            profile_id: "linux-w32-v1".into(),
            kind: FaultKind::SpirvValidateInproc,
            message: "spirv-val failed".into(),
            offset: None,
        });
        if let Outcome::Emitted(ref mut facts) = observations[1].outcome {
            facts.word_count = 0;
        }
        let (report, issues) = verify_live(CompilerProvenance::V2, &live, &observations, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert_eq!(report.counts.faulted, 1);
        assert!(issues.iter().any(|i| i.code == "live_faulted"));
        assert!(issues.iter().any(|i| i.code == "invalid_live_module"));
    }

    #[test]
    fn missing_push_plan_or_heap_dims_query_on_live_ps_fails() {
        let live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let (mut observations, corpus_stages) = build_passing_fixture(&live);
        let live_ps_hash = live
            .entries
            .iter()
            .find(|e| e.tag == LiveTag::LivePsHeapDims)
            .expect("live ps")
            .title_be;
        let w32 = observations
            .iter_mut()
            .find(|o| o.key.id.title_be == live_ps_hash && o.key.wave == 32)
            .expect("w32");
        if let Outcome::Emitted(ref mut facts) = w32.outcome {
            facts.push_plan = None;
        }
        let w64 = observations
            .iter_mut()
            .find(|o| o.key.id.title_be == live_ps_hash && o.key.wave == 64)
            .expect("w64");
        if let Outcome::Emitted(ref mut facts) = w64.outcome {
            facts.view_map.record_size_queries = 0;
        }
        let (report, issues) = verify_live(CompilerProvenance::V2, &live, &observations, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "missing_push_plan"));
        assert!(issues.iter().any(|i| i.code == "missing_heap_dims_query"));
    }

    #[test]
    fn expected_non_f13_refusal_rejected_on_unpinned_hash_or_stage() {
        let mut live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let other = live
            .entries
            .iter_mut()
            .find(|e| e.title_be != PINNED_LIVE_NON_F13_RT_HASH && e.tag == LiveTag::CorpusHeapDimsUntyped)
            .expect("other corpus entry");
        other.expected_non_f13_refusal = Some(crate::parity::ExpectedNonF13Refusal {
            variant: "Unsupported".into(),
            reason: "a descriptor word read as data".into(),
            offset: 128,
        });
        let tampered_json = serde_json::to_string(&live).expect("serialize");
        let err = load_live_set_str(&tampered_json)
            .expect_err("expected_non_f13_refusal on unpinned hash must be rejected");
        assert!(err.contains("cannot carry expected_non_f13_refusal"), "{err}");
        assert!(load_live_set_unchecked_str(&tampered_json).is_err());

        let mut wrong_stage = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let rt_entry = wrong_stage
            .entries
            .iter_mut()
            .find(|e| e.title_be == PINNED_LIVE_NON_F13_RT_HASH)
            .expect("pinned rt entry");
        rt_entry.stage = HwStage::Ps;
        let wrong_stage_json = serde_json::to_string(&wrong_stage).expect("serialize");
        let stage_err = load_live_set_str(&wrong_stage_json)
            .expect_err("expected_non_f13_refusal on non-Cs stage must be rejected");
        assert!(stage_err.contains("cannot carry expected_non_f13_refusal"), "{stage_err}");
    }

    #[test]
    fn real_f13_witness_emits_with_native_heap_dims_and_a_push_plan() {
        const WITNESS_HASH: u64 = 0xabc6_a80d_46ed_c294;
        let path = crate::run::default_corpus();
        if !path.exists() {
            if std::env::var("BENCH_REQUIRE_CORPUS").ok().as_deref() == Some("1") {
                panic!("missing required shader corpus at {}", path.display());
            }
            return;
        }
        let data = std::fs::read(path).expect("read created-shaders.bin");
        assert!(data.starts_with(b"VICPSHD1"), "unexpected corpus header");
        let mut off = 8usize;
        let mut witness: Option<&[u8]> = None;
        while off + 4 <= data.len() {
            let len = u32::from_le_bytes(data[off..off + 4].try_into().expect("4 bytes")) as usize;
            off += 4;
            if off + len > data.len() {
                break;
            }
            let slice = &data[off..off + len];
            off += len;
            if let Ok(id) = ShaderId::from_container_bytes(slice)
                && id.title_be == WITNESS_HASH
            {
                witness = Some(slice);
                break;
            }
        }
        let rec = witness.expect("live F13 PS witness abc6a80d46edc294 must exist in corpus");

        let _guard = crate::run::PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let config: crate::parity::ParityBaselineConfig = serde_json::from_str(include_str!("../baselines/parity-v1.json")).expect("baseline");

        for wave in PARITY_WAVES {
            let host_wave = if wave == 32 {
                vesuvite_shader::v2::ir::Width::W32
            } else {
                vesuvite_shader::v2::ir::Width::W64
            };
            for heap_image_dims in [false, true] {
                let opts = vesuvite_shader::emit_spirv::SpirvOptions {
                    compiler: CompilerProvenance::V2,
                    host_wave: Some(host_wave),
                    heap_image_dims,
                    maximal_reconvergence: true,
                    quad_control: true,
                    ..crate::parity::base_options()
                };
                let sel = vesuvite_shader::translate_selected(rec, &opts).unwrap_or_else(|e| {
                    panic!("{WITNESS_HASH:016x} w{wave} failed with heap_image_dims={heap_image_dims}: {e:?}")
                });
                let sh = sel.translated.shader;
                assert_eq!(sh.stage, HwStage::Ps);
                assert!(sh.push_plan.as_ref().is_some_and(|plan| !plan.roots.is_empty()), "{WITNESS_HASH:016x} w{wave} missing push plan");
                let index = crate::spirv::ModuleIndex::build(&sh.spirv)
                    .unwrap_or_else(|e| panic!("{WITNESS_HASH:016x} w{wave} build index: {e:?}"));
                let view_map = crate::descriptor::reflect_view_map(&index, sh.stage).unwrap_or_else(|issues| {
                    panic!("{WITNESS_HASH:016x} w{wave} reflect emitted SPIR-V: {issues:?}")
                });
                assert!(
                    reads_native_heap_dims(&view_map),
                    "{WITNESS_HASH:016x} w{wave} missing native heap dims query"
                );
                let profile = config.profile_for_wave(wave).expect("profile");
                let inspected = crate::descriptor::inspect_module(&crate::parity::BorrowedModule {
                    key: ModuleKey { id: ShaderId { title_be: WITNESS_HASH, digest_le: 0 }, wave },
                    stage: sh.stage,
                    profile,
                    options: &opts,
                    shader: &sh,
                    index: &index,
                    is_replacement: false,
                });
                assert!(inspected.view_map.record_size_queries > 0, "{WITNESS_HASH:016x} w{wave} asks no image of its own");
                vesuvite_shader::emit_spirv::validate_spirv(&sh.spirv)
                    .unwrap_or_else(|e| panic!("{WITNESS_HASH:016x} w{wave} validate_spirv: {e:?}"));
            }
        }
    }

    fn spv_inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(1 + operands.len());
        out.push((((1 + operands.len()) as u32) << 16) | u32::from(opcode));
        out.extend_from_slice(operands);
        out
    }

    fn spv_encode_str(s: &str) -> Vec<u32> {
        let bytes = s.as_bytes();
        let mut words = vec![0u32; (bytes.len() + 1).div_ceil(4)];
        for (i, &b) in bytes.iter().enumerate() {
            words[i / 4] |= u32::from(b) << ((i % 4) * 8);
        }
        words
    }

    fn spv_module(bound: u32, insts: &[Vec<u32>]) -> Vec<u32> {
        let mut w = vec![MAGIC, MAX_VERSION, 0, bound, 0];
        for i in insts {
            w.extend_from_slice(i);
        }
        w
    }

    fn spv_compute_image_query_module(set: u32, binding: u32, query_opcode: u16) -> Vec<u32> {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(spv_encode_str("main"));
        spv_module(
            40,
            &[
                spv_inst(op::CAPABILITY, &[cap::SHADER]),
                spv_inst(op::MEMORY_MODEL, &[0, 1]),
                spv_inst(op::ENTRY_POINT, &ep),
                spv_inst(op::EXECUTION_MODE, &[10, exec_mode::LOCAL_SIZE, 1, 1, 1]),
                spv_inst(op::DECORATE, &[20, dec::DESCRIPTOR_SET, set]),
                spv_inst(op::DECORATE, &[20, dec::BINDING, binding]),
                spv_inst(op::TYPE_VOID, &[1]),
                spv_inst(op::TYPE_FUNCTION, &[2, 1]),
                spv_inst(op::TYPE_FLOAT, &[3, 32]),
                spv_inst(op::TYPE_INT, &[4, 32, 0]),
                spv_inst(op::TYPE_IMAGE, &[5, 3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                spv_inst(op::TYPE_POINTER, &[6, storage::UNIFORM_CONSTANT, 5]),
                spv_inst(op::CONSTANT, &[4, 8, 0]),
                spv_inst(op::VARIABLE, &[6, 20, storage::UNIFORM_CONSTANT]),
                spv_inst(op::FUNCTION, &[1, 10, 0, 2]),
                spv_inst(op::LABEL, &[11]),
                spv_inst(op::LOAD, &[5, 30, 20]),
                spv_inst(query_opcode, &[4, 31, 30, 8]),
                spv_inst(op::RETURN, &[]),
                spv_inst(op::FUNCTION_END, &[]),
            ],
        )
    }

    fn spv_compute_array_length_module() -> Vec<u32> {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(spv_encode_str("main"));
        spv_module(
            32,
            &[
                spv_inst(op::CAPABILITY, &[cap::SHADER]),
                spv_inst(op::MEMORY_MODEL, &[0, 1]),
                spv_inst(op::ENTRY_POINT, &ep),
                spv_inst(op::EXECUTION_MODE, &[10, exec_mode::LOCAL_SIZE, 1, 1, 1]),
                spv_inst(op::DECORATE, &[20, dec::DESCRIPTOR_SET, SET_BINDLESS]),
                spv_inst(op::DECORATE, &[20, dec::BINDING, BIND_STORAGE_BUFFER]),
                spv_inst(op::TYPE_VOID, &[1]),
                spv_inst(op::TYPE_FUNCTION, &[2, 1]),
                spv_inst(op::TYPE_INT, &[3, 32, 0]),
                spv_inst(op::TYPE_STRUCT, &[4, 3]),
                spv_inst(op::TYPE_POINTER, &[5, storage::STORAGE_BUFFER, 4]),
                spv_inst(op::VARIABLE, &[5, 20, storage::STORAGE_BUFFER]),
                spv_inst(op::FUNCTION, &[1, 10, 0, 2]),
                spv_inst(op::LABEL, &[11]),
                spv_inst(op::ARRAY_LENGTH, &[3, 30, 20, 0]),
                spv_inst(op::RETURN, &[]),
                spv_inst(op::FUNCTION_END, &[]),
            ],
        )
    }

    #[test]
    fn view_map_reads_native_heap_dims_requires_bindless_view_heap_size_query() {
        let bindless_view = spv_compute_image_query_module(
            SET_BINDLESS,
            BIND_SAMPLED_IMAGE,
            op::IMAGE_QUERY_SIZE_LOD,
        );
        let vm = crate::descriptor::reflect_view_map(
            &crate::spirv::ModuleIndex::build(&bindless_view).expect("index bindless view query"),
            HwStage::Cs,
        )
        .expect("bindless view-heap query reflects");
        assert_eq!(vm.uses.len(), 1);
        assert_eq!(vm.uses[0].access_kind, AccessKind::Query);
        assert_eq!(vm.uses[0].opcode, op::IMAGE_QUERY_SIZE_LOD);
        assert!(reads_native_heap_dims(&vm));

        let non_dims = crate::descriptor::reflect_view_map(
            &crate::spirv::ModuleIndex::build(&spv_compute_image_query_module(
                SET_BINDLESS,
                BIND_SAMPLED_IMAGE,
                op::IMAGE_QUERY_LOD,
            ))
            .expect("index non-dims query"),
            HwStage::Cs,
        )
        .expect("OpImageQueryLod reflects");
        assert_eq!(non_dims.uses.len(), 1);
        assert_eq!(non_dims.uses[0].access_kind, AccessKind::Query);
        assert!(!reads_native_heap_dims(&non_dims));

        for (set, binding) in [
            (SET_BINDLESS + 1, 0),
            (SET_BINDLESS, BIND_SAMPLER_HEAP),
            (SET_BINDLESS, BIND_STORAGE_BUFFER),
        ] {
            let result = crate::descriptor::reflect_view_map(
                &crate::spirv::ModuleIndex::build(&spv_compute_image_query_module(
                    set,
                    binding,
                    op::IMAGE_QUERY_SIZE_LOD,
                ))
                .expect("index non-heap query"),
                HwStage::Cs,
            );
            let view_map = match result {
                Ok(vm) => vm,
                Err(issues) => {
                    assert!(
                        issues.iter().any(|i| i.code == "descriptor_kind_mismatch"),
                        "set {set} binding {binding}: {issues:?}"
                    );
                    crate::parity::ViewMap::default()
                }
            };
            assert!(
                !reads_native_heap_dims(&view_map),
                "set {set} binding {binding}: non-heap query must not satisfy native heap dims"
            );
        }

        let array_len = crate::descriptor::reflect_view_map(
            &crate::spirv::ModuleIndex::build(&spv_compute_array_length_module()).expect("index array length"),
            HwStage::Cs,
        )
        .expect("storage-buffer array-length query reflects");
        assert_eq!(array_len.uses.len(), 1);
        assert_eq!(array_len.uses[0].access_kind, AccessKind::Query);
        assert_eq!(array_len.uses[0].opcode, op::ARRAY_LENGTH);
        assert!(!reads_native_heap_dims(&array_len));
    }

    fn heap_query_use(opcode: u16) -> crate::parity::DescriptorUse {
        crate::parity::DescriptorUse {
            inst_offset: 40,
            opcode,
            set: vesuvite_shader::emit_spirv::types::SET_BINDLESS,
            binding: 0,
            access_kind: AccessKind::Query,
            is_depth_compare: false,
            view: None,
            index_id: None,
            origin: crate::parity::OriginClass::DynamicOrUnknown,
        }
    }

    #[test]
    fn extents_are_asked_of_an_image_of_the_bindless_set_alone() {
        let asked = |u: crate::parity::DescriptorUse| asks_extents(&u);
        for opcode in [op::IMAGE_QUERY_SIZE_LOD, op::IMAGE_QUERY_SIZE, op::IMAGE_QUERY_LEVELS, op::IMAGE_QUERY_SAMPLES] {
            assert!(asked(heap_query_use(opcode)), "opcode {opcode}");
            assert!(!asked(crate::parity::DescriptorUse { set: SET_BINDLESS + 1, ..heap_query_use(opcode) }), "opcode {opcode}");
            assert!(!asked(crate::parity::DescriptorUse { binding: BIND_SAMPLER_HEAP, ..heap_query_use(opcode) }), "opcode {opcode}");
        }
        assert!(!asked(heap_query_use(op::IMAGE_QUERY_LOD)));
    }

    fn live_ps_facts<'a>(observations: &'a mut [Observation], live: &LiveSet, wave: u32) -> &'a mut ModuleFacts {
        let hash = live.entries.iter().find(|e| e.tag == LiveTag::LivePsHeapDims).expect("live ps").title_be;
        let obs = observations
            .iter_mut()
            .find(|o| o.key.id.title_be == hash && o.key.wave == wave)
            .expect("live ps obs");
        match obs.outcome {
            Outcome::Emitted(ref mut facts) => facts,
            _ => panic!("expected emitted"),
        }
    }

    #[test]
    fn v2_native_heap_queries_and_v2_rt_pin_pass() {
        let live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let (observations, corpus_stages) = build_passing_fixture(&live);
        let (report, issues) = verify_live(CompilerProvenance::V2, &live, &observations, &corpus_stages);
        assert!(issues.is_empty(), "unexpected issues: {issues:?}");
        assert_eq!(report.status, GateStatus::Pass);
        assert_eq!(report.known_refused, 2);
        assert_eq!(report.metrics["live_compared"], 18);
    }

    #[test]
    fn v2_live_ps_without_dims_query_fails_closed() {
        let live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let (mut observations, corpus_stages) = build_passing_fixture(&live);
        // A query of some image is there, but of none the program finds by a record.
        live_ps_facts(&mut observations, &live, 32).view_map.record_size_queries = 0;
        live_ps_facts(&mut observations, &live, 64).view_map = ViewMap::default();
        let (report, issues) = verify_live(CompilerProvenance::V2, &live, &observations, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert_eq!(issues.iter().filter(|i| i.code == "missing_heap_dims_query").count(), 2);
    }

    #[test]
    fn v2_live_ps_requires_a_push_plan() {
        let live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let (mut observations, corpus_stages) = build_passing_fixture(&live);
        live_ps_facts(&mut observations, &live, 32).push_plan = None;
        live_ps_facts(&mut observations, &live, 64).push_plan = Some(plan(Vec::new()));
        let (report, issues) = verify_live(CompilerProvenance::V2, &live, &observations, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert_eq!(issues.iter().filter(|i| i.code == "missing_push_plan").count(), 2, "none, and an empty one");
    }

    #[test]
    fn v2_rt_witness_with_v1_or_drifted_refusal_fails_closed() {
        let live = load_live_set(&real_live_v1_path()).expect("load live-v1.json");
        let v1_exp = live
            .entries
            .iter()
            .find(|e| e.title_be == PINNED_LIVE_NON_F13_RT_HASH)
            .and_then(|e| e.expected_non_f13_refusal.clone())
            .expect("legacy pin");
        let mutations: [Box<dyn Fn(&mut RefusalInfo)>; 3] = [
            Box::new(move |i| {
                i.variant = v1_exp.variant.clone();
                i.reason = v1_exp.reason.clone();
                i.offset = v1_exp.offset;
            }),
            Box::new(|i| i.reason = "program counter read as data".into()),
            Box::new(|i| i.offset = 0),
        ];
        for (n, mutate) in mutations.iter().enumerate() {
            let (mut observations, corpus_stages) = build_passing_fixture(&live);
            for o in &mut observations {
                if o.key.id.title_be == PINNED_LIVE_NON_F13_RT_HASH
                    && o.key.wave == 64
                    && let Outcome::Refused(ref mut info) = o.outcome
                {
                    mutate(info);
                }
            }
            let (report, issues) = verify_live(CompilerProvenance::V2, &live, &observations, &corpus_stages);
            assert_eq!(report.status, GateStatus::Fail, "mutation {n}");
            assert_eq!(report.known_refused, 1, "mutation {n}");
            assert!(issues.iter().any(|i| i.code == "live_refusal_mismatch"), "mutation {n}");
        }
    }
}
