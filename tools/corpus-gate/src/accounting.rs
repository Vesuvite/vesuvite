use crate::ledger::PINNED_F76_HASHES;
use crate::live::PINNED_LIVE_NON_F13_RT_HASH;
use crate::parity::{
    Budgets, Counts6, FaultLedger, GateId, GatePlan, GateReport, GateStatus, Issue, LiveSet,
    LiveTag, Observation, Outcome, PARITY_SCHEMA_VERSION, PARITY_WAVES, ParityBaselineConfig,
    ParityReport, Plan, ReplacementInventory, Severity, ShaderId, SubGateReport, TerminalOutcome,
    ValidatorAudit, f76_key, format_partial_banner, live_key, mod_key, native_key,
    parse_hex64_strict, repl_abi_key, repl_cmp_key, repl_feat_key, stage_name,
};
use vesuvite_shader::HwStage;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

pub const PRIMARY_REPLACEMENT_VARIANT: &str = "primary";

const SUB_G1_REPL_ABI: &str = "g1_replacement_abi";
const SUB_G1_REPL_VS_NATIVE: &str = "g1_replacement_vs_native";
const SUB_G2_MODULES: &str = "g2_module_features";
const SUB_G2_REPLACEMENTS: &str = "g2_replacement_features";
const SUB_G3_NATIVE: &str = "g3_native_programs";
const SUB_G3_LLVM: &str = "g3_llvm_witnesses";

const REQUIRED_UPSTREAM_GATES: [GateId; 6] = [
    GateId::G1Descriptors,
    GateId::G2Features,
    GateId::G3Decoder,
    GateId::G4Live,
    GateId::G5Budgets,
    GateId::G6Ledger,
];

fn accounting_issue(
    sub_gate: Option<&str>,
    code: &str,
    key: Option<String>,
    message: impl Into<String>,
) -> Issue {
    Issue {
        gate: GateId::G7Accounting,
        sub_gate: sub_gate.map(str::to_string),
        code: code.to_string(),
        severity: Severity::Error,
        key,
        title_be: None,
        digest_le: None,
        wave: None,
        stage: None,
        message: message.into(),
    }
}

fn gate_issue(
    gate: GateId,
    sub_gate: Option<&str>,
    code: &str,
    key: Option<String>,
    message: impl Into<String>,
) -> Issue {
    Issue {
        gate,
        sub_gate: sub_gate.map(str::to_string),
        code: code.to_string(),
        severity: Severity::Error,
        key,
        title_be: None,
        digest_le: None,
        wave: None,
        stage: None,
        message: message.into(),
    }
}

fn planned_waves(config: &ParityBaselineConfig) -> Vec<u32> {
    if config.profiles.is_empty() {
        PARITY_WAVES.to_vec()
    } else {
        let waves: BTreeSet<u32> = config.profiles.iter().map(|p| p.host_wave).collect();
        waves.into_iter().collect()
    }
}

pub fn audit_rt_refusal_policy(
    config: &ParityBaselineConfig,
    ledger: Option<&FaultLedger>,
) -> Vec<Issue> {
    let mut issues = Vec::new();
    let ledger_entries: Option<BTreeSet<(u64, HwStage, u32)>> =
        ledger.map(|led| led.refusals.iter().map(|e| (e.title_be, e.stage, e.wave)).collect());
    for entry in &config.replacements.pinned_active {
        if !entry.is_rt_refusal {
            continue;
        }
        if !entry.expect_interface {
            issues.push(Issue {
                gate: GateId::G7Accounting,
                sub_gate: Some(SUB_G1_REPL_VS_NATIVE.to_string()),
                code: "rt_refusal_missing_interface".to_string(),
                severity: Severity::Error,
                key: Some(repl_abi_key(PRIMARY_REPLACEMENT_VARIANT, entry.title_be, entry.stage)),
                title_be: Some(entry.title_be),
                digest_le: None,
                wave: None,
                stage: Some(entry.stage),
                message: format!(
                    "is_rt_refusal entry {:016x} ({}) must set expect_interface=true",
                    entry.title_be,
                    stage_name(entry.stage)
                ),
            });
        }
        if let Some(ref led_set) = ledger_entries {
            for wave in PARITY_WAVES {
                if !led_set.contains(&(entry.title_be, entry.stage, wave)) {
                    issues.push(Issue {
                        gate: GateId::G7Accounting,
                        sub_gate: Some(SUB_G1_REPL_VS_NATIVE.to_string()),
                        code: "rt_refusal_not_in_ledger".to_string(),
                        severity: Severity::Error,
                        key: Some(mod_key(entry.title_be, wave)),
                        title_be: Some(entry.title_be),
                        digest_le: None,
                        wave: Some(wave),
                        stage: Some(entry.stage),
                        message: format!(
                            "is_rt_refusal entry {:016x} ({}) missing bilateral w{wave} refusal in faults ledger",
                            entry.title_be,
                            stage_name(entry.stage)
                        ),
                    });
                }
            }
        }
    }
    issues
}

pub fn freeze_plan(
    corpus_ids: &[ShaderId],
    config: &ParityBaselineConfig,
    ledger: Option<&FaultLedger>,
    live_set: &LiveSet,
    replacements: Option<&ReplacementInventory>,
) -> Plan {
    freeze_plan_inner(corpus_ids, config, ledger, live_set, replacements, false)
}

pub fn freeze_plan_partial(
    corpus_ids: &[ShaderId],
    config: &ParityBaselineConfig,
    ledger: Option<&FaultLedger>,
    live_set: &LiveSet,
    replacements: Option<&ReplacementInventory>,
) -> Plan {
    freeze_plan_inner(corpus_ids, config, ledger, live_set, replacements, true)
}

fn freeze_plan_inner(
    corpus_ids: &[ShaderId],
    config: &ParityBaselineConfig,
    ledger: Option<&FaultLedger>,
    live_set: &LiveSet,
    replacements: Option<&ReplacementInventory>,
    partial: bool,
) -> Plan {
    let waves = planned_waves(config);
    let selected_titles: BTreeSet<u64> = corpus_ids.iter().map(|id| id.title_be).collect();

    let mut overall_keys = BTreeSet::new();
    for id in corpus_ids {
        for &wave in &waves {
            overall_keys.insert(mod_key(id.title_be, wave));
        }
    }

    let mut pinned_refusals = BTreeSet::new();
    if let Some(led) = ledger {
        for entry in &led.refusals {
            if !partial || selected_titles.contains(&entry.title_be) {
                pinned_refusals.insert(mod_key(entry.title_be, entry.wave));
            }
        }
    }

    let emitted_modules: BTreeSet<String> =
        overall_keys.difference(&pinned_refusals).cloned().collect();

    let mut repl_entries: BTreeSet<(String, u64, HwStage)> = BTreeSet::new();
    for pinned in &config.replacements.pinned_active {
        if !partial || selected_titles.contains(&pinned.title_be) {
            repl_entries.insert((PRIMARY_REPLACEMENT_VARIANT.to_string(), pinned.title_be, pinned.stage));
        }
    }
    if let Some(inv) = replacements {
        for art in &inv.artifacts {
            if !partial || selected_titles.contains(&art.title_be) {
                repl_entries.insert((art.variant.clone(), art.title_be, art.stage));
            }
        }
    }

    let ledger_refusal_waves: Option<BTreeSet<(u64, HwStage, u32)>> =
        ledger.map(|led| led.refusals.iter().map(|e| (e.title_be, e.stage, e.wave)).collect());
    let rt_refusals: BTreeSet<(u64, HwStage)> = config
        .replacements
        .pinned_active
        .iter()
        .filter(|p| {
            (!partial || selected_titles.contains(&p.title_be))
                && p.is_rt_refusal
                && p.expect_interface
                && ledger_refusal_waves.as_ref().is_none_or(|set| {
                    PARITY_WAVES.iter().all(|&w| set.contains(&(p.title_be, p.stage, w)))
                })
        })
        .map(|p| (p.title_be, p.stage))
        .collect();

    let mut g1_repl_abi_keys = BTreeSet::new();
    let mut g1_repl_cmp_keys = BTreeSet::new();
    let mut g1_repl_cmp_exclusions = BTreeSet::new();
    let mut g2_keys = emitted_modules.clone();

    for (variant, title_be, stage) in &repl_entries {
        g1_repl_abi_keys.insert(repl_abi_key(variant, *title_be, *stage));
        g2_keys.insert(repl_feat_key(variant, *title_be, *stage));
        let is_rt = rt_refusals.contains(&(*title_be, *stage));
        for &wave in &waves {
            let cmp_key = repl_cmp_key(variant, *title_be, *stage, wave);
            if is_rt {
                g1_repl_cmp_exclusions.insert(cmp_key.clone());
            }
            g1_repl_cmp_keys.insert(cmp_key);
        }
    }

    let g3_keys: BTreeSet<String> = corpus_ids.iter().map(|id| native_key(id.title_be)).collect();

    let mut g4_keys = BTreeSet::new();
    let mut g4_pinned_refusals = BTreeSet::new();
    for entry in &live_set.entries {
        if partial && !selected_titles.contains(&entry.title_be) {
            continue;
        }
        let allowed_non_f13 =
            (entry.title_be, entry.stage) == (PINNED_LIVE_NON_F13_RT_HASH, HwStage::Cs);
        for &wave in &waves {
            let k = live_key(entry.title_be, wave);
            if entry.expected_non_f13_refusal.is_some() && allowed_non_f13 {
                g4_pinned_refusals.insert(k.clone());
            }
            g4_keys.insert(k);
        }
    }

    let mut g6_keys = overall_keys.clone();
    for &hash in &PINNED_F76_HASHES {
        if !partial || selected_titles.contains(&hash) {
            g6_keys.insert(f76_key(hash));
        }
    }

    Plan {
        overall: GatePlan {
            name: "overall".to_string(),
            expected_keys: overall_keys,
            pinned_known_refusals: pinned_refusals.clone(),
            pinned_known_exclusions: BTreeSet::new(),
        },
        emitted_modules: emitted_modules.clone(),
        g1_descriptors: GatePlan {
            name: GateId::G1Descriptors.as_str().to_string(),
            expected_keys: emitted_modules.clone(),
            pinned_known_refusals: BTreeSet::new(),
            pinned_known_exclusions: BTreeSet::new(),
        },
        g1_replacement_abi: GatePlan {
            name: SUB_G1_REPL_ABI.to_string(),
            expected_keys: g1_repl_abi_keys,
            pinned_known_refusals: BTreeSet::new(),
            pinned_known_exclusions: BTreeSet::new(),
        },
        g1_replacement_vs_native: GatePlan {
            name: SUB_G1_REPL_VS_NATIVE.to_string(),
            expected_keys: g1_repl_cmp_keys,
            pinned_known_refusals: BTreeSet::new(),
            pinned_known_exclusions: g1_repl_cmp_exclusions,
        },
        g2_features: GatePlan {
            name: GateId::G2Features.as_str().to_string(),
            expected_keys: g2_keys,
            pinned_known_refusals: BTreeSet::new(),
            pinned_known_exclusions: BTreeSet::new(),
        },
        g3_decoder: GatePlan {
            name: GateId::G3Decoder.as_str().to_string(),
            expected_keys: g3_keys,
            pinned_known_refusals: BTreeSet::new(),
            pinned_known_exclusions: BTreeSet::new(),
        },
        g4_live: GatePlan {
            name: GateId::G4Live.as_str().to_string(),
            expected_keys: g4_keys,
            pinned_known_refusals: g4_pinned_refusals,
            pinned_known_exclusions: BTreeSet::new(),
        },
        g5_budgets: GatePlan {
            name: GateId::G5Budgets.as_str().to_string(),
            expected_keys: emitted_modules,
            pinned_known_refusals: BTreeSet::new(),
            pinned_known_exclusions: BTreeSet::new(),
        },
        g6_ledger: GatePlan {
            name: GateId::G6Ledger.as_str().to_string(),
            expected_keys: g6_keys,
            pinned_known_refusals: pinned_refusals,
            pinned_known_exclusions: BTreeSet::new(),
        },
    }
}

pub fn scope_config_for_partial(
    config: &ParityBaselineConfig,
    selected_titles: &BTreeSet<u64>,
) -> ParityBaselineConfig {
    let mut scoped = config.clone();
    scoped.replacements.pinned_active.retain(|p| selected_titles.contains(&p.title_be));
    scoped.replacements.expected_active_count = scoped.replacements.pinned_active.len();
    scoped
}

pub fn scope_inventory_for_partial(
    inventory: &ReplacementInventory,
    selected_titles: &BTreeSet<u64>,
) -> ReplacementInventory {
    ReplacementInventory {
        artifacts: inventory
            .artifacts
            .iter()
            .filter(|a| selected_titles.contains(&a.title_be))
            .cloned()
            .collect(),
        issues: inventory
            .issues
            .iter()
            .filter(|i| i.title_be.is_some_and(|h| selected_titles.contains(&h)))
            .cloned()
            .collect(),
    }
}

pub fn scope_live_set_for_partial(live_set: &LiveSet, selected_titles: &BTreeSet<u64>) -> LiveSet {
    let entries: Vec<_> =
        live_set.entries.iter().filter(|e| selected_titles.contains(&e.title_be)).cloned().collect();
    let expected_live_ps = entries.iter().filter(|e| e.tag == LiveTag::LivePsHeapDims).count();
    LiveSet {
        schema: live_set.schema.clone(),
        expected_total: entries.len(),
        expected_live_ps,
        entries,
    }
}

pub fn scope_fault_ledger_for_partial(
    ledger: &FaultLedger,
    selected_titles: &BTreeSet<u64>,
) -> FaultLedger {
    FaultLedger {
        schema: ledger.schema.clone(),
        refusals: ledger
            .refusals
            .iter()
            .filter(|r| selected_titles.contains(&r.title_be))
            .cloned()
            .collect(),
        f76: ledger.f76.clone(),
    }
}

pub fn scope_budgets_for_partial(budgets: &Budgets, selected_titles: &BTreeSet<u64>) -> Budgets {
    let rows: BTreeMap<_, _> = budgets
        .rows
        .iter()
        .filter(|((title_be, _), _)| selected_titles.contains(title_be))
        .map(|(&k, v)| (k, v.clone()))
        .collect();
    let w32_mesh_total_words = rows
        .values()
        .filter(|r| r.stage == HwStage::Ms && r.wave == 32)
        .map(|r| u64::from(r.words))
        .sum();
    Budgets { scanner: budgets.scanner.clone(), w32_mesh_total_words, rows }
}

pub fn finalize_partial_g5(
    mut report: GateReport,
    mut issues: Vec<Issue>,
    selected_titles: &BTreeSet<u64>,
) -> (GateReport, Vec<Issue>) {
    let mut dropped_hot_missing = 0u64;
    issues.retain(|issue| {
        if issue.code == "f62_missing_hot_key"
            && issue.title_be.is_some_and(|h| !selected_titles.contains(&h))
        {
            dropped_hot_missing += 1;
            false
        } else {
            true
        }
    });
    if dropped_hot_missing > 0
        && let Some(Value::Object(obj)) = report.metrics.get_mut("f62_hot")
        && let Some(prev) = obj.get("missing_keys").and_then(Value::as_u64)
    {
        obj.insert("missing_keys".to_string(), json!(prev.saturating_sub(dropped_hot_missing)));
    }
    report.violations = issues.iter().filter(|i| i.severity == Severity::Error).count() as u64;
    report.status = if report.violations == 0
        && report.counts.balanced()
        && report.counts.refused == 0
        && report.counts.faulted == 0
        && report.counts.skipped == 0
    {
        GateStatus::Pass
    } else {
        GateStatus::Fail
    };
    (report, issues)
}

pub fn finalize_partial_g6(
    mut report: GateReport,
    mut issues: Vec<Issue>,
    selected_titles: &BTreeSet<u64>,
) -> (GateReport, Vec<Issue>) {
    let unselected_f76: BTreeSet<String> = PINNED_F76_HASHES
        .iter()
        .filter(|h| !selected_titles.contains(h))
        .map(|&h| f76_key(h))
        .collect();
    if !unselected_f76.is_empty() {
        issues.retain(|issue| {
            !(issue.code == "f76_missing_corpus"
                && issue.key.as_deref().is_some_and(|k| unselected_f76.contains(k)))
        });
        let before_skipped = report.skipped_keys.len();
        report.skipped_keys.retain(|k| !unselected_f76.contains(k));
        let removed = (before_skipped - report.skipped_keys.len()) as u64;
        report.counts.expected = report.counts.expected.saturating_sub(removed);
        report.counts.skipped = report.counts.skipped.saturating_sub(removed);
        let selected_f76_count =
            PINNED_F76_HASHES.iter().filter(|h| selected_titles.contains(h)).count() as u64;
        report.metrics.insert("f76_expected".to_string(), json!(selected_f76_count));
    }
    report.violations = issues.iter().filter(|i| i.severity == Severity::Error).count() as u64;
    report.status = if report.counts.balanced()
        && report.violations == 0
        && report.counts.faulted == 0
        && report.counts.skipped == 0
        && report.counts.refused == report.known_refused
    {
        GateStatus::Pass
    } else {
        GateStatus::Fail
    };
    (report, issues)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeyPartitionResult {
    pub counts: Counts6,
    pub known_refused: u64,
    pub known_exclusions: Vec<String>,
    pub skipped_keys: Vec<String>,
    pub missing_keys: Vec<String>,
    pub duplicate_keys: Vec<String>,
    pub unexpected_keys: Vec<String>,
    pub issues: Vec<Issue>,
}

pub fn reconcile_key_partition(
    gate: GateId,
    sub_gate: Option<&str>,
    plan: &GatePlan,
    outcomes: &[(String, TerminalOutcome)],
) -> KeyPartitionResult {
    let mut counts = Counts6 { expected: plan.expected_keys.len() as u64, ..Counts6::default() };
    let mut known_refused = 0u64;
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut skipped_set: BTreeSet<String> = BTreeSet::new();
    let mut known_refused_set: BTreeSet<String> = BTreeSet::new();
    let mut duplicate_keys: Vec<String> = Vec::new();
    let mut unexpected_keys: Vec<String> = Vec::new();
    let mut issues: Vec<Issue> = Vec::new();

    for (key, outcome) in outcomes {
        if !plan.expected_keys.contains(key) {
            unexpected_keys.push(key.clone());
            issues.push(gate_issue(
                gate,
                sub_gate,
                "unexpected_key",
                Some(key.clone()),
                format!("{}: unexpected key {:?} not in frozen plan", plan.name, key),
            ));
            continue;
        }
        if !seen.insert(key.clone()) {
            duplicate_keys.push(key.clone());
            issues.push(gate_issue(
                gate,
                sub_gate,
                "duplicate_outcome_key",
                Some(key.clone()),
                format!("{}: duplicate terminal outcome for planned key {:?}", plan.name, key),
            ));
            continue;
        }
        match outcome {
            TerminalOutcome::Compared => {
                counts.executed += 1;
                counts.compared += 1;
            }
            TerminalOutcome::Refused { known } => {
                counts.executed += 1;
                counts.refused += 1;
                if *known && plan.pinned_known_refusals.contains(key) {
                    known_refused += 1;
                    known_refused_set.insert(key.clone());
                } else if *known {
                    issues.push(gate_issue(
                        gate,
                        sub_gate,
                        "unpinned_known_refusal",
                        Some(key.clone()),
                        format!(
                            "{}: key {:?} marked known refused but is not pinned in plan",
                            plan.name, key
                        ),
                    ));
                } else {
                    issues.push(gate_issue(
                        gate,
                        sub_gate,
                        "unlisted_refusal",
                        Some(key.clone()),
                        format!("{}: unlisted refusal for planned key {:?}", plan.name, key),
                    ));
                }
            }
            TerminalOutcome::Faulted => {
                counts.executed += 1;
                counts.faulted += 1;
                issues.push(gate_issue(
                    gate,
                    sub_gate,
                    "key_faulted",
                    Some(key.clone()),
                    format!("{}: planned key {:?} faulted", plan.name, key),
                ));
            }
            TerminalOutcome::Skipped { reason } => {
                counts.skipped += 1;
                skipped_set.insert(key.clone());
                if !plan.pinned_known_exclusions.contains(key) {
                    issues.push(gate_issue(
                        gate,
                        sub_gate,
                        "unexpected_skipped",
                        Some(key.clone()),
                        format!("{}: unexpected skipped key {:?} ({reason})", plan.name, key),
                    ));
                }
            }
        }
    }

    let mut missing_keys = Vec::new();
    for planned in &plan.expected_keys {
        if !seen.contains(planned) {
            missing_keys.push(planned.clone());
            issues.push(gate_issue(
                gate,
                sub_gate,
                "missing_planned_key",
                Some(planned.clone()),
                format!("{}: planned key {:?} produced no terminal outcome", plan.name, planned),
            ));
        }
    }

    for pinned_excl in &plan.pinned_known_exclusions {
        if !skipped_set.contains(pinned_excl) {
            issues.push(gate_issue(
                gate,
                sub_gate,
                "stale_known_exclusion",
                Some(pinned_excl.clone()),
                format!(
                    "{}: pinned known exclusion {:?} was not skipped",
                    plan.name, pinned_excl
                ),
            ));
        }
    }

    for pinned_ref in &plan.pinned_known_refusals {
        if !known_refused_set.contains(pinned_ref) {
            issues.push(gate_issue(
                gate,
                sub_gate,
                "stale_known_refusal",
                Some(pinned_ref.clone()),
                format!(
                    "{}: pinned known refusal {:?} did not produce a matched refusal",
                    plan.name, pinned_ref
                ),
            ));
        }
    }

    duplicate_keys.sort();
    unexpected_keys.sort();
    KeyPartitionResult {
        counts,
        known_refused,
        known_exclusions: plan.pinned_known_exclusions.iter().cloned().collect(),
        skipped_keys: skipped_set.into_iter().collect(),
        missing_keys,
        duplicate_keys,
        unexpected_keys,
        issues,
    }
}

pub fn apply_partition_metrics(
    metrics: &mut BTreeMap<String, Value>,
    part: &KeyPartitionResult,
) {
    if !part.missing_keys.is_empty() {
        metrics.insert("missing_keys".to_string(), json!(part.missing_keys));
    }
    if !part.duplicate_keys.is_empty() {
        metrics.insert("duplicate_keys".to_string(), json!(part.duplicate_keys));
    }
    if !part.unexpected_keys.is_empty() {
        metrics.insert("unexpected_keys".to_string(), json!(part.unexpected_keys));
    }
}

pub fn reconcile_overall_observations(
    plan: &Plan,
    observations: &[Observation],
    ledger: Option<&FaultLedger>,
) -> KeyPartitionResult {
    let mut ledger_map: BTreeMap<(u64, u32), &crate::parity::RefusalLedgerEntry> = BTreeMap::new();
    if let Some(led) = ledger {
        for entry in &led.refusals {
            ledger_map.insert((entry.title_be, entry.wave), entry);
        }
    }
    let outcomes: Vec<(String, TerminalOutcome)> = observations
        .iter()
        .map(|obs| {
            let key = obs.key.canonical_key();
            let outcome = match &obs.outcome {
                Outcome::Emitted(_) => TerminalOutcome::Compared,
                Outcome::Refused(info) => {
                    let known = ledger_map
                        .get(&(obs.key.id.title_be, obs.key.wave))
                        .is_some_and(|e| {
                            obs.stage.is_none_or(|st| st == e.stage)
                                && e.variant == info.variant
                                && e.reason == info.reason
                                && e.offset == info.offset
                        });
                    TerminalOutcome::Refused { known }
                }
                Outcome::Faulted(_) => TerminalOutcome::Faulted,
            };
            (key, outcome)
        })
        .collect();
    reconcile_key_partition(GateId::G7Accounting, Some("overall"), &plan.overall, &outcomes)
}

pub fn build_emitted_gate_outcomes(
    emitted_plan: &GatePlan,
    observations: &[Observation],
) -> Vec<(String, TerminalOutcome)> {
    let mut outcomes = Vec::with_capacity(observations.len());
    for obs in observations {
        let key = obs.key.canonical_key();
        if emitted_plan.expected_keys.contains(&key) {
            let outcome = match &obs.outcome {
                Outcome::Emitted(_) => TerminalOutcome::Compared,
                Outcome::Refused(info) => TerminalOutcome::Skipped {
                    reason: format!(
                        "blocked by upstream refusal {} ({} at {:#x})",
                        key, info.reason, info.offset
                    ),
                },
                Outcome::Faulted(info) => TerminalOutcome::Skipped {
                    reason: format!(
                        "blocked by upstream fault {} ({:?}: {})",
                        key, info.kind, info.message
                    ),
                },
            };
            outcomes.push((key, outcome));
        } else if matches!(obs.outcome, Outcome::Emitted(_)) {
            outcomes.push((key, TerminalOutcome::Compared));
        }
    }
    outcomes
}

fn plan_waves_from_keys(keys: &BTreeSet<String>) -> BTreeSet<u32> {
    let mut waves = BTreeSet::new();
    for key in keys {
        if let Some((_, suffix)) = key.rsplit_once(":w")
            && let Ok(wave) = suffix.parse::<u32>()
        {
            waves.insert(wave);
        }
    }
    waves
}

fn check_metric_key_array(
    metrics: &BTreeMap<String, Value>,
    field: &str,
    code: &str,
    label: &str,
    sub_gate: Option<&str>,
    issues: &mut Vec<Issue>,
) {
    let Some(Value::Array(arr)) = metrics.get(field) else {
        return;
    };
    for item in arr {
        let key_str = item.as_str().map(str::to_string);
        issues.push(accounting_issue(
            sub_gate,
            code,
            key_str.clone(),
            format!("{label}: {field} entry {}", key_str.as_deref().unwrap_or("<non-string>")),
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn audit_gate_unit(
    label: &str,
    sub_gate: Option<&str>,
    expected_plan: Option<&GatePlan>,
    status: GateStatus,
    counts: &Counts6,
    violations: u64,
    known_refused: u64,
    known_exclusions: &[String],
    skipped_keys: &[String],
    metrics: &BTreeMap<String, Value>,
    issues: &mut Vec<Issue>,
) {
    let before = issues.len();

    if let Some(gp) = expected_plan {
        let planned = gp.expected_keys.len() as u64;
        if counts.expected != planned {
            issues.push(accounting_issue(
                sub_gate,
                "expected_count_mismatch",
                None,
                format!("{label}: counts.expected {} != frozen plan {}", counts.expected, planned),
            ));
        }
    }

    let sum_exec = counts.compared + counts.refused + counts.faulted;
    if counts.executed != sum_exec {
        issues.push(accounting_issue(
            sub_gate,
            "executed_count_imbalance",
            None,
            format!(
                "{label}: executed {} != compared {} + refused {} + faulted {} ({sum_exec})",
                counts.executed, counts.compared, counts.refused, counts.faulted
            ),
        ));
    }
    let sum_total = counts.executed + counts.skipped;
    if counts.expected != sum_total {
        issues.push(accounting_issue(
            sub_gate,
            "expected_count_imbalance",
            None,
            format!(
                "{label}: expected {} != executed {} + skipped {} ({sum_total})",
                counts.expected, counts.executed, counts.skipped
            ),
        ));
    }

    if counts.faulted > 0 {
        issues.push(accounting_issue(
            sub_gate,
            "gate_faulted",
            None,
            format!("{label}: faulted count {} > 0", counts.faulted),
        ));
    }
    if violations > 0 {
        issues.push(accounting_issue(
            sub_gate,
            "gate_violations",
            None,
            format!("{label}: reported {violations} violation(s)"),
        ));
    }
    if counts.refused != known_refused {
        issues.push(accounting_issue(
            sub_gate,
            "unaccounted_refusals",
            None,
            format!("{label}: refused {} != known_refused {}", counts.refused, known_refused),
        ));
    }
    if let Some(gp) = expected_plan {
        let pinned_ref = gp.pinned_known_refusals.len() as u64;
        if known_refused != pinned_ref {
            issues.push(accounting_issue(
                sub_gate,
                "known_refusal_plan_mismatch",
                None,
                format!(
                    "{label}: known_refused {known_refused} != frozen pinned_known_refusals {pinned_ref}"
                ),
            ));
        }
    } else if known_refused > 0 {
        issues.push(accounting_issue(
            sub_gate,
            "unpinned_known_refusal",
            None,
            format!("{label}: known_refused {known_refused} > 0 without pinned refusals"),
        ));
    }

    let mut skipped_set: BTreeSet<&str> = BTreeSet::new();
    for key in skipped_keys {
        if !skipped_set.insert(key.as_str()) {
            issues.push(accounting_issue(
                sub_gate,
                "duplicate_skipped_key",
                Some(key.clone()),
                format!("{label}: duplicate skipped key {key:?}"),
            ));
        }
    }
    if skipped_keys.len() as u64 != counts.skipped {
        issues.push(accounting_issue(
            sub_gate,
            "unaccounted_skip",
            None,
            format!(
                "{label}: counts.skipped {} != skipped_keys.len() {}",
                counts.skipped,
                skipped_keys.len()
            ),
        ));
    }

    let mut reported_excl_set: BTreeSet<&str> = BTreeSet::new();
    for key in known_exclusions {
        if !reported_excl_set.insert(key.as_str()) {
            issues.push(accounting_issue(
                sub_gate,
                "duplicate_known_exclusion",
                Some(key.clone()),
                format!("{label}: duplicate known_exclusion key {key:?}"),
            ));
        }
    }

    let empty_set = BTreeSet::new();
    let pinned_excl = expected_plan.map_or(&empty_set, |gp| &gp.pinned_known_exclusions);
    for &key in &reported_excl_set {
        if !pinned_excl.contains(key) {
            issues.push(accounting_issue(
                sub_gate,
                "unpinned_known_exclusion",
                Some(key.to_string()),
                format!("{label}: known_exclusion {key:?} is not pinned in frozen plan"),
            ));
        }
    }
    for key in pinned_excl {
        if !reported_excl_set.contains(key.as_str()) {
            issues.push(accounting_issue(
                sub_gate,
                "missing_pinned_exclusion",
                Some(key.clone()),
                format!("{label}: frozen pinned exclusion {key:?} missing from known_exclusions"),
            ));
        }
    }

    for &key in &skipped_set {
        if !pinned_excl.contains(key) {
            issues.push(accounting_issue(
                sub_gate,
                "unexpected_skipped",
                Some(key.to_string()),
                format!("{label}: skipped key {key:?} is not a pinned known exclusion"),
            ));
        }
    }
    for key in pinned_excl {
        if !skipped_set.contains(key.as_str()) {
            issues.push(accounting_issue(
                sub_gate,
                "stale_known_exclusion",
                Some(key.clone()),
                format!("{label}: pinned known exclusion {key:?} was not in skipped_keys"),
            ));
        }
    }

    check_metric_key_array(metrics, "missing_keys", "missing_planned_key", label, sub_gate, issues);
    check_metric_key_array(
        metrics,
        "duplicate_keys",
        "duplicate_outcome_key",
        label,
        sub_gate,
        issues,
    );
    check_metric_key_array(
        metrics,
        "unexpected_keys",
        "unexpected_outcome_key",
        label,
        sub_gate,
        issues,
    );

    if status != GateStatus::Pass && issues.len() == before {
        issues.push(accounting_issue(
            sub_gate,
            "gate_status_failed",
            None,
            format!("{label}: reported status Fail without accounted error detail"),
        ));
    }
}

fn check_sub_gate_sum(
    parent_label: &str,
    parent: &Counts6,
    a: &Counts6,
    b: &Counts6,
    issues: &mut Vec<Issue>,
) {
    let pairs = [
        ("expected", parent.expected, a.expected + b.expected),
        ("executed", parent.executed, a.executed + b.executed),
        ("compared", parent.compared, a.compared + b.compared),
        ("refused", parent.refused, a.refused + b.refused),
        ("faulted", parent.faulted, a.faulted + b.faulted),
        ("skipped", parent.skipped, a.skipped + b.skipped),
    ];
    for (field, got, sum) in pairs {
        if got != sum {
            issues.push(accounting_issue(
                Some(parent_label),
                "sub_gate_sum_mismatch",
                None,
                format!("{parent_label}: {field} {got} != sum of sub-gates {sum}"),
            ));
        }
    }
}

fn split_g2_sub_plans(plan: &Plan) -> (GatePlan, GatePlan) {
    let mut mod_keys = BTreeSet::new();
    let mut repl_keys = BTreeSet::new();
    for key in &plan.g2_features.expected_keys {
        if key.starts_with("mod:") {
            mod_keys.insert(key.clone());
        } else {
            repl_keys.insert(key.clone());
        }
    }
    (
        GatePlan {
            name: SUB_G2_MODULES.to_string(),
            expected_keys: mod_keys,
            pinned_known_refusals: BTreeSet::new(),
            pinned_known_exclusions: BTreeSet::new(),
        },
        GatePlan {
            name: SUB_G2_REPLACEMENTS.to_string(),
            expected_keys: repl_keys,
            pinned_known_refusals: BTreeSet::new(),
            pinned_known_exclusions: BTreeSet::new(),
        },
    )
}

fn verify_validator_audit(
    plan: &Plan,
    overall: &Counts6,
    validator_audit: &[ValidatorAudit],
    issues: &mut Vec<Issue>,
) {
    let expected_waves = plan_waves_from_keys(&plan.overall.expected_keys);
    let mut seen_waves: BTreeSet<u32> = BTreeSet::new();
    let mut total_emitted = 0u64;
    let mut total_inproc = 0u64;

    for audit in validator_audit {
        if !seen_waves.insert(audit.wave) {
            issues.push(accounting_issue(
                Some("validator_audit"),
                "validator_duplicate_wave",
                None,
                format!("duplicate validator audit entry for wave {}", audit.wave),
            ));
        }
        if !expected_waves.is_empty() && !expected_waves.contains(&audit.wave) {
            issues.push(accounting_issue(
                Some("validator_audit"),
                "validator_unexpected_wave",
                None,
                format!("unexpected validator audit wave {} not in frozen plan", audit.wave),
            ));
        }
        if audit.target_env != "vulkan1.3" {
            issues.push(accounting_issue(
                Some("validator_audit"),
                "validator_wrong_target_env",
                None,
                format!(
                    "wave {}: validator target_env {:?} != required \"vulkan1.3\"",
                    audit.wave, audit.target_env
                ),
            ));
        }
        if audit.backend != "in_process" {
            issues.push(accounting_issue(
                Some("validator_audit"),
                "validator_backend_not_in_process",
                None,
                format!(
                    "wave {}: validator backend {:?} != required \"in_process\"",
                    audit.wave, audit.backend
                ),
            ));
        }
        if audit.cli_fallback_delta > 0 {
            issues.push(accounting_issue(
                Some("validator_audit"),
                "validator_cli_fallback",
                None,
                format!(
                    "wave {}: spirv-val fell back to CLI {} time(s)",
                    audit.wave, audit.cli_fallback_delta
                ),
            ));
        }
        if audit.cli_explicit_delta > 0 {
            issues.push(accounting_issue(
                Some("validator_audit"),
                "validator_cli_explicit",
                None,
                format!(
                    "wave {}: explicit CLI spirv-val ran {} time(s) during parity",
                    audit.wave, audit.cli_explicit_delta
                ),
            ));
        }
        if audit.failures > 0 {
            issues.push(accounting_issue(
                Some("validator_audit"),
                "validator_failures",
                None,
                format!("wave {}: spirv-val reported {} validation failure(s)", audit.wave, audit.failures),
            ));
        }
        if audit.in_process_delta != audit.emitted {
            issues.push(accounting_issue(
                Some("validator_audit"),
                "validator_inproc_count_mismatch",
                None,
                format!(
                    "wave {}: in_process_delta {} != emitted {}",
                    audit.wave, audit.in_process_delta, audit.emitted
                ),
            ));
        }
        total_emitted += audit.emitted;
        total_inproc += audit.in_process_delta;
    }

    for &wave in &expected_waves {
        if !seen_waves.contains(&wave) {
            issues.push(accounting_issue(
                Some("validator_audit"),
                "validator_missing_wave",
                None,
                format!("missing validator audit entry for planned wave {wave}"),
            ));
        }
    }

    if total_emitted < overall.compared {
        issues.push(accounting_issue(
            Some("validator_audit"),
            "validator_under_validated",
            None,
            format!(
                "validator audit emitted total {total_emitted} < overall.compared {}",
                overall.compared
            ),
        ));
    } else if overall.faulted == 0 && total_emitted != overall.compared {
        issues.push(accounting_issue(
            Some("validator_audit"),
            "validator_emitted_overall_mismatch",
            None,
            format!(
                "validator audit emitted total {total_emitted} != overall.compared {}",
                overall.compared
            ),
        ));
    }
    if total_inproc < overall.compared {
        issues.push(accounting_issue(
            Some("validator_audit"),
            "validator_inproc_under_counted",
            None,
            format!(
                "validator audit in_process_delta total {total_inproc} < overall.compared {}",
                overall.compared
            ),
        ));
    }
}

fn sort_issues_deterministic(issues: &mut [Issue]) {
    issues.sort_by(|a, b| {
        a.gate
            .cmp(&b.gate)
            .then_with(|| a.sub_gate.cmp(&b.sub_gate))
            .then_with(|| a.severity.cmp(&b.severity))
            .then_with(|| a.code.cmp(&b.code))
            .then_with(|| a.key.cmp(&b.key))
            .then_with(|| a.title_be.cmp(&b.title_be))
            .then_with(|| a.digest_le.cmp(&b.digest_le))
            .then_with(|| a.wave.cmp(&b.wave))
            .then_with(|| a.message.cmp(&b.message))
    });
}

fn audit_overall(
    plan: &Plan,
    overall: &Counts6,
    overall_known_refused: u64,
    capture_mode: bool,
    issues: &mut Vec<Issue>,
) {
    let planned = plan.overall.expected_keys.len() as u64;
    if overall.expected != planned {
        issues.push(accounting_issue(
            Some("overall"),
            "overall_expected_mismatch",
            None,
            format!("overall: expected {} != frozen plan {planned}", overall.expected),
        ));
    }
    let sum_exec = overall.compared + overall.refused + overall.faulted;
    if overall.executed != sum_exec {
        issues.push(accounting_issue(
            Some("overall"),
            "overall_executed_imbalance",
            None,
            format!(
                "overall: executed {} != compared {} + refused {} + faulted {} ({sum_exec})",
                overall.executed, overall.compared, overall.refused, overall.faulted
            ),
        ));
    }
    let sum_total = overall.executed + overall.skipped;
    if overall.expected != sum_total {
        issues.push(accounting_issue(
            Some("overall"),
            "overall_expected_imbalance",
            None,
            format!(
                "overall: expected {} != executed {} + skipped {} ({sum_total})",
                overall.expected, overall.executed, overall.skipped
            ),
        ));
    }
    if overall.faulted > 0 {
        issues.push(accounting_issue(
            Some("overall"),
            "overall_faulted",
            None,
            format!("overall: faulted {} > 0", overall.faulted),
        ));
    }
    if overall.skipped > 0 {
        issues.push(accounting_issue(
            Some("overall"),
            "overall_unexpected_skipped",
            None,
            format!("overall: skipped {} > 0 (no exclusions permitted on overall)", overall.skipped),
        ));
    }
    if !capture_mode {
        let pinned_ref = plan.overall.pinned_known_refusals.len() as u64;
        if overall_known_refused != pinned_ref {
            issues.push(accounting_issue(
                Some("overall"),
                "overall_known_refusal_plan_mismatch",
                None,
                format!(
                    "overall: known_refused {overall_known_refused} != frozen pinned_known_refusals {pinned_ref}"
                ),
            ));
        }
        if overall.refused != overall_known_refused {
            issues.push(accounting_issue(
                Some("overall"),
                "overall_unaccounted_refusals",
                None,
                format!(
                    "overall: refused {} != known_refused {overall_known_refused}",
                    overall.refused
                ),
            ));
        }
    }
}

fn parse_repl_cmp_title_be(key: &str) -> Option<u64> {
    let rest = key.strip_prefix("repl_cmp:")?;
    let (before_wave, _) = rest.rsplit_once(":w")?;
    let (before_stage, _) = before_wave.rsplit_once(':')?;
    let (_, hex) = before_stage.rsplit_once(':')?;
    parse_hex64_strict(hex).ok()
}

fn audit_plan_rt_exclusions_in_ledger(plan: &Plan, issues: &mut Vec<Issue>) {
    let mut rt_hashes = BTreeSet::new();
    for key in &plan.g1_replacement_vs_native.pinned_known_exclusions {
        match parse_repl_cmp_title_be(key) {
            Some(title_be) => {
                rt_hashes.insert(title_be);
            }
            None => {
                issues.push(accounting_issue(
                    Some(SUB_G1_REPL_VS_NATIVE),
                    "rt_refusal_not_in_ledger",
                    Some(key.clone()),
                    format!("unparseable RT refusal exclusion key {key:?}"),
                ));
            }
        }
    }
    for title_be in rt_hashes {
        for wave in PARITY_WAVES {
            let mk = mod_key(title_be, wave);
            if !plan.overall.pinned_known_refusals.contains(&mk) {
                issues.push(Issue {
                    gate: GateId::G7Accounting,
                    sub_gate: Some(SUB_G1_REPL_VS_NATIVE.to_string()),
                    code: "rt_refusal_not_in_ledger".to_string(),
                    severity: Severity::Error,
                    key: Some(mk),
                    title_be: Some(title_be),
                    digest_le: None,
                    wave: Some(wave),
                    stage: None,
                    message: format!(
                        "pinned RT exclusion {:016x} missing bilateral w{wave} refusal in frozen ledger plan",
                        title_be
                    ),
                });
            }
        }
    }
}

fn verify_accounting_inner(
    plan: &Plan,
    overall: &Counts6,
    overall_known_refused: u64,
    gates: &[GateReport],
    validator_audit: &[ValidatorAudit],
    corpus_audit_issues: &[Issue],
    capture_mode: bool,
) -> (GateReport, Vec<Issue>) {
    let mut issues: Vec<Issue> = Vec::new();
    let mut g7_counts = Counts6::default();
    let mut gates_verified = 0u64;
    let mut sub_gates_verified = 0u64;

    g7_counts.expected += 1;
    g7_counts.executed += 1;
    g7_counts.compared += 1;
    for issue in corpus_audit_issues {
        issues.push(issue.clone());
    }

    g7_counts.expected += 1;
    g7_counts.executed += 1;
    g7_counts.compared += 1;
    audit_overall(plan, overall, overall_known_refused, capture_mode, &mut issues);

    g7_counts.expected += 1;
    g7_counts.executed += 1;
    g7_counts.compared += 1;
    verify_validator_audit(plan, overall, validator_audit, &mut issues);

    if !capture_mode {
        audit_plan_rt_exclusions_in_ledger(plan, &mut issues);
    }

    let mut by_gate: BTreeMap<GateId, &GateReport> = BTreeMap::new();
    for g in gates {
        if g.gate == GateId::G7Accounting {
            issues.push(accounting_issue(
                None,
                "unexpected_g7_in_input",
                None,
                "g7_accounting must not appear in upstream gate inputs",
            ));
            continue;
        }
        if by_gate.insert(g.gate, g).is_some() {
            issues.push(accounting_issue(
                Some(g.gate.as_str()),
                "duplicate_gate",
                None,
                format!("duplicate gate report for {}", g.gate.as_str()),
            ));
        }
    }

    let required_gates: &[GateId] = if capture_mode {
        &[GateId::G1Descriptors, GateId::G2Features, GateId::G3Decoder, GateId::G4Live]
    } else {
        &REQUIRED_UPSTREAM_GATES
    };

    for &req_gate in required_gates {
        g7_counts.expected += 1;
        g7_counts.executed += 1;
        let Some(&g) = by_gate.get(&req_gate) else {
            g7_counts.faulted += 1;
            issues.push(accounting_issue(
                Some(req_gate.as_str()),
                "missing_gate",
                None,
                format!("required gate {} is missing from parity report", req_gate.as_str()),
            ));
            continue;
        };
        g7_counts.compared += 1;
        gates_verified += 1;

        let mut subs_by_name: BTreeMap<&str, &SubGateReport> = BTreeMap::new();
        for sub in &g.sub_gates {
            if subs_by_name.insert(sub.name.as_str(), sub).is_some() {
                issues.push(accounting_issue(
                    Some(sub.name.as_str()),
                    "duplicate_sub_gate",
                    None,
                    format!("{}: duplicate sub-gate {:?}", req_gate.as_str(), sub.name),
                ));
            }
        }

        match req_gate {
            GateId::G1Descriptors => {
                let capture_plan = capture_mode.then(|| GatePlan {
                    name: plan.g1_descriptors.name.clone(),
                    expected_keys: (0..overall.compared).map(|i| format!("cap:{i}")).collect(),
                    pinned_known_refusals: BTreeSet::new(),
                    pinned_known_exclusions: BTreeSet::new(),
                });
                let g1_plan = capture_plan.as_ref().unwrap_or(&plan.g1_descriptors);
                audit_gate_unit(
                    req_gate.as_str(),
                    Some(req_gate.as_str()),
                    Some(g1_plan),
                    g.status,
                    &g.counts,
                    g.violations,
                    g.known_refused,
                    &g.known_exclusions,
                    &g.skipped_keys,
                    &g.metrics,
                    &mut issues,
                );
                if g.counts.compared > overall.compared {
                    issues.push(accounting_issue(
                        Some(req_gate.as_str()),
                        "upstream_propagation_violation",
                        None,
                        format!(
                            "g1_descriptors compared {} > overall.compared {}",
                            g.counts.compared, overall.compared
                        ),
                    ));
                }

                let need_abi = !plan.g1_replacement_abi.expected_keys.is_empty()
                    || subs_by_name.contains_key(SUB_G1_REPL_ABI);
                let need_cmp = !plan.g1_replacement_vs_native.expected_keys.is_empty()
                    || subs_by_name.contains_key(SUB_G1_REPL_VS_NATIVE);

                for (sub_name, sub_plan, required) in [
                    (SUB_G1_REPL_ABI, &plan.g1_replacement_abi, need_abi),
                    (SUB_G1_REPL_VS_NATIVE, &plan.g1_replacement_vs_native, need_cmp),
                ] {
                    if !required {
                        continue;
                    }
                    g7_counts.expected += 1;
                    g7_counts.executed += 1;
                    let Some(&sub) = subs_by_name.get(sub_name) else {
                        g7_counts.faulted += 1;
                        issues.push(accounting_issue(
                            Some(sub_name),
                            "missing_sub_gate",
                            None,
                            format!("g1_descriptors missing required sub-gate {sub_name}"),
                        ));
                        continue;
                    };
                    g7_counts.compared += 1;
                    sub_gates_verified += 1;
                    audit_gate_unit(
                        sub_name,
                        Some(sub_name),
                        Some(sub_plan),
                        sub.status,
                        &sub.counts,
                        sub.violations,
                        sub.known_refused,
                        &sub.known_exclusions,
                        &sub.skipped_keys,
                        &sub.metrics,
                        &mut issues,
                    );
                }

                for (&name, &sub) in &subs_by_name {
                    if name != SUB_G1_REPL_ABI && name != SUB_G1_REPL_VS_NATIVE {
                        issues.push(accounting_issue(
                            Some(name),
                            "unexpected_sub_gate",
                            None,
                            format!("g1_descriptors has unexpected sub-gate {name:?}"),
                        ));
                        audit_gate_unit(
                            name,
                            Some(name),
                            None,
                            sub.status,
                            &sub.counts,
                            sub.violations,
                            sub.known_refused,
                            &sub.known_exclusions,
                            &sub.skipped_keys,
                            &sub.metrics,
                            &mut issues,
                        );
                    }
                }
            }
            GateId::G2Features => {
                let (mut mod_plan, repl_plan) = split_g2_sub_plans(plan);
                let mut g2_plan = plan.g2_features.clone();
                if capture_mode {
                    mod_plan.expected_keys =
                        (0..overall.compared).map(|i| format!("cap_mod:{i}")).collect();
                    g2_plan.expected_keys = mod_plan
                        .expected_keys
                        .union(&repl_plan.expected_keys)
                        .cloned()
                        .collect();
                }
                audit_gate_unit(
                    req_gate.as_str(),
                    Some(req_gate.as_str()),
                    Some(&g2_plan),
                    g.status,
                    &g.counts,
                    g.violations,
                    g.known_refused,
                    &g.known_exclusions,
                    &g.skipped_keys,
                    &g.metrics,
                    &mut issues,
                );
                let mut audited_mod: Option<&SubGateReport> = None;
                let mut audited_repl: Option<&SubGateReport> = None;
                for (sub_name, sub_plan, slot) in [
                    (SUB_G2_MODULES, &mod_plan, &mut audited_mod),
                    (SUB_G2_REPLACEMENTS, &repl_plan, &mut audited_repl),
                ] {
                    g7_counts.expected += 1;
                    g7_counts.executed += 1;
                    let Some(&sub) = subs_by_name.get(sub_name) else {
                        g7_counts.faulted += 1;
                        issues.push(accounting_issue(
                            Some(sub_name),
                            "missing_sub_gate",
                            None,
                            format!("g2_features missing required sub-gate {sub_name}"),
                        ));
                        continue;
                    };
                    g7_counts.compared += 1;
                    sub_gates_verified += 1;
                    *slot = Some(sub);
                    audit_gate_unit(
                        sub_name,
                        Some(sub_name),
                        Some(sub_plan),
                        sub.status,
                        &sub.counts,
                        sub.violations,
                        sub.known_refused,
                        &sub.known_exclusions,
                        &sub.skipped_keys,
                        &sub.metrics,
                        &mut issues,
                    );
                }
                if let Some(m) = audited_mod
                    && m.counts.compared > overall.compared
                {
                    issues.push(accounting_issue(
                        Some(SUB_G2_MODULES),
                        "upstream_propagation_violation",
                        None,
                        format!(
                            "g2_module_features compared {} > overall.compared {}",
                            m.counts.compared, overall.compared
                        ),
                    ));
                }
                if let (Some(m), Some(r)) = (audited_mod, audited_repl) {
                    check_sub_gate_sum(req_gate.as_str(), &g.counts, &m.counts, &r.counts, &mut issues);
                }
                for (&name, &sub) in &subs_by_name {
                    if name != SUB_G2_MODULES && name != SUB_G2_REPLACEMENTS {
                        issues.push(accounting_issue(
                            Some(name),
                            "unexpected_sub_gate",
                            None,
                            format!("g2_features has unexpected sub-gate {name:?}"),
                        ));
                        audit_gate_unit(
                            name,
                            Some(name),
                            None,
                            sub.status,
                            &sub.counts,
                            sub.violations,
                            sub.known_refused,
                            &sub.known_exclusions,
                            &sub.skipped_keys,
                            &sub.metrics,
                            &mut issues,
                        );
                    }
                }
            }
            GateId::G3Decoder => {
                audit_gate_unit(
                    req_gate.as_str(),
                    Some(req_gate.as_str()),
                    Some(&plan.g3_decoder),
                    g.status,
                    &g.counts,
                    g.violations,
                    g.known_refused,
                    &g.known_exclusions,
                    &g.skipped_keys,
                    &g.metrics,
                    &mut issues,
                );
                g7_counts.expected += 1;
                g7_counts.executed += 1;
                if let Some(&sub) = subs_by_name.get(SUB_G3_LLVM) {
                    g7_counts.compared += 1;
                    sub_gates_verified += 1;
                    audit_gate_unit(
                        SUB_G3_LLVM,
                        Some(SUB_G3_LLVM),
                        None,
                        sub.status,
                        &sub.counts,
                        sub.violations,
                        sub.known_refused,
                        &sub.known_exclusions,
                        &sub.skipped_keys,
                        &sub.metrics,
                        &mut issues,
                    );
                    if !plan.g3_decoder.expected_keys.is_empty() && sub.counts.expected == 0 {
                        issues.push(accounting_issue(
                            Some(SUB_G3_LLVM),
                            "empty_llvm_witness_set",
                            None,
                            "g3_llvm_witnesses expected 0 witnesses for non-empty corpus",
                        ));
                    }
                } else {
                    g7_counts.faulted += 1;
                    issues.push(accounting_issue(
                        Some(SUB_G3_LLVM),
                        "missing_sub_gate",
                        None,
                        "g3_decoder missing required sub-gate g3_llvm_witnesses",
                    ));
                }
                if let Some(&sub) = subs_by_name.get(SUB_G3_NATIVE) {
                    g7_counts.expected += 1;
                    g7_counts.executed += 1;
                    g7_counts.compared += 1;
                    sub_gates_verified += 1;
                    audit_gate_unit(
                        SUB_G3_NATIVE,
                        Some(SUB_G3_NATIVE),
                        Some(&plan.g3_decoder),
                        sub.status,
                        &sub.counts,
                        sub.violations,
                        sub.known_refused,
                        &sub.known_exclusions,
                        &sub.skipped_keys,
                        &sub.metrics,
                        &mut issues,
                    );
                }
                for (&name, &sub) in &subs_by_name {
                    if name != SUB_G3_LLVM && name != SUB_G3_NATIVE {
                        issues.push(accounting_issue(
                            Some(name),
                            "unexpected_sub_gate",
                            None,
                            format!("g3_decoder has unexpected sub-gate {name:?}"),
                        ));
                        audit_gate_unit(
                            name,
                            Some(name),
                            None,
                            sub.status,
                            &sub.counts,
                            sub.violations,
                            sub.known_refused,
                            &sub.known_exclusions,
                            &sub.skipped_keys,
                            &sub.metrics,
                            &mut issues,
                        );
                    }
                }
            }
            GateId::G4Live => {
                audit_gate_unit(
                    req_gate.as_str(),
                    Some(req_gate.as_str()),
                    Some(&plan.g4_live),
                    g.status,
                    &g.counts,
                    g.violations,
                    g.known_refused,
                    &g.known_exclusions,
                    &g.skipped_keys,
                    &g.metrics,
                    &mut issues,
                );
                for (&name, &sub) in &subs_by_name {
                    issues.push(accounting_issue(
                        Some(name),
                        "unexpected_sub_gate",
                        None,
                        format!("g4_live has unexpected sub-gate {name:?}"),
                    ));
                    audit_gate_unit(
                        name,
                        Some(name),
                        None,
                        sub.status,
                        &sub.counts,
                        sub.violations,
                        sub.known_refused,
                        &sub.known_exclusions,
                        &sub.skipped_keys,
                        &sub.metrics,
                        &mut issues,
                    );
                }
            }
            GateId::G5Budgets => {
                audit_gate_unit(
                    req_gate.as_str(),
                    Some(req_gate.as_str()),
                    Some(&plan.g5_budgets),
                    g.status,
                    &g.counts,
                    g.violations,
                    g.known_refused,
                    &g.known_exclusions,
                    &g.skipped_keys,
                    &g.metrics,
                    &mut issues,
                );
                if g.counts.compared > overall.compared {
                    issues.push(accounting_issue(
                        Some(req_gate.as_str()),
                        "upstream_propagation_violation",
                        None,
                        format!(
                            "g5_budgets compared {} > overall.compared {}",
                            g.counts.compared, overall.compared
                        ),
                    ));
                }
                for (&name, &sub) in &subs_by_name {
                    if name != crate::budgets::SUB_G5_V2_BYTES && name != crate::budgets::SUB_G5_P07_WITNESS {
                        issues.push(accounting_issue(
                            Some(name),
                            "unexpected_sub_gate",
                            None,
                            format!("g5_budgets has unexpected sub-gate {name:?}"),
                        ));
                    }
                    audit_gate_unit(
                        name,
                        Some(name),
                        None,
                        sub.status,
                        &sub.counts,
                        sub.violations,
                        sub.known_refused,
                        &sub.known_exclusions,
                        &sub.skipped_keys,
                        &sub.metrics,
                        &mut issues,
                    );
                }
            }
            GateId::G6Ledger => {
                audit_gate_unit(
                    req_gate.as_str(),
                    Some(req_gate.as_str()),
                    Some(&plan.g6_ledger),
                    g.status,
                    &g.counts,
                    g.violations,
                    g.known_refused,
                    &g.known_exclusions,
                    &g.skipped_keys,
                    &g.metrics,
                    &mut issues,
                );
                for (&name, &sub) in &subs_by_name {
                    issues.push(accounting_issue(
                        Some(name),
                        "unexpected_sub_gate",
                        None,
                        format!("g6_ledger has unexpected sub-gate {name:?}"),
                    ));
                    audit_gate_unit(
                        name,
                        Some(name),
                        None,
                        sub.status,
                        &sub.counts,
                        sub.violations,
                        sub.known_refused,
                        &sub.known_exclusions,
                        &sub.skipped_keys,
                        &sub.metrics,
                        &mut issues,
                    );
                }
            }
            GateId::G7Accounting => unreachable!(),
        }
    }

    sort_issues_deterministic(&mut issues);
    let error_count = issues.iter().filter(|i| i.severity == Severity::Error).count() as u64;
    let status = if error_count == 0 && g7_counts.faulted == 0 && g7_counts.balanced() {
        GateStatus::Pass
    } else {
        GateStatus::Fail
    };
    let mut metrics = BTreeMap::new();
    metrics.insert("gates_verified".to_string(), json!(gates_verified));
    metrics.insert("sub_gates_verified".to_string(), json!(sub_gates_verified));
    metrics.insert("validator_waves_verified".to_string(), json!(validator_audit.len()));
    metrics.insert("corpus_audit_issues".to_string(), json!(corpus_audit_issues.len()));

    let report = GateReport {
        gate: GateId::G7Accounting,
        status,
        counts: g7_counts,
        violations: error_count,
        known_refused: 0,
        known_exclusions: Vec::new(),
        skipped_keys: Vec::new(),
        sub_gates: Vec::new(),
        metrics,
    };
    (report, issues)
}

pub fn verify_accounting(
    plan: &Plan,
    overall: &Counts6,
    overall_known_refused: u64,
    gates: &[GateReport],
    validator_audit: &[ValidatorAudit],
    corpus_audit_issues: &[Issue],
) -> (GateReport, Vec<Issue>) {
    verify_accounting_inner(
        plan,
        overall,
        overall_known_refused,
        gates,
        validator_audit,
        corpus_audit_issues,
        false,
    )
}

pub fn verify_accounting_capture(
    plan: &Plan,
    overall: &Counts6,
    gates: &[GateReport],
    validator_audit: &[ValidatorAudit],
    corpus_audit_issues: &[Issue],
) -> (GateReport, Vec<Issue>) {
    verify_accounting_inner(
        plan,
        overall,
        overall.refused,
        gates,
        validator_audit,
        corpus_audit_issues,
        true,
    )
}

pub fn render_report_json(report: &ParityReport) -> Result<String, String> {
    if report.schema != PARITY_SCHEMA_VERSION {
        return Err(format!(
            "unexpected parity report schema {:?}, expected {:?}",
            report.schema, PARITY_SCHEMA_VERSION
        ));
    }
    let mut canonical = report.clone();
    canonical.validator_audit.sort_by_key(|a| a.wave);
    canonical.gates.sort_by_key(|g| g.gate);
    for g in &mut canonical.gates {
        g.known_exclusions.sort();
        g.skipped_keys.sort();
        g.sub_gates.sort_by(|a, b| a.name.cmp(&b.name));
        for sub in &mut g.sub_gates {
            sub.known_exclusions.sort();
            sub.skipped_keys.sort();
        }
    }
    sort_issues_deterministic(&mut canonical.issues);
    let mut rendered = serde_json::to_string_pretty(&canonical)
        .map_err(|e| format!("failed to serialize parity report JSON: {e}"))?;
    rendered.push('\n');
    Ok(rendered)
}

fn status_label(status: GateStatus) -> &'static str {
    match status {
        GateStatus::Pass => "PASS",
        GateStatus::Fail => "FAIL",
    }
}

fn format_counts_line(
    counts: &Counts6,
    known_refused: u64,
    known_exclusions: usize,
    violations: u64,
) -> String {
    format!(
        "expected={} executed={} compared={} refused={} (known={}) faulted={} skipped={} (known_excl={}) violations={}",
        counts.expected,
        counts.executed,
        counts.compared,
        counts.refused,
        known_refused,
        counts.faulted,
        counts.skipped,
        known_exclusions,
        violations
    )
}

pub fn render_report_human(report: &ParityReport, max_print: usize) -> String {
    let mut out = String::new();
    if let Some(ref pf) = report.partial_filter {
        let _ = writeln!(out, "{}", format_partial_banner(pf));
    }
    let short_sha: &str = report.corpus_sha256.get(..16).unwrap_or(&report.corpus_sha256);
    if report.certifying {
        let _ = writeln!(
            out,
            "parity {} {} (schema={}, corpus={} {}B sha256={})",
            report.mode,
            status_label(report.status),
            report.schema,
            report.corpus_path,
            report.corpus_bytes,
            short_sha
        );
    } else {
        let _ = writeln!(
            out,
            "parity {} {} (certifying=false, schema={}, corpus={} {}B sha256={})",
            report.mode,
            status_label(report.status),
            report.schema,
            report.corpus_path,
            report.corpus_bytes,
            short_sha
        );
    }

    if !report.profile_ids.is_empty() {
        let profiles: Vec<String> =
            report.profile_ids.iter().map(|(w, id)| format!("w{w}={id}")).collect();
        let _ = writeln!(out, "profiles: {}", profiles.join(", "));
    }

    let _ = writeln!(
        out,
        "overall: {}",
        format_counts_line(&report.overall, report.overall_known_refused, 0, report.overall_violations)
    );

    let mut audits = report.validator_audit.clone();
    audits.sort_by_key(|a| a.wave);
    for a in &audits {
        let _ = writeln!(
            out,
            "validator w{} ({}, backend={}): emitted={} in_process={} cli_fallback={} cli_explicit={} failures={}",
            a.wave,
            a.target_env,
            a.backend,
            a.emitted,
            a.in_process_delta,
            a.cli_fallback_delta,
            a.cli_explicit_delta,
            a.failures
        );
    }

    let mut gates = report.gates.clone();
    gates.sort_by_key(|g| g.gate);
    for g in &gates {
        let _ = writeln!(
            out,
            "  {} {}: {}",
            status_label(g.status),
            g.gate.as_str(),
            format_counts_line(&g.counts, g.known_refused, g.known_exclusions.len(), g.violations)
        );
        let mut subs = g.sub_gates.clone();
        subs.sort_by(|a, b| a.name.cmp(&b.name));
        for sub in &subs {
            let _ = writeln!(
                out,
                "    {} {}: {}",
                status_label(sub.status),
                sub.name,
                format_counts_line(
                    &sub.counts,
                    sub.known_refused,
                    sub.known_exclusions.len(),
                    sub.violations
                )
            );
        }
    }

    if !report.runtime_obligations.is_empty() {
        let _ = writeln!(out, "runtime obligations (Layer 2):");
        for note in &report.runtime_obligations {
            let _ = writeln!(out, "  - {note}");
        }
    }

    let mut sorted_issues = report.issues.clone();
    sort_issues_deterministic(&mut sorted_issues);
    let blocking: Vec<&Issue> =
        sorted_issues.iter().filter(|i| i.severity == Severity::Error).collect();
    if !blocking.is_empty() {
        let _ = writeln!(out, "blocking issues: {}", blocking.len());
        for issue in blocking.iter().take(max_print) {
            let mut scope = issue.gate.as_str().to_string();
            if let Some(sub) = &issue.sub_gate
                && sub != issue.gate.as_str()
            {
                let _ = write!(scope, "/{sub}");
            }
            let _ = write!(out, "  FAIL [{scope}] {}", issue.code);
            if let Some(key) = &issue.key {
                let _ = write!(out, " key={key}");
            }
            if let Some(wave) = issue.wave {
                let _ = write!(out, " w{wave}");
            }
            if let Some(stage) = issue.stage {
                let _ = write!(out, " {}", stage_name(stage));
            }
            let _ = writeln!(out, ": {}", issue.message);
        }
        if blocking.len() > max_print {
            let _ = writeln!(
                out,
                "  ... {} more blocking issue(s) not shown (raise --max-print; full list in --json)",
                blocking.len() - max_print
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parity::{
        CorpusExpectation, F76LedgerEntry, FAULT_LEDGER_SCHEMA_VERSION, FeatureProfile,
        LIVE_SCHEMA_VERSION, LiveEntry, LiveTag, ModuleKey,
        PARITY_BASELINE_SCHEMA_VERSION, PinnedReplacement, RefusalInfo, RefusalLedgerEntry,
        ReplacementArtifact, ReplacementPolicy, SubgroupOps,
    };
    use std::path::PathBuf;

    fn sid(title_be: u64, digest_le: u64) -> ShaderId {
        ShaderId { title_be, digest_le }
    }

    fn test_profile(wave: u32) -> FeatureProfile {
        FeatureProfile {
            id: format!("linux-w{wave}-v1"),
            kind: "static_offline_profile".into(),
            host_wave: wave,
            target_spirv_env: "vulkan1.3".into(),
            geometry_shader: true,
            tessellation_point_size: false,
            geometry_point_size: false,
            shader_int64: true,
            shader_int16: true,
            shader_int8: true,
            shader_float16: true,
            shader_float64: false,
            shader_image_gather_extended: true,
            shader_storage_image_multisample: true,
            shader_uniform_buffer_array_dynamic_indexing: false,
            shader_sampled_image_array_dynamic_indexing: true,
            shader_storage_buffer_array_dynamic_indexing: true,
            shader_storage_image_array_dynamic_indexing: true,
            shader_clip_distance: true,
            shader_cull_distance: true,
            image_cube_array: true,
            sample_rate_shading: true,
            shader_resource_min_lod: true,
            shader_storage_image_extended_formats: true,
            interpolation_function: true,
            storage_buffer_16bit: true,
            uniform_and_storage_buffer_16bit: true,
            storage_buffer_8bit: true,
            uniform_and_storage_buffer_8bit: true,
            multi_viewport: true,
            shader_output_layer: true,
            shader_output_viewport_index: true,
            shader_draw_parameters: true,
            shader_signed_zero_inf_nan_preserve_float32: true,
            shader_rounding_mode_rte_float32: true,
            shader_buffer_int64_atomics: true,
            shader_shared_int64_atomics: true,
            shader_image_int64_atomics: true,
            storage_image_read_without_format: true,
            storage_image_write_without_format: true,
            subgroup_stages: vec![HwStage::Vs, HwStage::Ps, HwStage::Ms, HwStage::Cs],
            subgroup_ops: SubgroupOps {
                basic: true,
                vote: true,
                arithmetic: true,
                ballot: true,
                shuffle: true,
                shuffle_relative: true,
                quad: true,
                clustered: true,
            },
            subgroup_size_control: true,
            compute_full_subgroups: true,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_workgroup_subgroups: 32,
            required_subgroup_size_stages: vec![HwStage::Ps, HwStage::Ms, HwStage::Cs],
            descriptor_indexing: true,
            runtime_descriptor_array: true,
            shader_uniform_texel_buffer_array_dynamic_indexing: true,
            shader_storage_texel_buffer_array_dynamic_indexing: true,
            shader_uniform_buffer_array_non_uniform_indexing: false,
            shader_sampled_image_array_non_uniform_indexing: true,
            shader_storage_buffer_array_non_uniform_indexing: true,
            shader_storage_image_array_non_uniform_indexing: true,
            shader_uniform_texel_buffer_array_non_uniform_indexing: true,
            shader_storage_texel_buffer_array_non_uniform_indexing: true,
            vulkan_memory_model: true,
            vulkan_memory_model_device_scope: true,
            buffer_device_address: true,
            maintenance4: true,
            ray_query: true,
            mesh_shader: true,
            fragment_shader_barycentric: true,
            fragment_shader_pixel_interlock: true,
            fragment_shader_sample_interlock: false,
            shader_demote_to_helper_invocation: true,
            shader_stencil_export: false,
            shader_maximal_reconvergence: true,
            shader_quad_control: true,
            shader_subgroup_uniform_control_flow: false,
            compute_derivative_group_quads: true,
            compute_derivative_group_linear: true,
        }
    }

    struct SyntheticFixture {
        plan: Plan,
        overall: Counts6,
        overall_known_refused: u64,
        gates: Vec<GateReport>,
        validator_audit: Vec<ValidatorAudit>,
    }

    fn build_synthetic_fixture() -> SyntheticFixture {
        let rt_hashes = [0x1001u64, 0x1002, 0x1003, 0x1004];
        let normal_repl = 0x2001u64;
        let regular_hash = 0x3001u64;
        let corpus_ids = vec![
            sid(rt_hashes[0], 1),
            sid(rt_hashes[1], 2),
            sid(rt_hashes[2], 3),
            sid(rt_hashes[3], 4),
            sid(normal_repl, 5),
            sid(regular_hash, 6),
        ];

        let mut pinned_active: Vec<PinnedReplacement> = rt_hashes
            .iter()
            .map(|&h| PinnedReplacement {
                title_be: h,
                stage: HwStage::Cs,
                expect_views: true,
                expect_interface: true,
                is_rt_refusal: true,
            })
            .collect();
        pinned_active.push(PinnedReplacement {
            title_be: normal_repl,
            stage: HwStage::Cs,
            expect_views: false,
            expect_interface: false,
            is_rt_refusal: false,
        });

        let config = ParityBaselineConfig {
            schema: PARITY_BASELINE_SCHEMA_VERSION.to_string(),
            corpus: CorpusExpectation {
                sha256: "a".repeat(64),
                byte_len: 1024,
                unique_shaders: corpus_ids.len() as u64,
                stage_counts: BTreeMap::from([("Cs".to_string(), corpus_ids.len() as u64)]),
                console_wave32: 2,
                console_wave64: 4,
            },
            profiles: vec![test_profile(32), test_profile(64)],
            replacements: ReplacementPolicy {
                expected_active_count: pinned_active.len(),
                allowed_variants: Vec::new(),
                pinned_active: pinned_active.clone(),
            },
        };

        let mut refusals = Vec::new();
        for &h in &rt_hashes {
            for &wave in &PARITY_WAVES {
                refusals.push(RefusalLedgerEntry {
                    title_be: h,
                    stage: HwStage::Cs,
                    wave,
                    variant: "Unsupported".into(),
                    reason: "rt_refusal".into(),
                    offset: 0,
                });
            }
        }
        let ledger = FaultLedger {
            schema: FAULT_LEDGER_SCHEMA_VERSION.to_string(),
            refusals,
            f76: PINNED_F76_HASHES
                .iter()
                .map(|&h| F76LedgerEntry { title_be: h, stage: HwStage::Cs, mimg: Vec::new() })
                .collect(),
        };

        let live_set = LiveSet {
            schema: LIVE_SCHEMA_VERSION.to_string(),
            expected_total: 1,
            expected_live_ps: 0,
            entries: vec![LiveEntry {
                title_be: regular_hash,
                stage: HwStage::Cs,
                tag: LiveTag::CorpusHeapDimsUntyped,
                expected_non_f13_refusal: None,
                note: None,
            }],
        };

        let inv = ReplacementInventory {
            artifacts: pinned_active
                .iter()
                .map(|p| ReplacementArtifact {
                    variant: PRIMARY_REPLACEMENT_VARIANT.to_string(),
                    title_be: p.title_be,
                    stage: p.stage,
                    path: PathBuf::from("dummy.spv"),
                    raw_words: Vec::new(),
                    remapped_words: Vec::new(),
                    heap: false,
                    views: Vec::new(),
                    interface: None,
                    required_static_samplers: Vec::new(),
                    view_map: None,
                    records: Vec::new(),
                })
                .collect(),
            issues: Vec::new(),
        };

        let plan = freeze_plan(&corpus_ids, &config, Some(&ledger), &live_set, Some(&inv));

        let overall_expected = plan.overall.expected_keys.len() as u64;
        let known_ref = plan.overall.pinned_known_refusals.len() as u64;
        let emitted = plan.emitted_modules.len() as u64;
        let overall = Counts6 {
            expected: overall_expected,
            executed: overall_expected,
            compared: emitted,
            refused: known_ref,
            faulted: 0,
            skipped: 0,
        };

        let repl_abi_n = plan.g1_replacement_abi.expected_keys.len() as u64;
        let repl_cmp_n = plan.g1_replacement_vs_native.expected_keys.len() as u64;
        let rt_excl: Vec<String> =
            plan.g1_replacement_vs_native.pinned_known_exclusions.iter().cloned().collect();
        let rt_excl_n = rt_excl.len() as u64;

        let g1 = GateReport {
            gate: GateId::G1Descriptors,
            status: GateStatus::Pass,
            counts: Counts6 {
                expected: emitted,
                executed: emitted,
                compared: emitted,
                refused: 0,
                faulted: 0,
                skipped: 0,
            },
            violations: 0,
            known_refused: 0,
            known_exclusions: Vec::new(),
            skipped_keys: Vec::new(),
            sub_gates: vec![
                SubGateReport {
                    name: SUB_G1_REPL_ABI.to_string(),
                    status: GateStatus::Pass,
                    counts: Counts6 {
                        expected: repl_abi_n,
                        executed: repl_abi_n,
                        compared: repl_abi_n,
                        refused: 0,
                        faulted: 0,
                        skipped: 0,
                    },
                    violations: 0,
                    known_refused: 0,
                    known_exclusions: Vec::new(),
                    skipped_keys: Vec::new(),
                    metrics: BTreeMap::new(),
                },
                SubGateReport {
                    name: SUB_G1_REPL_VS_NATIVE.to_string(),
                    status: GateStatus::Pass,
                    counts: Counts6 {
                        expected: repl_cmp_n,
                        executed: repl_cmp_n - rt_excl_n,
                        compared: repl_cmp_n - rt_excl_n,
                        refused: 0,
                        faulted: 0,
                        skipped: rt_excl_n,
                    },
                    violations: 0,
                    known_refused: 0,
                    known_exclusions: rt_excl.clone(),
                    skipped_keys: rt_excl,
                    metrics: BTreeMap::new(),
                },
            ],
            metrics: BTreeMap::new(),
        };

        let g2_n = plan.g2_features.expected_keys.len() as u64;
        let g2_repl_n = g2_n - emitted;
        let g2 = GateReport {
            gate: GateId::G2Features,
            status: GateStatus::Pass,
            counts: Counts6 {
                expected: g2_n,
                executed: g2_n,
                compared: g2_n,
                refused: 0,
                faulted: 0,
                skipped: 0,
            },
            violations: 0,
            known_refused: 0,
            known_exclusions: Vec::new(),
            skipped_keys: Vec::new(),
            sub_gates: vec![
                SubGateReport {
                    name: SUB_G2_MODULES.to_string(),
                    status: GateStatus::Pass,
                    counts: Counts6 {
                        expected: emitted,
                        executed: emitted,
                        compared: emitted,
                        refused: 0,
                        faulted: 0,
                        skipped: 0,
                    },
                    violations: 0,
                    known_refused: 0,
                    known_exclusions: Vec::new(),
                    skipped_keys: Vec::new(),
                    metrics: BTreeMap::new(),
                },
                SubGateReport {
                    name: SUB_G2_REPLACEMENTS.to_string(),
                    status: GateStatus::Pass,
                    counts: Counts6 {
                        expected: g2_repl_n,
                        executed: g2_repl_n,
                        compared: g2_repl_n,
                        refused: 0,
                        faulted: 0,
                        skipped: 0,
                    },
                    violations: 0,
                    known_refused: 0,
                    known_exclusions: Vec::new(),
                    skipped_keys: Vec::new(),
                    metrics: BTreeMap::new(),
                },
            ],
            metrics: BTreeMap::new(),
        };

        let g3_n = plan.g3_decoder.expected_keys.len() as u64;
        let g3 = GateReport {
            gate: GateId::G3Decoder,
            status: GateStatus::Pass,
            counts: Counts6 {
                expected: g3_n,
                executed: g3_n,
                compared: g3_n,
                refused: 0,
                faulted: 0,
                skipped: 0,
            },
            violations: 0,
            known_refused: 0,
            known_exclusions: Vec::new(),
            skipped_keys: Vec::new(),
            sub_gates: vec![SubGateReport {
                name: SUB_G3_LLVM.to_string(),
                status: GateStatus::Pass,
                counts: Counts6 {
                    expected: 12,
                    executed: 12,
                    compared: 12,
                    refused: 0,
                    faulted: 0,
                    skipped: 0,
                },
                violations: 0,
                known_refused: 0,
                known_exclusions: Vec::new(),
                skipped_keys: Vec::new(),
                metrics: BTreeMap::new(),
            }],
            metrics: BTreeMap::new(),
        };

        let g4_n = plan.g4_live.expected_keys.len() as u64;
        let g4 = GateReport {
            gate: GateId::G4Live,
            status: GateStatus::Pass,
            counts: Counts6 {
                expected: g4_n,
                executed: g4_n,
                compared: g4_n,
                refused: 0,
                faulted: 0,
                skipped: 0,
            },
            violations: 0,
            known_refused: 0,
            known_exclusions: Vec::new(),
            skipped_keys: Vec::new(),
            sub_gates: Vec::new(),
            metrics: BTreeMap::new(),
        };

        let g5_n = plan.g5_budgets.expected_keys.len() as u64;
        let g5 = GateReport {
            gate: GateId::G5Budgets,
            status: GateStatus::Pass,
            counts: Counts6 {
                expected: g5_n,
                executed: g5_n,
                compared: g5_n,
                refused: 0,
                faulted: 0,
                skipped: 0,
            },
            violations: 0,
            known_refused: 0,
            known_exclusions: Vec::new(),
            skipped_keys: Vec::new(),
            sub_gates: Vec::new(),
            metrics: BTreeMap::new(),
        };

        let g6_n = plan.g6_ledger.expected_keys.len() as u64;
        let g6 = GateReport {
            gate: GateId::G6Ledger,
            status: GateStatus::Pass,
            counts: Counts6 {
                expected: g6_n,
                executed: g6_n,
                compared: g6_n - known_ref,
                refused: known_ref,
                faulted: 0,
                skipped: 0,
            },
            violations: 0,
            known_refused: known_ref,
            known_exclusions: Vec::new(),
            skipped_keys: Vec::new(),
            sub_gates: Vec::new(),
            metrics: BTreeMap::new(),
        };

        let validator_audit = vec![
            ValidatorAudit {
                wave: 32,
                target_env: "vulkan1.3".into(),
                backend: "in_process".into(),
                emitted: emitted / 2,
                in_process_delta: emitted / 2,
                cli_fallback_delta: 0,
                cli_explicit_delta: 0,
                failures: 0,
            },
            ValidatorAudit {
                wave: 64,
                target_env: "vulkan1.3".into(),
                backend: "in_process".into(),
                emitted: emitted / 2,
                in_process_delta: emitted / 2,
                cli_fallback_delta: 0,
                cli_explicit_delta: 0,
                failures: 0,
            },
        ];

        SyntheticFixture {
            plan,
            overall,
            overall_known_refused: known_ref,
            gates: vec![g1, g2, g3, g4, g5, g6],
            validator_audit,
        }
    }

    #[test]
    fn balanced_matrix_with_exact_pinned_rt_exclusions_passes_and_round_trips_json() {
        let fx = build_synthetic_fixture();
        assert_eq!(fx.plan.overall.expected_keys.len(), 12);
        assert_eq!(fx.plan.emitted_modules.len(), 4);
        assert_eq!(fx.plan.g1_replacement_vs_native.pinned_known_exclusions.len(), 8);

        let (g7, issues) = verify_accounting(
            &fx.plan,
            &fx.overall,
            fx.overall_known_refused,
            &fx.gates,
            &fx.validator_audit,
            &[],
        );
        assert_eq!(g7.status, GateStatus::Pass, "unexpected issues: {issues:?}");
        assert!(issues.is_empty());
        assert!(g7.counts.balanced());

        let mut all_gates = fx.gates.clone();
        all_gates.push(g7);
        let report = ParityReport {
            schema: PARITY_SCHEMA_VERSION.to_string(),
            mode: "check".to_string(),
            certifying: true,
            partial_filter: None,
            compiler: vesuvite_shader::CompilerProvenance::V2,
            status: GateStatus::Pass,
            corpus_path: "synthetic.bin".to_string(),
            corpus_sha256: "a".repeat(64),
            corpus_bytes: 1024,
            profile_ids: BTreeMap::from([
                (32, "linux-w32-v1".into()),
                (64, "linux-w64-v1".into()),
            ]),
            overall: fx.overall,
            overall_violations: 0,
            overall_known_refused: fx.overall_known_refused,
            validator_audit: fx.validator_audit.clone(),
            gates: all_gates,
            issues: Vec::new(),
            runtime_obligations: vec!["VkFormat compatibility verified in Layer 2".into()],
        };
        let json_a = render_report_json(&report).expect("json");
        let mut reversed = report.clone();
        reversed.gates.reverse();
        reversed.validator_audit.reverse();
        let json_b = render_report_json(&reversed).expect("json");
        assert_eq!(json_a, json_b, "JSON output must be byte-for-byte deterministic");
        let parsed: ParityReport = serde_json::from_str(&json_a).expect("round-trip");
        assert_eq!(parsed, report);

        let human = render_report_human(&report, 10);
        assert!(human.contains("parity check PASS"));
        assert!(human.contains("g1_replacement_vs_native"));
        assert!(human.contains("known_excl=8"));
    }

    #[test]
    fn extra_upstream_blocked_comparison_in_g1_replacement_vs_native_fails_closed() {
        let mut fx = build_synthetic_fixture();
        let extra_key = repl_cmp_key(PRIMARY_REPLACEMENT_VARIANT, 0x2001, HwStage::Cs, 32);
        let sub = fx.gates[0]
            .sub_gates
            .iter_mut()
            .find(|s| s.name == SUB_G1_REPL_VS_NATIVE)
            .expect("sub gate");
        sub.counts.executed -= 1;
        sub.counts.compared -= 1;
        sub.counts.skipped += 1;
        sub.skipped_keys.push(extra_key.clone());
        assert!(sub.counts.balanced());

        let (g7, issues) = verify_accounting(
            &fx.plan,
            &fx.overall,
            fx.overall_known_refused,
            &fx.gates,
            &fx.validator_audit,
            &[],
        );
        assert_eq!(g7.status, GateStatus::Fail);
        assert!(
            issues.iter().any(|i| i.code == "unexpected_skipped" && i.key.as_deref() == Some(&extra_key)),
            "expected unexpected_skipped for {extra_key}, got {issues:?}"
        );
    }

    #[test]
    fn dropped_worker_result_fails_accounting() {
        let mut fx = build_synthetic_fixture();
        fx.overall.executed -= 1;
        fx.overall.compared -= 1;
        assert!(!fx.overall.balanced());

        let (g7, issues) = verify_accounting(
            &fx.plan,
            &fx.overall,
            fx.overall_known_refused,
            &fx.gates,
            &fx.validator_audit,
            &[],
        );
        assert_eq!(g7.status, GateStatus::Fail);
        assert!(
            issues.iter().any(|i| i.code == "overall_expected_imbalance"),
            "expected overall_expected_imbalance, got {issues:?}"
        );
    }

    #[test]
    fn duplicate_key_replacing_missing_key_fails_key_partition_and_accounting() {
        let mut fx = build_synthetic_fixture();
        let keys: Vec<String> = fx.plan.g1_descriptors.expected_keys.iter().cloned().collect();
        assert!(keys.len() >= 2);
        let mut outcomes: Vec<(String, TerminalOutcome)> =
            keys.iter().map(|k| (k.clone(), TerminalOutcome::Compared)).collect();
        outcomes[1] = (keys[0].clone(), TerminalOutcome::Compared);

        let part = reconcile_key_partition(
            GateId::G1Descriptors,
            None,
            &fx.plan.g1_descriptors,
            &outcomes,
        );
        assert_eq!(part.duplicate_keys, vec![keys[0].clone()]);
        assert_eq!(part.missing_keys, vec![keys[1].clone()]);
        assert!(!part.counts.balanced());
        assert!(part.issues.iter().any(|i| i.code == "duplicate_outcome_key"));
        assert!(part.issues.iter().any(|i| i.code == "missing_planned_key"));

        fx.gates[0].counts = part.counts;
        apply_partition_metrics(&mut fx.gates[0].metrics, &part);
        let (g7, issues) = verify_accounting(
            &fx.plan,
            &fx.overall,
            fx.overall_known_refused,
            &fx.gates,
            &fx.validator_audit,
            &[],
        );
        assert_eq!(g7.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "duplicate_outcome_key"));
        assert!(issues.iter().any(|i| i.code == "missing_planned_key"));
    }

    #[test]
    fn unaccounted_skip_fails_accounting() {
        let mut fx = build_synthetic_fixture();
        fx.gates[4].counts.executed -= 1;
        fx.gates[4].counts.compared -= 1;
        fx.gates[4].counts.skipped += 1;
        assert!(fx.gates[4].counts.balanced());
        assert!(fx.gates[4].skipped_keys.is_empty());

        let (g7, issues) = verify_accounting(
            &fx.plan,
            &fx.overall,
            fx.overall_known_refused,
            &fx.gates,
            &fx.validator_audit,
            &[],
        );
        assert_eq!(g7.status, GateStatus::Fail);
        assert!(
            issues.iter().any(|i| i.code == "unaccounted_skip"),
            "expected unaccounted_skip, got {issues:?}"
        );
    }

    #[test]
    fn missing_gate_fails_accounting() {
        let mut fx = build_synthetic_fixture();
        fx.gates.retain(|g| g.gate != GateId::G4Live);

        let (g7, issues) = verify_accounting(
            &fx.plan,
            &fx.overall,
            fx.overall_known_refused,
            &fx.gates,
            &fx.validator_audit,
            &[],
        );
        assert_eq!(g7.status, GateStatus::Fail);
        assert!(g7.counts.balanced());
        assert_eq!(g7.counts.faulted, 1);
        assert!(
            issues.iter().any(|i| i.code == "missing_gate" && i.sub_gate.as_deref() == Some("g4_live")),
            "expected missing_gate for g4_live, got {issues:?}"
        );
    }

    #[test]
    fn cli_fallback_delta_nonzero_fails_accounting() {
        let mut fx = build_synthetic_fixture();
        fx.validator_audit[0].cli_fallback_delta = 1;

        let (g7, issues) = verify_accounting(
            &fx.plan,
            &fx.overall,
            fx.overall_known_refused,
            &fx.gates,
            &fx.validator_audit,
            &[],
        );
        assert_eq!(g7.status, GateStatus::Fail);
        assert!(
            issues.iter().any(|i| i.code == "validator_cli_fallback"),
            "expected validator_cli_fallback, got {issues:?}"
        );
    }

    #[test]
    fn violations_nonzero_with_balanced_counters_fails_closed() {
        let mut fx = build_synthetic_fixture();
        fx.gates[1].violations = 2;
        assert!(fx.gates[1].counts.balanced());

        let (g7, issues) = verify_accounting(
            &fx.plan,
            &fx.overall,
            fx.overall_known_refused,
            &fx.gates,
            &fx.validator_audit,
            &[],
        );
        assert_eq!(g7.status, GateStatus::Fail);
        assert!(
            issues.iter().any(|i| i.code == "gate_violations" && i.sub_gate.as_deref() == Some("g2_features")),
            "expected gate_violations for g2_features, got {issues:?}"
        );
    }

    #[test]
    fn upstream_refusal_propagates_as_skipped_and_fails_downstream_emitted_gate() {
        let fx = build_synthetic_fixture();
        let target_key = fx.plan.emitted_modules.iter().next().expect("key").clone();
        let obs = vec![Observation {
            key: ModuleKey { id: sid(0x2001, 5), wave: 32 },
            stage: Some(HwStage::Cs),
            outcome: Outcome::Refused(RefusalInfo {
                profile_id: "linux-w32-v1".into(),
                variant: "Unsupported".into(),
                reason: "new_refusal".into(),
                offset: 12,
            }),
            descriptor_issues: Vec::new(),
            feature_issues: Vec::new(),
        }];
        let outcomes = build_emitted_gate_outcomes(&fx.plan.g1_descriptors, &obs);
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].0, target_key);
        assert!(matches!(outcomes[0].1, TerminalOutcome::Skipped { .. }));
        let part = reconcile_key_partition(
            GateId::G1Descriptors,
            None,
            &fx.plan.g1_descriptors,
            &outcomes,
        );
        assert!(part.issues.iter().any(|i| i.code == "unexpected_skipped"));
    }

    #[test]
    fn json_keeps_all_issues_while_human_caps_display() {
        let fx = build_synthetic_fixture();
        let many_issues: Vec<Issue> = (0..5)
            .map(|i| accounting_issue(Some("g5_budgets"), "budget_exceeded", Some(format!("mod:{i:016x}:w32")), format!("msg {i}")))
            .collect();
        let report = ParityReport {
            schema: PARITY_SCHEMA_VERSION.to_string(),
            mode: "check".to_string(),
            certifying: true,
            partial_filter: None,
            compiler: vesuvite_shader::CompilerProvenance::V2,
            status: GateStatus::Fail,
            corpus_path: "c.bin".to_string(),
            corpus_sha256: "b".repeat(64),
            corpus_bytes: 512,
            profile_ids: BTreeMap::from([(32, "linux-w32-v1".into())]),
            overall: fx.overall,
            overall_violations: 5,
            overall_known_refused: fx.overall_known_refused,
            validator_audit: fx.validator_audit,
            gates: fx.gates,
            issues: many_issues,
            runtime_obligations: Vec::new(),
        };
        let json = render_report_json(&report).expect("json");
        let parsed: ParityReport = serde_json::from_str(&json).expect("parse");
        assert_eq!(parsed.issues.len(), 5);

        let human = render_report_human(&report, 2);
        assert_eq!(human.matches("  FAIL [").count(), 2);
        assert!(human.contains("... 3 more blocking issue(s) not shown"));
    }

    #[test]
    fn stale_known_exclusion_unlisted_refusal_and_validator_backend_fail_closed() {
        let mut fx = build_synthetic_fixture();
        let sub = fx.gates[0]
            .sub_gates
            .iter_mut()
            .find(|s| s.name == SUB_G1_REPL_VS_NATIVE)
            .expect("sub gate");
        let popped = sub.skipped_keys.pop().expect("rt excl");
        sub.counts.skipped -= 1;
        sub.counts.executed += 1;
        sub.counts.compared += 1;
        assert!(sub.counts.balanced());
        let (g7, issues) = verify_accounting(
            &fx.plan,
            &fx.overall,
            fx.overall_known_refused,
            &fx.gates,
            &fx.validator_audit,
            &[],
        );
        assert_eq!(g7.status, GateStatus::Fail);
        assert!(
            issues.iter().any(|i| i.code == "stale_known_exclusion" && i.key.as_deref() == Some(&popped)),
            "expected stale_known_exclusion for {popped}, got {issues:?}"
        );

        let mut fx2 = build_synthetic_fixture();
        fx2.overall.compared -= 1;
        fx2.overall.refused += 1;
        assert!(fx2.overall.balanced());
        let (g7_ref, issues_ref) = verify_accounting(
            &fx2.plan,
            &fx2.overall,
            fx2.overall_known_refused,
            &fx2.gates,
            &fx2.validator_audit,
            &[],
        );
        assert_eq!(g7_ref.status, GateStatus::Fail);
        assert!(issues_ref.iter().any(|i| i.code == "overall_unaccounted_refusals"));

        let mut fx3 = build_synthetic_fixture();
        fx3.validator_audit[0].backend = "cli_fallback".into();
        fx3.validator_audit[0].target_env = "vulkan1.4".into();
        fx3.validator_audit[1].in_process_delta = 0;
        let corpus_issue = accounting_issue(None, "corpus_sha256_mismatch", None, "bad sha256");
        let (g7_val, issues_val) = verify_accounting(
            &fx3.plan,
            &fx3.overall,
            fx3.overall_known_refused,
            &fx3.gates,
            &fx3.validator_audit,
            &[corpus_issue],
        );
        assert_eq!(g7_val.status, GateStatus::Fail);
        assert!(issues_val.iter().any(|i| i.code == "validator_backend_not_in_process"));
        assert!(issues_val.iter().any(|i| i.code == "validator_wrong_target_env"));
        assert!(issues_val.iter().any(|i| i.code == "validator_inproc_count_mismatch"));
        assert!(issues_val.iter().any(|i| i.code == "corpus_sha256_mismatch"));
    }

    #[test]
    fn capture_mode_plans_all_attempts_without_consuming_ledger() {
        let corpus_ids = vec![sid(0x1001, 1), sid(0x2001, 2)];
        let config = ParityBaselineConfig {
            schema: PARITY_BASELINE_SCHEMA_VERSION.to_string(),
            corpus: CorpusExpectation {
                sha256: "a".repeat(64),
                byte_len: 100,
                unique_shaders: 2,
                stage_counts: BTreeMap::from([("Cs".to_string(), 2)]),
                console_wave32: 1,
                console_wave64: 1,
            },
            profiles: vec![test_profile(32), test_profile(64)],
            replacements: ReplacementPolicy {
                expected_active_count: 0,
                allowed_variants: Vec::new(),
                pinned_active: Vec::new(),
            },
        };
        let live_set = LiveSet {
            schema: LIVE_SCHEMA_VERSION.to_string(),
            expected_total: 1,
            expected_live_ps: 0,
            entries: vec![LiveEntry {
                title_be: 0x2001,
                stage: HwStage::Cs,
                tag: LiveTag::CorpusHeapDimsUntyped,
                expected_non_f13_refusal: None,
                note: None,
            }],
        };
        let plan = freeze_plan(&corpus_ids, &config, None, &live_set, None);
        assert_eq!(plan.overall.expected_keys.len(), 4);
        assert!(plan.overall.pinned_known_refusals.is_empty());
        assert_eq!(plan.emitted_modules.len(), 4);
        assert_eq!(plan.g1_descriptors.expected_keys.len(), 4);

        let overall = Counts6 {
            expected: 4,
            executed: 4,
            compared: 2,
            refused: 2,
            faulted: 0,
            skipped: 0,
        };
        let gates = vec![
            GateReport {
                gate: GateId::G1Descriptors,
                status: GateStatus::Pass,
                counts: Counts6 { expected: 2, executed: 2, compared: 2, refused: 0, faulted: 0, skipped: 0 },
                violations: 0,
                known_refused: 0,
                known_exclusions: Vec::new(),
                skipped_keys: Vec::new(),
                sub_gates: Vec::new(),
                metrics: BTreeMap::new(),
            },
            GateReport {
                gate: GateId::G2Features,
                status: GateStatus::Pass,
                counts: Counts6 { expected: 2, executed: 2, compared: 2, refused: 0, faulted: 0, skipped: 0 },
                violations: 0,
                known_refused: 0,
                known_exclusions: Vec::new(),
                skipped_keys: Vec::new(),
                sub_gates: vec![
                    SubGateReport {
                        name: SUB_G2_MODULES.to_string(),
                        status: GateStatus::Pass,
                        counts: Counts6 { expected: 2, executed: 2, compared: 2, refused: 0, faulted: 0, skipped: 0 },
                        violations: 0,
                        known_refused: 0,
                        known_exclusions: Vec::new(),
                        skipped_keys: Vec::new(),
                        metrics: BTreeMap::new(),
                    },
                    SubGateReport {
                        name: SUB_G2_REPLACEMENTS.to_string(),
                        status: GateStatus::Pass,
                        counts: Counts6::default(),
                        violations: 0,
                        known_refused: 0,
                        known_exclusions: Vec::new(),
                        skipped_keys: Vec::new(),
                        metrics: BTreeMap::new(),
                    },
                ],
                metrics: BTreeMap::new(),
            },
            GateReport {
                gate: GateId::G3Decoder,
                status: GateStatus::Pass,
                counts: Counts6 { expected: 2, executed: 2, compared: 2, refused: 0, faulted: 0, skipped: 0 },
                violations: 0,
                known_refused: 0,
                known_exclusions: Vec::new(),
                skipped_keys: Vec::new(),
                sub_gates: vec![SubGateReport {
                    name: SUB_G3_LLVM.to_string(),
                    status: GateStatus::Pass,
                    counts: Counts6 { expected: 4, executed: 4, compared: 4, refused: 0, faulted: 0, skipped: 0 },
                    violations: 0,
                    known_refused: 0,
                    known_exclusions: Vec::new(),
                    skipped_keys: Vec::new(),
                    metrics: BTreeMap::new(),
                }],
                metrics: BTreeMap::new(),
            },
            GateReport {
                gate: GateId::G4Live,
                status: GateStatus::Pass,
                counts: Counts6 { expected: 2, executed: 2, compared: 2, refused: 0, faulted: 0, skipped: 0 },
                violations: 0,
                known_refused: 0,
                known_exclusions: Vec::new(),
                skipped_keys: Vec::new(),
                sub_gates: Vec::new(),
                metrics: BTreeMap::new(),
            },
        ];
        let val = vec![
            ValidatorAudit {
                wave: 32,
                target_env: "vulkan1.3".into(),
                backend: "in_process".into(),
                emitted: 1,
                in_process_delta: 1,
                cli_fallback_delta: 0,
                cli_explicit_delta: 0,
                failures: 0,
            },
            ValidatorAudit {
                wave: 64,
                target_env: "vulkan1.3".into(),
                backend: "in_process".into(),
                emitted: 1,
                in_process_delta: 1,
                cli_fallback_delta: 0,
                cli_explicit_delta: 0,
                failures: 0,
            },
        ];
        let (g7, issues) = verify_accounting_capture(&plan, &overall, &gates, &val, &[]);
        assert_eq!(g7.status, GateStatus::Pass, "unexpected capture issues: {issues:?}");

        let transport_err = accounting_issue(
            Some("worker_pool"),
            "worker_spawn_failed",
            None,
            "wave 32: cannot spawn worker: EAGAIN",
        );
        let (g7_bad, bad_issues) =
            verify_accounting_capture(&plan, &overall, &gates, &val, &[transport_err]);
        assert_eq!(g7_bad.status, GateStatus::Fail);
        assert!(bad_issues.iter().any(|i| i.code == "worker_spawn_failed"));
    }

    #[test]
    fn transport_issues_fail_closed_in_verify_accounting() {
        let fx = build_synthetic_fixture();
        for code in [
            "worker_spawn_failed",
            "duplicate_worker_result",
            "out_of_range_worker_result",
        ] {
            let issue = accounting_issue(Some("worker_pool"), code, None, format!("injected {code}"));
            let (g7, issues) = verify_accounting(
                &fx.plan,
                &fx.overall,
                fx.overall_known_refused,
                &fx.gates,
                &fx.validator_audit,
                &[issue],
            );
            assert_eq!(g7.status, GateStatus::Fail, "expected Fail for {code}");
            assert!(
                issues.iter().any(|i| i.code == code),
                "expected {code} in returned issues, got {issues:?}"
            );
        }
    }

    #[test]
    fn rt_refusal_missing_interface_or_not_in_ledger_fails_closed() {
        let rt_hash = 0x1001u64;
        let corpus_ids = vec![sid(rt_hash, 1), sid(0x3001, 2)];
        let make_config = |expect_interface: bool| ParityBaselineConfig {
            schema: PARITY_BASELINE_SCHEMA_VERSION.to_string(),
            corpus: CorpusExpectation {
                sha256: "a".repeat(64),
                byte_len: 256,
                unique_shaders: 2,
                stage_counts: BTreeMap::from([("Cs".to_string(), 2)]),
                console_wave32: 1,
                console_wave64: 1,
            },
            profiles: vec![test_profile(32), test_profile(64)],
            replacements: ReplacementPolicy {
                expected_active_count: 1,
                allowed_variants: Vec::new(),
                pinned_active: vec![PinnedReplacement {
                    title_be: rt_hash,
                    stage: HwStage::Cs,
                    expect_views: true,
                    expect_interface,
                    is_rt_refusal: true,
                }],
            },
        };
        let live_set = LiveSet {
            schema: LIVE_SCHEMA_VERSION.to_string(),
            expected_total: 1,
            expected_live_ps: 0,
            entries: vec![LiveEntry {
                title_be: 0x3001,
                stage: HwStage::Cs,
                tag: LiveTag::CorpusHeapDimsUntyped,
                expected_non_f13_refusal: None,
                note: None,
            }],
        };
        let bilateral_ledger = FaultLedger {
            schema: FAULT_LEDGER_SCHEMA_VERSION.to_string(),
            refusals: PARITY_WAVES
                .iter()
                .map(|&wave| RefusalLedgerEntry {
                    title_be: rt_hash,
                    stage: HwStage::Cs,
                    wave,
                    variant: "Unsupported".into(),
                    reason: "rt_refusal".into(),
                    offset: 0,
                })
                .collect(),
            f76: Vec::new(),
        };
        let one_wave_ledger = FaultLedger {
            schema: FAULT_LEDGER_SCHEMA_VERSION.to_string(),
            refusals: vec![bilateral_ledger.refusals[0].clone()],
            f76: Vec::new(),
        };

        let valid_cfg = make_config(true);
        assert!(audit_rt_refusal_policy(&valid_cfg, Some(&bilateral_ledger)).is_empty());

        let no_iface_cfg = make_config(false);
        let no_iface_issues = audit_rt_refusal_policy(&no_iface_cfg, Some(&bilateral_ledger));
        assert!(
            no_iface_issues.iter().any(|i| i.code == "rt_refusal_missing_interface"),
            "expected rt_refusal_missing_interface, got {no_iface_issues:?}"
        );
        let no_iface_plan =
            freeze_plan(&corpus_ids, &no_iface_cfg, Some(&bilateral_ledger), &live_set, None);
        assert!(no_iface_plan.g1_replacement_vs_native.pinned_known_exclusions.is_empty());

        let fx = build_synthetic_fixture();
        let (g7_iface, issues_iface) = verify_accounting(
            &fx.plan,
            &fx.overall,
            fx.overall_known_refused,
            &fx.gates,
            &fx.validator_audit,
            &no_iface_issues,
        );
        assert_eq!(g7_iface.status, GateStatus::Fail);
        assert!(issues_iface.iter().any(|i| i.code == "rt_refusal_missing_interface"));

        let missing_w64_issues = audit_rt_refusal_policy(&valid_cfg, Some(&one_wave_ledger));
        assert!(
            missing_w64_issues
                .iter()
                .any(|i| i.code == "rt_refusal_not_in_ledger" && i.wave == Some(64)),
            "expected rt_refusal_not_in_ledger for w64, got {missing_w64_issues:?}"
        );
        let one_wave_plan =
            freeze_plan(&corpus_ids, &valid_cfg, Some(&one_wave_ledger), &live_set, None);
        assert!(one_wave_plan.g1_replacement_vs_native.pinned_known_exclusions.is_empty());

        let (g7_led, issues_led) = verify_accounting(
            &fx.plan,
            &fx.overall,
            fx.overall_known_refused,
            &fx.gates,
            &fx.validator_audit,
            &missing_w64_issues,
        );
        assert_eq!(g7_led.status, GateStatus::Fail);
        assert!(issues_led.iter().any(|i| i.code == "rt_refusal_not_in_ledger"));

        let mut forged_fx = build_synthetic_fixture();
        let forged_hash = 0x2001u64;
        for wave in PARITY_WAVES {
            forged_fx
                .plan
                .g1_replacement_vs_native
                .pinned_known_exclusions
                .insert(repl_cmp_key(PRIMARY_REPLACEMENT_VARIANT, forged_hash, HwStage::Cs, wave));
        }
        let (g7_forged, issues_forged) = verify_accounting(
            &forged_fx.plan,
            &forged_fx.overall,
            forged_fx.overall_known_refused,
            &forged_fx.gates,
            &forged_fx.validator_audit,
            &[],
        );
        assert_eq!(g7_forged.status, GateStatus::Fail);
        assert!(
            issues_forged
                .iter()
                .any(|i| i.code == "rt_refusal_not_in_ledger" && i.title_be == Some(forged_hash)),
            "expected rt_refusal_not_in_ledger for forged exclusion, got {issues_forged:?}"
        );

        let base_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("baselines");
        let real_cfg: ParityBaselineConfig = serde_json::from_str(
            &std::fs::read_to_string(base_dir.join("parity-v1.json")).expect("read parity-v1.json"),
        )
        .expect("parse parity-v1.json");
        let real_ledger =
            crate::ledger::load_fault_ledger(&base_dir.join("faults-v1.json")).expect("faults");
        let real_policy_issues = audit_rt_refusal_policy(&real_cfg, Some(&real_ledger));
        assert!(
            real_policy_issues.is_empty(),
            "checked-in parity-v1.json + faults-v1.json violated RT refusal policy: {real_policy_issues:?}"
        );
    }

    #[test]
    fn partial_parity_plan_scoping_and_report_rendering_work_and_remain_strict() {
        let regular_hash = 0x3001u64;
        let unselected_hash = 0x4001u64;
        let selected_ids = vec![sid(regular_hash, 6)];
        let selected_titles: BTreeSet<u64> = BTreeSet::from([regular_hash]);

        let config = ParityBaselineConfig {
            schema: PARITY_BASELINE_SCHEMA_VERSION.to_string(),
            corpus: CorpusExpectation {
                sha256: "a".repeat(64),
                byte_len: 1024,
                unique_shaders: 2,
                stage_counts: BTreeMap::from([("Cs".to_string(), 2)]),
                console_wave32: 1,
                console_wave64: 1,
            },
            profiles: vec![test_profile(32), test_profile(64)],
            replacements: ReplacementPolicy {
                expected_active_count: 1,
                allowed_variants: Vec::new(),
                pinned_active: vec![PinnedReplacement {
                    title_be: unselected_hash,
                    stage: HwStage::Cs,
                    expect_views: false,
                    expect_interface: false,
                    is_rt_refusal: false,
                }],
            },
        };
        let ledger = FaultLedger {
            schema: FAULT_LEDGER_SCHEMA_VERSION.to_string(),
            refusals: vec![RefusalLedgerEntry {
                title_be: unselected_hash,
                stage: HwStage::Cs,
                wave: 32,
                variant: "Unsupported".into(),
                reason: "unselected refusal".into(),
                offset: 0,
            }],
            f76: PINNED_F76_HASHES
                .iter()
                .map(|&h| F76LedgerEntry { title_be: h, stage: HwStage::Cs, mimg: Vec::new() })
                .collect(),
        };
        let live_set = LiveSet {
            schema: LIVE_SCHEMA_VERSION.to_string(),
            expected_total: 1,
            expected_live_ps: 0,
            entries: vec![LiveEntry {
                title_be: unselected_hash,
                stage: HwStage::Cs,
                tag: LiveTag::CorpusHeapDimsUntyped,
                expected_non_f13_refusal: None,
                note: None,
            }],
        };

        let scoped_cfg = scope_config_for_partial(&config, &selected_titles);
        assert!(scoped_cfg.replacements.pinned_active.is_empty());
        let scoped_live = scope_live_set_for_partial(&live_set, &selected_titles);
        assert!(scoped_live.entries.is_empty());
        let scoped_ledger = scope_fault_ledger_for_partial(&ledger, &selected_titles);
        assert!(scoped_ledger.refusals.is_empty());
        assert_eq!(scoped_ledger.f76.len(), PINNED_F76_HASHES.len());

        let plan = freeze_plan_partial(
            &selected_ids,
            &scoped_cfg,
            Some(&scoped_ledger),
            &scoped_live,
            None,
        );
        assert_eq!(plan.overall.expected_keys.len(), 2);
        assert_eq!(plan.emitted_modules.len(), 2);
        assert!(plan.g1_replacement_abi.expected_keys.is_empty());
        assert!(plan.g4_live.expected_keys.is_empty());
        assert_eq!(plan.g6_ledger.expected_keys.len(), 2);

        let c2 = Counts6 { expected: 2, executed: 2, compared: 2, refused: 0, faulted: 0, skipped: 0 };
        let c1 = Counts6 { expected: 1, executed: 1, compared: 1, refused: 0, faulted: 0, skipped: 0 };
        let c0 = Counts6::default();
        let gates = vec![
            GateReport {
                gate: GateId::G1Descriptors,
                status: GateStatus::Pass,
                counts: c2,
                violations: 0,
                known_refused: 0,
                known_exclusions: Vec::new(),
                skipped_keys: Vec::new(),
                sub_gates: vec![
                    SubGateReport {
                        name: SUB_G1_REPL_ABI.into(),
                        status: GateStatus::Pass,
                        counts: c0,
                        violations: 0,
                        known_refused: 0,
                        known_exclusions: Vec::new(),
                        skipped_keys: Vec::new(),
                        metrics: BTreeMap::new(),
                    },
                    SubGateReport {
                        name: SUB_G1_REPL_VS_NATIVE.into(),
                        status: GateStatus::Pass,
                        counts: c0,
                        violations: 0,
                        known_refused: 0,
                        known_exclusions: Vec::new(),
                        skipped_keys: Vec::new(),
                        metrics: BTreeMap::new(),
                    },
                ],
                metrics: BTreeMap::new(),
            },
            GateReport {
                gate: GateId::G2Features,
                status: GateStatus::Pass,
                counts: c2,
                violations: 0,
                known_refused: 0,
                known_exclusions: Vec::new(),
                skipped_keys: Vec::new(),
                sub_gates: vec![
                    SubGateReport {
                        name: SUB_G2_MODULES.into(),
                        status: GateStatus::Pass,
                        counts: c2,
                        violations: 0,
                        known_refused: 0,
                        known_exclusions: Vec::new(),
                        skipped_keys: Vec::new(),
                        metrics: BTreeMap::new(),
                    },
                    SubGateReport {
                        name: SUB_G2_REPLACEMENTS.into(),
                        status: GateStatus::Pass,
                        counts: c0,
                        violations: 0,
                        known_refused: 0,
                        known_exclusions: Vec::new(),
                        skipped_keys: Vec::new(),
                        metrics: BTreeMap::new(),
                    },
                ],
                metrics: BTreeMap::new(),
            },
            GateReport {
                gate: GateId::G3Decoder,
                status: GateStatus::Pass,
                counts: c1,
                violations: 0,
                known_refused: 0,
                known_exclusions: Vec::new(),
                skipped_keys: Vec::new(),
                sub_gates: vec![SubGateReport {
                    name: SUB_G3_LLVM.into(),
                    status: GateStatus::Pass,
                    counts: c1,
                    violations: 0,
                    known_refused: 0,
                    known_exclusions: Vec::new(),
                    skipped_keys: Vec::new(),
                    metrics: BTreeMap::new(),
                }],
                metrics: BTreeMap::new(),
            },
            GateReport {
                gate: GateId::G4Live,
                status: GateStatus::Pass,
                counts: c0,
                violations: 0,
                known_refused: 0,
                known_exclusions: Vec::new(),
                skipped_keys: Vec::new(),
                sub_gates: Vec::new(),
                metrics: BTreeMap::new(),
            },
            GateReport {
                gate: GateId::G5Budgets,
                status: GateStatus::Pass,
                counts: c2,
                violations: 0,
                known_refused: 0,
                known_exclusions: Vec::new(),
                skipped_keys: Vec::new(),
                sub_gates: Vec::new(),
                metrics: BTreeMap::new(),
            },
            GateReport {
                gate: GateId::G6Ledger,
                status: GateStatus::Pass,
                counts: c2,
                violations: 0,
                known_refused: 0,
                known_exclusions: Vec::new(),
                skipped_keys: Vec::new(),
                sub_gates: Vec::new(),
                metrics: BTreeMap::new(),
            },
        ];
        let val_audit = vec![
            ValidatorAudit {
                wave: 32,
                target_env: "vulkan1.3".into(),
                backend: "in_process".into(),
                emitted: 1,
                in_process_delta: 1,
                cli_fallback_delta: 0,
                cli_explicit_delta: 0,
                failures: 0,
            },
            ValidatorAudit {
                wave: 64,
                target_env: "vulkan1.3".into(),
                backend: "in_process".into(),
                emitted: 1,
                in_process_delta: 1,
                cli_fallback_delta: 0,
                cli_explicit_delta: 0,
                failures: 0,
            },
        ];

        let (g7, g7_issues) = verify_accounting(&plan, &c2, 0, &gates, &val_audit, &[]);
        assert_eq!(g7.status, GateStatus::Pass, "unexpected g7 issues: {g7_issues:?}");

        let mut g5_raw = GateReport {
            gate: GateId::G5Budgets,
            status: GateStatus::Fail,
            counts: c2,
            violations: 2,
            known_refused: 0,
            known_exclusions: Vec::new(),
            skipped_keys: Vec::new(),
            sub_gates: Vec::new(),
            metrics: BTreeMap::from([("f62_hot".into(), json!({ "missing_keys": 2 }))]),
        };
        let g5_issues_raw = vec![
            Issue {
                gate: GateId::G5Budgets,
                sub_gate: None,
                code: "f62_missing_hot_key".into(),
                severity: Severity::Error,
                key: Some(mod_key(unselected_hash, 32)),
                title_be: Some(unselected_hash),
                digest_le: None,
                wave: Some(32),
                stage: Some(HwStage::Cs),
                message: "unselected hot".into(),
            },
            Issue {
                gate: GateId::G5Budgets,
                sub_gate: None,
                code: "f5_dead_latch_growth".into(),
                severity: Severity::Error,
                key: Some(mod_key(regular_hash, 32)),
                title_be: Some(regular_hash),
                digest_le: None,
                wave: Some(32),
                stage: Some(HwStage::Cs),
                message: "real regression on selected shader".into(),
            },
        ];
        let (g5_scoped, g5_scoped_issues) =
            finalize_partial_g5(g5_raw.clone(), g5_issues_raw, &selected_titles);
        assert_eq!(g5_scoped.status, GateStatus::Fail);
        assert_eq!(g5_scoped.violations, 1);
        assert_eq!(g5_scoped_issues[0].code, "f5_dead_latch_growth");

        g5_raw.violations = 1;
        let (g5_clean, g5_clean_issues) = finalize_partial_g5(
            g5_raw,
            vec![Issue {
                gate: GateId::G5Budgets,
                sub_gate: None,
                code: "f62_missing_hot_key".into(),
                severity: Severity::Error,
                key: Some(mod_key(unselected_hash, 32)),
                title_be: Some(unselected_hash),
                digest_le: None,
                wave: Some(32),
                stage: Some(HwStage::Cs),
                message: "unselected hot".into(),
            }],
            &selected_titles,
        );
        assert_eq!(g5_clean.status, GateStatus::Pass);
        assert!(g5_clean_issues.is_empty());

        let f76_h = PINNED_F76_HASHES[0];
        let g6_raw = GateReport {
            gate: GateId::G6Ledger,
            status: GateStatus::Fail,
            counts: Counts6 { expected: 3, executed: 2, compared: 2, refused: 0, faulted: 0, skipped: 1 },
            violations: 1,
            known_refused: 0,
            known_exclusions: Vec::new(),
            skipped_keys: vec![f76_key(f76_h)],
            sub_gates: Vec::new(),
            metrics: BTreeMap::from([("f76_expected".into(), json!(PINNED_F76_HASHES.len()))]),
        };
        let (g6_clean, g6_clean_issues) = finalize_partial_g6(
            g6_raw,
            vec![Issue {
                gate: GateId::G6Ledger,
                sub_gate: None,
                code: "f76_missing_corpus".into(),
                severity: Severity::Error,
                key: Some(f76_key(f76_h)),
                title_be: Some(f76_h),
                digest_le: None,
                wave: None,
                stage: Some(HwStage::Cs),
                message: "unselected f76".into(),
            }],
            &selected_titles,
        );
        assert_eq!(g6_clean.status, GateStatus::Pass);
        assert_eq!(g6_clean.counts.expected, 2);
        assert_eq!(g6_clean.counts.skipped, 0);
        assert!(g6_clean_issues.is_empty());

        let pf = crate::parity::PartialFilter {
            limit: None,
            only: vec![crate::parity::format_hex64(regular_hash)],
            only_blake3: Vec::new(),
            total_corpus_shaders: 19_064,
            selected_shaders: 1,
        };
        let report = ParityReport {
            schema: PARITY_SCHEMA_VERSION.to_string(),
            mode: crate::parity::PARITY_MODE_PARTIAL.to_string(),
            certifying: false,
            partial_filter: Some(pf),
            compiler: vesuvite_shader::CompilerProvenance::V2,
            status: GateStatus::Pass,
            corpus_path: "synthetic.bin".to_string(),
            corpus_sha256: "a".repeat(64),
            corpus_bytes: 1024,
            profile_ids: BTreeMap::from([(32, "linux-w32-v1".into()), (64, "linux-w64-v1".into())]),
            overall: c2,
            overall_violations: 0,
            overall_known_refused: 0,
            validator_audit: val_audit,
            gates,
            issues: Vec::new(),
            runtime_obligations: Vec::new(),
        };
        let human = render_report_human(&report, 10);
        assert!(human.contains("NON-CERTIFYING PARTIAL PARITY RUN"));
        assert!(human.contains("certifying=false"));
        let json_out = render_report_json(&report).expect("json");
        let parsed: serde_json::Value = serde_json::from_str(&json_out).expect("parse json");
        assert_eq!(parsed["mode"], crate::parity::PARITY_MODE_PARTIAL);
        assert_eq!(parsed["certifying"], false);
        assert_eq!(parsed["partial_filter"]["selected_shaders"], 1);
    }
}
