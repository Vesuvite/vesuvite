use crate::parity::{
    Counts6, F76LedgerEntry, FAULT_LEDGER_SCHEMA_VERSION, FaultLedger, GateId, GateReport,
    GateStatus, IsaCensus, Issue, NativeMimgWitness, Observation, Outcome, PARITY_WAVES,
    RefusalLedgerEntry, Severity, f76_key, mod_key, stage_name,
};
use vesuvite_shader::{CompilerProvenance, HwStage};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const PINNED_F76_HASHES: [u64; 4] = [
    0x94d6_1660_5077_3465,
    0xaab8_d771_7621_7dd0,
    0xde0d_2103_f217_616e,
    0xf296_31e8_e746_6a55,
];

const LEGACY_LEDGER_VARIANT: &str = "Unsupported";
const V2_REFUSAL_VARIANT_PREFIX: &str = "V2Refused:";

mod pins;
pub use pins::V2_PINNED_REFUSALS;

pub fn v2_pinned_refusal_rows() -> Vec<RefusalLedgerEntry> {
    V2_PINNED_REFUSALS
        .iter()
        .flat_map(|&(title_be, variant, reason, offset)| {
            PARITY_WAVES.into_iter().map(move |wave| RefusalLedgerEntry {
                title_be,
                stage: HwStage::Cs,
                wave,
                variant: variant.to_string(),
                reason: reason.to_string(),
                offset,
            })
        })
        .collect()
}

pub fn v2_pinned_refusal(title_be: u64) -> Option<(&'static str, &'static str, usize)> {
    V2_PINNED_REFUSALS
        .iter()
        .find(|row| row.0 == title_be)
        .map(|&(_, variant, reason, offset)| (variant, reason, offset))
}

fn ledger_eligible(variant: &str) -> bool {
    variant.starts_with(V2_REFUSAL_VARIANT_PREFIX)
}

fn eligible_label() -> &'static str {
    "V2Refused:*"
}

/// Refusal variants a loaded fault ledger may carry: the legacy `faults-v1.json` baseline rows and V2 rows.
fn ledger_loadable(variant: &str) -> bool {
    variant == LEGACY_LEDGER_VARIANT || ledger_eligible(variant)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjState {
    KeyOrEnd,
    Colon,
    Value,
    CommaOrEnd,
}

enum JsonFrame {
    Object { keys: BTreeSet<String>, state: ObjState },
    Array,
}

fn scan_json_string(input: &str, start: usize) -> Result<usize, String> {
    let bytes = input.as_bytes();
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'"' => return Ok(i + 1),
            _ => i += 1,
        }
    }
    Err(format!("unterminated JSON string at byte {start}"))
}

fn scan_json_primitive(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}' | b']' | b':' => break,
            _ => i += 1,
        }
    }
    i
}

pub fn check_no_duplicate_json_keys(input: &str) -> Result<(), String> {
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut stack: Vec<JsonFrame> = Vec::new();
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\r' | b'\n' => {
                i += 1;
                continue;
            }
            b'{' => {
                if let Some(JsonFrame::Object { state, .. }) = stack.last_mut()
                    && *state == ObjState::Value
                {
                    *state = ObjState::CommaOrEnd;
                }
                stack.push(JsonFrame::Object {
                    keys: BTreeSet::new(),
                    state: ObjState::KeyOrEnd,
                });
                i += 1;
            }
            b'}' => {
                if matches!(stack.last(), Some(JsonFrame::Object { .. })) {
                    stack.pop();
                }
                i += 1;
            }
            b'[' => {
                if let Some(JsonFrame::Object { state, .. }) = stack.last_mut()
                    && *state == ObjState::Value
                {
                    *state = ObjState::CommaOrEnd;
                }
                stack.push(JsonFrame::Array);
                i += 1;
            }
            b']' => {
                if matches!(stack.last(), Some(JsonFrame::Array)) {
                    stack.pop();
                }
                i += 1;
            }
            b':' => {
                if let Some(JsonFrame::Object { state, .. }) = stack.last_mut()
                    && *state == ObjState::Colon
                {
                    *state = ObjState::Value;
                }
                i += 1;
            }
            b',' => {
                if let Some(JsonFrame::Object { state, .. }) = stack.last_mut()
                    && *state == ObjState::CommaOrEnd
                {
                    *state = ObjState::KeyOrEnd;
                }
                i += 1;
            }
            b'"' => {
                let end = scan_json_string(input, i)?;
                if let Some(JsonFrame::Object { keys, state }) = stack.last_mut() {
                    match *state {
                        ObjState::KeyOrEnd => {
                            let decoded: String = serde_json::from_str(&input[i..end])
                                .map_err(|e| format!("invalid JSON key at byte {i}: {e}"))?;
                            if !keys.insert(decoded.clone()) {
                                return Err(format!(
                                    "duplicate JSON object key {decoded:?} at byte {i}"
                                ));
                            }
                            *state = ObjState::Colon;
                        }
                        ObjState::Value => {
                            *state = ObjState::CommaOrEnd;
                        }
                        ObjState::Colon | ObjState::CommaOrEnd => {}
                    }
                }
                i = end;
            }
            _ => {
                let end = scan_json_primitive(bytes, i);
                if let Some(JsonFrame::Object { state, .. }) = stack.last_mut()
                    && *state == ObjState::Value
                {
                    *state = ObjState::CommaOrEnd;
                }
                i = end.max(i + 1);
            }
        }
    }
    Ok(())
}

fn is_valid_words_le_hex(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    s.split(' ')
        .all(|w| w.len() == 8 && w.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

pub fn validate_fault_ledger(ledger: &FaultLedger) -> Result<(), String> {
    if ledger.schema != FAULT_LEDGER_SCHEMA_VERSION {
        return Err(format!(
            "unexpected fault ledger schema {:?}, expected {:?}",
            ledger.schema, FAULT_LEDGER_SCHEMA_VERSION
        ));
    }
    let mut refusal_keys = BTreeSet::new();
    for entry in &ledger.refusals {
        if !PARITY_WAVES.contains(&entry.wave) {
            return Err(format!(
                "refusal {:016x} has invalid wave {} (expected 32 or 64)",
                entry.title_be, entry.wave
            ));
        }
        if !ledger_loadable(&entry.variant) {
            return Err(format!(
                "refusal {:016x} w{} has non-eligible variant {:?} (only {:?} is allowed)",
                entry.title_be, entry.wave, entry.variant, eligible_label()
            ));
        }
        if entry.reason.is_empty() {
            return Err(format!("refusal {:016x} w{} has empty reason", entry.title_be, entry.wave));
        }
        if PINNED_F76_HASHES.contains(&entry.title_be) {
            return Err(format!(
                "pinned F76 shader {:016x} must not appear in translation refusals",
                entry.title_be
            ));
        }
        if !refusal_keys.insert((entry.title_be, entry.wave)) {
            return Err(format!(
                "duplicate refusal ledger row for ({:016x}, w{})",
                entry.title_be, entry.wave
            ));
        }
    }
    let mut f76_hashes = BTreeSet::new();
    for entry in &ledger.f76 {
        if !f76_hashes.insert(entry.title_be) {
            return Err(format!("duplicate f76 ledger row for {:016x}", entry.title_be));
        }
        if entry.stage != HwStage::Cs {
            return Err(format!(
                "f76 shader {:016x} has stage {:?}, expected Cs",
                entry.title_be,
                stage_name(entry.stage)
            ));
        }
        if entry.mimg.is_empty() {
            return Err(format!("f76 shader {:016x} has empty mimg witness list", entry.title_be));
        }
        for witness in &entry.mimg {
            if witness.name.is_empty() {
                return Err(format!(
                    "f76 shader {:016x} mimg witness at offset {} has empty name",
                    entry.title_be, witness.offset
                ));
            }
            if !is_valid_words_le_hex(&witness.words_le_hex) {
                return Err(format!(
                    "f76 shader {:016x} mimg witness at offset {} has malformed words_le_hex {:?}",
                    entry.title_be, witness.offset, witness.words_le_hex
                ));
            }
        }
    }
    let pinned: BTreeSet<u64> = PINNED_F76_HASHES.into_iter().collect();
    if f76_hashes != pinned {
        let missing: Vec<String> =
            pinned.difference(&f76_hashes).map(|h| format!("{h:016x}")).collect();
        let extra: Vec<String> =
            f76_hashes.difference(&pinned).map(|h| format!("{h:016x}")).collect();
        return Err(format!(
            "f76 hash set mismatch against compile-time PINNED_F76_HASHES: missing={missing:?}, extra={extra:?}"
        ));
    }
    Ok(())
}

pub fn load_fault_ledger_str(input: &str) -> Result<FaultLedger, String> {
    check_no_duplicate_json_keys(input)?;
    let ledger: FaultLedger =
        serde_json::from_str(input).map_err(|e| format!("failed to parse fault ledger JSON: {e}"))?;
    validate_fault_ledger(&ledger)?;
    Ok(ledger)
}

pub fn load_fault_ledger(path: &Path) -> Result<FaultLedger, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read fault ledger {}: {e}", path.display()))?;
    load_fault_ledger_str(&text)
        .map_err(|e| format!("invalid fault ledger {}: {e}", path.display()))
}

pub fn write_fault_ledger(ledger: &FaultLedger, path: &Path) -> Result<(), String> {
    let mut canonical = ledger.clone();
    canonical.refusals.sort_by_key(|r| (r.title_be, r.wave));
    canonical.f76.sort_by_key(|f| f.title_be);
    for entry in &mut canonical.f76 {
        entry.mimg.sort();
    }
    validate_fault_ledger(&canonical)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
    }
    let mut json = serde_json::to_string_pretty(&canonical)
        .map_err(|e| format!("failed to serialize fault ledger: {e}"))?;
    json.push('\n');
    std::fs::write(path, json)
        .map_err(|e| format!("failed to write fault ledger {}: {e}", path.display()))
}

fn ledger_issue(
    code: &str,
    key: Option<String>,
    title_be: Option<u64>,
    digest_le: Option<u64>,
    wave: Option<u32>,
    stage: Option<HwStage>,
    message: String,
) -> Issue {
    Issue {
        gate: GateId::G6Ledger,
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

pub fn verify_ledger(
    _compiler: CompilerProvenance,
    ledger: &FaultLedger,
    observations: &[Observation],
    census: &IsaCensus,
    corpus_stages: &BTreeMap<u64, HwStage>,
) -> (GateReport, Vec<Issue>) {
    let mut issues = Vec::new();
    let v2_rows = v2_pinned_refusal_rows();
    let active_refusals: &[RefusalLedgerEntry] = &v2_rows;
    let v1_keys: BTreeSet<(u64, u32)> =
        ledger.refusals.iter().map(|r| (r.title_be, r.wave)).collect();
    let v2_keys: BTreeSet<(u64, u32)> = active_refusals.iter().map(|r| (r.title_be, r.wave)).collect();
    if v1_keys != v2_keys {
        issues.push(ledger_issue(
            "v2_pin_rows_diverge",
            None,
            None,
            None,
            None,
            None,
            format!(
                "V2_PINNED_REFUSALS rows {:?} diverge from the fault ledger refusal rows {:?}",
                v2_keys.iter().map(|(h, w)| mod_key(*h, *w)).collect::<Vec<_>>(),
                v1_keys.iter().map(|(h, w)| mod_key(*h, *w)).collect::<Vec<_>>()
            ),
        ));
    }
    let mut ledger_refusals: BTreeMap<(u64, u32), &RefusalLedgerEntry> = BTreeMap::new();
    for entry in active_refusals {
        if !ledger_eligible(&entry.variant) {
            issues.push(ledger_issue(
                "non_unsupported_ledger_entry",
                Some(mod_key(entry.title_be, entry.wave)),
                Some(entry.title_be),
                None,
                Some(entry.wave),
                Some(entry.stage),
                format!(
                    "ledger refusal entry has non-eligible variant {:?} (only {:?} allowed)",
                    entry.variant,
                    eligible_label()
                ),
            ));
        }
        if ledger_refusals.insert((entry.title_be, entry.wave), entry).is_some() {
            issues.push(ledger_issue(
                "duplicate_ledger_refusal",
                Some(mod_key(entry.title_be, entry.wave)),
                Some(entry.title_be),
                None,
                Some(entry.wave),
                Some(entry.stage),
                format!(
                    "duplicate refusal ledger row for ({:016x}, w{})",
                    entry.title_be, entry.wave
                ),
            ));
        }
    }

    let mut ledger_f76: BTreeMap<u64, &F76LedgerEntry> = BTreeMap::new();
    for entry in &ledger.f76 {
        if ledger_f76.insert(entry.title_be, entry).is_some() {
            issues.push(ledger_issue(
                "duplicate_ledger_f76",
                Some(f76_key(entry.title_be)),
                Some(entry.title_be),
                None,
                None,
                Some(entry.stage),
                format!("duplicate f76 ledger row for {:016x}", entry.title_be),
            ));
        }
    }
    let pinned_set: BTreeSet<u64> = PINNED_F76_HASHES.into_iter().collect();
    let ledger_f76_set: BTreeSet<u64> = ledger_f76.keys().copied().collect();
    if ledger_f76_set != pinned_set {
        let missing: Vec<String> =
            pinned_set.difference(&ledger_f76_set).map(|h| format!("{h:016x}")).collect();
        let extra: Vec<String> =
            ledger_f76_set.difference(&pinned_set).map(|h| format!("{h:016x}")).collect();
        issues.push(ledger_issue(
            "f76_ledger_set_mismatch",
            None,
            None,
            None,
            None,
            None,
            format!(
                "ledger f76 hashes diverge from compile-time PINNED_F76_HASHES: missing={missing:?}, extra={extra:?}"
            ),
        ));
    }

    let mut obs_map: BTreeMap<(u64, u32), &Observation> = BTreeMap::new();
    for obs in observations {
        let k = (obs.key.id.title_be, obs.key.wave);
        if !corpus_stages.contains_key(&obs.key.id.title_be) {
            issues.push(ledger_issue(
                "unexpected_observation",
                Some(obs.key.canonical_key()),
                Some(obs.key.id.title_be),
                Some(obs.key.id.digest_le),
                Some(obs.key.wave),
                obs.stage,
                format!(
                    "observation ({:016x}, w{}) is not present in corpus_stages",
                    obs.key.id.title_be, obs.key.wave
                ),
            ));
        }
        if obs_map.insert(k, obs).is_some() {
            issues.push(ledger_issue(
                "duplicate_observation",
                Some(obs.key.canonical_key()),
                Some(obs.key.id.title_be),
                Some(obs.key.id.digest_le),
                Some(obs.key.wave),
                obs.stage,
                format!(
                    "duplicate observation for ({:016x}, w{})",
                    obs.key.id.title_be, obs.key.wave
                ),
            ));
        }
    }

    let mut counts = Counts6::default();
    let mut known_refused = 0u64;
    let mut skipped_keys = Vec::new();

    for (&title_be, &corpus_stage) in corpus_stages {
        for wave in PARITY_WAVES {
            counts.expected += 1;
            let key_str = mod_key(title_be, wave);
            let Some(&obs) = obs_map.get(&(title_be, wave)) else {
                counts.skipped += 1;
                skipped_keys.push(key_str.clone());
                issues.push(ledger_issue(
                    "missing_observation",
                    Some(key_str),
                    Some(title_be),
                    None,
                    Some(wave),
                    Some(corpus_stage),
                    format!("missing observation for ({title_be:016x}, w{wave})"),
                ));
                continue;
            };
            counts.executed += 1;
            let digest_le = Some(obs.key.id.digest_le);
            match &obs.outcome {
                Outcome::Emitted(facts) => {
                    counts.compared += 1;
                    if facts.stage != corpus_stage {
                        issues.push(ledger_issue(
                            "stage_mismatch",
                            Some(key_str.clone()),
                            Some(title_be),
                            digest_le,
                            Some(wave),
                            Some(facts.stage),
                            format!(
                                "emitted stage {} != corpus stage {}",
                                stage_name(facts.stage),
                                stage_name(corpus_stage)
                            ),
                        ));
                    }
                    if let Some(entry) = ledger_refusals.get(&(title_be, wave)) {
                        issues.push(ledger_issue(
                            "stale_ledger_success",
                            Some(key_str),
                            Some(title_be),
                            digest_le,
                            Some(wave),
                            Some(facts.stage),
                            format!(
                                "listed refusal ({title_be:016x}, w{wave}, reason={:?}) now emitted cleanly",
                                entry.reason
                            ),
                        ));
                    }
                }
                Outcome::Refused(info) => {
                    counts.refused += 1;
                    let obs_stage = obs.stage.unwrap_or(corpus_stage);
                    if !ledger_eligible(&info.variant) {
                        issues.push(ledger_issue(
                            "non_unsupported_refusal",
                            Some(key_str),
                            Some(title_be),
                            digest_le,
                            Some(wave),
                            Some(obs_stage),
                            format!(
                                "refusal variant {:?} is not ledger-eligible (reason={:?}, offset={})",
                                info.variant, info.reason, info.offset
                            ),
                        ));
                    } else if let Some(entry) = ledger_refusals.get(&(title_be, wave)) {
                        if entry.stage == obs_stage
                            && entry.variant == info.variant
                            && entry.reason == info.reason
                            && entry.offset == info.offset
                        {
                            known_refused += 1;
                        } else {
                            issues.push(ledger_issue(
                                "ledger_mismatch",
                                Some(key_str),
                                Some(title_be),
                                digest_le,
                                Some(wave),
                                Some(obs_stage),
                                format!(
                                    "refusal mismatch for ({title_be:016x}, w{wave}): expected (stage={}, variant={:?}, reason={:?}, offset={}), got (stage={}, variant={:?}, reason={:?}, offset={})",
                                    stage_name(entry.stage),
                                    entry.variant,
                                    entry.reason,
                                    entry.offset,
                                    stage_name(obs_stage),
                                    info.variant,
                                    info.reason,
                                    info.offset
                                ),
                            ));
                        }
                    } else {
                        issues.push(ledger_issue(
                            "unlisted_refusal",
                            Some(key_str),
                            Some(title_be),
                            digest_le,
                            Some(wave),
                            Some(obs_stage),
                            format!(
                                "unlisted translation refusal ({title_be:016x}, w{wave}): variant={:?} reason={:?} offset={}",
                                info.variant, info.reason, info.offset
                            ),
                        ));
                    }
                }
                Outcome::Faulted(info) => {
                    counts.faulted += 1;
                    issues.push(ledger_issue(
                        "translation_fault",
                        Some(key_str),
                        Some(title_be),
                        digest_le,
                        Some(wave),
                        obs.stage.or(Some(corpus_stage)),
                        format!(
                            "translation fault {:?} is never ledger-eligible: {}",
                            info.kind, info.message
                        ),
                    ));
                }
            }
        }
    }

    for entry in active_refusals {
        if !corpus_stages.contains_key(&entry.title_be) {
            issues.push(ledger_issue(
                "stale_ledger_missing",
                Some(mod_key(entry.title_be, entry.wave)),
                Some(entry.title_be),
                None,
                Some(entry.wave),
                Some(entry.stage),
                format!(
                    "listed refusal {:016x} w{} vanished from corpus",
                    entry.title_be, entry.wave
                ),
            ));
        } else if !PARITY_WAVES.contains(&entry.wave) {
            issues.push(ledger_issue(
                "invalid_ledger_wave",
                Some(mod_key(entry.title_be, entry.wave)),
                Some(entry.title_be),
                None,
                Some(entry.wave),
                Some(entry.stage),
                format!(
                    "listed refusal {:016x} has invalid wave {}",
                    entry.title_be, entry.wave
                ),
            ));
        }
    }

    let mut f76_verified = 0u64;
    for &hash in &PINNED_F76_HASHES {
        counts.expected += 1;
        let key_str = f76_key(hash);
        let Some(&corpus_stage) = corpus_stages.get(&hash) else {
            counts.skipped += 1;
            skipped_keys.push(key_str.clone());
            issues.push(ledger_issue(
                "f76_missing_corpus",
                Some(key_str),
                Some(hash),
                None,
                None,
                Some(HwStage::Cs),
                format!("pinned F76 shader {hash:016x} missing from corpus"),
            ));
            continue;
        };
        let Some((census_stage, census_mimg)) = census.f76_mimg_witnesses.get(&hash) else {
            counts.skipped += 1;
            skipped_keys.push(key_str.clone());
            issues.push(ledger_issue(
                "f76_missing_census",
                Some(key_str),
                Some(hash),
                None,
                None,
                Some(corpus_stage),
                format!("pinned F76 shader {hash:016x} missing from IsaCensus"),
            ));
            continue;
        };

        counts.executed += 1;
        counts.compared += 1;
        let mut f76_ok = true;

        if corpus_stage != HwStage::Cs {
            f76_ok = false;
            issues.push(ledger_issue(
                "f76_stage_mismatch",
                Some(key_str.clone()),
                Some(hash),
                None,
                None,
                Some(corpus_stage),
                format!(
                    "pinned F76 shader {hash:016x} has corpus stage {}, expected Cs",
                    stage_name(corpus_stage)
                ),
            ));
        }

        for wave in PARITY_WAVES {
            match obs_map.get(&(hash, wave)) {
                None => {
                    f76_ok = false;
                    issues.push(ledger_issue(
                        "f76_missing_wave",
                        Some(key_str.clone()),
                        Some(hash),
                        None,
                        Some(wave),
                        Some(HwStage::Cs),
                        format!("pinned F76 shader {hash:016x} missing w{wave} observation"),
                    ));
                }
                Some(obs) => match &obs.outcome {
                    Outcome::Emitted(facts) => {
                        if facts.stage != HwStage::Cs || facts.word_count < 5 {
                            f76_ok = false;
                            issues.push(ledger_issue(
                                "f76_invalid_emitted",
                                Some(key_str.clone()),
                                Some(hash),
                                Some(obs.key.id.digest_le),
                                Some(wave),
                                Some(facts.stage),
                                format!(
                                    "pinned F76 shader {hash:016x} w{wave} emitted invalid module (stage={}, words={})",
                                    stage_name(facts.stage),
                                    facts.word_count
                                ),
                            ));
                        }
                    }
                    Outcome::Refused(info) => {
                        f76_ok = false;
                        issues.push(ledger_issue(
                            "f76_translation_refused",
                            Some(key_str.clone()),
                            Some(hash),
                            Some(obs.key.id.digest_le),
                            Some(wave),
                            obs.stage,
                            format!(
                                "pinned F76 shader {hash:016x} w{wave} refused translation: {} ({})",
                                info.variant, info.reason
                            ),
                        ));
                    }
                    Outcome::Faulted(info) => {
                        f76_ok = false;
                        issues.push(ledger_issue(
                            "f76_translation_faulted",
                            Some(key_str.clone()),
                            Some(hash),
                            Some(obs.key.id.digest_le),
                            Some(wave),
                            obs.stage,
                            format!(
                                "pinned F76 shader {hash:016x} w{wave} faulted: {:?} ({})",
                                info.kind, info.message
                            ),
                        ));
                    }
                },
            }
        }

        if *census_stage != HwStage::Cs {
            f76_ok = false;
            issues.push(ledger_issue(
                "f76_stage_mismatch",
                Some(key_str.clone()),
                Some(hash),
                None,
                None,
                Some(*census_stage),
                format!(
                    "pinned F76 shader {hash:016x} census stage {}, expected Cs",
                    stage_name(*census_stage)
                ),
            ));
        }
        if census_mimg.is_empty() {
            f76_ok = false;
            issues.push(ledger_issue(
                "f76_empty_mimg",
                Some(key_str.clone()),
                Some(hash),
                None,
                None,
                Some(*census_stage),
                format!("pinned F76 shader {hash:016x} has empty census MIMG witness list"),
            ));
        }

        match ledger_f76.get(&hash) {
            None => {
                f76_ok = false;
                issues.push(ledger_issue(
                    "f76_missing_ledger",
                    Some(key_str),
                    Some(hash),
                    None,
                    None,
                    Some(HwStage::Cs),
                    format!("pinned F76 shader {hash:016x} missing from fault ledger"),
                ));
            }
            Some(entry) => {
                if entry.stage != HwStage::Cs {
                    f76_ok = false;
                    issues.push(ledger_issue(
                        "f76_stage_mismatch",
                        Some(key_str.clone()),
                        Some(hash),
                        None,
                        None,
                        Some(entry.stage),
                        format!(
                            "pinned F76 shader {hash:016x} ledger stage {}, expected Cs",
                            stage_name(entry.stage)
                        ),
                    ));
                }
                if entry.mimg.is_empty() {
                    f76_ok = false;
                    issues.push(ledger_issue(
                        "f76_empty_mimg",
                        Some(key_str.clone()),
                        Some(hash),
                        None,
                        None,
                        Some(entry.stage),
                        format!("pinned F76 shader {hash:016x} has empty ledger MIMG witness list"),
                    ));
                } else if entry.mimg != *census_mimg {
                    f76_ok = false;
                    issues.push(ledger_issue(
                        "f76_mimg_drift",
                        Some(key_str),
                        Some(hash),
                        None,
                        None,
                        Some(entry.stage),
                        format_mimg_drift(hash, &entry.mimg, census_mimg),
                    ));
                }
            }
        }

        if f76_ok {
            f76_verified += 1;
        }
    }

    let violations = issues.iter().filter(|i| i.severity == Severity::Error).count() as u64;
    let status = if counts.balanced()
        && violations == 0
        && counts.faulted == 0
        && counts.skipped == 0
        && counts.refused == known_refused
    {
        GateStatus::Pass
    } else {
        GateStatus::Fail
    };

    let mut metrics = BTreeMap::new();
    metrics.insert(
        "translation_expected".into(),
        serde_json::json!((corpus_stages.len() * PARITY_WAVES.len()) as u64),
    );
    metrics.insert("ledger_refusals_expected".into(), serde_json::json!(active_refusals.len() as u64));
    metrics.insert("ledger_refusals_matched".into(), serde_json::json!(known_refused));
    metrics.insert("f76_expected".into(), serde_json::json!(PINNED_F76_HASHES.len() as u64));
    metrics.insert("f76_verified".into(), serde_json::json!(f76_verified));

    let report = GateReport {
        gate: GateId::G6Ledger,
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

fn format_mimg_drift(
    hash: u64,
    expected: &[NativeMimgWitness],
    actual: &[NativeMimgWitness],
) -> String {
    if expected.len() != actual.len() {
        return format!(
            "F76 shader {hash:016x} MIMG witness count drifted: expected {}, got {}",
            expected.len(),
            actual.len()
        );
    }
    for (idx, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
        if e != a {
            return format!(
                "F76 shader {hash:016x} MIMG witness[{idx}] drifted: expected (off={}, op={:#x}, name={:?}, words={:?}), got (off={}, op={:#x}, name={:?}, words={:?})",
                e.offset, e.opcode, e.name, e.words_le_hex, a.offset, a.opcode, a.name, a.words_le_hex
            );
        }
    }
    format!("F76 shader {hash:016x} MIMG witnesses differed")
}

pub fn capture_fault_ledger(
    observations: &[Observation],
    census: &IsaCensus,
) -> Result<FaultLedger, Vec<Issue>> {
    let (candidate, issues) = capture_fault_ledger_with_candidate(observations, census);
    if !issues.is_empty() {
        return Err(issues);
    }
    match candidate {
        Some(ledger) => Ok(ledger),
        None => Err(vec![ledger_issue(
            "invalid_captured_ledger",
            None,
            None,
            None,
            None,
            None,
            "captured ledger missing without issues".to_string(),
        )]),
    }
}

pub fn capture_fault_ledger_with_candidate(
    observations: &[Observation],
    census: &IsaCensus,
) -> (Option<FaultLedger>, Vec<Issue>) {
    let mut issues = Vec::new();
    let mut obs_map: BTreeMap<(u64, u32), &Observation> = BTreeMap::new();
    let mut refusals = Vec::new();

    for obs in observations {
        let k = (obs.key.id.title_be, obs.key.wave);
        if obs_map.insert(k, obs).is_some() {
            issues.push(ledger_issue(
                "duplicate_observation",
                Some(obs.key.canonical_key()),
                Some(obs.key.id.title_be),
                Some(obs.key.id.digest_le),
                Some(obs.key.wave),
                obs.stage,
                format!(
                    "duplicate observation for ({:016x}, w{})",
                    obs.key.id.title_be, obs.key.wave
                ),
            ));
            continue;
        }
        match &obs.outcome {
            Outcome::Emitted(_) => {}
            Outcome::Refused(info) => {
                if !ledger_eligible(&info.variant) {
                    issues.push(ledger_issue(
                        "non_unsupported_refusal",
                        Some(obs.key.canonical_key()),
                        Some(obs.key.id.title_be),
                        Some(obs.key.id.digest_le),
                        Some(obs.key.wave),
                        obs.stage,
                        format!(
                            "cannot capture non-V2 refusal variant {:?} ({})",
                            info.variant, info.reason
                        ),
                    ));
                    continue;
                }
                if !PARITY_WAVES.contains(&obs.key.wave) {
                    issues.push(ledger_issue(
                        "invalid_wave",
                        Some(obs.key.canonical_key()),
                        Some(obs.key.id.title_be),
                        Some(obs.key.id.digest_le),
                        Some(obs.key.wave),
                        obs.stage,
                        format!("cannot capture refusal with invalid wave {}", obs.key.wave),
                    ));
                    continue;
                }
                let Some(stage) = obs.stage else {
                    issues.push(ledger_issue(
                        "missing_stage",
                        Some(obs.key.canonical_key()),
                        Some(obs.key.id.title_be),
                        Some(obs.key.id.digest_le),
                        Some(obs.key.wave),
                        None,
                        format!(
                            "cannot capture refusal ({:016x}, w{}) without stage",
                            obs.key.id.title_be, obs.key.wave
                        ),
                    ));
                    continue;
                };
                if PINNED_F76_HASHES.contains(&obs.key.id.title_be) {
                    issues.push(ledger_issue(
                        "f76_translation_refused",
                        Some(obs.key.canonical_key()),
                        Some(obs.key.id.title_be),
                        Some(obs.key.id.digest_le),
                        Some(obs.key.wave),
                        Some(stage),
                        format!(
                            "pinned F76 shader {:016x} w{} refused translation: {}",
                            obs.key.id.title_be, obs.key.wave, info.reason
                        ),
                    ));
                    continue;
                }
                refusals.push(RefusalLedgerEntry {
                    title_be: obs.key.id.title_be,
                    stage,
                    wave: obs.key.wave,
                    variant: info.variant.clone(),
                    reason: info.reason.clone(),
                    offset: info.offset,
                });
            }
            Outcome::Faulted(info) => {
                issues.push(ledger_issue(
                    "capture_fault",
                    Some(obs.key.canonical_key()),
                    Some(obs.key.id.title_be),
                    Some(obs.key.id.digest_le),
                    Some(obs.key.wave),
                    obs.stage,
                    format!("cannot capture faulted observation {:?}: {}", info.kind, info.message),
                ));
            }
        }
    }

    let mut f76 = Vec::with_capacity(PINNED_F76_HASHES.len());
    for &hash in &PINNED_F76_HASHES {
        let key_str = f76_key(hash);
        for wave in PARITY_WAVES {
            match obs_map.get(&(hash, wave)) {
                None => issues.push(ledger_issue(
                    "f76_missing_wave",
                    Some(key_str.clone()),
                    Some(hash),
                    None,
                    Some(wave),
                    Some(HwStage::Cs),
                    format!("pinned F76 shader {hash:016x} missing w{wave} observation"),
                )),
                Some(obs) => match &obs.outcome {
                    Outcome::Emitted(facts) => {
                        if facts.stage != HwStage::Cs || facts.word_count < 5 {
                            issues.push(ledger_issue(
                                "f76_invalid_emitted",
                                Some(key_str.clone()),
                                Some(hash),
                                Some(obs.key.id.digest_le),
                                Some(wave),
                                Some(facts.stage),
                                format!(
                                    "pinned F76 shader {hash:016x} w{wave} emitted invalid module"
                                ),
                            ));
                        }
                    }
                    Outcome::Refused(_) | Outcome::Faulted(_) => {}
                },
            }
        }
        match census.f76_mimg_witnesses.get(&hash) {
            None => issues.push(ledger_issue(
                "f76_missing_census",
                Some(key_str),
                Some(hash),
                None,
                None,
                Some(HwStage::Cs),
                format!("pinned F76 shader {hash:016x} missing from IsaCensus"),
            )),
            Some((stage, witnesses)) => {
                if *stage != HwStage::Cs {
                    issues.push(ledger_issue(
                        "f76_stage_mismatch",
                        Some(key_str),
                        Some(hash),
                        None,
                        None,
                        Some(*stage),
                        format!(
                            "pinned F76 shader {hash:016x} has census stage {}, expected Cs",
                            stage_name(*stage)
                        ),
                    ));
                } else if witnesses.is_empty() {
                    issues.push(ledger_issue(
                        "f76_empty_mimg",
                        Some(key_str),
                        Some(hash),
                        None,
                        None,
                        Some(*stage),
                        format!("pinned F76 shader {hash:016x} has empty MIMG witness list"),
                    ));
                } else {
                    let mut mimg = witnesses.clone();
                    mimg.sort();
                    f76.push(F76LedgerEntry { title_be: hash, stage: *stage, mimg });
                }
            }
        }
    }

    refusals.sort_by_key(|r| (r.title_be, r.wave));
    f76.sort_by_key(|f| f.title_be);
    let ledger = FaultLedger {
        schema: FAULT_LEDGER_SCHEMA_VERSION.to_string(),
        refusals,
        f76,
    };
    let candidate = match validate_fault_ledger(&ledger) {
        Ok(()) => Some(ledger),
        Err(msg) => {
            if issues.is_empty() {
                issues.push(ledger_issue(
                    "invalid_captured_ledger",
                    None,
                    None,
                    None,
                    None,
                    None,
                    msg,
                ));
            }
            None
        }
    };
    (candidate, issues)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parity::{
        FaultInfo, FaultKind, ModuleFacts, ModuleKey, RefusalInfo, ShaderId, ViewMap,
    };
    use crate::scan::Counts;
    use vesuvite_shader::emit_spirv::{FormBase, LocalWaves, SpirvForm};

    /// Rows of the pinned refusals: one a wave.
    const PINNED: usize = 2 * V2_PINNED_REFUSALS.len();

    fn dummy_facts(stage: HwStage) -> Box<ModuleFacts> {
        Box::new(ModuleFacts {
            compiler: vesuvite_shader::CompilerProvenance::V2,
            stage,
            word_count: 64,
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
            push_plan: None,
            view_map: ViewMap::default(),
            distinct_table_cross_type_pairs: 0,
        })
    }

    fn make_emitted(title_be: u64, wave: u32, stage: HwStage) -> Observation {
        Observation {
            key: ModuleKey { id: ShaderId { title_be, digest_le: title_be ^ 1 }, wave },
            stage: Some(stage),
            outcome: Outcome::Emitted(dummy_facts(stage)),
            descriptor_issues: Vec::new(),
            feature_issues: Vec::new(),
        }
    }

    fn make_refused(
        title_be: u64,
        wave: u32,
        stage: HwStage,
        variant: &str,
        reason: &str,
        offset: usize,
    ) -> Observation {
        Observation {
            key: ModuleKey { id: ShaderId { title_be, digest_le: title_be ^ 1 }, wave },
            stage: Some(stage),
            outcome: Outcome::Refused(RefusalInfo {
                profile_id: format!("linux-w{wave}-v1"),
                variant: variant.to_string(),
                reason: reason.to_string(),
                offset,
            }),
            descriptor_issues: Vec::new(),
            feature_issues: Vec::new(),
        }
    }

    fn make_faulted(title_be: u64, wave: u32, stage: HwStage, kind: FaultKind) -> Observation {
        Observation {
            key: ModuleKey { id: ShaderId { title_be, digest_le: title_be ^ 1 }, wave },
            stage: Some(stage),
            outcome: Outcome::Faulted(FaultInfo {
                profile_id: format!("linux-w{wave}-v1"),
                kind,
                message: "simulated fault".to_string(),
                offset: Some(12),
            }),
            descriptor_issues: Vec::new(),
            feature_issues: Vec::new(),
        }
    }

    fn sample_mimg(offset: u32) -> NativeMimgWitness {
        NativeMimgWitness {
            offset,
            opcode: 0x01,
            name: "image_load".to_string(),
            words_le_hex: "f0000100 00000001".to_string(),
        }
    }

    fn build_clean_fixture() -> (FaultLedger, Vec<Observation>, IsaCensus, BTreeMap<u64, HwStage>) {
        let ok_hash = 0x2000_0000_0000_0001u64;
        let mut corpus_stages = BTreeMap::new();
        let mut observations = Vec::new();
        let mut census = IsaCensus::default();

        corpus_stages.insert(ok_hash, HwStage::Ps);
        for wave in PARITY_WAVES {
            observations.push(make_emitted(ok_hash, wave, HwStage::Ps));
        }

        for &(h, variant, reason, offset) in &V2_PINNED_REFUSALS {
            corpus_stages.insert(h, HwStage::Cs);
            for wave in PARITY_WAVES {
                observations.push(make_refused(h, wave, HwStage::Cs, variant, reason, offset));
            }
        }

        for (i, &h) in PINNED_F76_HASHES.iter().enumerate() {
            corpus_stages.insert(h, HwStage::Cs);
            for wave in PARITY_WAVES {
                observations.push(make_emitted(h, wave, HwStage::Cs));
            }
            census
                .f76_mimg_witnesses
                .insert(h, (HwStage::Cs, vec![sample_mimg((i as u32 + 1) * 16)]));
        }

        let ledger = capture_fault_ledger(&observations, &census).expect("capture clean ledger");
        (ledger, observations, census, corpus_stages)
    }

    #[test]
    fn exact_bilateral_refusals_and_four_f76_pass() {
        let (ledger, observations, census, corpus_stages) = build_clean_fixture();
        assert_eq!(ledger.refusals.len(), PINNED);
        assert_eq!(ledger.f76.len(), 4);
        let json = serde_json::to_string_pretty(&ledger).expect("serialize");
        let parsed = load_fault_ledger_str(&json).expect("reload strict");
        assert_eq!(parsed, ledger);

        let (report, issues) = verify_ledger(CompilerProvenance::V2, &parsed, &observations, &census, &corpus_stages);
        assert!(issues.is_empty(), "unexpected issues: {issues:?}");
        assert_eq!(report.status, GateStatus::Pass);
        assert!(report.counts.balanced());
        assert_eq!(report.counts.expected, 2 * (1 + 4) + PINNED as u64 + 4);
        assert_eq!(report.counts.refused, PINNED as u64);
        assert_eq!(report.known_refused, PINNED as u64);
        assert_eq!(report.counts.faulted, 0);
        assert_eq!(report.counts.skipped, 0);
    }

    #[test]
    fn duplicate_json_object_key_is_rejected() {
        let (ledger, _, _, _) = build_clean_fixture();
        let json = serde_json::to_string(&ledger).expect("serialize");
        let dup = format!("{{\"schema\":\"{}\",\"schema\":\"{}\",\"refusals\":[],\"f76\":[]}}", FAULT_LEDGER_SCHEMA_VERSION, FAULT_LEDGER_SCHEMA_VERSION);
        assert!(load_fault_ledger_str(&dup).is_err());
        let escaped_dup = r#"{"a": 1, "\u0061": 2}"#;
        assert!(check_no_duplicate_json_keys(escaped_dup).is_err());
        let nested_dup = json.replacen("\"offset\":", "\"offset\":0,\"offset\":", 1);
        assert!(load_fault_ledger_str(&nested_dup).is_err());
    }

    #[test]
    fn duplicate_logical_refusal_row_is_rejected() {
        let (mut ledger, _, _, _) = build_clean_fixture();
        let first = ledger.refusals[0].clone();
        ledger.refusals.push(first);
        let json = serde_json::to_string(&ledger).expect("serialize");
        let err = load_fault_ledger_str(&json).unwrap_err();
        assert!(err.contains("duplicate refusal"), "{err}");
    }

    #[test]
    fn empty_f76_mimg_witness_list_is_rejected() {
        let (mut ledger, _, _, _) = build_clean_fixture();
        ledger.f76[0].mimg.clear();
        let json = serde_json::to_string(&ledger).expect("serialize");
        let err = load_fault_ledger_str(&json).unwrap_err();
        assert!(err.contains("empty mimg"), "{err}");
    }

    #[test]
    fn edited_f76_hash_set_mismatching_compile_time_pin_is_rejected() {
        let (mut ledger, _, _, _) = build_clean_fixture();
        ledger.f76[0].title_be = 0xdead_beef_cafe_babe;
        let json = serde_json::to_string(&ledger).expect("serialize");
        let err = load_fault_ledger_str(&json).unwrap_err();
        assert!(err.contains("PINNED_F76_HASHES"), "{err}");
    }

    #[test]
    fn unlisted_refusal_fails() {
        let (ledger, mut observations, census, corpus_stages) = build_clean_fixture();
        let ok_obs = observations
            .iter_mut()
            .find(|o| o.key.id.title_be == 0x2000_0000_0000_0001 && o.key.wave == 32)
            .expect("ok obs");
        ok_obs.outcome = Outcome::Refused(RefusalInfo {
            profile_id: "linux-w32-v2".into(),
            variant: "V2Refused:Emit".into(),
            reason: "new_refusal".into(),
            offset: 8,
        });
        let (report, issues) = verify_ledger(CompilerProvenance::V2, &ledger, &observations, &census, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "unlisted_refusal"));
        assert_eq!(report.counts.refused, PINNED as u64 + 1);
        assert_eq!(report.known_refused, PINNED as u64);
    }

    #[test]
    fn reason_and_offset_drift_fail() {
        let (ledger, mut observations, census, corpus_stages) = build_clean_fixture();
        let target = observations
            .iter_mut()
            .find(|o| o.key.id.title_be == V2_PINNED_REFUSALS[0].0 && o.key.wave == 64)
            .expect("refusal obs");
        if let Outcome::Refused(ref mut info) = target.outcome {
            info.reason = "drifted_reason".into();
            info.offset = 999;
        }
        let (report, issues) = verify_ledger(CompilerProvenance::V2, &ledger, &observations, &census, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "ledger_mismatch"));
        assert_eq!(report.known_refused, PINNED as u64 - 1);
    }

    #[test]
    fn stale_ledger_success_fails() {
        let (ledger, mut observations, census, corpus_stages) = build_clean_fixture();
        let target = observations
            .iter_mut()
            .find(|o| o.key.id.title_be == V2_PINNED_REFUSALS[1].0 && o.key.wave == 32)
            .expect("refusal obs");
        target.outcome = Outcome::Emitted(dummy_facts(HwStage::Cs));
        let (report, issues) = verify_ledger(CompilerProvenance::V2, &ledger, &observations, &census, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "stale_ledger_success"));
    }

    #[test]
    fn stale_ledger_missing_fails() {
        let (ledger, mut observations, census, mut corpus_stages) = build_clean_fixture();
        let vanished = V2_PINNED_REFUSALS[2].0;
        corpus_stages.remove(&vanished);
        observations.retain(|o| o.key.id.title_be != vanished);
        let (report, issues) = verify_ledger(CompilerProvenance::V2, &ledger, &observations, &census, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "stale_ledger_missing"));
    }

    #[test]
    fn panic_or_fault_disguised_as_refusal_fails() {
        let (ledger, mut observations, census, corpus_stages) = build_clean_fixture();
        let target_a = observations
            .iter_mut()
            .find(|o| o.key.id.title_be == V2_PINNED_REFUSALS[3].0 && o.key.wave == 32)
            .expect("obs a");
        target_a.outcome = Outcome::Refused(RefusalInfo {
            profile_id: "linux-w32-v2".into(),
            variant: "Panic".into(),
            reason: "V2Refused:Emit".into(),
            offset: 12,
        });
        let target_b = observations
            .iter_mut()
            .find(|o| o.key.id.title_be == V2_PINNED_REFUSALS[3].0 && o.key.wave == 64)
            .expect("obs b");
        *target_b = make_faulted(V2_PINNED_REFUSALS[3].0, 64, HwStage::Cs, FaultKind::Panic);

        let (report, issues) = verify_ledger(CompilerProvenance::V2, &ledger, &observations, &census, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "non_unsupported_refusal"));
        assert!(issues.iter().any(|i| i.code == "translation_fault"));
        assert_eq!(report.counts.faulted, 1);
    }

    #[test]
    fn f76_translation_refusal_fails() {
        let (ledger, mut observations, census, corpus_stages) = build_clean_fixture();
        let f76_hash = PINNED_F76_HASHES[0];
        let target = observations
            .iter_mut()
            .find(|o| o.key.id.title_be == f76_hash && o.key.wave == 64)
            .expect("f76 obs");
        target.outcome = Outcome::Refused(RefusalInfo {
            profile_id: "linux-w64-v2".into(),
            variant: "V2Refused:Emit".into(),
            reason: "unexpected_f76_refusal".into(),
            offset: 4,
        });
        let (report, issues) = verify_ledger(CompilerProvenance::V2, &ledger, &observations, &census, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "f76_translation_refused"));
    }

    #[test]
    fn f76_mimg_witness_drift_fails() {
        let (ledger, observations, mut census, corpus_stages) = build_clean_fixture();
        let f76_hash = PINNED_F76_HASHES[1];
        census.f76_mimg_witnesses.get_mut(&f76_hash).expect("f76 census").1[0].words_le_hex =
            "deadbeef 00000001".to_string();
        let (report, issues) = verify_ledger(CompilerProvenance::V2, &ledger, &observations, &census, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "f76_mimg_drift"));
    }

    fn real_faults_v1() -> FaultLedger {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("baselines/faults-v1.json");
        load_fault_ledger(&path).expect("load faults-v1.json")
    }

    fn v2_refused(title_be: u64, wave: u32, variant: &str, reason: &str, offset: usize) -> Observation {
        let mut obs = make_refused(title_be, wave, HwStage::Cs, variant, reason, offset);
        if let Outcome::Refused(ref mut info) = obs.outcome {
            info.profile_id = format!("linux-w{wave}-v2");
        }
        obs
    }

    fn build_v2_fixture() -> (FaultLedger, Vec<Observation>, IsaCensus, BTreeMap<u64, HwStage>) {
        let ledger = real_faults_v1();
        let ok_hash = 0x2000_0000_0000_0001u64;
        let mut corpus_stages = BTreeMap::from([(ok_hash, HwStage::Ps)]);
        let mut observations: Vec<Observation> =
            PARITY_WAVES.into_iter().map(|w| make_emitted(ok_hash, w, HwStage::Ps)).collect();
        for &(h, variant, reason, offset) in &V2_PINNED_REFUSALS {
            corpus_stages.insert(h, HwStage::Cs);
            for wave in PARITY_WAVES {
                observations.push(v2_refused(h, wave, variant, reason, offset));
            }
        }
        let mut census = IsaCensus::default();
        for entry in &ledger.f76 {
            corpus_stages.insert(entry.title_be, HwStage::Cs);
            for wave in PARITY_WAVES {
                observations.push(make_emitted(entry.title_be, wave, HwStage::Cs));
            }
            census.f76_mimg_witnesses.insert(entry.title_be, (HwStage::Cs, entry.mimg.clone()));
        }
        (ledger, observations, census, corpus_stages)
    }

    fn v2_target(observations: &mut [Observation], title_be: u64, wave: u32) -> &mut RefusalInfo {
        let obs = observations
            .iter_mut()
            .find(|o| o.key.id.title_be == title_be && o.key.wave == wave)
            .expect("v2 obs");
        match obs.outcome {
            Outcome::Refused(ref mut info) => info,
            _ => panic!("expected refusal"),
        }
    }

    #[test]
    fn v2_pins_cover_exactly_the_v1_ledger_rows() {
        let ledger = real_faults_v1();
        let v1: BTreeSet<(u64, u32)> = ledger.refusals.iter().map(|r| (r.title_be, r.wave)).collect();
        let v2: BTreeSet<(u64, u32)> = v2_pinned_refusal_rows().iter().map(|r| (r.title_be, r.wave)).collect();
        assert_eq!(v2.len(), PINNED);
        assert_eq!(v1, v2);
    }

    #[test]
    fn v2_exact_pinned_refusals_pass() {
        let (ledger, observations, census, corpus_stages) = build_v2_fixture();
        let (report, issues) =
            verify_ledger(CompilerProvenance::V2, &ledger, &observations, &census, &corpus_stages);
        assert!(issues.is_empty(), "unexpected issues: {issues:?}");
        assert_eq!(report.status, GateStatus::Pass);
        assert_eq!(report.counts.refused, PINNED as u64);
        assert_eq!(report.known_refused, PINNED as u64);
        assert_eq!(report.metrics["ledger_refusals_matched"], PINNED);
    }

    #[test]
    fn legacy_unsupported_observations_fail_under_v2_ledger_rules() {
        let (ledger, mut observations, census, corpus_stages) = build_v2_fixture();
        for obs in &mut observations {
            if let Outcome::Refused(ref mut info) = obs.outcome {
                info.variant = "Unsupported".into();
            }
        }
        let (report, issues) =
            verify_ledger(CompilerProvenance::V2, &ledger, &observations, &census, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert_eq!(report.known_refused, 0);
        assert!(issues.iter().any(|i| i.code == "non_unsupported_refusal"));
    }

    #[test]
    fn v2_wrong_variant_reason_or_offset_fails_closed() {
        let pinned = V2_PINNED_REFUSALS[1].0;
        let mutations: [fn(&mut RefusalInfo); 4] = [
            |i| i.variant = "V2Refused:Lift".into(),
            |i| i.reason = "another reason".into(),
            |i| i.offset += 4,
            |i| i.variant = "Unsupported".into(),
        ];
        for (n, mutate) in mutations.iter().enumerate() {
            let (ledger, mut observations, census, corpus_stages) = build_v2_fixture();
            mutate(v2_target(&mut observations, pinned, 32));
            let (report, issues) =
                verify_ledger(CompilerProvenance::V2, &ledger, &observations, &census, &corpus_stages);
            assert_eq!(report.status, GateStatus::Fail, "mutation {n}");
            assert_eq!(report.known_refused, PINNED as u64 - 1, "mutation {n}");
            let want = if n == 3 { "non_unsupported_refusal" } else { "ledger_mismatch" };
            assert!(issues.iter().any(|i| i.code == want), "mutation {n}: {issues:?}");
        }
    }

    #[test]
    fn v2_unlisted_refusal_fails_closed() {
        let (ledger, mut observations, census, corpus_stages) = build_v2_fixture();
        let ok = observations
            .iter_mut()
            .find(|o| o.key.id.title_be == 0x2000_0000_0000_0001 && o.key.wave == 64)
            .expect("ok obs");
        *ok = v2_refused(0x2000_0000_0000_0001, 64, "V2Refused:Emit", "program counter read as data", 0);
        ok.stage = Some(HwStage::Ps);
        let (report, issues) =
            verify_ledger(CompilerProvenance::V2, &ledger, &observations, &census, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "unlisted_refusal"));
        assert_eq!(report.counts.refused, PINNED as u64 + 1);
        assert_eq!(report.known_refused, PINNED as u64);
    }

    #[test]
    fn v2_pin_rows_diverging_from_the_ledger_fail() {
        let (mut ledger, observations, census, corpus_stages) = build_v2_fixture();
        ledger.refusals.retain(|r| r.title_be != V2_PINNED_REFUSALS[0].0);
        let (report, issues) =
            verify_ledger(CompilerProvenance::V2, &ledger, &observations, &census, &corpus_stages);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "v2_pin_rows_diverge"));
    }

    /// The game would draw nothing where the compiler gives no module and no replacement stands in for it.
    #[test]
    fn every_pinned_refusal_has_its_hand_written_replacement() {
        let config: crate::parity::ParityBaselineConfig = serde_json::from_str(include_str!("../baselines/parity-v1.json")).expect("baseline");
        let refused: BTreeSet<u64> = config.replacements.pinned_active.iter().filter(|p| p.is_rt_refusal).map(|p| p.title_be).collect();
        assert_eq!(refused, V2_PINNED_REFUSALS.iter().map(|row| row.0).collect(), "the replacements the gate asks for");
        let sources = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        for hash in refused {
            for kind in ["hlsl", "views", "interface"] {
                let file = sources.join(format!("{hash:016x}.compute.{kind}"));
                assert!(file.is_file(), "{} is missing", file.display());
            }
        }
    }

    #[test]
    #[ignore = "needs the local created-shaders.bin corpus"]
    fn the_compiler_refuses_the_pinned_programs_as_pinned_on_both_waves() {
        let path = std::env::var("TEST_CORPUS").expect("TEST_CORPUS=<created-shaders.bin>");
        let data = std::fs::read(path).expect("the corpus");
        let corpus = crate::run::parse_corpus(&data, None).expect("the corpus reads");
        let config: crate::parity::ParityBaselineConfig = serde_json::from_str(include_str!("../baselines/parity-v1.json")).expect("baseline");
        let mut asked = 0;
        for wave in PARITY_WAVES {
            let options = config.profile_for_wave(wave).expect("profile").spirv_options();
            for &(_, container) in &corpus.shaders {
                let hash = crate::parity::ShaderId::from_container_bytes(container).expect("an id").title_be;
                let Some((_, reason, offset)) = v2_pinned_refusal(hash) else { continue };
                asked += 1;
                let error = vesuvite_shader::translate_selected(container, &options).err().unwrap_or_else(|| panic!("{hash:016x} w{wave} has a module now"));
                let vesuvite_shader::SelectFailure::Refused { offset: at, obligation, .. } = error.error else { panic!("{hash:016x} w{wave}: {:?}", error.error) };
                assert_eq!((obligation, at), (reason, Some(offset)), "{hash:016x} w{wave}");
            }
        }
        assert_eq!(asked, PINNED);
    }
}
