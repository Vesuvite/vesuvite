use crate::parity::{
    BudgetRow, Budgets, Counts6, GateId, GateReport, GateStatus, HotTag, Issue, ModuleKey,
    Observation, Outcome, PARITY_SCANNER_ID, PARITY_WAVES, PartialSelection, Severity, ShaderId,
    SubGateReport, format_hex64, mod_key, parse_hex64_strict, parse_stage, stage_name,
};
use crate::spirv::walk;
use vesuvite_shader::emit_spirv::types::op;
use vesuvite_shader::{CompilerProvenance, HwStage};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

pub const PINNED_HOT_SHADER_COUNT: usize = 144;
pub const PINNED_PRIMARY_SHADER_COUNT: usize = 8;

const TSV_COLUMNS: &str = "title_be\tdigest_le\twave\tstage\tdead_latches\twords\thot_tag";

pub const GAMEPLAY_MESH_PAIRS: [(u64, u64); 50] = [
    (0xa6a6702e5c2a8ba9, 0x43fc2af1f70920f1),
    (0xdf4b2c7798c14c90, 0xd9fcb8a4425fc59b),
    (0x244ca58c13650317, 0x73644c6a0b7b5b35),
    (0xadc5c689b0552cc2, 0x64ea0f3428db6a24),
    (0xfd08d25a8c755b78, 0x11f05e25425baf60),
    (0xd27a28b2a81e6227, 0x939cfeb940ab3530),
    (0x244ca58c13650317, 0x97175c2c1a214a2f),
    (0xf0c7efd2aceb2aaa, 0x7d85c9cab3c80721),
    (0xf4fa58d124fdc362, 0x01444918b01f75f2),
    (0xc89489afd89ee7f0, 0x59b1ba494f18c894),
    (0x89a622617919c92a, 0x6539386abadf88c7),
    (0xf841ad74ec6e7367, 0x6695d7f5e3f6d351),
    (0xff2afa5e9a460ff0, 0x3084ebdc38f9b9ec),
    (0x903776ba469c8bac, 0x47ec43235084505f),
    (0x5bd95fdec765c0d6, 0x398971d1222d8f95),
    (0xc3ba22ec6fc5dd4a, 0xf23ac5187c49056a),
    (0xfd08d25a8c755b78, 0x2af15279e972b948),
    (0x093c64546c55554e, 0x818a9a0ec6a53abb),
    (0x9d81dbdaa685de5f, 0xd48516f283cc78d9),
    (0x3b408d7e675fddc5, 0xc5d4ff74b695d1f2),
    (0x1ac06b126e55082b, 0xd91190df1426cc9c),
    (0x3a087a87f2a2ad3c, 0x89069e131eabee03),
    (0xfe660f2d6d57de76, 0xb0e293b1b8fa5a77),
    (0x18bbb989c875c8fb, 0x2af15279e972b948),
    (0xba8d52f4ea1a1bac, 0xb37565055f2f7d3b),
    (0xb9ed861b05394e93, 0xf7e1d1eb6ccd3923),
    (0xb7a81f5b96f4ca93, 0x43e24028d4a1faef),
    (0x18bbb989c875c8fb, 0x11f05e25425baf60),
    (0x380b405ddff5e093, 0x6b243b1af419b934),
    (0xadb3ace598f95ee2, 0x84fa3f0e36ec63f4),
    (0xbad29c92addfa881, 0x26319e68357cef57),
    (0xda22b2adfd4f76d3, 0xd4f7cbbbf181e452),
    (0x090efc0cef5eb988, 0x823fea5847ec6d4d),
    (0xf1c62d49965f1c8b, 0x3a04b4c364e17249),
    (0x1fa95eef5c15717d, 0xd4a26c61d22bc186),
    (0xbb8e58b3ddd93bfd, 0x0f4693d56bb63abc),
    (0xba9865c71b8d1947, 0xa6e15c9b7799fbf5),
    (0x1c451759513efb4c, 0x64d9a8c65c927eaf),
    (0x755e7d4e4c137918, 0x7f44975302e32c80),
    (0xf698acc9d4fa6bba, 0x9a326171ff144fc9),
    (0x8321022826281144, 0x659fd97066bea4fc),
    (0x93b71ecaee341239, 0x41a3abc010f0e04d),
    (0x60f9746372f4ad2d, 0xdb07933e964ee6d6),
    (0x29f7805ffefc2e63, 0x4b3d2c8f7a15e7a1),
    (0x31c6eff3a81e08d9, 0x59896277ae8f8dac),
    (0x945ebe8ac96f3b06, 0x18667fd598832386),
    (0x0a2ea81ca59d6510, 0x19acd330dacc8f32),
    (0x8c8f0165ddd5199d, 0x4cde906781d9b043),
    (0x0a2ea81ca59d6510, 0x4b3d2c8f7a15e7a1),
    (0xd4111a6e6ea49d91, 0xc0a7fe77b1862e10),
];

pub const GAMEPLAY_VERTEX_PAIRS: [(u64, u64); 30] = [
    (0x261e81368a8b7838, 0x9cffa7bb2f7674a4),
    (0x25ebc92075b62822, 0x48e74d16cbfa45e3),
    (0x4e35b816f2f91d68, 0x659fe9cae59dbd88),
    (0x72c739b61097456d, 0x6118bc6caf96212f),
    (0x1df91ec81a678fd0, 0x2d0cace65bc05bb2),
    (0x25ebc92075b62822, 0x21e71a8255a23fba),
    (0x0602c2384acbb3b2, 0xa78d088fa55aa495),
    (0xb3ba0ef9ee352720, 0x7115e46a79c78f98),
    (0x5d81780e36bf1a03, 0x3d47668f90fc7155),
    (0x25ebc92075b62822, 0xa944b2f732760372),
    (0x25ebc92075b62822, 0x01999631eaafe981),
    (0x7affbd5bbaa830f3, 0x6318f669e4f17d65),
    (0xdea09b0bb4ee04b3, 0x87e1b24c2ba5f304),
    (0xf7f331c8c5b3a0d8, 0x3bfe730f7e24ee1a),
    (0xdfafaf385b2f94e8, 0x06295fb1d1aefb78),
    (0xd166c341988178de, 0xe370f602fa0db9b2),
    (0x58d926085fca4999, 0xedc1cad8ffb79bc9),
    (0x24abbd85477b8da6, 0x4536a8bd77616602),
    (0x25ebc92075b62822, 0xe3bcc5316b65b7b0),
    (0xe38865315b050ed9, 0x62306a1922b106e8),
    (0xbbc8a9d9207f6dcf, 0x82ba5eae46a856a4),
    (0x022926508d7aa8ba, 0xc3f65a5eb6b8cbb3),
    (0x5d627391703fcb4c, 0x4a399c417a239bc8),
    (0x25ebc92075b62822, 0xe5a6ec7657990b89),
    (0x80cb958cde505e15, 0xf9bf13c6c099ccec),
    (0xedf57b4b2a271c0b, 0x8751a6c86d96574a),
    (0x25ebc92075b62822, 0x1702071f810bed34),
    (0x25ebc92075b62822, 0xa9a0b814cd938ec0),
    (0x25ebc92075b62822, 0x78a7a69c077ecfdc),
    (0x25ebc92075b62822, 0xe719b4c6e4da60b5),
];

pub fn hot_tag_for(title_be: u64) -> HotTag {
    for &(first, second) in &GAMEPLAY_MESH_PAIRS[..4] {
        if title_be == first || title_be == second {
            return HotTag::Primary;
        }
    }
    for &(first, second) in &GAMEPLAY_MESH_PAIRS[4..] {
        if title_be == first || title_be == second {
            return HotTag::Hot;
        }
    }
    for &(first, second) in &GAMEPLAY_VERTEX_PAIRS {
        if title_be == first || title_be == second {
            return HotTag::Hot;
        }
    }
    HotTag::None
}

pub fn pinned_hot_shaders() -> BTreeMap<u64, HotTag> {
    let mut map = BTreeMap::new();
    for &(first, second) in &GAMEPLAY_MESH_PAIRS {
        map.insert(first, HotTag::Hot);
        map.insert(second, HotTag::Hot);
    }
    for &(first, second) in &GAMEPLAY_VERTEX_PAIRS {
        map.insert(first, HotTag::Hot);
        map.insert(second, HotTag::Hot);
    }
    for &(first, second) in &GAMEPLAY_MESH_PAIRS[..4] {
        map.insert(first, HotTag::Primary);
        map.insert(second, HotTag::Primary);
    }
    map
}

fn hot_tag_str(tag: HotTag) -> &'static str {
    match tag {
        HotTag::None => "none",
        HotTag::Hot => "hot",
        HotTag::Primary => "primary",
    }
}

fn parse_hot_tag(s: &str) -> Result<HotTag, String> {
    match s {
        "none" => Ok(HotTag::None),
        "hot" => Ok(HotTag::Hot),
        "primary" => Ok(HotTag::Primary),
        _ => Err(format!("unknown hot_tag {s:?}")),
    }
}

pub fn format_budgets_tsv(budgets: &Budgets) -> String {
    let pinned_hot_count = budgets.rows.values().filter(|r| r.hot_tag != HotTag::None).count();
    let pinned_mesh_count = budgets.rows.values().filter(|r| r.stage == HwStage::Ms && r.wave == 32).count();
    let mut out = String::with_capacity(256 + budgets.rows.len() * 64);
    let _ = writeln!(out, "# scanner={}", budgets.scanner);
    let _ = writeln!(out, "# pinned_w32_mesh_total={}", budgets.w32_mesh_total_words);
    let _ = writeln!(out, "# pinned_hot_count={pinned_hot_count}");
    let _ = writeln!(out, "# pinned_mesh_count={pinned_mesh_count}");
    out.push_str(TSV_COLUMNS);
    out.push('\n');
    for row in budgets.rows.values() {
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}",
            format_hex64(row.title_be),
            format_hex64(row.digest_le),
            row.wave,
            stage_name(row.stage),
            row.dead_latches,
            row.words,
            hot_tag_str(row.hot_tag),
        );
    }
    out
}

pub fn parse_budgets_tsv(text: &str) -> Result<Budgets, String> {
    let mut scanner: Option<String> = None;
    let mut pinned_w32_mesh_total: Option<u64> = None;
    let mut pinned_hot_count: Option<usize> = None;
    let mut pinned_mesh_count: Option<usize> = None;
    let mut saw_columns = false;
    let mut rows = BTreeMap::new();

    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('#') {
            if saw_columns {
                return Err(format!("budgets TSV line {line_no}: unexpected comment after table header"));
            }
            let meta = rest.trim();
            let Some((key, val)) = meta.split_once('=') else {
                return Err(format!("budgets TSV line {line_no}: malformed metadata header {line:?}"));
            };
            let key = key.trim();
            let val = val.trim();
            match key {
                "scanner" => {
                    if scanner.replace(val.to_string()).is_some() {
                        return Err(format!("budgets TSV line {line_no}: duplicate scanner header"));
                    }
                }
                "pinned_w32_mesh_total" => {
                    let parsed = val
                        .parse::<u64>()
                        .map_err(|e| format!("budgets TSV line {line_no}: invalid pinned_w32_mesh_total: {e}"))?;
                    if pinned_w32_mesh_total.replace(parsed).is_some() {
                        return Err(format!("budgets TSV line {line_no}: duplicate pinned_w32_mesh_total header"));
                    }
                }
                "pinned_hot_count" => {
                    let parsed = val
                        .parse::<usize>()
                        .map_err(|e| format!("budgets TSV line {line_no}: invalid pinned_hot_count: {e}"))?;
                    if pinned_hot_count.replace(parsed).is_some() {
                        return Err(format!("budgets TSV line {line_no}: duplicate pinned_hot_count header"));
                    }
                }
                "pinned_mesh_count" => {
                    let parsed = val
                        .parse::<usize>()
                        .map_err(|e| format!("budgets TSV line {line_no}: invalid pinned_mesh_count: {e}"))?;
                    if pinned_mesh_count.replace(parsed).is_some() {
                        return Err(format!("budgets TSV line {line_no}: duplicate pinned_mesh_count header"));
                    }
                }
                _ => return Err(format!("budgets TSV line {line_no}: unknown metadata key {key:?}")),
            }
            continue;
        }
        if !saw_columns {
            if line != TSV_COLUMNS {
                return Err(format!(
                    "budgets TSV line {line_no}: expected column header {TSV_COLUMNS:?}, got {line:?}"
                ));
            }
            saw_columns = true;
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 7 {
            return Err(format!("budgets TSV line {line_no}: expected 7 columns, got {}", cols.len()));
        }
        let title_be = parse_hex64_strict(cols[0])
            .map_err(|e| format!("budgets TSV line {line_no}: invalid title_be: {e}"))?;
        let digest_le = parse_hex64_strict(cols[1])
            .map_err(|e| format!("budgets TSV line {line_no}: invalid digest_le: {e}"))?;
        let wave = cols[2]
            .parse::<u32>()
            .map_err(|e| format!("budgets TSV line {line_no}: invalid wave {:?}: {e}", cols[2]))?;
        if !PARITY_WAVES.contains(&wave) {
            return Err(format!("budgets TSV line {line_no}: unsupported wave {wave}"));
        }
        let stage = parse_stage(cols[3])
            .ok_or_else(|| format!("budgets TSV line {line_no}: unknown stage {:?}", cols[3]))?;
        let dead_latches = cols[4]
            .parse::<u32>()
            .map_err(|e| format!("budgets TSV line {line_no}: invalid dead_latches {:?}: {e}", cols[4]))?;
        let words = cols[5]
            .parse::<u32>()
            .map_err(|e| format!("budgets TSV line {line_no}: invalid words {:?}: {e}", cols[5]))?;
        let hot_tag = parse_hot_tag(cols[6])
            .map_err(|e| format!("budgets TSV line {line_no}: {e}"))?;
        let row = BudgetRow { title_be, digest_le, wave, stage, dead_latches, words, hot_tag };
        if rows.insert((title_be, wave), row).is_some() {
            return Err(format!(
                "budgets TSV line {line_no}: duplicate key ({}, w{wave})",
                format_hex64(title_be)
            ));
        }
    }

    if !saw_columns {
        return Err("budgets TSV missing column header".to_string());
    }
    let scanner = scanner.ok_or_else(|| "budgets TSV missing # scanner=... header".to_string())?;
    if scanner != PARITY_SCANNER_ID {
        return Err(format!(
            "budgets TSV scanner mismatch: expected {PARITY_SCANNER_ID:?}, got {scanner:?}"
        ));
    }
    let w32_mesh_total_words =
        pinned_w32_mesh_total.ok_or_else(|| "budgets TSV missing # pinned_w32_mesh_total=... header".to_string())?;
    let expected_hot =
        pinned_hot_count.ok_or_else(|| "budgets TSV missing # pinned_hot_count=... header".to_string())?;
    let actual_hot = rows.values().filter(|r| r.hot_tag != HotTag::None).count();
    if actual_hot != expected_hot {
        return Err(format!(
            "budgets TSV pinned_hot_count mismatch: header {expected_hot} != actual {actual_hot}"
        ));
    }
    let expected_mesh =
        pinned_mesh_count.ok_or_else(|| "budgets TSV missing # pinned_mesh_count=... header".to_string())?;
    let actual_mesh = rows.values().filter(|r| r.stage == HwStage::Ms && r.wave == 32).count();
    if actual_mesh != expected_mesh {
        return Err(format!(
            "budgets TSV pinned_mesh_count mismatch: header {expected_mesh} != actual {actual_mesh}"
        ));
    }

    Ok(Budgets { scanner, w32_mesh_total_words, rows })
}

pub fn load_budgets(path: &Path) -> Result<Budgets, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read budgets {}: {e}", path.display()))?;
    parse_budgets_tsv(&text).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn write_budgets(budgets: &Budgets, path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
    }
    let text = format_budgets_tsv(budgets);
    std::fs::write(path, text)
        .map_err(|e| format!("failed to write budgets {}: {e}", path.display()))
}

pub fn capture_budgets(observations: &[Observation]) -> Budgets {
    let mut rows = BTreeMap::new();
    for obs in observations {
        if let Outcome::Emitted(facts) = &obs.outcome {
            let title_be = obs.key.id.title_be;
            let row = BudgetRow {
                title_be,
                digest_le: obs.key.id.digest_le,
                wave: obs.key.wave,
                stage: facts.stage,
                dead_latches: facts.dead_latches,
                words: facts.word_count,
                hot_tag: hot_tag_for(title_be),
            };
            rows.insert((title_be, obs.key.wave), row);
        }
    }
    let w32_mesh_total_words = rows
        .values()
        .filter(|r| r.stage == HwStage::Ms && r.wave == 32)
        .map(|r| u64::from(r.words))
        .sum();
    Budgets { scanner: PARITY_SCANNER_ID.to_string(), w32_mesh_total_words, rows }
}

fn percentile_u32(sorted: &[u32], pct: usize) -> u32 {
    let n = sorted.len();
    if n == 0 {
        return 0;
    }
    let idx = (n * pct).div_ceil(100).saturating_sub(1).min(n - 1);
    sorted[idx]
}

fn percentile_f64(sorted: &[f64], pct: usize) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let idx = (n * pct).div_ceil(100).saturating_sub(1).min(n - 1);
    sorted[idx]
}

fn key_issue(code: &str, title_be: u64, wave: u32, stage: Option<HwStage>, message: String) -> Issue {
    Issue {
        gate: GateId::G5Budgets,
        sub_gate: None,
        code: code.to_string(),
        severity: Severity::Error,
        key: Some(mod_key(title_be, wave)),
        title_be: Some(title_be),
        digest_le: None,
        wave: Some(wave),
        stage,
        message,
    }
}

fn parse_mod_key(key: &str) -> Option<(u64, u32)> {
    let rest = key.strip_prefix("mod:")?;
    let (hex, wave_str) = rest.split_once(":w")?;
    let title_be = parse_hex64_strict(hex).ok()?;
    let wave = wave_str.parse::<u32>().ok()?;
    (mod_key(title_be, wave) == key).then_some((title_be, wave))
}

pub fn verify_budgets(baseline: &Budgets, observations: &[Observation]) -> (GateReport, Vec<Issue>) {
    let planned_emitted: BTreeSet<String> =
        baseline.rows.keys().map(|&(title_be, wave)| mod_key(title_be, wave)).collect();
    verify_budgets_against_plan(baseline, &planned_emitted, observations)
}

pub fn verify_budgets_against_plan(
    baseline: &Budgets,
    planned_emitted: &BTreeSet<String>,
    observations: &[Observation],
) -> (GateReport, Vec<Issue>) {
    let mut issues = Vec::new();
    if baseline.scanner != PARITY_SCANNER_ID {
        issues.push(Issue::error(
            GateId::G5Budgets,
            "budget_wrong_scanner",
            format!("budgets scanner {:?} != required {PARITY_SCANNER_ID:?}", baseline.scanner),
        ));
    }

    let mut obs_map: BTreeMap<(u64, u32), &Observation> = BTreeMap::new();
    for obs in observations {
        let k = (obs.key.id.title_be, obs.key.wave);
        if obs_map.insert(k, obs).is_some() {
            issues.push(Issue::for_module(
                GateId::G5Budgets,
                "budget_duplicate_observation",
                obs.key,
                obs.stage,
                "duplicate observation for (title_be, wave)",
            ));
        }
    }

    let mut planned_pairs: BTreeSet<(u64, u32)> = BTreeSet::new();
    for planned_key in planned_emitted {
        if let Some(pair) = parse_mod_key(planned_key) {
            planned_pairs.insert(pair);
        }
    }

    let pinned_hot = pinned_hot_shaders();
    let mut counts = Counts6 { expected: planned_emitted.len() as u64, ..Counts6::default() };
    let mut skipped_keys = Vec::new();

    let mut pinned_total_dead_latches = 0u64;
    let mut current_total_dead_latches = 0u64;
    let mut f5_affected_shaders = 0u64;
    let mut f5_grown_shaders = 0u64;
    let mut f5_max_positive_delta = 0u32;
    let mut f5_offending: BTreeSet<String> = BTreeSet::new();

    let mut hot_compared_keys = 0u64;
    let mut hot_missing_keys = 0u64;
    let mut hot_grown_keys = 0u64;
    let mut hot_pinned_total_words = 0u64;
    let mut hot_current_total_words = 0u64;
    let mut hot_primary_delta = 0i64;
    let mut hot_gameplay_delta = 0i64;
    let mut hot_max_positive_delta = 0u32;
    let mut hot_min_delta = i64::MAX;
    let mut hot_offending: BTreeSet<String> = BTreeSet::new();
    let mut hot_nonzero_deltas: Vec<Value> = Vec::new();

    let mut pinned_w32_mesh_count = 0u64;
    let mut compared_w32_mesh_count = 0u64;
    let mut current_w32_mesh_total_words = 0u64;
    let mut w32_mesh_grown_count = 0u64;
    let mut w32_mesh_offending: BTreeSet<String> = BTreeSet::new();
    let mut mesh_w32_words: BTreeMap<u64, u32> = BTreeMap::new();
    let mut mesh_w64_words: BTreeMap<u64, u32> = BTreeMap::new();
    let mut baseline_mesh_hashes: BTreeSet<u64> = BTreeSet::new();
    let mut observed_mesh_hashes: BTreeSet<u64> = BTreeSet::new();

    let mut stage_wave_words: BTreeMap<String, Vec<u32>> = BTreeMap::new();

    for (&(title_be, wave), pinned) in &baseline.rows {
        pinned_total_dead_latches += u64::from(pinned.dead_latches);
        if pinned.stage == HwStage::Ms {
            baseline_mesh_hashes.insert(title_be);
            if wave == 32 {
                pinned_w32_mesh_count += 1;
            }
        }
        let expected_tag = hot_tag_for(title_be);
        if pinned.hot_tag != expected_tag {
            issues.push(key_issue(
                "budget_hot_tag_mismatch",
                title_be,
                wave,
                Some(pinned.stage),
                format!(
                    "baseline hot_tag {:?} != expected {:?}",
                    hot_tag_str(pinned.hot_tag),
                    hot_tag_str(expected_tag)
                ),
            ));
        }
        if !planned_pairs.contains(&(title_be, wave)) {
            issues.push(Issue::for_module(
                GateId::G5Budgets,
                "stale_budget_row",
                ModuleKey { id: ShaderId { title_be, digest_le: pinned.digest_le }, wave },
                Some(pinned.stage),
                "budgets baseline row is not in frozen planned_emitted set",
            ));
        }
    }

    for planned_key in planned_emitted {
        let Some((title_be, wave)) = parse_mod_key(planned_key) else {
            counts.skipped += 1;
            skipped_keys.push(planned_key.clone());
            issues.push(Issue {
                gate: GateId::G5Budgets,
                sub_gate: None,
                code: "budget_invalid_planned_key".to_string(),
                severity: Severity::Error,
                key: Some(planned_key.clone()),
                title_be: None,
                digest_le: None,
                wave: None,
                stage: None,
                message: format!("malformed planned_emitted key {planned_key:?}"),
            });
            continue;
        };

        let pinned_opt = baseline.rows.get(&(title_be, wave));
        match obs_map.get(&(title_be, wave)) {
            Some(obs) => match &obs.outcome {
                Outcome::Emitted(facts) => {
                    counts.executed += 1;
                    counts.compared += 1;
                    stage_wave_words
                        .entry(format!("{}:w{wave}", stage_name(facts.stage)))
                        .or_default()
                        .push(facts.word_count);
                    current_total_dead_latches += u64::from(facts.dead_latches);
                    if facts.dead_latches > 0 {
                        f5_affected_shaders += 1;
                    }

                    let Some(pinned) = pinned_opt else {
                        issues.push(Issue::for_module(
                            GateId::G5Budgets,
                            "unbudgeted_emitted_module",
                            obs.key,
                            Some(facts.stage),
                            "planned emitted module has no row in budgets baseline",
                        ));
                        if facts.stage == HwStage::Ms {
                            observed_mesh_hashes.insert(title_be);
                            if wave == 32 {
                                compared_w32_mesh_count += 1;
                                current_w32_mesh_total_words += u64::from(facts.word_count);
                                mesh_w32_words.insert(title_be, facts.word_count);
                            } else if wave == 64 {
                                mesh_w64_words.insert(title_be, facts.word_count);
                            }
                        }
                        continue;
                    };

                    if obs.key.id.digest_le != pinned.digest_le {
                        issues.push(Issue::for_module(
                            GateId::G5Budgets,
                            "budget_digest_mismatch",
                            obs.key,
                            Some(facts.stage),
                            format!(
                                "digest_le {} != baseline {}",
                                format_hex64(obs.key.id.digest_le),
                                format_hex64(pinned.digest_le)
                            ),
                        ));
                    }
                    if facts.stage != pinned.stage {
                        issues.push(Issue::for_module(
                            GateId::G5Budgets,
                            "budget_stage_mismatch",
                            obs.key,
                            Some(facts.stage),
                            format!(
                                "stage {} != baseline {}",
                                stage_name(facts.stage),
                                stage_name(pinned.stage)
                            ),
                        ));
                    }

                    if facts.dead_latches > pinned.dead_latches {
                        let delta = facts.dead_latches - pinned.dead_latches;
                        f5_grown_shaders += 1;
                        f5_max_positive_delta = f5_max_positive_delta.max(delta);
                        f5_offending.insert(format!("{}:w{wave}", format_hex64(title_be)));
                        issues.push(Issue::for_module(
                            GateId::G5Budgets,
                            "f5_dead_latch_growth",
                            obs.key,
                            Some(facts.stage),
                            format!("dead_latches {} -> {} (+{delta})", pinned.dead_latches, facts.dead_latches),
                        ));
                    }

                    if let Some(&tag) = pinned_hot.get(&title_be) {
                        hot_compared_keys += 1;
                        hot_pinned_total_words += u64::from(pinned.words);
                        hot_current_total_words += u64::from(facts.word_count);
                        let delta = i64::from(facts.word_count) - i64::from(pinned.words);
                        match tag {
                            HotTag::Primary => hot_primary_delta += delta,
                            HotTag::Hot => hot_gameplay_delta += delta,
                            HotTag::None => {}
                        }
                        hot_min_delta = hot_min_delta.min(delta);
                        if delta != 0 {
                            hot_nonzero_deltas.push(json!({
                                "title_be": format_hex64(title_be),
                                "wave": wave,
                                "stage": stage_name(facts.stage),
                                "tag": hot_tag_str(tag),
                                "pinned_words": pinned.words,
                                "current_words": facts.word_count,
                                "delta": delta,
                            }));
                        }
                        if facts.word_count > pinned.words {
                            let pos = facts.word_count - pinned.words;
                            hot_grown_keys += 1;
                            hot_max_positive_delta = hot_max_positive_delta.max(pos);
                            hot_offending.insert(format!("{}:w{wave}", format_hex64(title_be)));
                            issues.push(Issue::for_module(
                                GateId::G5Budgets,
                                "f62_hot_word_growth",
                                obs.key,
                                Some(facts.stage),
                                format!(
                                    "hot ({}) shader words {} -> {} (+{pos})",
                                    hot_tag_str(tag),
                                    pinned.words,
                                    facts.word_count
                                ),
                            ));
                        }
                    }

                    if facts.stage == HwStage::Ms {
                        observed_mesh_hashes.insert(title_be);
                        if wave == 32 {
                            compared_w32_mesh_count += 1;
                            current_w32_mesh_total_words += u64::from(facts.word_count);
                            mesh_w32_words.insert(title_be, facts.word_count);
                            if facts.word_count > pinned.words {
                                let pos = facts.word_count - pinned.words;
                                w32_mesh_grown_count += 1;
                                w32_mesh_offending.insert(format!("{}:w32", format_hex64(title_be)));
                                issues.push(Issue::for_module(
                                    GateId::G5Budgets,
                                    "f62_w32_mesh_word_growth",
                                    obs.key,
                                    Some(facts.stage),
                                    format!("w32 mesh words {} -> {} (+{pos})", pinned.words, facts.word_count),
                                ));
                            }
                        } else if wave == 64 {
                            mesh_w64_words.insert(title_be, facts.word_count);
                        }
                    }
                }
                Outcome::Faulted(info) => {
                    counts.skipped += 1;
                    skipped_keys.push(planned_key.clone());
                    issues.push(Issue::for_module(
                        GateId::G5Budgets,
                        "budget_upstream_blocked",
                        obs.key,
                        obs.stage.or_else(|| pinned_opt.map(|r| r.stage)),
                        format!(
                            "planned emitted module blocked by upstream fault ({:?}): {}",
                            info.kind, info.message
                        ),
                    ));
                }
                Outcome::Refused(info) => {
                    counts.skipped += 1;
                    skipped_keys.push(planned_key.clone());
                    issues.push(Issue::for_module(
                        GateId::G5Budgets,
                        "budget_upstream_blocked",
                        obs.key,
                        obs.stage.or_else(|| pinned_opt.map(|r| r.stage)),
                        format!(
                            "planned emitted module blocked by upstream refusal ({} at {:#x}): {}",
                            info.variant, info.offset, info.reason
                        ),
                    ));
                }
            },
            None => {
                counts.skipped += 1;
                skipped_keys.push(planned_key.clone());
                if let Some(pinned) = pinned_opt {
                    issues.push(Issue::for_module(
                        GateId::G5Budgets,
                        "budget_upstream_blocked",
                        ModuleKey { id: ShaderId { title_be, digest_le: pinned.digest_le }, wave },
                        Some(pinned.stage),
                        "planned emitted module missing from observations",
                    ));
                } else {
                    issues.push(key_issue(
                        "budget_upstream_blocked",
                        title_be,
                        wave,
                        None,
                        "planned emitted module missing from observations and budgets baseline"
                            .to_string(),
                    ));
                }
            }
        }
    }

    for (&(title_be, wave), obs) in &obs_map {
        if !planned_pairs.contains(&(title_be, wave))
            && let Outcome::Emitted(facts) = &obs.outcome
        {
            issues.push(Issue::for_module(
                GateId::G5Budgets,
                "budget_unexpected_module",
                obs.key,
                Some(facts.stage),
                "emitted module not present in frozen planned_emitted set",
            ));
            if facts.stage == HwStage::Ms {
                observed_mesh_hashes.insert(title_be);
                if wave == 32 {
                    current_w32_mesh_total_words += u64::from(facts.word_count);
                    mesh_w32_words.insert(title_be, facts.word_count);
                } else if wave == 64 {
                    mesh_w64_words.insert(title_be, facts.word_count);
                }
            }
        }
    }

    for (&hot_hash, &tag) in &pinned_hot {
        for wave in PARITY_WAVES {
            let in_baseline = baseline.rows.contains_key(&(hot_hash, wave));
            let emitted = obs_map
                .get(&(hot_hash, wave))
                .is_some_and(|o| matches!(o.outcome, Outcome::Emitted(_)));
            if !in_baseline || !emitted {
                hot_missing_keys += 1;
                let detail = match (in_baseline, emitted) {
                    (false, false) => "pinned hot shader missing from both baseline and emitted observations",
                    (false, true) => "pinned hot shader missing from budgets baseline",
                    (true, false) => "pinned hot shader missing from emitted observations",
                    (true, true) => unreachable!(),
                };
                issues.push(key_issue(
                    "f62_missing_hot_key",
                    hot_hash,
                    wave,
                    baseline.rows.get(&(hot_hash, wave)).map(|r| r.stage),
                    format!("hot ({}) key {}:w{wave}: {detail}", hot_tag_str(tag), format_hex64(hot_hash)),
                ));
            }
        }
    }

    let all_mesh_hashes: BTreeSet<u64> = baseline_mesh_hashes.union(&observed_mesh_hashes).copied().collect();
    let mut missing_mesh_pairs = 0u64;
    let mut paired_mesh_count = 0u64;
    let mut mesh_ratios: Vec<f64> = Vec::new();
    for &mesh_hash in &all_mesh_hashes {
        let base_w32 = baseline.rows.get(&(mesh_hash, 32)).is_some_and(|r| r.stage == HwStage::Ms);
        let base_w64 = baseline.rows.get(&(mesh_hash, 64)).is_some_and(|r| r.stage == HwStage::Ms);
        if !base_w32 {
            missing_mesh_pairs += 1;
            issues.push(key_issue(
                "f62_missing_mesh_pair",
                mesh_hash,
                32,
                Some(HwStage::Ms),
                "mesh shader missing paired w32 baseline row".to_string(),
            ));
        }
        if !base_w64 {
            missing_mesh_pairs += 1;
            issues.push(key_issue(
                "f62_missing_mesh_pair",
                mesh_hash,
                64,
                Some(HwStage::Ms),
                "mesh shader missing paired w64 baseline row".to_string(),
            ));
        }
        match (mesh_w32_words.get(&mesh_hash), mesh_w64_words.get(&mesh_hash)) {
            (Some(&w32), Some(&w64)) => {
                paired_mesh_count += 1;
                if w64 > 0 {
                    mesh_ratios.push(f64::from(w32) / f64::from(w64));
                }
            }
            (Some(_), None) => {
                missing_mesh_pairs += 1;
                issues.push(key_issue(
                    "f62_missing_mesh_pair",
                    mesh_hash,
                    64,
                    Some(HwStage::Ms),
                    "w32 mesh shader missing paired w64 emitted observation".to_string(),
                ));
            }
            (None, Some(_)) => {
                missing_mesh_pairs += 1;
                issues.push(key_issue(
                    "f62_missing_mesh_pair",
                    mesh_hash,
                    32,
                    Some(HwStage::Ms),
                    "w64 mesh shader missing paired w32 emitted observation".to_string(),
                ));
            }
            (None, None) => {
                missing_mesh_pairs += 1;
                issues.push(key_issue(
                    "f62_missing_mesh_pair",
                    mesh_hash,
                    32,
                    Some(HwStage::Ms),
                    "mesh shader missing both w32 and w64 emitted observations".to_string(),
                ));
            }
        }
    }

    if current_w32_mesh_total_words > baseline.w32_mesh_total_words {
        let delta = current_w32_mesh_total_words - baseline.w32_mesh_total_words;
        issues.push(Issue::error(
            GateId::G5Budgets,
            "f62_w32_mesh_aggregate_growth",
            format!(
                "aggregate w32 mesh words {} -> {} (+{delta})",
                baseline.w32_mesh_total_words, current_w32_mesh_total_words
            ),
        ));
    }

    mesh_ratios.sort_by(f64::total_cmp);
    let mut per_stage_metrics = BTreeMap::new();
    for (stage_wave, mut vals) in stage_wave_words {
        vals.sort_unstable();
        let total: u64 = vals.iter().map(|&w| u64::from(w)).sum();
        per_stage_metrics.insert(
            stage_wave,
            json!({
                "count": vals.len(),
                "total_words": total,
                "p50": percentile_u32(&vals, 50),
                "p95": percentile_u32(&vals, 95),
                "p99": percentile_u32(&vals, 99),
                "max": vals.last().copied().unwrap_or(0),
            }),
        );
    }

    let mut metrics = BTreeMap::new();
    metrics.insert("scanner".to_string(), json!(baseline.scanner));
    metrics.insert(
        "f5".to_string(),
        json!({
            "pinned_total_dead_latches": pinned_total_dead_latches,
            "current_total_dead_latches": current_total_dead_latches,
            "total_delta": current_total_dead_latches as i64 - pinned_total_dead_latches as i64,
            "affected_shaders": f5_affected_shaders,
            "grown_shaders": f5_grown_shaders,
            "max_positive_delta": f5_max_positive_delta,
            "offending_hashes": f5_offending.into_iter().collect::<Vec<_>>(),
        }),
    );
    metrics.insert(
        "f62_hot".to_string(),
        json!({
            "pinned_keys": (pinned_hot.len() * PARITY_WAVES.len()) as u64,
            "compared_keys": hot_compared_keys,
            "missing_keys": hot_missing_keys,
            "grown_keys": hot_grown_keys,
            "pinned_total_words": hot_pinned_total_words,
            "current_total_words": hot_current_total_words,
            "total_delta": hot_current_total_words as i64 - hot_pinned_total_words as i64,
            "primary_delta": hot_primary_delta,
            "gameplay_delta": hot_gameplay_delta,
            "max_positive_delta": hot_max_positive_delta,
            "min_delta": if hot_compared_keys == 0 { 0 } else { hot_min_delta },
            "offending_hashes": hot_offending.into_iter().collect::<Vec<_>>(),
            "nonzero_deltas": hot_nonzero_deltas,
        }),
    );
    metrics.insert(
        "f62_mesh".to_string(),
        json!({
            "pinned_w32_mesh_count": pinned_w32_mesh_count,
            "compared_w32_mesh_count": compared_w32_mesh_count,
            "paired_mesh_count": paired_mesh_count,
            "missing_pairs": missing_mesh_pairs,
            "pinned_w32_mesh_total_words": baseline.w32_mesh_total_words,
            "current_w32_mesh_total_words": current_w32_mesh_total_words,
            "w32_mesh_total_delta": current_w32_mesh_total_words as i64 - baseline.w32_mesh_total_words as i64,
            "w32_grown_count": w32_mesh_grown_count,
            "offending_hashes": w32_mesh_offending.into_iter().collect::<Vec<_>>(),
            "w32_over_w64_ratio": {
                "count": mesh_ratios.len(),
                "p50": percentile_f64(&mesh_ratios, 50),
                "p95": percentile_f64(&mesh_ratios, 95),
                "p99": percentile_f64(&mesh_ratios, 99),
                "max": mesh_ratios.last().copied().unwrap_or(0.0),
            },
        }),
    );
    metrics.insert("per_stage_words".to_string(), json!(per_stage_metrics));

    let violations = issues.len() as u64;
    let status = if violations == 0
        && counts.balanced()
        && counts.refused == 0
        && counts.faulted == 0
        && counts.skipped == 0
    {
        GateStatus::Pass
    } else {
        GateStatus::Fail
    };

    let report = GateReport {
        gate: GateId::G5Budgets,
        status,
        counts,
        violations,
        known_refused: 0,
        known_exclusions: Vec::new(),
        skipped_keys,
        sub_gates: Vec::new(),
        metrics,
    };
    (report, issues)
}

pub const SUB_G5_V2_BYTES: &str = "g5_v2_byte_distribution";
pub const SUB_G5_P07_WITNESS: &str = "g5_p07_select_bitcast";

pub const V2_BYTES_MEDIAN_MAX: u64 = 75_000;
pub const V2_BYTES_P90_MAX: u64 = 550_000;
pub const V2_BYTES_MAX: u64 = 4_800_000;

/// Largest p07 output (cache `p07/9e/3c9caae8…`, `created-shaders.bin@0x256a5c`, Cs); `title_be` equals by_hash.
pub const P07_WITNESS: ShaderId = ShaderId { title_be: 0xf133_e35e_fed2_a48a, digest_le: 0x23f2_0cdc_4fb8_87e3 };
/// v1 p07 counts of the witness from the owner's disassembly.
pub const P07_V1_SELECTS: u64 = 78_384;
pub const P07_V1_BITCASTS: u64 = 42_321;
pub const P07_V2_SELECTS_MAX: u64 = P07_V1_SELECTS / 2;
pub const P07_V2_BITCASTS_MAX: u64 = P07_V1_BITCASTS / 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V2GateSkip {
    Partial,
    Capture,
}

impl V2GateSkip {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Partial => "partial",
            Self::Capture => "capture",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V2GateDisposition {
    Run,
    Skipped(V2GateSkip),
}

/// The v2 byte-distribution and p07 witness gates run only on certifying full-corpus checks.
pub fn v2_gate_disposition(
    _compiler: CompilerProvenance,
    selection: &PartialSelection,
    capture: bool,
) -> V2GateDisposition {
    if capture {
        V2GateDisposition::Skipped(V2GateSkip::Capture)
    } else if selection.is_partial() {
        V2GateDisposition::Skipped(V2GateSkip::Partial)
    } else {
        V2GateDisposition::Run
    }
}

fn sub_issue(sub_gate: &str, code: &str, message: String) -> Issue {
    Issue { sub_gate: Some(sub_gate.to_string()), ..Issue::error(GateId::G5Budgets, code, message) }
}

fn sub_report(name: &str, counts: Counts6, issues: &[Issue], metrics: BTreeMap<String, Value>) -> SubGateReport {
    let violations = issues.iter().filter(|i| i.severity == Severity::Error).count() as u64;
    let pass = violations == 0 && counts.balanced() && counts.faulted == 0 && counts.refused == 0;
    SubGateReport {
        name: name.to_string(),
        status: if pass { GateStatus::Pass } else { GateStatus::Fail },
        counts,
        violations,
        known_refused: 0,
        known_exclusions: Vec::new(),
        skipped_keys: Vec::new(),
        metrics,
    }
}

fn nearest_rank(sorted: &[u64], pct: usize) -> u64 {
    let n = sorted.len();
    if n == 0 {
        return 0;
    }
    sorted[(n * pct).div_ceil(100).saturating_sub(1).min(n - 1)]
}

/// Nearest-rank byte distribution of v2 modules per (host wave, effective profile).
pub fn verify_v2_byte_distribution(
    observations: &[Observation],
    profile_ids: &BTreeMap<u32, String>,
) -> (SubGateReport, Vec<Issue>) {
    let mut bytes: BTreeMap<u32, Vec<u64>> = profile_ids.keys().map(|&w| (w, Vec::new())).collect();
    for obs in observations {
        if let Outcome::Emitted(facts) = &obs.outcome
            && let Some(v) = bytes.get_mut(&obs.key.wave)
        {
            v.push(u64::from(facts.word_count) * 4);
        }
    }
    let mut issues = Vec::new();
    let mut counts = Counts6::default();
    let mut groups = serde_json::Map::new();
    for (wave, mut v) in bytes {
        let profile = &profile_ids[&wave];
        let group = format!("w{wave}:{profile}");
        counts.expected += 1;
        counts.executed += 1;
        if v.is_empty() {
            counts.faulted += 1;
            issues.push(sub_issue(SUB_G5_V2_BYTES, "v2_bytes_empty_group", format!("{group}: no v2 module emitted")));
            continue;
        }
        counts.compared += 1;
        v.sort_unstable();
        let (median, p90, max) = (nearest_rank(&v, 50), nearest_rank(&v, 90), v[v.len() - 1]);
        for (code, label, value, limit) in [
            ("v2_bytes_median_over", "median", median, V2_BYTES_MEDIAN_MAX),
            ("v2_bytes_p90_over", "p90", p90, V2_BYTES_P90_MAX),
            ("v2_bytes_max_over", "max", max, V2_BYTES_MAX),
        ] {
            if value > limit {
                issues.push(sub_issue(
                    SUB_G5_V2_BYTES,
                    code,
                    format!("{group}: {label} {value} bytes > {limit}"),
                ));
            }
        }
        groups.insert(group, json!({ "modules": v.len(), "median": median, "p90": p90, "max": max }));
    }
    let metrics = BTreeMap::from([
        ("groups".to_string(), Value::Object(groups)),
        ("limits".to_string(), json!({ "median": V2_BYTES_MEDIAN_MAX, "p90": V2_BYTES_P90_MAX, "max": V2_BYTES_MAX })),
    ]);
    (sub_report(SUB_G5_V2_BYTES, counts, &issues, metrics), issues)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SelectBitcast {
    pub selects: u64,
    pub bitcasts: u64,
}

pub fn count_select_bitcast(words: &[u32]) -> Result<SelectBitcast, String> {
    let mut out = SelectBitcast::default();
    for inst in walk(words).map_err(|e| e.to_string())? {
        match inst.opcode {
            op::SELECT => out.selects += 1,
            op::BITCAST => out.bitcasts += 1,
            _ => {}
        }
    }
    Ok(out)
}

/// The pinned largest-p07 record must translate under v2 with `OpSelect` and `OpBitcast` each at most half the pinned v1 counts.
pub fn p07_select_bitcast_witness<F>(
    records: &[(ShaderId, &[u8])],
    mut translate: F,
) -> (SubGateReport, Vec<Issue>)
where
    F: FnMut(&[u8], CompilerProvenance) -> Result<Vec<u32>, String>,
{
    let mut issues = Vec::new();
    let mut counts = Counts6 { expected: 1, executed: 1, ..Counts6::default() };
    let mut metrics = BTreeMap::from([
        ("witness".to_string(), json!(format!("{}/{}", format_hex64(P07_WITNESS.title_be), format_hex64(P07_WITNESS.digest_le)))),
        ("v1_pinned".to_string(), json!({ "selects": P07_V1_SELECTS, "bitcasts": P07_V1_BITCASTS })),
        ("v2_limits".to_string(), json!({ "selects": P07_V2_SELECTS_MAX, "bitcasts": P07_V2_BITCASTS_MAX })),
    ]);
    let Some(&(_, bytes)) = records.iter().find(|(id, _)| *id == P07_WITNESS) else {
        counts.faulted += 1;
        issues.push(sub_issue(SUB_G5_P07_WITNESS, "p07_witness_missing", "pinned p07 witness is not in the corpus".to_string()));
        return (sub_report(SUB_G5_P07_WITNESS, counts, &issues, metrics), issues);
    };
    match translate(bytes, CompilerProvenance::V2).and_then(|w| count_select_bitcast(&w)) {
        Ok(v2) => {
            counts.compared += 1;
            metrics.insert("v2".to_string(), json!({ "selects": v2.selects, "bitcasts": v2.bitcasts }));
            for (code, label, value, limit) in [
                ("p07_selects_over", "OpSelect", v2.selects, P07_V2_SELECTS_MAX),
                ("p07_bitcasts_over", "OpBitcast", v2.bitcasts, P07_V2_BITCASTS_MAX),
            ] {
                if value > limit {
                    issues.push(sub_issue(SUB_G5_P07_WITNESS, code, format!("v2 {label} {value} > {limit}")));
                }
            }
        }
        Err(e) => {
            counts.faulted += 1;
            issues.push(sub_issue(SUB_G5_P07_WITNESS, "p07_v2_failed", e));
        }
    }
    (sub_report(SUB_G5_P07_WITNESS, counts, &issues, metrics), issues)
}

/// Folds the v2 sub-gates (or their skip reason) into G5 without touching the pinned checks.
pub fn attach_v2_sub_gates(
    report: &mut GateReport,
    issues: &mut Vec<Issue>,
    outcome: Result<Vec<(SubGateReport, Vec<Issue>)>, V2GateSkip>,
) {
    match outcome {
        Err(skip) => {
            report.metrics.insert("v2_sub_gates".to_string(), json!(format!("skipped:{}", skip.as_str())));
        }
        Ok(subs) => {
            report.metrics.insert("v2_sub_gates".to_string(), json!("run"));
            for (sub, sub_issues) in subs {
                report.violations += sub.violations;
                if sub.status != GateStatus::Pass {
                    report.status = GateStatus::Fail;
                }
                report.sub_gates.push(sub);
                issues.extend(sub_issues);
            }
        }
    }
}

/// Runs both v2 sub-gates when the disposition allows; a skipped disposition never calls `translate`.
pub fn run_v2_sub_gates<F>(
    disposition: V2GateDisposition,
    observations: &[Observation],
    profile_ids: &BTreeMap<u32, String>,
    records: &[(ShaderId, &[u8])],
    translate: F,
) -> Result<Vec<(SubGateReport, Vec<Issue>)>, V2GateSkip>
where
    F: FnMut(&[u8], CompilerProvenance) -> Result<Vec<u32>, String>,
{
    match disposition {
        V2GateDisposition::Skipped(skip) => Err(skip),
        V2GateDisposition::Run => Ok(vec![
            verify_v2_byte_distribution(observations, profile_ids),
            p07_select_bitcast_witness(records, translate),
        ]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parity::{FaultInfo, FaultKind, ModuleFacts, ViewMap};
    use crate::scan::Counts;
    use vesuvite_shader::emit_spirv::{FormBase, LocalWaves, SpirvForm};

    fn dummy_form() -> SpirvForm {
        SpirvForm {
            base: FormBase::Plain,
            local: LocalWaves::Off,
            lane_pairs: false,
            wave_wide: false,
            console_branches: false,
            stall_guard_off: false,
        }
    }

    fn emitted_obs(title_be: u64, wave: u32, stage: HwStage, dead_latches: u32, words: u32) -> Observation {
        let mut counts = Counts::default();
        counts.zero_exec.dead_latch = dead_latches;
        Observation {
            key: ModuleKey { id: ShaderId { title_be, digest_le: title_be ^ 0x5555_aaaa }, wave },
            stage: Some(stage),
            outcome: Outcome::Emitted(Box::new(ModuleFacts {
                compiler: vesuvite_shader::CompilerProvenance::V2,
                stage,
                word_count: words,
                dead_latches,
                counts,
                form: dummy_form(),
                workgroup_size: None,
                required_subgroup_size: None,
                mesh_info: None,
                static_sampler_count: 0,
                half_views: Vec::new(),
                push_plan: None,
                view_map: ViewMap::default(),
                distinct_table_cross_type_pairs: 0,
            })),
            descriptor_issues: Vec::new(),
            feature_issues: Vec::new(),
        }
    }

    fn full_fixture() -> (Budgets, Vec<Observation>) {
        let mut obs = Vec::new();
        for (&hash, _) in &pinned_hot_shaders() {
            let is_mesh = GAMEPLAY_MESH_PAIRS.iter().any(|&(m, _)| m == hash);
            let is_vert = GAMEPLAY_VERTEX_PAIRS.iter().any(|&(v, _)| v == hash);
            let stage = if is_mesh {
                HwStage::Ms
            } else if is_vert {
                HwStage::Vs
            } else {
                HwStage::Ps
            };
            obs.push(emitted_obs(hash, 32, stage, 1, 500));
            obs.push(emitted_obs(hash, 64, stage, 1, 400));
        }
        obs.push(emitted_obs(0x1000_0000_0000_0001, 32, HwStage::Ms, 0, 1000));
        obs.push(emitted_obs(0x1000_0000_0000_0001, 64, HwStage::Ms, 0, 800));
        obs.push(emitted_obs(0x1000_0000_0000_0002, 32, HwStage::Cs, 2, 300));
        obs.push(emitted_obs(0x1000_0000_0000_0002, 64, HwStage::Cs, 2, 300));
        let baseline = capture_budgets(&obs);
        (baseline, obs)
    }

    #[test]
    fn pinned_hot_hashes_match_exact_144_distinct_and_8_primary() {
        let hot = pinned_hot_shaders();
        assert_eq!(hot.len(), PINNED_HOT_SHADER_COUNT);
        let primary = hot.values().filter(|&&t| t == HotTag::Primary).count();
        let gameplay = hot.values().filter(|&&t| t == HotTag::Hot).count();
        assert_eq!(primary, PINNED_PRIMARY_SHADER_COUNT);
        assert_eq!(gameplay, PINNED_HOT_SHADER_COUNT - PINNED_PRIMARY_SHADER_COUNT);
        assert_eq!(hot_tag_for(0xa6a6702e5c2a8ba9), HotTag::Primary);
        assert_eq!(hot_tag_for(0x43fc2af1f70920f1), HotTag::Primary);
        assert_eq!(hot_tag_for(0x244ca58c13650317), HotTag::Primary);
        assert_eq!(hot_tag_for(0xfd08d25a8c755b78), HotTag::Hot);
        assert_eq!(hot_tag_for(0x261e81368a8b7838), HotTag::Hot);
        assert_eq!(hot_tag_for(0xdead_beef_cafe_babe), HotTag::None);
    }

    #[test]
    fn identical_and_shrunk_budgets_pass() {
        let (baseline, mut obs) = full_fixture();
        let (report, issues) = verify_budgets(&baseline, &obs);
        assert_eq!(report.status, GateStatus::Pass, "issues: {issues:?}");
        assert!(issues.is_empty());
        assert!(report.counts.balanced());
        assert_eq!(report.metrics["f5"]["total_delta"], json!(0));
        assert_eq!(report.metrics["f62_hot"]["compared_keys"], json!(288));
        assert_eq!(report.metrics["f62_mesh"]["missing_pairs"], json!(0));

        for o in &mut obs {
            if let Outcome::Emitted(ref mut f) = o.outcome {
                f.dead_latches = f.dead_latches.saturating_sub(1);
                f.word_count -= 10;
            }
        }
        let (shrunk_report, shrunk_issues) = verify_budgets(&baseline, &obs);
        assert_eq!(shrunk_report.status, GateStatus::Pass, "issues: {shrunk_issues:?}");
        assert!(shrunk_issues.is_empty());
        assert!(shrunk_report.metrics["f5"]["total_delta"].as_i64().unwrap() < 0);
        assert!(shrunk_report.metrics["f62_hot"]["total_delta"].as_i64().unwrap() < 0);
    }

    #[test]
    fn one_extra_dead_latch_fails() {
        let (baseline, mut obs) = full_fixture();
        let target = obs
            .iter_mut()
            .find(|o| o.key.id.title_be == 0x1000_0000_0000_0002 && o.key.wave == 32)
            .expect("cs obs");
        if let Outcome::Emitted(ref mut f) = target.outcome {
            f.dead_latches += 1;
        }
        let (report, issues) = verify_budgets(&baseline, &obs);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "f5_dead_latch_growth"));
        assert_eq!(report.metrics["f5"]["max_positive_delta"], json!(1));
        assert_eq!(report.metrics["f5"]["grown_shaders"], json!(1));
    }

    #[test]
    fn one_extra_word_in_hot_shader_fails() {
        let (baseline, mut obs) = full_fixture();
        let hot_ps = 0x43fc2af1f70920f1;
        let target = obs
            .iter_mut()
            .find(|o| o.key.id.title_be == hot_ps && o.key.wave == 64)
            .expect("hot ps");
        if let Outcome::Emitted(ref mut f) = target.outcome {
            f.word_count += 1;
        }
        let (report, issues) = verify_budgets(&baseline, &obs);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "f62_hot_word_growth" && i.title_be == Some(hot_ps)));
        assert_eq!(report.metrics["f62_hot"]["grown_keys"], json!(1));
        assert_eq!(report.metrics["f62_hot"]["max_positive_delta"], json!(1));
    }

    #[test]
    fn one_extra_word_in_w32_mesh_fails() {
        let (baseline, mut obs) = full_fixture();
        let mesh = 0x1000_0000_0000_0001;
        let target = obs
            .iter_mut()
            .find(|o| o.key.id.title_be == mesh && o.key.wave == 32)
            .expect("mesh w32");
        if let Outcome::Emitted(ref mut f) = target.outcome {
            f.word_count += 1;
        }
        let (report, issues) = verify_budgets(&baseline, &obs);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "f62_w32_mesh_word_growth" && i.title_be == Some(mesh)));
        assert!(issues.iter().any(|i| i.code == "f62_w32_mesh_aggregate_growth"));
    }

    #[test]
    fn aggregate_w32_mesh_growth_fails_even_without_per_shader_growth() {
        let (mut baseline, obs) = full_fixture();
        baseline.w32_mesh_total_words -= 1;
        let (report, issues) = verify_budgets(&baseline, &obs);
        assert_eq!(report.status, GateStatus::Fail);
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].code, "f62_w32_mesh_aggregate_growth");
    }

    #[test]
    fn missing_hot_key_fails() {
        let (baseline, mut obs) = full_fixture();
        let missing_hot = 0x261e81368a8b7838;
        obs.retain(|o| !(o.key.id.title_be == missing_hot && o.key.wave == 32));
        let (report, issues) = verify_budgets(&baseline, &obs);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "f62_missing_hot_key" && i.title_be == Some(missing_hot)));
        assert_eq!(report.metrics["f62_hot"]["missing_keys"], json!(1));
        assert!(report.counts.balanced());
        assert_eq!(report.counts.skipped, 1);
    }

    #[test]
    fn missing_paired_w64_mesh_fails() {
        let (baseline, mut obs) = full_fixture();
        let mesh = 0x1000_0000_0000_0001;
        let target = obs
            .iter_mut()
            .find(|o| o.key.id.title_be == mesh && o.key.wave == 64)
            .expect("mesh w64");
        target.outcome = Outcome::Faulted(FaultInfo {
            profile_id: "linux-w64-v1".into(),
            kind: FaultKind::Panic,
            message: "injected".into(),
            offset: None,
        });
        let (report, issues) = verify_budgets(&baseline, &obs);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(issues.iter().any(|i| i.code == "f62_missing_mesh_pair" && i.title_be == Some(mesh)));
        assert_eq!(report.metrics["f62_mesh"]["missing_pairs"], json!(1));
        assert!(report.counts.balanced());
    }

    #[test]
    fn tsv_round_trip_and_rejection_of_malformed_or_wrong_scanner() {
        let (baseline, _) = full_fixture();
        let tsv = format_budgets_tsv(&baseline);
        let parsed = parse_budgets_tsv(&tsv).expect("round trip");
        assert_eq!(parsed, baseline);

        let dir = std::env::temp_dir().join(format!("vesuvite-budgets-test-{}", std::process::id()));
        let path = dir.join("budgets-v1.tsv");
        write_budgets(&baseline, &path).expect("write");
        let loaded = load_budgets(&path).expect("load");
        assert_eq!(loaded, baseline);
        let _ = std::fs::remove_dir_all(&dir);

        let wrong_scanner = tsv.replace(PARITY_SCANNER_ID, "legacy-v1");
        assert!(parse_budgets_tsv(&wrong_scanner).is_err());

        let mut dup_tsv = tsv.clone();
        let first_data = tsv.lines().find(|l| !l.starts_with('#') && *l != TSV_COLUMNS).unwrap();
        dup_tsv.push_str(first_data);
        dup_tsv.push('\n');
        assert!(parse_budgets_tsv(&dup_tsv).is_err());

        let bad_hash = tsv.replace("a6a6702e5c2a8ba9", "A6A6702E5C2A8BA9");
        assert!(parse_budgets_tsv(&bad_hash).is_err());

        let bad_stage = tsv.replace("\tMs\t", "\tBadStage\t");
        assert!(parse_budgets_tsv(&bad_stage).is_err());

        let bad_wave = tsv.replace("\t32\t", "\t16\t");
        assert!(parse_budgets_tsv(&bad_wave).is_err());

        let bad_hot_count = tsv.replace("# pinned_hot_count=288", "# pinned_hot_count=287");
        assert!(parse_budgets_tsv(&bad_hot_count).is_err());
    }

    #[test]
    fn frozen_plan_upstream_faults_absent_from_tsv_are_visible_as_skipped() {
        let (baseline, mut obs) = full_fixture();
        let n = baseline.rows.len() as u64;
        let mut planned: BTreeSet<String> =
            baseline.rows.keys().map(|&(h, w)| mod_key(h, w)).collect();
        let fault_keys = [
            (0x2000_0000_0000_0001u64, 32u32),
            (0x2000_0000_0000_0001u64, 64u32),
            (0x2000_0000_0000_0002u64, 32u32),
            (0x2000_0000_0000_0002u64, 64u32),
        ];
        for (h, w) in fault_keys {
            planned.insert(mod_key(h, w));
            obs.push(Observation {
                key: ModuleKey { id: ShaderId { title_be: h, digest_le: h ^ 1 }, wave: w },
                stage: Some(HwStage::Ps),
                outcome: Outcome::Faulted(FaultInfo {
                    profile_id: format!("linux-w{w}-v1"),
                    kind: FaultKind::Fallback,
                    message: "ps_quads fell back".into(),
                    offset: None,
                }),
                descriptor_issues: Vec::new(),
                feature_issues: Vec::new(),
            });
        }

        let (report, issues) = verify_budgets_against_plan(&baseline, &planned, &obs);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(report.counts.balanced());
        assert_eq!(report.counts.expected, n + 4);
        assert_eq!(report.counts.executed, n);
        assert_eq!(report.counts.compared, n);
        assert_eq!(report.counts.refused, 0);
        assert_eq!(report.counts.faulted, 0);
        assert_eq!(report.counts.skipped, 4);
        assert_eq!(report.skipped_keys.len(), 4);
        assert_eq!(
            issues.iter().filter(|i| i.code == "budget_upstream_blocked").count(),
            4,
            "expected 4 budget_upstream_blocked issues, got {issues:?}"
        );
    }

    #[test]
    fn unbudgeted_emitted_module_and_stale_budget_row_fail_closed() {
        let (baseline, mut obs) = full_fixture();
        let n = baseline.rows.len() as u64;
        let mut planned: BTreeSet<String> =
            baseline.rows.keys().map(|&(h, w)| mod_key(h, w)).collect();
        let extra = 0x3000_0000_0000_0001u64;
        planned.insert(mod_key(extra, 32));
        obs.push(emitted_obs(extra, 32, HwStage::Cs, 0, 250));

        let (report, issues) = verify_budgets_against_plan(&baseline, &planned, &obs);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(report.counts.balanced());
        assert_eq!(report.counts.expected, n + 1);
        assert_eq!(report.counts.executed, n + 1);
        assert_eq!(report.counts.compared, n + 1);
        assert_eq!(report.counts.skipped, 0);
        assert!(
            issues
                .iter()
                .any(|i| i.code == "unbudgeted_emitted_module" && i.title_be == Some(extra)),
            "expected unbudgeted_emitted_module for {extra:016x}, got {issues:?}"
        );

        let (baseline2, mut obs2) = full_fixture();
        let stale_hash = 0x1000_0000_0000_0002u64;
        let mut planned2: BTreeSet<String> =
            baseline2.rows.keys().map(|&(h, w)| mod_key(h, w)).collect();
        planned2.remove(&mod_key(stale_hash, 32));
        obs2.retain(|o| !(o.key.id.title_be == stale_hash && o.key.wave == 32));
        let (report2, issues2) = verify_budgets_against_plan(&baseline2, &planned2, &obs2);
        assert_eq!(report2.status, GateStatus::Fail);
        assert!(report2.counts.balanced());
        assert_eq!(report2.counts.expected, n - 1);
        assert!(
            issues2
                .iter()
                .any(|i| i.code == "stale_budget_row" && i.title_be == Some(stale_hash)),
            "expected stale_budget_row for {stale_hash:016x}, got {issues2:?}"
        );
    }

    #[test]
    #[ignore = "reads the local created-shaders.bin corpus"]
    fn p07_witness_is_the_pinned_corpus_record() {
        let path = crate::run::default_corpus();
        let data = std::fs::read(path).expect("read corpus");
        let parsed = crate::run::parse_corpus_strict(&data).expect("strict corpus parse");
        let rec = parsed
            .records
            .iter()
            .find(|r| r.id.digest_le == P07_WITNESS.digest_le)
            .expect("witness digest_le in corpus");
        assert_eq!(rec.id, P07_WITNESS, "pinned title_be must be BLAKE3 of the record");
        assert_eq!(rec.stage, HwStage::Cs);
        let offset = rec.bytes.as_ptr() as usize - data.as_ptr() as usize;
        assert_eq!(offset, 0x256a5c, "container offset in created-shaders.bin");
    }

    fn profile_ids() -> BTreeMap<u32, String> {
        BTreeMap::from([(32, "linux-w32-v1".to_string()), (64, "linux-w64-v1".to_string())])
    }

    fn byte_fixture(low_words: u32, mid_words: u32, top_words: u32) -> Vec<Observation> {
        let mut obs = Vec::new();
        for wave in [32, 64] {
            for i in 0..10u64 {
                let words = match i {
                    0..=4 => low_words,
                    5..=8 => mid_words,
                    _ => top_words,
                };
                obs.push(emitted_obs(0x7000 + i, wave, HwStage::Cs, 0, words));
            }
        }
        obs
    }

    const MEDIAN_WORDS: u32 = (V2_BYTES_MEDIAN_MAX / 4) as u32;
    const P90_WORDS: u32 = (V2_BYTES_P90_MAX / 4) as u32;
    const MAX_WORDS: u32 = (V2_BYTES_MAX / 4) as u32;

    #[test]
    fn v2_byte_distribution_passes_at_each_limit_and_fails_one_word_over() {
        let (report, issues) = verify_v2_byte_distribution(&byte_fixture(MEDIAN_WORDS, P90_WORDS, MAX_WORDS), &profile_ids());
        assert!(issues.is_empty(), "{issues:?}");
        assert_eq!(report.name, SUB_G5_V2_BYTES);
        assert_eq!(report.status, GateStatus::Pass);
        assert_eq!(report.counts, Counts6 { expected: 2, executed: 2, compared: 2, ..Counts6::default() });
        let group = &report.metrics["groups"]["w32:linux-w32-v1"];
        assert_eq!(group["median"], json!(V2_BYTES_MEDIAN_MAX));
        assert_eq!(group["p90"], json!(V2_BYTES_P90_MAX));
        assert_eq!(group["max"], json!(V2_BYTES_MAX));

        for (fixture, code) in [
            (byte_fixture(MEDIAN_WORDS + 1, P90_WORDS, MAX_WORDS), "v2_bytes_median_over"),
            (byte_fixture(MEDIAN_WORDS, P90_WORDS + 1, MAX_WORDS), "v2_bytes_p90_over"),
            (byte_fixture(MEDIAN_WORDS, P90_WORDS, MAX_WORDS + 1), "v2_bytes_max_over"),
        ] {
            let (report, issues) = verify_v2_byte_distribution(&fixture, &profile_ids());
            assert_eq!(report.status, GateStatus::Fail, "{code}");
            assert_eq!(issues.len(), 2, "{code}: one issue per (wave, profile): {issues:?}");
            assert!(issues.iter().all(|i| i.code == code && i.sub_gate.as_deref() == Some(SUB_G5_V2_BYTES)));
            assert_eq!(report.violations, 2);
        }
    }

    #[test]
    fn v2_byte_distribution_is_per_wave() {
        let mut obs = byte_fixture(MEDIAN_WORDS, P90_WORDS, MAX_WORDS);
        obs.retain(|o| o.key.wave == 32);
        let (report, issues) = verify_v2_byte_distribution(&obs, &profile_ids());
        assert_eq!(report.status, GateStatus::Fail);
        assert_eq!(report.counts.faulted, 1);
        assert_eq!(issues.len(), 1, "{issues:?}");
        assert_eq!(issues[0].code, "v2_bytes_empty_group");
        assert!(issues[0].message.contains("w64:linux-w64-v1"), "{}", issues[0].message);
    }

    fn module_with_counts(selects: u64, bitcasts: u64) -> Vec<u32> {
        let mut words = vec![crate::spirv::MAGIC, 0x0001_0600, 0, 16, 0];
        for _ in 0..selects {
            words.extend([(6 << 16) | u32::from(op::SELECT), 1, 2, 3, 4, 5]);
        }
        for _ in 0..bitcasts {
            words.extend([(4 << 16) | u32::from(op::BITCAST), 1, 2, 3]);
        }
        words
    }

    fn witness_records() -> Vec<(ShaderId, &'static [u8])> {
        vec![(ShaderId { title_be: 1, digest_le: 2 }, b"other"), (P07_WITNESS, b"witness")]
    }

    fn run_witness(v2: Result<(u64, u64), String>) -> (SubGateReport, Vec<Issue>, Vec<CompilerProvenance>) {
        let mut calls = Vec::new();
        let (report, issues) = p07_select_bitcast_witness(&witness_records(), |bytes, compiler| {
            assert_eq!(bytes, b"witness");
            calls.push(compiler);
            v2.clone().map(|(s, b)| module_with_counts(s, b))
        });
        (report, issues, calls)
    }

    #[test]
    fn p07_witness_checks_select_and_bitcast_separately_at_half_of_v1() {
        assert_eq!(P07_WITNESS.digest_le, 0x23f2_0cdc_4fb8_87e3);
        assert_eq!((P07_V2_SELECTS_MAX, P07_V2_BITCASTS_MAX), (39_192, 21_160));

        let (report, issues, calls) = run_witness(Ok((P07_V2_SELECTS_MAX, P07_V2_BITCASTS_MAX)));
        assert!(issues.is_empty(), "{issues:?}");
        assert_eq!(report.status, GateStatus::Pass);
        assert_eq!(calls, vec![CompilerProvenance::V2]);
        assert!(!report.metrics.contains_key("v1"), "v1 is pinned, never translated");
        assert_eq!(report.metrics["v1_pinned"], json!({ "selects": P07_V1_SELECTS, "bitcasts": P07_V1_BITCASTS }));
        assert_eq!(report.metrics["v2"], json!({ "selects": P07_V2_SELECTS_MAX, "bitcasts": P07_V2_BITCASTS_MAX }));

        let (report, issues, _) = run_witness(Ok((P07_V2_SELECTS_MAX + 1, 0)));
        assert_eq!(report.status, GateStatus::Fail);
        assert_eq!(issues.iter().map(|i| i.code.as_str()).collect::<Vec<_>>(), vec!["p07_selects_over"]);

        let (report, issues, _) = run_witness(Ok((0, P07_V2_BITCASTS_MAX + 1)));
        assert_eq!(report.status, GateStatus::Fail);
        assert_eq!(issues.iter().map(|i| i.code.as_str()).collect::<Vec<_>>(), vec!["p07_bitcasts_over"]);

        let (report, issues, _) = run_witness(Ok((P07_V2_SELECTS_MAX + 1, P07_V2_BITCASTS_MAX + 1)));
        assert_eq!(report.violations, 2);
        assert_eq!(issues.len(), 2);
    }

    #[test]
    fn p07_witness_fails_closed_on_v2_refusal_and_missing_record() {
        let (report, issues, calls) = run_witness(Err("V2 compiler: refused in Lift: x".to_string()));
        assert_eq!(report.status, GateStatus::Fail);
        assert_eq!(report.counts.faulted, 1);
        assert_eq!(issues.iter().map(|i| i.code.as_str()).collect::<Vec<_>>(), vec!["p07_v2_failed"]);
        assert_eq!(calls, vec![CompilerProvenance::V2], "a v2 refusal is never retried");

        let mut called = 0;
        let (report, issues) =
            p07_select_bitcast_witness(&witness_records()[..1], |_, _| {
                called += 1;
                Ok(Vec::new())
            });
        assert_eq!(called, 0);
        assert_eq!(report.status, GateStatus::Fail);
        assert_eq!(issues[0].code, "p07_witness_missing");
    }

    #[test]
    fn v2_sub_gates_run_only_for_certifying_checks_and_fold_into_g5() {
        let full = PartialSelection::default();
        let partial = PartialSelection { only_blake3: vec![P07_WITNESS.title_be], ..PartialSelection::default() };
        assert_eq!(v2_gate_disposition(CompilerProvenance::V2, &full, false), V2GateDisposition::Run);
        assert_eq!(
            v2_gate_disposition(CompilerProvenance::V2, &partial, false),
            V2GateDisposition::Skipped(V2GateSkip::Partial)
        );
        assert_eq!(
            v2_gate_disposition(CompilerProvenance::V2, &full, true),
            V2GateDisposition::Skipped(V2GateSkip::Capture)
        );
        assert_eq!(
            v2_gate_disposition(CompilerProvenance::V2, &partial, true),
            V2GateDisposition::Skipped(V2GateSkip::Capture)
        );

        let (baseline, obs) = full_fixture();
        let (pinned_report, pinned_issues) = verify_budgets(&baseline, &obs);
        assert_eq!(pinned_report.status, GateStatus::Pass, "{pinned_issues:?}");

        let mut skipped = pinned_report.clone();
        let mut skipped_issues = pinned_issues.clone();
        let mut calls = 0;
        let outcome = run_v2_sub_gates(
            V2GateDisposition::Skipped(V2GateSkip::Partial),
            &obs,
            &profile_ids(),
            &witness_records(),
            |_, _| {
                calls += 1;
                Ok(Vec::new())
            },
        );
        assert_eq!(calls, 0);
        attach_v2_sub_gates(&mut skipped, &mut skipped_issues, outcome);
        assert_eq!(skipped.status, GateStatus::Pass);
        assert!(skipped.sub_gates.is_empty());
        assert_eq!(skipped.metrics["v2_sub_gates"], json!("skipped:partial"));

        let mut ran = pinned_report;
        let mut ran_issues = pinned_issues;
        let mut ran_calls = Vec::new();
        let outcome = run_v2_sub_gates(V2GateDisposition::Run, &obs, &profile_ids(), &witness_records(), |_, c| {
            ran_calls.push(c);
            Ok(module_with_counts(5, 5))
        });
        assert_eq!(ran_calls, vec![CompilerProvenance::V2]);
        attach_v2_sub_gates(&mut ran, &mut ran_issues, outcome);
        let names: Vec<&str> = ran.sub_gates.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec![SUB_G5_V2_BYTES, SUB_G5_P07_WITNESS]);
        assert_eq!(ran.status, GateStatus::Pass, "{ran_issues:?}");
        assert!(ran.sub_gates.iter().all(|s| s.status == GateStatus::Pass));
        assert_eq!(ran.metrics["v2_sub_gates"], json!("run"));

        let mut failing = skipped;
        let mut failing_issues = skipped_issues;
        failing.metrics.remove("v2_sub_gates");
        let outcome = run_v2_sub_gates(V2GateDisposition::Run, &[], &profile_ids(), &witness_records(), |_, _| {
            Ok(module_with_counts(5, 5))
        });
        attach_v2_sub_gates(&mut failing, &mut failing_issues, outcome);
        assert_eq!(failing.status, GateStatus::Fail, "no emitted modules leaves the v2 byte groups empty");
        assert!(failing_issues.iter().any(|i| i.code == "v2_bytes_empty_group"));
    }
}
