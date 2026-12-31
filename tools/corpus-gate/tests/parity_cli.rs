#[path = "../../../crates/vesuvite-gpu/src/shader_replace/retired.rs"]
mod retired;

use vesuvite_corpus_gate::budgets;
use vesuvite_corpus_gate::decoder;
use vesuvite_corpus_gate::ledger::{self, PINNED_F76_HASHES};
use vesuvite_corpus_gate::parity::{
    Budgets, F76LedgerEntry, FAULT_LEDGER_SCHEMA_VERSION, FaultLedger, GateId,
    GateStatus, IsaCensus, NativeMimgWitness, PARITY_BASELINE_SCHEMA_VERSION, PARITY_SCANNER_ID,
    PARITY_SCHEMA_VERSION, ParityBaselineConfig, ParityReport, PinnedReplacement,
    parse_hex64_strict, parse_replace_stage,
};
use vesuvite_shader::HwStage;
use vesuvite_shader::emit_spirv::SubgroupPinStages;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_vesuvite-corpus-gate");

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vesuvite-cg-cli-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn baselines_dir() -> PathBuf {
    manifest_dir().join("baselines")
}

fn shaders_replace_dir() -> PathBuf {
    manifest_dir().join("../../shaders/replace")
}

fn corpus_bytes(entries: &[&[u8]]) -> Vec<u8> {
    let mut out = b"VICPSHD1".to_vec();
    for entry in entries {
        out.extend_from_slice(&(entry.len() as u32).to_le_bytes());
        out.extend_from_slice(entry);
    }
    out
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78u8, 0x01];
    let mut pos = 0usize;
    while pos < raw.len() || (raw.is_empty() && pos == 0) {
        let chunk_len = (raw.len() - pos).min(0xFFFF);
        let is_last = pos + chunk_len == raw.len();
        out.push(u8::from(is_last));
        let len_u16 = chunk_len as u16;
        out.extend_from_slice(&len_u16.to_le_bytes());
        out.extend_from_slice(&(!len_u16).to_le_bytes());
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len;
        if raw.is_empty() {
            break;
        }
    }
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in raw {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    let adler = (s2 << 16) | s1;
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

fn synthetic_cs_container(digest_le: u64, wave32: bool, code_words: &[u32], salt: u32) -> Vec<u8> {
    let record_start = 0x80usize;
    let code_off = 0x200usize;
    let code_bytes = code_words.len() * 4;
    let mut payload = vec![0u8; code_off + code_bytes + 16];
    payload[0..8].copy_from_slice(&6u64.to_le_bytes());
    for &at in &[0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        payload[at..at + 8].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
    }
    payload[0x60..0x68].copy_from_slice(&(record_start as u64).to_le_bytes());
    payload[record_start..record_start + 8].copy_from_slice(&(code_off as u64).to_le_bytes());
    payload[record_start + 8..record_start + 16].copy_from_slice(&(code_bytes as u64).to_le_bytes());
    let flags: u32 = if wave32 { 1 << 5 } else { 0 };
    payload[record_start + 0x14..record_start + 0x18].copy_from_slice(&flags.to_le_bytes());
    let stage_base = record_start + 0x54;
    payload[stage_base + 0x28..stage_base + 0x2c].copy_from_slice(&1u32.to_le_bytes());
    payload[stage_base + 0x2c..stage_base + 0x30].copy_from_slice(&1u32.to_le_bytes());
    payload[stage_base + 0x30..stage_base + 0x34].copy_from_slice(&1u32.to_le_bytes());
    for (i, &w) in code_words.iter().enumerate() {
        payload[code_off + i * 4..code_off + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    let salt_off = code_off + code_bytes;
    payload[salt_off..salt_off + 4].copy_from_slice(&salt.to_le_bytes());

    let mut fssm = Vec::with_capacity(16 + payload.len());
    fssm.extend_from_slice(b"FSSM");
    fssm.extend_from_slice(&0x101u32.to_le_bytes());
    fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    fssm.extend_from_slice(&payload);

    let packed = zlib_stored(&fssm);
    let mut xbch = Vec::with_capacity(24 + packed.len());
    xbch.extend_from_slice(b"XBCH");
    xbch.extend_from_slice(&3u32.to_le_bytes());
    xbch.extend_from_slice(&(packed.len() as u64).to_le_bytes());
    xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
    xbch.extend_from_slice(&packed);

    let mut dxil_data = vec![0u8; 0x30];
    dxil_data[0x18..0x1c].copy_from_slice(b"XDAT");
    dxil_data[0x1c..0x20].copy_from_slice(&1u32.to_le_bytes());
    dxil_data[0x20..0x24].copy_from_slice(&0x24u32.to_le_bytes());
    dxil_data[0x24..0x28].copy_from_slice(&0x0du32.to_le_bytes());
    dxil_data[0x28..0x2c].copy_from_slice(&0x30u32.to_le_bytes());
    dxil_data[0x2c..0x30].copy_from_slice(&(xbch.len() as u32).to_le_bytes());
    dxil_data.extend_from_slice(&xbch);

    let part_offset = 36u32;
    let total_size = part_offset + 8 + dxil_data.len() as u32;
    let mut dxbc = Vec::with_capacity(total_size as usize);
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&digest_le.to_le_bytes());
    dxbc.extend_from_slice(&0u64.to_le_bytes());
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    dxbc.extend_from_slice(&total_size.to_le_bytes());
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    dxbc.extend_from_slice(&part_offset.to_le_bytes());
    dxbc.extend_from_slice(b"DXIL");
    dxbc.extend_from_slice(&(dxil_data.len() as u32).to_le_bytes());
    dxbc.extend_from_slice(&dxil_data);
    dxbc
}

fn write_synthetic_corpus(dir: &Path) -> PathBuf {
    let s1 = synthetic_cs_container(0x0000_0000_0000_0001, true, &[0xbf81_0000], 11);
    let s2 = synthetic_cs_container(0x0000_0000_0000_0002, false, &[0xbf81_0000], 22);
    let data = corpus_bytes(&[&s1, &s2]);
    let path = dir.join("synthetic.bin");
    std::fs::write(&path, data).expect("write synthetic corpus");
    path
}

fn write_complete_baseline_dir(dir: &Path) {
    let src = baselines_dir();
    std::fs::copy(src.join("parity-v1.json"), dir.join("parity-v1.json")).expect("copy parity-v1");
    std::fs::copy(src.join("live-v1.json"), dir.join("live-v1.json")).expect("copy live-v1");

    let ledger_data = FaultLedger {
        schema: FAULT_LEDGER_SCHEMA_VERSION.to_string(),
        refusals: Vec::new(),
        f76: PINNED_F76_HASHES
            .iter()
            .map(|&title_be| F76LedgerEntry {
                title_be,
                stage: HwStage::Cs,
                mimg: vec![NativeMimgWitness {
                    offset: 0,
                    opcode: 0,
                    name: "image_load".to_string(),
                    words_le_hex: "f0000000 00000000".to_string(),
                }],
            })
            .collect(),
    };
    ledger::write_fault_ledger(&ledger_data, &dir.join("faults-v1.json")).expect("write faults");

    let budgets_data = Budgets {
        scanner: PARITY_SCANNER_ID.to_string(),
        w32_mesh_total_words: 0,
        rows: BTreeMap::new(),
    };
    budgets::write_budgets(&budgets_data, &dir.join("budgets-v1.tsv")).expect("write budgets");

    let empty_census = IsaCensus::default();
    decoder::write_isa_baseline(&empty_census, &dir.join("isa-v1.tsv")).expect("write isa");
}

fn run_bin(args: &[&str], extra_env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(BIN);
    for &var in vesuvite_corpus_gate::parity::FORBIDDEN_PARITY_ENV_VARS {
        cmd.env_remove(var);
    }
    cmd.args(args);
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().expect("run vesuvite-corpus-gate")
}

#[test]
fn parity_v1_baseline_parses_and_matches_shaders_replace_minus_retired() {
    let path = baselines_dir().join("parity-v1.json");
    let raw = std::fs::read_to_string(&path).expect("read parity-v1.json");
    ledger::check_no_duplicate_json_keys(&raw).expect("no duplicate JSON keys");
    let cfg: ParityBaselineConfig = serde_json::from_str(&raw).expect("parse ParityBaselineConfig");

    assert_eq!(cfg.schema, PARITY_BASELINE_SCHEMA_VERSION);
    assert_eq!(cfg.corpus.sha256, "78f5528a0e9160ddfcbb53f4e33f51ddcf1bcc93f6d8b270c7eae029c99d1cd4");
    assert_eq!(cfg.corpus.byte_len, 197_246_440);
    assert_eq!(cfg.corpus.unique_shaders, 19_064);
    assert_eq!(cfg.corpus.console_wave32, 2_435);
    assert_eq!(cfg.corpus.console_wave64, 16_629);
    assert_eq!(cfg.corpus.stage_counts.values().sum::<u64>(), 19_064);

    let w32 = cfg.profile_for_wave(32).expect("linux-w32-v1");
    let w64 = cfg.profile_for_wave(64).expect("linux-w64-v1");
    assert_eq!(w32.id, "linux-w32-v1");
    assert_eq!(w64.id, "linux-w64-v1");
    assert_eq!(w32.pinnable_subgroup_stages(), SubgroupPinStages::ALL);
    assert_eq!(w64.pinnable_subgroup_stages(), SubgroupPinStages::RADV_DEFAULT);
    for prof in [w32, w64] {
        assert_eq!(prof.kind, "static_offline_profile");
        assert!(prof.shader_float64);
        assert!(prof.compute_derivative_group_quads);
        assert!(prof.compute_derivative_group_linear);
        assert!(!prof.shader_stencil_export);
        assert!(!prof.shader_subgroup_uniform_control_flow);
        assert!(prof.shader_maximal_reconvergence);
        assert!(prof.shader_quad_control);
        assert!(prof.storage_image_read_without_format);
        assert!(prof.storage_image_write_without_format);
        assert!(prof.subgroup_size_control);
        assert!(prof.compute_full_subgroups);
        assert!(prof.maintenance4);
    }

    assert_eq!(cfg.replacements.expected_active_count, 71);
    assert_eq!(cfg.replacements.pinned_active.len(), 71);
    assert!(cfg.replacements.pinned_active.windows(2).all(|w| (w[0].title_be, w[0].stage) < (w[1].title_be, w[1].stage)));

    let rt_keys = cfg.replacements.rt_refusal_keys();
    assert_eq!(rt_keys.len(), 64);
    assert!(rt_keys.iter().any(|k| k.title_be == 0x07c9_3bfb_77fe_cebb));
    assert!(!rt_keys.iter().any(|k| k.title_be == 0xe4a9_f58e_3acf_cf7b));

    let src_dir = shaders_replace_dir();
    let mut expected_from_src: BTreeMap<(u64, HwStage), (bool, bool)> = BTreeMap::new();
    let mut files: Vec<String> = std::fs::read_dir(&src_dir)
        .expect("read shaders/replace")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    for name in &files {
        let Some(stem) = name.strip_suffix(".hlsl") else { continue };
        let (hex, st_name) = stem.split_once('.').expect("hash.stage");
        if retired::is_retired(hex, st_name) {
            continue;
        }
        let title_be = parse_hex64_strict(hex).expect("hex64");
        let stage = parse_replace_stage(st_name).expect("stage");
        let has_views = src_dir.join(format!("{stem}.views")).is_file();
        let has_iface = src_dir.join(format!("{stem}.interface")).is_file();
        assert!(expected_from_src.insert((title_be, stage), (has_views, has_iface)).is_none());
    }
    assert_eq!(expected_from_src.len(), 71);

    for p in &cfg.replacements.pinned_active {
        let &PinnedReplacement { title_be, stage, expect_views, expect_interface, is_rt_refusal } = p;
        let &(src_views, src_iface) = expected_from_src
            .get(&(title_be, stage))
            .unwrap_or_else(|| panic!("pinned {title_be:016x} ({stage:?}) missing from shaders/replace"));
        assert_eq!(expect_views, src_views, "views mismatch for {title_be:016x}");
        assert_eq!(expect_interface, src_iface, "interface mismatch for {title_be:016x}");
        if is_rt_refusal {
            assert!(expect_interface, "RT refusal {title_be:016x} must require .interface");
        }
    }
}

#[test]
fn all_five_checked_in_parity_baselines_load_and_cross_validate() {
    let dir = baselines_dir();
    let live = vesuvite_corpus_gate::live::load_live_set(&dir.join("live-v1.json")).expect("load live-v1.json");
    assert_eq!(live.entries.len(), 36);
    let ledger = vesuvite_corpus_gate::ledger::load_fault_ledger(&dir.join("faults-v1.json"))
        .expect("load faults-v1.json");
    assert_eq!(ledger.refusals.len(), 128);
    assert_eq!(ledger.f76.len(), 4);
    let budgets = vesuvite_corpus_gate::budgets::load_budgets(&dir.join("budgets-v1.tsv"))
        .expect("load budgets-v1.tsv");
    assert_eq!(budgets.scanner, vesuvite_corpus_gate::parity::PARITY_SCANNER_ID);
    assert_eq!(budgets.rows.len(), 38_110);
    assert_eq!(budgets.w32_mesh_total_words, 284_086_239);
    let isa = vesuvite_corpus_gate::decoder::load_isa_baseline(&dir.join("isa-v1.tsv"))
        .expect("load isa-v1.tsv");
    assert_eq!(isa.programs, 19_064);
    assert_eq!(isa.occurrences, 37_778_341);
    assert_eq!(isa.unique_names, 385);
    assert_eq!(isa.encoding_name_pairs, 462);
    assert_eq!(isa.keys.len(), 2_632);
}

#[test]
fn invalid_parity_cli_and_env_combinations_exit_2() {
    let tmp = TempDir::new("cli-invalid");
    let repl_dir = tmp.path().join("repl");
    std::fs::create_dir_all(&repl_dir).expect("mkdir repl");
    let base_dir = tmp.path().join("base");
    std::fs::create_dir_all(&base_dir).expect("mkdir base");
    write_complete_baseline_dir(&base_dir);
    let cap_dir = tmp.path().join("cap");
    let corpus = write_synthetic_corpus(tmp.path());

    let repl_s = repl_dir.to_str().unwrap();
    let base_s = base_dir.to_str().unwrap();
    let cap_s = cap_dir.to_str().unwrap();
    let corpus_s = corpus.to_str().unwrap();
    let missing_repl = tmp.path().join("does-not-exist");
    let missing_repl_s = missing_repl.to_str().unwrap();
    let empty_base = tmp.path().join("empty-base");
    std::fs::create_dir_all(&empty_base).expect("mkdir empty-base");
    let empty_base_s = empty_base.to_str().unwrap();
    let occupied_file = tmp.path().join("occupied-file");
    std::fs::write(&occupied_file, b"keep-me").expect("write occupied file");
    let occupied_file_s = occupied_file.to_str().unwrap();
    let occupied_child = occupied_file.join("nested-cap");
    let occupied_child_s = occupied_child.to_str().unwrap();
    let existing_json_dir = tmp.path().join("existing-json-dir");
    std::fs::create_dir_all(&existing_json_dir).expect("mkdir existing-json-dir");
    let existing_json_dir_s = existing_json_dir.to_str().unwrap();
    let occupied_json_child = occupied_file.join("report.json");
    let occupied_json_child_s = occupied_json_child.to_str().unwrap();

    let cli_cases: &[(&str, Vec<&str>)] = &[
        ("missing --replacement-dir", vec!["check", "--parity", "--compiler", "v2", "--corpus", corpus_s]),
        ("nonexistent --replacement-dir", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", missing_repl_s, "--parity-baseline", base_s]),
        ("--limit with --capture-parity", vec!["check", "--capture-parity", cap_s, "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s, "--limit", "5"]),
        ("--only with --capture-parity", vec!["check", "--capture-parity", cap_s, "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s, "--only", "0000000000000001"]),
        ("--limit 0 with --parity", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--limit", "0"]),
        ("invalid --only with --parity", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--only", "nothex"]),
        ("--wave 32", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--wave", "32"]),
        ("--waves 64", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--waves", "64"]),
        ("--wave 32 overwritten by --waves 32,64", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s, "--wave", "32", "--waves", "32,64"]),
        ("--no-gate-dead-latch", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--no-gate-dead-latch"]),
        ("--no-gate-dead-latch overwritten by --gate-dead-latch", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s, "--no-gate-dead-latch", "--gate-dead-latch"]),
        ("--spirv-val-bin", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--spirv-val-bin", "/usr/bin/spirv-val"]),
        ("--spirv-val-sample", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--spirv-val-sample", "10"]),
        ("--spirv-val-sample overwritten by --spirv-val-all", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s, "--spirv-val-sample", "1", "--spirv-val-all"]),
        ("--spirv-val-changed", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--spirv-val-changed"]),
        ("--spirv-val-changed overwritten by --spirv-val-all", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s, "--spirv-val-changed", "--spirv-val-all"]),
        ("--allowlist", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--allowlist", "/tmp/allow.txt"]),
        ("--allow", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--allow", "/tmp/allow.txt"]),
        ("--capture-parity combined with --parity", vec!["check", "--parity", "--capture-parity", cap_s, "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s]),
        ("--capture-parity without explicit --parity-baseline", vec!["check", "--capture-parity", cap_s, "--corpus", corpus_s, "--replacement-dir", repl_s]),
        ("--capture-parity targeting existing regular file", vec!["check", "--capture-parity", occupied_file_s, "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s]),
        ("--capture-parity under non-directory ancestor", vec!["check", "--capture-parity", occupied_child_s, "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s]),
        ("--parity --json targeting existing directory", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s, "--json", existing_json_dir_s]),
        ("--parity --json under non-directory ancestor", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s, "--json", occupied_json_child_s]),
        ("missing baseline files", vec!["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", empty_base_s]),
        ("--capture-parity targeting baseline dir", vec!["check", "--capture-parity", base_s, "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s]),
        ("--compiler v1", vec!["check", "--parity", "--compiler", "v1", "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s]),
        ("--compiler both", vec!["check", "--parity", "--compiler", "both", "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s]),
        ("--compiler v3", vec!["check", "--parity", "--compiler", "v3", "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s]),
        ("--only with --only-blake3", vec!["check", "--parity", "--compiler", "v2", "--corpus", corpus_s, "--replacement-dir", repl_s, "--only", "0000000000000001", "--only-blake3", "0000000000000002"]),
        ("--only-blake3 with --capture-parity", vec!["check", "--capture-parity", cap_s, "--compiler", "v2", "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s, "--only-blake3", "0000000000000001"]),
        ("--only-blake3 without parity", vec!["check", "--corpus", corpus_s, "--only-blake3", "0000000000000001"]),
    ];

    for (label, args) in cli_cases {
        let out = run_bin(args, &[]);
        assert_eq!(
            out.status.code(),
            Some(2),
            "case {label:?}: expected exit 2, got {:?}\nstderr: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert_eq!(
        std::fs::read(&occupied_file).expect("read occupied file"),
        b"keep-me",
        "pre-plan destination failure must not modify existing regular file"
    );

    let env_out = run_bin(
        &[
            "check",
            "--parity",
            "--corpus",
            corpus_s,
            "--replacement-dir",
            repl_s,
            "--parity-baseline",
            base_s,
        ],
        &[("VSV_SHADER_LOOP_LIMIT", "10")],
    );
    assert_eq!(env_out.status.code(), Some(2), "forbidden VSV_SHADER_LOOP_LIMIT=10 must exit 2");
    assert!(
        String::from_utf8_lossy(&env_out.stderr).contains("VSV_SHADER_LOOP_LIMIT"),
        "stderr should name forbidden env var: {}",
        String::from_utf8_lossy(&env_out.stderr)
    );

    let loop_report_env_out = run_bin(
        &["check", "--parity", "--corpus", corpus_s, "--replacement-dir", repl_s, "--parity-baseline", base_s],
        &[("VSV_LOOP_REPORT", "1")],
    );
    assert_eq!(loop_report_env_out.status.code(), Some(2), "forbidden VSV_LOOP_REPORT=1 must exit 2");
    assert!(
        String::from_utf8_lossy(&loop_report_env_out.stderr).contains("VSV_LOOP_REPORT"),
        "stderr should name VSV_LOOP_REPORT: {}",
        String::from_utf8_lossy(&loop_report_env_out.stderr)
    );

    let fake_llvm = tmp.path().join("fake-llvm");
    std::fs::create_dir_all(&fake_llvm).expect("mkdir fake-llvm");
    for tool in ["llvm-mc", "llvm-objdump"] {
        let p = fake_llvm.join(tool);
        std::fs::write(&p, "#!/bin/sh\necho 'LLVM version 19.1.0'\n").expect("write fake llvm");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        }
    }
    let llvm_out = run_bin(
        &[
            "check",
            "--parity",
            "--corpus",
            corpus_s,
            "--replacement-dir",
            repl_s,
            "--parity-baseline",
            base_s,
            "--llvm-dir",
            fake_llvm.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(llvm_out.status.code(), Some(2), "wrong LLVM major version must exit 2");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let ro_dir = tmp.path().join("readonly-dir");
        std::fs::create_dir_all(&ro_dir).expect("mkdir readonly-dir");
        std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555))
            .expect("chmod readonly-dir");
        let ro_enforced = std::fs::write(ro_dir.join("probe"), b"x").is_err();
        let (ro_cap_out, ro_json_out) = if ro_enforced {
            let ro_cap = ro_dir.join("cap");
            let cap_out = run_bin(
                &[
                    "check",
                    "--capture-parity",
                    ro_cap.to_str().unwrap(),
                    "--corpus",
                    corpus_s,
                    "--replacement-dir",
                    repl_s,
                    "--parity-baseline",
                    base_s,
                ],
                &[],
            );
            let ro_json = ro_dir.join("out.json");
            let json_out = run_bin(
                &[
                    "check",
                    "--parity",
                    "--corpus",
                    corpus_s,
                    "--replacement-dir",
                    repl_s,
                    "--parity-baseline",
                    base_s,
                    "--json",
                    ro_json.to_str().unwrap(),
                ],
                &[],
            );
            (Some(cap_out), Some(json_out))
        } else {
            (None, None)
        };
        let _ = std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755));
        if let Some(out) = ro_cap_out {
            assert_eq!(
                out.status.code(),
                Some(2),
                "unwritable --capture-parity parent must exit 2\nstderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        if let Some(out) = ro_json_out {
            assert_eq!(
                out.status.code(),
                Some(2),
                "unwritable --json parent must exit 2\nstderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    let cap_clash_dir = tmp.path().join("cap-clash");
    std::fs::create_dir_all(&cap_clash_dir).expect("mkdir cap-clash");
    let budget_sentinel = cap_clash_dir.join("budgets-v1.tsv");
    std::fs::write(&budget_sentinel, "# sentinel-budget\n").expect("write budget sentinel");
    let out_cap_clash = run_bin(
        &[
            "check",
            "--capture-parity",
            cap_clash_dir.to_str().unwrap(),
            "--corpus",
            corpus.to_str().unwrap(),
            "--replacement-dir",
            repl_dir.to_str().unwrap(),
            "--parity-baseline",
            base_dir.to_str().unwrap(),
            "--json",
            budget_sentinel.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(
        out_cap_clash.status.code(),
        Some(2),
        "--json colliding with capture candidate must exit 2\nstderr: {}",
        String::from_utf8_lossy(&out_cap_clash.stderr)
    );
    assert_eq!(
        std::fs::read_to_string(&budget_sentinel).expect("read sentinel"),
        "# sentinel-budget\n"
    );

    let live_before = std::fs::read_to_string(base_dir.join("live-v1.json")).expect("read live-v1.json");
    let aliased_live = base_dir.join(".").join("live-v1.json");
    let out_base_clash = run_bin(
        &[
            "check",
            "--parity",
            "--corpus",
            corpus.to_str().unwrap(),
            "--replacement-dir",
            repl_dir.to_str().unwrap(),
            "--parity-baseline",
            base_dir.to_str().unwrap(),
            "--json",
            aliased_live.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(
        out_base_clash.status.code(),
        Some(2),
        "--json overwriting baseline live-v1.json must exit 2\nstderr: {}",
        String::from_utf8_lossy(&out_base_clash.stderr)
    );
    assert_eq!(
        std::fs::read_to_string(base_dir.join("live-v1.json")).expect("re-read live-v1.json"),
        live_before
    );

    #[cfg(unix)]
    {
        let link_live = tmp.path().join("link-to-live.json");
        std::os::unix::fs::symlink(base_dir.join("live-v1.json"), &link_live).expect("symlink");
        let out_link_clash = run_bin(
            &[
                "check",
                "--parity",
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                base_dir.to_str().unwrap(),
                "--json",
                link_live.to_str().unwrap(),
            ],
            &[],
        );
        assert_eq!(
            out_link_clash.status.code(),
            Some(2),
            "symlink --json resolving to baseline live-v1.json must exit 2\nstderr: {}",
            String::from_utf8_lossy(&out_link_clash.stderr)
        );
        assert_eq!(
            std::fs::read_to_string(base_dir.join("live-v1.json")).expect("re-read after symlink"),
            live_before
        );

        let cap_sym_dir = tmp.path().join("cap-sym");
        std::fs::create_dir_all(&cap_sym_dir).expect("mkdir cap-sym");
        let report_target = tmp.path().join("report-via-cand-link.json");
        std::fs::write(&report_target, "keep-report-bytes\n").expect("write report target");
        std::os::unix::fs::symlink(&report_target, cap_sym_dir.join("budgets-v1.tsv"))
            .expect("symlink candidate to report");
        let out_cand_link = run_bin(
            &[
                "check",
                "--capture-parity",
                cap_sym_dir.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                base_dir.to_str().unwrap(),
                "--json",
                report_target.to_str().unwrap(),
            ],
            &[],
        );
        let cand_stderr = String::from_utf8_lossy(&out_cand_link.stderr);
        assert_eq!(
            out_cand_link.status.code(),
            Some(2),
            "candidate symlink colliding with --json must exit 2\nstderr: {cand_stderr}"
        );
        assert!(
            cand_stderr.contains("collides with --capture-parity candidate"),
            "expected collision diagnostic: {cand_stderr}"
        );
        assert_eq!(
            std::fs::read_to_string(&report_target).expect("re-read report target"),
            "keep-report-bytes\n"
        );

        let ext_dir = tmp.path().join("external-base-target");
        std::fs::create_dir_all(&ext_dir).expect("mkdir ext");
        let ext_live = ext_dir.join("real-live.json");
        std::fs::write(&ext_live, &live_before).expect("write external live");
        let sym_base_dir = tmp.path().join("sym-base");
        std::fs::create_dir_all(&sym_base_dir).expect("mkdir sym-base");
        write_complete_baseline_dir(&sym_base_dir);
        std::fs::remove_file(sym_base_dir.join("live-v1.json")).expect("rm live-v1");
        std::os::unix::fs::symlink(&ext_live, sym_base_dir.join("live-v1.json"))
            .expect("symlink baseline member outside dir");
        let out_base_member_link = run_bin(
            &[
                "check",
                "--parity",
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                sym_base_dir.to_str().unwrap(),
                "--json",
                ext_live.to_str().unwrap(),
            ],
            &[],
        );
        let base_link_stderr = String::from_utf8_lossy(&out_base_member_link.stderr);
        assert_eq!(
            out_base_member_link.status.code(),
            Some(2),
            "--json resolving to symlinked baseline member must exit 2\nstderr: {base_link_stderr}"
        );
        assert!(
            base_link_stderr.contains("resolves to protected input"),
            "expected protected input collision diagnostic: {base_link_stderr}"
        );
        assert_eq!(
            std::fs::read_to_string(&ext_live).expect("re-read external live"),
            live_before
        );

        let cap_sym_base = tmp.path().join("cap-sym-base");
        std::fs::create_dir_all(&cap_sym_base).expect("mkdir cap-sym-base");
        std::os::unix::fs::symlink(&ext_live, cap_sym_base.join("faults-v1.json"))
            .expect("symlink capture candidate to external baseline target");
        let out_cand_base_link = run_bin(
            &[
                "check",
                "--capture-parity",
                cap_sym_base.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                sym_base_dir.to_str().unwrap(),
            ],
            &[],
        );
        let cand_base_stderr = String::from_utf8_lossy(&out_cand_base_link.stderr);
        assert_eq!(
            out_cand_base_link.status.code(),
            Some(2),
            "capture candidate symlink targeting symlinked baseline member must exit 2\nstderr: {cand_base_stderr}"
        );
        assert!(
            cand_base_stderr.contains("resolves to protected input"),
            "expected protected input diagnostic: {cand_base_stderr}"
        );
        assert_eq!(
            std::fs::read_to_string(&ext_live).expect("re-read external live after capture"),
            live_before
        );

        let cap_sym_dangling = tmp.path().join("cap-sym-dangling");
        std::fs::create_dir_all(&cap_sym_dangling).expect("mkdir cap-sym-dangling");
        let future_report = tmp.path().join("future-report.json");
        std::os::unix::fs::symlink(&future_report, cap_sym_dangling.join("budgets-v1.tsv"))
            .expect("symlink dangling candidate to future json");
        let out_dangling = run_bin(
            &[
                "check",
                "--capture-parity",
                cap_sym_dangling.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                base_dir.to_str().unwrap(),
                "--json",
                future_report.to_str().unwrap(),
            ],
            &[],
        );
        let dangling_stderr = String::from_utf8_lossy(&out_dangling.stderr);
        assert_eq!(
            out_dangling.status.code(),
            Some(2),
            "dangling candidate symlink colliding with --json must exit 2\nstderr: {dangling_stderr}"
        );
        assert!(
            dangling_stderr.contains("collides with --capture-parity candidate"),
            "expected collision diagnostic for dangling link: {dangling_stderr}"
        );
        assert!(!future_report.exists(), "colliding non-existent --json must not be created");

        let rel_cand_dir = tmp.path().join("cap-rel-cand");
        std::fs::create_dir_all(&rel_cand_dir).expect("mkdir cap-rel-cand");
        std::os::unix::fs::symlink("isa-v1.tsv", rel_cand_dir.join("budgets-v1.tsv"))
            .expect("relative symlink candidate to candidate");
        let out_rel_cand = run_bin(
            &[
                "check",
                "--capture-parity",
                rel_cand_dir.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                base_dir.to_str().unwrap(),
            ],
            &[],
        );
        let rel_cand_stderr = String::from_utf8_lossy(&out_rel_cand.stderr);
        assert_eq!(
            out_rel_cand.status.code(),
            Some(2),
            "relative candidate-to-candidate symlink must exit 2\nstderr: {rel_cand_stderr}"
        );
        assert!(
            rel_cand_stderr.contains("collides with --capture-parity candidate"),
            "expected candidate collision diagnostic: {rel_cand_stderr}"
        );

        let dangling_base_dir = tmp.path().join("dangling-base");
        std::fs::create_dir_all(&dangling_base_dir).expect("mkdir dangling-base");
        write_complete_baseline_dir(&dangling_base_dir);
        let uncreated_cap = tmp.path().join("uncreated-cap");
        std::fs::remove_file(dangling_base_dir.join("budgets-v1.tsv")).expect("rm budgets");
        std::os::unix::fs::symlink(
            "../uncreated-cap/budgets-v1.tsv",
            dangling_base_dir.join("budgets-v1.tsv"),
        )
        .expect("symlink baseline budgets to missing cap dir");
        let out_missing_cap = run_bin(
            &[
                "check",
                "--capture-parity",
                uncreated_cap.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                dangling_base_dir.to_str().unwrap(),
            ],
            &[],
        );
        let missing_cap_stderr = String::from_utf8_lossy(&out_missing_cap.stderr);
        assert_eq!(
            out_missing_cap.status.code(),
            Some(2),
            "dangling baseline symlink into uncreated capture dir must exit 2\nstderr: {missing_cap_stderr}"
        );
        assert!(
            missing_cap_stderr.contains("resolves to protected input"),
            "expected protected input diagnostic: {missing_cap_stderr}"
        );
        assert!(!uncreated_cap.exists(), "colliding capture dir must not be created");

        let uncreated_json_dir = tmp.path().join("uncreated-json");
        let uncreated_json = uncreated_json_dir.join("report.json");
        let clean_cap_dir = tmp.path().join("clean-cap-unused");
        std::fs::remove_file(dangling_base_dir.join("faults-v1.json")).expect("rm faults");
        std::os::unix::fs::symlink(
            "../uncreated-json/report.json",
            dangling_base_dir.join("faults-v1.json"),
        )
        .expect("symlink baseline faults to missing json dir");
        let out_missing_json = run_bin(
            &[
                "check",
                "--capture-parity",
                clean_cap_dir.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                dangling_base_dir.to_str().unwrap(),
                "--json",
                uncreated_json.to_str().unwrap(),
            ],
            &[],
        );
        let missing_json_stderr = String::from_utf8_lossy(&out_missing_json.stderr);
        assert_eq!(
            out_missing_json.status.code(),
            Some(2),
            "dangling baseline symlink into uncreated --json parent must exit 2\nstderr: {missing_json_stderr}"
        );
        assert!(
            missing_json_stderr.contains("resolves to protected input"),
            "expected protected input diagnostic for uncreated json parent: {missing_json_stderr}"
        );
        assert!(!uncreated_json_dir.exists(), "colliding --json parent dir must not be created");
        assert!(!clean_cap_dir.exists(), "capture dir must not be created when --json collides");

        let valid_link_cap = tmp.path().join("cap-valid-link");
        std::fs::create_dir_all(&valid_link_cap).expect("mkdir cap-valid-link");
        let shared_new_dir = tmp.path().join("shared-new-dir");
        std::os::unix::fs::symlink(
            "../shared-new-dir/budgets-distinct.tsv",
            valid_link_cap.join("budgets-v1.tsv"),
        )
        .expect("symlink capture candidate to distinct file in planned json dir");
        let distinct_json = shared_new_dir.join("report-distinct.json");
        let out_valid_distinct = run_bin(
            &[
                "check",
                "--capture-parity",
                valid_link_cap.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                base_dir.to_str().unwrap(),
                "--jobs",
                "1",
                "--json",
                distinct_json.to_str().unwrap(),
            ],
            &[],
        );
        let valid_distinct_stderr = String::from_utf8_lossy(&out_valid_distinct.stderr);
        assert_eq!(
            out_valid_distinct.status.code(),
            Some(1),
            "distinct candidate symlink into planned --json dir must pass preflight and run capture\nstderr: {valid_distinct_stderr}"
        );
        let written_budgets = std::fs::read_to_string(shared_new_dir.join("budgets-distinct.tsv"))
            .expect("read budgets written through symlink into newly created dir");
        assert!(
            written_budgets.contains("scanner=parity-opswitch-v2"),
            "expected budgets TSV content, got: {written_budgets}"
        );
        let written_json = std::fs::read_to_string(&distinct_json)
            .expect("read distinct json report");
        let parsed_distinct: ParityReport =
            serde_json::from_str(&written_json).expect("parse distinct json report");
        assert_eq!(parsed_distinct.mode, "capture");

        let hl_alias = tmp.path().join("hardlink-live-alias.json");
        std::fs::hard_link(base_dir.join("live-v1.json"), &hl_alias)
            .expect("hard-link alias to baseline live-v1.json");
        let cap_hl_base = tmp.path().join("cap-hl-base");
        std::fs::create_dir_all(&cap_hl_base).expect("mkdir cap-hl-base");
        std::os::unix::fs::symlink(&hl_alias, cap_hl_base.join("budgets-v1.tsv"))
            .expect("symlink capture candidate to hard-linked baseline alias");
        let out_hl_base = run_bin(
            &[
                "check",
                "--capture-parity",
                cap_hl_base.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                base_dir.to_str().unwrap(),
            ],
            &[],
        );
        let hl_base_stderr = String::from_utf8_lossy(&out_hl_base.stderr);
        assert_eq!(
            out_hl_base.status.code(),
            Some(2),
            "candidate symlink to hard-linked baseline alias must exit 2\nstderr: {hl_base_stderr}"
        );
        assert!(
            hl_base_stderr.contains("same file identity"),
            "expected file identity collision diagnostic: {hl_base_stderr}"
        );
        assert_eq!(
            std::fs::read_to_string(base_dir.join("live-v1.json"))
                .expect("re-read live-v1 after hard-link guard"),
            live_before
        );

        let cap_hl_out = tmp.path().join("cap-hl-out");
        std::fs::create_dir_all(&cap_hl_out).expect("mkdir cap-hl-out");
        let hl_out_cand = cap_hl_out.join("budgets-v1.tsv");
        let hl_out_json = tmp.path().join("hl-out-report.json");
        std::fs::write(&hl_out_cand, "keep-hardlinked-output\n").expect("write hard-link source");
        std::fs::hard_link(&hl_out_cand, &hl_out_json).expect("hard-link output alias");
        let out_hl_outputs = run_bin(
            &[
                "check",
                "--capture-parity",
                cap_hl_out.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                base_dir.to_str().unwrap(),
                "--json",
                hl_out_json.to_str().unwrap(),
            ],
            &[],
        );
        let hl_out_stderr = String::from_utf8_lossy(&out_hl_outputs.stderr);
        assert_eq!(
            out_hl_outputs.status.code(),
            Some(2),
            "hard-linked output alias between candidate and --json must exit 2\nstderr: {hl_out_stderr}"
        );
        assert!(
            hl_out_stderr.contains("same file identity"),
            "expected output hard-link identity diagnostic: {hl_out_stderr}"
        );
        assert_eq!(
            std::fs::read_to_string(&hl_out_json).expect("re-read hard-linked output"),
            "keep-hardlinked-output\n"
        );

        let repl_deep = tmp.path().join("repl-deep");
        let deep_nested = repl_deep.join("a/b/c/d/e/f");
        std::fs::create_dir_all(&deep_nested).expect("mkdir deep nested repl dir");
        let ext_retired = tmp.path().join("external-deep-retired.spv");
        std::fs::write(&ext_retired, "keep-deep-retired-bytes\n").expect("write external retired");
        std::os::unix::fs::symlink(
            &ext_retired,
            deep_nested.join("136986812880cead.compute.spv"),
        )
        .expect("symlink depth-6 retired file outside replacement-dir");
        let out_deep_repl = run_bin(
            &[
                "check",
                "--parity",
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_deep.to_str().unwrap(),
                "--parity-baseline",
                base_dir.to_str().unwrap(),
                "--json",
                ext_retired.to_str().unwrap(),
            ],
            &[],
        );
        let deep_repl_stderr = String::from_utf8_lossy(&out_deep_repl.stderr);
        assert_eq!(
            out_deep_repl.status.code(),
            Some(2),
            "--json resolving to depth-6 retired replacement symlink target must exit 2\nstderr: {deep_repl_stderr}"
        );
        assert!(
            deep_repl_stderr.contains("resolves to protected input"),
            "expected protected input diagnostic for deep replacement symlink: {deep_repl_stderr}"
        );
        assert_eq!(
            std::fs::read_to_string(&ext_retired).expect("re-read external deep retired"),
            "keep-deep-retired-bytes\n"
        );

        let anc_base_dir = tmp.path().join("anc-base");
        std::fs::create_dir_all(&anc_base_dir).expect("mkdir anc-base");
        write_complete_baseline_dir(&anc_base_dir);
        let anc_root = tmp.path().join("out-anc");
        let anc_cap_sub = anc_root.join("budget/sub");
        std::fs::remove_file(anc_base_dir.join("budgets-v1.tsv")).expect("rm anc budgets");
        std::os::unix::fs::symlink("../out-anc/budget", anc_base_dir.join("budgets-v1.tsv"))
            .expect("symlink baseline budgets to planned capture ancestor");
        let out_anc_cap = run_bin(
            &[
                "check",
                "--capture-parity",
                anc_cap_sub.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                anc_base_dir.to_str().unwrap(),
            ],
            &[],
        );
        let anc_cap_stderr = String::from_utf8_lossy(&out_anc_cap.stderr);
        assert_eq!(
            out_anc_cap.status.code(),
            Some(2),
            "planned capture ancestor colliding with dangling baseline member must exit 2\nstderr: {anc_cap_stderr}"
        );
        assert!(
            anc_cap_stderr.contains("planned directory")
                && anc_cap_stderr.contains("collides with protected input"),
            "expected planned directory collision diagnostic: {anc_cap_stderr}"
        );
        assert!(!anc_root.exists(), "colliding planned capture ancestor must not be created");

        let anc_json_root = tmp.path().join("out-json-anc");
        let anc_json_file = anc_json_root.join("node/report.json");
        let clean_cap_anc = tmp.path().join("clean-cap-anc");
        std::fs::remove_file(anc_base_dir.join("faults-v1.json")).expect("rm anc faults");
        std::os::unix::fs::symlink("../out-json-anc/node", anc_base_dir.join("faults-v1.json"))
            .expect("symlink baseline faults to planned json ancestor");
        let out_anc_json = run_bin(
            &[
                "check",
                "--capture-parity",
                clean_cap_anc.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                anc_base_dir.to_str().unwrap(),
                "--json",
                anc_json_file.to_str().unwrap(),
            ],
            &[],
        );
        let anc_json_stderr = String::from_utf8_lossy(&out_anc_json.stderr);
        assert_eq!(
            out_anc_json.status.code(),
            Some(2),
            "planned --json ancestor colliding with dangling baseline member must exit 2\nstderr: {anc_json_stderr}"
        );
        assert!(
            anc_json_stderr.contains("planned directory")
                && anc_json_stderr.contains("collides with protected input"),
            "expected planned json directory collision diagnostic: {anc_json_stderr}"
        );
        assert!(!anc_json_root.exists(), "colliding planned json ancestor must not be created");
        assert!(!clean_cap_anc.exists(), "capture dir must not be created when json ancestor collides");

        use std::os::unix::fs::PermissionsExt;
        let repl_unreadable = tmp.path().join("repl-unreadable");
        let secret_subdir = repl_unreadable.join("unexpected/secret");
        std::fs::create_dir_all(&secret_subdir).expect("mkdir unreadable repl subdir");
        let ext_secret = tmp.path().join("external-secret-retired.spv");
        std::fs::write(&ext_secret, "keep-secret-retired-bytes\n").expect("write external secret");
        std::os::unix::fs::symlink(
            &ext_secret,
            secret_subdir.join("136986812880cead.compute.spv"),
        )
        .expect("symlink retired file inside unreadable subdir");
        std::fs::set_permissions(&secret_subdir, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 000 secret_subdir");
        let read_denied = std::fs::read_dir(&secret_subdir).is_err();
        let out_unreadable = run_bin(
            &[
                "check",
                "--parity",
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_unreadable.to_str().unwrap(),
                "--parity-baseline",
                base_dir.to_str().unwrap(),
                "--json",
                ext_secret.to_str().unwrap(),
            ],
            &[],
        );
        std::fs::set_permissions(&secret_subdir, std::fs::Permissions::from_mode(0o700))
            .expect("restore 700 secret_subdir");
        let unreadable_stderr = String::from_utf8_lossy(&out_unreadable.stderr);
        assert_eq!(
            out_unreadable.status.code(),
            Some(2),
            "unreadable replacement subtree must fail closed in preflight with exit 2\nstderr: {unreadable_stderr}"
        );
        if read_denied {
            assert!(
                unreadable_stderr.contains("cannot be read"),
                "expected directory read error diagnostic: {unreadable_stderr}"
            );
        } else {
            assert!(
                unreadable_stderr.contains("resolves to protected input"),
                "expected protected input diagnostic when mode bits are bypassed: {unreadable_stderr}"
            );
        }
        assert_eq!(
            std::fs::read_to_string(&ext_secret).expect("re-read external secret"),
            "keep-secret-retired-bytes\n"
        );

        let slash_link = tmp.path().join("bad-trailing-slash-json");
        std::os::unix::fs::symlink(
            format!("{}/", hl_alias.display()),
            &slash_link,
        )
        .expect("symlink with trailing slash to hard-linked baseline alias");
        let out_slash_link = run_bin(
            &[
                "check",
                "--parity",
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                base_dir.to_str().unwrap(),
                "--json",
                slash_link.to_str().unwrap(),
            ],
            &[],
        );
        let slash_link_stderr = String::from_utf8_lossy(&out_slash_link.stderr);
        assert_eq!(
            out_slash_link.status.code(),
            Some(2),
            "malformed trailing-slash symlink to hard-linked baseline must exit 2\nstderr: {slash_link_stderr}"
        );
        assert!(
            slash_link_stderr.contains("is not a directory"),
            "expected not-a-directory diagnostic: {slash_link_stderr}"
        );
        assert_eq!(
            std::fs::read_to_string(base_dir.join("live-v1.json"))
                .expect("re-read live-v1 after trailing-slash symlink"),
            live_before
        );

        let keep_dot_file = tmp.path().join("keep-dot-report.json");
        std::fs::write(&keep_dot_file, "keep-dot-bytes\n").expect("write keep-dot-report");
        let direct_dot_arg = format!("{}/.", keep_dot_file.display());
        let out_direct_dot = run_bin(
            &[
                "check",
                "--parity",
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                base_dir.to_str().unwrap(),
                "--json",
                &direct_dot_arg,
            ],
            &[],
        );
        let direct_dot_stderr = String::from_utf8_lossy(&out_direct_dot.stderr);
        assert_eq!(
            out_direct_dot.status.code(),
            Some(2),
            "direct --json ending in /. on existing file must exit 2\nstderr: {direct_dot_stderr}"
        );
        assert!(
            direct_dot_stderr.contains("is not a directory"),
            "expected not-a-directory diagnostic for direct /.: {direct_dot_stderr}"
        );
        assert_eq!(
            std::fs::read_to_string(&keep_dot_file).expect("re-read keep-dot after direct /."),
            "keep-dot-bytes\n"
        );

        let dot_link = tmp.path().join("bad-dot-symlink-json");
        std::os::unix::fs::symlink(&direct_dot_arg, &dot_link)
            .expect("symlink ending in /. to existing file");
        let out_dot_link = run_bin(
            &[
                "check",
                "--parity",
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                base_dir.to_str().unwrap(),
                "--json",
                dot_link.to_str().unwrap(),
            ],
            &[],
        );
        let dot_link_stderr = String::from_utf8_lossy(&out_dot_link.stderr);
        assert_eq!(
            out_dot_link.status.code(),
            Some(2),
            "symlink ending in /. to existing file must exit 2\nstderr: {dot_link_stderr}"
        );
        assert!(
            dot_link_stderr.contains("is not a directory"),
            "expected not-a-directory diagnostic for symlink /.: {dot_link_stderr}"
        );
        assert_eq!(
            std::fs::read_to_string(&keep_dot_file).expect("re-read keep-dot after symlink /."),
            "keep-dot-bytes\n"
        );

        let out_dash_dot = run_bin(
            &[
                "check",
                "--parity",
                "--corpus",
                corpus.to_str().unwrap(),
                "--replacement-dir",
                repl_dir.to_str().unwrap(),
                "--parity-baseline",
                base_dir.to_str().unwrap(),
                "--json",
                "-/.",
            ],
            &[],
        );
        assert_eq!(
            out_dash_dot.status.code(),
            Some(2),
            "--json -/. must not select stdout and must exit 2\nstderr: {}",
            String::from_utf8_lossy(&out_dash_dot.stderr)
        );
    }
}

#[test]
fn retired_replacement_negative_control_emits_json_and_exits_1() {
    let tmp = TempDir::new("retired-neg");
    let repl_dir = tmp.path().join("repl");
    std::fs::create_dir_all(&repl_dir).expect("mkdir repl");
    std::fs::write(repl_dir.join("136986812880cead.compute.spv"), [0x03u8, 0x02, 0x23, 0x07])
        .expect("write retired spv");

    let base_dir = tmp.path().join("base");
    std::fs::create_dir_all(&base_dir).expect("mkdir base");
    write_complete_baseline_dir(&base_dir);
    let corpus = write_synthetic_corpus(tmp.path());
    let cap_dir = tmp.path().join("captured");

    let out_cap = run_bin(
        &[
            "check",
            "--capture-parity",
            cap_dir.to_str().unwrap(),
            "--compiler",
            "v2",
            "--corpus",
            corpus.to_str().unwrap(),
            "--replacement-dir",
            repl_dir.to_str().unwrap(),
            "--parity-baseline",
            base_dir.to_str().unwrap(),
            "--jobs",
            "2",
            "--json",
            "-",
        ],
        &[],
    );
    assert_eq!(
        out_cap.status.code(),
        Some(1),
        "capture-parity with retired binary must exit 1, stderr: {}",
        String::from_utf8_lossy(&out_cap.stderr)
    );
    let cap_stdout = String::from_utf8(out_cap.stdout).expect("utf8 json stdout");
    let cap_stderr = String::from_utf8(out_cap.stderr).expect("utf8 human stderr");
    let cap_report: ParityReport = serde_json::from_str(&cap_stdout).expect("parse capture JSON");
    assert_eq!(cap_report.schema, PARITY_SCHEMA_VERSION);
    assert_eq!(cap_report.mode, "capture");
    assert_eq!(cap_report.compiler, vesuvite_shader::CompilerProvenance::V2);
    assert_eq!(cap_report.status, GateStatus::Fail);
    assert!(cap_stderr.contains("parity capture FAIL"), "expected human summary on stderr: {cap_stderr}");
    assert!(
        cap_report.issues.iter().any(|i| {
            i.gate == GateId::G1Descriptors
                && i.code == "retired_replacement"
                && i.message.contains("136986812880cead.compute.spv")
        }),
        "expected retired_replacement issue in capture JSON: {:?}",
        cap_report.issues
    );
    assert!(cap_dir.join("isa-v1.tsv").is_file(), "capture mode must write isa-v1.tsv");
    assert!(cap_dir.join("budgets-v1.tsv").is_file(), "capture mode must write budgets-v1.tsv");

    let json_file = tmp.path().join("parity-report.json");
    let out_parity = run_bin(
        &[
            "check",
            "--parity",
            "--corpus",
            corpus.to_str().unwrap(),
            "--replacement-dir",
            repl_dir.to_str().unwrap(),
            "--parity-baseline",
            base_dir.to_str().unwrap(),
            "--jobs",
            "2",
            "--json",
            json_file.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(
        out_parity.status.code(),
        Some(1),
        "parity with retired binary must exit 1, stderr: {}",
        String::from_utf8_lossy(&out_parity.stderr)
    );
    let parity_stdout = String::from_utf8(out_parity.stdout).expect("utf8 human stdout");
    assert!(parity_stdout.contains("parity check FAIL"), "expected human summary on stdout: {parity_stdout}");
    let json_text = std::fs::read_to_string(&json_file).expect("read json file");
    let parity_report: ParityReport = serde_json::from_str(&json_text).expect("parse parity JSON file");
    assert_eq!(parity_report.schema, PARITY_SCHEMA_VERSION);
    assert_eq!(parity_report.mode, "check");
    assert_eq!(parity_report.compiler, vesuvite_shader::CompilerProvenance::V2);
    assert_eq!(parity_report.status, GateStatus::Fail);
    assert_eq!(parity_report.gates.len(), 7);
    assert!(
        parity_report.issues.iter().any(|i| {
            i.gate == GateId::G1Descriptors
                && i.code == "retired_replacement"
                && i.message.contains("136986812880cead.compute.spv")
        }),
        "expected retired_replacement issue in parity JSON: {:?}",
        parity_report.issues
    );
}

#[test]
fn bad_and_truncated_corpus_exit_nonzero_cleanly_with_json() {
    let tmp = TempDir::new("bad-corpus");
    let repl_dir = tmp.path().join("repl");
    std::fs::create_dir_all(&repl_dir).expect("mkdir repl");
    let base_dir = tmp.path().join("base");
    std::fs::create_dir_all(&base_dir).expect("mkdir base");
    write_complete_baseline_dir(&base_dir);

    let bad_magic = tmp.path().join("bad_magic.bin");
    std::fs::write(&bad_magic, b"NOT_A_CORPUS_HEADER").expect("write bad magic");
    let out_bad = run_bin(
        &[
            "check",
            "--parity",
            "--corpus",
            bad_magic.to_str().unwrap(),
            "--replacement-dir",
            repl_dir.to_str().unwrap(),
            "--parity-baseline",
            base_dir.to_str().unwrap(),
            "--json",
            "-",
        ],
        &[],
    );
    assert_eq!(out_bad.status.code(), Some(1));
    let bad_stderr = String::from_utf8_lossy(&out_bad.stderr);
    assert!(!bad_stderr.contains("panicked"), "must not panic: {bad_stderr}");
    let bad_report: ParityReport =
        serde_json::from_slice(&out_bad.stdout).expect("parse bad_magic JSON");
    assert_eq!(bad_report.status, GateStatus::Fail);
    assert!(
        bad_report.issues.iter().any(|i| i.code == "corpus_bad_magic"),
        "expected corpus_bad_magic: {:?}",
        bad_report.issues
    );

    let truncated = tmp.path().join("truncated.bin");
    let mut trunc_bytes = b"VICPSHD1".to_vec();
    trunc_bytes.extend_from_slice(&1024u32.to_le_bytes());
    trunc_bytes.extend_from_slice(&[0xaa; 12]);
    std::fs::write(&truncated, &trunc_bytes).expect("write truncated");
    let out_trunc = run_bin(
        &[
            "check",
            "--parity",
            "--corpus",
            truncated.to_str().unwrap(),
            "--replacement-dir",
            repl_dir.to_str().unwrap(),
            "--parity-baseline",
            base_dir.to_str().unwrap(),
            "--json",
            "-",
        ],
        &[],
    );
    assert_eq!(out_trunc.status.code(), Some(1));
    let trunc_stderr = String::from_utf8_lossy(&out_trunc.stderr);
    assert!(!trunc_stderr.contains("panicked"), "must not panic: {trunc_stderr}");
    let trunc_report: ParityReport =
        serde_json::from_slice(&out_trunc.stdout).expect("parse truncated JSON");
    assert_eq!(trunc_report.status, GateStatus::Fail);
    assert!(
        trunc_report.issues.iter().any(|i| i.code == "corpus_truncated"),
        "expected corpus_truncated: {:?}",
        trunc_report.issues
    );
}

#[test]
fn clean_legacy_check_with_decoder_gate_exits_0() {
    let tmp = TempDir::new("clean-legacy");
    let corpus = write_synthetic_corpus(tmp.path());
    let manifest = tmp.path().join("synthetic.manifest");

    let gen_out = run_bin(
        &[
            "generate",
            "--corpus",
            corpus.to_str().unwrap(),
            "--out",
            manifest.to_str().unwrap(),
            "--jobs",
            "2",
        ],
        &[],
    );
    assert_eq!(
        gen_out.status.code(),
        Some(0),
        "generate must exit 0, stderr: {}",
        String::from_utf8_lossy(&gen_out.stderr)
    );

    let chk = run_bin(
        &[
            "check",
            "--corpus",
            corpus.to_str().unwrap(),
            "--baseline",
            manifest.to_str().unwrap(),
            "--gate-decoder",
            "--jobs",
            "2",
        ],
        &[],
    );
    let stdout = String::from_utf8_lossy(&chk.stdout);
    let stderr = String::from_utf8_lossy(&chk.stderr);
    assert_eq!(chk.status.code(), Some(0), "clean check must exit 0\nstdout: {stdout}\nstderr: {stderr}");
    assert!(stdout.contains("decoder gate PASS"), "expected decoder gate PASS: {stdout}");
    assert!(stdout.contains("corpus gate PASS"), "expected corpus gate PASS: {stdout}");
}

#[test]
fn f3_handoff_and_idempotent_parity_flags_wired_end_to_end() {
    let tmp = TempDir::new("f3-handoff");
    let repl_dir = tmp.path().join("repl");
    let src_dir = tmp.path().join("src");
    let base_dir = tmp.path().join("base");
    std::fs::create_dir_all(&repl_dir).expect("mkdir repl");
    std::fs::create_dir_all(&src_dir).expect("mkdir src");
    std::fs::create_dir_all(&base_dir).expect("mkdir base");
    write_complete_baseline_dir(&base_dir);
    let corpus = write_synthetic_corpus(tmp.path());

    let out = run_bin(
        &[
            "check",
            "--parity",
            "--waves",
            "32,64",
            "--gate-dead-latch",
            "--spirv-val-all",
            "--corpus",
            corpus.to_str().unwrap(),
            "--replacement-dir",
            repl_dir.to_str().unwrap(),
            "--shader-src-dir",
            src_dir.to_str().unwrap(),
            "--parity-baseline",
            base_dir.to_str().unwrap(),
            "--jobs",
            "2",
            "--json",
            "-",
        ],
        &[],
    );
    assert_eq!(
        out.status.code(),
        Some(1),
        "idempotent parity flags must run parity check (exit 1, not CLI exit 2)\nstderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8 json stdout");
    let report: ParityReport = serde_json::from_str(&stdout).expect("parse parity JSON");
    assert_eq!(report.schema, PARITY_SCHEMA_VERSION);
    assert_eq!(report.mode, "check");
    assert_eq!(report.compiler, vesuvite_shader::CompilerProvenance::V2);
    assert_eq!(report.gates.len(), 7);

    let g5 = report
        .gates
        .iter()
        .find(|g| g.gate == GateId::G5Budgets)
        .expect("g5_budgets gate present");
    assert_eq!(
        g5.counts.expected, 4,
        "g5_budgets must measure against frozen plan.emitted_modules (4), not empty budgets-v1.tsv (0)"
    );
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.gate == GateId::G5Budgets && i.code == "unbudgeted_emitted_module"),
        "expected G5 unbudgeted_emitted_module from verify_budgets_against_plan: {:?}",
        report.issues
    );
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.gate == GateId::G7Accounting && i.code == "rt_refusal_not_in_ledger"),
        "expected G7 rt_refusal_not_in_ledger from audit_rt_refusal_policy: {:?}",
        report.issues
    );
}

#[test]
#[ignore = "reads local created-shaders.bin outside repo"]
fn real_corpus_metadata_and_interface_replacements_match_parity_v1() {
    let corpus_path = vesuvite_corpus_gate::run::default_corpus();
    if !corpus_path.is_file() {
        return;
    }
    let raw_cfg = std::fs::read_to_string(baselines_dir().join("parity-v1.json")).expect("read");
    let cfg: ParityBaselineConfig = serde_json::from_str(&raw_cfg).expect("parse");
    let bytes = std::fs::read(corpus_path).expect("read corpus");
    let parsed = vesuvite_corpus_gate::run::parse_corpus_strict(&bytes).expect("strict parse");
    let issues = parsed.verify_expectation(&cfg.corpus);
    assert!(issues.is_empty(), "corpus expectation mismatch: {issues:?}");

    let active_hashes: std::collections::BTreeSet<u64> =
        cfg.replacements.pinned_active.iter().map(|p| p.title_be).collect();
    let subset: Vec<_> = parsed
        .records
        .iter()
        .copied()
        .filter(|r| active_hashes.contains(&r.id.title_be))
        .collect();
    assert_eq!(subset.len(), active_hashes.len());
    let run_res = vesuvite_corpus_gate::run::run_parity_corpus(
        &subset,
        &cfg,
        &vesuvite_corpus_gate::run::ParityRunOptions {
            waves: vec![32, 64],
            jobs: 4,
            ..Default::default()
        },
        &vesuvite_corpus_gate::parity::NoopInspector,
    )
    .expect("run subset");
    let rt_set: std::collections::BTreeSet<u64> =
        cfg.replacements.rt_refusal_keys().into_iter().map(|k| k.title_be).collect();
    let mut mismatches = Vec::new();
    for obs in &run_res.observations {
        let is_rt = rt_set.contains(&obs.key.id.title_be);
        if is_rt && !matches!(obs.outcome, vesuvite_corpus_gate::parity::Outcome::Refused(_)) {
            mismatches.push(format!(
                "expected RT refusal for {:016x} w{}, got {:?}",
                obs.key.id.title_be, obs.key.wave, obs.outcome
            ));
        } else if !is_rt && !matches!(obs.outcome, vesuvite_corpus_gate::parity::Outcome::Emitted(_)) {
            mismatches.push(format!(
                "expected clean emission for {:016x} w{}, got {:?}",
                obs.key.id.title_be, obs.key.wave, obs.outcome
            ));
        }
    }
    assert!(mismatches.is_empty(), "replacement refusal mismatches:\n{}", mismatches.join("\n"));
}

#[test]
fn parity_partial_limit_rejects_magic_only_empty_corpus() {
    let dir = TempDir::new("empty-corpus-limit");
    let baselines = dir.path().join("baselines");
    std::fs::create_dir_all(&baselines).expect("mkdir baselines");
    write_complete_baseline_dir(&baselines);
    let empty_corpus = dir.path().join("empty.bin");
    std::fs::write(&empty_corpus, corpus_bytes(&[])).expect("write magic-only corpus");

    let rep_dir = dir.path().join("replace-spv");
    std::fs::create_dir_all(&rep_dir).expect("mkdir replace-spv");
    let out = run_bin(
        &[
            "check",
            "--parity",
            "--limit",
            "1",
            "--corpus",
            empty_corpus.to_str().unwrap(),
            "--parity-baseline",
            baselines.to_str().unwrap(),
            "--replacement-dir",
            rep_dir.to_str().unwrap(),
        ],
        &[],
    );
    assert!(!out.status.success(), "empty corpus with --limit must fail closed");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("corpus selection is empty"),
        "expected empty-selection error in stderr, got: {stderr}"
    );
}
