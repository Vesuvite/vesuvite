use crate::decoder::format_cell_key;
use crate::parity::{
    CellWitness, Counts6, GateId, GateStatus, IsaCensus, Issue, Severity, SubGateReport,
    format_words_le_hex,
};
use vesuvite_shader::gfx10::{Cache, Dpp, Encoding, Fields, Instruction, NULL, Operand, Valu};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

pub const REQUIRED_LLVM_MAJOR: u32 = 23;
pub const DEFAULT_BATCH_SIZE: usize = 1024;

// Explicit table of known ACO/vesuvite-shader vs LLVM 23 GFX1030 mnemonic spelling pairs.
pub const MNEMONIC_ALIASES: &[(&str, &str)] = &[("v_mad_legacy_f32", "v_fma_legacy_f32")];

// Explicit table of wave32/wave64 register aliases recognized by LLVM 23 AMDGPU disassembly.
pub const WAVE_REG_ALIASES: &[(u8, &str, &str)] = &[
    (32, "vcc_lo", "vcc_lo"),
    (32, "vcc", "vcc_lo"),
    (32, "exec_lo", "exec_lo"),
    (32, "exec", "exec_lo"),
    (64, "vcc", "vcc"),
    (64, "exec", "exec"),
];

const BUF_FMT_NAMES: [&str; 78] = [
    "INVALID",
    "8_UNORM",
    "8_SNORM",
    "8_USCALED",
    "8_SSCALED",
    "8_UINT",
    "8_SINT",
    "16_UNORM",
    "16_SNORM",
    "16_USCALED",
    "16_SSCALED",
    "16_UINT",
    "16_SINT",
    "16_FLOAT",
    "8_8_UNORM",
    "8_8_SNORM",
    "8_8_USCALED",
    "8_8_SSCALED",
    "8_8_UINT",
    "8_8_SINT",
    "32_UINT",
    "32_SINT",
    "32_FLOAT",
    "16_16_UNORM",
    "16_16_SNORM",
    "16_16_USCALED",
    "16_16_SSCALED",
    "16_16_UINT",
    "16_16_SINT",
    "16_16_FLOAT",
    "10_11_11_UNORM",
    "10_11_11_SNORM",
    "10_11_11_USCALED",
    "10_11_11_SSCALED",
    "10_11_11_UINT",
    "10_11_11_SINT",
    "10_11_11_FLOAT",
    "11_11_10_UNORM",
    "11_11_10_SNORM",
    "11_11_10_USCALED",
    "11_11_10_SSCALED",
    "11_11_10_UINT",
    "11_11_10_SINT",
    "11_11_10_FLOAT",
    "10_10_10_2_UNORM",
    "10_10_10_2_SNORM",
    "10_10_10_2_USCALED",
    "10_10_10_2_SSCALED",
    "10_10_10_2_UINT",
    "10_10_10_2_SINT",
    "2_10_10_10_UNORM",
    "2_10_10_10_SNORM",
    "2_10_10_10_USCALED",
    "2_10_10_10_SSCALED",
    "2_10_10_10_UINT",
    "2_10_10_10_SINT",
    "8_8_8_8_UNORM",
    "8_8_8_8_SNORM",
    "8_8_8_8_USCALED",
    "8_8_8_8_SSCALED",
    "8_8_8_8_UINT",
    "8_8_8_8_SINT",
    "32_32_UINT",
    "32_32_SINT",
    "32_32_FLOAT",
    "16_16_16_16_UNORM",
    "16_16_16_16_SNORM",
    "16_16_16_16_USCALED",
    "16_16_16_16_SSCALED",
    "16_16_16_16_UINT",
    "16_16_16_16_SINT",
    "16_16_16_16_FLOAT",
    "32_32_32_UINT",
    "32_32_32_SINT",
    "32_32_32_FLOAT",
    "32_32_32_32_UINT",
    "32_32_32_32_SINT",
    "32_32_32_32_FLOAT",
];

pub fn normalize_wave_reg(wave: u8, reg: &str) -> Option<&'static str> {
    WAVE_REG_ALIASES
        .iter()
        .find(|&&(w, from, _)| w == wave && from == reg)
        .map(|&(_, _, to)| to)
}

pub fn parse_llvm_version(output: &str) -> Result<(u32, String), String> {
    for line in output.lines() {
        if let Some(rest) = line.trim().strip_prefix("LLVM version ") {
            let token = rest
                .split_whitespace()
                .next()
                .ok_or_else(|| format!("missing version token in {line:?}"))?;
            let major_str: String = token.chars().take_while(|c| c.is_ascii_digit()).collect();
            if major_str.is_empty() {
                return Err(format!("non-numeric LLVM version {token:?}"));
            }
            let major = major_str
                .parse::<u32>()
                .map_err(|e| format!("bad LLVM major in {token:?}: {e}"))?;
            return Ok((major, token.to_string()));
        }
    }
    Err("could not find 'LLVM version <x.y.z>' line in --version output".to_string())
}

fn tool_version(path: &Path) -> Result<(u32, String), String> {
    let out = Command::new(path)
        .arg("--version")
        .output()
        .map_err(|e| format!("spawn {} --version: {e}", path.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "{} --version exited with {}: {}",
            path.display(),
            out.status,
            stderr.trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_llvm_version(&stdout).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn verify_llvm_preflight(llvm_dir: &Path) -> Result<String, String> {
    let mc_path = llvm_dir.join("llvm-mc");
    let od_path = llvm_dir.join("llvm-objdump");
    let (mc_major, mc_ver) = tool_version(&mc_path)?;
    let (od_major, od_ver) = tool_version(&od_path)?;
    if mc_major != REQUIRED_LLVM_MAJOR {
        return Err(format!(
            "llvm-mc version {mc_ver} has major {mc_major}, required {REQUIRED_LLVM_MAJOR}"
        ));
    }
    if od_major != REQUIRED_LLVM_MAJOR {
        return Err(format!(
            "llvm-objdump version {od_ver} has major {od_major}, required {REQUIRED_LLVM_MAJOR}"
        ));
    }
    if mc_ver != od_ver {
        return Err(format!(
            "LLVM version mismatch between llvm-mc ({mc_ver}) and llvm-objdump ({od_ver})"
        ));
    }
    Ok(mc_ver)
}

pub fn emit_batch_asm(batch: &[&CellWitness]) -> String {
    let mut asm = String::with_capacity(batch.len().saturating_mul(64) + 32);
    asm.push_str(".text\n");
    for (idx, w) in batch.iter().enumerate() {
        let _ = writeln!(asm, ".globl w_{idx:06}");
        let _ = writeln!(asm, "w_{idx:06}:");
        for &word in &w.words {
            let _ = writeln!(asm, ".long 0x{word:08x}");
        }
    }
    asm.push_str(".globl w_end\n");
    asm.push_str("w_end:\n");
    asm
}

fn run_llvm_pipe(llvm_dir: &Path, wave: u8, asm: &str) -> Result<String, String> {
    // Console RDNA2 (Scarlett) keeps GFX10.1 FP32 MAD/MAC instructions alongside GFX10.3 BVH ops.
    let mattr = match wave {
        32 => "+wavefrontsize32,+mad-mac-f32-insts",
        64 => "+wavefrontsize64,+mad-mac-f32-insts",
        other => return Err(format!("invalid console wave width {other}")),
    };
    let mc_path = llvm_dir.join("llvm-mc");
    let od_path = llvm_dir.join("llvm-objdump");

    let mut mc = Command::new(&mc_path)
        .args([
            "-triple=amdgcn-amd-amdhsa",
            "-mcpu=gfx1030",
            &format!("-mattr={mattr}"),
            "-filetype=obj",
            "-o",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn {}: {e}", mc_path.display()))?;

    let mut mc_stdin = mc.stdin.take().ok_or("llvm-mc missing stdin pipe")?;
    let mc_stdout = mc.stdout.take().ok_or("llvm-mc missing stdout pipe")?;
    let mut mc_stderr = mc.stderr.take().ok_or("llvm-mc missing stderr pipe")?;

    let mut od = match Command::new(&od_path)
        .args(["-t", "-d", "--mcpu=gfx1030", &format!("--mattr={mattr}"), "-"])
        .stdin(Stdio::from(mc_stdout))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(e) => {
            drop(mc_stdin);
            let _ = mc.kill();
            let _ = mc.wait();
            return Err(format!("spawn {}: {e}", od_path.display()));
        }
    };

    let mut od_stdout = od.stdout.take().ok_or("llvm-objdump missing stdout pipe")?;
    let mut od_stderr = od.stderr.take().ok_or("llvm-objdump missing stderr pipe")?;

    let (write_res, mc_err_res, od_err_res, od_out_res) = std::thread::scope(|scope| {
        let writer = std::thread::Builder::new().spawn_scoped(scope, move || {
            let res = mc_stdin.write_all(asm.as_bytes()).and_then(|()| mc_stdin.flush());
            drop(mc_stdin);
            res
        });
        let mc_err_reader = std::thread::Builder::new().spawn_scoped(scope, move || {
            let mut buf = String::new();
            mc_stderr.read_to_string(&mut buf).map(|_| buf)
        });
        let od_err_reader = std::thread::Builder::new().spawn_scoped(scope, move || {
            let mut buf = String::new();
            od_stderr.read_to_string(&mut buf).map(|_| buf)
        });
        let mut od_out = String::new();
        let od_out_res = od_stdout.read_to_string(&mut od_out).map(|_| od_out);
        let write_res = match writer {
            Ok(h) => h.join().unwrap_or_else(|_| Err(std::io::Error::other("writer panicked"))),
            Err(e) => Err(e),
        };
        let mc_err_res = match mc_err_reader {
            Ok(h) => h.join().unwrap_or_else(|_| Err(std::io::Error::other("mc stderr panicked"))),
            Err(e) => Err(e),
        };
        let od_err_res = match od_err_reader {
            Ok(h) => h.join().unwrap_or_else(|_| Err(std::io::Error::other("od stderr panicked"))),
            Err(e) => Err(e),
        };
        (write_res, mc_err_res, od_err_res, od_out_res)
    });

    let mc_status = mc.wait().map_err(|e| format!("wait llvm-mc: {e}"))?;
    let od_status = od.wait().map_err(|e| format!("wait llvm-objdump: {e}"))?;
    finalize_pipe_results(mc_status, od_status, write_res, mc_err_res, od_err_res, od_out_res)
}

fn finalize_pipe_results(
    mc_status: std::process::ExitStatus,
    od_status: std::process::ExitStatus,
    write_res: std::io::Result<()>,
    mc_err_res: std::io::Result<String>,
    od_err_res: std::io::Result<String>,
    od_out_res: std::io::Result<String>,
) -> Result<String, String> {
    if !mc_status.success() {
        let detail = match mc_err_res {
            Ok(s) => s.trim().to_string(),
            Err(e) => format!("<read llvm-mc stderr failed: {e}>"),
        };
        return Err(format!("llvm-mc exited with {mc_status}: {detail}"));
    }
    if !od_status.success() {
        let detail = match od_err_res {
            Ok(s) => s.trim().to_string(),
            Err(e) => format!("<read llvm-objdump stderr failed: {e}>"),
        };
        return Err(format!("llvm-objdump exited with {od_status}: {detail}"));
    }
    let _mc_err = mc_err_res.map_err(|e| format!("read llvm-mc stderr: {e}"))?;
    let _od_err = od_err_res.map_err(|e| format!("read llvm-objdump stderr: {e}"))?;
    write_res.map_err(|e| format!("write llvm-mc stdin: {e}"))?;
    od_out_res.map_err(|e| format!("read llvm-objdump stdout: {e}"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedInst {
    addr: u64,
    asm: String,
    words: Vec<u32>,
}

#[derive(Debug, Clone, Default)]
pub struct BatchCheckResult {
    pub compared: u64,
    pub faulted: u64,
    pub issues: Vec<Issue>,
}

fn llvm_issue(witness: Option<&CellWitness>, code: &str, message: String) -> Issue {
    match witness {
        Some(w) => Issue {
            gate: GateId::G3Decoder,
            sub_gate: Some("g3_llvm_witnesses".to_string()),
            code: code.to_string(),
            severity: Severity::Error,
            key: Some(format_cell_key(&w.key)),
            title_be: Some(w.title_be),
            digest_le: Some(w.digest_le),
            wave: Some(u32::from(w.key.wave)),
            stage: None,
            message,
        },
        None => Issue {
            gate: GateId::G3Decoder,
            sub_gate: Some("g3_llvm_witnesses".to_string()),
            code: code.to_string(),
            severity: Severity::Error,
            key: None,
            title_be: None,
            digest_le: None,
            wave: None,
            stage: None,
            message,
        },
    }
}

fn parse_label_header(line: &str) -> Option<(u64, &str)> {
    let trimmed = line.trim();
    let rest = trimmed.strip_suffix(">:")?;
    let (addr_hex, sym) = rest.split_once(" <")?;
    if addr_hex.is_empty() || !addr_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let addr = u64::from_str_radix(addr_hex, 16).ok()?;
    Some((addr, sym))
}

fn parse_disasm_inst_line(line: &str) -> Result<ParsedInst, String> {
    let (left, right) = line
        .split_once("//")
        .ok_or_else(|| format!("disassembly line missing '//' word echo: {line:?}"))?;
    let asm = left.trim();
    if asm.is_empty() {
        return Err(format!("empty assembly text on line: {line:?}"));
    }
    let (addr_part, words_part) = right
        .trim()
        .split_once(':')
        .ok_or_else(|| format!("disassembly comment missing '<addr>:': {line:?}"))?;
    let addr_hex = addr_part.trim();
    if addr_hex.is_empty() || !addr_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid hex address {addr_hex:?} on line: {line:?}"));
    }
    let addr = u64::from_str_radix(addr_hex, 16)
        .map_err(|e| format!("bad hex address {addr_hex:?}: {e}"))?;
    let mut words = Vec::new();
    let mut seen_branch_target = false;
    for tok in words_part.split_whitespace() {
        if tok.starts_with('<') && tok.ends_with('>') {
            seen_branch_target = true;
            continue;
        }
        if seen_branch_target {
            return Err(format!("unexpected trailing token {tok:?} after branch target: {line:?}"));
        }
        if tok.len() != 8 || !tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid raw word echo token {tok:?} on line: {line:?}"));
        }
        let w = u32::from_str_radix(tok, 16)
            .map_err(|e| format!("bad word hex {tok:?}: {e}"))?;
        words.push(w);
    }
    if words.is_empty() {
        return Err(format!("no raw words echoed on line: {line:?}"));
    }
    Ok(ParsedInst { addr, asm: asm.to_string(), words })
}

fn parse_symbol_line(line: &str) -> Result<Option<(String, u64)>, String> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(".amdgcn_target") {
        return Ok(None);
    }
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if parts.len() < 4 {
        return Err(format!("malformed symbol table line: {line:?}"));
    }
    let addr_hex = parts[0];
    if !addr_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid symbol address in line: {line:?}"));
    }
    let addr = u64::from_str_radix(addr_hex, 16)
        .map_err(|e| format!("bad symbol address {addr_hex:?}: {e}"))?;
    let name = parts[parts.len() - 1];
    if parts.iter().any(|&p| p == ".text") {
        return Ok(Some((name.to_string(), addr)));
    }
    Ok(None)
}

pub fn verify_objdump_batch(output: &str, batch: &[&CellWitness], wave: u8) -> BatchCheckResult {
    let mut result = BatchCheckResult::default();
    if batch.is_empty() {
        return result;
    }

    let mut in_symtab = false;
    let mut in_disasm = false;
    let mut saw_symtab = false;
    let mut saw_disasm = false;
    let mut symbols: BTreeMap<String, u64> = BTreeMap::new();
    let mut seen_labels: BTreeSet<String> = BTreeSet::new();
    let mut parsed_insts: Vec<ParsedInst> = Vec::new();
    let mut parse_errors: Vec<(String, String)> = Vec::new();

    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed == "SYMBOL TABLE:" {
            saw_symtab = true;
            in_symtab = true;
            in_disasm = false;
            continue;
        }
        if trimmed == "Disassembly of section .text:" {
            saw_disasm = true;
            in_symtab = false;
            in_disasm = true;
            continue;
        }
        if trimmed.starts_with("Disassembly of section ") {
            in_symtab = false;
            in_disasm = false;
            continue;
        }
        if in_symtab {
            match parse_symbol_line(line) {
                Ok(Some((name, addr))) => {
                    if symbols.insert(name.clone(), addr).is_some() {
                        parse_errors.push((
                            "llvm_duplicate_symbol".to_string(),
                            format!("duplicate symbol {name:?} in SYMBOL TABLE"),
                        ));
                    }
                }
                Ok(None) => {}
                Err(e) => parse_errors.push(("llvm_symtab_parse_error".to_string(), e)),
            }
            continue;
        }
        if in_disasm {
            if trimmed.is_empty() {
                continue;
            }
            if let Some((addr, sym)) = parse_label_header(line) {
                if !seen_labels.insert(sym.to_string()) {
                    parse_errors.push((
                        "llvm_duplicate_label".to_string(),
                        format!("duplicate disassembly label <{sym}> at 0x{addr:x}"),
                    ));
                }
                match symbols.get(sym) {
                    Some(&sym_addr) if sym_addr == addr => {}
                    Some(&sym_addr) => parse_errors.push((
                        "llvm_label_offset_mismatch".to_string(),
                        format!(
                            "label <{sym}> disassembly addr 0x{addr:x} != symbol table 0x{sym_addr:x}"
                        ),
                    )),
                    None => parse_errors.push((
                        "llvm_unexpected_label".to_string(),
                        format!("disassembly label <{sym}> missing from symbol table"),
                    )),
                }
                continue;
            }
            match parse_disasm_inst_line(line) {
                Ok(inst) => parsed_insts.push(inst),
                Err(e) => parse_errors.push(("llvm_disasm_parse_error".to_string(), e)),
            }
        }
    }

    if !saw_symtab {
        parse_errors.push((
            "llvm_missing_symtab".to_string(),
            "llvm-objdump output missing 'SYMBOL TABLE:' section".to_string(),
        ));
    }
    if !saw_disasm {
        parse_errors.push((
            "llvm_missing_disasm".to_string(),
            "llvm-objdump output missing 'Disassembly of section .text:'".to_string(),
        ));
    }

    let mut expected_syms: BTreeSet<String> = BTreeSet::new();
    for idx in 0..batch.len() {
        expected_syms.insert(format!("w_{idx:06}"));
    }
    expected_syms.insert("w_end".to_string());
    for sym in symbols.keys() {
        if !expected_syms.contains(sym) {
            parse_errors.push((
                "llvm_extra_symbol".to_string(),
                format!("unexpected .text symbol {sym:?} in llvm-objdump output"),
            ));
        }
    }

    for idx in 0..batch.len() {
        let label = format!("w_{idx:06}");
        if symbols.contains_key(&label) && !seen_labels.contains(&label) {
            parse_errors.push((
                "llvm_missing_label".to_string(),
                format!("disassembly missing label header <{label}>"),
            ));
        }
    }

    if !parse_errors.is_empty() {
        for (code, msg) in parse_errors {
            result.issues.push(llvm_issue(None, &code, msg));
        }
        result.faulted = batch.len() as u64;
        return result;
    }

    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(batch.len());
    let mut expected_off = 0u64;
    let mut span_failed = false;
    for (idx, w) in batch.iter().enumerate() {
        let name = format!("w_{idx:06}");
        let next_name = if idx + 1 < batch.len() {
            format!("w_{:06}", idx + 1)
        } else {
            "w_end".to_string()
        };
        let Some(&start) = symbols.get(&name) else {
            result.issues.push(llvm_issue(
                Some(w),
                "llvm_missing_symbol",
                format!("symbol {name} missing from SYMBOL TABLE"),
            ));
            span_failed = true;
            continue;
        };
        let Some(&end) = symbols.get(&next_name) else {
            result.issues.push(llvm_issue(
                Some(w),
                "llvm_missing_symbol",
                format!("bounding symbol {next_name} missing from SYMBOL TABLE"),
            ));
            span_failed = true;
            continue;
        };
        let expected_len = (w.words.len() as u64) * 4;
        if start != expected_off || end < start || (end - start) != expected_len {
            result.issues.push(llvm_issue(
                Some(w),
                "llvm_span_mismatch",
                format!(
                    "symbol {name} span [0x{start:x}, 0x{end:x}) != expected [0x{expected_off:x}, 0x{:x})",
                    expected_off + expected_len
                ),
            ));
            span_failed = true;
        }
        spans.push((start, end));
        expected_off += expected_len;
    }
    if span_failed {
        result.faulted = batch.len() as u64;
        return result;
    }

    let mut per_witness: Vec<Vec<&ParsedInst>> = vec![Vec::new(); batch.len()];
    for pi in &parsed_insts {
        let slot = spans.binary_search_by(|&(start, end)| {
            if pi.addr < start {
                std::cmp::Ordering::Greater
            } else if pi.addr >= end {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        });
        match slot {
            Ok(idx) => per_witness[idx].push(pi),
            Err(_) => {
                result.issues.push(llvm_issue(
                    None,
                    "llvm_extra_instruction",
                    format!(
                        "disassembled instruction at 0x{:x} ({:?}) outside all witness spans",
                        pi.addr, pi.asm
                    ),
                ));
            }
        }
    }

    let wave64 = wave == 64;
    for (idx, w) in batch.iter().enumerate() {
        let (start, end) = spans[idx];
        let bucket = &per_witness[idx];
        if bucket.is_empty() {
            result.faulted += 1;
            result.issues.push(llvm_issue(
                Some(w),
                "llvm_missing_instruction",
                format!("no instruction disassembled in span [0x{start:x}, 0x{end:x})"),
            ));
            continue;
        }
        if bucket.len() > 1 {
            result.faulted += 1;
            let texts: Vec<&str> = bucket.iter().map(|i| i.asm.as_str()).collect();
            result.issues.push(llvm_issue(
                Some(w),
                "llvm_split_instruction",
                format!(
                    "expected 1 instruction in [0x{start:x}, 0x{end:x}), got {}: {texts:?}",
                    bucket.len()
                ),
            ));
            continue;
        }
        let pi = bucket[0];
        if pi.addr != start {
            result.faulted += 1;
            result.issues.push(llvm_issue(
                Some(w),
                "llvm_offset_mismatch",
                format!("instruction addr 0x{:x} != symbol start 0x{start:x}", pi.addr),
            ));
            continue;
        }
        if pi.words != w.words {
            result.faulted += 1;
            result.issues.push(llvm_issue(
                Some(w),
                "llvm_word_echo_mismatch",
                format!(
                    "echoed words [{}] != witness words [{}]",
                    format_words_le_hex(&pi.words),
                    format_words_le_hex(&w.words)
                ),
            ));
            continue;
        }
        if pi.asm.starts_with(".long") {
            result.faulted += 1;
            result.issues.push(llvm_issue(
                Some(w),
                "llvm_unrecognized_long",
                format!(
                    "LLVM failed to decode words [{}]: {}",
                    format_words_le_hex(&w.words),
                    pi.asm
                ),
            ));
            continue;
        }
        if pi.asm.contains("<unknown>") || pi.asm.contains("invalid") {
            result.faulted += 1;
            result.issues.push(llvm_issue(
                Some(w),
                "llvm_unknown_disasm",
                format!("LLVM emitted unknown/invalid disassembly: {}", pi.asm),
            ));
            continue;
        }
        result.compared += 1;
        if let Err((code, msg)) = compare_witness_against_llvm(w, &pi.asm, wave64) {
            result.issues.push(llvm_issue(Some(w), code, msg));
        }
    }
    result
}

fn split_mnemonic_and_rest(asm: &str) -> (&str, &str) {
    let trimmed = asm.trim();
    match trimmed.find(char::is_whitespace) {
        Some(pos) => (&trimmed[..pos], trimmed[pos..].trim()),
        None => (trimmed, ""),
    }
}

pub fn canonicalize_llvm_mnemonic(
    vesuvite_name: &str,
    encoding: Encoding,
    fields: &Fields,
    llvm_mnemonic: &str,
) -> Result<(), String> {
    let llvm_base = match encoding {
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc => {
            if let Fields::Valu(v) = fields {
                if v.sdwa.is_some() {
                    llvm_mnemonic
                        .strip_suffix("_sdwa")
                        .ok_or_else(|| format!("expected _sdwa suffix on {llvm_mnemonic:?}"))?
                } else if matches!(v.dpp, Some(Dpp::Row { .. })) {
                    llvm_mnemonic
                        .strip_suffix("_dpp")
                        .or_else(|| llvm_mnemonic.strip_suffix("_dpp16"))
                        .ok_or_else(|| format!("expected _dpp suffix on {llvm_mnemonic:?}"))?
                } else if matches!(v.dpp, Some(Dpp::Lanes { .. })) {
                    llvm_mnemonic
                        .strip_suffix("_dpp")
                        .or_else(|| llvm_mnemonic.strip_suffix("_dpp8"))
                        .ok_or_else(|| format!("expected _dpp/_dpp8 suffix on {llvm_mnemonic:?}"))?
                } else {
                    llvm_mnemonic.strip_suffix("_e32").unwrap_or(llvm_mnemonic)
                }
            } else {
                llvm_mnemonic
            }
        }
        Encoding::Vintrp => llvm_mnemonic.strip_suffix("_e32").unwrap_or(llvm_mnemonic),
        Encoding::Vop3 => llvm_mnemonic.strip_suffix("_e64").unwrap_or(llvm_mnemonic),
        _ => llvm_mnemonic,
    };
    if llvm_base == vesuvite_name {
        return Ok(());
    }
    if MNEMONIC_ALIASES
        .iter()
        .any(|&(vesuvite_a, llvm_a)| vesuvite_a == vesuvite_name && llvm_a == llvm_base)
    {
        return Ok(());
    }
    Err(format!(
        "mnemonic mismatch for {:?}: vesuvite={vesuvite_name:?}, llvm={llvm_mnemonic:?} (base={llvm_base:?})",
        encoding
    ))
}

fn split_top_level_whitespace(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut bracket = 0usize;
    let mut paren = 0usize;
    let mut start: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'[' => {
                if start.is_none() {
                    start = Some(i);
                }
                bracket += 1;
            }
            b']' => bracket = bracket.saturating_sub(1),
            b'(' => {
                if start.is_none() {
                    start = Some(i);
                }
                paren += 1;
            }
            b')' => paren = paren.saturating_sub(1),
            b' ' | b'\t' if bracket == 0 && paren == 0 => {
                if let Some(st) = start.take() {
                    out.push(&s[st..i]);
                }
            }
            _ => {
                if start.is_none() {
                    start = Some(i);
                }
            }
        }
    }
    if let Some(st) = start {
        out.push(&s[st..]);
    }
    out
}

fn split_operands_and_modifiers(rest: &str) -> (Vec<String>, Vec<String>) {
    let mut operands = Vec::new();
    let bytes = rest.as_bytes();
    let mut bracket = 0usize;
    let mut paren = 0usize;
    let mut seg_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b',' if bracket == 0 && paren == 0 => {
                operands.push(rest[seg_start..i].trim().to_string());
                seg_start = i + 1;
            }
            _ => {}
        }
    }
    let tail = rest[seg_start..].trim();
    if tail.is_empty() {
        return (operands, Vec::new());
    }
    let tail_tokens = split_top_level_whitespace(tail);
    if tail_tokens.is_empty() {
        return (operands, Vec::new());
    }
    operands.push(tail_tokens[0].to_string());
    let modifiers = tail_tokens[1..].iter().map(|s| (*s).to_string()).collect();
    (operands, modifiers)
}

pub fn parse_asm_u64(s: &str) -> Option<u64> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u64::from_str_radix(hex, 16).ok()
    } else {
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        s.parse::<u64>().ok()
    }
}

pub fn parse_asm_i64(s: &str) -> Option<i64> {
    if let Some(neg) = s.strip_prefix('-') {
        let mag = parse_asm_u64(neg)?;
        if mag == (i64::MAX as u64) + 1 {
            Some(i64::MIN)
        } else {
            i64::try_from(mag).ok().map(|v| -v)
        }
    } else {
        parse_asm_u64(s).and_then(|v| i64::try_from(v).ok())
    }
}

fn check_wave_reg_operand(
    wave: u8,
    expected: Operand,
    got_raw: &str,
) -> Result<(), (&'static str, String)> {
    let Operand::Scalar { code, dwords } = expected else {
        return Ok(());
    };
    if code != 106 && code != 126 {
        return Ok(());
    }
    let stripped = got_raw
        .trim()
        .trim_start_matches('-')
        .trim_matches('|')
        .strip_prefix("sext(")
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or_else(|| got_raw.trim().trim_start_matches('-').trim_matches('|'));
    let expect_name = match (code, dwords) {
        (106, 1) => "vcc_lo",
        (106, 2) => "vcc",
        (126, 1) => "exec_lo",
        (126, 2) => "exec",
        _ => return Ok(()),
    };
    if stripped == expect_name {
        return Ok(());
    }
    if dwords == 1
        && wave == 32
        && normalize_wave_reg(wave, stripped) == Some(expect_name)
    {
        return Ok(());
    }
    Err((
        "llvm_wave_reg_mismatch",
        format!("wave{wave} register mismatch: vesuvite={expect_name:?} llvm={got_raw:?}"),
    ))
}

fn parse_bit_list(s: &str) -> Option<u8> {
    let inner = s.strip_prefix('[')?.strip_suffix(']')?;
    if inner.is_empty() {
        return None;
    }
    let mut mask = 0u8;
    for (i, tok) in inner.split(',').enumerate() {
        let t = tok.trim();
        if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let bit = t.parse::<u8>().ok()?;
        if bit > 1 || i >= 4 {
            return None;
        }
        if bit == 1 {
            mask |= 1 << i;
        }
    }
    Some(mask)
}

fn modifier_key(tok: &str) -> &str {
    match tok.find(':') {
        Some(pos) => &tok[..pos],
        None => tok,
    }
}

fn validate_mods(
    mods: &[String],
    allowed: impl Fn(&str) -> bool,
) -> Result<(), (&'static str, String)> {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for m in mods {
        if !allowed(m.as_str()) {
            return Err((
                "llvm_unsupported_modifier",
                format!("unrecognized LLVM modifier token {m:?} in {mods:?}"),
            ));
        }
        let key = modifier_key(m.as_str());
        if !seen.insert(key) {
            return Err((
                "llvm_duplicate_modifier",
                format!("duplicate LLVM modifier {key:?} in {mods:?}"),
            ));
        }
    }
    Ok(())
}

fn has_flag_unique(mods: &[String], want: &str) -> Result<bool, (&'static str, String)> {
    let count = mods.iter().filter(|m| m.as_str() == want).count();
    match count {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err((
            "llvm_duplicate_modifier",
            format!("duplicate LLVM modifier {want:?} ({count} occurrences) in {mods:?}"),
        )),
    }
}

fn mod_value_unique<'a>(
    mods: &'a [String],
    prefix: &str,
) -> Result<Option<&'a str>, (&'static str, String)> {
    let mut found: Option<&'a str> = None;
    for m in mods {
        if let Some(val) = m.strip_prefix(prefix) {
            if found.replace(val).is_some() {
                return Err((
                    "llvm_duplicate_modifier",
                    format!("duplicate LLVM modifier {prefix:?} in {mods:?}"),
                ));
            }
        }
    }
    Ok(found)
}

fn parse_u8_range(raw: &str, max: u8, label: &str) -> Result<u8, (&'static str, String)> {
    let parsed = parse_asm_u64(raw).ok_or_else(|| {
        ("llvm_modifier_mismatch", format!("malformed integer for {label}{raw:?}"))
    })?;
    let val = u8::try_from(parsed).map_err(|_| {
        ("llvm_modifier_mismatch", format!("overflowing integer for {label}{raw:?}"))
    })?;
    if val > max {
        return Err((
            "llvm_modifier_mismatch",
            format!("out-of-range integer for {label}{raw:?} (max {max})"),
        ));
    }
    Ok(val)
}

fn parse_u16_range(raw: &str, max: u16, label: &str) -> Result<u16, (&'static str, String)> {
    let parsed = parse_asm_u64(raw).ok_or_else(|| {
        ("llvm_modifier_mismatch", format!("malformed integer for {label}{raw:?}"))
    })?;
    let val = u16::try_from(parsed).map_err(|_| {
        ("llvm_modifier_mismatch", format!("overflowing integer for {label}{raw:?}"))
    })?;
    if val > max {
        return Err((
            "llvm_modifier_mismatch",
            format!("out-of-range integer for {label}{raw:?} (max {max})"),
        ));
    }
    Ok(val)
}

fn parse_i16_range(
    raw: &str,
    min: i16,
    max: i16,
    label: &str,
) -> Result<i16, (&'static str, String)> {
    let parsed = parse_asm_i64(raw).ok_or_else(|| {
        ("llvm_modifier_mismatch", format!("malformed signed integer for {label}{raw:?}"))
    })?;
    let val = i16::try_from(parsed).map_err(|_| {
        ("llvm_modifier_mismatch", format!("overflowing signed integer for {label}{raw:?}"))
    })?;
    if val < min || val > max {
        return Err((
            "llvm_modifier_mismatch",
            format!("out-of-range signed integer for {label}{raw:?} (range {min}..={max})"),
        ));
    }
    Ok(val)
}

fn parse_i32_range(
    raw: &str,
    min: i32,
    max: i32,
    label: &str,
) -> Result<i32, (&'static str, String)> {
    let parsed = parse_asm_i64(raw).ok_or_else(|| {
        ("llvm_modifier_mismatch", format!("malformed signed integer for {label}{raw:?}"))
    })?;
    let val = i32::try_from(parsed).map_err(|_| {
        ("llvm_modifier_mismatch", format!("overflowing signed integer for {label}{raw:?}"))
    })?;
    if val < min || val > max {
        return Err((
            "llvm_modifier_mismatch",
            format!("out-of-range signed integer for {label}{raw:?} (range {min}..={max})"),
        ));
    }
    Ok(val)
}

fn parse_mod_u8_range(
    mods: &[String],
    prefix: &str,
    max: u8,
    default: u8,
) -> Result<u8, (&'static str, String)> {
    match mod_value_unique(mods, prefix)? {
        None => Ok(default),
        Some(raw) => parse_u8_range(raw, max, prefix),
    }
}

fn parse_mod_u16_range(
    mods: &[String],
    prefix: &str,
    max: u16,
    default: u16,
) -> Result<u16, (&'static str, String)> {
    match mod_value_unique(mods, prefix)? {
        None => Ok(default),
        Some(raw) => parse_u16_range(raw, max, prefix),
    }
}

fn parse_mod_bit_flag(
    mods: &[String],
    prefix: &str,
    default: bool,
) -> Result<bool, (&'static str, String)> {
    match mod_value_unique(mods, prefix)? {
        None => Ok(default),
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(raw) => Err((
            "llvm_modifier_mismatch",
            format!("invalid boolean modifier {prefix}{raw:?} (expected 0 or 1)"),
        )),
    }
}

fn parse_ds_swizzle(raw: &str) -> Result<u16, (&'static str, String)> {
    let Some(inner) = raw.strip_prefix("swizzle(").and_then(|s| s.strip_suffix(')')) else {
        return Err(("llvm_modifier_mismatch", format!("malformed ds_swizzle offset {raw:?}")));
    };
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    match parts.as_slice() {
        ["QUAD_PERM", l0, l1, l2, l3] => {
            let p0 = u16::from(parse_u8_range(l0, 3, "QUAD_PERM:")?);
            let p1 = u16::from(parse_u8_range(l1, 3, "QUAD_PERM:")?);
            let p2 = u16::from(parse_u8_range(l2, 3, "QUAD_PERM:")?);
            let p3 = u16::from(parse_u8_range(l3, 3, "QUAD_PERM:")?);
            Ok(0x8000 | p0 | (p1 << 2) | (p2 << 4) | (p3 << 6))
        }
        ["SWAP", n_str] => {
            let n = parse_u16_range(n_str, 16, "SWAP:")?;
            if !matches!(n, 1 | 2 | 4 | 8 | 16) {
                return Err(("llvm_modifier_mismatch", format!("invalid swizzle SWAP size {n}")));
            }
            Ok((n << 10) | 0x1f)
        }
        ["REVERSE", g_str] => {
            let g = parse_u16_range(g_str, 32, "REVERSE:")?;
            if !matches!(g, 2 | 4 | 8 | 16 | 32) {
                return Err(("llvm_modifier_mismatch", format!("invalid swizzle REVERSE size {g}")));
            }
            Ok(((g - 1) << 10) | 0x1f)
        }
        ["BROADCAST", g_str, l_str] => {
            let g = parse_u16_range(g_str, 32, "BROADCAST:")?;
            if !matches!(g, 2 | 4 | 8 | 16 | 32) {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("invalid swizzle BROADCAST size {g}"),
                ));
            }
            let l = parse_u16_range(l_str, g - 1, "BROADCAST:")?;
            let and_mask = (!(g - 1)) & 0x1f;
            Ok((l << 5) | and_mask)
        }
        ["BITMASK_PERM", pat_raw] => {
            let Some(pat) = pat_raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("malformed BITMASK_PERM pattern {pat_raw:?}"),
                ));
            };
            if pat.len() != 5 {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("BITMASK_PERM pattern must be 5 chars, got {pat:?}"),
                ));
            }
            let mut and_mask = 0u16;
            let mut or_mask = 0u16;
            let mut xor_mask = 0u16;
            for (idx, b) in pat.bytes().enumerate() {
                let bit = 1u16 << (4 - idx);
                match b {
                    b'0' => {}
                    b'1' => or_mask |= bit,
                    b'p' => and_mask |= bit,
                    b'i' => {
                        and_mask |= bit;
                        xor_mask |= bit;
                    }
                    _ => {
                        return Err((
                            "llvm_modifier_mismatch",
                            format!("invalid BITMASK_PERM char in {pat:?}"),
                        ));
                    }
                }
            }
            Ok(and_mask | (or_mask << 5) | (xor_mask << 10))
        }
        _ => Err(("llvm_modifier_mismatch", format!("unrecognized ds_swizzle offset {raw:?}"))),
    }
}

fn check_cache(
    mods: &[String],
    cache: Cache,
    allow_slc: bool,
) -> Result<(), (&'static str, String)> {
    let glc = has_flag_unique(mods, "glc")?;
    if glc != cache.glc {
        return Err(("llvm_modifier_mismatch", format!("glc mismatch: vesuvite={} llvm={glc}", cache.glc)));
    }
    let slc = has_flag_unique(mods, "slc")?;
    if allow_slc && slc != cache.slc {
        return Err(("llvm_modifier_mismatch", format!("slc mismatch: vesuvite={} llvm={slc}", cache.slc)));
    }
    if !allow_slc && slc {
        return Err(("llvm_modifier_mismatch", "unexpected slc modifier in LLVM output".to_string()));
    }
    let dlc = has_flag_unique(mods, "dlc")?;
    if dlc != cache.dlc {
        return Err(("llvm_modifier_mismatch", format!("dlc mismatch: vesuvite={} llvm={dlc}", cache.dlc)));
    }
    Ok(())
}

fn parse_sdwa_sel(s: &str) -> Option<u8> {
    match s {
        "BYTE_0" => Some(0),
        "BYTE_1" => Some(1),
        "BYTE_2" => Some(2),
        "BYTE_3" => Some(3),
        "WORD_0" => Some(4),
        "WORD_1" => Some(5),
        "DWORD" => Some(6),
        _ => None,
    }
}

fn parse_sdwa_unused(s: &str) -> Option<u8> {
    match s {
        "UNUSED_PAD" => Some(0),
        "UNUSED_SEXT" => Some(1),
        "UNUSED_PRESERVE" => Some(2),
        _ => None,
    }
}

fn is_dpp16_ctrl_mod(tok: &str) -> bool {
    matches!(tok, "row_mirror" | "row_half_mirror")
        || tok.starts_with("quad_perm:")
        || tok.starts_with("row_shl:")
        || tok.starts_with("row_shr:")
        || tok.starts_with("row_ror:")
        || tok.starts_with("row_share:")
        || tok.starts_with("row_xmask:")
}

fn check_valu_modifiers(
    name: &str,
    encoding: Encoding,
    wave: u8,
    v: &Valu,
    operands: &[String],
    mods: &[String],
) -> Result<(), (&'static str, String)> {
    let mix = encoding == Encoding::Vop3p && name.starts_with("v_fma_mix");
    let is_permlane = encoding != Encoding::Vop3p && name.starts_with("v_permlane");
    validate_mods(mods, |tok| {
        if matches!(tok, "clamp" | "mul:2" | "mul:4" | "div:2" | "high") {
            return true;
        }
        if v.sdwa.is_some()
            && (tok.starts_with("src0_sel:")
                || (v.src.len() >= 2 && tok.starts_with("src1_sel:"))
                || (encoding != Encoding::Vopc
                    && (tok.starts_with("dst_sel:") || tok.starts_with("dst_unused:"))))
        {
            return true;
        }
        match v.dpp {
            Some(Dpp::Row { .. })
                if is_dpp16_ctrl_mod(tok)
                    || tok.starts_with("row_mask:")
                    || tok.starts_with("bank_mask:")
                    || tok.starts_with("bound_ctrl:")
                    || tok.starts_with("fi:") =>
            {
                return true;
            }
            Some(Dpp::Lanes { .. }) if tok.starts_with("dpp8:") || tok.starts_with("fi:") => {
                return true;
            }
            _ => {}
        }
        if encoding == Encoding::Vop3p {
            return tok.starts_with("op_sel:")
                || tok.starts_with("op_sel_hi:")
                || (!mix && (tok.starts_with("neg_lo:") || tok.starts_with("neg_hi:")));
        }
        if is_permlane {
            return tok.starts_with("op_sel:")
                || tok.starts_with("fi:")
                || tok.starts_with("bound_ctrl:");
        }
        encoding == Encoding::Vop3 && tok.starts_with("op_sel:")
    })?;

    let llvm_clamp = has_flag_unique(mods, "clamp")?;
    if llvm_clamp != v.clamp {
        return Err((
            "llvm_modifier_mismatch",
            format!("clamp mismatch: vesuvite={} llvm={llvm_clamp}", v.clamp),
        ));
    }
    let mul2 = has_flag_unique(mods, "mul:2")?;
    let mul4 = has_flag_unique(mods, "mul:4")?;
    let div2 = has_flag_unique(mods, "div:2")?;
    let omod_count = usize::from(mul2) + usize::from(mul4) + usize::from(div2);
    if omod_count > 1 {
        return Err((
            "llvm_duplicate_modifier",
            format!("conflicting omod modifiers in {mods:?}"),
        ));
    }
    let llvm_omod = if mul2 {
        1
    } else if mul4 {
        2
    } else if div2 {
        3
    } else {
        0
    };
    if llvm_omod != v.omod {
        return Err((
            "llvm_modifier_mismatch",
            format!("omod mismatch: vesuvite={} llvm={llvm_omod}", v.omod),
        ));
    }
    let attr_high = matches!(v.src.first(), Some(Operand::Attr { high: true, .. }));
    let llvm_high = has_flag_unique(mods, "high")?;
    if attr_high != llvm_high {
        return Err((
            "llvm_modifier_mismatch",
            format!("high modifier mismatch: vesuvite={attr_high} llvm={llvm_high}"),
        ));
    }

    let has_explicit_dst = v.dst.is_some() && !name.starts_with("v_cmpx_");
    let dst_count = usize::from(has_explicit_dst) + usize::from(v.carry.is_some());
    let src_ops = operands.get(dst_count..).unwrap_or(&[]);
    if has_explicit_dst
        && let (Some(dst), Some(got)) = (v.dst, operands.first())
    {
        check_wave_reg_operand(wave, dst, got)?;
    }
    if let (Some(carry), Some(got)) = (v.carry, operands.get(usize::from(has_explicit_dst))) {
        check_wave_reg_operand(wave, carry, got)?;
    }
    if !name.starts_with("v_interp_") {
        for (src, got) in v.src.iter().zip(src_ops.iter()) {
            check_wave_reg_operand(wave, *src, got)?;
        }
    }

    if let Some(sdwa) = v.sdwa {
        let is_cmp = encoding == Encoding::Vopc;
        if !is_cmp {
            let llvm_dst_sel = match mod_value_unique(mods, "dst_sel:")? {
                None => 6,
                Some(s) => parse_sdwa_sel(s)
                    .ok_or_else(|| ("llvm_unsupported_modifier", format!("unknown dst_sel:{s}")))?,
            };
            if llvm_dst_sel != sdwa.dst_sel {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("sdwa dst_sel mismatch: vesuvite={} llvm={llvm_dst_sel}", sdwa.dst_sel),
                ));
            }
            let llvm_dst_unused = match mod_value_unique(mods, "dst_unused:")? {
                None => 0,
                Some(s) => parse_sdwa_unused(s).ok_or_else(|| {
                    ("llvm_unsupported_modifier", format!("unknown dst_unused:{s}"))
                })?,
            };
            if llvm_dst_unused != sdwa.dst_unused {
                return Err((
                    "llvm_modifier_mismatch",
                    format!(
                        "sdwa dst_unused mismatch: vesuvite={} llvm={llvm_dst_unused}",
                        sdwa.dst_unused
                    ),
                ));
            }
        }
        let llvm_s0 = match mod_value_unique(mods, "src0_sel:")? {
            None => 6,
            Some(s) => parse_sdwa_sel(s)
                .ok_or_else(|| ("llvm_unsupported_modifier", format!("unknown src0_sel:{s}")))?,
        };
        if llvm_s0 != sdwa.src_sel[0] {
            return Err((
                "llvm_modifier_mismatch",
                format!("sdwa src0_sel mismatch: vesuvite={} llvm={llvm_s0}", sdwa.src_sel[0]),
            ));
        }
        if v.src.len() >= 2 {
            let llvm_s1 = match mod_value_unique(mods, "src1_sel:")? {
                None => 6,
                Some(s) => parse_sdwa_sel(s).ok_or_else(|| {
                    ("llvm_unsupported_modifier", format!("unknown src1_sel:{s}"))
                })?,
            };
            if llvm_s1 != sdwa.src_sel[1] {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("sdwa src1_sel mismatch: vesuvite={} llvm={llvm_s1}", sdwa.src_sel[1]),
                ));
            }
        }
        let mut llvm_sext = 0u8;
        for (i, op) in src_ops.iter().enumerate().take(2) {
            if op.contains("sext(") {
                llvm_sext |= 1 << i;
            }
        }
        if llvm_sext != sdwa.sext {
            return Err((
                "llvm_modifier_mismatch",
                format!("sdwa sext mismatch: vesuvite={:#x} llvm={:#x}", sdwa.sext, llvm_sext),
            ));
        }
    }

    match v.dpp {
        Some(Dpp::Row { ctrl, row_mask, bank_mask, bound_ctrl, fi }) => {
            let expected_ctrl = match ctrl {
                0x000..=0x0ff => format!(
                    "quad_perm:[{},{},{},{}]",
                    ctrl & 3,
                    (ctrl >> 2) & 3,
                    (ctrl >> 4) & 3,
                    (ctrl >> 6) & 3
                ),
                0x101..=0x10f => format!("row_shl:{}", ctrl & 0xf),
                0x111..=0x11f => format!("row_shr:{}", ctrl & 0xf),
                0x121..=0x12f => format!("row_ror:{}", ctrl & 0xf),
                0x140 => "row_mirror".to_string(),
                0x141 => "row_half_mirror".to_string(),
                0x150..=0x15f => format!("row_share:{}", ctrl & 0xf),
                0x160..=0x16f => format!("row_xmask:{}", ctrl & 0xf),
                _ => {
                    return Err((
                        "llvm_unsupported_modifier",
                        format!("unsupported dpp16 ctrl 0x{ctrl:03x}"),
                    ));
                }
            };
            let ctrl_mods: Vec<&str> =
                mods.iter().map(String::as_str).filter(|m| is_dpp16_ctrl_mod(m)).collect();
            if ctrl_mods.len() > 1 {
                return Err((
                    "llvm_duplicate_modifier",
                    format!("conflicting dpp16 ctrl modifiers {ctrl_mods:?}"),
                ));
            }
            if ctrl_mods.as_slice() != [expected_ctrl.as_str()] {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("dpp16 ctrl mismatch: expected {expected_ctrl:?} in {mods:?}"),
                ));
            }
            let llvm_rm = parse_mod_u8_range(mods, "row_mask:", 0xf, 0xf)?;
            if llvm_rm != row_mask {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("dpp16 row_mask mismatch: vesuvite=0x{row_mask:x} llvm=0x{llvm_rm:x}"),
                ));
            }
            let llvm_bm = parse_mod_u8_range(mods, "bank_mask:", 0xf, 0xf)?;
            if llvm_bm != bank_mask {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("dpp16 bank_mask mismatch: vesuvite=0x{bank_mask:x} llvm=0x{llvm_bm:x}"),
                ));
            }
            let llvm_bc = parse_mod_bit_flag(mods, "bound_ctrl:", false)?;
            if llvm_bc != bound_ctrl {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("dpp16 bound_ctrl mismatch: vesuvite={bound_ctrl} llvm={llvm_bc}"),
                ));
            }
            let llvm_fi = parse_mod_bit_flag(mods, "fi:", false)?;
            if llvm_fi != fi {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("dpp16 fi mismatch: vesuvite={fi} llvm={llvm_fi}"),
                ));
            }
        }
        Some(Dpp::Lanes { sel, fi }) => {
            let lanes: Vec<String> = (0..8).map(|i| ((sel >> (3 * i)) & 7).to_string()).collect();
            let want = format!("[{}]", lanes.join(","));
            let got = mod_value_unique(mods, "dpp8:")?;
            if got != Some(want.as_str()) {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("dpp8 mismatch: expected dpp8:{want} in {mods:?}"),
                ));
            }
            let llvm_fi = parse_mod_bit_flag(mods, "fi:", false)?;
            if llvm_fi != fi {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("dpp8 fi mismatch: vesuvite={fi} llvm={llvm_fi}"),
                ));
            }
        }
        None => {}
    }

    if encoding == Encoding::Vop3p {
        let nsrc = u8::try_from(v.src.len()).ok().filter(|&n| n <= 3).ok_or_else(|| {
            ("llvm_modifier_mismatch", format!("unexpected vop3p source count {}", v.src.len()))
        })?;
        let src_mask = (1u8 << nsrc) - 1;
        let llvm_opsel = match mod_value_unique(mods, "op_sel:")? {
            None => 0,
            Some(s) => parse_bit_list(s)
                .ok_or_else(|| ("llvm_modifier_mismatch", format!("bad op_sel:{s}")))?,
        };
        if llvm_opsel != (v.opsel & src_mask) {
            return Err((
                "llvm_modifier_mismatch",
                format!(
                    "vop3p op_sel mismatch: vesuvite={:#x} llvm={:#x}",
                    v.opsel & src_mask,
                    llvm_opsel
                ),
            ));
        }
        let default_opsel_hi = if mix { 0 } else { src_mask };
        let llvm_opsel_hi = match mod_value_unique(mods, "op_sel_hi:")? {
            None => default_opsel_hi,
            Some(s) => parse_bit_list(s)
                .ok_or_else(|| ("llvm_modifier_mismatch", format!("bad op_sel_hi:{s}")))?,
        };
        if llvm_opsel_hi != (v.opsel_hi & src_mask) {
            return Err((
                "llvm_modifier_mismatch",
                format!(
                    "vop3p op_sel_hi mismatch: vesuvite={:#x} llvm={:#x}",
                    v.opsel_hi & src_mask,
                    llvm_opsel_hi
                ),
            ));
        }
        if mix {
            let (llvm_neg, llvm_abs) = parse_src_neg_abs(src_ops);
            if llvm_neg != (v.neg & src_mask) {
                return Err((
                    "llvm_modifier_mismatch",
                    format!(
                        "v_fma_mix neg mismatch: vesuvite={:#x} llvm={:#x}",
                        v.neg & src_mask,
                        llvm_neg
                    ),
                ));
            }
            if llvm_abs != (v.neg_hi & src_mask) {
                return Err((
                    "llvm_modifier_mismatch",
                    format!(
                        "v_fma_mix abs mismatch: vesuvite={:#x} llvm={:#x}",
                        v.neg_hi & src_mask,
                        llvm_abs
                    ),
                ));
            }
        } else {
            let llvm_neg_lo = match mod_value_unique(mods, "neg_lo:")? {
                None => 0,
                Some(s) => parse_bit_list(s)
                    .ok_or_else(|| ("llvm_modifier_mismatch", format!("bad neg_lo:{s}")))?,
            };
            if llvm_neg_lo != (v.neg & src_mask) {
                return Err((
                    "llvm_modifier_mismatch",
                    format!(
                        "vop3p neg_lo mismatch: vesuvite={:#x} llvm={:#x}",
                        v.neg & src_mask,
                        llvm_neg_lo
                    ),
                ));
            }
            let llvm_neg_hi = match mod_value_unique(mods, "neg_hi:")? {
                None => 0,
                Some(s) => parse_bit_list(s)
                    .ok_or_else(|| ("llvm_modifier_mismatch", format!("bad neg_hi:{s}")))?,
            };
            if llvm_neg_hi != (v.neg_hi & src_mask) {
                return Err((
                    "llvm_modifier_mismatch",
                    format!(
                        "vop3p neg_hi mismatch: vesuvite={:#x} llvm={:#x}",
                        v.neg_hi & src_mask,
                        llvm_neg_hi
                    ),
                ));
            }
        }
    } else if is_permlane {
        let want_fi = (v.opsel & 1) != 0;
        let want_bc = (v.opsel & 2) != 0;
        let opsel_raw = mod_value_unique(mods, "op_sel:")?;
        let has_fi = mod_value_unique(mods, "fi:")?.is_some();
        let has_bc = mod_value_unique(mods, "bound_ctrl:")?.is_some();
        if opsel_raw.is_some() && (has_fi || has_bc) {
            return Err((
                "llvm_duplicate_modifier",
                format!("conflicting op_sel and fi/bound_ctrl on {name} in {mods:?}"),
            ));
        }
        let (llvm_fi, llvm_bc) = match opsel_raw {
            Some(s) => {
                let bits = parse_bit_list(s)
                    .ok_or_else(|| ("llvm_modifier_mismatch", format!("bad op_sel:{s}")))?;
                ((bits & 1) != 0, (bits & 2) != 0)
            }
            None => (
                parse_mod_bit_flag(mods, "fi:", false)?,
                parse_mod_bit_flag(mods, "bound_ctrl:", false)?,
            ),
        };
        if llvm_fi != want_fi || llvm_bc != want_bc {
            return Err((
                "llvm_modifier_mismatch",
                format!(
                    "v_permlane op_sel mismatch: vesuvite=(fi={want_fi},bc={want_bc}) llvm=(fi={llvm_fi},bc={llvm_bc})"
                ),
            ));
        }
    } else {
        if encoding == Encoding::Vop3 {
            let llvm_opsel = match mod_value_unique(mods, "op_sel:")? {
                None => 0,
                Some(s) => parse_bit_list(s)
                    .ok_or_else(|| ("llvm_modifier_mismatch", format!("bad op_sel:{s}")))?,
            };
            if llvm_opsel != v.opsel {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("vop3 op_sel mismatch: vesuvite={:#x} llvm={:#x}", v.opsel, llvm_opsel),
                ));
            }
        }
        let (llvm_neg, llvm_abs) = parse_src_neg_abs(src_ops);
        let nsrc = v.src.len().min(3);
        let src_mask = (1u8 << nsrc) - 1;
        if llvm_neg != (v.neg & src_mask) {
            return Err((
                "llvm_modifier_mismatch",
                format!(
                    "valu neg mismatch: vesuvite={:#x} llvm={:#x} ops={src_ops:?}",
                    v.neg & src_mask,
                    llvm_neg
                ),
            ));
        }
        if llvm_abs != (v.abs & src_mask) {
            return Err((
                "llvm_modifier_mismatch",
                format!(
                    "valu abs mismatch: vesuvite={:#x} llvm={:#x} ops={src_ops:?}",
                    v.abs & src_mask,
                    llvm_abs
                ),
            ));
        }
    }
    Ok(())
}

fn parse_src_neg_abs(src_ops: &[String]) -> (u8, u8) {
    let mut neg = 0u8;
    let mut abs = 0u8;
    for (i, raw) in src_ops.iter().enumerate().take(3) {
        let mut s = raw.as_str().trim();
        let is_signed_const =
            s.starts_with('-') && s.as_bytes().get(1).is_some_and(|b| b.is_ascii_digit());
        if !is_signed_const && let Some(rest) = s.strip_prefix('-') {
            neg |= 1 << i;
            s = rest;
        }
        if s.starts_with('|') && s.ends_with('|') && s.len() >= 2 {
            abs |= 1 << i;
        }
    }
    (neg, abs)
}

fn check_mtbuf_format(fmt: u8, mods: &[String], asm: &str) -> Result<(), (&'static str, String)> {
    let Some(got) = mod_value_unique(mods, "format:")? else {
        return Err((
            "llvm_modifier_mismatch",
            format!("mtbuf missing format: modifier for fmt={fmt} (full={asm:?})"),
        ));
    };
    if got.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        let num = parse_u8_range(got, 0x7f, "format:")
            .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
        if num == fmt {
            return Ok(());
        }
        return Err((
            "llvm_modifier_mismatch",
            format!("mtbuf format mismatch: vesuvite={fmt} llvm={num} (full={asm:?})"),
        ));
    }
    let inner = match got.strip_prefix('[') {
        Some(rest) => rest
            .strip_suffix(']')
            .ok_or_else(|| {
                ("llvm_modifier_mismatch", format!("malformed mtbuf format {got:?} (full={asm:?})"))
            })?
            .trim(),
        None => got.trim(),
    };
    if let Some(expected_name) = BUF_FMT_NAMES.get(usize::from(fmt)) {
        let expected_full = format!("BUF_FMT_{expected_name}");
        if inner == expected_full {
            return Ok(());
        }
    }
    Err((
        "llvm_modifier_mismatch",
        format!("mtbuf format mismatch: vesuvite={fmt} llvm={got:?} (full={asm:?})"),
    ))
}

fn check_hwreg(imm: u16, operand: &str) -> Result<(), String> {
    let id = imm & 0x3f;
    let off = (imm >> 6) & 0x1f;
    let size = ((imm >> 11) & 0x1f) + 1;
    let Some(inner) = operand.strip_prefix("hwreg(").and_then(|s| s.strip_suffix(')')) else {
        return Err(format!("expected hwreg(...), got {operand:?}"));
    };
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    if parts.is_empty() || parts.len() > 3 {
        return Err(format!("malformed hwreg operand {operand:?}"));
    }
    let got_id = match parts[0] {
        "HW_REG_MODE" => 1,
        "HW_REG_STATUS" => 2,
        "HW_REG_TRAPSTS" => 3,
        "HW_REG_HW_ID" | "HW_REG_HW_ID1" => 4,
        "HW_REG_GPR_ALLOC" => 5,
        "HW_REG_LDS_ALLOC" => 6,
        "HW_REG_IB_STS" => 7,
        "HW_REG_SH_MEM_BASES" => 15,
        "HW_REG_TBA_LO" => 16,
        "HW_REG_TBA_HI" => 17,
        "HW_REG_TMA_LO" => 18,
        "HW_REG_TMA_HI" => 19,
        "HW_REG_FLAT_SCR_LO" | "HW_REG_SHADER_FLAT_SCRATCH_LO" => 20,
        "HW_REG_FLAT_SCR_HI" | "HW_REG_SHADER_FLAT_SCRATCH_HI" => 21,
        "HW_REG_XNACK_MASK" => 22,
        "HW_REG_HW_ID2" => 23,
        "HW_REG_POPS_PACKER" => 25,
        other => parse_u16_range(other, 0x3f, "hwreg id ")
            .map_err(|(_, e)| format!("unknown hwreg id {other:?}: {e}"))?,
    };
    let got_off = if let Some(s) = parts.get(1) {
        parse_u16_range(s, 31, "hwreg offset ")
            .map_err(|(_, e)| format!("bad hwreg offset {s:?}: {e}"))?
    } else {
        0
    };
    let got_size = if let Some(s) = parts.get(2) {
        let sz = parse_u16_range(s, 32, "hwreg size ")
            .map_err(|(_, e)| format!("bad hwreg size {s:?}: {e}"))?;
        if sz == 0 {
            return Err(format!("bad hwreg size {s:?}: must be 1..=32"));
        }
        sz
    } else {
        32
    };
    if (got_id, got_off, got_size) != (id, off, size) {
        return Err(format!(
            "hwreg mismatch: vesuvite=({id},{off},{size}) llvm=({got_id},{got_off},{got_size})"
        ));
    }
    Ok(())
}

fn check_sopp_operands(name: &str, imm: u16, llvm_rest: &str) -> Result<(), (&'static str, String)> {
    match name {
        "s_waitcnt" => {
            let vm = (imm & 0xf) | ((imm >> 14) << 4);
            let exp = (imm >> 4) & 7;
            let lgkm = (imm >> 8) & 0x3f;
            if let Some(raw) = parse_asm_u64(llvm_rest) {
                if raw != u64::from(imm) {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("s_waitcnt raw mismatch: vesuvite=0x{imm:04x} llvm=0x{raw:04x}"),
                    ));
                }
                return Ok(());
            }
            if vm == 0x3f
                && exp == 7
                && lgkm == 0x3f
                && llvm_rest == "vmcnt(63) expcnt(7) lgkmcnt(63)"
            {
                return Ok(());
            }
            if llvm_rest.is_empty() {
                return Err(("llvm_modifier_mismatch", "missing s_waitcnt operand".to_string()));
            }
            let mut got_vm: Option<u16> = None;
            let mut got_exp: Option<u16> = None;
            let mut got_lgkm: Option<u16> = None;
            let mut prev_was_amp = true;
            let mut saw_counter = false;
            for tok in llvm_rest.split_whitespace() {
                if tok == "&" {
                    if prev_was_amp {
                        return Err((
                            "llvm_modifier_mismatch",
                            format!("unexpected '&' in s_waitcnt {llvm_rest:?}"),
                        ));
                    }
                    prev_was_amp = true;
                    continue;
                }
                prev_was_amp = false;
                saw_counter = true;
                if let Some(inner) = tok.strip_prefix("vmcnt(").and_then(|r| r.strip_suffix(')')) {
                    let v = parse_u16_range(inner, 63, "vmcnt(")?;
                    if got_vm.replace(v).is_some() {
                        return Err((
                            "llvm_duplicate_modifier",
                            format!("duplicate vmcnt in {llvm_rest:?}"),
                        ));
                    }
                } else if let Some(inner) =
                    tok.strip_prefix("expcnt(").and_then(|r| r.strip_suffix(')'))
                {
                    let v = parse_u16_range(inner, 7, "expcnt(")?;
                    if got_exp.replace(v).is_some() {
                        return Err((
                            "llvm_duplicate_modifier",
                            format!("duplicate expcnt in {llvm_rest:?}"),
                        ));
                    }
                } else if let Some(inner) =
                    tok.strip_prefix("lgkmcnt(").and_then(|r| r.strip_suffix(')'))
                {
                    let v = parse_u16_range(inner, 63, "lgkmcnt(")?;
                    if got_lgkm.replace(v).is_some() {
                        return Err((
                            "llvm_duplicate_modifier",
                            format!("duplicate lgkmcnt in {llvm_rest:?}"),
                        ));
                    }
                } else {
                    return Err((
                        "llvm_unsupported_modifier",
                        format!("unrecognized s_waitcnt token {tok:?} in {llvm_rest:?}"),
                    ));
                }
            }
            if !saw_counter || prev_was_amp {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("malformed s_waitcnt operand {llvm_rest:?}"),
                ));
            }
            let check_one = |label: &str, expected: u16, off_val: u16, found: Option<u16>| {
                match (expected == off_val, found) {
                    (true, None) => Ok(()),
                    (false, Some(v)) if v == expected => Ok(()),
                    _ => Err((
                        "llvm_modifier_mismatch",
                        format!("s_waitcnt {label} mismatch: expected {expected} (off={off_val}), got {found:?}"),
                    )),
                }
            };
            check_one("vmcnt", vm, 0x3f, got_vm)?;
            check_one("expcnt", exp, 7, got_exp)?;
            check_one("lgkmcnt", lgkm, 0x3f, got_lgkm)?;
        }
        "s_waitcnt_depctr" => {
            if let Some(raw) = parse_asm_u64(llvm_rest) {
                if raw != u64::from(imm) {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("s_waitcnt_depctr raw mismatch: vesuvite=0x{imm:04x} llvm=0x{raw:04x}"),
                    ));
                }
                return Ok(());
            }
            if llvm_rest.is_empty() {
                return Err((
                    "llvm_modifier_mismatch",
                    "missing s_waitcnt_depctr operand".to_string(),
                ));
            }
            let mut va_vdst: Option<u16> = None;
            let mut va_sdst: Option<u16> = None;
            let mut va_ssrc: Option<u16> = None;
            let mut hold_cnt: Option<u16> = None;
            let mut vm_vsrc: Option<u16> = None;
            let mut va_vcc: Option<u16> = None;
            let mut sa_sdst: Option<u16> = None;
            for tok in llvm_rest.split_whitespace() {
                let Some((k, rest)) = tok.split_once('(') else {
                    return Err((
                        "llvm_unsupported_modifier",
                        format!("unrecognized depctr token {tok:?}"),
                    ));
                };
                let Some(val_str) = rest.strip_suffix(')') else {
                    return Err((
                        "llvm_unsupported_modifier",
                        format!("malformed depctr token {tok:?}"),
                    ));
                };
                let (slot, max_val) = match k {
                    "depctr_va_vdst" => (&mut va_vdst, 0xfu16),
                    "depctr_va_sdst" => (&mut va_sdst, 7u16),
                    "depctr_va_ssrc" => (&mut va_ssrc, 1u16),
                    "depctr_hold_cnt" => (&mut hold_cnt, 1u16),
                    "depctr_vm_vsrc" => (&mut vm_vsrc, 7u16),
                    "depctr_va_vcc" => (&mut va_vcc, 1u16),
                    "depctr_sa_sdst" => (&mut sa_sdst, 1u16),
                    _ => {
                        return Err((
                            "llvm_unsupported_modifier",
                            format!("unrecognized depctr field {k:?}"),
                        ));
                    }
                };
                let v = parse_u16_range(val_str, max_val, k)?;
                if slot.replace(v).is_some() {
                    return Err((
                        "llvm_duplicate_modifier",
                        format!("duplicate depctr field {k:?} in {llvm_rest:?}"),
                    ));
                }
            }
            let reconstructed = (va_vdst.unwrap_or(0xf) << 12)
                | (va_sdst.unwrap_or(7) << 9)
                | (va_ssrc.unwrap_or(1) << 8)
                | (hold_cnt.unwrap_or(1) << 7)
                | (vm_vsrc.unwrap_or(7) << 2)
                | (va_vcc.unwrap_or(1) << 1)
                | sa_sdst.unwrap_or(1);
            let masked_imm = imm & !0x0060;
            if reconstructed != masked_imm {
                return Err((
                    "llvm_modifier_mismatch",
                    format!(
                        "s_waitcnt_depctr mismatch: vesuvite=0x{masked_imm:04x} llvm=0x{reconstructed:04x}"
                    ),
                ));
            }
        }
        "s_sendmsg" | "s_sendmsghalt" => {
            if let Some(raw) = parse_asm_u64(llvm_rest) {
                if raw != u64::from(imm) {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("{name} raw mismatch: vesuvite=0x{imm:04x} llvm=0x{raw:04x}"),
                    ));
                }
                return Ok(());
            }
            let Some(inner) = llvm_rest.strip_prefix("sendmsg(").and_then(|s| s.strip_suffix(')'))
            else {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("expected sendmsg(...), got {llvm_rest:?}"),
                ));
            };
            let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
            if parts.is_empty() || parts.len() > 3 || parts[0].is_empty() {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("malformed sendmsg operand {llvm_rest:?}"),
                ));
            }
            let got_msg: u16 = match parts[0] {
                "MSG_INTERRUPT" => 1,
                "MSG_GS" => 2,
                "MSG_GS_DONE" => 3,
                "MSG_SAVEWAVE" => 4,
                "MSG_STALL_WAVE_GEN" => 5,
                "MSG_HALT_WAVES" => 6,
                "MSG_ORDERED_PS_DONE" => 7,
                "MSG_EARLY_PRIM_DEALLOC" => 8,
                "MSG_GS_ALLOC_REQ" => 9,
                "MSG_GET_DOORBELL" => 10,
                "MSG_GET_DDID" => 11,
                other => parse_u16_range(other, 15, "sendmsg msg ")
                    .map_err(|_| ("llvm_unsupported_modifier", format!("unknown sendmsg {other:?}")))?,
            };
            let got_op: u16 = match parts.get(1).copied() {
                None => 0,
                Some("GS_OP_NOP") => 0,
                Some("GS_OP_CUT") => 1,
                Some("GS_OP_EMIT") => 2,
                Some("GS_OP_EMIT_CUT") => 3,
                Some(other) => parse_u16_range(other, 7, "sendmsg op ").map_err(|_| {
                    ("llvm_unsupported_modifier", format!("unknown sendmsg op {other:?}"))
                })?,
            };
            let got_stream: u16 = match parts.get(2).copied() {
                None => 0,
                Some(other) => parse_u16_range(other, 3, "sendmsg stream ")?,
            };
            if (imm >> 10) != 0 {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("{name} has high bits 0x{:x} unrepresented by {llvm_rest:?}", imm >> 10),
                ));
            }
            let want = (imm & 0xf, (imm >> 4) & 7, (imm >> 8) & 3);
            if (got_msg, got_op, got_stream) != want {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("{name} mismatch: vesuvite={want:?} llvm=({got_msg},{got_op},{got_stream})"),
                ));
            }
        }
        "s_clause" | "s_inst_prefetch" | "s_round_mode" | "s_denorm_mode" | "s_nop" => {
            let parsed = parse_asm_u64(llvm_rest).ok_or_else(|| {
                (
                    "llvm_modifier_mismatch",
                    format!("expected numeric immediate for {name}, got {llvm_rest:?}"),
                )
            })?;
            if parsed != u64::from(imm) {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("{name} imm mismatch: vesuvite=0x{imm:x} llvm=0x{parsed:x}"),
                ));
            }
        }
        "s_endpgm"
        | "s_barrier"
        | "s_code_end"
        | "s_endpgm_saved"
        | "s_endpgm_ordered_ps_done"
        | "s_wakeup"
        | "s_icache_inv"
        | "s_ttracedata"
        | "s_wait_idle" => {
            if imm == 0 && !llvm_rest.is_empty() {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("unexpected operand {llvm_rest:?} on {name}"),
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn compare_witness_against_llvm(
    witness: &CellWitness,
    asm: &str,
    wave64: bool,
) -> Result<(), (&'static str, String)> {
    let inst = Instruction {
        offset: 0,
        encoding: witness.key.encoding,
        opcode: witness.key.opcode,
        words: witness.words.clone(),
    };
    let Some(vesuvite_name) = inst.name() else {
        return Err((
            "vesuvite_unknown_opcode",
            format!(
                "vesuvite-shader has no opcode name for {:?} 0x{:04x}, llvm={asm:?}",
                inst.encoding, inst.opcode
            ),
        ));
    };
    let fields = inst.fields(wave64);
    let (llvm_mnemonic, llvm_rest) = split_mnemonic_and_rest(asm);
    canonicalize_llvm_mnemonic(vesuvite_name, inst.encoding, &fields, llvm_mnemonic)
        .map_err(|e| ("llvm_mnemonic_mismatch", format!("{e} (full={asm:?})")))?;

    let wave = if wave64 { 64 } else { 32 };
    let (operands, mods) = split_operands_and_modifiers(llvm_rest);
    match &fields {
        Fields::Valu(v) => {
            check_valu_modifiers(vesuvite_name, inst.encoding, wave, v, &operands, &mods)
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
        }
        Fields::Buffer { offen, idxen, format, lds, tfe, cache, offset, .. } => {
            validate_mods(&mods, |m| {
                matches!(m, "idxen" | "offen" | "glc" | "slc" | "dlc" | "lds" | "tfe")
                    || m.starts_with("offset:")
                    || (format.is_some() && m.starts_with("format:"))
            })
            .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            check_cache(&mods, *cache, true)
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            let llvm_offen = has_flag_unique(&mods, "offen")
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            if llvm_offen != *offen {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("offen mismatch: vesuvite={offen} (full={asm:?})"),
                ));
            }
            let llvm_idxen = has_flag_unique(&mods, "idxen")
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            if llvm_idxen != *idxen {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("idxen mismatch: vesuvite={idxen} (full={asm:?})"),
                ));
            }
            let llvm_lds = has_flag_unique(&mods, "lds")
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            if llvm_lds != *lds {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("lds mismatch: vesuvite={lds} (full={asm:?})"),
                ));
            }
            let llvm_tfe = has_flag_unique(&mods, "tfe")
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            if llvm_tfe != *tfe {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("tfe mismatch: vesuvite={tfe} (full={asm:?})"),
                ));
            }
            let llvm_off = parse_mod_u16_range(&mods, "offset:", 0xfff, 0)
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            if llvm_off != *offset {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("buffer offset mismatch: vesuvite={offset} llvm={llvm_off} (full={asm:?})"),
                ));
            }
            if let Some(fmt) = format {
                check_mtbuf_format(*fmt, &mods, asm)?;
            }
        }
        Fields::Image { addr, dmask, dim, unorm, r128, a16, d16, tfe, lwe, cache, .. } => {
            validate_mods(&mods, |m| {
                matches!(
                    m,
                    "unorm" | "r128" | "a16" | "d16" | "tfe" | "lwe" | "glc" | "slc" | "dlc"
                ) || m.starts_with("dmask:")
                    || m.starts_with("dim:")
            })
            .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            check_cache(&mods, *cache, true)
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            let is_bvh =
                matches!(vesuvite_name, "image_bvh_intersect_ray" | "image_bvh64_intersect_ray");
            if is_bvh {
                if *dmask != 0xf || *dim != 0 || !*r128 || !*unorm {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!(
                            "unexpected BVH hardware flags dmask=0x{dmask:x} dim={dim} r128={r128} unorm={unorm} (full={asm:?})"
                        ),
                    ));
                }
                let has_dmask = mod_value_unique(&mods, "dmask:")
                    .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?
                    .is_some();
                let has_dim = mod_value_unique(&mods, "dim:")
                    .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?
                    .is_some();
                if has_dmask || has_dim {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("unexpected dmask/dim modifier on BVH instruction (full={asm:?})"),
                    ));
                }
            } else {
                let llvm_dmask = parse_mod_u8_range(&mods, "dmask:", 0xf, 0)
                    .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
                if llvm_dmask != *dmask {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!(
                            "image dmask mismatch: vesuvite=0x{dmask:x} llvm=0x{llvm_dmask:x} (full={asm:?})"
                        ),
                    ));
                }
                let dims = [
                    "SQ_RSRC_IMG_1D",
                    "SQ_RSRC_IMG_2D",
                    "SQ_RSRC_IMG_3D",
                    "SQ_RSRC_IMG_CUBE",
                    "SQ_RSRC_IMG_1D_ARRAY",
                    "SQ_RSRC_IMG_2D_ARRAY",
                    "SQ_RSRC_IMG_2D_MSAA",
                    "SQ_RSRC_IMG_2D_MSAA_ARRAY",
                ];
                let want_dim = dims[usize::from(*dim & 7)];
                let got_dim = mod_value_unique(&mods, "dim:")
                    .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?
                    .ok_or_else(|| {
                        (
                            "llvm_modifier_mismatch",
                            format!("image missing dim: modifier (expected {want_dim}) (full={asm:?})"),
                        )
                    })?;
                if got_dim != want_dim {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("image dim mismatch: vesuvite={want_dim} llvm={got_dim:?} (full={asm:?})"),
                    ));
                }
                for (flag, flag_name) in [(*unorm, "unorm"), (*r128, "r128")] {
                    let got = has_flag_unique(&mods, flag_name)
                        .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
                    if got != flag {
                        return Err((
                            "llvm_modifier_mismatch",
                            format!("image {flag_name} mismatch: vesuvite={flag} (full={asm:?})"),
                        ));
                    }
                }
            }
            for (flag, flag_name) in [(*a16, "a16"), (*d16, "d16"), (*tfe, "tfe"), (*lwe, "lwe")] {
                let got = has_flag_unique(&mods, flag_name)
                    .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
                if got != flag {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("image {flag_name} mismatch: vesuvite={flag} (full={asm:?})"),
                    ));
                }
            }
            let is_nsa = witness.key.nsa_dwords > 0;
            let llvm_nsa =
                operands.get(1).is_some_and(|op| op.starts_with('[') && op.ends_with(']'));
            if llvm_nsa != is_nsa {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("image NSA form mismatch: vesuvite={is_nsa} llvm={llvm_nsa} (full={asm:?})"),
                ));
            }
            if is_nsa
                && let Some(op) = operands.get(1)
            {
                let count = op.trim_matches(&['[', ']'][..]).split(',').count();
                if count != addr.len() {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!(
                            "image NSA addr count mismatch: vesuvite={} llvm={count} (full={asm:?})",
                            addr.len()
                        ),
                    ));
                }
            }
        }
        Fields::Smem { data, offset, soffset, cache, .. } => {
            validate_mods(&mods, |m| matches!(m, "glc" | "dlc") || m.starts_with("offset:"))
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            check_cache(&mods, *cache, false)
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            let has_soff_reg = !matches!(soffset, Operand::Scalar { code: NULL, .. });
            let off_mod = mod_value_unique(&mods, "offset:")
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            if let Some(off_str) = off_mod {
                let llvm_off = parse_i32_range(off_str, -(1 << 20), (1 << 21) - 1, "offset:")
                    .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
                if llvm_off != *offset && llvm_off != (*offset & 0x1f_ffff) {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("smem offset mismatch: vesuvite={offset} llvm={llvm_off} (full={asm:?})"),
                    ));
                }
            } else if data.is_some() && !has_soff_reg && operands.len() >= 3 {
                let got_op = operands[2].as_str();
                if let Some(llvm_off) = parse_asm_i64(got_op)
                    && llvm_off != i64::from(*offset)
                    && llvm_off != i64::from(*offset & 0x1f_ffff)
                {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("smem imm offset mismatch: vesuvite={offset} llvm={llvm_off} (full={asm:?})"),
                    ));
                }
            }
        }
        Fields::Flat { offset, saddr, lds, cache, .. } => {
            validate_mods(&mods, |m| {
                matches!(m, "glc" | "slc" | "dlc" | "lds")
                    || m.starts_with("offset:")
                    || m.starts_with("inst_offset:")
            })
            .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            check_cache(&mods, *cache, true)
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            let llvm_lds = has_flag_unique(&mods, "lds")
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            if llvm_lds != *lds {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("flat lds mismatch: vesuvite={lds} (full={asm:?})"),
                ));
            }
            let off_a = mod_value_unique(&mods, "offset:")
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            let off_b = mod_value_unique(&mods, "inst_offset:")
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            if off_a.is_some() && off_b.is_some() {
                return Err((
                    "llvm_duplicate_modifier",
                    format!("conflicting offset: and inst_offset: modifiers (full={asm:?})"),
                ));
            }
            let min_off = if inst.encoding == Encoding::Flat { 0 } else { -0x800 };
            let llvm_off = match off_a.or(off_b) {
                None => 0,
                Some(raw) => parse_i16_range(raw, min_off, 0x7ff, "offset:")
                    .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?,
            };
            if llvm_off != *offset {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("flat offset mismatch: vesuvite={offset} llvm={llvm_off} (full={asm:?})"),
                ));
            }
            if let Some(Operand::Scalar { code, .. }) = saddr
                && let Some(last_op) = operands.last()
            {
                let expect_off = *code == NULL;
                let got_off = last_op == "off";
                if got_off != expect_off {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("flat saddr off mismatch: vesuvite={expect_off} llvm={got_off} (full={asm:?})"),
                    ));
                }
            }
        }
        Fields::Ds { gds, offset0, offset1, .. } => {
            let is_pair = vesuvite_name.split('_').any(|t| {
                t.starts_with("read2") || t.starts_with("write2") || t.starts_with("wrxchg2")
            });
            validate_mods(&mods, |m| {
                m == "gds"
                    || if is_pair {
                        m.starts_with("offset0:") || m.starts_with("offset1:")
                    } else {
                        m.starts_with("offset:")
                    }
            })
            .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            let llvm_gds = has_flag_unique(&mods, "gds")
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            if llvm_gds != *gds {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("ds gds mismatch: vesuvite={gds} (full={asm:?})"),
                ));
            }
            if is_pair {
                let llvm_o0 = parse_mod_u8_range(&mods, "offset0:", u8::MAX, 0)
                    .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
                if llvm_o0 != *offset0 {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("ds offset0 mismatch: vesuvite={offset0} llvm={llvm_o0} (full={asm:?})"),
                    ));
                }
                let llvm_o1 = parse_mod_u8_range(&mods, "offset1:", u8::MAX, 0)
                    .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
                if llvm_o1 != *offset1 {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("ds offset1 mismatch: vesuvite={offset1} llvm={llvm_o1} (full={asm:?})"),
                    ));
                }
            } else {
                let want = (u16::from(*offset1) << 8) | u16::from(*offset0);
                let llvm_off = match mod_value_unique(&mods, "offset:")
                    .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?
                {
                    None => 0,
                    Some(raw) if vesuvite_name == "ds_swizzle_b32" && raw.starts_with("swizzle(") => {
                        parse_ds_swizzle(raw)
                            .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?
                    }
                    Some(raw) => parse_u16_range(raw, u16::MAX, "offset:")
                        .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?,
                };
                if llvm_off != want {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("ds offset mismatch: vesuvite={want} llvm={llvm_off} (full={asm:?})"),
                    ));
                }
            }
        }
        Fields::Exp { target, src, compr, done, vm } => {
            validate_mods(&mods, |m| matches!(m, "done" | "compr" | "vm"))
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
            let want_target = match *target {
                0..=7 => format!("mrt{target}"),
                8 => "mrtz".to_string(),
                9 => "null".to_string(),
                12..=15 => format!("pos{}", target - 12),
                20 => "prim".to_string(),
                32..=63 => format!("param{}", target - 32),
                other => format!("{other}"),
            };
            if operands.len() != 5 {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("exp expected 5 operands, got {} (full={asm:?})", operands.len()),
                ));
            }
            if operands[0] != want_target {
                return Err((
                    "llvm_modifier_mismatch",
                    format!(
                        "exp target mismatch: vesuvite={want_target:?} llvm={:?} (full={asm:?})",
                        operands[0]
                    ),
                ));
            }
            for (i, ch) in src.iter().enumerate() {
                let is_off = operands[i + 1] == "off";
                if is_off != ch.is_none() {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("exp channel {i} enable mismatch (full={asm:?})"),
                    ));
                }
            }
            for (flag, flag_name) in [(*done, "done"), (*compr, "compr"), (*vm, "vm")] {
                let got = has_flag_unique(&mods, flag_name)
                    .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
                if got != flag {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("exp {flag_name} mismatch: vesuvite={flag} (full={asm:?})"),
                    ));
                }
            }
        }
        Fields::Sopp { imm } => {
            check_sopp_operands(vesuvite_name, *imm, llvm_rest)
                .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
        }
        Fields::Sop { dst, src, imm } => {
            if !mods.is_empty() {
                return Err((
                    "llvm_unsupported_modifier",
                    format!("unexpected modifiers {mods:?} on SOP instruction (full={asm:?})"),
                ));
            }
            if inst.encoding != Encoding::Sopk {
                for (expected, got) in dst.iter().chain(src.iter()).zip(operands.iter()) {
                    check_wave_reg_operand(wave, *expected, got)
                        .map_err(|(c, e)| (c, format!("{e} (full={asm:?})")))?;
                }
            } else {
                let Some(raw) = *imm else {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("SOPK instruction {vesuvite_name} missing immediate (full={asm:?})"),
                    ));
                };
                if vesuvite_name == "s_getreg_b32" {
                    let Some(op) = operands.get(1) else {
                        return Err((
                            "llvm_modifier_mismatch",
                            format!("s_getreg_b32 missing hwreg operand (full={asm:?})"),
                        ));
                    };
                    check_hwreg(raw, op)
                        .map_err(|e| ("llvm_modifier_mismatch", format!("{e} (full={asm:?})")))?;
                } else if matches!(vesuvite_name, "s_setreg_b32" | "s_setreg_imm32_b32") {
                    let Some(op) = operands.first() else {
                        return Err((
                            "llvm_modifier_mismatch",
                            format!("{vesuvite_name} missing hwreg operand (full={asm:?})"),
                        ));
                    };
                    check_hwreg(raw, op)
                        .map_err(|e| ("llvm_modifier_mismatch", format!("{e} (full={asm:?})")))?;
                } else if vesuvite_name.starts_with("s_waitcnt_") {
                    let Some(op) = operands.get(1) else {
                        return Err((
                            "llvm_modifier_mismatch",
                            format!("{vesuvite_name} missing waitcnt operand (full={asm:?})"),
                        ));
                    };
                    let got = parse_asm_u64(op).ok_or_else(|| {
                        ("llvm_modifier_mismatch", format!("bad waitcnt imm {op:?} (full={asm:?})"))
                    })?;
                    if got != u64::from(raw) {
                        return Err((
                            "llvm_modifier_mismatch",
                            format!("{vesuvite_name} imm mismatch: vesuvite={raw} llvm={got} (full={asm:?})"),
                        ));
                    }
                }
            }
        }
        Fields::Vintrp { src, attr, .. } => {
            if !mods.is_empty() {
                return Err((
                    "llvm_unsupported_modifier",
                    format!("unexpected modifiers {mods:?} on VINTRP instruction (full={asm:?})"),
                ));
            }
            if operands.len() != 3 {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("vintrp expected 3 operands, got {} (full={asm:?})", operands.len()),
                ));
            }
            if let Operand::Attr { index, chan, .. } = attr {
                let want_attr = format!("attr{index}.{}", ['x', 'y', 'z', 'w'][usize::from(*chan & 3)]);
                if operands[2] != want_attr {
                    return Err((
                        "llvm_modifier_mismatch",
                        format!("vintrp attr mismatch: vesuvite={want_attr:?} llvm={:?} (full={asm:?})", operands[2]),
                    ));
                }
            }
            if vesuvite_name == "v_interp_mov_f32"
                && let Operand::Const(p) = src
                && let Some(want_p) = ["p10", "p20", "p0"].get(usize::from(*p))
                && operands[1] != *want_p
            {
                return Err((
                    "llvm_modifier_mismatch",
                    format!("v_interp_mov_f32 param mismatch: vesuvite={want_p:?} llvm={:?} (full={asm:?})", operands[1]),
                ));
            }
        }
    }
    Ok(())
}

pub fn cross_check_witnesses(llvm_dir: &Path, census: &IsaCensus) -> (SubGateReport, Vec<Issue>) {
    let total_expected = census.witnesses.len() as u64;
    let version = match verify_llvm_preflight(llvm_dir) {
        Ok(v) => v,
        Err(msg) => {
            let issue = llvm_issue(None, "llvm_preflight_failed", msg);
            let counts = Counts6 {
                expected: total_expected,
                executed: total_expected,
                compared: 0,
                refused: 0,
                faulted: total_expected,
                skipped: 0,
            };
            let report = SubGateReport {
                name: "g3_llvm_witnesses".to_string(),
                status: GateStatus::Fail,
                counts,
                violations: 1,
                known_refused: 0,
                known_exclusions: Vec::new(),
                skipped_keys: Vec::new(),
                metrics: BTreeMap::new(),
            };
            return (report, vec![issue]);
        }
    };

    let mut wave32: Vec<&CellWitness> = Vec::new();
    let mut wave64: Vec<&CellWitness> = Vec::new();
    let mut issues: Vec<Issue> = Vec::new();
    let mut compared = 0u64;
    let mut faulted = 0u64;
    let mut batches_run = 0u64;

    for w in census.witnesses.values() {
        match w.key.wave {
            32 => wave32.push(w),
            64 => wave64.push(w),
            other => {
                faulted += 1;
                issues.push(llvm_issue(
                    Some(w),
                    "llvm_invalid_wave",
                    format!("unsupported console wave width {other}"),
                ));
            }
        }
    }

    for (wave, list) in [(32u8, &wave32), (64u8, &wave64)] {
        for chunk in list.chunks(DEFAULT_BATCH_SIZE) {
            batches_run += 1;
            let asm = emit_batch_asm(chunk);
            match run_llvm_pipe(llvm_dir, wave, &asm) {
                Ok(stdout) => {
                    let res = verify_objdump_batch(&stdout, chunk, wave);
                    compared += res.compared;
                    faulted += res.faulted;
                    issues.extend(res.issues);
                }
                Err(err) => {
                    faulted += chunk.len() as u64;
                    issues.push(llvm_issue(
                        None,
                        "llvm_subprocess_error",
                        format!("wave{wave} batch ({} witnesses) failed: {err}", chunk.len()),
                    ));
                }
            }
        }
    }

    let counts = Counts6 {
        expected: total_expected,
        executed: compared + faulted,
        compared,
        refused: 0,
        faulted,
        skipped: 0,
    };
    let violations = issues.len() as u64;
    let passed = counts.balanced() && counts.faulted == 0 && violations == 0;
    let mut metrics = BTreeMap::new();
    metrics.insert("llvm_version".to_string(), serde_json::Value::String(version));
    metrics.insert("batches".to_string(), serde_json::json!(batches_run));
    metrics.insert("wave32_witnesses".to_string(), serde_json::json!(wave32.len()));
    metrics.insert("wave64_witnesses".to_string(), serde_json::json!(wave64.len()));
    let report = SubGateReport {
        name: "g3_llvm_witnesses".to_string(),
        status: if passed { GateStatus::Pass } else { GateStatus::Fail },
        counts,
        violations,
        known_refused: 0,
        known_exclusions: Vec::new(),
        skipped_keys: Vec::new(),
        metrics,
    };
    (report, issues)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::{cell_key, decode_corpus};
    use crate::parity::{CellKey, ShaderId};
    use crate::run::parse_corpus;
    use vesuvite_shader::gfx10;

    fn witness_from_words(words: &[u32], wave64: bool) -> CellWitness {
        let mut prog = words.to_vec();
        prog.push(0xbf81_0000);
        let code: Vec<u8> = prog.iter().flat_map(|w| w.to_le_bytes()).collect();
        let insts = gfx10::decode(&code).expect("decode golden witness words");
        let inst = &insts[0];
        CellWitness {
            key: cell_key(inst, wave64),
            name: inst.name().map(str::to_string),
            words: inst.words.clone(),
            title_be: 0x0102_0304_0506_0708,
            digest_le: 0x1112_1314_1516_1718,
            byte_offset: 0,
            count: 1,
        }
    }

    fn synthetic_objdump(syms: &[(&str, u64)], disasm_blocks: &[&str]) -> String {
        let mut out = String::from("\n<stdin>:\tfile format elf64-amdgpu\n\nSYMBOL TABLE:\n");
        for &(name, addr) in syms {
            let _ = writeln!(out, "{addr:016x} g       .text\t0000000000000000 {name}");
        }
        out.push_str("\t.amdgcn_target \"amdgpu-amd-amdhsa-unknown-gfx1030\"\n\n");
        out.push_str("Disassembly of section .text:\n\n");
        for block in disasm_blocks {
            out.push_str(block);
            out.push('\n');
        }
        out
    }

    #[test]
    fn llvm_version_parser_enforces_major_23_and_rejects_bad_outputs() {
        let ok = "LLVM (http://llvm.org/):\n  LLVM version 23.1.5\n  Optimized build.\n";
        assert_eq!(parse_llvm_version(ok).expect("parse 23.1.5"), (23, "23.1.5".to_string()));

        let wrong_22 = "LLVM (http://llvm.org/):\n  LLVM version 22.1.0\n";
        assert_eq!(parse_llvm_version(wrong_22).expect("parse 22").0, 22);
        assert_ne!(parse_llvm_version(wrong_22).unwrap().0, REQUIRED_LLVM_MAJOR);

        let wrong_24 = "LLVM (http://llvm.org/):\n  LLVM version 24.0.0git\n";
        assert_eq!(parse_llvm_version(wrong_24).expect("parse 24").0, 24);
        assert_ne!(parse_llvm_version(wrong_24).unwrap().0, REQUIRED_LLVM_MAJOR);

        assert!(parse_llvm_version("not llvm version text").is_err());
        assert!(parse_llvm_version("  LLVM version abc").is_err());
        assert!(verify_llvm_preflight(Path::new("/nonexistent/llvm-dir")).is_err());
    }

    #[test]
    fn normalization_tables_cover_e32_e64_radix_aliases_and_wave_regs() {
        let vop2 = Fields::Valu(Valu::default());
        assert!(canonicalize_llvm_mnemonic("v_add_f32", Encoding::Vop2, &vop2, "v_add_f32_e32").is_ok());
        assert!(canonicalize_llvm_mnemonic("v_add_f32", Encoding::Vop2, &vop2, "v_add_f32_e64").is_err());
        assert!(canonicalize_llvm_mnemonic("v_add_f32", Encoding::Vop3, &vop2, "v_add_f32_e64").is_ok());
        assert!(canonicalize_llvm_mnemonic("v_add_f32", Encoding::Vop3, &vop2, "v_add_f32_e32").is_err());
        assert!(canonicalize_llvm_mnemonic("v_mad_legacy_f32", Encoding::Vop3, &vop2, "v_fma_legacy_f32").is_ok());
        assert!(canonicalize_llvm_mnemonic("v_add_f32", Encoding::Vop2, &vop2, "v_sub_f32_e32").is_err());

        assert_eq!(parse_asm_u64("16"), Some(16));
        assert_eq!(parse_asm_u64("0x10"), Some(16));
        assert_eq!(parse_asm_u64("0X1A"), Some(26));
        assert_eq!(parse_asm_i64("-0x20"), Some(-32));
        assert_eq!(parse_asm_i64("-12"), Some(-12));

        assert_eq!(normalize_wave_reg(32, "vcc_lo"), Some("vcc_lo"));
        assert_eq!(normalize_wave_reg(32, "vcc"), Some("vcc_lo"));
        assert_eq!(normalize_wave_reg(32, "exec_lo"), Some("exec_lo"));
        assert_eq!(normalize_wave_reg(32, "exec"), Some("exec_lo"));
        assert_eq!(normalize_wave_reg(64, "vcc"), Some("vcc"));
        assert_eq!(normalize_wave_reg(64, "exec"), Some("exec"));
        assert_eq!(normalize_wave_reg(64, "vcc_lo"), None);
    }

    #[test]
    fn offline_objdump_valid_batch_with_final_w_end_span_passes() {
        let w0 = witness_from_words(&[0xbfa0_0003], false);
        let w1 = witness_from_words(&[0xd54b_8100, 0x2402_02ff, 0x3f80_0000], false);
        let w2 = witness_from_words(&[0xf080_0f0a, 0x0000_0100, 0x0000_0002], false);
        let batch = [&w0, &w1, &w2];

        let asm = emit_batch_asm(&batch);
        assert!(asm.contains(".globl w_000000\nw_000000:\n.long 0xbfa00003\n"));
        assert!(asm.contains(".globl w_end\nw_end:\n"));

        let out = synthetic_objdump(
            &[("w_000000", 0x0), ("w_000001", 0x4), ("w_000002", 0x10), ("w_end", 0x1c)],
            &[
                "0000000000000000 <w_000000>:\n\ts_inst_prefetch 0x3 // 000000000000: BFA00003\n",
                "0000000000000004 <w_000001>:\n\tv_fma_f32 v0, -|0x3f800000|, v1, v0 clamp // 000000000004: D54B8100 240202FF 3F800000\n",
                "0000000000000010 <w_000002>:\n\timage_sample v[1:4], [v0, v2], s[0:7], s[0:3] dmask:0xf dim:SQ_RSRC_IMG_2D// 000000000010: F0800F0A 00000100 00000002\n",
            ],
        );
        let res = verify_objdump_batch(&out, &batch, 32);
        assert_eq!(res.compared, 3);
        assert_eq!(res.faulted, 0);
        assert!(res.issues.is_empty(), "unexpected issues: {:?}", res.issues);
    }

    #[test]
    fn offline_objdump_rejects_mutations_long_unknown_missing_dup_and_span_errors() {
        let w0 = witness_from_words(&[0x0600_0200], false);
        let w1 = witness_from_words(&[0xd54b_8000, 0x0402_02ff, 0x3f80_0000], false);
        let batch = [&w0, &w1];

        let mutated_op = synthetic_objdump(
            &[("w_000000", 0x0), ("w_000001", 0x4), ("w_end", 0x10)],
            &[
                "0000000000000000 <w_000000>:\n\tv_sub_f32_e32 v0, s0, v1 // 000000000000: 06000200\n",
                "0000000000000004 <w_000001>:\n\tv_fma_f32 v0, 0x3f800000, v1, v0 clamp // 000000000004: D54B8000 040202FF 3F800000\n",
            ],
        );
        let r_op = verify_objdump_batch(&mutated_op, &batch, 32);
        assert!(r_op.issues.iter().any(|i| i.code == "llvm_mnemonic_mismatch"));

        let mutated_mod = synthetic_objdump(
            &[("w_000000", 0x0), ("w_000001", 0x4), ("w_end", 0x10)],
            &[
                "0000000000000000 <w_000000>:\n\tv_add_f32_e32 v0, s0, v1 // 000000000000: 06000200\n",
                "0000000000000004 <w_000001>:\n\tv_fma_f32 v0, 0x3f800000, v1, v0 // 000000000004: D54B8000 040202FF 3F800000\n",
            ],
        );
        let r_mod = verify_objdump_batch(&mutated_mod, &batch, 32);
        assert!(r_mod.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"));

        let extra_unsupported_mod = synthetic_objdump(
            &[("w_000000", 0x0), ("w_000001", 0x4), ("w_end", 0x10)],
            &[
                "0000000000000000 <w_000000>:\n\tv_add_f32_e32 v0, s0, v1 bogus_mod:1 // 000000000000: 06000200\n",
                "0000000000000004 <w_000001>:\n\tv_fma_f32 v0, 0x3f800000, v1, v0 clamp // 000000000004: D54B8000 040202FF 3F800000\n",
            ],
        );
        let r_unsup = verify_objdump_batch(&extra_unsupported_mod, &batch, 32);
        assert!(r_unsup.issues.iter().any(|i| i.code == "llvm_unsupported_modifier"));

        let dot_long = synthetic_objdump(
            &[("w_000000", 0x0), ("w_000001", 0x4), ("w_end", 0x10)],
            &[
                "0000000000000000 <w_000000>:\n\t.long 0x06000200 // 000000000000: 06000200\n",
                "0000000000000004 <w_000001>:\n\tv_fma_f32 v0, 0x3f800000, v1, v0 clamp // 000000000004: D54B8000 040202FF 3F800000\n",
            ],
        );
        let r_long = verify_objdump_batch(&dot_long, &batch, 32);
        assert!(r_long.issues.iter().any(|i| i.code == "llvm_unrecognized_long"));

        let unknown_dis = synthetic_objdump(
            &[("w_000000", 0x0), ("w_000001", 0x4), ("w_end", 0x10)],
            &[
                "0000000000000000 <w_000000>:\n\t<unknown> // 000000000000: 06000200\n",
                "0000000000000004 <w_000001>:\n\tv_fma_f32 v0, 0x3f800000, v1, v0 clamp // 000000000004: D54B8000 040202FF 3F800000\n",
            ],
        );
        let r_unk = verify_objdump_batch(&unknown_dis, &batch, 32);
        assert!(r_unk.issues.iter().any(|i| i.code == "llvm_unknown_disasm"));

        let missing_w_end = synthetic_objdump(
            &[("w_000000", 0x0), ("w_000001", 0x4)],
            &[
                "0000000000000000 <w_000000>:\n\tv_add_f32_e32 v0, s0, v1 // 000000000000: 06000200\n",
                "0000000000000004 <w_000001>:\n\tv_fma_f32 v0, 0x3f800000, v1, v0 clamp // 000000000004: D54B8000 040202FF 3F800000\n",
            ],
        );
        let r_miss_sym = verify_objdump_batch(&missing_w_end, &batch, 32);
        assert!(r_miss_sym.issues.iter().any(|i| i.code == "llvm_missing_symbol"));

        let missing_label = synthetic_objdump(
            &[("w_000000", 0x0), ("w_000001", 0x4), ("w_end", 0x10)],
            &[
                "0000000000000000 <w_000000>:\n\tv_add_f32_e32 v0, s0, v1 // 000000000000: 06000200\n\tv_fma_f32 v0, 0x3f800000, v1, v0 clamp // 000000000004: D54B8000 040202FF 3F800000\n",
            ],
        );
        let r_miss_lbl = verify_objdump_batch(&missing_label, &batch, 32);
        assert!(r_miss_lbl.issues.iter().any(|i| i.code == "llvm_missing_label"));

        let dup_row = synthetic_objdump(
            &[("w_000000", 0x0), ("w_000001", 0x4), ("w_end", 0x10)],
            &[
                "0000000000000000 <w_000000>:\n\tv_add_f32_e32 v0, s0, v1 // 000000000000: 06000200\n\tv_add_f32_e32 v0, s0, v1 // 000000000000: 06000200\n",
                "0000000000000004 <w_000001>:\n\tv_fma_f32 v0, 0x3f800000, v1, v0 clamp // 000000000004: D54B8000 040202FF 3F800000\n",
            ],
        );
        let r_dup = verify_objdump_batch(&dup_row, &batch, 32);
        assert!(r_dup.issues.iter().any(|i| i.code == "llvm_split_instruction"));

        let bad_span = synthetic_objdump(
            &[("w_000000", 0x0), ("w_000001", 0x4), ("w_end", 0x0c)],
            &[
                "0000000000000000 <w_000000>:\n\tv_add_f32_e32 v0, s0, v1 // 000000000000: 06000200\n",
                "0000000000000004 <w_000001>:\n\tv_fma_f32 v0, 0x3f800000, v1, v0 clamp // 000000000004: D54B8000 040202FF 3F800000\n",
            ],
        );
        let r_span = verify_objdump_batch(&bad_span, &batch, 32);
        assert!(r_span.issues.iter().any(|i| i.code == "llvm_span_mismatch"));

        let bad_words = synthetic_objdump(
            &[("w_000000", 0x0), ("w_000001", 0x4), ("w_end", 0x10)],
            &[
                "0000000000000000 <w_000000>:\n\tv_add_f32_e32 v0, s0, v1 // 000000000000: 06000201\n",
                "0000000000000004 <w_000001>:\n\tv_fma_f32 v0, 0x3f800000, v1, v0 clamp // 000000000004: D54B8000 040202FF 3F800000\n",
            ],
        );
        let r_echo = verify_objdump_batch(&bad_words, &batch, 32);
        assert!(r_echo.issues.iter().any(|i| i.code == "llvm_word_echo_mismatch"));
    }

    #[test]
    fn offline_objdump_rejects_malformed_overflowing_and_duplicate_modifiers() {
        let buf_zero = witness_from_words(&[0xe030_0000, 0x8000_0000], false);
        let buf_glc = witness_from_words(&[0xe030_4000, 0x8000_0000], false);
        let img_dmask_f = witness_from_words(&[0xf080_0f08, 0x0000_0100], false);
        let img_dmask_0 = witness_from_words(&[0xf080_0008, 0x0000_0100], false);
        let dpp16 = witness_from_words(&[0x0600_02fa, 0xff00_0100], false);
        let sdwa = witness_from_words(&[0x0600_02f9, 0x0606_0600], false);
        let waitcnt = witness_from_words(&[0xbf8c_3f70], false);
        let depctr = witness_from_words(&[0xbfa3_0f13], false);
        let sendmsg = witness_from_words(&[0xbf90_0022], false);
        let ds_swz = witness_from_words(&[0xd8d4_801b, 0x0000_0000], false);

        let check_one = |w: &CellWitness, asm: &str| {
            let len = (w.words.len() as u64) * 4;
            let words_hex: String = w
                .words
                .iter()
                .map(|word| format!("{word:08X}"))
                .collect::<Vec<_>>()
                .join(" ");
            let block = format!("0000000000000000 <w_000000>:\n\t{asm} // 000000000000: {words_hex}\n");
            let out = synthetic_objdump(&[("w_000000", 0), ("w_end", len)], &[&block]);
            verify_objdump_batch(&out, &[w], 32)
        };

        let ok_buf = check_one(&buf_zero, "buffer_load_dword v0, off, s[0:3], 0");
        assert!(ok_buf.issues.is_empty(), "baseline buffer failed: {:?}", ok_buf.issues);
        let ok_swz = check_one(&ds_swz, "ds_swizzle_b32 v0, v0 offset:swizzle(QUAD_PERM,3,2,1,0)");
        assert!(ok_swz.issues.is_empty(), "baseline ds_swizzle failed: {:?}", ok_swz.issues);

        let r_mal_off = check_one(&buf_zero, "buffer_load_dword v0, off, s[0:3], 0 offset:garbage");
        assert!(r_mal_off.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"));

        let r_ovf_u16 = check_one(&buf_zero, "buffer_load_dword v0, off, s[0:3], 0 offset:65536");
        assert!(r_ovf_u16.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"));

        let r_ovf_12b = check_one(&buf_zero, "buffer_load_dword v0, off, s[0:3], 0 offset:4096");
        assert!(r_ovf_12b.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"));

        let r_dup_off = check_one(&buf_zero, "buffer_load_dword v0, off, s[0:3], 0 offset:0 offset:0");
        assert!(r_dup_off.issues.iter().any(|i| i.code == "llvm_duplicate_modifier"));

        let r_dup_off2 = check_one(&buf_zero, "buffer_load_dword v0, off, s[0:3], 0 offset:0 offset:4");
        assert!(r_dup_off2.issues.iter().any(|i| i.code == "llvm_duplicate_modifier"));

        let r_dup_glc = check_one(&buf_glc, "buffer_load_dword v0, off, s[0:3], 0 glc glc");
        assert!(r_dup_glc.issues.iter().any(|i| i.code == "llvm_duplicate_modifier"));

        let r_ovf_dmask = check_one(
            &img_dmask_0,
            "image_sample v[1:4], v0, s[0:7], s[0:3] dmask:0x100 dim:SQ_RSRC_IMG_2D",
        );
        assert!(r_ovf_dmask.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"));

        let r_ovf_dmask2 = check_one(
            &img_dmask_f,
            "image_sample v[1:4], v0, s[0:7], s[0:3] dmask:0x10f dim:SQ_RSRC_IMG_2D",
        );
        assert!(r_ovf_dmask2.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"));

        let r_mal_dmask = check_one(
            &img_dmask_0,
            "image_sample v[1:4], v0, s[0:7], s[0:3] dmask:garbage dim:SQ_RSRC_IMG_2D",
        );
        assert!(r_mal_dmask.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"));

        let r_dup_dmask = check_one(
            &img_dmask_f,
            "image_sample v[1:4], v0, s[0:7], s[0:3] dmask:0xf dmask:0xf dim:SQ_RSRC_IMG_2D",
        );
        assert!(r_dup_dmask.issues.iter().any(|i| i.code == "llvm_duplicate_modifier"));

        let r_dpp_rm_mal = check_one(
            &dpp16,
            "v_add_f32_dpp v0, v0, v1 quad_perm:[0,0,0,0] row_mask:garbage bank_mask:0xf",
        );
        assert!(r_dpp_rm_mal.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"));

        let r_dpp_rm_ovf = check_one(
            &dpp16,
            "v_add_f32_dpp v0, v0, v1 quad_perm:[0,0,0,0] row_mask:0x10f bank_mask:0xf",
        );
        assert!(r_dpp_rm_ovf.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"));

        let r_dpp_bc_mal = check_one(
            &dpp16,
            "v_add_f32_dpp v0, v0, v1 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf bound_ctrl:garbage",
        );
        assert!(r_dpp_bc_mal.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"));

        let r_sdwa_dup = check_one(
            &sdwa,
            "v_add_f32_sdwa v0, v0, v1 dst_sel:DWORD dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD",
        );
        assert!(r_sdwa_dup.issues.iter().any(|i| i.code == "llvm_duplicate_modifier"));

        let r_wc_dup = check_one(&waitcnt, "s_waitcnt vmcnt(0) vmcnt(0)");
        assert!(r_wc_dup.issues.iter().any(|i| i.code == "llvm_duplicate_modifier"));

        let r_dep_ovf = check_one(
            &depctr,
            "s_waitcnt_depctr depctr_va_vdst(16) depctr_vm_vsrc(4)",
        );
        assert!(r_dep_ovf.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"));

        let r_dep_dup = check_one(
            &depctr,
            "s_waitcnt_depctr depctr_va_vdst(0) depctr_va_vdst(0) depctr_vm_vsrc(4)",
        );
        assert!(r_dep_dup.issues.iter().any(|i| i.code == "llvm_duplicate_modifier"));

        let r_sm_extra = check_one(&sendmsg, "s_sendmsg sendmsg(MSG_GS, GS_OP_EMIT, 0, extra)");
        assert!(r_sm_extra.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"));

        let r_swz_bad = check_one(&ds_swz, "ds_swizzle_b32 v0, v0 offset:garbage");
        assert!(r_swz_bad.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"));
    }

    #[test]
    fn finalize_pipe_results_propagates_stderr_and_stdout_io_errors() {
        let ok_status = Command::new("/bin/true").status().expect("run /bin/true");
        let fail_status = Command::new("/bin/false").status().expect("run /bin/false");
        assert!(ok_status.success());
        assert!(!fail_status.success());

        let mc_err = finalize_pipe_results(
            ok_status,
            ok_status,
            Ok(()),
            Err(std::io::Error::other("mc stderr EIO")),
            Ok(String::new()),
            Ok("out".to_string()),
        );
        assert!(mc_err.unwrap_err().contains("read llvm-mc stderr: mc stderr EIO"));

        let od_err = finalize_pipe_results(
            ok_status,
            ok_status,
            Ok(()),
            Ok(String::new()),
            Err(std::io::Error::other("od stderr EIO")),
            Ok("out".to_string()),
        );
        assert!(od_err.unwrap_err().contains("read llvm-objdump stderr: od stderr EIO"));

        let out_err = finalize_pipe_results(
            ok_status,
            ok_status,
            Ok(()),
            Ok(String::new()),
            Ok(String::new()),
            Err(std::io::Error::other("od stdout EIO")),
        );
        assert!(out_err.unwrap_err().contains("read llvm-objdump stdout: od stdout EIO"));

        let fail_with_err = finalize_pipe_results(
            fail_status,
            ok_status,
            Ok(()),
            Err(std::io::Error::other("broken stderr")),
            Ok(String::new()),
            Ok(String::new()),
        );
        let msg = fail_with_err.unwrap_err();
        assert!(msg.contains("llvm-mc exited with") && msg.contains("broken stderr"));
    }

    #[test]
    fn real_host_llvm23_preflight_and_golden_batch_pass_and_reject_unexempt_vnop() {
        let llvm_dir = Path::new("/usr/bin");
        let ver = verify_llvm_preflight(llvm_dir).expect("host /usr/bin LLVM 23 preflight");
        assert!(ver.starts_with("23."), "expected LLVM 23.x, got {ver:?}");

        let golden_w32: &[&[u32]] = &[
            &[0xbfa0_0003],
            &[0xbf81_0000],
            &[0xbf8c_3f70],
            &[0xbfa3_0f13],
            &[0xbf90_0022],
            &[0xbf90_0009],
            &[0xb900_0001],
            &[0x8000_01ff, 0x1234_5678],
            &[0x0600_0200],
            &[0x0600_02f9, 0x0606_0600],
            &[0x0600_02fa, 0xff00_0100],
            &[0x0600_02e9, 0xde54_c100],
            &[0x3e00_02f5],
            &[0x4200_00f5, 0x4040_0000],
            &[0x7d84_0200],
            &[0xd54b_8100, 0x2402_02ff, 0x3f80_0000],
            &[0xd540_0006, 0x0402_aa0b],
            &[0xd541_0001, 0x0402_0200],
            &[0xe8a0_0000, 0x8000_0000],
            &[0xf080_0f0a, 0x0000_0100, 0x0000_0002],
        ];
        let golden_w64: &[&[u32]] = &[
            &[0xbfa0_0003],
            &[0x7d84_0200],
            &[0xd411_017e, 0x0002_0300],
            &[0xbf8c_ff7f],
        ];

        let mut census = IsaCensus::default();
        for &ws in golden_w32 {
            let w = witness_from_words(ws, false);
            census.witnesses.insert(w.key.clone(), w);
        }
        for &ws in golden_w64 {
            let w = witness_from_words(ws, true);
            census.witnesses.insert(w.key.clone(), w);
        }
        let expected_n = census.witnesses.len() as u64;
        let (sub, issues) = cross_check_witnesses(llvm_dir, &census);
        assert!(issues.is_empty(), "golden LLVM 23 issues: {issues:?}");
        assert_eq!(sub.status, GateStatus::Pass);
        assert!(sub.counts.balanced());
        assert_eq!(sub.counts.compared, expected_n);
        assert_eq!(sub.counts.faulted, 0);

        let mut bad_census = IsaCensus::default();
        let unexempt_vnop = CellWitness {
            key: CellKey {
                encoding: Encoding::Vop3,
                opcode: 0x180,
                wave: 32,
                word_len: 3,
                literal_pos: Some(4),
                nsa_dwords: 0,
                modifiers: String::new(),
            },
            name: Some("v_nop".to_string()),
            words: vec![0xd580_0000, 0x03fe_0100, 0x1234_5678],
            title_be: 1,
            digest_le: 2,
            byte_offset: 28,
            count: 1,
        };
        bad_census.witnesses.insert(unexempt_vnop.key.clone(), unexempt_vnop);
        let (bad_sub, bad_issues) = cross_check_witnesses(llvm_dir, &bad_census);
        assert_eq!(bad_sub.status, GateStatus::Fail);
        assert!(bad_issues.iter().any(|i| i.code == "llvm_split_instruction"));
    }

    #[test]
    fn offline_objdump_rejects_missing_hwreg_operand_on_sopk() {
        let w = witness_from_words(&[0xba80_0001, 0x0000_0000], true);
        let name = w.name.as_deref().expect("sopk name");
        assert_eq!(name, "s_setreg_imm32_b32");
        let missing_op_out = format!(
            "SYMBOL TABLE:\n0000000000000000 g .text 0000000000000000 w_000000\n0000000000000008 g .text 0000000000000000 w_end\n\nDisassembly of section .text:\n\n0000000000000000 <w_000000>:\n\ts_setreg_imm32_b32                                         // 000000000000: BA800001 00000000\n"
        );
        let res = verify_objdump_batch(&missing_op_out, &[&w], 32);
        assert!(
            res.issues.iter().any(|i| i.code == "llvm_modifier_mismatch"),
            "missing hwreg operand must fail closed: {:?}",
            res.issues
        );
    }

    #[test]
    #[ignore = "runs real LLVM 23.1.5 across all unique cells of the local corpus"]
    fn cross_check_entire_real_corpus_with_llvm23() {
        let path = crate::run::default_corpus();
        let data = std::fs::read(path).expect("read real corpus");
        let parsed = parse_corpus(&data, None).expect("parse real corpus");
        let records: Vec<(ShaderId, &[u8])> = parsed
            .shaders
            .iter()
            .map(|&(_, slice)| (ShaderId::from_container_bytes(slice).expect("id"), slice))
            .collect();
        let census = decode_corpus(&records, 6);
        let (sub, issues) = cross_check_witnesses(Path::new("/usr/bin"), &census);
        assert_eq!(census.programs, 19_064);
        assert_eq!(census.console_prologue_programs, 19_064);
        assert_eq!(census.console_prologue_insts, 38_128);
        assert_eq!(sub.status, GateStatus::Pass);
        assert!(sub.counts.balanced());
        assert_eq!(sub.counts.faulted, 0);
        assert!(issues.is_empty(), "{} LLVM cross-check issues: {issues:?}", issues.len());
    }
}
