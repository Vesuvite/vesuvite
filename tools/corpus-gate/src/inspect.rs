//! `corpus-gate inspect`: one shader through v2, with SPIR-V facts, exports and report triage.
use vesuvite_corpus_gate::budgets::count_select_bitcast;
use vesuvite_corpus_gate::cost;
use vesuvite_corpus_gate::inspect_profile;
use vesuvite_corpus_gate::map_diff;
use vesuvite_corpus_gate::source_map;
use vesuvite_shader::v2::source_map::MappedModule;
use vesuvite_corpus_gate::parity::{
    CliProfile, GateStatus, GuestScan, Issue, ParityReport, ProfileOverrides, Severity, ShaderId, SpirvScan, compiler_label, format_hex64,
};
use vesuvite_corpus_gate::run::selected_options;
use vesuvite_corpus_gate::spirv::{ModuleIndex, SpvScalar, SpvType, walk};
use vesuvite_shader::emit::{StaticSampler, UserData};
use vesuvite_shader::emit_spirv::{FloatContract, RootBinding, SpirvOptions, SpirvShader};
use vesuvite_shader::emit_spirv::types::{dec, storage};
use vesuvite_shader::v2::inspect::{Checkpoint, InspectRequest};
use vesuvite_shader::{
    CompilerProvenance, Container, FourCC, HwStage, LoopCap, SelectError, SelectFailure, Validation, native_programs, translate_selected_with,
};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufReader, ErrorKind, Read, Seek, SeekFrom, Write as _};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::time::Instant;

pub const USAGE: &str = "usage: corpus-gate inspect [--corpus <path>] <hash-or-prefix> [options]
       corpus-gate inspect --blob <container-file> [options]
       corpus-gate inspect --from-report <json> (--top-slow <n> | --top-size <n> | --failures) [--max-print <n>]
  <hash-or-prefix>           16-hex digest (container bytes 4..12) or title (BLAKE3) hash, or a unique hex prefix
  --blob <path>              inspect one standalone DXBC container file instead of a corpus lookup
  --compiler v2              accepted for compatibility; v2 is the only compiler (v1 has been retired)
  --width 32|64              host wave size, default 32
  --profile 00|07|0f|37|3f   00: bare defaults; 07: parity gate defaults for the width (default); 0f: live NV (07 + native_half);
                             37: live RADV (07 + ftz32 + preserve32 + 32_BIT_ONLY); 3f: target RADV (37 + native_half)
  --host-isa-rdna2-aco       enable RDNA2/ACO host-ISA lowering fact
  --float-contract exact|nv-observation  float emission contract, default exact (production NV selects nv-observation)
  --driver-floats none|casts|halves|all  what the device's compiler is taken to do with float to integer conversions and rounded halves, default none
  --robust-ssbo-loads [on|off]  D3 unguarded set-0 SSBO loads under pipeline robustness, default off (bare flag enables on)
  --cost                     static cost of the translated module: ops with helpers inlined per category, weighted SASS proxy (0.853 x weighted ops), blocks, S-1 key census
  --json                     with --cost: print only the cost model as one JSON object
  --spirv                   print the spirv-dis disassembly (structured summary when spirv-dis is missing)
  --export-spv <dir>         write <hash>.v2.spv (plus .dis with --spirv) into <dir>
  --dump-ir lift,opt,bind,wave  print the IR after these phases
  --trace-val vN[,vM...]     def-use cone and direct users of values (v/% prefix optional, repeatable)
  --trace-users vN[,vM...]   forward users of values (readers, Phi/Select arms, effects, branches) per dumped IR snapshot
  --depth <n>                trace depth of --trace-val, and of --trace-users (default 4)
  --reflection               print the raw stage-data rows, then the reflected ABI (user_data, root views, half views, constant reads, lds meetings, loop caps, samplers)
  --texel-groups             set-0 image/texel-buffer views per binding with numeric-type counts
  --disasm                  print the RDNA2 disassembly
  --thread-form-referee <n>  run a proven thread form against its wave form on the CPU under n seeds and print what they disagree in
  --timings                  print per-phase timings
  --emit-map <dir>           write <hash>.map (guest address, IR value and creating pass of every SPIR-V instruction; the file
                             documents its format) and <hash>.map.spv (the module with OpLine: line = guest address, column = IR value)
  --export-wave <dir>        write <hash>.wave.spv: the wave route's module, also for a program whose thread form is the one released
  --map-diff <hashA> <hashB> compare the float arithmetic behind one output of two shaders in final IR and SPIR-V, with the guest code of each step
  --slice position           with --map-diff: the slice, position export 0 (the default and only one)
  --opt-diff                 compile opt=ON vs opt=OFF and print wave route, status/refusal, SPIR-V, provenance and pass deltas
  --pass-profile             print per-phase and sorted per-pass timing table with final IR, SPIR-V and provenance summary
  --from-report <json>       rank a `corpus-gate check --json` report instead of compiling
  --failures                 report: error issues grouped by gate and code, plus failing gates
  --top-slow <n>             report: n slowest rows of the optional shaders[] array (ms)
  --top-size <n>             report: n largest rows of the optional shaders[] array (words)
  --max-print <n>            report: failure rows printed, default 60
Per-shader report rows are `\"shaders\": [{\"title_be\": hex16, \"wave\": 32, \"stage\": \"Ps\", \"words\": n, \"bytes\": n, \"ms\": f}]`.";

const SPIRV_DIS: &str = "spirv-dis";
const MAX_PRINT_DEFAULT: usize = 60;
const COMPILE_STACK: usize = 256 << 20;

const COMPILER: CompilerProvenance = CompilerProvenance::V2;

#[derive(Debug, PartialEq, Eq)]
enum Source {
    Hash(String),
    Blob(PathBuf),
}

pub struct CompileArgs {
    corpus: PathBuf,
    source: Source,
    width: u32,
    profile: CliProfile,
    host_isa_rdna2_aco: bool,
    timings: bool,
    spirv: bool,
    export: Option<PathBuf>,
    reflection: bool,
    texel_groups: bool,
    trace_users: Vec<u32>,
    users_depth: usize,
    request: InspectRequest,
    float_contract: FloatContract,
    robust_ssbo_loads: bool,
    driver_floats: vesuvite_shader::DriverFloats,
    cost: bool,
    json: bool,
    opt_diff: bool,
    pass_profile: bool,
    emit_map: Option<PathBuf>,
    export_wave: Option<PathBuf>,
    /// The second shader of `--map-diff`.
    map_diff: Option<String>,
}

pub struct ReportArgs {
    path: PathBuf,
    top_slow: Option<usize>,
    top_size: Option<usize>,
    failures: bool,
    max_print: usize,
}

pub enum Args {
    Compile(Box<CompileArgs>),
    Report(ReportArgs),
}

fn trace_id(flag: &str, token: &str) -> Result<u32, String> {
    let digits = token.trim().trim_start_matches(['v', '%']);
    digits.parse().map_err(|e| format!("{flag} {token:?}: {e}"))
}

const USERS_DEPTH_DEFAULT: usize = 4;

fn checkpoint(name: &str) -> Result<Checkpoint, String> {
    match name.trim() {
        "lift" => Ok(Checkpoint::Lift),
        "opt" => Ok(Checkpoint::Opt),
        "bind" => Ok(Checkpoint::Bind),
        "wave" => Ok(Checkpoint::Wave),
        other => Err(format!("--dump-ir takes lift,opt,bind,wave, got {other:?}")),
    }
}

fn count_arg(flag: &str, raw: &str) -> Result<usize, String> {
    match raw.parse::<usize>() {
        Ok(n) if n > 0 => Ok(n),
        Ok(_) => Err(format!("{flag} must be at least 1")),
        Err(e) => Err(format!("{flag}: {e}")),
    }
}

pub fn parse(args: &[String], default_corpus: &str) -> Result<Args, String> {
    let mut corpus: PathBuf = default_corpus.into();
    let (mut prefix, mut blob, mut report_path) = (String::new(), None::<PathBuf>, None::<PathBuf>);
    let (mut width, mut profile, mut host_isa_rdna2_aco, mut timings) = (32u32, CliProfile::P07, false, false);
    let (mut spirv, mut export) = (false, None::<PathBuf>);
    let mut request = InspectRequest::default();
    let (mut reflection, mut texel_groups, mut trace_users, mut users_depth) = (false, false, Vec::<u32>::new(), USERS_DEPTH_DEFAULT);
    let (mut top_slow, mut top_size, mut failures, mut max_print) = (None, None, false, None);
    let mut compile_flag = None::<String>;
    let mut driver_floats = vesuvite_shader::DriverFloats::NONE;
    let (mut float_contract, mut robust_ssbo_loads, mut cost, mut json) = (FloatContract::Exact, false, false, false);
    let (mut opt_diff, mut pass_profile) = (false, false);
    let mut export_wave = None::<PathBuf>;
    let (mut emit_map, mut map_diff, mut slice) = (None::<PathBuf>, None::<String>, None::<String>);
    let mut it = args.iter().peekable();
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--corpus" => corpus = value()?.into(),
            "--compiler" => match value()?.as_str() {
                "v2" => {}
                other => return Err(format!("--compiler only accepts v2 (v1 has been retired), got {other:?}")),
            },
            "--width" => {
                width = match value()?.as_str() {
                    "32" => 32,
                    "64" => 64,
                    other => return Err(format!("--width takes 32 or 64, got {other:?}")),
                }
            }
            "--profile" => profile = CliProfile::parse(flag, &value()?)?,
            "--host-isa-rdna2-aco" => host_isa_rdna2_aco = true,
            "--driver-floats" => driver_floats = vesuvite_corpus_gate::run::parse_driver_floats(flag, &value()?)?,
            "--float-contract" => float_contract = vesuvite_corpus_gate::run::parse_float_contract(flag, &value()?)?,
            "--robust-ssbo-loads" => {
                let is_hex_prefix = |s: &str| !s.is_empty() && s.len() <= 16 && s.bytes().all(|b| b.is_ascii_hexdigit());
                robust_ssbo_loads = match it.peek() {
                    Some(next) if matches!(next.as_str(), "on" | "off") => {
                        let v = it.next().expect("peeked value");
                        vesuvite_corpus_gate::run::parse_robust_ssbo_loads(flag, v)?
                    }
                    Some(next) if !next.starts_with('-') && (!prefix.is_empty() || blob.is_some() || !is_hex_prefix(next)) => {
                        let v = it.next().expect("peeked value");
                        vesuvite_corpus_gate::run::parse_robust_ssbo_loads(flag, v)?
                    }
                    _ => true,
                };
            }
            other if other.starts_with("--robust-ssbo-loads=") => {
                let v = other.strip_prefix("--robust-ssbo-loads=").expect("prefix");
                robust_ssbo_loads = vesuvite_corpus_gate::run::parse_robust_ssbo_loads("--robust-ssbo-loads", v)?;
            }
            "--cost" => cost = true,
            "--json" => json = true,
            "--dump-ir" => {
                for name in value()?.split(',') {
                    request.dump_stages.push(checkpoint(name)?);
                }
            }
            "--trace-val" => {
                for token in value()?.split(',') {
                    request.trace_vals.push(trace_id("--trace-val", token)?);
                }
            }
            "--trace-users" => {
                for token in value()?.split(',') {
                    trace_users.push(trace_id("--trace-users", token)?);
                }
            }
            "--reflection" => reflection = true,
            "--texel-groups" => texel_groups = true,
            "--depth" => {
                let depth: usize = value()?.parse().map_err(|e| format!("--depth: {e}"))?;
                request.trace_depth = depth;
                users_depth = depth;
            }
            "--disasm" => request.include_disasm = true,
            "--thread-form-referee" => request.referee_seeds = count_arg(flag, &value()?)? as u64,
            "--timings" => timings = true,
            "--opt-diff" => opt_diff = true,
            "--pass-profile" => pass_profile = true,
            "--spirv" => spirv = true,
            "--diff" => return Err("--diff compared v1 with v2 and v1 has been retired".to_string()),
            "--export-spv" => export = Some(value()?.into()),
            "--emit-map" => emit_map = Some(value()?.into()),
            "--export-wave" => export_wave = Some(value()?.into()),
            "--map-diff" => {
                if !prefix.is_empty() {
                    return Err("--map-diff takes both hashes itself: --map-diff <hashA> <hashB>".to_string());
                }
                prefix = value()?.to_ascii_lowercase();
                map_diff = Some(value()?.to_ascii_lowercase());
            }
            "--slice" => slice = Some(value()?),
            "--blob" => blob = Some(value()?.into()),
            "--from-report" => report_path = Some(value()?.into()),
            "--top-slow" => top_slow = Some(count_arg(flag, &value()?)?),
            "--top-size" => top_size = Some(count_arg(flag, &value()?)?),
            "--failures" => failures = true,
            "--max-print" => max_print = Some(count_arg(flag, &value()?)?),
            hash if !hash.starts_with('-') && prefix.is_empty() => prefix = hash.to_ascii_lowercase(),
            other => return Err(format!("unknown inspect option {other:?}")),
        }
        if flag.starts_with('-') && !matches!(flag.as_str(), "--from-report" | "--top-slow" | "--top-size" | "--failures" | "--max-print") {
            compile_flag.get_or_insert_with(|| flag.clone());
        }
    }
    let ranking = top_slow.is_some() || top_size.is_some() || failures || max_print.is_some();
    if let Some(path) = report_path {
        if let Some(flag) = compile_flag.or_else(|| (!prefix.is_empty()).then(|| prefix.clone())) {
            return Err(format!("--from-report ranks an existing report and cannot take {flag}"));
        }
        if top_slow.is_none() && top_size.is_none() && !failures {
            return Err("--from-report needs --top-slow <n>, --top-size <n> or --failures".to_string());
        }
        let max_print = max_print.unwrap_or(MAX_PRINT_DEFAULT);
        return Ok(Args::Report(ReportArgs { path, top_slow, top_size, failures, max_print }));
    }
    if ranking {
        return Err("--top-slow, --top-size, --failures and --max-print need --from-report <json>".to_string());
    }
    let source = match blob {
        Some(path) if prefix.is_empty() => Source::Blob(path),
        Some(_) => return Err("inspect takes either a hash or --blob, not both".to_string()),
        None if prefix.is_empty() || prefix.len() > 16 || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) => {
            return Err("inspect needs one hex hash or prefix of at most 16 digits, or --blob <file>".to_string());
        }
        None => Source::Hash(prefix),
    };
    match (slice.as_deref(), &map_diff) {
        (None | Some("position"), Some(_)) | (None, None) => {}
        (Some(_), None) => return Err("--slice names the slice of --map-diff".to_string()),
        (Some(other), _) => return Err(format!("--slice knows only position, got {other:?}")),
    }
    if json && !cost {
        return Err("--json prints the --cost model: pass --cost".to_string());
    }
    if json && (opt_diff || pass_profile) {
        return Err("--json prints only the --cost model and cannot be combined with --opt-diff or --pass-profile".to_string());
    }
    Ok(Args::Compile(Box::new(CompileArgs {
        corpus,
        source,
        width,
        profile,
        host_isa_rdna2_aco,
        timings,
        spirv,
        export,
        reflection,
        texel_groups,
        trace_users,
        users_depth,
        request,
        float_contract,
        robust_ssbo_loads,
        driver_floats,
        cost,
        json,
        opt_diff,
        pass_profile,
        emit_map,
        export_wave,
        map_diff,
    })))
}

/// Header-only scan: digests are container bytes 4..12, so no container is read until it matches.
fn digest_hits(path: &Path, prefix: &str) -> Result<Vec<(u64, u64, usize)>, String> {
    let io = |e: std::io::Error| format!("read corpus {}: {e}", path.display());
    let mut file = BufReader::with_capacity(1 << 16, File::open(path).map_err(io)?);
    let mut tag = [0u8; 8];
    file.read_exact(&mut tag).map_err(io)?;
    if &tag != b"VICPSHD1" {
        return Err("not a VICPSHD1 created-shaders corpus".to_string());
    }
    let (mut at, mut hits) = (8u64, Vec::<(u64, u64, usize)>::new());
    loop {
        let mut len = [0u8; 4];
        match file.read_exact(&mut len) {
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
            other => other.map_err(io)?,
        }
        let len = u32::from_le_bytes(len) as usize;
        let head = len.min(12);
        let mut bytes = [0u8; 12];
        if file.read_exact(&mut bytes[..head]).is_err() {
            break;
        }
        file.seek_relative((len - head) as i64).map_err(io)?;
        let digest = u64::from_le_bytes(bytes[4..12].try_into().expect("8 bytes"));
        if len >= 12 && format_hex64(digest).starts_with(prefix) && hits.iter().all(|h| h.0 != digest) {
            hits.push((digest, at + 4, len));
        }
        at += 4 + len as u64;
    }
    Ok(hits)
}

fn read_container(path: &Path, at: u64, len: usize) -> Result<Vec<u8>, String> {
    let io = |e: std::io::Error| format!("read corpus {}: {e}", path.display());
    let mut file = File::open(path).map_err(io)?;
    file.seek(SeekFrom::Start(at)).map_err(io)?;
    let mut bytes = vec![0u8; len];
    file.read_exact(&mut bytes).map_err(io)?;
    Ok(bytes)
}

/// The one container whose digest or, failing that, title hash starts with `prefix`.
fn locate(path: &Path, prefix: &str) -> Result<Vec<u8>, String> {
    let hits = digest_hits(path, prefix)?;
    if let [(_, at, len)] = hits[..] {
        return read_container(path, at, len);
    }
    if hits.len() > 1 {
        return Err(ambiguous(prefix, hits.iter().map(|h| h.0)));
    }
    let data = std::fs::read(path).map_err(|e| format!("read corpus {}: {e}", path.display()))?;
    let mut records = Vec::<&[u8]>::new();
    let mut off = 8;
    while off + 4 <= data.len() {
        let len = u32::from_le_bytes(data[off..off + 4].try_into().expect("4 bytes")) as usize;
        let Some(record) = data.get(off + 4..off + 4 + len) else { break };
        off += 4 + len;
        records.push(record);
    }
    let chunk = records.len().div_ceil(std::thread::available_parallelism().map_or(4, |n| n.get())).max(1);
    let mut found = std::thread::scope(|scope| {
        let workers: Vec<_> = records
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .filter_map(|&r| ShaderId::from_container_bytes(r).ok().map(|id| (id.title_be, r)))
                        .filter(|(title, _)| format_hex64(*title).starts_with(prefix))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        workers.into_iter().flat_map(|w| w.join().expect("title hash worker")).collect::<Vec<_>>()
    });
    found.sort_by_key(|f| f.0);
    found.dedup_by_key(|f| f.0);
    match found[..] {
        [(_, record)] => Ok(record.to_vec()),
        [] => Err(format!("no shader digest or title hash starts with {prefix:?} in {}", path.display())),
        _ => Err(ambiguous(prefix, found.iter().map(|f| f.0))),
    }
}

fn ambiguous(prefix: &str, ids: impl Iterator<Item = u64>) -> String {
    let mut all: Vec<String> = ids.map(format_hex64).collect();
    all.sort();
    let shown = all.iter().take(8).cloned().collect::<Vec<_>>().join(", ");
    format!("prefix {prefix:?} is ambiguous ({} matches: {shown}{})", all.len(), if all.len() > 8 { ", ..." } else { "" })
}

const REFUSAL_ROWS_PRINTED: usize = 50;

/// One shader the selected compiler did not translate: where it stopped and why.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RefusalRow {
    title_be: u64,
    digest_le: u64,
    width: u32,
    phase: String,
    offset: Option<usize>,
    obligation: String,
}

impl RefusalRow {
    fn text(&self) -> String {
        let at = self.offset.map_or_else(|| "-".to_string(), |o| format!("{o:#x}"));
        format!("{} {} w{} {} {at} {}", format_hex64(self.title_be), format_hex64(self.digest_le), self.width, self.phase, self.obligation)
    }
}

/// `(phase, offset, obligation)` of a failed translation: refusals as reported, decode errors by their `what`/`reason`.
fn classify(e: SelectError) -> (String, Option<usize>, String) {
    match e.error {
        SelectFailure::Refused { phase, offset, obligation } => (format!("{phase:?}"), offset, obligation.to_string()),
        SelectFailure::Input(vesuvite_shader::ShaderError::Unsupported { offset, what }) => ("Unsupported".into(), Some(offset), what.to_string()),
        SelectFailure::Input(vesuvite_shader::ShaderError::Isa { offset, reason }) => ("Isa".into(), Some(offset), reason.to_string()),
        error => ("Error".into(), None, SelectError { compiler: e.compiler, error }.to_string()),
    }
}

/// Every failing translation of `shaders` (digest, container) at `width`, in corpus order; a panicking worker retires so stuck thread-local modes never reach the next shader.
fn sweep_wave(shaders: &[(u64, &[u8])], base: SpirvOptions, compiler: CompilerProvenance, width: u32, jobs: usize) -> Result<Vec<RefusalRow>, String> {
    let options = selected_options(base, compiler, width)?;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let found = std::sync::Mutex::new(Vec::<(usize, RefusalRow)>::new());
    let provenance_err = std::sync::Mutex::new(None::<(usize, String)>);
    let work = |index: usize| -> bool {
        let (digest_le, container) = shaders[index];
        let title_be = ShaderId::from_container_bytes(container).map_or(0, |id| id.title_be);
        let row = |(phase, offset, obligation): (String, Option<usize>, String)| RefusalRow { title_be, digest_le, width, phase, offset, obligation };
        let (failure, prov, panicked) = match catch_unwind(AssertUnwindSafe(|| translate_selected_with(container, &options, Validation::Required))) {
            Ok(Ok(selected)) => match vesuvite_corpus_gate::run::check_selected_options_provenance(&selected, &options) {
                Ok(()) => (None, None, false),
                Err(e) => (None, Some(format!("provenance mismatch on wave {width} shader {digest_le:016x}: {e}")), false),
            },
            Ok(Err(e)) if e.compiler != compiler => (
                None,
                Some(format!(
                    "provenance mismatch on wave {width} shader {digest_le:016x}: selected {} but the failure came from {}: {e}",
                    compiler_label(compiler),
                    compiler_label(e.compiler),
                )),
                false,
            ),
            Ok(Err(e)) => (Some(row(classify(e))), None, false),
            Err(p) => {
                let text = p.downcast_ref::<&str>().map(|s| (*s).to_string()).or_else(|| p.downcast_ref::<String>().cloned());
                (Some(row(("Panic".into(), None, text.unwrap_or_else(|| "non-string panic payload".into())))), None, true)
            }
        };
        if let Some(msg) = prov {
            let mut slot = provenance_err.lock().expect("provenance lock");
            if slot.as_ref().is_none_or(|(prev, _)| index < *prev) {
                *slot = Some((index, msg));
            }
        }
        if let Some(r) = failure {
            found.lock().expect("sweep rows").push((index, r));
        }
        panicked
    };
    while next.load(Ordering::Relaxed) < shaders.len() {
        std::thread::scope(|scope| -> Result<(), String> {
            for _ in 0..jobs.clamp(1, shaders.len().max(1)) {
                let (next, work) = (&next, &work);
                std::thread::Builder::new()
                    .stack_size(COMPILE_STACK)
                    .spawn_scoped(scope, move || {
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            if index >= shaders.len() || work(index) {
                                break;
                            }
                        }
                    })
                    .map_err(|e| format!("spawn: {e}"))?;
            }
            Ok(())
        })?;
    }
    if let Some((_, msg)) = provenance_err.into_inner().expect("provenance lock") {
        return Err(msg);
    }
    let mut rows = found.into_inner().expect("sweep rows");
    rows.sort_by_key(|(index, _)| *index);
    Ok(rows.into_iter().map(|(_, r)| r).collect())
}

/// Counts and the first rows of the failures whose obligation contains `needle`.
fn render_refusals(needle: &str, header: &str, translations: usize, failures: &[RefusalRow]) -> String {
    let mut matching: Vec<&RefusalRow> = failures.iter().filter(|r| r.obligation.contains(needle)).collect();
    matching.sort_by_key(|r| (r.title_be, r.digest_le, r.width));
    let mut out = format!("{header}\ntranslations={translations} failures={} matching={}\n", failures.len(), matching.len());
    let shaders: std::collections::BTreeSet<u64> = matching.iter().map(|r| r.digest_le).collect();
    let _ = writeln!(out, "matching shaders={}", shaders.len());
    let mut by_obligation: BTreeMap<&str, usize> = BTreeMap::new();
    for r in &matching {
        *by_obligation.entry(&r.obligation).or_default() += 1;
    }
    let mut ranked: Vec<_> = by_obligation.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let _ = writeln!(out, "by obligation:");
    for (obligation, n) in ranked {
        let _ = writeln!(out, "  {n:>6}  {obligation}");
    }
    let _ = writeln!(out, "rows (title_be digest_le width phase offset obligation), first {} of {}:", matching.len().min(REFUSAL_ROWS_PRINTED), matching.len());
    for r in matching.iter().take(REFUSAL_ROWS_PRINTED) {
        let _ = writeln!(out, "  {}", r.text());
    }
    out
}

/// What `corpus-gate check --only-refusal` sweeps.
pub struct RefusalSweep<'a> {
    pub corpus: &'a Path,
    pub needle: &'a str,
    pub compiler: CompilerProvenance,
    pub waves: &'a [u32],
    pub jobs: usize,
    pub limit: Option<usize>,
    pub profile: CliProfile,
    pub host_isa_rdna2_aco: bool,
    pub float_contract: FloatContract,
    pub robust_ssbo_loads: bool,
}

/// Translates the first `limit` unique corpus shaders per wave and reports the failures whose obligation contains the needle; never certifies anything.
pub fn only_refusal(sweep: &RefusalSweep<'_>) -> Result<String, String> {
    let data = std::fs::read(sweep.corpus).map_err(|e| format!("read corpus {}: {e}", sweep.corpus.display()))?;
    let corpus = vesuvite_corpus_gate::run::parse_corpus(&data, sweep.limit)?;
    let mut failures = Vec::new();
    for &width in sweep.waves {
        let base = compile_base_options(width, sweep.profile, sweep.host_isa_rdna2_aco, sweep.float_contract, sweep.robust_ssbo_loads)?;
        failures.extend(sweep_wave(&corpus.shaders, base, sweep.compiler, width, sweep.jobs)?);
    }
    let header = format!(
        "only-refusal {:?}: compiler {} profile {} host-isa-rdna2-aco {} robust-ssbo-loads {} waves {:?} shaders {} (non-certifying)",
        sweep.needle,
        compiler_label(sweep.compiler),
        sweep.profile.label(),
        vesuvite_corpus_gate::run::robust_ssbo_loads_label(sweep.host_isa_rdna2_aco),
        vesuvite_corpus_gate::run::robust_ssbo_loads_label(sweep.robust_ssbo_loads),
        sweep.waves,
        corpus.shaders.len()
    );
    Ok(render_refusals(sweep.needle, &header, corpus.shaders.len() * sweep.waves.len(), &failures))
}

/// The container bytes and the file-name stem its exports use.
fn load_container(source: &Source, corpus: &Path) -> Result<(Vec<u8>, String), String> {
    match source {
        Source::Hash(prefix) => {
            let container = locate(corpus, prefix)?;
            let stem = ShaderId::from_container_bytes(&container).map_or_else(|_| prefix.clone(), |id| format_hex64(id.digest_le));
            Ok((container, stem))
        }
        Source::Blob(path) => {
            let bytes = std::fs::read(path).map_err(|e| format!("read blob {}: {e}", path.display()))?;
            if bytes.starts_with(b"VICPSHD1") {
                return Err(format!("{} is a VICPSHD1 corpus; pass it with --corpus and a hash", path.display()));
            }
            let stem = path.file_stem().map_or_else(|| "blob".to_string(), |s| s.to_string_lossy().into_owned());
            Ok((bytes, stem))
        }
    }
}

/// The parity gate's per-wave feature profile, applied exactly as `run_parity` applies it.
fn parity_options(width: u32) -> Result<SpirvOptions, String> {
    let config = crate::load_parity_config(&crate::resolve_parity_baseline_dir(None)?.join("parity-v1.json"))?;
    let profile = config.profile_for_wave(width).ok_or_else(|| format!("no parity profile for host wave {width}"))?;
    Ok(profile.spirv_options())
}

/// The base options a CLI profile selects: bare or parity defaults, then the profile's float overrides and the explicit contracts.
fn compile_base_options(
    width: u32,
    profile: CliProfile,
    host_isa_rdna2_aco: bool,
    float_contract: FloatContract,
    robust_ssbo_loads: bool,
) -> Result<SpirvOptions, String> {
    let base = if profile.uses_parity_base() { parity_options(width)? } else { crate::parity::base_options() };
    let base = ProfileOverrides::from_cli(profile, host_isa_rdna2_aco).apply(base);
    Ok(SpirvOptions { float_contract, robust_ssbo_loads, ..base })
}

/// The reflected ABI of one translation, exactly as the translator reports it.
#[derive(Debug, Default, Clone, PartialEq)]
struct Abi {
    user_data: Vec<UserData>,
    root_bindings: Vec<RootBinding>,
    half_views: Vec<(u8, u32)>,
    half_accesses: u32,
    constant_reads: Vec<(u8, u32, u32, u32)>,
    lds_meetings: [u32; 2],
    loop_caps: Vec<LoopCap>,
    samplers: Vec<[u32; 4]>,
    static_samplers: Vec<StaticSampler>,
}

impl Abi {
    fn of(shader: &SpirvShader, loop_caps: Vec<LoopCap>) -> Self {
        Self {
            user_data: shader.user_data.clone(),
            root_bindings: shader.root_bindings.clone(),
            half_views: shader.half_views.clone(),
            half_accesses: shader.half_accesses,
            constant_reads: shader.constant_reads.clone(),
            lds_meetings: shader.lds_meetings,
            loop_caps,
            samplers: shader.samplers.clone(),
            static_samplers: shader.static_samplers.clone(),
        }
    }

    /// One list per ABI field, one formatted line per entry; tuple fields print raw as `(a, b, ..)`.
    fn lists(&self) -> Vec<(&'static str, Vec<String>)> {
        let pairs = |v: &[(u8, u32)]| v.iter().map(|(a, b)| format!("({a}, {b})")).collect();
        vec![
            (
                "user_data",
                self.user_data.iter().map(|u| format!("index={} slot={} root={:?} dword={}", u.index, u.slot, u.root, u.dword)).collect(),
            ),
            ("root_bindings", self.root_bindings.iter().map(|b| format!("{:?} slot={}", b.kind, b.slot)).collect()),
            ("half_views", pairs(&self.half_views)),
            ("half_accesses", vec![self.half_accesses.to_string()]),
            ("constant_reads", self.constant_reads.iter().map(|(a, b, c, d)| format!("({a}, {b}, {c}, {d})")).collect()),
            ("lds_meetings", vec![format!("[{}, {}]", self.lds_meetings[0], self.lds_meetings[1])]),
            ("loop_caps", self.loop_caps.iter().map(|c| format!("offset={:#x} limit={}", c.offset, c.limit)).collect()),
            ("samplers", self.samplers.iter().map(|w| format!("{:08x} {:08x} {:08x} {:08x}", w[0], w[1], w[2], w[3])).collect()),
            ("static_samplers", self.static_samplers.iter().map(|s| format!("{s:?}")).collect()),
        ]
    }
}

struct Built {
    stage: HwStage,
    spirv: Vec<u32>,
    workgroup_size: Option<[u32; 3]>,
    required_subgroup_size: Option<u32>,
    abi: Abi,
}

enum Failure {
    Refused { phase: String, offset: Option<usize>, obligation: String },
    Provenance(String),
    Error(String),
    Panic,
}

impl Failure {
    fn of(e: SelectError) -> Self {
        match e.error {
            SelectFailure::Refused { phase, offset, obligation } => {
                Self::Refused { phase: format!("{phase:?}"), offset, obligation: obligation.to_string() }
            }
            error => Self::Error(SelectError { compiler: e.compiler, error }.to_string()),
        }
    }
}

struct Report {
    ms: f64,
    outcome: Result<Built, Failure>,
    facts: Option<Facts>,
    guest: GuestScan,
}

fn compile_one_with<F>(container: &[u8], base: SpirvOptions, width: u32, translate: &F) -> Report
where
    F: Fn(&[u8], &SpirvOptions) -> Result<vesuvite_shader::Selected, SelectError>,
{
    let guest = GuestScan::of_container(container);
    let options = match selected_options(base, COMPILER, width) {
        Ok(options) => options,
        Err(e) => return Report { ms: 0.0, outcome: Err(Failure::Error(e)), facts: None, guest },
    };
    let started = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(|| translate(container, &options)));
    let ms = started.elapsed().as_secs_f64() * 1e3;
    let outcome = match result {
        Ok(Ok(selected)) => match vesuvite_corpus_gate::run::check_selected_options_provenance(&selected, &options) {
            Ok(()) => {
                let shader = selected.translated.shader;
                Ok(Built {
                    stage: shader.stage,
                    workgroup_size: shader.workgroup_size,
                    required_subgroup_size: shader.required_subgroup_size,
                    abi: Abi::of(&shader, selected.loop_caps),
                    spirv: shader.spirv,
                })
            }
            Err(e) => Err(Failure::Provenance(e)),
        },
        Ok(Err(e)) if e.compiler != COMPILER => Err(Failure::Provenance(format!(
            "selected {} but the failure came from {}: {e}",
            compiler_label(COMPILER),
            compiler_label(e.compiler),
        ))),
        Ok(Err(e)) => Err(Failure::of(e)),
        Err(_) => Err(Failure::Panic),
    };
    let facts = outcome.as_ref().ok().map(|built| scan_spirv(&built.spirv));
    Report { ms, outcome, facts, guest }
}

/// A set-0 image or texel-buffer binding, structured for `--texel-groups`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TexelView {
    binding: u32,
    dim: u32,
    arrayed: bool,
    ms: bool,
    sampled: u32,
    numeric: String,
    format: u32,
    array: String,
}

impl TexelView {
    fn text(&self) -> String {
        format!(
            "{} dim={}{}{} sampled={} format={}{}",
            self.numeric,
            dim_name(self.dim),
            if self.arrayed { " arrayed" } else { "" },
            if self.ms { " ms" } else { "" },
            self.sampled,
            image_format_name(self.format),
            self.array
        )
    }
}

/// What the SPIR-V word stream itself declares.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct Facts {
    words: usize,
    spv: SpirvScan,
    selects: u64,
    bitcasts: u64,
    images: Vec<String>,
    exec_modes: Vec<String>,
    local_size: Option<[u32; 3]>,
    push_const_bytes: Option<u32>,
    set0: Vec<String>,
    views: Vec<TexelView>,
    index_error: Option<String>,
}

fn dim_name(dim: u32) -> String {
    match dim {
        0 => "1D".into(),
        1 => "2D".into(),
        2 => "3D".into(),
        3 => "Cube".into(),
        4 => "Rect".into(),
        5 => "Buffer".into(),
        6 => "SubpassData".into(),
        other => format!("dim#{other}"),
    }
}

fn image_format_name(format: u32) -> String {
    const NAMES: [&str; 42] = [
        "Unknown", "Rgba32f", "Rgba16f", "R32f", "Rgba8", "Rgba8Snorm", "Rg32f", "Rg16f", "R11fG11fB10f", "R16f", "Rgba16", "Rgb10A2",
        "Rg16", "Rg8", "R16", "R8", "Rgba16Snorm", "Rg16Snorm", "Rg8Snorm", "R16Snorm", "R8Snorm", "Rgba32i", "Rgba16i", "Rgba8i", "R32i",
        "Rg32i", "Rg16i", "Rg8i", "R16i", "R8i", "Rgba32ui", "Rgba16ui", "Rgba8ui", "R32ui", "Rgb10a2ui", "Rg32ui", "Rg16ui", "Rg8ui",
        "R16ui", "R8ui", "R64ui", "R64i",
    ];
    NAMES.get(format as usize).map_or_else(|| format!("fmt#{format}"), |s| (*s).to_string())
}

fn storage_name(class: u32) -> String {
    match class {
        storage::UNIFORM_CONSTANT => "UniformConstant".into(),
        storage::INPUT => "Input".into(),
        storage::UNIFORM => "Uniform".into(),
        storage::OUTPUT => "Output".into(),
        storage::WORKGROUP => "Workgroup".into(),
        storage::PRIVATE => "Private".into(),
        storage::FUNCTION => "Function".into(),
        storage::PUSH_CONSTANT => "PushConstant".into(),
        storage::IMAGE => "Image".into(),
        storage::STORAGE_BUFFER => "StorageBuffer".into(),
        storage::PHYSICAL_STORAGE_BUFFER => "PhysicalStorageBuffer".into(),
        other => format!("storage#{other}"),
    }
}

fn exec_mode_name(mode: u32) -> String {
    match mode {
        0 => "Invocations".into(),
        6 => "PixelCenterInteger".into(),
        7 => "OriginUpperLeft".into(),
        9 => "EarlyFragmentTests".into(),
        12 => "DepthReplacing".into(),
        14 => "DepthGreater".into(),
        15 => "DepthLess".into(),
        16 => "DepthUnchanged".into(),
        17 => "LocalSize".into(),
        22 => "Triangles".into(),
        26 => "OutputVertices".into(),
        29 => "OutputTriangleStrip".into(),
        35 => "SubgroupSize".into(),
        36 => "SubgroupsPerWorkgroup".into(),
        38 => "LocalSizeId".into(),
        4421 => "SubgroupUniformControlFlowKHR".into(),
        4459 => "DenormPreserve".into(),
        4460 => "DenormFlushToZero".into(),
        4461 => "SignedZeroInfNanPreserve".into(),
        4462 => "RoundingModeRTE".into(),
        4463 => "RoundingModeRTZ".into(),
        5027 => "StencilRefReplacingEXT".into(),
        5088 => "QuadDerivativesKHR".into(),
        5269 => "OutputLinesEXT".into(),
        5270 => "OutputPrimitivesEXT".into(),
        5289 => "DerivativeGroupQuadsNV".into(),
        5290 => "DerivativeGroupLinearNV".into(),
        5298 => "OutputTrianglesEXT".into(),
        5366 => "PixelInterlockOrderedEXT".into(),
        6023 => "MaximallyReconvergesKHR".into(),
        other => format!("mode#{other}"),
    }
}

fn scalar_name(index: &ModuleIndex<'_>, type_id: u32) -> String {
    match index.scalar_type(type_id) {
        Some(SpvScalar::Float(w)) => format!("f{w}"),
        Some(SpvScalar::Uint(w)) => format!("u{w}"),
        Some(SpvScalar::Sint(w)) => format!("i{w}"),
        None if matches!(index.type_of(type_id), Some(SpvType::Void)) => "void".into(),
        None => "?".into(),
    }
}

fn image_line(index: &ModuleIndex<'_>, id: u32, image: &vesuvite_corpus_gate::spirv::SpvImageType) -> String {
    let flags = format!("{}{}", if image.arrayed { " arrayed" } else { "" }, if image.multisampled { " ms" } else { "" });
    format!(
        "%{id} {} dim={}{flags} sampled={} format={}",
        scalar_name(index, image.sampled_type),
        dim_name(image.dim),
        image.sampled,
        image_format_name(image.format)
    )
}

/// An item without its leading `%id `: ids differ between compilers and only add diff noise.
fn without_id(item: &str) -> &str {
    item.strip_prefix('%').and_then(|rest| rest.split_once(' ')).map_or(item, |(_, tail)| tail)
}

/// Byte size of a block-layout type, `None` when a length or member is not a plain constant.
fn type_size(index: &ModuleIndex<'_>, id: u32, depth: u32) -> Option<u32> {
    if depth > 16 {
        return None;
    }
    Some(match index.type_of(id)? {
        SpvType::Int { width, .. } | SpvType::Float { width } => width / 8,
        SpvType::Bool => 4,
        SpvType::Vector { elem, count } => count * type_size(index, *elem, depth + 1)?,
        SpvType::Matrix { col_ty, cols } => cols * type_size(index, *col_ty, depth + 1)?,
        SpvType::Pointer { .. } => 8,
        SpvType::Array { elem, len_const } => {
            let stride = match index.decoration_literal(id, dec::ARRAY_STRIDE) {
                Some(stride) => stride,
                None => type_size(index, *elem, depth + 1)?,
            };
            index.const_u32(*len_const)? * stride
        }
        SpvType::Struct { fields } => {
            let mut end = 0u32;
            for (member, field) in fields.iter().enumerate() {
                let at = index.member_offset(id, member as u32).unwrap_or(end);
                end = end.max(at + type_size(index, *field, depth + 1)?);
            }
            end
        }
        _ => return None,
    })
}

fn descriptor_line(index: &ModuleIndex<'_>, var: &vesuvite_corpus_gate::spirv::SpvVariable, binding: u32) -> String {
    let Ok(unwrapped) = index.unwrap_descriptor_type(var.result_type) else {
        return format!("b{binding}: ?");
    };
    let kind = match index.type_of(unwrapped.leaf_type_id) {
        Some(SpvType::Image(image)) => format!("image {}", without_id(&image_line(index, unwrapped.leaf_type_id, image))),
        Some(SpvType::Sampler) => "sampler".to_string(),
        Some(SpvType::SampledImage { .. }) => "sampled-image".to_string(),
        Some(SpvType::Struct { .. }) => "struct".to_string(),
        Some(SpvType::AccelerationStructure) => "acceleration-structure".to_string(),
        _ => format!("type %{}", unwrapped.leaf_type_id),
    };
    let array = unwrapped
        .array_lengths
        .iter()
        .map(|len| len.map_or_else(|| "[]".to_string(), |n| format!("[{n}]")))
        .collect::<String>();
    format!("b{binding}: {} {kind}{array}", unwrapped.storage_class.map_or_else(|| "?".to_string(), storage_name))
}

fn scan_spirv(words: &[u32]) -> Facts {
    let mut facts = Facts { words: words.len(), spv: SpirvScan::of(words), ..Facts::default() };
    match count_select_bitcast(words) {
        Ok(counts) => (facts.selects, facts.bitcasts) = (counts.selects, counts.bitcasts),
        Err(e) => facts.index_error = Some(e),
    }
    let index = match ModuleIndex::build(words) {
        Ok(index) => index,
        Err(e) => {
            facts.index_error.get_or_insert_with(|| e.to_string());
            return facts;
        }
    };
    let mut images: Vec<_> = index.types.iter().filter_map(|(id, ty)| if let SpvType::Image(i) = ty { Some((*id, i)) } else { None }).collect();
    images.sort_by_key(|(id, _)| *id);
    facts.images = images.iter().map(|(id, image)| image_line(&index, *id, image)).collect();
    for mode in &index.execution_modes {
        let name = exec_mode_name(mode.mode);
        let operands = mode.operands.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
        facts.exec_modes.push(if operands.is_empty() { name } else { format!("{name}({operands})") });
        if let (17, [x, y, z]) = (mode.mode, &mode.operands[..]) {
            facts.local_size = Some([*x, *y, *z]);
        }
        if let (38, [x, y, z]) = (mode.mode, &mode.operands[..]) {
            facts.local_size = index.const_u32(*x).zip(index.const_u32(*y)).zip(index.const_u32(*z)).map(|((x, y), z)| [x, y, z]);
        }
    }
    let mut set0 = Vec::new();
    for var in index.global_variables() {
        match index.pointer_type(var.result_type) {
            Some((storage::PUSH_CONSTANT, pointee)) => {
                facts.push_const_bytes = facts.push_const_bytes.max(type_size(&index, pointee, 0));
            }
            _ => {}
        }
        if let (Some(0), Some(binding)) = (index.descriptor_set(var.id), index.binding(var.id)) {
            set0.push((binding, descriptor_line(&index, var, binding)));
            if let Some(view) = texel_view(&index, var, binding) {
                facts.views.push(view);
            }
        }
    }
    set0.sort();
    facts.set0 = set0.into_iter().map(|(_, line)| line).collect();
    facts.views.sort_by_key(|v| v.binding);
    facts
}

fn texel_view(index: &ModuleIndex<'_>, var: &vesuvite_corpus_gate::spirv::SpvVariable, binding: u32) -> Option<TexelView> {
    let unwrapped = index.unwrap_descriptor_type(var.result_type).ok()?;
    let Some(SpvType::Image(image)) = index.type_of(unwrapped.leaf_type_id) else { return None };
    let array = unwrapped.array_lengths.iter().map(|len| len.map_or_else(|| "[]".to_string(), |n| format!("[{n}]"))).collect::<String>();
    Some(TexelView {
        binding,
        dim: image.dim,
        arrayed: image.arrayed,
        ms: image.multisampled,
        sampled: image.sampled,
        numeric: scalar_name(index, image.sampled_type),
        format: image.format,
        array,
    })
}

struct Row {
    label: &'static str,
    text: String,
}

fn row(label: &'static str, text: impl Into<String>) -> Row {
    Row { label, text: text.into() }
}

fn numeric(label: &'static str, value: f64, decimals: usize) -> Row {
    Row { label, text: format!("{value:.decimals$}") }
}

fn status_short(report: &Report) -> &'static str {
    match &report.outcome {
        Ok(_) => "OK",
        Err(Failure::Refused { .. }) => "REFUSED",
        Err(Failure::Provenance(_)) => "PROVENANCE",
        Err(Failure::Error(_)) => "ERROR",
        Err(Failure::Panic) => "PANIC",
    }
}

fn status_detail(report: &Report) -> String {
    match &report.outcome {
        Ok(_) => "OK".to_string(),
        Err(Failure::Refused { phase, offset, obligation }) => {
            let at = offset.map_or_else(|| "-".to_string(), |o| format!("{o:#x}"));
            format!("REFUSED phase={phase} offset={at} obligation={obligation:?}")
        }
        Err(Failure::Provenance(e)) => format!("PROVENANCE {e}"),
        Err(Failure::Error(e)) => format!("ERROR {e}"),
        Err(Failure::Panic) => "PANIC the compiler panicked".to_string(),
    }
}

fn full_subgroups(built: &Built) -> String {
    match (built.required_subgroup_size, built.workgroup_size) {
        (None, _) => "n/a (no required_subgroup_size)".to_string(),
        (Some(_), None) => "n/a (no workgroup)".to_string(),
        (Some(req), Some(wg)) if req != 0 && wg[0] % req == 0 => format!("eligible (wg.x {} % {req} == 0)", wg[0]),
        (Some(req), Some(wg)) => format!("ineligible (wg.x {} % {req} != 0)", wg[0]),
    }
}

fn size_text(size: Option<[u32; 3]>) -> String {
    size.map_or_else(|| "none".to_string(), |s| format!("{}x{}x{}", s[0], s[1], s[2]))
}

fn yes_no(v: bool) -> String {
    if v { "yes" } else { "no" }.to_string()
}

/// One row per scalar fact.
fn fact_rows(report: &Report) -> Vec<Row> {
    let mut rows = vec![row("status", status_short(report)), numeric("time_ms", report.ms, 2)];
    let (Ok(built), Some(facts)) = (&report.outcome, &report.facts) else {
        return rows;
    };
    rows.push(row("stage", format!("{:?}", built.stage)));
    rows.push(numeric("spirv_words", facts.words as f64, 0));
    rows.push(numeric("spirv_bytes", (facts.words * 4) as f64, 0));
    rows.push(numeric("spirv_insns", facts.spv.spirv_insns as f64, 0));
    rows.push(row("float64_spv", yes_no(facts.spv.float64_types_and_caps())));
    rows.push(row("guest_f64", yes_no(report.guest.uses_f64)));
    rows.push(numeric("op_function_calls", facts.spv.op_function_calls as f64, 0));
    rows.push(numeric("rdna2_insns", report.guest.rdna2_insns as f64, 0));
    rows.push(match facts.spv.expansion(report.guest) {
        Some(x) => numeric("spirv_per_rdna2", x, 2),
        None => row("spirv_per_rdna2", "n/a"),
    });
    rows.push(numeric("OpSelect", facts.selects as f64, 0));
    rows.push(numeric("OpBitcast", facts.bitcasts as f64, 0));
    rows.push(numeric("image_types", facts.images.len() as f64, 0));
    rows.push(numeric("set0_bindings", facts.set0.len() as f64, 0));
    rows.push(match facts.push_const_bytes {
        Some(bytes) => numeric("push_const_bytes", f64::from(bytes), 0),
        None => row("push_const_bytes", "none"),
    });
    rows.push(numeric("user_data_dwords", built.abi.user_data.len() as f64, 0));
    rows.push(row("local_size", size_text(built.workgroup_size.or(facts.local_size))));
    rows.push(row("required_subgroup_size", built.required_subgroup_size.map_or_else(|| "none".to_string(), |s| s.to_string())));
    rows.push(row("full_subgroups", full_subgroups(built)));
    rows
}

fn fact_lists(report: &Report) -> Vec<(&'static str, Vec<String>)> {
    let Some(facts) = &report.facts else { return Vec::new() };
    vec![("exec_mode", facts.exec_modes.clone()), ("image", facts.images.clone()), ("set0", facts.set0.clone())]
}

fn render_single(report: &Report) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "== {} ==", compiler_label(COMPILER));
    let _ = writeln!(out, "status: {}", status_detail(report));
    for r in fact_rows(report).into_iter().skip(1) {
        let _ = writeln!(out, "{}: {}", r.label, r.text);
    }
    if let Some(e) = report.facts.as_ref().and_then(|f| f.index_error.as_ref()) {
        let _ = writeln!(out, "spirv_index_error: {e}");
    }
    for (name, items) in fact_lists(report) {
        for item in items {
            let _ = writeln!(out, "{name}: {item}");
        }
    }
    out
}

fn unavailable(out: &mut String, report: &Report) {
    let _ = writeln!(out, "{}: unavailable ({})", compiler_label(COMPILER), status_detail(report));
}

/// The reflected ABI, one line per entry of every field.
fn render_reflection(report: &Report) -> String {
    let mut out = String::from("== reflection ==\n");
    let Ok(built) = &report.outcome else {
        unavailable(&mut out, report);
        return out;
    };
    let _ = writeln!(out, "-- {} --", compiler_label(COMPILER));
    for (name, items) in built.abi.lists() {
        if items.is_empty() {
            let _ = writeln!(out, "{name}: (empty)");
        }
        for item in items {
            let _ = writeln!(out, "{name}: {item}");
        }
    }
    out
}

fn numeric_counts(views: &[TexelView]) -> String {
    ["f32", "u32", "i32"]
        .iter()
        .map(|n| format!("{n}={}", views.iter().filter(|v| v.numeric == *n).count()))
        .chain(std::iter::once(format!("other={}", views.iter().filter(|v| !["f32", "u32", "i32"].contains(&v.numeric.as_str())).count())))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Set-0 image and texel-buffer views per binding, then their count and numeric-type census.
fn render_texel_groups(report: &Report) -> String {
    let mut out = String::from("== texel groups ==\n");
    let Some(views) = report.facts.as_ref().filter(|_| report.outcome.is_ok()).map(|f| &f.views) else {
        unavailable(&mut out, report);
        return out;
    };
    let _ = writeln!(out, "-- {} --", compiler_label(COMPILER));
    for v in views {
        let _ = writeln!(out, "b{}: {}", v.binding, v.text());
    }
    let _ = writeln!(out, "bindings: {} numeric: {}", views.len(), numeric_counts(views));
    out
}

const TRACE_LINES: usize = 400;

/// What a placed value is to its readers: a `Phi`/`Select` arm, an effect operand, or a plain operand.
fn user_kind(l: &IrLine<'_>) -> &'static str {
    if l.effect {
        "effect"
    } else if l.op.starts_with("Phi(") {
        "phi-arm"
    } else if l.op.starts_with("Select {") {
        "select-arm"
    } else {
        "value"
    }
}

/// Depth-first walk over the transitive users of one value, each printed once, capped at `TRACE_LINES` lines.
struct UserWalk<'a, 'b> {
    users: &'b BTreeMap<u32, Vec<&'b IrLine<'a>>>,
    terms: &'b [(usize, Vec<u32>)],
    term_text: &'b [&'b str],
    depth: usize,
    seen: std::collections::BTreeSet<(bool, u32)>,
    printed: usize,
    dropped: usize,
    out: String,
}

impl UserWalk<'_, '_> {
    fn push(&mut self, level: usize, text: String) {
        if self.printed < TRACE_LINES {
            let _ = writeln!(self.out, "{}{text}", "  ".repeat(level));
            self.printed += 1;
        } else {
            self.dropped += 1;
        }
    }

    fn visit(&mut self, v: u32, level: usize) {
        for &u in self.users.get(&v).into_iter().flatten() {
            let first = self.seen.insert((u.effect, u.id));
            let body = u.text.chars().take(WEB_LINE).collect::<String>();
            self.push(level, format!("L{level} {} {}{}", ir_name(u), user_kind(u), if first { format!(" {body}") } else { " (seen)".to_string() }));
            if first && !u.effect && level < self.depth {
                self.visit(u.id, level + 1);
            }
        }
        for (i, (block, reads)) in self.terms.iter().enumerate() {
            if reads.contains(&v) {
                let text = self.term_text.get(i).copied().unwrap_or("-> ?");
                self.push(level, format!("L{level} b{block} branch {text}"));
            }
        }
    }
}

fn ir_name(l: &IrLine<'_>) -> String {
    format!("{}{}[b{}]", if l.effect { 'e' } else { 'v' }, l.id, l.block)
}

/// Forward users of each of `roots` in one IR dump: values, `Phi`/`Select` arms, effects and branch terminators, `depth` levels deep.
fn trace_users(ir: &str, roots: &[u32], depth: usize) -> String {
    let (lines, terms) = ir_lines(ir);
    let term_text: Vec<&str> = ir.lines().map(str::trim_start).filter(|l| l.starts_with("-> ")).collect();
    let mut users: BTreeMap<u32, Vec<&IrLine<'_>>> = BTreeMap::new();
    for l in &lines {
        for &r in &l.reads {
            let list = users.entry(r).or_default();
            if !list.iter().any(|u| (u.effect, u.id) == (l.effect, l.id)) {
                list.push(l);
            }
        }
    }
    let mut out = String::new();
    for &root in roots {
        let def = lines.iter().find(|l| !l.effect && l.id == root);
        let head = def.map_or_else(|| "not defined in this snapshot".to_string(), |l| format!("{} {}", ir_name(l), l.text.chars().take(WEB_LINE).collect::<String>()));
        let _ = writeln!(out, "users of v{root} (depth {depth}): {head}");
        let mut walk = UserWalk {
            users: &users,
            terms: &terms,
            term_text: &term_text,
            depth,
            seen: std::collections::BTreeSet::from([(false, root)]),
            printed: 0,
            dropped: 0,
            out: String::new(),
        };
        walk.visit(root, 1);
        out.push_str(&walk.out);
        if walk.dropped > 0 {
            let _ = writeln!(out, "  ... {} more lines (cap {TRACE_LINES})", walk.dropped);
        }
        if walk.printed == 0 {
            let _ = writeln!(out, "  (no readers)");
        }
    }
    out
}

fn le_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn opcode_name(opcode: u16) -> String {
    match opcode {
        5 => "OpName".into(),
        15 => "OpEntryPoint".into(),
        16 => "OpExecutionMode".into(),
        25 => "OpTypeImage".into(),
        43 => "OpConstant".into(),
        54 => "OpFunction".into(),
        59 => "OpVariable".into(),
        61 => "OpLoad".into(),
        62 => "OpStore".into(),
        65 => "OpAccessChain".into(),
        71 => "OpDecorate".into(),
        124 => "OpBitcast".into(),
        169 => "OpSelect".into(),
        247 => "OpSelectionMerge".into(),
        248 => "OpLabel".into(),
        249 => "OpBranch".into(),
        250 => "OpBranchConditional".into(),
        253 => "OpReturn".into(),
        other => format!("op#{other}"),
    }
}

/// What `--spirv` prints when `spirv-dis` cannot run: header, size and the busiest opcodes.
fn structural_summary(words: &[u32]) -> String {
    let insts = match walk(words) {
        Ok(insts) => insts,
        Err(e) => return format!("; malformed SPIR-V: {e}\n"),
    };
    let header = insts.header();
    let (major, minor) = header.version_major_minor();
    let mut histogram = BTreeMap::<u16, u64>::new();
    for inst in &insts {
        *histogram.entry(inst.opcode).or_default() += 1;
    }
    let mut busiest: Vec<_> = histogram.into_iter().collect();
    busiest.sort_by_key(|&(op, n)| (std::cmp::Reverse(n), op));
    let mut out = format!(
        "; SPIR-V {major}.{minor} generator={:#x} bound={} words={} instructions={}\n",
        header.generator,
        header.bound,
        words.len(),
        insts.len()
    );
    for (op, n) in busiest.into_iter().take(16) {
        let _ = writeln!(out, "; {n:>8} {}", opcode_name(op));
    }
    out
}

enum ToolError {
    Missing,
    Failed(String),
}

fn spirv_dis(words: &[u32]) -> Result<String, ToolError> {
    let mut child = match Command::new(SPIRV_DIS)
        .args(["--no-color", "--no-header", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(e) if e.kind() == ErrorKind::NotFound => return Err(ToolError::Missing),
        Err(e) => return Err(ToolError::Failed(format!("{SPIRV_DIS}: {e}"))),
    };
    let mut stdin = child.stdin.take().ok_or_else(|| ToolError::Failed("no stdin pipe".to_string()))?;
    let bytes = le_bytes(words);
    let output = std::thread::scope(|scope| {
        scope.spawn(move || {
            let _ = stdin.write_all(&bytes);
        });
        child.wait_with_output()
    })
    .map_err(|e| ToolError::Failed(format!("{SPIRV_DIS}: {e}")))?;
    if !output.status.success() {
        return Err(ToolError::Failed(format!("{SPIRV_DIS}: {}", String::from_utf8_lossy(&output.stderr).trim())));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// The disassembly text and whether it came from `spirv-dis` (`.dis` exports only keep the real one).
fn disassemble(words: &[u32]) -> (String, bool) {
    match spirv_dis(words) {
        Ok(text) => (text, true),
        Err(ToolError::Missing) => (format!("; {SPIRV_DIS} not found; structural summary\n{}", structural_summary(words)), false),
        Err(ToolError::Failed(e)) => (format!("; {e}; structural summary\n{}", structural_summary(words)), false),
    }
}

fn remove_if_exists(path: &Path) -> Result<(), String> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("remove stale {}: {e}", path.display())),
    }
}

fn provenance_error(report: &Report) -> Option<String> {
    match &report.outcome {
        Err(Failure::Provenance(msg)) => Some(format!("{} provenance mismatch: {msg}", compiler_label(COMPILER))),
        _ => None,
    }
}

fn export_path(dir: &Path, stem: &str) -> PathBuf {
    dir.join(format!("{stem}.{}.spv", compiler_label(COMPILER)))
}

fn clean_stale_exports(dir: &Path, stem: &str) -> Result<(), String> {
    let spv = export_path(dir, stem);
    remove_if_exists(&spv)?;
    remove_if_exists(&spv.with_extension("dis"))
}

fn write_exports(dir: &Path, stem: &str, report: &Report, dis: Option<&(String, bool)>) -> Result<String, String> {
    clean_stale_exports(dir, stem)?;
    let Ok(built) = &report.outcome else { return Ok(String::new()) };
    std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let spv = export_path(dir, stem);
    std::fs::write(&spv, le_bytes(&built.spirv)).map_err(|e| format!("write {}: {e}", spv.display()))?;
    let mut out = format!("wrote {}\n", spv.display());
    if let Some((text, true)) = dis {
        let path = spv.with_extension("dis");
        std::fs::write(&path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
        let _ = writeln!(out, "wrote {}", path.display());
    }
    Ok(out)
}

fn native_program(container: &[u8]) -> Result<vesuvite_shader::NativeProgram, String> {
    let parsed = Container::parse(container).map_err(|e| format!("container: {e}"))?;
    let dxil = parsed.part(FourCC::DXIL).ok_or("container has no DXIL part")?;
    native_programs(dxil.data)
        .map_err(|e| format!("native_programs: {e}"))?
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
        .ok_or_else(|| "no Vs/Ps/Cs/Ms native program in the container".to_string())
}

/// v2's phase report: IR dumps, traces, disassembly and timings.
fn v2_detail(container: &[u8], base: SpirvOptions, c: &CompileArgs) -> Result<String, String> {
    let options = selected_options(base, CompilerProvenance::V2, c.width)?;
    let report = catch_unwind(AssertUnwindSafe(|| vesuvite_shader::v2_inspect_selected(container, &options, &c.request)))
        .map_err(|_| "v2 panicked while inspecting".to_string())?
        .map_err(|e| format!("v2_inspect_selected: {e:?}"))?;
    Ok(report.render(c.timings))
}

/// The raw stage-data rows of a program, one line each; independent of either compiler's outcome.
fn render_stage_data(io: &vesuvite_shader::StageIo) -> String {
    use vesuvite_shader::StageIo;
    let param = |p: u8| if p & 0x80 != 0 { format!("{p:#x}") } else { p.to_string() };
    let output = |stage: &str, o: &vesuvite_shader::VsOutput| {
        format!("stage_data: {stage} output row={} param={} usage={:?} fp16={} pack2={}\n", o.row, param(o.param), o.usage, o.fp16, o.pack2)
    };
    let mut out = String::new();
    match io {
        StageIo::None => out.push_str("stage_data: none\n"),
        StageIo::Vs { inputs, outputs, fetch_sgpr } => {
            let _ = writeln!(out, "stage_data: vs fetch_sgpr={fetch_sgpr:?} inputs={} outputs={}", inputs.len(), outputs.len());
            outputs.iter().for_each(|o| out.push_str(&output("vs", o)));
        }
        StageIo::Ps { inputs, input_addr, db_shader_control, patches } => {
            let _ = writeln!(out, "stage_data: ps input_addr={input_addr:#x} db_shader_control={db_shader_control:#x} patches={} inputs={}", patches.len(), inputs.len());
            for i in inputs {
                let _ = writeln!(
                    out,
                    "stage_data: ps input attr={} row={} row2={} mask={:#x} usage={:?} flat={} fp16={} pack2={}",
                    i.attr, i.row, i.row2, i.mask, i.usage, i.flat, i.fp16, i.pack2
                );
            }
        }
        StageIo::Cs(cs) => {
            let _ = writeln!(out, "stage_data: cs threads={:?} rsrc2={:#x}", cs.threads, cs.rsrc2);
        }
        StageIo::Ms(ms) => {
            let _ = writeln!(out, "stage_data: ms threads={} max_vertices={} max_primitives={} outputs={}", ms.threads, ms.max_vertices, ms.max_primitives, ms.outputs.len());
            ms.outputs.iter().for_each(|o| out.push_str(&output("ms", o)));
        }
    }
    out
}

/// The stage-data section of `--reflection`, printed even when a compiler refuses.
fn stage_data_section(container: &[u8]) -> String {
    let mut out = String::from("== stage data ==\n");
    match native_program(container) {
        Ok(p) => out.push_str(&render_stage_data(&p.io)),
        Err(e) => {
            let _ = writeln!(out, "unavailable: {e}");
        }
    }
    out
}

const WEB_PRINT: usize = 24;
const WEB_LINE: usize = 240;

/// One placed IR line of a `format_module` dump.
struct IrLine<'a> {
    id: u32,
    effect: bool,
    block: usize,
    text: &'a str,
    op: &'a str,
    reads: Vec<u32>,
}

/// Value ids a dumped op reads: `Args` up to `len`, `lanes`/`guard` masks, never `EffectId` order links.
fn ir_reads(text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let mut rest = text;
    let number = |s: &str| -> Option<(u32, usize)> {
        let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
        s[..end].parse().ok().map(|n| (n, end))
    };
    while !rest.is_empty() {
        let next = ["Args { len: ", "EffectId(ValueId(", "ValueId(", "lanes=v", "guard=v"]
            .iter()
            .filter_map(|p| rest.find(p).map(|at| (at, *p)))
            .min_by_key(|&(at, p)| (at, std::cmp::Reverse(p.len())));
        let Some((at, pat)) = next else { break };
        rest = &rest[at + pat.len()..];
        match pat {
            "Args { len: " => {
                let Some((len, used)) = number(rest) else { continue };
                rest = &rest[used..];
                let Some(close) = rest.find(']') else { break };
                let ids = &rest[..close];
                out.extend(ids.split("ValueId(").skip(1).take(len as usize).filter_map(|s| number(s).map(|n| n.0)));
                rest = &rest[close..];
            }
            "EffectId(ValueId(" => {}
            _ => {
                if let Some((n, used)) = number(rest) {
                    out.push(n);
                    rest = &rest[used..];
                }
            }
        }
    }
    out
}

/// The placed values and effects of a dump, and each block's terminator reads.
fn ir_lines(ir: &str) -> (Vec<IrLine<'_>>, Vec<(usize, Vec<u32>)>) {
    let (mut lines, mut terms, mut block) = (Vec::new(), Vec::new(), 0usize);
    for raw in ir.lines() {
        if let Some(head) = raw.strip_prefix('b') {
            block = head.split(' ').next().and_then(|b| b.parse().ok()).unwrap_or(block);
            continue;
        }
        let text = raw.trim_start();
        if let Some(t) = text.strip_prefix("-> ") {
            let reads = t.split(['v', ' ', ']', '[', ':', '?']).skip(1).filter_map(|s| s.parse().ok()).collect();
            terms.push((block, if t.starts_with("if ") || t.starts_with("switch ") { reads } else { Vec::new() }));
            continue;
        }
        let effect = text.starts_with('e');
        let Some(id) = text[1..].split([' ', '[']).next().and_then(|s| s.parse().ok()) else { continue };
        let op = if effect { text } else { text.split_once(" = ").map_or(text, |p| p.1) };
        let op = op.rsplit_once(" @0x").map_or(op, |p| p.0);
        lines.push(IrLine { id, effect, block, text, op, reads: ir_reads(op) });
    }
    (lines, terms)
}

/// Covered user data dwords of `layout`, as `[a..b)` ranges.
fn layout_ranges(layout: &[vesuvite_shader::RootParam]) -> Vec<(u32, u32)> {
    let mut r: Vec<(u32, u32)> = layout.iter().filter(|p| p.sgprs > 0).map(|p| (u32::from(p.user_data), u32::from(p.user_data) + p.sgprs)).collect();
    r.sort_unstable();
    r.dedup();
    r
}

const PC_AS_DATA: &str = "program counter read as data";
const USER_OUTSIDE: &str = "user data dword outside the root layout";

/// Whether dumped op `op` roots `obligation`: `Sys(Pc)` for a PC read, a user SGPR outside a non-empty layout for
/// an unlaid user dword, else a deferred `Refused` of exactly that obligation; `Some` holds the layout note.
fn refusal_root(op: &str, obligation: &str, laid: &[(u32, u32)]) -> Option<String> {
    if obligation == PC_AS_DATA {
        return op.starts_with("Sys(Pc(").then(String::new);
    }
    if obligation == USER_OUTSIDE {
        let n: u32 = op.strip_prefix("Input(UserSgpr(")?.split(')').next()?.parse().ok()?;
        let outside = !laid.is_empty() && !laid.iter().any(|&(a, b)| (a..b).contains(&n));
        let ranges: Vec<String> = laid.iter().map(|(a, b)| format!("[{a}..{b})")).collect();
        return outside.then(|| format!(" UserSgpr({n}) outside layout dwords {}", ranges.join(" ")));
    }
    let laid_note = || {
        let ranges: Vec<String> = laid.iter().map(|(a, b)| format!("[{a}..{b})")).collect();
        format!(" layout dwords {}", ranges.join(" "))
    };
    (op.strip_prefix("Refused(\"")?.split_once("\")")?.0 == obligation).then(laid_note)
}

/// Per root of `obligation`: its def and guest offset, then the `Phi`/`Select` merges, effects and branches its data web reaches, nearest first.
fn refusal_web(ir: &str, obligation: &str, laid: &[(u32, u32)]) -> String {
    let (lines, terms) = ir_lines(ir);
    let by_id: BTreeMap<u32, &IrLine<'_>> = lines.iter().filter(|l| !l.effect).map(|l| (l.id, l)).collect();
    let mut users: BTreeMap<u32, Vec<&IrLine<'_>>> = BTreeMap::new();
    for l in &lines {
        for &r in &l.reads {
            users.entry(r).or_default().push(l);
        }
    }
    let name = |l: &IrLine<'_>| format!("{}{}[b{}]", if l.effect { 'e' } else { 'v' }, l.id, l.block);
    let cut = |s: &str| s.chars().take(WEB_LINE).collect::<String>();
    let roots: Vec<(&IrLine<'_>, String)> = lines.iter().filter(|l| !l.effect).filter_map(|l| refusal_root(l.op, obligation, laid).map(|why| (l, why))).collect();
    let mut out = String::new();
    let _ = writeln!(out, "refusal web of {obligation:?}: roots={}", roots.len());
    for (root, why) in roots.iter().take(WEB_PRINT) {
        let mut web = std::collections::BTreeSet::from([root.id]);
        let mut order = vec![root.id];
        let mut sinks: Vec<&IrLine<'_>> = Vec::new();
        let mut i = 0;
        while let Some(&v) = order.get(i) {
            i += 1;
            for &u in users.get(&v).into_iter().flatten() {
                if u.effect {
                    if !sinks.iter().any(|s| s.id == u.id) {
                        sinks.push(u);
                    }
                } else if web.insert(u.id) {
                    order.push(u.id);
                }
            }
        }
        let merges: Vec<&IrLine<'_>> = order.iter().filter_map(|v| by_id.get(v).copied()).filter(|l| l.op.starts_with("Phi(") || l.op.starts_with("Select {")).collect();
        let branches: Vec<String> = terms.iter().filter(|(_, r)| r.iter().any(|v| web.contains(v))).map(|(b, _)| format!("b{b}")).collect();
        let readers: Vec<String> = users.get(&root.id).into_iter().flatten().map(|u| name(u)).collect();
        let _ = writeln!(out, "root {}{why}
  readers: [{}]", cut(root.text), readers.join(", "));
        let _ = writeln!(out, "  web={} merges={} effect_readers={} branch_readers={}", web.len(), merges.len(), sinks.len(), branches.len());
        for l in merges.iter().take(WEB_PRINT) {
            let carried: Vec<String> = l.reads.iter().filter(|r| web.contains(r)).map(|r| format!("v{r}")).collect();
            let readers: Vec<String> = users.get(&l.id).into_iter().flatten().map(|u| name(u)).collect();
            let _ = writeln!(out, "  merge [b{}] {}
    web operands: [{}] readers: [{}]", l.block, cut(l.text), carried.join(", "), readers.join(", "));
        }
        for l in sinks.iter().take(WEB_PRINT) {
            let carried: Vec<String> = l.reads.iter().filter(|r| web.contains(r)).map(|r| format!("v{r}")).collect();
            let _ = writeln!(out, "  effect [b{}] reads [{}]: {}", l.block, carried.join(", "), cut(l.text));
        }
        if !branches.is_empty() {
            let _ = writeln!(out, "  branch terminators: [{}]", branches.join(", "));
        }
    }
    out
}

/// The obligation of a refusal a deferred root may explain; lift-phase obligations can survive opt.
fn web_obligation(r: &Report) -> Option<&str> {
    match &r.outcome {
        Err(Failure::Refused { phase, obligation, .. }) if phase == "Lift" || [PC_AS_DATA, USER_OUTSIDE].contains(&obligation.as_str()) => Some(obligation),
        _ => None,
    }
}

/// The refusal web of v2's last IR snapshot before it refused.
fn refusal_detail(container: &[u8], base: SpirvOptions, c: &CompileArgs, obligation: &str) -> Result<String, String> {
    let native = native_program(container)?;
    let options = selected_options(base, CompilerProvenance::V2, c.width)?;
    let req = InspectRequest { dump_stages: vec![Checkpoint::Lift, Checkpoint::Opt, Checkpoint::Bind, Checkpoint::Wave], ..InspectRequest::default() };
    let report = catch_unwind(AssertUnwindSafe(|| vesuvite_shader::v2_inspect_selected(container, &options, &req)))
        .map_err(|_| "v2 panicked while inspecting".to_string())?
        .map_err(|e| format!("v2_inspect_selected: {e:?}"))?;
    let Some(last) = report.snapshots.iter().rev().find(|s| s.dumped) else {
        return Err("no IR snapshot before the refusal".to_string());
    };
    Ok(format!("snapshot {:?}\n{}", last.at, refusal_web(&last.ir, obligation, &layout_ranges(&native.layout))))
}

/// `--trace-users` over v2's IR: every `--dump-ir` snapshot, else the last snapshot v2 reached.
fn users_detail(container: &[u8], base: SpirvOptions, c: &CompileArgs) -> Result<String, String> {
    let options = selected_options(base, CompilerProvenance::V2, c.width)?;
    let explicit = !c.request.dump_stages.is_empty();
    let dump_stages = if explicit { c.request.dump_stages.clone() } else { vec![Checkpoint::Lift, Checkpoint::Opt, Checkpoint::Bind, Checkpoint::Wave] };
    let req = InspectRequest { dump_stages, ..InspectRequest::default() };
    let report = catch_unwind(AssertUnwindSafe(|| vesuvite_shader::v2_inspect_selected(container, &options, &req)))
        .map_err(|_| "v2 panicked while inspecting".to_string())?
        .map_err(|e| format!("v2_inspect_selected: {e:?}"))?;
    let dumped: Vec<_> = report.snapshots.iter().filter(|s| s.dumped).collect();
    let chosen = if explicit { &dumped[..] } else { &dumped[dumped.len().saturating_sub(1)..] };
    if chosen.is_empty() {
        return Err("no IR snapshot was reached".to_string());
    }
    let mut out = String::new();
    for s in chosen {
        let _ = writeln!(out, "snapshot {:?}", s.at);
        out.push_str(&trace_users(&s.ir, &c.trace_users, c.users_depth));
    }
    Ok(out)
}

fn on_big_stack<T: Send>(work: impl FnOnce() -> T + Send) -> Result<T, String> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(COMPILE_STACK)
            .spawn_scoped(scope, work)
            .map_err(|e| format!("spawn: {e}"))?
            .join()
            .map_err(|_| "inspect worker panicked".to_string())
    })
}

fn cost_of(report: &Report) -> Result<cost::CostReport, String> {
    let built = report.outcome.as_ref().map_err(|_| "no SPIR-V: the translation failed".to_string())?;
    let index = ModuleIndex::build(&built.spirv).map_err(|e| format!("malformed SPIR-V: {e}"))?;
    cost::analyze(&index, true)
}

fn cost_section(report: &Report) -> String {
    let name = compiler_label(COMPILER);
    match cost_of(report) {
        Ok(model) => model.render(name),
        Err(e) => format!("== cost {name}: unavailable: {e} ==\n"),
    }
}

fn cost_json(report: &Report) -> Result<String, String> {
    let name = compiler_label(COMPILER);
    let value = match cost_of(report) {
        Ok(model) => serde_json::json!({"compiler": name, "cost": model.to_json()}),
        Err(e) => serde_json::json!({"compiler": name, "error": e}),
    };
    serde_json::to_string_pretty(&value).map(|mut s| {
        s.push('\n');
        s
    }).map_err(|e| format!("cost json: {e}"))
}

fn run_compile(c: &CompileArgs) -> Result<String, String> {
    run_compile_with(c, |container, options| translate_selected_with(container, options, Validation::Required))
}

fn push_section(out: &mut String, title: &str, section: Option<Result<String, String>>) {
    let Some(section) = section else { return };
    let _ = writeln!(out, "== {title} ==");
    match section {
        Ok(text) => out.push_str(&text),
        Err(e) => {
            let _ = writeln!(out, "unavailable: {e}");
        }
    }
}

fn shader_header_meta(container: &[u8], c: &CompileArgs) -> inspect_profile::ShaderHeaderMeta {
    let (digest_hex, title_hex) = match ShaderId::from_container_bytes(container) {
        Ok(id) => (format_hex64(id.digest_le), format_hex64(id.title_be)),
        Err(_) => ("?".to_string(), "?".to_string()),
    };
    inspect_profile::ShaderHeaderMeta {
        digest_hex,
        title_hex,
        host_width: c.width,
        profile_label: c.profile.label().to_string(),
        float_contract_label: vesuvite_corpus_gate::run::float_contract_label(c.float_contract),
        robust_ssbo_loads: c.robust_ssbo_loads,
        host_isa_rdna2_aco: c.host_isa_rdna2_aco,
    }
}

fn run_opt_diff_or_pass_profile(container: &[u8], base: SpirvOptions, c: &CompileArgs) -> Result<String, String> {
    let opts_on = selected_options(SpirvOptions { disable_opt: false, ..base }, COMPILER, c.width)?;
    let opts_off = c
        .opt_diff
        .then(|| selected_options(SpirvOptions { disable_opt: true, ..base }, COMPILER, c.width))
        .transpose()?;
    let (opt_on, opt_off) = on_big_stack(|| {
        let on = inspect_profile::capture_shader_run(container, &opts_on);
        let off = opts_off.as_ref().map(|o| inspect_profile::capture_shader_run(container, o));
        (on, off)
    })?;
    let opt_on = opt_on?;
    let opt_off = opt_off.transpose()?;
    let header = shader_header_meta(container, c);
    let mut out = String::new();
    if let Some(opt_off) = opt_off {
        out.push_str(&inspect_profile::render_opt_diff(&inspect_profile::OptDiffReport {
            header: header.clone(),
            opt_on: opt_on.clone(),
            opt_off,
        }));
    }
    if c.pass_profile {
        out.push_str(&inspect_profile::render_pass_profile(&header, &opt_on));
    }
    Ok(out)
}

fn run_compile_with<F>(c: &CompileArgs, translate: F) -> Result<String, String>
where
    F: Fn(&[u8], &SpirvOptions) -> Result<vesuvite_shader::Selected, SelectError> + Send + Sync,
{
    let (container, stem) = load_container(&c.source, &c.corpus)?;
    let base = SpirvOptions { driver_floats: c.driver_floats, ..compile_base_options(c.width, c.profile, c.host_isa_rdna2_aco, c.float_contract, c.robust_ssbo_loads)? };
    if let Some(other) = &c.map_diff {
        return run_map_diff(&container, other, base, c);
    }
    let has_standard_extras = c.cost
        || c.spirv
        || c.export.is_some()
        || c.emit_map.is_some()
        || c.export_wave.is_some()
        || c.reflection
        || c.texel_groups
        || !c.trace_users.is_empty()
        || c.timings
        || c.request.include_disasm
        || !c.request.dump_stages.is_empty()
        || !c.request.trace_vals.is_empty();
    if (c.opt_diff || c.pass_profile) && !has_standard_extras {
        return run_opt_diff_or_pass_profile(&container, base, c);
    }
    let (report, detail, web, users) = on_big_stack(|| {
        let report = compile_one_with(&container, base, c.width, &translate);
        let detail = (!c.json).then(|| v2_detail(&container, base, c));
        let web = web_obligation(&report).map(|o| refusal_detail(&container, base, c, o));
        let users = (!c.trace_users.is_empty()).then(|| users_detail(&container, base, c));
        (report, detail, web, users)
    })?;
    if let Some(err) = provenance_error(&report) {
        if let Some(dir) = &c.export {
            clean_stale_exports(dir, &stem)?;
        }
        return Err(err);
    }
    let profile_text = if c.opt_diff || c.pass_profile {
        match run_opt_diff_or_pass_profile(&container, base, c) {
            Ok(text) => Some(text),
            Err(e) => {
                if let Some(dir) = &c.export {
                    clean_stale_exports(dir, &stem)?;
                }
                return Err(e);
            }
        }
    } else {
        None
    };
    if c.json {
        return cost_json(&report);
    }
    let mut out = String::new();
    match &c.source {
        Source::Hash(_) => out.push_str("shader"),
        Source::Blob(path) => {
            let _ = write!(out, "blob {} bytes={}", path.display(), container.len());
        }
    }
    match ShaderId::from_container_bytes(&container) {
        Ok(id) => {
            let _ = write!(out, " digest={} title={}", format_hex64(id.digest_le), format_hex64(id.title_be));
        }
        Err(_) => out.push_str(" digest=? title=?"),
    }
    let _ = writeln!(
        out,
        " width={} profile={} float-contract={} robust-ssbo-loads={} host-isa-rdna2-aco={}",
        c.width,
        c.profile.label(),
        vesuvite_corpus_gate::run::float_contract_label(c.float_contract),
        vesuvite_corpus_gate::run::robust_ssbo_loads_label(c.robust_ssbo_loads),
        vesuvite_corpus_gate::run::robust_ssbo_loads_label(c.host_isa_rdna2_aco),
    );
    out.push_str(&render_single(&report));
    if c.cost {
        out.push_str(&cost_section(&report));
    }
    push_section(&mut out, "v2 phases", detail);
    push_section(&mut out, "v2 refusal web", web);
    push_section(&mut out, "v2 users", users);
    if c.reflection {
        out.push_str(&stage_data_section(&container));
        out.push_str(&render_reflection(&report));
    }
    if c.texel_groups {
        out.push_str(&render_texel_groups(&report));
    }
    if let Some(text) = profile_text {
        out.push_str(&text);
    }
    let dis = report.outcome.as_ref().ok().filter(|_| c.spirv).map(|b| disassemble(&b.spirv));
    if let Some((text, _)) = &dis {
        let _ = writeln!(out, "== {} spirv-dis ==\n{text}", compiler_label(COMPILER));
    }
    if let Some(dir) = &c.export {
        out.push_str(&write_exports(dir, &stem, &report, dis.as_ref())?);
    }
    if let Some(dir) = &c.emit_map {
        let mapped = mapped(&container, base, c)?;
        if report.outcome.as_ref().is_ok_and(|b| b.spirv != mapped.words) {
            return Err("the mapped translation differs from the plain one".to_string());
        }
        out.push_str(&source_map::write_map(dir, &stem, &mapped)?);
    }
    if let Some(dir) = &c.export_wave {
        let options = selected_options(base, COMPILER, c.width)?;
        let words = on_big_stack(|| vesuvite_shader::v2_wave_form(&container, &options))?.map_err(|e| format!("v2_wave_form: {e:?}"))?;
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let spv = dir.join(format!("{stem}.wave.spv"));
        std::fs::write(&spv, le_bytes(&words)).map_err(|e| format!("write {}: {e}", spv.display()))?;
        let _ = writeln!(out, "wrote {}", spv.display());
    }
    Ok(out)
}

fn mapped(container: &[u8], base: SpirvOptions, c: &CompileArgs) -> Result<MappedModule, String> {
    let options = selected_options(base, COMPILER, c.width)?;
    on_big_stack(|| vesuvite_shader::v2_source_map(container, &options))?.map_err(|e| format!("v2_source_map: {e:?}"))
}

fn run_map_diff(container: &[u8], other: &str, base: SpirvOptions, c: &CompileArgs) -> Result<String, String> {
    let (other, _) = load_container(&Source::Hash(other.to_string()), &c.corpus)?;
    let title = |bytes: &[u8]| ShaderId::from_container_bytes(bytes).map_or_else(|_| "?".to_string(), |id| format_hex64(id.title_be));
    let (a, b) = (mapped(container, base, c)?, mapped(&other, base, c)?);
    on_big_stack(|| map_diff::render(&title(container), &a, &title(&other), &b))?
}

#[derive(Deserialize)]
struct ShaderRow {
    #[serde(with = "vesuvite_corpus_gate::parity::serde_hex64")]
    title_be: u64,
    #[serde(default, with = "vesuvite_corpus_gate::parity::serde_opt_hex64")]
    digest_le: Option<u64>,
    #[serde(default)]
    wave: Option<u32>,
    #[serde(default)]
    stage: Option<String>,
    #[serde(default)]
    words: Option<u64>,
    #[serde(default)]
    bytes: Option<u64>,
    #[serde(default)]
    ms: Option<f64>,
}

impl ShaderRow {
    fn size_words(&self) -> Option<u64> {
        self.words.or(self.bytes.map(|b| b / 4))
    }

    fn describe(&self) -> String {
        let num = |v: Option<u64>| v.map_or_else(|| "-".to_string(), |n| n.to_string());
        let ms = self.ms.map_or_else(|| "-".to_string(), |m| format!("{m:.2}"));
        format!(
            "{} w{:<2} {:<3} ms={ms:>9} words={:>9} bytes={:>10}{}",
            format_hex64(self.title_be),
            self.wave.map_or_else(|| "?".to_string(), |w| w.to_string()),
            self.stage.as_deref().unwrap_or("?"),
            num(self.size_words()),
            num(self.bytes.or(self.words.map(|w| w * 4))),
            self.digest_le.map_or_else(String::new, |d| format!(" digest={}", format_hex64(d)))
        )
    }
}

struct LoadedReport {
    typed: ParityReport,
    shaders: Option<Vec<ShaderRow>>,
}

fn load_report(text: &str) -> Result<LoadedReport, String> {
    let value: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("not JSON: {e}"))?;
    let schema = value.get("schema").and_then(|s| s.as_str()).unwrap_or("");
    if !schema.starts_with("vesuvite-corpus-parity/") {
        return Err(format!("schema {schema:?} is not a vesuvite-corpus-parity report (expected vesuvite-corpus-parity/v1)"));
    }
    let typed: ParityReport = serde_json::from_value(value.clone()).map_err(|e| format!("report does not match {schema}: {e}"))?;
    let shaders = match value.get("shaders") {
        None | Some(serde_json::Value::Null) => None,
        Some(rows) => Some(serde_json::from_value(rows.clone()).map_err(|e| format!("shaders[] rows: {e}"))?),
    };
    Ok(LoadedReport { typed, shaders })
}

fn report_header(r: &ParityReport) -> String {
    format!(
        "report schema={} mode={} compiler={} status={:?} certifying={} corpus={} issues={}\n",
        r.schema,
        r.mode,
        compiler_label(r.compiler),
        r.status,
        r.certifying,
        r.corpus_path,
        r.issues.len()
    )
}

fn rank_rows<'a>(
    loaded: &'a LoadedReport,
    flag: &str,
    key: impl Fn(&ShaderRow) -> Option<f64>,
    n: usize,
) -> Result<Vec<&'a ShaderRow>, String> {
    let Some(rows) = &loaded.shaders else {
        let size_budget = loaded.typed.issues.iter().filter(|i| i.code.starts_with("f62_")).count();
        let hint = if size_budget > 0 { format!("; it holds {size_budget} f62_* size-budget issues, see --failures") } else { String::new() };
        return Err(format!(
            "{flag}: the report has no per-shader shaders[] rows (check --json writes aggregate gates and issues only){hint}"
        ));
    };
    let mut ranked: Vec<_> = rows.iter().filter_map(|r| key(r).map(|k| (k, r))).collect();
    if ranked.is_empty() {
        return Err(format!("{flag}: no shaders[] row carries the field to rank by"));
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.title_be.cmp(&b.1.title_be)).then(a.1.wave.cmp(&b.1.wave)));
    Ok(ranked.into_iter().take(n).map(|(_, r)| r).collect())
}

fn failure_row(issue: &Issue) -> String {
    let hash = issue.title_be.map_or_else(|| issue.key.clone().unwrap_or_default(), format_hex64);
    let wave = issue.wave.map_or_else(String::new, |w| format!(" w{w}"));
    let stage = issue.stage.map_or_else(String::new, |s| format!(" {s:?}"));
    let digest = issue.digest_le.map_or_else(String::new, |d| format!(" digest={}", format_hex64(d)));
    let message = issue.message.lines().next().unwrap_or("");
    format!("{}/{}{} {hash}{wave}{stage}{digest}: {message}", issue.gate.as_str(), issue.code, issue.sub_gate.as_ref().map_or_else(String::new, |s| format!("[{s}]")))
}

fn render_failures(r: &ParityReport, max_print: usize) -> String {
    let mut out = String::new();
    let failing: Vec<_> = r.gates.iter().filter(|g| g.status != GateStatus::Pass).collect();
    if failing.is_empty() {
        out.push_str("failing gates: none\n");
    } else {
        for g in failing {
            let _ = writeln!(out, "failing gate {} violations={} refused={}", g.gate.as_str(), g.violations, g.counts.refused);
        }
    }
    let errors: Vec<&Issue> = r.issues.iter().filter(|i| i.severity == Severity::Error).collect();
    let count = |s: Severity| r.issues.iter().filter(|i| i.severity == s).count();
    let _ = writeln!(out, "issues: {} error, {} warning, {} info", count(Severity::Error), count(Severity::Warning), count(Severity::Info));
    if errors.is_empty() {
        out.push_str("no error issues\n");
        return out;
    }
    let mut groups = BTreeMap::<(&str, &str), usize>::new();
    for i in &errors {
        *groups.entry((i.gate.as_str(), i.code.as_str())).or_default() += 1;
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|&(k, n)| (std::cmp::Reverse(n), k));
    out.push_str("by gate/code:\n");
    for ((gate, code), n) in groups {
        let _ = writeln!(out, "  {n:>6}  {gate}/{code}");
    }
    let _ = writeln!(out, "first {} of {} errors:", max_print.min(errors.len()), errors.len());
    for i in errors.iter().take(max_print) {
        let _ = writeln!(out, "  {}", failure_row(i));
    }
    out
}

fn run_report(a: &ReportArgs) -> Result<String, String> {
    let text = std::fs::read_to_string(&a.path).map_err(|e| format!("read report {}: {e}", a.path.display()))?;
    let loaded = load_report(&text).map_err(|e| format!("{}: {e}", a.path.display()))?;
    let mut out = report_header(&loaded.typed);
    if a.failures {
        out.push_str("== failures ==\n");
        out.push_str(&render_failures(&loaded.typed, a.max_print));
    }
    if let Some(n) = a.top_slow {
        let rows = rank_rows(&loaded, "--top-slow", |r| r.ms, n)?;
        let _ = writeln!(out, "== top {} slowest ==", rows.len());
        for (i, r) in rows.iter().enumerate() {
            let _ = writeln!(out, "{:>3}  {}", i + 1, r.describe());
        }
    }
    if let Some(n) = a.top_size {
        let rows = rank_rows(&loaded, "--top-size", |r| r.size_words().map(|w| w as f64), n)?;
        let _ = writeln!(out, "== top {} largest ==", rows.len());
        for (i, r) in rows.iter().enumerate() {
            let _ = writeln!(out, "{:>3}  {}", i + 1, r.describe());
        }
    }
    Ok(out)
}

pub fn execute(args: &Args) -> Result<(), String> {
    let text = match args {
        Args::Compile(c) => run_compile(c)?,
        Args::Report(r) => run_report(r)?,
    };
    print!("{text}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_corpus_gate::parity::{Counts6, GateId, GateReport, PARITY_SCHEMA_VERSION};
    use std::sync::atomic::AtomicU64;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    fn compile(s: &str) -> Box<CompileArgs> {
        match parse(&args(s), "/c").unwrap() {
            Args::Compile(c) => c,
            Args::Report(_) => panic!("{s:?} parsed as a report"),
        }
    }

    fn report(s: &str) -> ReportArgs {
        match parse(&args(s), "/c").unwrap() {
            Args::Report(r) => r,
            Args::Compile(_) => panic!("{s:?} parsed as a compile"),
        }
    }

    #[test]
    fn flags_parse_trace_prefixes_dump_stages_and_defaults() {
        let a = compile("003A6D93 --width 64 --dump-ir lift,wave --trace-val v5640,%12 --trace-val 7 --depth 3 --disasm --timings");
        assert_eq!((&a.source, a.width, a.timings, a.request.include_disasm), (&Source::Hash("003a6d93".into()), 64, true, true));
        assert_eq!(a.request.dump_stages, [Checkpoint::Lift, Checkpoint::Wave]);
        assert_eq!((a.request.trace_vals, a.request.trace_depth), (vec![5640, 12, 7], 3));
        let d = compile("ab");
        assert_eq!((d.width, d.spirv, d.export.is_none()), (32, false, true));
        assert_eq!((d.profile, d.host_isa_rdna2_aco), (CliProfile::P07, false));
        assert_eq!(compile("ab --profile 00").profile, CliProfile::P00);
    }

    #[test]
    fn map_flags_parse_two_hashes_and_reject_a_lone_slice() {
        let d = compile("--map-diff AB12 cd34 --slice position");
        assert_eq!((&d.source, d.map_diff.as_deref()), (&Source::Hash("ab12".into()), Some("cd34")));
        assert_eq!(compile("ab --emit-map /tmp/out").emit_map, Some(PathBuf::from("/tmp/out")));
        assert_eq!(compile("ab --export-wave /tmp/out").export_wave, Some(PathBuf::from("/tmp/out")));
        for bad in ["--map-diff ab", "ab --map-diff cd ef", "--map-diff ab cd --slice depth", "ab --slice position"] {
            assert!(parse(&args(bad), "/c").is_err(), "{bad}");
        }
    }

    #[test]
    fn cost_and_float_contract_flags_parse_with_explicit_exact_default() {
        let d = compile("ab");
        assert_eq!((d.float_contract, d.cost, d.json), (FloatContract::Exact, false, false));
        let c = compile("ab --cost --json --float-contract nv-observation");
        assert_eq!((c.float_contract, c.cost, c.json), (FloatContract::NvObservation, true, true));
        assert_eq!(compile("ab --float-contract exact").float_contract, FloatContract::Exact);
        assert!(!d.robust_ssbo_loads);
        assert!(compile("ab --robust-ssbo-loads").robust_ssbo_loads);
        assert!(compile("--robust-ssbo-loads ab").robust_ssbo_loads);
        assert!(compile("--robust-ssbo-loads on ab --export-spv /tmp/out").robust_ssbo_loads);
        assert!(!compile("ab --robust-ssbo-loads off").robust_ssbo_loads);
        assert!(compile("ab --robust-ssbo-loads=on").robust_ssbo_loads);
        assert!(!compile("ab --robust-ssbo-loads=off").robust_ssbo_loads);
        for bad in [
            "ab --float-contract",
            "ab --float-contract strict",
            "ab --json",
            "ab --robust-ssbo-loads fast",
            "ab --robust-ssbo-loads=1",
            "--blob /x/a.dxbc --robust-ssbo-loads 1",
        ] {
            assert!(parse(&args(bad), "/c").is_err(), "{bad:?}");
        }
    }

    #[test]
    fn spirv_export_and_blob_parse() {
        let a = compile("ab --spirv --export-spv /tmp/out --width 64");
        assert_eq!((a.spirv, a.width, a.export.as_deref()), (true, 64, Some(Path::new("/tmp/out"))));
        let blob = compile("--blob /x/a.dxbc --export-spv out");
        assert_eq!(blob.source, Source::Blob("/x/a.dxbc".into()));
    }

    #[test]
    fn compiler_flag_accepts_only_v2_and_retired_v1_paths_are_rejected() {
        assert_eq!(compile("ab --compiler v2").source, compile("ab").source);
        assert!(compile("ab --compiler v2 --spirv").spirv);
        for bad in ["ab --compiler v1", "ab --compiler both", "ab --compiler v3", "ab --compiler", "ab --diff", "ab --compiler v2 --diff"] {
            let err = parse(&args(bad), "/c").err().unwrap_or_else(|| panic!("{bad:?} must be rejected"));
            if bad != "ab --compiler" {
                assert!(err.contains("v1 has been retired"), "{bad:?}: {err}");
            }
        }
    }

    #[test]
    fn report_flags_parse_and_exclude_compile_flags() {
        let r = report("--from-report r.json --top-slow 5 --top-size 3 --failures --max-print 7");
        assert_eq!((r.path.as_path(), r.top_slow, r.top_size, r.failures, r.max_print), (Path::new("r.json"), Some(5), Some(3), true, 7));
        assert_eq!(report("--from-report r.json --failures").max_print, MAX_PRINT_DEFAULT);
        for bad in [
            "--from-report r.json",
            "--from-report r.json --top-slow 0",
            "--from-report r.json --top-size x",
            "--from-report r.json --failures ab",
            "--from-report r.json --failures --width 64",
            "--from-report r.json --failures --blob b",
            "--top-slow 3",
            "--failures",
            "ab --max-print 4",
        ] {
            assert!(parse(&args(bad), "/c").is_err(), "{bad:?}");
        }
    }

    #[test]
    fn bad_flags_and_hashes_are_rejected() {
        for bad in [
            "",
            "xyz",
            "00000000000000000",
            "ab --width 16",
            "ab --compiler v3",
            "ab --compiler",
            "ab --diff",
            "ab --blob f",
            "--blob",
            "ab --dump-ir ssa",
            "ab --trace-val vx",
            "ab --profile 01",
            "ab cd",
            "ab --nope",
        ] {
            assert!(parse(&args(bad), "/c").is_err(), "{bad:?}");
        }
    }

    #[test]
    fn prefix_lookup_is_unique_or_fails_cleanly() {
        let mut data = b"VICPSHD1".to_vec();
        for digest in [0x00ab_0000_0000_0001u64, 0x00ab_0000_0000_0002, 0x00cd_0000_0000_0003, 0x00ab_0000_0000_0001] {
            let mut record = vec![0u8; 4];
            record.extend(digest.to_le_bytes());
            record.extend([9u8; 4]);
            data.extend((record.len() as u32).to_le_bytes());
            data.extend(&record);
        }
        let path = std::env::temp_dir().join(format!("inspect-corpus-{}.bin", std::process::id()));
        std::fs::write(&path, &data).unwrap();
        let found = locate(&path, "00cd").unwrap();
        assert_eq!(found[4..12], 0x00cd_0000_0000_0003u64.to_le_bytes());
        assert!(locate(&path, "00ab000000000001").is_ok(), "an exact hash that repeats is one shader");
        assert!(locate(&path, "00ab").unwrap_err().contains("ambiguous (2 matches"));
        assert!(locate(&path, "ffff").unwrap_err().contains("no shader"));
        assert!(load_container(&Source::Blob(path.clone()), Path::new("/c")).unwrap_err().contains("VICPSHD1 corpus"));
        std::fs::remove_file(path).unwrap();
    }

    fn inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
        let mut out = vec![((operands.len() as u32 + 1) << 16) | u32::from(opcode)];
        out.extend(operands);
        out
    }

    fn string_words(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    /// A compute module: set 0 has a storage buffer at binding 0 and an image at binding 2; push constants hold {u32 @0, vec4 @16}.
    fn synthetic_module() -> Vec<u32> {
        let mut m = vec![0x0723_0203, 0x0001_0600, 0, 28, 0];
        let mut entry = vec![5, 1];
        entry.extend(string_words("main"));
        for words in [
            inst(17, &[1]),
            inst(15, &entry),
            inst(16, &[1, 17, 8, 4, 1]),
            inst(16, &[1, 35, 32]),
            inst(71, &[10, 34, 0]),
            inst(71, &[10, 33, 2]),
            inst(71, &[12, 34, 0]),
            inst(71, &[12, 33, 0]),
            inst(71, &[20, 2]),
            inst(72, &[20, 0, 35, 0]),
            inst(72, &[20, 1, 35, 16]),
            inst(21, &[2, 32, 0]),
            inst(22, &[3, 32]),
            inst(19, &[4]),
            inst(20, &[14]),
            inst(25, &[5, 3, 1, 0, 0, 0, 1, 0]),
            inst(25, &[6, 2, 1, 0, 1, 0, 2, 33]),
            inst(32, &[7, 0, 5]),
            inst(23, &[9, 3, 4]),
            inst(30, &[20, 2, 9]),
            inst(32, &[21, 9, 20]),
            inst(30, &[22, 2]),
            inst(32, &[23, 12, 22]),
            inst(33, &[13, 4]),
            inst(41, &[14, 18]),
            inst(43, &[2, 19, 5]),
            inst(43, &[2, 24, 6]),
            inst(59, &[7, 10, 0]),
            inst(59, &[23, 12, 12]),
            inst(59, &[21, 11, 9]),
            inst(54, &[4, 1, 0, 13]),
            inst(248, &[15]),
            inst(169, &[2, 17, 18, 19, 24]),
            inst(124, &[3, 25, 17]),
            inst(124, &[2, 26, 25]),
            inst(253, &[]),
            inst(56, &[]),
        ] {
            m.extend(words);
        }
        m
    }

    #[test]
    fn spirv_scanner_reads_ops_images_exec_modes_push_constants_and_set0() {
        let facts = scan_spirv(&synthetic_module());
        assert_eq!(facts.index_error, None);
        assert_eq!((facts.selects, facts.bitcasts), (1, 2));
        assert_eq!(facts.images, ["%5 f32 dim=2D sampled=1 format=Unknown", "%6 u32 dim=2D arrayed sampled=2 format=R32ui"]);
        assert_eq!(facts.local_size, Some([8, 4, 1]));
        assert_eq!(facts.exec_modes, ["LocalSize(8,4,1)", "SubgroupSize(32)"]);
        assert_eq!(facts.push_const_bytes, Some(32));
        assert_eq!(facts.set0.len(), 2);
        assert!(facts.set0[0].starts_with("b0: StorageBuffer"), "{:?}", facts.set0);
        assert!(facts.set0[1].starts_with("b2: UniformConstant image"), "{:?}", facts.set0);
    }

    #[test]
    fn scanner_survives_a_malformed_stream() {
        let facts = scan_spirv(&[0x0723_0203, 0x0001_0600, 0, 1]);
        assert!(facts.index_error.is_some());
        assert_eq!((facts.selects, facts.bitcasts, facts.words), (0, 0, 4));
        assert!(structural_summary(&[1, 2]).contains("malformed"));
        let summary = structural_summary(&synthetic_module());
        assert!(summary.contains("words=152 instructions=37") && summary.contains("5 OpDecorate"), "{summary}");
    }

    const WEB_DUMP: &str = "b0 exec=v0 preds=[]
  v0 : Mask = EntryExec @0x0
  v7 : S(U32) = Input(UserSgpr(3)) @0x0
  v8 : S(U32) = Input(UserSgpr(4)) @0x0
  v9 : S(U32) = Refused(\"user SGPR outside the root layout read as data\") @0x0
  v10 : S(U64) = Sys(Pc(40)) @0x0
  v11 : V(U32, 2) = Bitcast(ValueId(10)) @0x0
  v12 : S(U32) = Extract { value: ValueId(11), index: 0 } @0x0
  v13 : S(Bool) = Mask(Any, Args { len: 1, ids: [ValueId(0), ValueId(12), ValueId(12)] }) @0x8
  -> if v13 ? b1[v0] : b2[v0]
b1 exec=v0 preds=[b0]
  v20 : S(U32) = Int(Add, Args { len: 2, ids: [ValueId(12), ValueId(8), ValueId(0)] }) @0x10
  -> jump b2[v0]
b2 exec=v0 preds=[b0,b1]
  v30 : S(U32) = Phi([(EdgeId { from: BlockId(0), successor: 1 }, ValueId(9)), (EdgeId { from: BlockId(1), successor: 0 }, ValueId(20))]) @0x20
  v31 : S(Bool) = Int(Cmp { op: Lg, signed: false }, Args { len: 2, ids: [ValueId(30), ValueId(8), ValueId(0)] }) @0x24
  e32 [lanes=v0] Mem(MemAccess { after: EffectId(ValueId(1)), op: Store, address: Pointer { address: ValueId(20), offset: None, constant: 0 }, data: Args { len: 1, ids: [ValueId(30), ValueId(0), ValueId(0)] }, lanes: ExecMask(ValueId(0)), guard: None }) @0x28
  -> if v31 ? b3[v0] : b3[v0]
";

    #[test]
    fn ir_reads_honor_args_len_and_skip_effect_order_links() {
        assert_eq!(ir_reads("Mask(Any, Args { len: 1, ids: [ValueId(0), ValueId(12), ValueId(12)] })"), vec![0]);
        let store = WEB_DUMP.lines().find(|l| l.contains("e32")).unwrap();
        assert_eq!(ir_reads(store), vec![0, 20, 30, 0], "lanes, address, the one data arg and the exec mask; never EffectId(1)");
        let (lines, terms) = ir_lines(WEB_DUMP);
        let phi = lines.iter().find(|l| l.id == 30).unwrap();
        assert_eq!((phi.block, phi.reads.as_slice(), phi.op.ends_with(')')), (2, &[9, 20][..], true));
        assert_eq!(terms, vec![(0, vec![13, 0, 0]), (1, vec![]), (2, vec![31, 0, 0])]);
    }

    #[test]
    fn refusal_web_names_the_roots_of_the_failing_obligation_with_merges_and_readers() {
        let laid = layout_ranges(&[vesuvite_shader::RootParam { root: vesuvite_shader::RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 4, slot: 0 }]);
        assert_eq!(laid, vec![(4, 6)]);
        let unlaid = refusal_web(WEB_DUMP, "user SGPR outside the root layout read as data", &laid);
        assert!(unlaid.contains("roots=1") && unlaid.contains("root v9 :") && unlaid.contains("layout dwords [4..6)"), "{unlaid}");
        assert!(unlaid.contains("merge [b2] v30 :") && unlaid.contains("web operands: [v9]") && unlaid.contains("readers: [v31[b2], e32[b2]]"), "{unlaid}");
        assert!(unlaid.contains("effect [b2] reads [v30]") && unlaid.contains("branch terminators: [b2]"), "{unlaid}");
        let pc = refusal_web(WEB_DUMP, PC_AS_DATA, &laid);
        assert!(pc.contains("roots=1") && pc.contains("root v10 :") && pc.contains("web=6 merges=1 effect_readers=1 branch_readers=1"), "{pc}");
        let user = refusal_web(WEB_DUMP, USER_OUTSIDE, &laid);
        assert!(user.contains("roots=1") && user.contains("UserSgpr(3) outside layout dwords [4..6)") && !user.contains("UserSgpr(4)"), "{user}");
        assert!(refusal_web(WEB_DUMP, USER_OUTSIDE, &[]).contains("roots=0"), "no layout, no unlaid dword");
        assert!(refusal_web(WEB_DUMP, "descriptor words used as data", &laid).contains("roots=0"));
    }

    fn built(spirv: Vec<u32>, wg: Option<[u32; 3]>, req: Option<u32>) -> Built {
        Built { stage: HwStage::Cs, spirv, workgroup_size: wg, required_subgroup_size: req, abi: Abi::default() }
    }

    fn report_of(ms: f64, built: Built) -> Report {
        let facts = Some(scan_spirv(&built.spirv));
        Report { ms, outcome: Ok(built), facts, guest: GuestScan::default() }
    }

    #[test]
    fn full_subgroups_needs_workgroup_x_divisible_by_the_required_size() {
        assert!(full_subgroups(&built(vec![], Some([64, 1, 1]), Some(32))).starts_with("eligible"));
        assert!(full_subgroups(&built(vec![], Some([8, 8, 1]), Some(32))).starts_with("ineligible"));
        assert!(full_subgroups(&built(vec![], Some([8, 8, 1]), None)).starts_with("n/a"));
        assert!(full_subgroups(&built(vec![], None, Some(32))).starts_with("n/a"));
    }

    #[test]
    fn single_table_prints_spirv_insns_float64_and_guest_f64() {
        let base = report_of(10.0, built(synthetic_module(), Some([8, 4, 1]), Some(32)));
        let mut words = synthetic_module();
        words.extend(inst(17, &[10]));
        words.extend(inst(22, &[90, 64]));
        words.extend(inst(57, &[1, 2, 3]));
        let mut grown = report_of(5.0, built(words, Some([8, 4, 1]), Some(32)));
        let (a, b) = (base.facts.as_ref().unwrap().spv.spirv_insns, grown.facts.as_ref().unwrap().spv.spirv_insns);
        assert_eq!(b, a + 3);
        grown.guest = GuestScan { rdna2_insns: 4, uses_f64: true, uses_bvh: false };
        let single = render_single(&grown);
        assert!(single.starts_with("== v2 ==\nstatus: OK\n") && single.contains("time_ms: 5.00"), "{single}");
        assert!(single.contains(&format!("spirv_insns: {b}")) && single.contains("float64_spv: yes") && single.contains("guest_f64: yes") && single.contains("op_function_calls: 1") && single.contains("rdna2_insns: 4") && single.contains(&format!("spirv_per_rdna2: {:.2}", b as f64 / 4.0)), "{single}");
        let single = render_single(&base);
        assert!(single.contains("float64_spv: no") && single.contains("guest_f64: no") && single.contains("op_function_calls: 0") && single.contains("spirv_per_rdna2: n/a"), "{single}");
        assert!(single.contains("exec_mode: LocalSize(8,4,1)") && single.contains("image: %5 f32"), "{single}");
    }

    #[test]
    fn single_table_reports_refusals_and_ids_strip_cleanly() {
        let refused = Report {
            ms: 1.0,
            outcome: Err(Failure::Refused { phase: "Wave".into(), offset: Some(0x1a4), obligation: "no".into() }),
            facts: None,
            guest: GuestScan::default(),
        };
        let table = render_single(&refused);
        assert!(table.contains("status: REFUSED phase=Wave offset=0x1a4 obligation=\"no\""), "{table}");
        assert!(!table.contains("spirv_words"), "{table}");
        assert_eq!((without_id("%334 f32 x"), without_id("b1: y"), without_id("%7")), ("f32 x", "b1: y", "%7"));
    }

    fn zlib_stored(raw: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78u8, 0x01, 1];
        let len = raw.len() as u16;
        out.extend(len.to_le_bytes());
        out.extend((!len).to_le_bytes());
        out.extend_from_slice(raw);
        let (mut s1, mut s2) = (1u32, 0u32);
        for &b in raw {
            s1 = (s1 + u32::from(b)) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        out.extend(((s2 << 16) | s1).to_be_bytes());
        out
    }

    /// The same one-instruction compute container `run.rs` tests translate.
    fn synthetic_cs_container(digest_le: u64) -> Vec<u8> {
        let (record_start, code_off, code_words) = (0x80usize, 0x200usize, [0xbf81_0000u32]);
        let mut payload = vec![0u8; code_off + code_words.len() * 4 + 16];
        payload[0..8].copy_from_slice(&6u64.to_le_bytes());
        for &at in &[0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
            payload[at..at + 8].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
        }
        payload[0x60..0x68].copy_from_slice(&(record_start as u64).to_le_bytes());
        payload[record_start..record_start + 8].copy_from_slice(&(code_off as u64).to_le_bytes());
        payload[record_start + 8..record_start + 16].copy_from_slice(&4u64.to_le_bytes());
        payload[record_start + 0x14..record_start + 0x18].copy_from_slice(&(1u32 << 5).to_le_bytes());
        let stage_base = record_start + 0x54;
        for at in [0x28, 0x2c, 0x30] {
            payload[stage_base + at..stage_base + at + 4].copy_from_slice(&1u32.to_le_bytes());
        }
        payload[code_off..code_off + 4].copy_from_slice(&code_words[0].to_le_bytes());
        let mut fssm = b"FSSM".to_vec();
        fssm.extend(0x101u32.to_le_bytes());
        fssm.extend((payload.len() as u64).to_le_bytes());
        fssm.extend(&payload);
        let packed = zlib_stored(&fssm);
        let mut xbch = b"XBCH".to_vec();
        xbch.extend(3u32.to_le_bytes());
        xbch.extend((packed.len() as u64).to_le_bytes());
        xbch.extend((fssm.len() as u64).to_le_bytes());
        xbch.extend(&packed);
        let mut dxil = vec![0u8; 0x30];
        dxil[0x18..0x1c].copy_from_slice(b"XDAT");
        dxil[0x1c..0x20].copy_from_slice(&1u32.to_le_bytes());
        dxil[0x20..0x24].copy_from_slice(&0x24u32.to_le_bytes());
        dxil[0x24..0x28].copy_from_slice(&0x0du32.to_le_bytes());
        dxil[0x28..0x2c].copy_from_slice(&0x30u32.to_le_bytes());
        dxil[0x2c..0x30].copy_from_slice(&(xbch.len() as u32).to_le_bytes());
        dxil.extend(&xbch);
        let total = 36 + 8 + dxil.len() as u32;
        let mut dxbc = b"DXBC".to_vec();
        dxbc.extend(digest_le.to_le_bytes());
        dxbc.extend(0u64.to_le_bytes());
        dxbc.extend(1u32.to_le_bytes());
        dxbc.extend(total.to_le_bytes());
        dxbc.extend(1u32.to_le_bytes());
        dxbc.extend(36u32.to_le_bytes());
        dxbc.extend(b"DXIL");
        dxbc.extend((dxil.len() as u32).to_le_bytes());
        dxbc.extend(&dxil);
        dxbc
    }

    #[test]
    fn blob_inspection_exports_the_module_and_the_disassembly() {
        let dir = std::env::temp_dir().join(format!("inspect-blob-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let blob = dir.join("cell7.dxbc");
        std::fs::write(&blob, synthetic_cs_container(0x1122_3344_5566_7788)).unwrap();
        let out_dir = dir.join("nested/spv");
        let line = format!("--blob {} --profile 00 --spirv --export-spv {}", blob.display(), out_dir.display());
        let text = run_compile(&compile(&line)).unwrap();
        assert!(text.starts_with("blob ") && text.contains("digest=1122334455667788"), "{text}");
        assert!(text.contains("OpSelect") && text.contains("== v2 spirv-dis =="), "{text}");
        let spv = out_dir.join("cell7.v2.spv");
        let bytes = std::fs::read(&spv).unwrap_or_else(|e| panic!("{}: {e}\n{text}", spv.display()));
        assert_eq!(bytes[..4], 0x0723_0203u32.to_le_bytes());
        assert_eq!(bytes.len() % 4, 0);
        assert!(text.contains(&format!("wrote {}", spv.display())), "{text}");
        assert_eq!(std::fs::read_dir(&out_dir).unwrap().filter(|e| e.as_ref().unwrap().path().extension().is_some_and(|x| x == "dis")).count() > 0, spirv_dis(&[0x0723_0203, 0x0001_0600, 0, 1, 0]).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn export_spv_fails_closed_on_provenance_mismatch_and_removes_stale_files() {
        let dir = std::env::temp_dir().join(format!("inspect-prov-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let blob = dir.join("cell7.dxbc");
        std::fs::write(&blob, synthetic_cs_container(0x1122_3344_5566_7788)).unwrap();
        let out_dir = dir.join("spv");
        std::fs::create_dir_all(&out_dir).unwrap();
        let stale_spv = out_dir.join("cell7.v2.spv");
        let stale_dis = out_dir.join("cell7.v2.dis");
        std::fs::write(&stale_spv, b"stale-d3-off").unwrap();
        std::fs::write(&stale_dis, b"stale-dis").unwrap();

        let line = format!(
            "--blob {} --compiler v2 --profile 00 --robust-ssbo-loads --export-spv {}",
            blob.display(),
            out_dir.display()
        );
        let err = run_compile_with(&compile(&line), |container, opts| {
            let mut sel = translate_selected_with(container, opts, Validation::Required)?;
            sel.translation_identity.as_mut().expect("v2 identity").options.robust_ssbo_loads = false;
            Ok(sel)
        })
        .expect_err("provenance mismatch must fail closed");
        assert!(err.contains("provenance mismatch") && err.contains("robust-ssbo-loads"), "{err}");
        assert!(!stale_spv.exists(), "stale .v2.spv must be removed on provenance mismatch");
        assert!(!stale_dis.exists(), "stale .v2.dis must be removed on provenance mismatch");

        std::fs::write(&stale_spv, b"stale-exact").unwrap();
        let float_line = format!(
            "--blob {} --compiler v2 --profile 00 --float-contract nv-observation --export-spv {}",
            blob.display(),
            out_dir.display()
        );
        let err = run_compile_with(&compile(&float_line), |container, opts| {
            let mut sel = translate_selected_with(container, opts, Validation::Required)?;
            sel.translation_identity.as_mut().expect("v2 identity").options.float = FloatContract::Exact;
            Ok(sel)
        })
        .expect_err("float-contract provenance mismatch must fail closed");
        assert!(err.contains("provenance mismatch") && err.contains("float-contract"), "{err}");
        assert!(!stale_spv.exists(), "stale .v2.spv must be removed on float-contract mismatch");

        let plain_line = format!("--blob {} --compiler v2 --profile 00 --robust-ssbo-loads", blob.display());
        let err = run_compile_with(&compile(&plain_line), |container, opts| {
            let mut sel = translate_selected_with(container, opts, Validation::Required)?;
            sel.translation_identity.as_mut().expect("v2 identity").options.robust_ssbo_loads = false;
            Ok(sel)
        })
        .expect_err("inspect without --export-spv must also fail closed on provenance mismatch");
        assert!(err.contains("provenance mismatch"), "{err}");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn profile_and_host_isa_flags_parse_and_reject_bad_values() {
        let d = compile("ab");
        assert_eq!((d.profile, d.host_isa_rdna2_aco), (CliProfile::P07, false));
        for (label, want) in [("00", CliProfile::P00), ("07", CliProfile::P07), ("0f", CliProfile::P0f), ("37", CliProfile::P37), ("3f", CliProfile::P3f)] {
            assert_eq!(compile(&format!("ab --profile {label}")).profile, want, "{label}");
        }
        let a = compile("ab --profile 3f --host-isa-rdna2-aco");
        assert_eq!((a.profile, a.host_isa_rdna2_aco), (CliProfile::P3f, true));
        assert!(compile("--host-isa-rdna2-aco ab").host_isa_rdna2_aco);
        for bad in ["ab --profile 01", "ab --profile ff", "ab --profile"] {
            assert!(parse(&args(bad), "/c").is_err(), "{bad} must be rejected");
        }
        let err = parse(&args("--from-report r.json --failures --host-isa-rdna2-aco"), "/c").err().expect("report rejects compile flag");
        assert!(err.contains("--host-isa-rdna2-aco"), "{err}");
    }

    #[test]
    fn run_compile_plumbs_profile_overrides_into_translate_and_header() {
        let dir = std::env::temp_dir().join(format!("inspect-profile-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let blob = dir.join("cell7.dxbc");
        std::fs::write(&blob, synthetic_cs_container(0x1122_3344_5566_7788)).unwrap();
        // (flags, native_half, f32 float controls, host_isa_rdna2_aco, header label)
        let cases = [
            ("--profile 0f", true, false, false, "profile=0f"),
            ("--profile 37", false, true, false, "profile=37"),
            ("--profile 3f", true, true, false, "profile=3f"),
            ("--profile 00 --host-isa-rdna2-aco", false, false, true, "profile=00"),
            ("--profile 3f --host-isa-rdna2-aco", true, true, true, "profile=3f"),
        ];
        for (flags, half, f32c, aco, label) in cases {
            let seen = std::sync::Mutex::new(Vec::<SpirvOptions>::new());
            let line = format!("--blob {} {flags}", blob.display());
            let text = run_compile_with(&compile(&line), |container, opts| {
                seen.lock().unwrap().push(*opts);
                translate_selected_with(container, opts, Validation::Required)
            })
            .unwrap_or_else(|e| panic!("{flags}: {e}"));
            let seen = seen.into_inner().unwrap();
            assert_eq!(seen.len(), 1, "{flags}");
            let o = seen[0];
            assert_eq!(
                (o.native_half, o.ftz32, o.preserve32, o.float_controls_32_only, o.host_isa_rdna2_aco),
                (half, f32c, f32c, f32c, aco),
                "{flags}"
            );
            let aco_label = if aco { "host-isa-rdna2-aco=on" } else { "host-isa-rdna2-aco=off" };
            assert!(text.contains(label) && text.contains(aco_label), "{flags}: {text}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn exec_mode_names_cover_float_controls() {
        assert_eq!(exec_mode_name(4459), "DenormPreserve");
        assert_eq!(exec_mode_name(4460), "DenormFlushToZero");
        assert_eq!(exec_mode_name(4462), "RoundingModeRTE");
        assert_eq!(exec_mode_name(4463), "RoundingModeRTZ");
    }

    fn issue(code: &str, severity: Severity, title: u64, wave: u32) -> Issue {
        Issue {
            gate: GateId::G5Budgets,
            sub_gate: None,
            code: code.to_string(),
            severity,
            key: None,
            title_be: Some(title),
            digest_le: None,
            wave: Some(wave),
            stage: Some(HwStage::Ps),
            message: format!("{code} on {title:x}\nsecond line"),
        }
    }

    fn synthetic_report(shaders: Option<serde_json::Value>) -> String {
        let gate = GateReport {
            gate: GateId::G5Budgets,
            status: GateStatus::Fail,
            counts: Counts6::default(),
            violations: 3,
            known_refused: 0,
            known_exclusions: Vec::new(),
            skipped_keys: Vec::new(),
            sub_gates: Vec::new(),
            metrics: BTreeMap::new(),
        };
        let report = ParityReport {
            schema: PARITY_SCHEMA_VERSION.to_string(),
            mode: "check".to_string(),
            certifying: true,
            partial_filter: None,
            compiler: CompilerProvenance::V2,
            status: GateStatus::Fail,
            corpus_path: "corpus.bin".to_string(),
            corpus_sha256: "0".repeat(64),
            corpus_bytes: 0,
            profile_ids: BTreeMap::new(),
            overall: Counts6::default(),
            overall_violations: 3,
            overall_known_refused: 0,
            validator_audit: Vec::new(),
            gates: vec![gate],
            issues: vec![
                issue("f62_hot_word_growth", Severity::Error, 0xaaaa, 32),
                issue("f62_hot_word_growth", Severity::Error, 0xbbbb, 64),
                issue("p07_selects_over", Severity::Error, 0xcccc, 32),
                issue("note", Severity::Warning, 0xdddd, 32),
            ],
            runtime_obligations: Vec::new(),
        };
        let mut value = serde_json::to_value(&report).unwrap();
        if let Some(rows) = shaders {
            value["shaders"] = rows;
        }
        serde_json::to_string(&value).unwrap()
    }

    fn shader_rows() -> serde_json::Value {
        serde_json::json!([
            { "title_be": "00000000000000a1", "wave": 32, "stage": "Ps", "words": 900, "bytes": 3600, "ms": 4.5 },
            { "title_be": "00000000000000a2", "wave": 64, "stage": "Cs", "words": 120000, "ms": 80.25, "digest_le": "00000000000000ff" },
            { "title_be": "00000000000000a3", "wave": 32, "stage": "Ms", "bytes": 40000, "ms": 12.0 },
            { "title_be": "00000000000000a4", "wave": 32, "stage": "Vs", "words": 50 }
        ])
    }

    fn run_on(text: &str, line: &str) -> Result<String, String> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!("inspect-report-{}-{}.json", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
        std::fs::write(&path, text).unwrap();
        let result = run_report(&report(&format!("--from-report {} {line}", path.display())));
        std::fs::remove_file(path).unwrap();
        result
    }

    #[test]
    fn report_ranks_slowest_largest_and_failures() {
        let text = synthetic_report(Some(shader_rows()));
        let slow = run_on(&text, "--top-slow 2").unwrap();
        let order: Vec<_> = slow.lines().filter(|l| l.contains(" w")).map(|l| &l[5..21]).collect();
        assert_eq!(order, ["00000000000000a2", "00000000000000a3"], "{slow}");
        assert!(slow.contains("digest=00000000000000ff") && slow.contains("ms=    80.25"), "{slow}");
        let size = run_on(&text, "--top-size 3").unwrap();
        let order: Vec<_> = size.lines().filter(|l| l.contains(" w")).map(|l| &l[5..21]).collect();
        assert_eq!(order, ["00000000000000a2", "00000000000000a3", "00000000000000a1"], "{size}");
        assert!(size.contains("bytes=     40000") && size.contains("words=    10000"), "{size}");
        let failures = run_on(&text, "--failures --max-print 2").unwrap();
        assert!(failures.contains("failing gate g5_budgets violations=3"), "{failures}");
        assert!(failures.contains("issues: 3 error, 1 warning, 0 info"), "{failures}");
        assert!(failures.contains("2  g5_budgets/f62_hot_word_growth") && failures.contains("1  g5_budgets/p07_selects_over"), "{failures}");
        assert!(failures.contains("first 2 of 3 errors:") && failures.contains("g5_budgets/f62_hot_word_growth 000000000000aaaa w32 Ps: f62_hot_word_growth on aaaa"), "{failures}");
        assert!(!failures.contains("cccc"), "--max-print caps the rows: {failures}");
    }

    #[test]
    fn report_without_shader_rows_errors_actionably_and_bad_reports_are_rejected() {
        let text = synthetic_report(None);
        let err = run_on(&text, "--top-slow 3").unwrap_err();
        assert!(err.contains("no per-shader shaders[] rows") && err.contains("2 f62_* size-budget issues"), "{err}");
        assert!(run_on(&text, "--top-size 3").is_err());
        assert!(run_on(&text, "--failures").is_ok());
        let no_ms = synthetic_report(Some(serde_json::json!([{ "title_be": "00000000000000a1", "words": 3 }])));
        assert!(run_on(&no_ms, "--top-slow 1").unwrap_err().contains("no shaders[] row carries"));
        assert!(run_on("{\"schema\": \"other/v1\"}", "--failures").unwrap_err().contains("not a vesuvite-corpus-parity report"));
        assert!(run_on("nope", "--failures").unwrap_err().contains("not JSON"));
    }

    #[test]
    fn debug_flags_parse_with_their_depth_default() {
        let a = compile("ab --reflection --texel-groups --trace-users v12,%3 --trace-users 7");
        assert_eq!((a.reflection, a.texel_groups, a.trace_users.clone(), a.users_depth), (true, true, vec![12, 3, 7], USERS_DEPTH_DEFAULT));
        assert_eq!(compile("ab --trace-users v1 --depth 2").users_depth, 2);
        let plain = compile("ab");
        assert_eq!((plain.reflection, plain.texel_groups, plain.trace_users.is_empty(), plain.users_depth), (false, false, true, 4));
        assert!(compile("ab --compiler v2 --reflection --texel-groups").texel_groups);
        for bad in ["ab --trace-users vx", "ab --trace-users", "ab --depth x"] {
            assert!(parse(&args(bad), "/c").is_err(), "{bad:?}");
        }
    }

    fn abi_with(bindings: usize, caps: &[(u32, u32)]) -> Abi {
        Abi {
            user_data: vec![UserData { index: 4, slot: 1, root: vesuvite_shader::RootType::Table, dword: 2 }],
            root_bindings: (0..bindings).map(|slot| RootBinding { kind: vesuvite_shader::emit_spirv::RootDescKind::Srv, slot: slot as u8 }).collect(),
            half_views: vec![(5, 6)],
            half_accesses: 9,
            constant_reads: vec![(1, 2, 3, 4)],
            lds_meetings: [10, 11],
            loop_caps: caps.iter().map(|&(offset, limit)| LoopCap { offset, limit }).collect(),
            samplers: vec![[1, 2, 3, 4]],
            ..Abi::default()
        }
    }

    fn with_abi(abi: Abi) -> Report {
        report_of(1.0, Built { abi, ..built(synthetic_module(), None, None) })
    }

    #[test]
    fn reflection_prints_every_abi_field() {
        let single = render_reflection(&with_abi(abi_with(1, &[(0x40, 8)])));
        assert!(single.starts_with("== reflection ==\n-- v2 --\n"), "{single}");
        for line in [
            "user_data: index=4 slot=1 root=Table dword=2",
            "root_bindings: Srv slot=0",
            "half_views: (5, 6)",
            "half_accesses: 9",
            "constant_reads: (1, 2, 3, 4)",
            "lds_meetings: [10, 11]",
            "loop_caps: offset=0x40 limit=8",
            "samplers: 00000001 00000002 00000003 00000004",
            "static_samplers: (empty)",
        ] {
            assert!(single.contains(line), "{line:?} in\n{single}");
        }
        assert!(render_reflection(&with_abi(Abi::default())).contains("loop_caps: (empty)\n"));
        let refused = Report { ms: 0.0, outcome: Err(Failure::Panic), facts: None, guest: GuestScan::default() };
        let down = render_reflection(&refused);
        assert!(down.contains("v2: unavailable (PANIC") && !down.contains("user_data:"), "{down}");
    }

    fn view(binding: u32, numeric: &str, dim: u32) -> TexelView {
        TexelView { binding, dim, arrayed: false, ms: false, sampled: 1, numeric: numeric.into(), format: 0, array: String::new() }
    }

    fn with_views(views: Vec<TexelView>) -> Report {
        let mut r = report_of(1.0, built(synthetic_module(), None, None));
        r.facts.as_mut().unwrap().views = views;
        r
    }

    #[test]
    fn texel_groups_list_each_binding_and_the_numeric_census() {
        let single = render_texel_groups(&with_views(vec![view(0, "f32", 1), view(1, "f32", 5), view(2, "u32", 1), view(4, "f32", 1)]));
        assert!(single.starts_with("== texel groups ==\n-- v2 --\n"), "{single}");
        assert!(single.contains("b1: f32 dim=Buffer sampled=1 format=Unknown") && single.contains("bindings: 4 numeric: f32=3 u32=1 i32=0 other=0"), "{single}");
        let refused = Report { ms: 0.0, outcome: Err(Failure::Panic), facts: None, guest: GuestScan::default() };
        assert!(render_texel_groups(&refused).contains("v2: unavailable (PANIC"));
    }

    #[test]
    fn scan_collects_structured_set0_views_sorted_by_binding() {
        let facts = scan_spirv(&synthetic_module());
        let described: Vec<String> = facts.views.iter().map(|v| format!("b{} {}", v.binding, v.text())).collect();
        assert_eq!(described.len(), facts.set0.iter().filter(|l| l.contains("image ")).count(), "{described:?} vs {:?}", facts.set0);
        assert!(facts.views.windows(2).all(|w| w[0].binding <= w[1].binding));
    }

    #[test]
    fn trace_users_walks_arms_effects_and_branches_to_the_depth() {
        let deep = trace_users(WEB_DUMP, &[12], 4);
        assert!(deep.contains("users of v12 (depth 4): v12[b0] v12 :"), "{deep}");
        let at = |needle: &str| deep.find(needle).unwrap_or_else(|| panic!("{needle:?} in\n{deep}"));
        let (l1, l2, l3, l4) = (at("  L1 v20[b1] value"), at("    L2 v30[b2] phi-arm"), at("      L3 v31[b2] value"), at("        L4 b2 branch -> if v31"));
        assert!(l1 < l2 && l2 < l3 && l3 < l4, "{deep}");
        assert!(deep.contains("      L3 e32[b2] effect") && deep.contains("    L2 e32[b2] effect") && deep.contains("(seen)"), "{deep}");
        let shallow = trace_users(WEB_DUMP, &[12], 1);
        assert!(shallow.contains("L1 v20[b1]") && !shallow.contains("L2"), "{shallow}");
        let branch = trace_users(WEB_DUMP, &[13], 3);
        assert!(branch.contains("  L1 b0 branch -> if v13 ?"), "{branch}");
        let merged = trace_users(WEB_DUMP, &[9, 99], 2);
        assert!(merged.contains("L1 v30[b2] phi-arm") && merged.contains("users of v99 (depth 2): not defined in this snapshot") && merged.contains("(no readers)"), "{merged}");
    }

    #[test]
    fn trace_users_cap_reports_the_dropped_lines() {
        let mut ir = String::from("b0 exec=v0 preds=[]\n  v0 : Mask = EntryExec @0x0\n  v1 : S(U32) = Input(UserSgpr(0)) @0x0\n");
        for id in 2..(2 + TRACE_LINES + 5) {
            ir.push_str(&format!("  v{id} : S(U32) = Int(Add, Args {{ len: 1, ids: [ValueId(1), ValueId(0), ValueId(0)] }}) @0x4\n"));
        }
        let out = trace_users(&ir, &[1], 2);
        assert!(out.contains("... 5 more lines (cap 400)") && !out.contains("(no readers)"), "{}", &out[out.len().saturating_sub(120)..]);
    }

    fn rows(n: u32, obligation: &str) -> Vec<RefusalRow> {
        (0..n)
            .map(|i| RefusalRow { title_be: u64::from(100 - i), digest_le: u64::from(i), width: 32, phase: "Lift".into(), offset: Some(0x1a4), obligation: obligation.into() })
            .collect()
    }

    #[test]
    fn classify_keeps_refusals_and_names_decode_failures() {
        let refused = SelectError {
            compiler: CompilerProvenance::V2,
            error: SelectFailure::Refused { phase: vesuvite_shader::v2::contracts::Phase::Wave, offset: Some(0x20), obligation: "no" },
        };
        assert_eq!(classify(refused), ("Wave".to_string(), Some(0x20), "no".to_string()));
        let unsupported = SelectError { compiler: CompilerProvenance::V2, error: SelectFailure::Input(vesuvite_shader::ShaderError::Unsupported { offset: 8, what: "v_foo" }) };
        assert_eq!(classify(unsupported), ("Unsupported".to_string(), Some(8), "v_foo".to_string()));
        let isa = SelectError { compiler: CompilerProvenance::V2, error: SelectFailure::Input(vesuvite_shader::ShaderError::Isa { offset: 4, reason: "bad" }) };
        assert_eq!(classify(isa), ("Isa".to_string(), Some(4), "bad".to_string()));
        let other = SelectError { compiler: CompilerProvenance::V2, error: SelectFailure::Input(vesuvite_shader::ShaderError::NotDxbc) };
        let (phase, offset, text) = classify(other);
        assert_eq!((phase.as_str(), offset), ("Error", None));
        assert!(text.contains("not a DXBC container"), "{text}");
    }

    #[test]
    fn refusal_report_counts_matches_by_obligation_and_caps_printed_rows() {
        let mut all = rows(60, "descriptor words used as data");
        all.extend(rows(3, "program counter read as data"));
        all.extend(rows(2, "unrelated"));
        let text = render_refusals("as data", "header", 500, &all);
        assert!(text.starts_with("header\ntranslations=500 failures=65 matching=63\n"), "{text}");
        assert!(text.contains("matching shaders=60"), "{text}");
        let by: Vec<&str> = text.lines().skip_while(|l| *l != "by obligation:").skip(1).take(2).collect();
        assert_eq!(by, ["      60  descriptor words used as data", "       3  program counter read as data"], "{text}");
        assert!(text.contains("first 50 of 63:") && !text.contains("unrelated"), "{text}");
        assert_eq!(text.lines().filter(|l| l.starts_with("  00000000000000") && l.contains(" w32 Lift 0x1a4 ")).count(), 50, "{text}");
        let first = text.lines().find(|l| l.contains(" w32 Lift")).unwrap();
        assert!(first.starts_with("  0000000000000029 "), "rows sort by title_be ascending: {first}");
        let none = render_refusals("zzz", "h", 2, &all);
        assert!(none.contains("matching=0") && none.contains("first 0 of 0:"), "{none}");
    }

    /// A parseable DXBC container without a DXIL part: every compiler stops at the same input error.
    fn headless_container(digest_le: u64) -> Vec<u8> {
        let mut dxbc = b"DXBC".to_vec();
        dxbc.extend(digest_le.to_le_bytes());
        dxbc.extend(0u64.to_le_bytes());
        dxbc.extend(1u32.to_le_bytes());
        dxbc.extend(32u32.to_le_bytes());
        dxbc.extend(0u32.to_le_bytes());
        dxbc
    }

    #[test]
    fn sweep_reports_only_the_failing_shaders_and_survives_a_mixed_corpus() {
        let (good, bad) = (synthetic_cs_container(0x11), headless_container(0x22));
        assert!(Container::parse(&bad).is_ok(), "the fixture must parse so the corpus keeps it");
        let dir = std::env::temp_dir().join(format!("inspect-refusal-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("corpus.bin");
        let mut data = b"VICPSHD1".to_vec();
        for record in [&good, &bad, &good] {
            data.extend((record.len() as u32).to_le_bytes());
            data.extend(record.iter());
        }
        std::fs::write(&path, &data).unwrap();
        let sweep = RefusalSweep { corpus: &path, needle: "DXIL", compiler: CompilerProvenance::V2, waves: &[32, 64], jobs: 3, limit: None, profile: CliProfile::P00, host_isa_rdna2_aco: false, float_contract: FloatContract::Exact, robust_ssbo_loads: false };
        let text = only_refusal(&sweep).unwrap();
        assert!(text.contains("shaders 2 (non-certifying)") && text.contains("translations=4 failures=2 matching=2"), "the repeated good container is one shader: {text}");
        assert!(text.contains("matching shaders=1") && text.contains("0000000000000022 w32 ") && text.contains("0000000000000022 w64 "), "{text}");
        let limited = RefusalSweep { limit: Some(1), ..sweep };
        assert!(only_refusal(&limited).unwrap().contains("translations=2 failures=0 matching=0"));
        let missed = RefusalSweep { needle: "nothing like this", ..limited };
        assert!(only_refusal(&missed).unwrap().contains("matching=0"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stage_data_dump_lists_every_raw_row_duplicates_and_packed_pairs_included() {
        use vesuvite_shader::{PsInput, StageIo, Usage, VsOutput};
        let out = |row, param, fp16, pack2| VsOutput { usage: Usage::Generic, row, param, fp16, pack2 };
        let vs = StageIo::Vs { inputs: Vec::new(), outputs: vec![out(1, 5, false, false), out(3, 5, true, true), out(4, 0x81, false, false)], fetch_sgpr: None };
        let text = render_stage_data(&vs);
        assert!(text.contains("stage_data: vs output row=1 param=5 usage=Generic fp16=false pack2=false\n"), "{text}");
        assert!(text.contains("stage_data: vs output row=3 param=5 usage=Generic fp16=true pack2=true\n"), "both rows of a shared param print: {text}");
        assert!(text.contains("row=4 param=0x81"), "the primitive bit stays visible: {text}");
        let ps_in = |attr, row| PsInput { usage: Usage::Other(3), row, mask: 0xF, attr, flat: true, fp16: true, pack2: true, row2: 7 };
        let ps = StageIo::Ps { inputs: vec![ps_in(9, 2), ps_in(9, 6)], input_addr: 0, db_shader_control: 0, patches: Vec::new() };
        let text = render_stage_data(&ps);
        assert_eq!(text.matches("stage_data: ps input attr=9 ").count(), 2, "{text}");
        assert!(text.contains("attr=9 row=2 row2=7 mask=0xf usage=Other(3) flat=true fp16=true pack2=true\n"), "{text}");
        assert_eq!(render_stage_data(&StageIo::None), "stage_data: none\n");
    }

    #[test]
    fn reflection_dumps_stage_data_for_a_blob_without_stage_io() {
        let dir = std::env::temp_dir().join(format!("inspect-stage-data-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let blob = dir.join("sd.dxbc");
        std::fs::write(&blob, synthetic_cs_container(0x44)).unwrap();
        let text = run_compile(&compile(&format!("--blob {} --compiler v2 --profile 00 --reflection", blob.display()))).unwrap();
        assert!(text.contains("stage_data: cs "), "a compute program prints its stage data: {text}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn reflection_and_texel_groups_run_end_to_end_on_a_blob() {
        let dir = std::env::temp_dir().join(format!("inspect-abi-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let blob = dir.join("abi.dxbc");
        std::fs::write(&blob, synthetic_cs_container(0x33)).unwrap();
        let text = run_compile(&compile(&format!("--blob {} --profile 00 --reflection --texel-groups --trace-users v0 --depth 2", blob.display()))).unwrap();
        assert!(text.contains("== reflection ==") && text.contains("loop_caps:") && text.contains("half_accesses:"), "{text}");
        assert!(text.contains("== texel groups ==") && text.contains("bindings: "), "{text}");
        assert!(text.contains("== v2 users ==") && text.contains("snapshot Wave") && text.contains("users of v0 (depth 2):"), "{text}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn opt_diff_and_pass_profile_flags_parse_and_reject_from_report_and_json() {
        let default = compile("ab");
        assert_eq!((default.opt_diff, default.pass_profile), (false, false));

        let od = compile("ab --opt-diff");
        assert_eq!((od.opt_diff, od.pass_profile), (true, false));

        let pp = compile("ab --pass-profile");
        assert_eq!((pp.opt_diff, pp.pass_profile), (false, true));

        let both = compile("--opt-diff --pass-profile ab --width 64 --profile 3f --host-isa-rdna2-aco --float-contract nv-observation --robust-ssbo-loads");
        assert_eq!((both.opt_diff, both.pass_profile, both.width, both.profile, both.host_isa_rdna2_aco, both.robust_ssbo_loads), (true, true, 64, CliProfile::P3f, true, true));

        for bad in [
            "--from-report r.json --failures --opt-diff",
            "--from-report r.json --failures --pass-profile",
            "--from-report r.json --top-slow 5 --opt-diff --pass-profile",
            "ab --cost --json --opt-diff",
            "ab --cost --json --pass-profile",
        ] {
            assert!(parse(&args(bad), "/c").is_err(), "{bad:?} must be rejected");
        }
    }

    #[test]
    fn opt_diff_and_pass_profile_run_end_to_end_on_a_blob() {
        let dir = std::env::temp_dir().join(format!("inspect-opt-diff-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let blob = dir.join("cs.dxbc");
        std::fs::write(&blob, synthetic_cs_container(0x5566_7788_1122_3344)).unwrap();

        let od_text = run_compile(&compile(&format!("--blob {} --profile 00 --opt-diff", blob.display()))).unwrap();
        assert!(od_text.starts_with("== opt-diff ==\n"), "{od_text}");
        assert!(od_text.contains("digest=5566778811223344") && od_text.contains("stage=Cs"), "{od_text}");
        assert!(od_text.contains("wave_route:") && od_text.contains("status: [same]") && od_text.contains("spirv_stats:") && od_text.contains("provenance:") && od_text.contains("passes:"), "{od_text}");

        let pp_text = run_compile(&compile(&format!("--blob {} --profile 00 --pass-profile", blob.display()))).unwrap();
        assert!(pp_text.starts_with("== pass-profile ==\n"), "{pp_text}");
        assert!(pp_text.contains("digest=5566778811223344") && pp_text.contains("per-pass timing") && pp_text.contains("outcome: OK") && pp_text.contains("spirv: words="), "{pp_text}");

        let both_text = run_compile(&compile(&format!("--blob {} --profile 00 --opt-diff --pass-profile", blob.display()))).unwrap();
        assert!(both_text.contains("== opt-diff ==\n") && both_text.contains("== pass-profile ==\n"), "{both_text}");

        let bad_blob = dir.join("headless.dxbc");
        std::fs::write(&bad_blob, headless_container(0x99)).unwrap();
        let err_od = run_compile(&compile(&format!("--blob {} --profile 00 --opt-diff", bad_blob.display()))).unwrap();
        assert!(err_od.contains("== opt-diff ==\n") && err_od.contains("N/A") && err_od.contains("unavailable"), "{err_od}");

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
