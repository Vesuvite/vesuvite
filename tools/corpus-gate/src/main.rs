use vesuvite_corpus_gate::accounting;
use vesuvite_corpus_gate::budgets;
use vesuvite_corpus_gate::cost;
use vesuvite_corpus_gate::decoder;
use vesuvite_corpus_gate::descriptor;
use vesuvite_corpus_gate::diff::{self, Allow, Failure, Kind, Options, Report};
use vesuvite_corpus_gate::digest::DigestTable;
use vesuvite_corpus_gate::features;
use vesuvite_corpus_gate::full_digest;
use vesuvite_corpus_gate::interface_diff::sweep;
use vesuvite_corpus_gate::ledger;
use vesuvite_corpus_gate::live;
use vesuvite_corpus_gate::llvm;
use vesuvite_corpus_gate::manifest::{Cell, Manifest};
use vesuvite_corpus_gate::parity::{
    self, BorrowedModule, CliProfile, Counts6, DescriptorInspectResult, GateId, GatePlan, GateReport,
    GateStatus, Issue, ModuleInspector, Observation, Outcome, PARITY_BASELINE_SCHEMA_VERSION,
    PARITY_MODE_PARTIAL, PARITY_SCHEMA_VERSION, PARITY_WAVES, ParityBaselineConfig, ParityReport,
    PartialFilter, PartialSelection, Plan, ProfileOverrides, ReplacementArtifact, ReplacementInventory, Severity,
    ShaderId, SubGateReport, TerminalOutcome, compiler_label, repl_feat_key,
};
use vesuvite_corpus_gate::run::CorpusRecord;
use vesuvite_shader::CompilerProvenance;
use vesuvite_shader::emit_spirv::FloatContract;
use vesuvite_corpus_gate::replacements;
use vesuvite_corpus_gate::run::{self, CorpusParseReport, HelperCensusOptions, ParityRunOptions, RunOptions, RunResult, ValMode};
use vesuvite_corpus_gate::scan::{self, Counts};
use vesuvite_corpus_gate::spirv::ModuleIndex;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

mod inspect;

#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;

const DEFAULT_BASELINE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/baselines/gate0-6e9e6a86.manifest");
const DEFAULT_LLVM_DIR: &str = "/usr/bin";
const MAX_PRINTED: usize = 60;
const COST_REPORT_TOP: usize = 20;
const DEFAULT_HELPER_CENSUS_TOP_SLOW: usize = 15;
const DEFAULT_DECOMPILE_BENCH_TOP_SLOW: usize = 10;
const DEFAULT_PASS_PROFILE_TOP_ROWS: usize = 25;
const SUB_G2_MODULES: &str = "g2_module_features";
const SUB_G2_REPLACEMENTS: &str = "g2_replacement_features";

const USAGE: &str = "usage: corpus-gate <generate|check> [options]   (see `corpus-gate inspect --help`: v2 compiler debugger, SPIR-V diff/export, report triage)
  --corpus <path>            created-shaders.bin (VICPSHD1), default the user cache
  --baseline <path>          pinned manifest, default baselines/gate0-6e9e6a86.manifest
  --out <path>               generate: write here instead of --baseline
  --force                    generate: overwrite an existing manifest
  --dump <path>              check: also write the current manifest here
  --digest-out <path>        check: write deterministic sorted (hash, wave, status, digest) blake3 TSV (honors --waves, --profile, --float-contract, --robust-ssbo-loads, --jobs)
  --full-digest-out <path>   check: instead of the baseline gate, write digests of code and reflection for every variant of every program (quad mask,
                             two-source blending, generated quad stage); honors --waves, --profile, --float-contract, --robust-ssbo-loads, --only, --limit
  --half-chains <path>       check: instead of the baseline gate, list every float rounded to a half and widened again that reaches the driver unguarded, for every
                             variant of every program; exit 1 on any that moves alone lead through. Honors the options of --full-digest-out
  --barrier-order <path>     check: instead of the baseline gate, list every group barrier of the console, and every fence between the halves of a wave, that lets two
                             accesses to one picture or buffer pass each other or leaves a write unseen; exit 1 on any. Honors the options of --full-digest-out
  --full-digest-against <path>  check: name every row that differs from such a file; exit 1 on any
  --evaluate <out.tsv>       check: instead of the baseline gate, run every program on the CPU over made-up worlds and say which are followed to their
                             end; needs --pipelines <pipelines.jsonl> (which programs are drawn), --runs <n> per program (default 16)
  --waves 32,64              host wave sizes to translate for
  --jobs <n>                 worker threads, default all cores
  --compiler <v2>            shader compiler, default and only value v2 (optional; accepted for CLI compatibility)
  --float-contract <exact|nv-observation>  v2 float emission contract for every translation, default exact (production NV selects nv-observation)
  --driver-floats none|casts|halves|all  what the device's compiler is taken to do with float to integer conversions and rounded halves, default none (the live 4090 passes all)
  --robust-ssbo-loads [on|off]  v2 D3 unguarded set-0 SSBO loads under pipeline robustness, default off (bare flag enables on)
  --cost-report              check --parity: static cost census of the parity run's translated modules (proxy SASS = 0.853 x weighted ops, blocks, compute vs
                             graphics, native-floor class > 25k native insns, S-1 key census); N = every translated module (about 38k at both waves), no re-translation,
                             cost <= ~5% of the run's CPU; prints after the gates and never changes the verdict
  --cost-json <path>         check --cost-report: also write per-module rows (vesuvite-corpus-cost/v1)
  --limit <n>                first n unique shaders only (non-certifying debug mode in --parity)
  --only <h1[,h2...]>        check --parity: non-certifying debug subset by 16-hex title_be/digest_le
  --only-blake3 <h1[,h2...]> check --parity: non-certifying debug subset by 16-hex BLAKE3 title_be only
  --only-refusal <substr>    check: non-certifying sweep; counts translation failures whose obligation contains <substr>, by obligation, plus the first 50
                             (title_be digest_le width phase offset obligation) rows; honors --compiler, --width, --profile, --limit, --jobs
  --width 32|64              check --only-refusal / --helper-census: one host wave size (same as --waves <n>)
  --profile 00|07|0f|37|3f   00 = bare defaults; 07 = parity gate defaults (default for --only-refusal, --helper-census, --parity; standard check/generate
                             default 00); 0f = live NV (07 + native_half); 37 = live RADV (07 + ftz32 + preserve32 + 32_BIT_ONLY); 3f = target RADV (37 + native_half)
  --host-isa-rdna2-aco       enable the RDNA2/ACO host-ISA lowering fact (check / generate --out)
  --helper-census            check: fast non-parity census of helper call buckets, WaveModel/EntryFp32Mode distribution and OpControlBarrier/OpSelect/OpPhi/
                             Float16/Float64 counts without the LLVM 23 G3Decoder (honors --waves/--width, --profile, --float-contract, --robust-ssbo-loads,
                             --host-isa-rdna2-aco, --jobs, --limit)
  --spirv-val-sample <n>     also run external spirv-val on about n shaders per wave
  --spirv-val-changed        check: run external spirv-val on shaders whose fingerprint changed
  --spirv-val-all            run external spirv-val on every translated shader
  --spirv-val-bin <path>     override in-process validation with an explicit external spirv-val binary
  --allow <file>             check: lines of `<hash> <kind>` that may fail
  --barrier-slack <n>        check: per-shader OpControlBarrier increase allowed, default 0
  --barrier-total-pct <p>    check: fail when total OpControlBarrier grows over p percent
  --gate-dead-latch          check: fail on dead_latch growth (default on)
  --no-gate-dead-latch       check: disable dead_latch gating (non-parity only)
  --gate-decoder             check: run LLVM 23 native decoder cross-check (mandatory in parity)
  --parity                   check: run all 7 static 100%-corpus parity gates
  --capture-parity <dir>     check: capture candidate faults/budgets/isa baselines into <dir>
  --replacement-dir <path>   compiled replacement .spv directory (required in parity modes)
  --shader-src-dir <path>    shaders/replace HLSL directory (auto-discovered when present)
  --llvm-dir <path>          directory containing llvm-mc and llvm-objdump (default /usr/bin)
  --parity-baseline <dir>    directory with parity-v1.json, live-v1.json, faults/budgets/isa
  --json <path>              write vesuvite-corpus-parity/v1 JSON report ('-' for stdout, human to stderr)
  --decompile-bench-json <path>  check: write vesuvite-corpus-decompile-bench/v1 JSON latency & pass-profile report
  --pass-profile             check: collect per-pass v2 CPU breakdown after translation (0 overhead when off)
  --top-slow <n>             check: print the n slowest translated shaders per wave (default 15 with --helper-census, 10 with --decompile-bench-json)
  --max-print <n>            check: failures printed, default 60";

struct Cli {
    command: String,
    corpus: PathBuf,
    baseline: PathBuf,
    out: Option<PathBuf>,
    force: bool,
    dump: Option<PathBuf>,
    digest_out: Option<PathBuf>,
    full_digest: full_digest::Args,
    half_chains: Option<PathBuf>,
    barrier_order: Option<PathBuf>,
    evaluate: sweep::Args,
    waves: Vec<u32>,
    jobs: usize,
    selection: PartialSelection,
    compiler: CompilerProvenance,
    val_mode: ValMode,
    spirv_val: Option<PathBuf>,
    allow: Option<PathBuf>,
    barrier_slack: u32,
    barrier_total_pct: Option<f64>,
    gate_dead_latch: bool,
    saw_spirv_val_sample: bool,
    saw_spirv_val_changed: bool,
    saw_spirv_val_bin: bool,
    saw_parity_baseline: bool,
    saw_non_parity_waves: bool,
    saw_no_gate_dead_latch: bool,
    saw_allow: bool,
    saw_only: bool,
    only_refusal: Option<String>,
    profile: CliProfile,
    host_isa_rdna2_aco: bool,
    helper_census: bool,
    saw_width: bool,
    saw_waves: bool,
    saw_profile: bool,
    max_print: usize,
    parity: bool,
    capture_parity: Option<PathBuf>,
    replacement_dir: Option<PathBuf>,
    shader_src_dir: Option<PathBuf>,
    llvm_dir: PathBuf,
    gate_decoder: bool,
    parity_baseline: Option<PathBuf>,
    json: Option<PathBuf>,
    float_contract: FloatContract,
    robust_ssbo_loads: bool,
    driver_floats: vesuvite_shader::DriverFloats,
    cost_report: bool,
    cost_json: Option<PathBuf>,
    decompile_bench_json: Option<PathBuf>,
    pass_profile: bool,
    top_slow: Option<usize>,
}

struct ParityInspector {
    guest: BTreeMap<ShaderId, parity::GuestScan>,
    audit: parity::SpirvAudit,
    cost: Option<cost::CostAudit>,
}

impl ParityInspector {
    fn new(records: &[CorpusRecord<'_>], cost_report: bool) -> Self {
        let guest = records.iter().map(|rec| (rec.id, parity::GuestScan::of_container(rec.bytes))).collect();
        Self { guest, audit: parity::SpirvAudit::default(), cost: cost_report.then(cost::CostAudit::default) }
    }
}

impl ModuleInspector for ParityInspector {
    fn inspect_descriptor(&self, m: &BorrowedModule<'_>) -> DescriptorInspectResult {
        descriptor::inspect_module(m)
    }

    fn inspect_features(&self, m: &BorrowedModule<'_>) -> Vec<Issue> {
        let mut issues = features::inspect_module(m);
        if m.is_replacement {
            return issues;
        }
        let scan = parity::SpirvScan::of(&m.shader.spirv);
        let guest = self.guest.get(&m.key.id).copied().unwrap_or_default();
        self.audit.observe(m.key, &scan, guest);
        if let Some(audit) = &self.cost {
            audit.observe_module(m.key, m.stage, guest.rdna2_insns, m.index);
        }
        if scan.unexpected_float64(guest.uses_f64) {
            issues.push(parity::unexpected_float64_issue(SUB_G2_MODULES, m.key, Some(m.stage)));
        }
        if let Some(ratio) = scan.exceeds_expansion_ceiling(guest) {
            issues.push(parity::expansion_ceiling_issue(SUB_G2_MODULES, m.key, Some(m.stage), ratio, scan.spirv_insns, guest.rdna2_insns));
        }
        issues
    }

    fn scan_parity(&self, words: &[u32], index: &ModuleIndex<'_>) -> Result<Counts, String> {
        scan::scan_parity(words, index)
    }
}

fn parse_args(args: &[String]) -> Result<Cli, String> {
    let mut it = args.iter().peekable();
    let command = it.next().ok_or("missing subcommand")?.clone();
    if command != "generate" && command != "check" {
        return Err(format!("unknown subcommand {command:?}"));
    }
    let mut cli = Cli {
        command,
        corpus: run::default_corpus(),
        baseline: PathBuf::from(DEFAULT_BASELINE),
        out: None,
        force: false,
        dump: None,
        digest_out: None,
        full_digest: full_digest::Args::default(),
        half_chains: None,
        barrier_order: None,
        evaluate: sweep::Args::default(),
        waves: vec![32, 64],
        jobs: std::thread::available_parallelism().map_or(4, |n| n.get()),
        selection: PartialSelection::default(),
        compiler: CompilerProvenance::V2,
        val_mode: ValMode::None,
        spirv_val: None,
        allow: None,
        barrier_slack: 0,
        barrier_total_pct: None,
        gate_dead_latch: true,
        saw_spirv_val_sample: false,
        saw_spirv_val_changed: false,
        saw_spirv_val_bin: false,
        saw_parity_baseline: false,
        saw_non_parity_waves: false,
        saw_no_gate_dead_latch: false,
        saw_allow: false,
        saw_only: false,
        only_refusal: None,
        profile: CliProfile::P07,
        host_isa_rdna2_aco: false,
        helper_census: false,
        saw_width: false,
        saw_waves: false,
        saw_profile: false,
        max_print: MAX_PRINTED,
        parity: false,
        capture_parity: None,
        replacement_dir: None,
        shader_src_dir: None,
        llvm_dir: PathBuf::from(DEFAULT_LLVM_DIR),
        gate_decoder: false,
        parity_baseline: None,
        json: None,
        float_contract: FloatContract::Exact,
        robust_ssbo_loads: false,
        driver_floats: vesuvite_shader::DriverFloats::NONE,
        cost_report: false,
        cost_json: None,
        decompile_bench_json: None,
        pass_profile: false,
        top_slow: None,
    };
    while let Some(flag) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or(format!("{name} needs a value"));
        match flag.as_str() {
            "--corpus" => cli.corpus = value(flag)?.into(),
            "--baseline" => cli.baseline = value(flag)?.into(),
            "--out" => cli.out = Some(value(flag)?.into()),
            "--dump" => cli.dump = Some(value(flag)?.into()),
            "--digest-out" => cli.digest_out = Some(value(flag)?.into()),
            "--half-chains" => cli.half_chains = Some(value(flag)?.into()),
            "--barrier-order" => cli.barrier_order = Some(value(flag)?.into()),
            "--full-digest-out" | "--full-digest-against" => cli.full_digest.set(flag, value(flag)?)?,
            "--evaluate" | "--pipelines" | "--runs" => cli.evaluate.set(flag, value(flag)?)?,
            "--allow" | "--allowlist" => {
                cli.allow = Some(value(flag)?.into());
                cli.saw_allow = true;
            }
            "--spirv-val-bin" => {
                cli.spirv_val = Some(value(flag)?.into());
                cli.saw_spirv_val_bin = true;
            }
            "--force" => cli.force = true,
            "--gate-dead-latch" => cli.gate_dead_latch = true,
            "--no-gate-dead-latch" => {
                cli.gate_dead_latch = false;
                cli.saw_no_gate_dead_latch = true;
            }
            "--parity" => cli.parity = true,
            "--capture-parity" => cli.capture_parity = Some(value(flag)?.into()),
            "--replacement-dir" => cli.replacement_dir = Some(value(flag)?.into()),
            "--shader-src-dir" => cli.shader_src_dir = Some(value(flag)?.into()),
            "--llvm-dir" => cli.llvm_dir = value(flag)?.into(),
            "--gate-decoder" => cli.gate_decoder = true,
            "--parity-baseline" => {
                cli.parity_baseline = Some(value(flag)?.into());
                cli.saw_parity_baseline = true;
            }
            "--json" => cli.json = Some(value(flag)?.into()),
            "--float-contract" => cli.float_contract = run::parse_float_contract(flag, &value(flag)?)?,
            "--robust-ssbo-loads" => {
                cli.robust_ssbo_loads = match it.peek() {
                    Some(next) if !next.starts_with('-') => {
                        let v = it.next().expect("peeked value");
                        run::parse_robust_ssbo_loads(flag, v)?
                    }
                    _ => true,
                };
            }
            other if other.starts_with("--robust-ssbo-loads=") => {
                let v = other.strip_prefix("--robust-ssbo-loads=").expect("prefix");
                cli.robust_ssbo_loads = run::parse_robust_ssbo_loads("--robust-ssbo-loads", v)?;
            }
            "--cost-report" => cli.cost_report = true,
            "--cost-json" => cli.cost_json = Some(value(flag)?.into()),
            "--decompile-bench-json" => cli.decompile_bench_json = Some(value(flag)?.into()),
            "--pass-profile" => cli.pass_profile = true,
            "--waves" | "--wave" => {
                let parsed_waves: Vec<u32> = value(flag)?
                    .split(',')
                    .map(|w| w.trim().parse::<u32>().map_err(|e| format!("{flag}: {e}")))
                    .collect::<Result<_, _>>()?;
                if parsed_waves.is_empty() || parsed_waves.iter().any(|&w| w != 32 && w != 64) {
                    return Err("--waves takes 32 and/or 64".to_string());
                }
                let mut sorted = parsed_waves.clone();
                sorted.sort_unstable();
                sorted.dedup();
                if sorted != PARITY_WAVES {
                    cli.saw_non_parity_waves = true;
                }
                let mut seen_waves = BTreeSet::new();
                cli.waves = parsed_waves.into_iter().filter(|w| seen_waves.insert(*w)).collect();
                cli.saw_waves = true;
            }
            "--width" => {
                cli.waves = vec![match value(flag)?.as_str() {
                    "32" => 32,
                    "64" => 64,
                    other => return Err(format!("--width takes 32 or 64, got {other:?}")),
                }];
                cli.saw_width = true;
            }
            "--profile" => {
                cli.profile = CliProfile::parse(flag, &value(flag)?)?;
                cli.saw_profile = true;
            }
            "--host-isa-rdna2-aco" => cli.host_isa_rdna2_aco = true,
            "--driver-floats" => cli.driver_floats = run::parse_driver_floats(flag, &value(flag)?)?,
            "--helper-census" => cli.helper_census = true,
            "--only-refusal" => cli.only_refusal = Some(value(flag)?),
            "--jobs" => cli.jobs = value(flag)?.parse().map_err(|e| format!("--jobs: {e}"))?,
            "--limit" => {
                cli.selection.limit = Some(value(flag)?.parse().map_err(|e| format!("--limit: {e}"))?);
            }
            "--compiler" => cli.compiler = parity::parse_compiler(&value(flag)?)?,
            "--only" | "--only-blake3" => {
                let raw = value(flag)?;
                let list = if flag == "--only" { &mut cli.selection.only } else { &mut cli.selection.only_blake3 };
                for h in parity::parse_hash_list(flag, &raw)? {
                    if list.contains(&h) {
                        return Err(format!("{flag} contains duplicate hash {}", parity::format_hex64(h)));
                    }
                    list.push(h);
                }
                cli.saw_only = true;
            }
            "--max-print" => cli.max_print = value(flag)?.parse().map_err(|e| format!("--max-print: {e}"))?,
            "--top-slow" => cli.top_slow = Some(value(flag)?.parse().map_err(|e| format!("--top-slow: {e}"))?),
            "--barrier-slack" => {
                cli.barrier_slack = value(flag)?.parse().map_err(|e| format!("--barrier-slack: {e}"))?;
            }
            "--barrier-total-pct" => {
                cli.barrier_total_pct = Some(value(flag)?.parse().map_err(|e| format!("--barrier-total-pct: {e}"))?);
            }
            "--spirv-val-sample" => {
                cli.val_mode = ValMode::Sample(value(flag)?.parse().map_err(|e| format!("--spirv-val-sample: {e}"))?);
                cli.saw_spirv_val_sample = true;
            }
            "--spirv-val-changed" => {
                cli.val_mode = ValMode::Changed;
                cli.saw_spirv_val_changed = true;
            }
            "--spirv-val-all" => cli.val_mode = ValMode::All,
            other => return Err(format!("unknown option {other:?}")),
        }
    }
    if cli.waves.is_empty() || cli.jobs == 0 {
        return Err("--waves and --jobs must not be empty or zero".to_string());
    }
    if cli.cost_json.is_some() && !cli.cost_report {
        return Err("--cost-json needs --cost-report".to_string());
    }
    if cli.cost_report && (cli.command != "check" || !(cli.parity || cli.capture_parity.is_some())) {
        return Err("--cost-report reads the translated modules of a parity run: use check --parity (or --capture-parity)".to_string());
    }
    if let Some(digest_path) = cli.digest_out.as_deref()
        && (digest_path.as_os_str().is_empty() || is_stdout_path(digest_path))
    {
        return Err("--digest-out requires a non-empty file path ('-' is not supported)".to_string());
    }
    if let Some(bench_path) = cli.decompile_bench_json.as_deref()
        && (bench_path.as_os_str().is_empty() || is_stdout_path(bench_path))
    {
        return Err("--decompile-bench-json requires a non-empty file path ('-' is not supported)".to_string());
    }
    if own_sweep(&cli) && (cli.command == "generate" || other_sweep(&cli)) {
        return Err("--full-digest-* and --evaluate run a check of their own, without another output or gate".to_string());
    }
    if cli.command == "generate" {
        if cli.digest_out.is_some() {
            return Err("--digest-out is only supported with the check subcommand".to_string());
        }
        if cli.decompile_bench_json.is_some() || cli.pass_profile {
            return Err("--decompile-bench-json and --pass-profile are only supported with the check subcommand".to_string());
        }
        if cli.float_contract != FloatContract::Exact && cli.out.is_none() {
            return Err("generate --float-contract nv-observation would overwrite the exact baseline; give --out to write it elsewhere".to_string());
        }
        if cli.robust_ssbo_loads && cli.out.is_none() {
            return Err("generate --robust-ssbo-loads would overwrite the default baseline; give --out to write it elsewhere".to_string());
        }
        if cli.driver_floats != vesuvite_shader::DriverFloats::NONE && cli.out.is_none() {
            return Err("generate --driver-floats would overwrite the default baseline; give --out to write it elsewhere".to_string());
        }
        if cli.host_isa_rdna2_aco && cli.out.is_none() {
            return Err("generate --host-isa-rdna2-aco would overwrite the default baseline; give --out to write it elsewhere".to_string());
        }
        if cli.saw_profile && cli.out.is_none() {
            return Err("generate --profile would overwrite the default baseline; give --out to write it elsewhere".to_string());
        }
        if cli.helper_census {
            return Err("--helper-census is only supported with the check subcommand".to_string());
        }
        if cli.top_slow.is_some() {
            return Err("--top-slow is only supported with the check subcommand".to_string());
        }
        if cli.only_refusal.is_some() || cli.saw_width {
            return Err("--only-refusal and --width are only supported with the check subcommand".to_string());
        }
        if cli.saw_spirv_val_changed || matches!(cli.val_mode, ValMode::Changed) {
            return Err("--spirv-val-changed needs a baseline to compare against; use it with check".to_string());
        }
        if cli.selection.limit.is_some() && cli.out.is_none() {
            return Err("generate --limit would write a partial baseline; give --out to write it elsewhere".to_string());
        }
        if cli.parity
            || cli.capture_parity.is_some()
            || cli.parity_baseline.is_some()
            || cli.json.is_some()
            || cli.gate_decoder
            || cli.saw_only
        {
            return Err(
                "parity, --only, --only-blake3 and decoder flags are only supported with the check subcommand".to_string(),
            );
        }
        return Ok(cli);
    }
    if cli.parity && cli.capture_parity.is_some() {
        return Err("--parity and --capture-parity cannot be combined".to_string());
    }
    let parity_mode = cli.parity || cli.capture_parity.is_some();
    validate_only_refusal(&cli, parity_mode)?;
    if !parity_mode && cli.saw_only && !own_sweep(&cli) {
        return Err("--only and --only-blake3 are only supported with --parity".to_string());
    }
    if !parity_mode && cli.json.is_some() {
        return Err("--json is only supported with --parity or --capture-parity".to_string());
    }
    if parity_mode {
        validate_parity_cli(&cli)?;
    }
    Ok(cli)
}

/// The full digest and the evaluator run instead of the baseline gate.
fn own_sweep(cli: &Cli) -> bool {
    cli.full_digest.wanted() || cli.evaluate.wanted() || cli.half_chains.is_some() || cli.barrier_order.is_some()
}

/// Whether the command line asks for an output or a gate that such a run would silently leave out.
fn other_sweep(cli: &Cli) -> bool {
    [cli.full_digest.wanted(), cli.evaluate.wanted(), cli.half_chains.is_some(), cli.barrier_order.is_some()].into_iter().filter(|&w| w).count() > 1
        || cli.parity
        || cli.capture_parity.is_some()
        || cli.only_refusal.is_some()
        || cli.helper_census
        || cli.digest_out.is_some()
        || cli.dump.is_some()
        || cli.json.is_some()
        || cli.decompile_bench_json.is_some()
        || cli.pass_profile
        || cli.gate_decoder
        || cli.saw_allow
        || !matches!(cli.val_mode, ValMode::None)
}

/// `--only-refusal` and `--helper-census` are non-certifying diagnostics: neither mixes with parity, capture, `--only*`, `--json`, `--dump`, `--digest-out` or each other.
fn validate_only_refusal(cli: &Cli, parity_mode: bool) -> Result<(), String> {
    if cli.helper_census {
        return validate_helper_census(cli, parity_mode);
    }
    if cli.only_refusal.is_none() {
        if cli.saw_width {
            return Err("--width is only supported with --only-refusal or --helper-census".to_string());
        }
        if cli.saw_profile
            && !parity_mode
            && cli.digest_out.is_none()
            && !own_sweep(cli)
            && cli.decompile_bench_json.is_none()
            && !cli.pass_profile
        {
            return Err("--profile is only supported with --only-refusal, --helper-census, --digest-out, --decompile-bench-json, --pass-profile or --parity".to_string());
        }
        return Ok(());
    }
    if parity_mode
        || cli.saw_only
        || cli.json.is_some()
        || cli.dump.is_some()
        || cli.digest_out.is_some()
        || cli.decompile_bench_json.is_some()
        || cli.pass_profile
        || cli.top_slow.is_some()
    {
        return Err("--only-refusal is a diagnostic sweep; it cannot be combined with --parity, --capture-parity, --only, --only-blake3, --json, --dump, --digest-out, --decompile-bench-json, --pass-profile or --top-slow".to_string());
    }
    if cli.saw_width && cli.saw_waves {
        return Err("--width and --waves both pick the host wave; give one".to_string());
    }
    if cli.selection.limit == Some(0) {
        return Err("--limit must be >= 1".to_string());
    }
    Ok(())
}

fn validate_helper_census(cli: &Cli, parity_mode: bool) -> Result<(), String> {
    if cli.only_refusal.is_some() {
        return Err("--only-refusal and --helper-census cannot be combined".to_string());
    }
    if parity_mode
        || cli.saw_only
        || cli.json.is_some()
        || cli.dump.is_some()
        || cli.digest_out.is_some()
        || cli.decompile_bench_json.is_some()
        || cli.pass_profile
        || cli.gate_decoder
        || cli.cost_report
    {
        return Err("--helper-census is a diagnostic census; it cannot be combined with --parity, --capture-parity, --only, --only-blake3, --json, --dump, --digest-out, --decompile-bench-json, --pass-profile, --gate-decoder or --cost-report".to_string());
    }
    if cli.saw_width && cli.saw_waves {
        return Err("--width and --waves both pick the host wave; give one".to_string());
    }
    if cli.selection.limit == Some(0) {
        return Err("--limit must be >= 1".to_string());
    }
    Ok(())
}

fn validate_parity_cli(cli: &Cli) -> Result<(), String> {
    cli.selection.validate(cli.capture_parity.is_some())?;
    let mut sorted_waves = cli.waves.clone();
    sorted_waves.sort_unstable();
    sorted_waves.dedup();
    if cli.saw_non_parity_waves || sorted_waves != PARITY_WAVES {
        return Err(format!(
            "parity mode requires both waves 32 and 64 (got {:?})",
            cli.waves
        ));
    }
    if cli.saw_profile && cli.profile.is_bare() {
        return Err("--profile 00 is forbidden in parity mode".to_string());
    }
    if !cli.gate_dead_latch || cli.saw_no_gate_dead_latch {
        return Err("--no-gate-dead-latch is forbidden in parity mode".to_string());
    }
    if cli.saw_spirv_val_bin || cli.spirv_val.is_some() {
        return Err("--spirv-val-bin is forbidden in parity mode (in-process validator required)".to_string());
    }
    if cli.saw_spirv_val_sample
        || cli.saw_spirv_val_changed
        || matches!(cli.val_mode, ValMode::Sample(_) | ValMode::Changed)
    {
        return Err("--spirv-val-sample and --spirv-val-changed are forbidden in parity mode".to_string());
    }
    if cli.saw_allow || cli.allow.is_some() {
        return Err("--allow/--allowlist is forbidden in parity mode".to_string());
    }
    if cli.replacement_dir.is_none() {
        return Err("--replacement-dir is required in parity mode".to_string());
    }
    if cli.capture_parity.is_some() && (!cli.saw_parity_baseline || cli.parity_baseline.is_none()) {
        return Err("--parity-baseline is required with --capture-parity".to_string());
    }
    Ok(())
}

fn read_baseline(path: &Path) -> Result<Manifest, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read baseline {}: {e}", path.display()))?;
    Manifest::parse(&text).map_err(|e| format!("baseline {}: {e}", path.display()))
}

fn resolve_parity_baseline_dir(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(dir) = explicit {
        if !dir.is_dir() {
            return Err(format!("--parity-baseline {} does not exist or is not a directory", dir.display()));
        }
        return Ok(dir.to_path_buf());
    }
    let cwd_default = PathBuf::from("tools/corpus-gate/baselines");
    if cwd_default.is_dir() {
        return Ok(cwd_default);
    }
    let manifest_default = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/baselines"));
    if manifest_default.is_dir() {
        return Ok(manifest_default);
    }
    Err(format!(
        "cannot locate parity baseline directory (tried {} and {})",
        cwd_default.display(),
        manifest_default.display()
    ))
}

fn resolve_shader_src_dir(explicit: Option<&Path>) -> Result<Option<PathBuf>, String> {
    if let Some(dir) = explicit {
        if !dir.is_dir() {
            return Err(format!("--shader-src-dir {} does not exist or is not a directory", dir.display()));
        }
        return Ok(Some(dir.to_path_buf()));
    }
    let cwd_rel = PathBuf::from("shaders/replace");
    if cwd_rel.is_dir() {
        return Ok(Some(cwd_rel));
    }
    let repo_rel = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
    if repo_rel.is_dir() {
        return Ok(Some(repo_rel));
    }
    Ok(None)
}

fn paths_refer_to_same_dir(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn probe_dir_writable(dir: &Path, label: &str) -> Result<(), String> {
    static PROBE_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
    let probe = dir.join(format!(".vesuvite-corpus-gate-probe-{}-{seq}", std::process::id()));
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
        .map_err(|e| format!("{label} {} is not writable: {e}", dir.display()))?;
    drop(file);
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

fn validate_capture_destination_shape(cap_dir: &Path, baseline_dir: &Path) -> Result<(), String> {
    if cap_dir.as_os_str().is_empty() {
        return Err("--capture-parity path must not be empty".to_string());
    }
    if paths_refer_to_same_dir(cap_dir, baseline_dir) {
        return Err(format!(
            "--capture-parity {} must not point to --parity-baseline {}",
            cap_dir.display(),
            baseline_dir.display()
        ));
    }
    if std::fs::symlink_metadata(cap_dir).is_ok() && !cap_dir.is_dir() {
        return Err(format!("--capture-parity {} exists and is not a directory", cap_dir.display()));
    }
    for anc in cap_dir.ancestors().skip(1) {
        if !anc.as_os_str().is_empty() && std::fs::symlink_metadata(anc).is_ok() && !anc.is_dir() {
            return Err(format!(
                "--capture-parity {} has non-directory ancestor {}",
                cap_dir.display(),
                anc.display()
            ));
        }
    }
    if cap_dir.is_dir() {
        for name in ["isa-v1.tsv", "budgets-v1.tsv", "faults-v1.json"] {
            let candidate = cap_dir.join(name);
            if candidate.is_dir() {
                return Err(format!(
                    "--capture-parity candidate path {} is a directory",
                    candidate.display()
                ));
            }
        }
    }
    Ok(())
}

fn is_stdout_path(path: &Path) -> bool {
    path.as_os_str() == std::ffi::OsStr::new("-")
}

fn validate_json_destination_shape(label: &str, json_path: &Path) -> Result<(), String> {
    if is_stdout_path(json_path) {
        return Ok(());
    }
    if json_path.as_os_str().is_empty() {
        return Err(format!("{label} path must not be empty"));
    }
    if json_path.is_dir() {
        return Err(format!("{label} {} is a directory", json_path.display()));
    }
    if json_path.to_string_lossy().ends_with(std::path::MAIN_SEPARATOR) {
        return Err(format!("{label} {} must be a file path, not a directory", json_path.display()));
    }
    for anc in json_path.ancestors().skip(1) {
        if !anc.as_os_str().is_empty() && std::fs::symlink_metadata(anc).is_ok() && !anc.is_dir() {
            return Err(format!(
                "{label} {} has non-directory ancestor {}",
                json_path.display(),
                anc.display()
            ));
        }
    }
    Ok(())
}

const CAPTURE_CANDIDATE_FILES: [&str; 3] = ["isa-v1.tsv", "budgets-v1.tsv", "faults-v1.json"];
const BASELINE_INPUT_FILES: [&str; 5] = [
    "parity-v1.json",
    "live-v1.json",
    "faults-v1.json",
    "budgets-v1.tsv",
    "isa-v1.tsv",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileIdentity {
    dev: u64,
    ino: u64,
}

fn file_identity(path: &Path) -> Option<FileIdentity> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(path).ok().map(|m| FileIdentity { dev: m.dev(), ino: m.ino() })
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

fn resolve_planned_path_checked(path: &Path, expect_file: bool) -> Result<PathBuf, String> {
    use std::collections::VecDeque;
    use std::ffi::OsString;

    enum Step {
        #[cfg(not(unix))]
        Prefix(OsString),
        Root,
        Parent,
        Normal(OsString),
        RequireDir,
    }

    fn push_raw_segments_front(p: &Path, queue: &mut VecDeque<Step>) {
        let mut steps = Vec::new();
        #[cfg(unix)]
        {
            use std::ffi::OsStr;
            use std::os::unix::ffi::OsStrExt;
            let bytes = p.as_os_str().as_bytes();
            if bytes.starts_with(b"/") {
                steps.push(Step::Root);
            }
            for seg in bytes.split(|&b| b == b'/') {
                if seg.is_empty() {
                    continue;
                }
                if seg == b"." {
                    steps.push(Step::RequireDir);
                } else if seg == b".." {
                    steps.push(Step::Parent);
                } else {
                    steps.push(Step::Normal(OsStr::from_bytes(seg).to_os_string()));
                }
            }
            if bytes.ends_with(b"/") {
                steps.push(Step::RequireDir);
            }
        }
        #[cfg(not(unix))]
        {
            use std::path::Component;
            let raw = p.to_string_lossy();
            for comp in p.components() {
                match comp {
                    Component::Prefix(pr) => {
                        steps.push(Step::Prefix(pr.as_os_str().to_os_string()));
                    }
                    Component::RootDir => steps.push(Step::Root),
                    Component::CurDir => steps.push(Step::RequireDir),
                    Component::ParentDir => steps.push(Step::Parent),
                    Component::Normal(n) => steps.push(Step::Normal(n.to_os_string())),
                }
            }
            if raw.ends_with(std::path::MAIN_SEPARATOR)
                || raw.ends_with('/')
                || raw.ends_with("/.")
                || raw.ends_with("\\.")
            {
                steps.push(Step::RequireDir);
            }
        }
        for s in steps.into_iter().rev() {
            queue.push_front(s);
        }
    }

    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("resolve current dir for {}: {e}", path.display()))?
            .join(path)
    };
    let mut queue = VecDeque::new();
    push_raw_segments_front(&abs, &mut queue);
    let mut resolved = PathBuf::new();
    let mut symlinks_followed = 0usize;
    let mut ended_as_dir = false;
    while let Some(step) = queue.pop_front() {
        match step {
            #[cfg(not(unix))]
            Step::Prefix(pr) => resolved.push(pr),
            Step::Root => resolved.push(Path::new(std::path::MAIN_SEPARATOR_STR)),
            Step::RequireDir => {
                if let Ok(meta) = std::fs::symlink_metadata(&resolved)
                    && !meta.file_type().is_dir()
                {
                    return Err(format!("{} is not a directory", resolved.display()));
                }
                if queue.is_empty() {
                    ended_as_dir = true;
                }
            }
            Step::Parent => {
                if let Ok(meta) = std::fs::symlink_metadata(&resolved)
                    && !meta.file_type().is_dir()
                {
                    return Err(format!("{} is not a directory", resolved.display()));
                }
                if resolved.parent().is_some() {
                    resolved.pop();
                }
                if queue.is_empty() {
                    ended_as_dir = true;
                }
            }
            Step::Normal(name) => {
                let next = resolved.join(&name);
                match std::fs::symlink_metadata(&next) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        symlinks_followed += 1;
                        if symlinks_followed > 40 {
                            return Err(format!("symlink loop resolving {}", path.display()));
                        }
                        let target = std::fs::read_link(&next)
                            .map_err(|e| format!("read symlink {}: {e}", next.display()))?;
                        if target.is_absolute() {
                            resolved.clear();
                        }
                        push_raw_segments_front(&target, &mut queue);
                    }
                    Ok(_) => resolved = next,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => resolved = next,
                    Err(e) => {
                        return Err(format!("inspect path component {}: {e}", next.display()));
                    }
                }
            }
        }
    }
    if expect_file && ended_as_dir {
        return Err(format!("{} resolves to a directory path, not a file", path.display()));
    }
    Ok(resolved)
}

#[derive(Clone, Debug)]
struct ResolvedEntry {
    orig: PathBuf,
    resolved: PathBuf,
    file_id: Option<FileIdentity>,
}

impl ResolvedEntry {
    fn from_path(path: &Path, expect_file: bool) -> Result<Self, String> {
        let resolved = resolve_planned_path_checked(path, expect_file)?;
        let file_id = file_identity(&resolved);
        Ok(Self { orig: path.to_path_buf(), resolved, file_id })
    }

    fn collides_with(&self, other: &Self) -> Option<&'static str> {
        if self.resolved == other.resolved {
            Some("same resolved path")
        } else if let (Some(a), Some(b)) = (self.file_id, other.file_id)
            && a == b
        {
            Some("same file identity")
        } else {
            None
        }
    }

    fn overlaps_file(&self, other: &Self) -> Option<&'static str> {
        if let Some(why) = self.collides_with(other) {
            Some(why)
        } else if self.resolved.starts_with(&other.resolved)
            || other.resolved.starts_with(&self.resolved)
        {
            Some("overlapping file path")
        } else {
            None
        }
    }
}

struct ProtectedInputs {
    canon_base: PathBuf,
    base_dir_id: Option<FileIdentity>,
    canon_repl: PathBuf,
    repl_dir_id: Option<FileIdentity>,
    canon_src: Option<PathBuf>,
    src_dir_id: Option<FileIdentity>,
    files: Vec<ResolvedEntry>,
}

fn collect_protected_input_files(
    baseline_dir: &Path,
    corpus_path: &Path,
    replacement_dir: &Path,
    shader_src_dir: Option<&Path>,
) -> Result<ProtectedInputs, String> {
    let canon_base = resolve_planned_path_checked(baseline_dir, false)?;
    let base_dir_id = file_identity(&canon_base);
    let canon_repl = resolve_planned_path_checked(replacement_dir, false)?;
    let repl_dir_id = file_identity(&canon_repl);
    let canon_src = match shader_src_dir {
        Some(d) => Some(resolve_planned_path_checked(d, false)?),
        None => None,
    };
    let src_dir_id = canon_src.as_deref().and_then(file_identity);
    let mut files = Vec::new();
    for name in BASELINE_INPUT_FILES {
        let p = baseline_dir.join(name);
        files.push(ResolvedEntry::from_path(&p, false)?);
    }
    files.push(ResolvedEntry::from_path(corpus_path, false)?);
    for p in replacements::discover_tree_files(replacement_dir)? {
        files.push(ResolvedEntry::from_path(&p, false)?);
    }
    if let Some(src_dir) = shader_src_dir {
        for p in replacements::discover_tree_files(src_dir)? {
            files.push(ResolvedEntry::from_path(&p, false)?);
        }
    }
    Ok(ProtectedInputs {
        canon_base,
        base_dir_id,
        canon_repl,
        repl_dir_id,
        canon_src,
        src_dir_id,
        files,
    })
}

struct PreparedCapturePaths {
    dir: PathBuf,
    isa: PathBuf,
    budgets: PathBuf,
    faults: PathBuf,
}

struct PreparedParityDestinations {
    capture: Option<PreparedCapturePaths>,
    json: Option<PathBuf>,
    cost_json: Option<PathBuf>,
    digest_out: Option<PathBuf>,
    decompile_bench_json: Option<PathBuf>,
}

fn check_planned_dir_creation(
    label: &str,
    orig: &Path,
    planned_dir: &Path,
    protected: &ProtectedInputs,
    planned_outputs: &[(&'static str, ResolvedEntry)],
) -> Result<(), String> {
    for anc in planned_dir.ancestors() {
        if anc.as_os_str().is_empty() || anc.is_dir() {
            break;
        }
        if anc == protected.canon_base || anc.starts_with(&protected.canon_base) {
            return Err(format!(
                "planned directory {} (for {label} {}) resolves inside --parity-baseline {}",
                anc.display(),
                orig.display(),
                protected.canon_base.display()
            ));
        }
        if anc == protected.canon_repl || anc.starts_with(&protected.canon_repl) {
            return Err(format!(
                "planned directory {} (for {label} {}) resolves inside --replacement-dir {}",
                anc.display(),
                orig.display(),
                protected.canon_repl.display()
            ));
        }
        if let Some(cs) = protected.canon_src.as_deref()
            && (anc == cs || anc.starts_with(cs))
        {
            return Err(format!(
                "planned directory {} (for {label} {}) resolves inside --shader-src-dir {}",
                anc.display(),
                orig.display(),
                cs.display()
            ));
        }
        for inp in &protected.files {
            if anc == inp.resolved {
                return Err(format!(
                    "planned directory {} (for {label} {}) collides with protected input {} ({})",
                    anc.display(),
                    orig.display(),
                    inp.orig.display(),
                    inp.resolved.display()
                ));
            }
        }
        for (out_label, out_entry) in planned_outputs {
            if anc == out_entry.resolved {
                return Err(format!(
                    "planned directory {} (for {label} {}) collides with {out_label} {} ({})",
                    anc.display(),
                    orig.display(),
                    out_entry.orig.display(),
                    out_entry.resolved.display()
                ));
            }
        }
    }
    Ok(())
}

fn check_output_against_protected(
    label: &str,
    entry: &ResolvedEntry,
    protected: &ProtectedInputs,
) -> Result<(), String> {
    if entry.resolved == protected.canon_base
        || entry.resolved.parent() == Some(protected.canon_base.as_path())
        || entry.resolved.starts_with(&protected.canon_base)
        || (entry.file_id.is_some() && entry.file_id == protected.base_dir_id)
    {
        return Err(format!(
            "{label} {} resolves inside --parity-baseline {}",
            entry.orig.display(),
            protected.canon_base.display()
        ));
    }
    if entry.resolved == protected.canon_repl
        || entry.resolved.starts_with(&protected.canon_repl)
        || (entry.file_id.is_some() && entry.file_id == protected.repl_dir_id)
    {
        return Err(format!(
            "{label} {} resolves inside --replacement-dir {}",
            entry.orig.display(),
            protected.canon_repl.display()
        ));
    }
    if let Some(cs) = protected.canon_src.as_deref()
        && (entry.resolved == cs
            || entry.resolved.starts_with(cs)
            || (entry.file_id.is_some() && entry.file_id == protected.src_dir_id))
    {
        return Err(format!(
            "{label} {} resolves inside --shader-src-dir {}",
            entry.orig.display(),
            cs.display()
        ));
    }
    for inp in &protected.files {
        if let Some(why) = entry.collides_with(inp) {
            return Err(format!(
                "{label} {} resolves to protected input {} ({}, {why})",
                entry.orig.display(),
                inp.orig.display(),
                inp.resolved.display()
            ));
        }
    }
    Ok(())
}

fn prepare_parity_destinations(
    capture_dir: Option<&Path>,
    baseline_dir: &Path,
    corpus_path: &Path,
    replacement_dir: &Path,
    shader_src_dir: Option<&Path>,
    json_path: Option<&Path>,
    cost_json_path: Option<&Path>,
    digest_out_path: Option<&Path>,
    decompile_bench_json_path: Option<&Path>,
) -> Result<PreparedParityDestinations, String> {
    let protected =
        collect_protected_input_files(baseline_dir, corpus_path, replacement_dir, shader_src_dir)?;
    let mut planned_outputs: Vec<(&'static str, ResolvedEntry)> = Vec::new();
    let mut planned_cap_dir: Option<ResolvedEntry> = None;
    let mut planned_capture: Option<PreparedCapturePaths> = None;
    let mut planned_json_parents: Vec<(&'static str, PathBuf, PathBuf)> = Vec::new();
    let mut prepared_json: Option<PathBuf> = None;
    let mut prepared_cost_json: Option<PathBuf> = None;
    let mut prepared_digest_out: Option<PathBuf> = None;
    let mut prepared_decompile_bench_json: Option<PathBuf> = None;
    if let Some(cap_dir) = capture_dir {
        validate_capture_destination_shape(cap_dir, baseline_dir)?;
        let cap_entry = ResolvedEntry::from_path(cap_dir, false)?;
        if cap_entry.resolved == protected.canon_base
            || cap_entry.resolved.starts_with(&protected.canon_base)
            || (cap_entry.file_id.is_some() && cap_entry.file_id == protected.base_dir_id)
        {
            return Err(format!(
                "--capture-parity {} must not point to --parity-baseline {}",
                cap_dir.display(),
                baseline_dir.display()
            ));
        }
        check_output_against_protected("--capture-parity", &cap_entry, &protected)?;
        let mut cand_resolved = Vec::with_capacity(CAPTURE_CANDIDATE_FILES.len());
        for name in CAPTURE_CANDIDATE_FILES {
            let cand = cap_dir.join(name);
            if cand.is_dir() {
                return Err(format!("--capture-parity candidate {} is a directory", cand.display()));
            }
            let entry = ResolvedEntry::from_path(&cand, true)?;
            check_output_against_protected("--capture-parity candidate", &entry, &protected)?;
            for (prev_label, prev) in &planned_outputs {
                if let Some(why) = entry.overlaps_file(prev) {
                    return Err(format!(
                        "--capture-parity candidate {} collides with {prev_label} {} ({}, {why})",
                        entry.orig.display(),
                        prev.orig.display(),
                        entry.resolved.display()
                    ));
                }
            }
            cand_resolved.push(entry.resolved.clone());
            planned_outputs.push(("--capture-parity candidate", entry));
        }
        planned_capture = Some(PreparedCapturePaths {
            dir: cap_entry.resolved.clone(),
            isa: cand_resolved[0].clone(),
            budgets: cand_resolved[1].clone(),
            faults: cand_resolved[2].clone(),
        });
        planned_cap_dir = Some(cap_entry);
    }
    for (label, path) in [
        ("--json", json_path),
        ("--cost-json", cost_json_path),
        ("--digest-out", digest_out_path),
        ("--decompile-bench-json", decompile_bench_json_path),
    ] {
        let Some(path) = path else { continue };
        if is_stdout_path(path) {
            if label != "--json" {
                return Err(format!("{label} does not accept '-'; give a file path"));
            }
            prepared_json = Some(PathBuf::from("-"));
            continue;
        }
        validate_json_destination_shape(label, path)?;
        let entry = ResolvedEntry::from_path(path, true)?;
        if let Some(cap_entry) = &planned_cap_dir
            && (entry.resolved == cap_entry.resolved || cap_entry.resolved.starts_with(&entry.resolved))
        {
            return Err(format!(
                "{label} {} collides with --capture-parity directory {} ({})",
                entry.orig.display(),
                cap_entry.orig.display(),
                entry.resolved.display()
            ));
        }
        for (prev_label, prev) in &planned_outputs {
            if let Some(why) = entry.overlaps_file(prev) {
                return Err(format!(
                    "{label} {} collides with {prev_label} {} ({}, {why})",
                    entry.orig.display(),
                    prev.orig.display(),
                    entry.resolved.display()
                ));
            }
        }
        check_output_against_protected(label, &entry, &protected)?;
        if !path.exists()
            && std::fs::symlink_metadata(path).is_err()
            && let Some(parent) = entry.resolved.parent()
            && !parent.as_os_str().is_empty()
        {
            planned_json_parents.push((label, path.to_path_buf(), parent.to_path_buf()));
        }
        if label == "--json" {
            prepared_json = Some(entry.resolved.clone());
        } else if label == "--cost-json" {
            prepared_cost_json = Some(entry.resolved.clone());
        } else if label == "--digest-out" {
            prepared_digest_out = Some(entry.resolved.clone());
        } else {
            prepared_decompile_bench_json = Some(entry.resolved.clone());
        }
        planned_outputs.push((label, entry));
    }
    if let Some(cap_entry) = &planned_cap_dir {
        check_planned_dir_creation(
            "--capture-parity",
            &cap_entry.orig,
            &cap_entry.resolved,
            &protected,
            &planned_outputs,
        )?;
    }
    for (label, orig_json, json_parent) in &planned_json_parents {
        check_planned_dir_creation(
            label,
            orig_json,
            json_parent,
            &protected,
            &planned_outputs,
        )?;
    }
    if let Some(cap_entry) = &planned_cap_dir {
        std::fs::create_dir_all(&cap_entry.resolved)
            .map_err(|e| format!("create --capture-parity {}: {e}", cap_entry.resolved.display()))?;
        if paths_refer_to_same_dir(&cap_entry.resolved, baseline_dir) {
            return Err(format!(
                "--capture-parity {} must not point to --parity-baseline {}",
                cap_entry.orig.display(),
                baseline_dir.display()
            ));
        }
        probe_dir_writable(&cap_entry.resolved, "--capture-parity")?;
    }
    for (label, _, json_parent) in &planned_json_parents {
        std::fs::create_dir_all(json_parent)
            .map_err(|e| format!("create {label} parent {}: {e}", json_parent.display()))?;
    }
    for (label, entry) in &planned_outputs {
        if entry.resolved.exists() {
            if entry.resolved.is_dir() {
                return Err(format!("{label} {} is a directory", entry.orig.display()));
            }
            std::fs::OpenOptions::new()
                .write(true)
                .open(&entry.resolved)
                .map_err(|e| format!("{label} {} is not writable: {e}", entry.orig.display()))?;
        } else {
            let target_parent = entry
                .resolved
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .ok_or_else(|| format!("{label} {} has no parent directory", entry.orig.display()))?;
            probe_dir_writable(target_parent, label)?;
        }
    }
    Ok(PreparedParityDestinations {
        capture: planned_capture,
        json: prepared_json,
        cost_json: prepared_cost_json,
        digest_out: prepared_digest_out,
        decompile_bench_json: prepared_decompile_bench_json,
    })
}

struct PreparedCheckDestinations {
    decompile_bench_json: Option<PathBuf>,
    digest_out: Option<PathBuf>,
    dump: Option<PathBuf>,
}

fn prepare_check_destinations(
    corpus_path: &Path,
    baseline_path: &Path,
    allow_path: Option<&Path>,
    decompile_bench_json_path: Option<&Path>,
    digest_out_path: Option<&Path>,
    dump_path: Option<&Path>,
) -> Result<PreparedCheckDestinations, String> {
    if decompile_bench_json_path.is_none() && digest_out_path.is_none() && dump_path.is_none() {
        return Ok(PreparedCheckDestinations {
            decompile_bench_json: None,
            digest_out: None,
            dump: None,
        });
    }
    let mut protected_inputs: Vec<(&'static str, ResolvedEntry)> = vec![
        ("--corpus", ResolvedEntry::from_path(corpus_path, false)?),
        ("--baseline", ResolvedEntry::from_path(baseline_path, false)?),
    ];
    if let Some(allow) = allow_path {
        protected_inputs.push(("--allow", ResolvedEntry::from_path(allow, false)?));
    }
    let mut planned_outputs: Vec<(&'static str, ResolvedEntry)> = Vec::new();
    let mut planned_parents: Vec<(&'static str, PathBuf, PathBuf)> = Vec::new();
    let mut prepared_decompile_bench_json: Option<PathBuf> = None;
    let mut prepared_digest_out: Option<PathBuf> = None;
    let mut prepared_dump: Option<PathBuf> = None;
    for (label, path) in [
        ("--decompile-bench-json", decompile_bench_json_path),
        ("--digest-out", digest_out_path),
        ("--dump", dump_path),
    ] {
        let Some(path) = path else { continue };
        if is_stdout_path(path) {
            return Err(format!("{label} does not accept '-'; give a file path"));
        }
        validate_json_destination_shape(label, path)?;
        let entry = ResolvedEntry::from_path(path, true)?;
        for (prev_label, prev) in &planned_outputs {
            if let Some(why) = entry.overlaps_file(prev) {
                return Err(format!(
                    "{label} {} collides with {prev_label} {} ({}, {why})",
                    entry.orig.display(),
                    prev.orig.display(),
                    entry.resolved.display()
                ));
            }
        }
        for (inp_label, inp) in &protected_inputs {
            if let Some(why) = entry.collides_with(inp) {
                return Err(format!(
                    "{label} {} resolves to protected input {inp_label} {} ({}, {why})",
                    entry.orig.display(),
                    inp.orig.display(),
                    inp.resolved.display()
                ));
            }
        }
        if let Some(parent) = entry.resolved.parent()
            && !parent.as_os_str().is_empty()
            && !parent.is_dir()
        {
            planned_parents.push((label, path.to_path_buf(), parent.to_path_buf()));
        }
        if label == "--decompile-bench-json" {
            prepared_decompile_bench_json = Some(entry.resolved.clone());
        } else if label == "--digest-out" {
            prepared_digest_out = Some(entry.resolved.clone());
        } else {
            prepared_dump = Some(entry.resolved.clone());
        }
        planned_outputs.push((label, entry));
    }
    for (label, orig, planned_dir) in &planned_parents {
        for anc in planned_dir.ancestors() {
            if anc.as_os_str().is_empty() || anc.is_dir() {
                break;
            }
            for (inp_label, inp) in &protected_inputs {
                if anc == inp.resolved {
                    return Err(format!(
                        "planned directory {} (for {label} {}) collides with protected input {inp_label} {} ({})",
                        anc.display(),
                        orig.display(),
                        inp.orig.display(),
                        inp.resolved.display()
                    ));
                }
            }
            for (out_label, out_entry) in &planned_outputs {
                if anc == out_entry.resolved {
                    return Err(format!(
                        "planned directory {} (for {label} {}) collides with {out_label} {} ({})",
                        anc.display(),
                        orig.display(),
                        out_entry.orig.display(),
                        out_entry.resolved.display()
                    ));
                }
            }
        }
    }
    for (label, _, parent) in &planned_parents {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create {label} parent {}: {e}", parent.display()))?;
    }
    for (label, entry) in &planned_outputs {
        let target_parent = entry
            .resolved
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or_else(|| format!("{label} {} has no parent directory", entry.orig.display()))?;
        if entry.resolved.exists() {
            if entry.resolved.is_dir() {
                return Err(format!("{label} {} is a directory", entry.orig.display()));
            }
            std::fs::OpenOptions::new()
                .write(true)
                .open(&entry.resolved)
                .map_err(|e| format!("{label} {} is not writable: {e}", entry.orig.display()))?;
            if *label != "--dump" {
                probe_dir_writable(target_parent, label)?;
            }
        } else {
            probe_dir_writable(target_parent, label)?;
        }
    }
    Ok(PreparedCheckDestinations {
        decompile_bench_json: prepared_decompile_bench_json,
        digest_out: prepared_digest_out,
        dump: prepared_dump,
    })
}

fn load_parity_config(path: &Path) -> Result<ParityBaselineConfig, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("read parity baseline {}: {e}", path.display()))?;
    ledger::check_no_duplicate_json_keys(&text)
        .map_err(|e| format!("invalid parity baseline {}: {e}", path.display()))?;
    let config: ParityBaselineConfig = serde_json::from_str(&text)
        .map_err(|e| format!("parse parity baseline {}: {e}", path.display()))?;
    if config.schema != PARITY_BASELINE_SCHEMA_VERSION {
        return Err(format!(
            "parity baseline {} schema {:?} != expected {:?}",
            path.display(),
            config.schema,
            PARITY_BASELINE_SCHEMA_VERSION
        ));
    }
    for wave in PARITY_WAVES {
        config.profile_for_wave(wave).ok_or_else(|| {
            format!("parity baseline {} missing FeatureProfile for wave {wave}", path.display())
        })?;
    }
    Ok(config)
}

fn default_runtime_obligations() -> Vec<String> {
    vec![
        "Per-VkFormat compatibility between runtime bound views and shader image formats is verified in Layer 2.".to_string(),
        "Distinct fixed root-table cross-type view pairs (metrics.distinct_table_cross_type_pairs) remain runtime-checked in Layer 2.".to_string(),
        "Gate 2 evaluates SPIR-V declarations against static_offline_profile; live VkPhysicalDevice capability probing is Layer 2.".to_string(),
    ]
}

fn error_count(issues: &[Issue]) -> u64 {
    issues.iter().filter(|i| i.severity == Severity::Error).count() as u64
}

fn sum_counts6(a: Counts6, b: Counts6) -> Counts6 {
    Counts6 {
        expected: a.expected + b.expected,
        executed: a.executed + b.executed,
        compared: a.compared + b.compared,
        refused: a.refused + b.refused,
        faulted: a.faulted + b.faulted,
        skipped: a.skipped + b.skipped,
    }
}

fn emitted_keys_from_observations(observations: &[Observation]) -> BTreeSet<String> {
    observations
        .iter()
        .filter(|o| matches!(o.outcome, Outcome::Emitted(_)))
        .map(|o| o.key.canonical_key())
        .collect()
}

fn build_g1_gate(
    plan: &Plan,
    capture_mode: bool,
    config: &ParityBaselineConfig,
    inventory: &ReplacementInventory,
    observations: &[Observation],
    raw_records: &[(ShaderId, &[u8])],
) -> (GateReport, Vec<Issue>) {
    let emitted_plan = if capture_mode {
        GatePlan {
            name: plan.g1_descriptors.name.clone(),
            expected_keys: emitted_keys_from_observations(observations),
            pinned_known_refusals: BTreeSet::new(),
            pinned_known_exclusions: BTreeSet::new(),
        }
    } else {
        plan.g1_descriptors.clone()
    };
    let outcomes = accounting::build_emitted_gate_outcomes(&emitted_plan, observations);
    let part = accounting::reconcile_key_partition(GateId::G1Descriptors, None, &emitted_plan, &outcomes);

    let mut issues = part.issues.clone();
    let mut distinct_table_cross_type_pairs = 0u64;
    for obs in observations {
        if let Outcome::Emitted(ref facts) = obs.outcome {
            distinct_table_cross_type_pairs += facts.distinct_table_cross_type_pairs;
            issues.extend(obs.descriptor_issues.iter().cloned());
        }
    }
    let module_violations = error_count(&issues);

    let (repl_abi, repl_cmp, repl_issues) =
        replacements::verify_replacements(inventory, config, observations, raw_records);
    let abi_violations = repl_abi.violations;
    let cmp_violations = repl_cmp.violations;
    let sub_ok = repl_abi.status == GateStatus::Pass && repl_cmp.status == GateStatus::Pass;
    issues.extend(repl_issues);

    let total_violations = module_violations + abi_violations + cmp_violations;
    let status = if part.counts.balanced()
        && part.counts.faulted == 0
        && part.counts.refused == 0
        && part.counts.skipped == 0
        && total_violations == 0
        && sub_ok
    {
        GateStatus::Pass
    } else {
        GateStatus::Fail
    };

    let mut metrics = BTreeMap::new();
    metrics.insert("distinct_table_cross_type_pairs".to_string(), json!(distinct_table_cross_type_pairs));
    metrics.insert("module_violations".to_string(), json!(module_violations));
    metrics.insert("replacement_abi_violations".to_string(), json!(abi_violations));
    metrics.insert("replacement_vs_native_violations".to_string(), json!(cmp_violations));
    accounting::apply_partition_metrics(&mut metrics, &part);

    let report = GateReport {
        gate: GateId::G1Descriptors,
        status,
        counts: part.counts,
        violations: total_violations,
        known_refused: part.known_refused,
        known_exclusions: part.known_exclusions,
        skipped_keys: part.skipped_keys,
        sub_gates: vec![repl_abi, repl_cmp],
        metrics,
    };
    (report, issues)
}

fn build_g2_gate(
    plan: &Plan,
    capture_mode: bool,
    config: &ParityBaselineConfig,
    inventory: &ReplacementInventory,
    observations: &[Observation],
) -> (GateReport, Vec<Issue>) {
    let mut mod_keys = BTreeSet::new();
    let mut repl_keys = BTreeSet::new();
    for key in &plan.g2_features.expected_keys {
        if key.starts_with("mod:") {
            mod_keys.insert(key.clone());
        } else {
            repl_keys.insert(key.clone());
        }
    }
    if capture_mode {
        mod_keys = emitted_keys_from_observations(observations);
    }

    let mod_plan = GatePlan {
        name: SUB_G2_MODULES.to_string(),
        expected_keys: mod_keys,
        pinned_known_refusals: BTreeSet::new(),
        pinned_known_exclusions: BTreeSet::new(),
    };
    let repl_plan = GatePlan {
        name: SUB_G2_REPLACEMENTS.to_string(),
        expected_keys: repl_keys,
        pinned_known_refusals: BTreeSet::new(),
        pinned_known_exclusions: BTreeSet::new(),
    };

    let mod_outcomes = accounting::build_emitted_gate_outcomes(&mod_plan, observations);
    let mod_part = accounting::reconcile_key_partition(
        GateId::G2Features,
        Some(SUB_G2_MODULES),
        &mod_plan,
        &mod_outcomes,
    );
    let mut mod_issues = mod_part.issues.clone();
    for obs in observations {
        if matches!(obs.outcome, Outcome::Emitted(_)) {
            mod_issues.extend(obs.feature_issues.iter().cloned());
        }
    }
    let mod_violations = error_count(&mod_issues);
    let mod_status = if mod_part.counts.balanced()
        && mod_part.counts.faulted == 0
        && mod_part.counts.refused == 0
        && mod_part.counts.skipped == 0
        && mod_violations == 0
    {
        GateStatus::Pass
    } else {
        GateStatus::Fail
    };
    let mut mod_metrics = BTreeMap::new();
    accounting::apply_partition_metrics(&mut mod_metrics, &mod_part);
    let mod_sub = SubGateReport {
        name: SUB_G2_MODULES.to_string(),
        status: mod_status,
        counts: mod_part.counts,
        violations: mod_violations,
        known_refused: mod_part.known_refused,
        known_exclusions: mod_part.known_exclusions,
        skipped_keys: mod_part.skipped_keys.clone(),
        metrics: mod_metrics,
    };

    let mut art_by_key: BTreeMap<String, &ReplacementArtifact> = BTreeMap::new();
    let mut extra_repl_outcomes: Vec<(String, TerminalOutcome)> = Vec::new();
    for art in &inventory.artifacts {
        let key = repl_feat_key(&art.variant, art.title_be, art.stage);
        if !repl_plan.expected_keys.contains(&key) {
            extra_repl_outcomes.push((key, TerminalOutcome::Compared));
        } else {
            art_by_key.insert(key, art);
        }
    }

    let mut repl_outcomes: Vec<(String, TerminalOutcome)> =
        Vec::with_capacity(repl_plan.expected_keys.len() + extra_repl_outcomes.len());
    let mut repl_feat_issues: Vec<Issue> = Vec::new();
    for key in &repl_plan.expected_keys {
        let Some(&art) = art_by_key.get(key) else {
            repl_outcomes.push((
                key.clone(),
                TerminalOutcome::Skipped {
                    reason: "replacement artifact missing from inventory".to_string(),
                },
            ));
            continue;
        };
        match ModuleIndex::build(&art.remapped_words) {
            Ok(idx) => {
                for profile in &config.profiles {
                    repl_feat_issues.extend(features::inspect_replacement(art, &idx, profile));
                }
                repl_outcomes.push((key.clone(), TerminalOutcome::Compared));
            }
            Err(err) => {
                repl_feat_issues.push(Issue {
                    gate: GateId::G2Features,
                    sub_gate: Some(SUB_G2_REPLACEMENTS.to_string()),
                    code: "replacement_malformed_spirv".to_string(),
                    severity: Severity::Error,
                    key: Some(key.clone()),
                    title_be: Some(art.title_be),
                    digest_le: None,
                    wave: None,
                    stage: Some(art.stage),
                    message: format!("{}: remapped SPIR-V index failed: {err}", art.path.display()),
                });
                repl_outcomes.push((key.clone(), TerminalOutcome::Faulted));
            }
        }
    }
    repl_outcomes.extend(extra_repl_outcomes);

    let repl_part = accounting::reconcile_key_partition(
        GateId::G2Features,
        Some(SUB_G2_REPLACEMENTS),
        &repl_plan,
        &repl_outcomes,
    );
    let mut repl_issues = repl_part.issues.clone();
    repl_issues.extend(repl_feat_issues);
    let repl_violations = error_count(&repl_issues);
    let repl_status = if repl_part.counts.balanced()
        && repl_part.counts.faulted == 0
        && repl_part.counts.refused == 0
        && repl_part.counts.skipped == 0
        && repl_violations == 0
    {
        GateStatus::Pass
    } else {
        GateStatus::Fail
    };
    let mut repl_metrics = BTreeMap::new();
    accounting::apply_partition_metrics(&mut repl_metrics, &repl_part);
    let repl_sub = SubGateReport {
        name: SUB_G2_REPLACEMENTS.to_string(),
        status: repl_status,
        counts: repl_part.counts,
        violations: repl_violations,
        known_refused: repl_part.known_refused,
        known_exclusions: repl_part.known_exclusions,
        skipped_keys: repl_part.skipped_keys.clone(),
        metrics: repl_metrics,
    };

    let counts = sum_counts6(mod_sub.counts, repl_sub.counts);
    let total_violations = mod_sub.violations + repl_sub.violations;
    let mut skipped_keys = mod_part.skipped_keys;
    skipped_keys.extend(repl_part.skipped_keys);
    skipped_keys.sort();
    let status = if counts.balanced()
        && counts.faulted == 0
        && counts.refused == 0
        && counts.skipped == 0
        && total_violations == 0
        && mod_sub.status == GateStatus::Pass
        && repl_sub.status == GateStatus::Pass
    {
        GateStatus::Pass
    } else {
        GateStatus::Fail
    };

    let mut metrics = BTreeMap::new();
    metrics.insert("module_violations".to_string(), json!(mod_sub.violations));
    metrics.insert("replacement_violations".to_string(), json!(repl_sub.violations));
    let mut issues = mod_issues;
    issues.extend(repl_issues);

    let report = GateReport {
        gate: GateId::G2Features,
        status,
        counts,
        violations: total_violations,
        known_refused: 0,
        known_exclusions: Vec::new(),
        skipped_keys,
        sub_gates: vec![mod_sub, repl_sub],
        metrics,
    };
    (report, issues)
}

fn emit_parity_outputs(report: &ParityReport, json_path: Option<&Path>, max_print: usize) -> Result<(), String> {
    let human = accounting::render_report_human(report, max_print);
    match json_path {
        Some(path) if is_stdout_path(path) => {
            let rendered = accounting::render_report_json(report)?;
            print!("{rendered}");
            eprint!("{human}");
        }
        Some(path) => {
            let rendered = accounting::render_report_json(report)?;
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create {}: {e}", parent.display()))?;
            }
            std::fs::write(path, &rendered).map_err(|e| format!("write {}: {e}", path.display()))?;
            print!("{human}");
        }
        None => {
            print!("{human}");
        }
    }
    Ok(())
}

fn finish_post_plan_report(report: &ParityReport, json_path: Option<&Path>, max_print: usize) -> ExitCode {
    match emit_parity_outputs(report, json_path, max_print) {
        Ok(()) => {
            if report.status == GateStatus::Pass {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(e) => {
            let human = accounting::render_report_human(report, max_print);
            eprint!("{human}");
            eprintln!("corpus-gate: failed to emit parity report output: {e}");
            ExitCode::from(1)
        }
    }
}

fn write_capture_candidates(
    paths: &PreparedCapturePaths,
    census: &parity::IsaCensus,
    observations: &[Observation],
    all_issues: &mut Vec<Issue>,
    g7_input_issues: &mut Vec<Issue>,
) {
    if let Err(e) = std::fs::create_dir_all(&paths.dir) {
        g7_input_issues.push(Issue::error(
            GateId::G7Accounting,
            "capture_write_failed",
            format!("create capture dir {}: {e}", paths.dir.display()),
        ));
        return;
    }
    if let Err(e) = decoder::write_isa_baseline(census, &paths.isa) {
        g7_input_issues.push(Issue::error(GateId::G7Accounting, "capture_write_failed", e));
    }
    let captured_budgets = budgets::capture_budgets(observations);
    if let Err(e) = budgets::write_budgets(&captured_budgets, &paths.budgets) {
        g7_input_issues.push(Issue::error(GateId::G7Accounting, "capture_write_failed", e));
    }
    let (captured_ledger, capture_issues) =
        ledger::capture_fault_ledger_with_candidate(observations, census);
    if let Some(captured_ledger) = captured_ledger
        && let Err(e) = ledger::write_fault_ledger(&captured_ledger, &paths.faults)
    {
        g7_input_issues.push(Issue::error(GateId::G7Accounting, "capture_write_failed", e));
    }
    all_issues.extend(capture_issues);
}

/// Every partial/certifying/v2-gate decision of a parity run, all derived from `PartialSelection::is_partial()`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParityRunPlan {
    capture: bool,
    compiler: CompilerProvenance,
    selection: PartialSelection,
}

impl ParityRunPlan {
    fn from_cli(cli: &Cli) -> Self {
        Self { capture: cli.capture_parity.is_some(), compiler: cli.compiler, selection: cli.selection.clone() }
    }

    fn mode_label(&self) -> &'static str {
        if self.capture {
            "capture"
        } else if self.selection.is_partial() {
            PARITY_MODE_PARTIAL
        } else {
            "check"
        }
    }

    fn certifying(&self) -> bool {
        !self.capture && !self.selection.is_partial()
    }

    fn v2_gates(&self) -> budgets::V2GateDisposition {
        budgets::v2_gate_disposition(self.compiler, &self.selection, self.capture)
    }

    fn select<'a>(&self, records: &[CorpusRecord<'a>]) -> Result<(Vec<CorpusRecord<'a>>, Option<PartialFilter>), String> {
        if !self.selection.is_partial() {
            return Ok((records.to_vec(), None));
        }
        let selected = run::select_corpus_records(records, &self.selection)?;
        let hex = |ids: &[u64]| ids.iter().map(|&h| parity::format_hex64(h)).collect();
        let filter = PartialFilter {
            limit: self.selection.limit,
            only: hex(&self.selection.only),
            only_blake3: hex(&self.selection.only_blake3),
            total_corpus_shaders: records.len() as u64,
            selected_shaders: selected.len() as u64,
        };
        Ok((selected, Some(filter)))
    }
}

fn emit_bad_corpus_report(
    cli: &Cli,
    config: &ParityBaselineConfig,
    bad_report: &CorpusParseReport,
    mode: &str,
    json_dest: Option<&Path>,
) -> ExitCode {
    let mut issues = run::audit_corpus(bad_report, Some(&config.corpus));
    if issues.is_empty() {
        let msg = if bad_report.errors.is_empty() {
            "strict corpus parse failed".to_string()
        } else {
            bad_report.errors.join("; ")
        };
        issues.push(Issue::error(GateId::G7Accounting, "corpus_parse_failed", msg));
    }
    let violations = error_count(&issues);
    let g7 = GateReport {
        gate: GateId::G7Accounting,
        status: GateStatus::Fail,
        counts: Counts6 { expected: 1, executed: 1, compared: 1, refused: 0, faulted: 0, skipped: 0 },
        violations,
        known_refused: 0,
        known_exclusions: Vec::new(),
        skipped_keys: Vec::new(),
        sub_gates: Vec::new(),
        metrics: BTreeMap::from([("corpus_audit_issues".to_string(), json!(issues.len()))]),
    };
    let profile_ids: BTreeMap<u32, String> =
        config.profiles.iter().map(|p| (p.host_wave, p.id.clone())).collect();
    let report = ParityReport {
        schema: PARITY_SCHEMA_VERSION.to_string(),
        mode: mode.to_string(),
        certifying: mode == "check",
        partial_filter: None,
        compiler: cli.compiler,
        status: GateStatus::Fail,
        corpus_path: cli.corpus.display().to_string(),
        corpus_sha256: bad_report.sha256.clone(),
        corpus_bytes: bad_report.byte_len,
        profile_ids,
        overall: Counts6::default(),
        overall_violations: violations,
        overall_known_refused: 0,
        validator_audit: Vec::new(),
        gates: vec![g7],
        issues,
        runtime_obligations: default_runtime_obligations(),
    };
    finish_post_plan_report(&report, json_dest, cli.max_print)
}

fn execute_parity(cli: &Cli) -> Result<ExitCode, String> {
    if let Err(active) = parity::check_parity_env() {
        let vars: Vec<String> = active.into_iter().map(|(k, v)| format!("{k}={v:?}")).collect();
        return Err(format!("forbidden VSV_* env var(s) set for parity run: {}", vars.join(", ")));
    }
    let capture_dir = cli.capture_parity.as_deref();
    let run_plan = ParityRunPlan::from_cli(cli);
    let capture_mode = run_plan.capture;
    let is_partial = run_plan.selection.is_partial();
    let mode_label = run_plan.mode_label();
    let profile_overrides = ProfileOverrides::from_cli(cli.profile, cli.host_isa_rdna2_aco).with_driver_floats(cli.driver_floats);
    eprintln!(
        "corpus-gate: compiler {} float-contract {} robust-ssbo-loads {} profile {} host-isa-rdna2-aco {}",
        compiler_label(run_plan.compiler),
        run::float_contract_label(cli.float_contract),
        run::robust_ssbo_loads_label(cli.robust_ssbo_loads),
        cli.profile.label(),
        cli.host_isa_rdna2_aco,
    );

    if capture_mode && (!cli.saw_parity_baseline || cli.parity_baseline.is_none()) {
        return Err("--parity-baseline is required with --capture-parity".to_string());
    }

    let repl_dir = cli.replacement_dir.as_deref().ok_or("--replacement-dir is required in parity mode")?;
    if !repl_dir.is_dir() {
        return Err(format!("--replacement-dir {} does not exist or is not a directory", repl_dir.display()));
    }
    std::fs::read_dir(repl_dir)
        .map_err(|e| format!("--replacement-dir {} is unreadable: {e}", repl_dir.display()))?;

    let baseline_dir = resolve_parity_baseline_dir(cli.parity_baseline.as_deref())?;
    if let Some(cap_dir) = capture_dir {
        validate_capture_destination_shape(cap_dir, &baseline_dir)?;
    }
    if let Some(json_path) = cli.json.as_deref() {
        validate_json_destination_shape("--json", json_path)?;
    }
    if let Some(cost_path) = cli.cost_json.as_deref() {
        validate_json_destination_shape("--cost-json", cost_path)?;
    }
    if let Some(digest_path) = cli.digest_out.as_deref() {
        validate_json_destination_shape("--digest-out", digest_path)?;
    }
    if let Some(bench_path) = cli.decompile_bench_json.as_deref() {
        validate_json_destination_shape("--decompile-bench-json", bench_path)?;
    }

    let shader_src_dir = resolve_shader_src_dir(cli.shader_src_dir.as_deref())?;
    let config = load_parity_config(&baseline_dir.join("parity-v1.json"))?;
    let live_set = live::load_live_set(&baseline_dir.join("live-v1.json"))?;
    let (fault_ledger, budgets_baseline, isa_baseline) = if capture_mode {
        (None, None, None)
    } else {
        (
            Some(ledger::load_fault_ledger(&baseline_dir.join("faults-v1.json"))?),
            Some(budgets::load_budgets(&baseline_dir.join("budgets-v1.tsv"))?),
            Some(decoder::load_isa_baseline(&baseline_dir.join("isa-v1.tsv"))?),
        )
    };

    let _llvm_ver = llvm::verify_llvm_preflight(&cli.llvm_dir)?;
    for wave in PARITY_WAVES {
        let profile = config
            .profile_for_wave(wave)
            .ok_or_else(|| format!("missing FeatureProfile for wave {wave}"))?;
        run::check_parity_validator_preflight(&profile.target_spirv_env)?;
    }

    let prepared_dests = prepare_parity_destinations(
        capture_dir,
        &baseline_dir,
        &cli.corpus,
        repl_dir,
        shader_src_dir.as_deref(),
        cli.json.as_deref(),
        cli.cost_json.as_deref(),
        cli.digest_out.as_deref(),
        cli.decompile_bench_json.as_deref(),
    )?;

    let data = std::fs::read(&cli.corpus).map_err(|e| format!("read corpus {}: {e}", cli.corpus.display()))?;
    let inventory = replacements::load_inventory(repl_dir, shader_src_dir.as_deref(), &config)?;

    let parsed = match run::parse_corpus_strict(&data) {
        Ok(p) => p,
        Err(bad_report) => {
            return Ok(emit_bad_corpus_report(
                cli,
                &config,
                &bad_report,
                mode_label,
                prepared_dests.json.as_deref(),
            ));
        }
    };

    let (selected_records, partial_filter) = run_plan.select(&parsed.records)?;
    if let Some(pf) = &partial_filter {
        eprintln!("{}", parity::format_partial_banner(pf));
    }

    let selected_titles: BTreeSet<u64> =
        selected_records.iter().map(|r| r.id.title_be).collect();
    let corpus_ids: Vec<ShaderId> = selected_records.iter().map(|r| r.id).collect();
    let raw_records: Vec<(ShaderId, &[u8])> =
        selected_records.iter().map(|r| (r.id, r.bytes)).collect();
    let corpus_stages: BTreeMap<u64, vesuvite_shader::HwStage> =
        selected_records.iter().map(|r| (r.id.title_be, r.stage)).collect();
    let corpus_audit_issues = if is_partial {
        Vec::new()
    } else {
        parsed.verify_expectation(&config.corpus)
    };

    let config = if is_partial {
        accounting::scope_config_for_partial(&config, &selected_titles)
    } else {
        config
    };
    let inventory = if is_partial {
        accounting::scope_inventory_for_partial(&inventory, &selected_titles)
    } else {
        inventory
    };
    let live_set = if is_partial {
        accounting::scope_live_set_for_partial(&live_set, &selected_titles)
    } else {
        live_set
    };
    let fault_ledger = if is_partial {
        fault_ledger.map(|l| accounting::scope_fault_ledger_for_partial(&l, &selected_titles))
    } else {
        fault_ledger
    };
    let budgets_baseline = if is_partial {
        budgets_baseline.map(|b| accounting::scope_budgets_for_partial(&b, &selected_titles))
    } else {
        budgets_baseline
    };

    let plan = if is_partial {
        accounting::freeze_plan_partial(
            &corpus_ids,
            &config,
            fault_ledger.as_ref(),
            &live_set,
            Some(&inventory),
        )
    } else {
        accounting::freeze_plan(
            &corpus_ids,
            &config,
            fault_ledger.as_ref(),
            &live_set,
            Some(&inventory),
        )
    };

    let run_opts = ParityRunOptions {
        waves: PARITY_WAVES.to_vec(),
        jobs: cli.jobs,
        compiler: run_plan.compiler,
        float_contract: cli.float_contract,
        robust_ssbo_loads: cli.robust_ssbo_loads,
        profile_overrides,
        collect_digests: prepared_dests.digest_out.is_some(),
        pass_profile: cli.pass_profile,
        ..ParityRunOptions::default()
    };
    let inspector = ParityInspector::new(&selected_records, cli.cost_report);
    let (
        observations,
        validator_audit,
        transport_issues,
        digest_rows,
        wave_elapsed,
        wave_timings,
        wave_pass_profiles,
        exec_failed,
    ) = match run::run_parity_corpus(&selected_records, &config, &run_opts, &inspector) {
        Ok(run_res) => (
            run_res.observations,
            run_res.validator_audit,
            run_res.transport_issues,
            run_res.digest_rows,
            run_res.wave_elapsed,
            run_res.wave_timings,
            run_res.wave_pass_profiles,
            false,
        ),
        Err(err) => (
            Vec::new(),
            Vec::new(),
            vec![Issue::error(GateId::G7Accounting, "parity_execution_error", err)],
            Vec::new(),
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
            true,
        ),
    };
    if let Some(digest_path) = prepared_dests.digest_out.as_deref() {
        if exec_failed {
            let reason = transport_issues
                .first()
                .map_or("parity execution failed", |i| i.message.as_str());
            return Err(format!("--digest-out {}: {reason}", digest_path.display()));
        }
        let expected_hashes: Vec<u64> = selected_records.iter().map(|r| r.id.digest_le).collect();
        let table = DigestTable::from_rows_for_coverage(digest_rows, &expected_hashes, &run_opts.waves)?;
        table.write_tsv_atomic(digest_path)?;
        eprintln!(
            "corpus-gate: wrote digest TSV {} ({} rows: {} ok, {} refused, {} error)",
            digest_path.display(),
            table.len(),
            table.ok_count(),
            table.refused_count(),
            table.error_count(),
        );
    }

    let overall_part =
        accounting::reconcile_overall_observations(&plan, &observations, fault_ledger.as_ref());
    let overall = overall_part.counts;
    let overall_known_refused = if capture_mode { overall.refused } else { overall_part.known_refused };

    let (g1_report, g1_issues) =
        build_g1_gate(&plan, capture_mode, &config, &inventory, &observations, &raw_records);
    let (mut g2_report, g2_issues) =
        build_g2_gate(&plan, capture_mode, &config, &inventory, &observations);
    let spirv_metrics = inspector.audit.metrics();
    let mut cost_json_error: Option<String> = None;
    if let Some(cost_audit) = &inspector.cost {
        eprint!("{}", cost_audit.render(COST_REPORT_TOP));
        if let Some(path) = prepared_dests.cost_json.as_deref() {
            cost_json_error = serde_json::to_string_pretty(&cost_audit.to_json())
                .map_err(|e| format!("--cost-json: {e}"))
                .and_then(|text| std::fs::write(path, text).map_err(|e| format!("write --cost-json {}: {e}", path.display())))
                .err();
        }
    }
    eprintln!("corpus-gate: {}", parity::render_spirv_audit_line(&spirv_metrics));
    if let Some(top5) = parity::render_expansion_top5_line(&spirv_metrics) {
        eprintln!("corpus-gate: {top5}");
    }
    let mut latency_metrics = serde_json::Map::new();
    let parity_top_slow = cli
        .top_slow
        .unwrap_or(if prepared_dests.decompile_bench_json.is_some() { DEFAULT_DECOMPILE_BENCH_TOP_SLOW } else { 0 });
    for (&wave, timings) in &wave_timings {
        if let Some(summary) = run::LatencySummary::from_timings(timings) {
            latency_metrics.insert(format!("w{wave}"), summary.to_json());
        }
        let top_passes = wave_pass_profiles.get(&wave).map(|p| &p.shader_top_pass);
        if let Some(block) = run::format_latency_report_with_passes(timings, parity_top_slow, top_passes) {
            eprint!("corpus-gate: wave{wave}\n{block}");
        }
    }
    g2_report.metrics.extend(spirv_metrics);

    let census = decoder::decode_corpus(&raw_records, cli.jobs);
    let llvm_sub = llvm::cross_check_witnesses(&cli.llvm_dir, &census);
    let g3_baseline = if is_partial { None } else { isa_baseline.as_ref() };
    let (g3_report, g3_issues) = decoder::build_gate_report(
        plan.g3_decoder.expected_keys.len() as u64,
        &census,
        g3_baseline,
        Some(llvm_sub),
    );

    let (g4_report, g4_issues) = live::verify_live(run_plan.compiler, &live_set, &observations, &corpus_stages);

    let mut g7_input_issues = corpus_audit_issues;
    for issue in &overall_part.issues {
        if matches!(
            issue.code.as_str(),
            "missing_planned_key" | "duplicate_outcome_key" | "unexpected_key" | "unexpected_skipped"
        ) {
            g7_input_issues.push(issue.clone());
        }
    }
    g7_input_issues.extend(transport_issues);
    let provenance_issues = run::verify_compiler_provenance(&observations, run_plan.compiler);
    let provenance_ok = provenance_issues.is_empty();
    g7_input_issues.extend(provenance_issues);
    g7_input_issues.extend(accounting::audit_rt_refusal_policy(&config, fault_ledger.as_ref()));

    let mut upstream_gates = vec![g1_report, g2_report, g3_report, g4_report];
    let mut all_issues = Vec::new();
    all_issues.extend(g1_issues);
    all_issues.extend(g2_issues);
    all_issues.extend(g3_issues);
    all_issues.extend(g4_issues);

    let (g7_report, g7_issues) = if let Some(cap_paths) = prepared_dests.capture.as_ref() {
        if !exec_failed && provenance_ok {
            write_capture_candidates(
                cap_paths,
                &census,
                &observations,
                &mut all_issues,
                &mut g7_input_issues,
            );
        }
        accounting::verify_accounting_capture(
            &plan,
            &overall,
            &upstream_gates,
            &validator_audit,
            &g7_input_issues,
        )
    } else {
        let (g5_report, g5_issues) = budgets::verify_budgets_against_plan(
            budgets_baseline.as_ref().expect("budgets baseline"),
            &plan.emitted_modules,
            &observations,
        );
        let (mut g5_report, mut g5_issues) = if is_partial {
            accounting::finalize_partial_g5(g5_report, g5_issues, &selected_titles)
        } else {
            (g5_report, g5_issues)
        };
        let profile_ids: BTreeMap<u32, String> =
            config.profiles.iter().map(|p| (p.host_wave, p.id.clone())).collect();
        let v2_sub_gates = budgets::run_v2_sub_gates(
            run_plan.v2_gates(),
            &observations,
            &profile_ids,
            &raw_records,
            |bytes, compiler| run::translate_p07_words(bytes, compiler, cli.float_contract, cli.robust_ssbo_loads, &config),
        );
        budgets::attach_v2_sub_gates(&mut g5_report, &mut g5_issues, v2_sub_gates);
        let (g6_report, g6_issues) = ledger::verify_ledger(
            run_plan.compiler,
            fault_ledger.as_ref().expect("fault ledger"),
            &observations,
            &census,
            &corpus_stages,
        );
        let (g6_report, g6_issues) = if is_partial {
            accounting::finalize_partial_g6(g6_report, g6_issues, &selected_titles)
        } else {
            (g6_report, g6_issues)
        };
        upstream_gates.push(g5_report);
        upstream_gates.push(g6_report);
        all_issues.extend(g5_issues);
        all_issues.extend(g6_issues);
        accounting::verify_accounting(
            &plan,
            &overall,
            overall_known_refused,
            &upstream_gates,
            &validator_audit,
            &g7_input_issues,
        )
    };

    let mut g7_report = g7_report;
    if !latency_metrics.is_empty() {
        g7_report
            .metrics
            .insert("translation_latency_ms".to_string(), serde_json::Value::Object(latency_metrics));
    }
    upstream_gates.push(g7_report);
    all_issues.extend(g7_issues);

    let overall_violations = error_count(&all_issues);
    let passed = upstream_gates.iter().all(|g| g.status == GateStatus::Pass)
        && overall_violations == 0
        && overall.balanced()
        && overall.faulted == 0
        && overall.skipped == 0
        && overall.refused == overall_known_refused;

    let profile_ids: BTreeMap<u32, String> =
        config.profiles.iter().map(|p| (p.host_wave, p.id.clone())).collect();
    let report = ParityReport {
        schema: PARITY_SCHEMA_VERSION.to_string(),
        mode: mode_label.to_string(),
        certifying: run_plan.certifying(),
        partial_filter,
        compiler: run_plan.compiler,
        status: if passed { GateStatus::Pass } else { GateStatus::Fail },
        corpus_path: cli.corpus.display().to_string(),
        corpus_sha256: parsed.report.sha256,
        corpus_bytes: parsed.report.byte_len,
        profile_ids,
        overall,
        overall_violations,
        overall_known_refused,
        validator_audit,
        gates: upstream_gates,
        issues: all_issues,
        runtime_obligations: default_runtime_obligations(),
    };

    let mut decompile_bench_json_error: Option<String> = None;
    if exec_failed {
        if prepared_dests.decompile_bench_json.is_some() {
            decompile_bench_json_error = Some("parity execution failed".to_string());
        }
    } else if cli.pass_profile || prepared_dests.decompile_bench_json.is_some() {
        let bench_report = run::DecompileBenchReport::from_parity_run(
            &run_opts.waves,
            overall,
            &observations,
            &wave_elapsed,
            &wave_timings,
            &wave_pass_profiles,
            passed && !exec_failed,
            cli.pass_profile,
        );
        if cli.pass_profile {
            let pass_table = run::format_pass_profile_report(&bench_report.per_pass_cpu_ms, DEFAULT_PASS_PROFILE_TOP_ROWS);
            if !pass_table.is_empty() {
                eprint!("corpus-gate:\n{pass_table}");
            }
        }
        if let Some(path) = prepared_dests.decompile_bench_json.as_deref() {
            decompile_bench_json_error = bench_report
                .write_json_atomic(path)
                .map_err(|e| format!("--decompile-bench-json {}: {e}", path.display()))
                .err();
            if decompile_bench_json_error.is_none() {
                eprintln!("corpus-gate: wrote decompile bench JSON {}", path.display());
            }
        }
    }

    let code = finish_post_plan_report(&report, prepared_dests.json.as_deref(), cli.max_print);
    let mut sidecar_failed = false;
    if let Some(e) = cost_json_error {
        eprintln!("corpus-gate: {e} (parity verdict above is unaffected; exiting nonzero)");
        sidecar_failed = true;
    }
    if let Some(e) = decompile_bench_json_error {
        eprintln!("corpus-gate: {e} (parity verdict above is unaffected; exiting nonzero)");
        sidecar_failed = true;
    }
    if sidecar_failed {
        return Ok(ExitCode::from(1));
    }
    Ok(code)
}

fn summarize(m: &Manifest, result: &RunResult, top_slow: usize) {
    for (i, wave) in m.waves.iter().enumerate() {
        let (mut ok, mut err, mut invalid) = (0usize, 0usize, 0usize);
        let mut t = [0u64; 9];
        for row in m.rows.values() {
            match &row.cells[i] {
                Cell::Err(_) => err += 1,
                Cell::Ok { valid, counts: c } => {
                    ok += 1;
                    invalid += usize::from(!valid);
                    let add = [
                        c.exclusive_scan,
                        c.inclusive_scan,
                        c.reduce,
                        c.storage_stores,
                        c.image_writes,
                        c.atomics,
                        c.barriers,
                        c.zero_exec.total() - c.zero_exec.dead_latch,
                        c.zero_exec.dead_latch,
                    ];
                    for (slot, v) in t.iter_mut().zip(add) {
                        *slot += u64::from(v);
                    }
                }
            }
        }
        let st = &result.stats[i];
        println!(
            "wave{wave}: {} shaders, {ok} translated, {err} failed ({} panics), {invalid} invalid (in-process); {:.2}s",
            m.rows.len(),
            st.panics,
            st.elapsed.as_secs_f64()
        );
        println!(
            "  excl_scan={} incl_scan={} reduce={} storage_stores={} image_writes={} atomics={} barriers={} zero_exec={} dead_latch={}",
            t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8]
        );
        if let Some(block) = run::format_latency_report_with_passes(
            &st.timings,
            top_slow,
            st.pass_profile.as_ref().map(|p| &p.shader_top_pass),
        ) {
            print!("{block}");
        }
        if st.spirv_val_run > 0 {
            let failed = result.val_failures.iter().filter(|f| f.wave == *wave).count();
            println!(
                "  spirv-val: {} run, {failed} failed (backend={}, in_process={}, cli_fallback={}, cli_explicit={})",
                st.spirv_val_run,
                st.spirv_val_backend,
                st.spirv_val_in_process,
                st.spirv_val_cli_fallback,
                st.spirv_val_cli_explicit,
            );
        }
    }
}

fn print_failure(f: &Failure) {
    let tag = if f.allowed { "allowed" } else { "FAIL" };
    println!("  {tag} wave{} {:016x} {} [{}] {}", f.wave, f.hash, f.stage, f.kind.name(), f.detail);
}

fn print_report(report: &Report, max_print: usize) {
    let blocking = report.blocking().count();
    for kind in Kind::ALL {
        let n = report.blocking().filter(|f| f.kind == kind).count();
        if n > 0 {
            println!("  {n:>6} x {}", kind.name());
        }
    }
    for f in report.failures.iter().filter(|f| !f.allowed).take(max_print) {
        print_failure(f);
    }
    if blocking > max_print {
        println!("  ... {} more not shown (raise --max-print)", blocking - max_print);
    }
    let allowed = report.failures.len() - blocking;
    if allowed > 0 {
        println!("  {allowed} failure(s) downgraded by the allowlist");
    }
}

fn run_legacy_decoder_gate(cli: &Cli, shaders: &[(u64, &[u8])]) -> Result<bool, String> {
    let _llvm_ver = llvm::verify_llvm_preflight(&cli.llvm_dir)?;
    let mut records = Vec::with_capacity(shaders.len());
    for &(_, slice) in shaders {
        let id = ShaderId::from_container_bytes(slice)?;
        records.push((id, slice));
    }
    let census = decoder::decode_corpus(&records, cli.jobs);
    let llvm_sub = llvm::cross_check_witnesses(&cli.llvm_dir, &census);
    let (g3, issues) = decoder::build_gate_report(records.len() as u64, &census, None, Some(llvm_sub));
    println!(
        "decoder gate {}: programs={}, cells={}, violations={}",
        if g3.status == GateStatus::Pass { "PASS" } else { "FAIL" },
        census.programs,
        census.witnesses.len(),
        g3.violations
    );
    for issue in issues.iter().take(cli.max_print) {
        println!("  FAIL [{}] {}: {}", issue.gate.as_str(), issue.code, issue.message);
    }
    Ok(g3.status == GateStatus::Pass)
}

type WaveProfiles = BTreeMap<u32, vesuvite_shader::emit_spirv::SpirvOptions>;

/// Loads `parity-v1.json` and returns each wave's validated feature profile (with `overrides` layered on).
fn load_wave_profiles(waves: &[u32], parity_baseline: Option<&Path>, overrides: ProfileOverrides) -> Result<WaveProfiles, String> {
    let baseline_dir = resolve_parity_baseline_dir(parity_baseline)?;
    let config = load_parity_config(&baseline_dir.join("parity-v1.json"))?;
    let mut profiles = BTreeMap::new();
    for &wave in waves {
        let profile = config
            .profile_for_wave(wave)
            .ok_or_else(|| format!("missing FeatureProfile for host wave {wave}"))?;
        profile.validate()?;
        profiles.insert(wave, profile.spirv_options_with_overrides(overrides));
    }
    Ok(profiles)
}

/// `check --helper-census`: translate-only census; never reads `--baseline` and never runs the LLVM decoder.
fn execute_helper_census(cli: &Cli) -> Result<ExitCode, String> {
    let profile_overrides = ProfileOverrides::from_cli(cli.profile, cli.host_isa_rdna2_aco).with_driver_floats(cli.driver_floats);
    let wave_profiles = if cli.profile.uses_parity_base() {
        load_wave_profiles(&cli.waves, cli.parity_baseline.as_deref(), profile_overrides)?
    } else {
        BTreeMap::new()
    };
    let data = std::fs::read(&cli.corpus).map_err(|e| format!("read corpus {}: {e}", cli.corpus.display()))?;
    let corpus = run::parse_corpus(&data, cli.selection.limit)?;
    let timed = run::run_helper_census_timed(
        &corpus,
        &HelperCensusOptions {
            waves: cli.waves.clone(),
            jobs: cli.jobs,
            compiler: cli.compiler,
            float_contract: cli.float_contract,
            robust_ssbo_loads: cli.robust_ssbo_loads,
            profile_overrides,
            wave_profiles,
        },
    )?;
    let header = format!(
        "helper-census {}: {} unique shaders, compiler {} profile {} float-contract {} robust-ssbo-loads {} host-isa-rdna2-aco {} waves {:?} jobs {} (non-certifying)",
        cli.corpus.display(),
        corpus.shaders.len(),
        compiler_label(cli.compiler),
        cli.profile.label(),
        run::float_contract_label(cli.float_contract),
        run::robust_ssbo_loads_label(cli.robust_ssbo_loads),
        cli.host_isa_rdna2_aco,
        cli.waves,
        cli.jobs,
    );
    print!("{}", timed.report.render(&header));
    let top_n = cli.top_slow.unwrap_or(DEFAULT_HELPER_CENSUS_TOP_SLOW);
    for w in &timed.report.waves {
        if let Some(timings) = timed.wave_timings.get(&w.wave)
            && let Some(block) = run::format_latency_report(timings, top_n)
        {
            if timed.report.waves.len() > 1 {
                println!("w{}:", w.wave);
            }
            print!("{block}");
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn execute(cli: &Cli) -> Result<ExitCode, String> {
    if cli.parity || cli.capture_parity.is_some() {
        return execute_parity(cli);
    }
    if let Some(needle) = &cli.only_refusal {
        let sweep = inspect::RefusalSweep {
            corpus: &cli.corpus,
            needle,
            compiler: cli.compiler,
            waves: &cli.waves,
            jobs: cli.jobs,
            limit: cli.selection.limit,
            profile: cli.profile,
            host_isa_rdna2_aco: cli.host_isa_rdna2_aco,
            float_contract: cli.float_contract,
            robust_ssbo_loads: cli.robust_ssbo_loads,
        };
        print!("{}", inspect::only_refusal(&sweep)?);
        return Ok(ExitCode::SUCCESS);
    }
    if let Some(digest_path) = cli.digest_out.as_deref() {
        validate_json_destination_shape("--digest-out", digest_path)?;
    }
    if let Some(bench_path) = cli.decompile_bench_json.as_deref() {
        if bench_path.as_os_str().is_empty() || is_stdout_path(bench_path) {
            return Err("--decompile-bench-json requires a non-empty file path ('-' is not supported)".to_string());
        }
        validate_json_destination_shape("--decompile-bench-json", bench_path)?;
    }
    if cli.helper_census {
        return execute_helper_census(cli);
    }
    let standard_profile = if cli.saw_profile { cli.profile } else { CliProfile::P00 };
    let profile_overrides = ProfileOverrides::from_cli(standard_profile, cli.host_isa_rdna2_aco).with_driver_floats(cli.driver_floats);
    let wave_profiles = if standard_profile.uses_parity_base() {
        load_wave_profiles(&cli.waves, cli.parity_baseline.as_deref(), profile_overrides)?
    } else {
        BTreeMap::new()
    };
    let started = Instant::now();
    let data = std::fs::read(&cli.corpus).map_err(|e| format!("read corpus {}: {e}", cli.corpus.display()))?;
    let corpus = run::parse_corpus(&data, cli.selection.limit)?;
    println!(
        "corpus {}: {} unique shaders ({} duplicate, {} unparsable skipped), waves {:?}, {} jobs",
        cli.corpus.display(),
        corpus.shaders.len(),
        corpus.duplicates,
        corpus.unparsable,
        cli.waves,
        cli.jobs
    );
    eprintln!(
        "corpus-gate: compiler {} float-contract {} robust-ssbo-loads {}",
        compiler_label(cli.compiler),
        run::float_contract_label(cli.float_contract),
        run::robust_ssbo_loads_label(cli.robust_ssbo_loads),
    );
    let opts = RunOptions {
        waves: cli.waves.clone(),
        jobs: cli.jobs,
        val_mode: cli.val_mode.clone(),
        spirv_val: cli.spirv_val.clone(),
        compiler: cli.compiler,
        float_contract: cli.float_contract,
        robust_ssbo_loads: cli.robust_ssbo_loads,
        profile_overrides,
        wave_profiles,
        collect_digests: cli.digest_out.is_some(),
        pass_profile: cli.pass_profile,
    };
    if let Some(digest_path) = cli.digest_out.as_deref()
        && (digest_path.as_os_str().is_empty() || is_stdout_path(digest_path))
    {
        return Err("--digest-out requires a non-empty file path ('-' is not supported)".to_string());
    }
    if let Some(out) = &cli.half_chains {
        return vesuvite_corpus_gate::half_chains::census::execute(out, &data, &opts, &cli.selection);
    }
    if let Some(out) = &cli.barrier_order {
        return vesuvite_corpus_gate::barrier_order::census::execute(out, &data, &opts, &cli.selection);
    }
    if cli.full_digest.wanted() {
        return cli.full_digest.execute(&data, &opts, &cli.selection, standard_profile.label());
    }
    if cli.evaluate.wanted() {
        return cli.evaluate.execute(&data, &opts, &cli.selection);
    }
    if cli.command == "generate" {
        if cli.digest_out.is_some() {
            return Err("--digest-out is only supported with the check subcommand".to_string());
        }
        if cli.decompile_bench_json.is_some() || cli.pass_profile {
            return Err("--decompile-bench-json and --pass-profile are only supported with the check subcommand".to_string());
        }
        let target = cli.out.clone().unwrap_or_else(|| cli.baseline.clone());
        if target.exists() && !cli.force {
            return Err(format!("{} exists; pass --force to overwrite the pinned baseline", target.display()));
        }
        let result = run::run(&corpus, &opts, None)?;
        summarize(&result.manifest, &result, 0);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        let text = result.manifest.render();
        std::fs::write(&target, &text).map_err(|e| format!("write {}: {e}", target.display()))?;
        println!("wrote {} ({} bytes) in {:.2}s", target.display(), text.len(), started.elapsed().as_secs_f64());
        for f in &result.val_failures {
            println!("  spirv-val FAIL wave{} {:016x} {}: {}", f.wave, f.hash, f.stage, first_line(&f.message));
        }
        return Ok(ExitCode::SUCCESS);
    }
    let prepared_dests = prepare_check_destinations(
        &cli.corpus,
        &cli.baseline,
        cli.allow.as_deref(),
        cli.decompile_bench_json.as_deref(),
        cli.digest_out.as_deref(),
        cli.dump.as_deref(),
    )?;
    let baseline = read_baseline(&cli.baseline)?;
    let allow = match &cli.allow {
        Some(p) => Allow::parse(&std::fs::read_to_string(p).map_err(|e| format!("read allowlist {}: {e}", p.display()))?)?,
        None => Allow::default(),
    };
    let result = run::run(&corpus, &opts, Some(&baseline))?;
    let top_slow = cli
        .top_slow
        .unwrap_or(if prepared_dests.decompile_bench_json.is_some() { DEFAULT_DECOMPILE_BENCH_TOP_SLOW } else { 0 });
    summarize(&result.manifest, &result, top_slow);
    if let Some(digest_path) = prepared_dests.digest_out.as_deref() {
        let expected_hashes: Vec<u64> = corpus.shaders.iter().map(|&(h, _)| h).collect();
        let table = DigestTable::from_rows_for_coverage(result.digest_rows, &expected_hashes, &opts.waves)?;
        table.write_tsv_atomic(digest_path)?;
        println!(
            "wrote digest TSV {} ({} rows: {} ok, {} refused, {} error)",
            digest_path.display(),
            table.len(),
            table.ok_count(),
            table.refused_count(),
            table.error_count(),
        );
    }
    if let Some(dump) = prepared_dests.dump.as_deref() {
        std::fs::write(dump, result.manifest.render()).map_err(|e| format!("write {}: {e}", dump.display()))?;
    }
    let gate = Options {
        barrier_slack: cli.barrier_slack,
        barrier_total_pct: cli.barrier_total_pct,
        allow_missing: cli.selection.limit.is_some(),
        gate_dead_latch: cli.gate_dead_latch,
    };
    let mut report = diff::check(&baseline, &result.manifest, &gate, &allow)?;
    for f in &result.val_failures {
        report.failures.push(Failure {
            wave: f.wave,
            hash: f.hash,
            stage: f.stage.clone(),
            kind: Kind::SpirvVal,
            detail: first_line(&f.message).to_string(),
            allowed: allow.allows(f.hash, Kind::SpirvVal),
        });
    }
    let decoder_ok = if cli.gate_decoder {
        run_legacy_decoder_gate(cli, &corpus.shaders)?
    } else {
        true
    };
    let gate_passed = report.passed() && decoder_ok;
    if cli.pass_profile || prepared_dests.decompile_bench_json.is_some() {
        let bench_report = run::DecompileBenchReport::from_check_run(
            &result.manifest,
            &result.stats,
            &result.val_failures,
            gate_passed,
            cli.pass_profile,
        );
        if cli.pass_profile {
            let pass_table = run::format_pass_profile_report(&bench_report.per_pass_cpu_ms, DEFAULT_PASS_PROFILE_TOP_ROWS);
            if !pass_table.is_empty() {
                print!("{pass_table}");
            }
        }
        if let Some(bench_path) = prepared_dests.decompile_bench_json.as_deref() {
            bench_report.write_json_atomic(bench_path)?;
            println!("wrote decompile bench JSON {}", bench_path.display());
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    if gate_passed {
        println!("corpus gate PASS against {} in {elapsed:.2}s", cli.baseline.display());
        print_report(&report, cli.max_print);
        Ok(ExitCode::SUCCESS)
    } else {
        println!("corpus gate FAIL against {} in {elapsed:.2}s", cli.baseline.display());
        print_report(&report, cli.max_print);
        Ok(ExitCode::from(1))
    }
}

fn first_line(s: &str) -> &str {
    s.lines().next().unwrap_or("")
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let inspecting = args.first().is_some_and(|a| a == "inspect");
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", if inspecting { inspect::USAGE } else { USAGE });
        return ExitCode::SUCCESS;
    }
    if inspecting {
        let parsed = match inspect::parse(&args[1..], &run::default_corpus().to_string_lossy()) {
            Ok(parsed) => parsed,
            Err(e) => {
                eprintln!("corpus-gate inspect: {e}\n{}", inspect::USAGE);
                return ExitCode::from(2);
            }
        };
        return match inspect::execute(&parsed) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("corpus-gate inspect: {e}");
                ExitCode::from(2)
            }
        };
    }
    match parse_args(&args).and_then(|cli| execute(&cli)) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("corpus-gate: {e}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn defaults_run_both_waves_without_external_validation() {
        let cli = parse_args(&args("check")).expect("parse");
        assert_eq!(cli.waves, vec![32, 64]);
        assert!(matches!(cli.val_mode, ValMode::None));
        assert!(cli.spirv_val.is_none());
        assert_eq!(cli.barrier_slack, 0);
        assert!(cli.gate_dead_latch);
        assert!(!cli.parity);
        assert!(cli.capture_parity.is_none());
        assert!(!cli.gate_decoder);
        assert_eq!(cli.llvm_dir, PathBuf::from(DEFAULT_LLVM_DIR));
        assert_eq!(cli.compiler, CompilerProvenance::V2);
    }

    #[test]
    fn dead_latch_gating_defaults_on_and_can_be_disabled_in_legacy_check() {
        let on = parse_args(&args("check --gate-dead-latch")).expect("parse");
        assert!(on.gate_dead_latch);
        let off = parse_args(&args("check --no-gate-dead-latch")).expect("parse");
        assert!(!off.gate_dead_latch);
    }

    #[test]
    fn spirv_val_bin_flag_forces_explicit_cli() {
        let default_cli = parse_args(&args("check --spirv-val-all")).expect("parse");
        assert!(default_cli.spirv_val.is_none());

        let usr_bin = parse_args(&args("check --spirv-val-bin /usr/bin/spirv-val")).expect("parse");
        assert_eq!(usr_bin.spirv_val, Some(PathBuf::from("/usr/bin/spirv-val")));

        let custom = parse_args(&args("check --spirv-val-bin /custom/path/spirv-val")).expect("parse");
        assert_eq!(custom.spirv_val, Some(PathBuf::from("/custom/path/spirv-val")));
    }

    #[test]
    fn flags_parse() {
        let cli = parse_args(&args(
            "check --waves 64 --jobs 3 --limit 50 --spirv-val-sample 7 --barrier-slack 1 --barrier-total-pct 2.5 --allow a.txt",
        ))
        .expect("parse");
        assert_eq!((cli.waves.clone(), cli.jobs, cli.selection.limit), (vec![64], 3, Some(50)));
        assert!(matches!(cli.val_mode, ValMode::Sample(7)));
        assert_eq!((cli.barrier_slack, cli.barrier_total_pct), (1, Some(2.5)));
    }

    #[test]
    fn parity_flags_parse_and_reject_invalid_combinations() {
        let ok = parse_args(&args(
            "check --parity --replacement-dir /tmp/r --shader-src-dir /tmp/s --llvm-dir /usr/bin --parity-baseline /tmp/b --json - --gate-decoder",
        ))
        .expect("valid parity (V2 default)");
        assert!(ok.parity);
        assert_eq!(ok.compiler, CompilerProvenance::V2);
        assert_eq!(ok.replacement_dir, Some(PathBuf::from("/tmp/r")));
        assert_eq!(ok.shader_src_dir, Some(PathBuf::from("/tmp/s")));
        assert_eq!(ok.parity_baseline, Some(PathBuf::from("/tmp/b")));
        assert_eq!(ok.json, Some(PathBuf::from("-")));
        assert!(ok.gate_decoder);

        let cap = parse_args(&args(
            "check --capture-parity /tmp/cap --replacement-dir /tmp/r --parity-baseline /tmp/b",
        ))
        .expect("valid capture");
        assert_eq!(cap.capture_parity, Some(PathBuf::from("/tmp/cap")));
        assert_eq!(cap.parity_baseline, Some(PathBuf::from("/tmp/b")));
        assert!(cap.saw_parity_baseline);

        for accepted in [
            "check --parity --replacement-dir /tmp/r --waves 32,64",
            "check --parity --compiler v2 --replacement-dir /tmp/r",
            "check --parity --replacement-dir /tmp/r --waves 64,32",
            "check --parity --replacement-dir /tmp/r --gate-dead-latch",
            "check --parity --replacement-dir /tmp/r --spirv-val-all",
            "check --parity --replacement-dir /tmp/r --limit 5",
            "check --parity --replacement-dir /tmp/r --only 002e93a6cc2aa355",
            "check --parity --replacement-dir /tmp/r --only 002e93a6cc2aa355,0e64f14fae060d04 --limit 1",
            "check --parity --compiler v2 --replacement-dir /tmp/r --only-blake3 f133e35efed2a48a",
            "check --parity --replacement-dir /tmp/r --only-blake3 f133e35efed2a48a,0e64f14fae060d04 --limit 1",
            "check --compiler v2",
            "generate --compiler v2",
            "check --capture-parity /tmp/cap --compiler v2 --replacement-dir /tmp/r --parity-baseline /tmp/b",
            "check --waves 32,64 --float-contract exact --robust-ssbo-loads on --spirv-val-all",
            "check --waves 32 --float-contract nv-observation --robust-ssbo-loads on --spirv-val-all",
        ] {
            assert!(parse_args(&args(accepted)).is_ok(), "expected Ok for {accepted:?}");
        }

        let rejected = [
            "check --parity",
            "check --compiler v1",
            "check --parity --compiler v1 --replacement-dir /tmp/r",
            "check --parity --compiler both --replacement-dir /tmp/r",
            "check --parity --compiler v3 --replacement-dir /tmp/r",
            "check --parity --compiler --replacement-dir /tmp/r",
            "check --parity --replacement-dir /tmp/r --only-blake3 deadbeef",
            "check --parity --replacement-dir /tmp/r --only-blake3 f133e35efed2a48a --only-blake3 f133e35efed2a48a",
            "check --parity --replacement-dir /tmp/r --only 002e93a6cc2aa355 --only-blake3 f133e35efed2a48a",
            "check --capture-parity /tmp/cap --replacement-dir /tmp/r --parity-baseline /tmp/b --only-blake3 f133e35efed2a48a",
            "check --only-blake3 f133e35efed2a48a",
            "generate --only-blake3 f133e35efed2a48a",
            "check --parity --replacement-dir /tmp/r --limit 0",
            "check --parity --replacement-dir /tmp/r --only",
            "check --parity --replacement-dir /tmp/r --only deadbeef",
            "check --parity --replacement-dir /tmp/r --only 002e93a6cc2aa355,002e93a6cc2aa355",
            "check --parity --replacement-dir /tmp/r --only 002e93a6cc2aa355 --only 002e93a6cc2aa355",
            "check --only 002e93a6cc2aa355",
            "generate --only 002e93a6cc2aa355",
            "check --parity --replacement-dir /tmp/r --wave 32",
            "check --parity --replacement-dir /tmp/r --waves 64",
            "check --parity --replacement-dir /tmp/r --wave 32 --waves 32,64",
            "check --parity --replacement-dir /tmp/r --no-gate-dead-latch",
            "check --parity --replacement-dir /tmp/r --no-gate-dead-latch --gate-dead-latch",
            "check --parity --replacement-dir /tmp/r --spirv-val-bin /usr/bin/spirv-val",
            "check --parity --replacement-dir /tmp/r --spirv-val-sample 10",
            "check --parity --replacement-dir /tmp/r --spirv-val-sample 1 --spirv-val-all",
            "check --parity --replacement-dir /tmp/r --spirv-val-changed",
            "check --parity --replacement-dir /tmp/r --spirv-val-changed --spirv-val-all",
            "check --parity --replacement-dir /tmp/r --allow a.txt",
            "check --parity --replacement-dir /tmp/r --allowlist a.txt",
            "check --parity --capture-parity /tmp/cap --replacement-dir /tmp/r --parity-baseline /tmp/b",
            "check --capture-parity /tmp/cap",
            "check --capture-parity /tmp/cap --replacement-dir /tmp/r",
            "check --capture-parity /tmp/cap --replacement-dir /tmp/r --parity-baseline /tmp/b --limit 5",
            "check --capture-parity /tmp/cap --replacement-dir /tmp/r --parity-baseline /tmp/b --only 002e93a6cc2aa355",
            "check --capture-parity /tmp/cap --replacement-dir /tmp/r --parity-baseline /tmp/b --spirv-val-sample 1 --spirv-val-all",
            "check --json /tmp/out.json",
            "generate --parity --replacement-dir /tmp/r",
        ];
        for case in rejected {
            assert!(parse_args(&args(case)).is_err(), "expected Err for {case:?}");
        }
    }

    #[test]
    fn post_plan_capture_write_failure_records_g7_issue_and_emits_exit_1() {
        let dir = std::env::temp_dir().join(format!("vesuvite-cg-main-postplan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let regular_file = dir.join("not-a-dir");
        std::fs::write(&regular_file, b"occupied").expect("write regular file");
        let json_out = dir.join("report.json");

        let census = parity::IsaCensus::default();
        let mut all_issues = Vec::new();
        let mut g7_input_issues = Vec::new();
        let bad_capture = PreparedCapturePaths {
            dir: regular_file.clone(),
            isa: regular_file.join("isa-v1.tsv"),
            budgets: regular_file.join("budgets-v1.tsv"),
            faults: regular_file.join("faults-v1.json"),
        };
        write_capture_candidates(&bad_capture, &census, &[], &mut all_issues, &mut g7_input_issues);
        assert!(
            g7_input_issues
                .iter()
                .any(|i| i.gate == GateId::G7Accounting && i.code == "capture_write_failed"),
            "expected G7 capture_write_failed issue: {g7_input_issues:?}"
        );

        let report = ParityReport {
            schema: PARITY_SCHEMA_VERSION.to_string(),
            mode: "capture".to_string(),
            certifying: false,
            partial_filter: None,
            compiler: vesuvite_shader::CompilerProvenance::V2,
            status: GateStatus::Fail,
            corpus_path: "synthetic".to_string(),
            corpus_sha256: "0".repeat(64),
            corpus_bytes: 0,
            profile_ids: BTreeMap::new(),
            overall: Counts6::default(),
            overall_violations: error_count(&g7_input_issues),
            overall_known_refused: 0,
            validator_audit: Vec::new(),
            gates: Vec::new(),
            issues: g7_input_issues,
            runtime_obligations: Vec::new(),
        };
        let code = finish_post_plan_report(&report, Some(&json_out), 10);
        assert_eq!(code, ExitCode::from(1));
        let rendered = std::fs::read_to_string(&json_out).expect("read json");
        let parsed: ParityReport = serde_json::from_str(&rendered).expect("parse json");
        assert_eq!(parsed.status, GateStatus::Fail);
        assert!(parsed.issues.iter().any(|i| i.gate == GateId::G7Accounting && i.code == "capture_write_failed"));

        let unwritable_json_code = finish_post_plan_report(&report, Some(&dir), 10);
        assert_eq!(unwritable_json_code, ExitCode::from(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bad_usage_is_rejected() {
        assert!(parse_args(&args("")).is_err());
        assert!(parse_args(&args("frobnicate")).is_err());
        assert!(parse_args(&args("check --waves 16")).is_err());
        assert!(parse_args(&args("check --jobs 0")).is_err());
        assert!(parse_args(&args("check --nope")).is_err());
        assert!(parse_args(&args("check --corpus")).is_err());
        assert!(parse_args(&args("generate --spirv-val-changed")).is_err());
        assert!(parse_args(&args("generate --spirv-val-changed --spirv-val-all")).is_err());
        assert!(parse_args(&args("generate --limit 5")).is_err());
        assert!(parse_args(&args("generate --limit 5 --out /tmp/x")).is_ok());
    }

    fn record(bytes: &'static [u8]) -> CorpusRecord<'static> {
        CorpusRecord {
            id: ShaderId::from_container_bytes(bytes).expect("id"),
            stage: vesuvite_shader::HwStage::Cs,
            console_wave: 32,
            bytes,
        }
    }

    #[test]
    fn only_blake3_never_certifies_or_runs_the_p07_sweep() {
        let witness = CorpusRecord { id: budgets::P07_WITNESS, ..record(b"DXBC-p07-witness-bytes") };
        let other = record(b"DXBC-another-record-bytes");
        let records = [witness, other];
        let profile_ids = BTreeMap::from([(32, "linux-w32-v1".to_string()), (64, "linux-w64-v1".to_string())]);
        let raw: Vec<(ShaderId, &[u8])> = records.iter().map(|r| (r.id, r.bytes)).collect();
        let hex = parity::format_hex64(witness.id.title_be);

        let cli = parse_args(&args(&format!(
            "check --parity --compiler v2 --only-blake3 {hex} --replacement-dir /tmp/r"
        )))
        .expect("parse");
        let plan = ParityRunPlan::from_cli(&cli);
        assert_eq!(plan.compiler, CompilerProvenance::V2);
        assert!(plan.selection.is_partial());
        assert!(!plan.certifying());
        assert_eq!(plan.mode_label(), PARITY_MODE_PARTIAL);
        assert_eq!(plan.v2_gates(), budgets::V2GateDisposition::Skipped(budgets::V2GateSkip::Partial));
        let (selected, partial_filter) = plan.select(&records).expect("select");
        assert_eq!(selected.iter().map(|r| r.id).collect::<Vec<_>>(), vec![witness.id]);
        let pf = partial_filter.expect("partial_filter");
        assert_eq!(pf.only_blake3, vec![hex.clone()]);
        assert_eq!((pf.selected_shaders, pf.total_corpus_shaders), (1, 2));

        let mut calls = 0usize;
        let outcome = budgets::run_v2_sub_gates(plan.v2_gates(), &[], &profile_ids, &raw, |_, _| {
            calls += 1;
            Ok(Vec::new())
        });
        assert_eq!(outcome.as_ref().err(), Some(&budgets::V2GateSkip::Partial));
        assert_eq!(calls, 0, "--only-blake3 must never launch the p07 witness sweep");

        let full = ParityRunPlan::from_cli(
            &parse_args(&args("check --parity --compiler v2 --replacement-dir /tmp/r")).expect("parse full"),
        );
        assert!(full.certifying());
        assert_eq!(full.v2_gates(), budgets::V2GateDisposition::Run);
        assert_eq!(full.select(&records).expect("select all").1, None);
        let mut full_calls = 0usize;
        let ran = budgets::run_v2_sub_gates(full.v2_gates(), &[], &profile_ids, &raw, |_, _| {
            full_calls += 1;
            Err("refused".to_string())
        });
        assert!(ran.is_ok());
        assert_eq!(full_calls, 1, "a certifying v2 run translates the witness once under v2");

        for partial in [
            "check --parity --compiler v2 --replacement-dir /tmp/r --limit 1".to_string(),
            format!("check --parity --compiler v2 --replacement-dir /tmp/r --only {hex}"),
        ] {
            let plan = ParityRunPlan::from_cli(&parse_args(&args(&partial)).expect("parse"));
            assert!(!plan.certifying(), "{partial}");
            assert_eq!(plan.v2_gates(), budgets::V2GateDisposition::Skipped(budgets::V2GateSkip::Partial));
        }

        let missing = ParityRunPlan::from_cli(
            &parse_args(&args("check --parity --compiler v2 --replacement-dir /tmp/r --only-blake3 deadbeefcafebabe"))
                .expect("parse"),
        );
        assert!(missing.select(&records).is_err(), "a missing --only-blake3 key must fail");
    }

    #[test]
    fn float_contract_defaults_to_exact_and_cost_report_needs_a_parity_run() {
        assert_eq!(parse_args(&args("check")).expect("parse").float_contract, FloatContract::Exact);
        let relaxed = parse_args(&args("check --float-contract nv-observation --waves 32")).expect("parse");
        assert_eq!(relaxed.float_contract, FloatContract::NvObservation);
        let census = parse_args(&args("check --parity --compiler v2 --replacement-dir /tmp/r --cost-report --cost-json /tmp/c.json")).expect("parse");
        assert!(census.cost_report && census.cost_json.is_some());
        assert!(!parse_args(&args("check --parity --compiler v2 --replacement-dir /tmp/r")).expect("parse").cost_report);
        assert!(parse_args(&args("generate --float-contract nv-observation --out /tmp/o.manifest")).is_ok());
        for bad in [
            "check --float-contract",
            "check --float-contract fast",
            "check --cost-report",
            "check --cost-json /tmp/c.json",
            "check --parity --compiler v2 --replacement-dir /tmp/r --cost-json /tmp/c.json",
            "generate --cost-report",
            "generate --float-contract nv-observation",
        ] {
            assert!(parse_args(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn robust_ssbo_loads_defaults_off_and_supports_flag_or_explicit_value() {
        assert!(!parse_args(&args("check")).expect("parse").robust_ssbo_loads);
        assert!(parse_args(&args("check --robust-ssbo-loads")).expect("parse").robust_ssbo_loads);
        assert!(parse_args(&args("check --robust-ssbo-loads --waves 32")).expect("parse").robust_ssbo_loads);
        assert!(parse_args(&args("check --robust-ssbo-loads on --waves 32")).expect("parse").robust_ssbo_loads);
        assert!(!parse_args(&args("check --robust-ssbo-loads off --waves 32")).expect("parse").robust_ssbo_loads);
        assert!(parse_args(&args("check --robust-ssbo-loads=on")).expect("parse").robust_ssbo_loads);
        assert!(!parse_args(&args("check --robust-ssbo-loads=off")).expect("parse").robust_ssbo_loads);
        assert!(
            parse_args(&args("check --parity --compiler v2 --replacement-dir /tmp/r --robust-ssbo-loads"))
                .expect("parse")
                .robust_ssbo_loads
        );
        assert!(parse_args(&args("generate --robust-ssbo-loads --out /tmp/o.manifest")).is_ok());
        for bad in [
            "check --robust-ssbo-loads fast",
            "check --robust-ssbo-loads=1",
            "generate --robust-ssbo-loads",
            "generate --robust-ssbo-loads on",
        ] {
            assert!(parse_args(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn only_refusal_is_a_non_certifying_check_sweep_with_width_profile_and_limit() {
        let cli = parse_args(&args("check --only-refusal wave --compiler v2")).expect("parse");
        assert_eq!(cli.only_refusal.as_deref(), Some("wave"));
        assert_eq!((cli.waves.clone(), cli.profile, cli.selection.limit, cli.parity), (vec![32, 64], CliProfile::P07, None, false));
        let narrow = parse_args(&args("check --only-refusal x --width 64 --profile 00 --limit 25 --jobs 3")).expect("parse");
        assert_eq!((narrow.waves.clone(), narrow.profile, narrow.selection.limit, narrow.jobs), (vec![64], CliProfile::P00, Some(25), 3));
        assert_eq!(narrow.compiler, CompilerProvenance::V2);
        let waves = parse_args(&args("check --only-refusal x --waves 32")).expect("parse");
        assert_eq!(waves.waves, vec![32]);
        let spaced = parse_args(&["check".to_string(), "--only-refusal".to_string(), "program counter".to_string()]).expect("parse");
        assert_eq!(spaced.only_refusal.as_deref(), Some("program counter"));
        for bad in [
            "check --only-refusal",
            "check --only-refusal x --width 16",
            "check --only-refusal x --profile 01",
            "check --only-refusal x --width 32 --waves 32",
            "check --only-refusal x --limit 0",
            "check --only-refusal x --parity --compiler v2 --replacement-dir /tmp/r",
            "check --only-refusal x --only 002e93a6cc2aa355",
            "check --only-refusal x --json -",
            "generate --only-refusal x",
            "check --width 32",
            "check --profile 07",
            "generate --width 32",
        ] {
            assert!(parse_args(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn w14_profiles_and_host_isa_flag_parse_in_every_supported_mode() {
        for (label, want) in [("0f", CliProfile::P0f), ("37", CliProfile::P37), ("3f", CliProfile::P3f)] {
            for line in [
                format!("check --parity --replacement-dir /tmp/r --profile {label} --host-isa-rdna2-aco"),
                format!("check --only-refusal wave --profile {label} --host-isa-rdna2-aco"),
                format!("check --digest-out /tmp/d.tsv --profile {label} --host-isa-rdna2-aco"),
                format!("check --helper-census --profile {label} --host-isa-rdna2-aco"),
                format!("generate --out /tmp/o.manifest --profile {label} --host-isa-rdna2-aco"),
            ] {
                let cli = parse_args(&args(&line)).unwrap_or_else(|e| panic!("{line:?}: {e}"));
                assert_eq!((cli.profile, cli.saw_profile, cli.host_isa_rdna2_aco), (want, true, true), "{line:?}");
            }
        }
        let census = parse_args(&args("check --helper-census")).expect("bare census");
        assert_eq!((census.helper_census, census.profile, census.host_isa_rdna2_aco), (true, CliProfile::P07, false));
        let narrow = parse_args(&args("check --helper-census --width 64 --limit 3 --jobs 2")).expect("narrow census");
        assert_eq!((narrow.waves.clone(), narrow.selection.limit, narrow.jobs), (vec![64], Some(3), 2));
        assert!(parse_args(&args("check --host-isa-rdna2-aco --waves 32")).expect("check aco").host_isa_rdna2_aco);
        for bad in [
            "check --helper-census --parity --replacement-dir /tmp/r",
            "check --helper-census --capture-parity /tmp/c --replacement-dir /tmp/r --parity-baseline /tmp/b",
            "check --helper-census --only-refusal wave",
            "check --helper-census --digest-out /tmp/d.tsv",
            "check --helper-census --json -",
            "check --helper-census --dump /tmp/m.manifest",
            "check --helper-census --only 002e93a6cc2aa355",
            "check --helper-census --gate-decoder",
            "check --helper-census --limit 0",
            "check --helper-census --width 32 --waves 32",
            "check --helper-census --profile 01",
            "generate --helper-census --out /tmp/o.manifest",
            "generate --host-isa-rdna2-aco",
            "generate --profile 0f",
            "check --parity --replacement-dir /tmp/r --profile 00",
            "check --profile 3f",
        ] {
            assert!(parse_args(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn execute_helper_census_runs_without_a_baseline_manifest() {
        let dir = std::env::temp_dir().join(format!("vesuvite-cg-main-census-{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clean dir");
        }
        std::fs::create_dir_all(&dir).expect("mkdir");
        let blobs: Vec<Vec<u8>> = (1u64..=4)
            .map(|i| synthetic_cs_container(0x4000_0000_0000_0000 + i * 0x55, i % 2 == 0, &[0xbf81_0000], i as u32))
            .collect();
        let corpus_path = dir.join("corpus.bin");
        std::fs::write(&corpus_path, build_corpus_file(&blobs)).expect("write corpus");
        let missing_baseline = dir.join("absent.manifest");
        for extra in [&["--profile", "00"][..], &["--profile", "0f"], &["--profile", "3f", "--host-isa-rdna2-aco"]] {
            let mut argv: Vec<String> = ["check", "--helper-census", "--corpus"].map(String::from).to_vec();
            argv.push(corpus_path.to_string_lossy().into_owned());
            argv.extend(["--baseline".to_string(), missing_baseline.to_string_lossy().into_owned()]);
            argv.extend(["--waves", "32,64", "--jobs", "2"].map(String::from));
            argv.extend(extra.iter().map(|s| s.to_string()));
            let cli = parse_args(&argv).expect("parse census");
            assert_eq!(execute(&cli).unwrap_or_else(|e| panic!("{extra:?}: {e}")), ExitCode::SUCCESS, "{extra:?}");
        }
        assert!(!missing_baseline.exists(), "census must never write a manifest");
        std::fs::remove_dir_all(&dir).expect("cleanup");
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

    fn synthetic_cs_container_with_wg(
        digest_le: u64,
        wave32: bool,
        wg: [u32; 3],
        rsrc2: u32,
        code_words: &[u32],
        salt: u32,
    ) -> Vec<u8> {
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
        payload[stage_base + 0x24..stage_base + 0x28].copy_from_slice(&rsrc2.to_le_bytes());
        payload[stage_base + 0x28..stage_base + 0x2c].copy_from_slice(&wg[0].to_le_bytes());
        payload[stage_base + 0x2c..stage_base + 0x30].copy_from_slice(&wg[1].to_le_bytes());
        payload[stage_base + 0x30..stage_base + 0x34].copy_from_slice(&wg[2].to_le_bytes());
        for (i, &w) in code_words.iter().enumerate() {
            payload[code_off + i * 4..code_off + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        payload[code_off + code_bytes..code_off + code_bytes + 4].copy_from_slice(&salt.to_le_bytes());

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

    fn synthetic_cs_container(digest_le: u64, wave32: bool, code_words: &[u32], salt: u32) -> Vec<u8> {
        synthetic_cs_container_with_wg(digest_le, wave32, [1, 1, 1], 0, code_words, salt)
    }

    fn synthetic_cs_container_wg64_post(digest_le: u64, salt: u32) -> Vec<u8> {
        const CODE: &[u32] = &[
            0xBEFE_03FF, 0x00FF_FF00,
            0xBEFF_03FF, 0x0F0F_F0F0,
            0x3402_0082,
            0xDACC_0000, 0x0200_0001,
            0xBF8C_0000,
            0xBEFE_04C1,
            0xD834_0000, 0x0000_0201,
            0xBF81_0000,
        ];
        synthetic_cs_container_with_wg(digest_le, false, [64, 1, 1], 1 << 15, CODE, salt)
    }

    fn build_corpus_file(entries: &[Vec<u8>]) -> Vec<u8> {
        let mut v = b"VICPSHD1".to_vec();
        for e in entries {
            v.extend_from_slice(&(e.len() as u32).to_le_bytes());
            v.extend_from_slice(e);
        }
        v
    }

    #[test]
    fn digest_out_cli_flags_parse_and_validate() {
        let ok = parse_args(&args(
            "check --digest-out /tmp/d.tsv --float-contract nv-observation --robust-ssbo-loads on --waves 32,64 --profile 07 --jobs 12",
        ))
        .expect("parse check --digest-out");
        assert_eq!(ok.digest_out, Some(PathBuf::from("/tmp/d.tsv")));
        assert_eq!(ok.float_contract, FloatContract::NvObservation);
        assert!(ok.robust_ssbo_loads);
        assert_eq!(ok.waves, vec![32, 64]);
        assert!(ok.saw_profile && ok.profile == CliProfile::P07);
        assert_eq!(ok.jobs, 12);

        let bare = parse_args(&args("check --digest-out /tmp/d.tsv --profile 00 --waves 32 --jobs 4")).expect("parse bare");
        assert!(bare.saw_profile && bare.profile == CliProfile::P00);
        assert_eq!(bare.waves, vec![32]);

        let parity_ok = parse_args(&args(
            "check --parity --replacement-dir /tmp/r --digest-out /tmp/p.tsv --float-contract nv-observation --robust-ssbo-loads on --profile 07 --jobs 12",
        ))
        .expect("parse parity --digest-out");
        assert_eq!(parity_ok.digest_out, Some(PathBuf::from("/tmp/p.tsv")));

        for bad in [
            "check --digest-out",
            "check --digest-out -",
            "generate --digest-out /tmp/d.tsv",
            "check --only-refusal wave --digest-out /tmp/d.tsv",
            "check --parity --replacement-dir /tmp/r --digest-out /tmp/p.tsv --profile 00",
        ] {
            assert!(parse_args(&args(bad)).is_err(), "expected Err for {bad:?}");
        }
    }

    #[test]
    fn execute_check_digest_out_is_deterministic_and_fails_closed() {
        let dir = std::env::temp_dir().join(format!("vesuvite-cg-main-digest-{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clean dir");
        }
        std::fs::create_dir_all(&dir).expect("mkdir");

        let blobs: Vec<Vec<u8>> = (1u64..=4)
            .map(|i| synthetic_cs_container(0x3000_0000_0000_0000 + (5 - i) * 0x77, i % 2 == 0, &[0xbf81_0000], i as u32))
            .collect();
        let corpus_path = dir.join("corpus.bin");
        std::fs::write(&corpus_path, build_corpus_file(&blobs)).expect("write corpus");

        let baseline_path = dir.join("base.manifest");
        let gen_cli = parse_args(&[
            "generate".into(),
            "--corpus".into(),
            corpus_path.to_string_lossy().into_owned(),
            "--out".into(),
            baseline_path.to_string_lossy().into_owned(),
            "--waves".into(),
            "32,64".into(),
            "--jobs".into(),
            "1".into(),
        ])
        .expect("parse generate");
        assert_eq!(execute(&gen_cli).expect("generate"), ExitCode::SUCCESS);

        let j1_path = dir.join("j1.tsv");
        let j12_path = dir.join("j12.tsv");
        let p07_path = dir.join("p07.tsv");
        for (jobs, out) in [("1", &j1_path), ("12", &j12_path)] {
            let cli = parse_args(&[
                "check".into(),
                "--corpus".into(),
                corpus_path.to_string_lossy().into_owned(),
                "--baseline".into(),
                baseline_path.to_string_lossy().into_owned(),
                "--waves".into(),
                "32,64".into(),
                "--jobs".into(),
                jobs.into(),
                "--digest-out".into(),
                out.to_string_lossy().into_owned(),
            ])
            .expect("parse check");
            assert_eq!(execute(&cli).expect("execute check"), ExitCode::SUCCESS);
        }
        assert_eq!(
            std::fs::read(&j1_path).expect("read j1"),
            std::fs::read(&j12_path).expect("read j12"),
            "--jobs 1 and --jobs 12 CLI outputs must be byte-identical"
        );
        let cmp = vesuvite_corpus_gate::digest::compare_tsv_files(&j1_path, &j12_path).expect("compare");
        assert_eq!((cmp.left_rows, cmp.left_ok, cmp.left_refused, cmp.left_errors), (8, 8, 0, 0));

        let p07_cli = parse_args(&[
            "check".into(),
            "--corpus".into(),
            corpus_path.to_string_lossy().into_owned(),
            "--baseline".into(),
            baseline_path.to_string_lossy().into_owned(),
            "--waves".into(),
            "32,64".into(),
            "--profile".into(),
            "07".into(),
            "--float-contract".into(),
            "nv-observation".into(),
            "--robust-ssbo-loads".into(),
            "on".into(),
            "--jobs".into(),
            "4".into(),
            "--digest-out".into(),
            p07_path.to_string_lossy().into_owned(),
        ])
        .expect("parse p07");
        assert_eq!(execute(&p07_cli).expect("execute p07"), ExitCode::SUCCESS);
        let p07_table = vesuvite_corpus_gate::digest::read_tsv(&p07_path).expect("read p07");
        assert_eq!(p07_table.len(), 8);

        let dir_fail_cli = parse_args(&[
            "check".into(),
            "--corpus".into(),
            corpus_path.to_string_lossy().into_owned(),
            "--baseline".into(),
            baseline_path.to_string_lossy().into_owned(),
            "--waves".into(),
            "32".into(),
            "--digest-out".into(),
            dir.to_string_lossy().into_owned(),
        ])
        .expect("parse dir fail");
        assert!(execute(&dir_fail_cli).is_err(), "directory --digest-out must fail closed");

        let empty_corpus_path = dir.join("empty.bin");
        std::fs::write(&empty_corpus_path, b"VICPSHD1").expect("write empty corpus");
        let empty_out_path = dir.join("empty.tsv");
        let empty_cli = parse_args(&[
            "check".into(),
            "--corpus".into(),
            empty_corpus_path.to_string_lossy().into_owned(),
            "--baseline".into(),
            baseline_path.to_string_lossy().into_owned(),
            "--waves".into(),
            "32,64".into(),
            "--digest-out".into(),
            empty_out_path.to_string_lossy().into_owned(),
        ])
        .expect("parse empty");
        let err = execute(&empty_cli).expect_err("empty corpus must fail closed");
        assert!(err.contains("empty corpus coverage"), "{err}");
        assert!(!empty_out_path.exists(), "empty coverage must not create digest file");

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn top_slow_flag_parses_across_check_modes_and_rejects_invalid_uses() {
        assert_eq!(parse_args(&args("check")).expect("default").top_slow, None);
        assert_eq!(parse_args(&args("check --top-slow 15")).expect("check").top_slow, Some(15));
        assert_eq!(parse_args(&args("check --helper-census --top-slow 0")).expect("census 0").top_slow, Some(0));
        assert_eq!(
            parse_args(&args("check --parity --replacement-dir /tmp/r --top-slow 20"))
                .expect("parity")
                .top_slow,
            Some(20)
        );
        for bad in [
            "check --top-slow",
            "check --top-slow abc",
            "generate --top-slow 10 --out /tmp/o.manifest",
            "check --only-refusal wave --top-slow 10",
        ] {
            assert!(parse_args(&args(bad)).is_err(), "expected Err for {bad:?}");
        }
    }

    #[test]
    fn decompile_bench_json_and_pass_profile_cli_matrix() {
        let plain = parse_args(&args("check --decompile-bench-json /tmp/bench.json")).expect("check bench");
        assert_eq!(plain.decompile_bench_json, Some(PathBuf::from("/tmp/bench.json")));
        assert!(!plain.pass_profile);

        let prof_only = parse_args(&args("check --pass-profile --profile 07")).expect("check pass_profile + profile");
        assert!(prof_only.pass_profile && prof_only.decompile_bench_json.is_none());
        assert!(prof_only.saw_profile && prof_only.profile == CliProfile::P07);

        let both = parse_args(&args("check --decompile-bench-json /tmp/b.json --pass-profile --profile 0f --waves 32"))
            .expect("check both + profile");
        assert_eq!(both.decompile_bench_json, Some(PathBuf::from("/tmp/b.json")));
        assert!(both.pass_profile && both.profile == CliProfile::P0f);

        let parity = parse_args(&args(
            "check --parity --replacement-dir /tmp/r --decompile-bench-json /tmp/p.json --pass-profile",
        ))
        .expect("parity bench");
        assert_eq!(parity.decompile_bench_json, Some(PathBuf::from("/tmp/p.json")));
        assert!(parity.pass_profile);

        let capture = parse_args(&args(
            "check --capture-parity /tmp/cap --replacement-dir /tmp/r --parity-baseline /tmp/b --decompile-bench-json /tmp/c.json --pass-profile",
        ))
        .expect("capture bench");
        assert_eq!(capture.decompile_bench_json, Some(PathBuf::from("/tmp/c.json")));
        assert!(capture.pass_profile);

        assert!(
            parse_args(&["check".into(), "--decompile-bench-json".into(), "".into()]).is_err(),
            "empty --decompile-bench-json path must be rejected"
        );

        for bad in [
            "check --decompile-bench-json",
            "check --decompile-bench-json -",
            "generate --decompile-bench-json /tmp/b.json --out /tmp/o.manifest",
            "generate --pass-profile --out /tmp/o.manifest",
            "check --only-refusal wave --decompile-bench-json /tmp/b.json",
            "check --only-refusal wave --pass-profile",
            "check --helper-census --decompile-bench-json /tmp/b.json",
            "check --helper-census --pass-profile",
            "check --parity --replacement-dir /tmp/r --decompile-bench-json -",
        ] {
            assert!(parse_args(&args(bad)).is_err(), "expected Err for {bad:?}");
        }
    }

    #[test]
    fn execute_check_writes_decompile_bench_json_with_and_without_pass_profile() {
        let dir = std::env::temp_dir().join(format!("vesuvite-cg-main-bench-{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clean dir");
        }
        std::fs::create_dir_all(&dir).expect("mkdir");

        let blobs: Vec<Vec<u8>> = vec![
            synthetic_cs_container(0x5000_0000_0000_0099, true, &[0xbf81_0000], 1),
            synthetic_cs_container_wg64_post(0x5000_0000_0000_0132, 2),
            synthetic_cs_container(0x5000_0000_0000_01cb, true, &[0xbf81_0000], 3),
            synthetic_cs_container_wg64_post(0x5000_0000_0000_0264, 4),
        ];
        let corpus_path = dir.join("corpus.bin");
        std::fs::write(&corpus_path, build_corpus_file(&blobs)).expect("write corpus");

        let baseline_path = dir.join("base.manifest");
        let gen_cli = parse_args(&[
            "generate".into(),
            "--corpus".into(),
            corpus_path.to_string_lossy().into_owned(),
            "--out".into(),
            baseline_path.to_string_lossy().into_owned(),
            "--profile".into(),
            "07".into(),
            "--waves".into(),
            "32,64".into(),
            "--jobs".into(),
            "2".into(),
        ])
        .expect("parse generate");
        assert_eq!(execute(&gen_cli).expect("generate"), ExitCode::SUCCESS);

        let no_prof_path = dir.join("bench-no-prof.json");
        let no_prof_cli = parse_args(&[
            "check".into(),
            "--corpus".into(),
            corpus_path.to_string_lossy().into_owned(),
            "--baseline".into(),
            baseline_path.to_string_lossy().into_owned(),
            "--profile".into(),
            "07".into(),
            "--waves".into(),
            "32,64".into(),
            "--jobs".into(),
            "2".into(),
            "--decompile-bench-json".into(),
            no_prof_path.to_string_lossy().into_owned(),
        ])
        .expect("parse no-prof");
        assert_eq!(execute(&no_prof_cli).expect("execute no-prof"), ExitCode::SUCCESS);
        let no_prof_text = std::fs::read_to_string(&no_prof_path).expect("read no-prof");
        let no_prof: run::DecompileBenchReport = serde_json::from_str(&no_prof_text).expect("parse no-prof json");
        assert_eq!(no_prof.schema, run::DECOMPILE_BENCH_SCHEMA_VERSION);
        assert_eq!(no_prof.mode, "check");
        assert!(!no_prof.pass_profile);
        assert_eq!(no_prof.waves, vec![32, 64]);
        assert_eq!((no_prof.overall.total, no_prof.overall.translated, no_prof.overall.refused), (8, 8, 0));
        assert!(no_prof.overall.gate_passed);
        assert_eq!((no_prof.overall.invalid, no_prof.overall.faulted), (0, 0));
        assert!(no_prof.latency.is_some());
        assert!(no_prof.per_pass_cpu_ms.is_empty());
        assert!(!no_prof.top_10_slowest.is_empty());
        assert!(no_prof.top_10_slowest[0].top_pass.is_none());
        assert!(no_prof.top_10_slowest[0].top_pass_ms.is_none());

        let with_prof_path = dir.join("bench-with-prof.json");
        let with_prof_cli = parse_args(&[
            "check".into(),
            "--corpus".into(),
            corpus_path.to_string_lossy().into_owned(),
            "--baseline".into(),
            baseline_path.to_string_lossy().into_owned(),
            "--profile".into(),
            "07".into(),
            "--waves".into(),
            "32,64".into(),
            "--jobs".into(),
            "2".into(),
            "--decompile-bench-json".into(),
            with_prof_path.to_string_lossy().into_owned(),
            "--pass-profile".into(),
        ])
        .expect("parse with-prof");
        assert_eq!(execute(&with_prof_cli).expect("execute with-prof"), ExitCode::SUCCESS);
        let with_prof_text = std::fs::read_to_string(&with_prof_path).expect("read with-prof");
        let with_prof: run::DecompileBenchReport = serde_json::from_str(&with_prof_text).expect("parse with-prof json");
        assert_eq!(with_prof.schema, run::DECOMPILE_BENCH_SCHEMA_VERSION);
        assert_eq!(with_prof.mode, "check");
        assert!(with_prof.pass_profile);
        assert!(with_prof.overall.gate_passed);
        assert_eq!((with_prof.overall.invalid, with_prof.overall.faulted), (0, 0));
        assert!(with_prof.per_pass_cpu_ms.iter().any(|p| p.pass.starts_with("post::")));
        assert!(with_prof.per_pass_cpu_ms.iter().any(|p| p.pass == "wave::lower"));
        assert!(with_prof.per_pass_cpu_ms.iter().any(|p| p.pass == "phase::decode"));
        assert!(with_prof.per_pass_cpu_ms.iter().any(|p| p.pass == "phase::emit"));
        assert!(!with_prof.top_10_slowest.is_empty());
        assert!(with_prof.top_10_slowest[0].top_pass.is_some());
        assert!(with_prof.top_10_slowest[0].top_pass_ms.is_some());

        let leftover_tmps: Vec<String> = std::fs::read_dir(&dir)
            .expect("readdir")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".tmp."))
            .collect();
        assert!(leftover_tmps.is_empty(), "leftover temp files: {leftover_tmps:?}");

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn execute_check_failing_gate_writes_decompile_bench_json_with_gate_passed_false() {
        let dir = std::env::temp_dir().join(format!("vesuvite-cg-main-bench-fail-{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clean dir");
        }
        std::fs::create_dir_all(&dir).expect("mkdir");

        let b1 = synthetic_cs_container(0x5100_0000_0000_0001, true, &[0xbf81_0000], 1);
        let b2 = synthetic_cs_container(0x5100_0000_0000_0002, true, &[0xbf81_0000], 2);
        let full_corpus = dir.join("full.bin");
        let shrunk_corpus = dir.join("shrunk.bin");
        std::fs::write(&full_corpus, build_corpus_file(&[b1.clone(), b2])).expect("write full");
        std::fs::write(&shrunk_corpus, build_corpus_file(&[b1])).expect("write shrunk");

        let baseline_path = dir.join("base.manifest");
        let gen_cli = parse_args(&[
            "generate".into(),
            "--corpus".into(),
            full_corpus.to_string_lossy().into_owned(),
            "--out".into(),
            baseline_path.to_string_lossy().into_owned(),
            "--waves".into(),
            "32,64".into(),
            "--jobs".into(),
            "2".into(),
        ])
        .expect("parse generate");
        assert_eq!(execute(&gen_cli).expect("generate"), ExitCode::SUCCESS);

        let bench_path = dir.join("failed-bench.json");
        let fail_cli = parse_args(&[
            "check".into(),
            "--corpus".into(),
            shrunk_corpus.to_string_lossy().into_owned(),
            "--baseline".into(),
            baseline_path.to_string_lossy().into_owned(),
            "--waves".into(),
            "32,64".into(),
            "--jobs".into(),
            "2".into(),
            "--decompile-bench-json".into(),
            bench_path.to_string_lossy().into_owned(),
        ])
        .expect("parse fail check");
        assert_eq!(execute(&fail_cli).expect("execute fail check"), ExitCode::from(1));

        let report: run::DecompileBenchReport =
            serde_json::from_str(&std::fs::read_to_string(&bench_path).expect("read bench")).expect("parse bench");
        assert_eq!(report.mode, "check");
        assert_eq!((report.overall.total, report.overall.translated, report.overall.invalid, report.overall.faulted), (2, 2, 0, 0));
        assert!(!report.overall.gate_passed, "failing baseline diff must record gate_passed=false");

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn execute_check_rejects_destination_collisions_before_clobbering_files() {
        let dir = std::env::temp_dir().join(format!("vesuvite-cg-main-check-collide-{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clean dir");
        }
        std::fs::create_dir_all(&dir).expect("mkdir");

        let blob = synthetic_cs_container(0x5200_0000_0000_0001, true, &[0xbf81_0000], 1);
        let corpus_path = dir.join("corpus.bin");
        let corpus_bytes = build_corpus_file(&[blob]);
        std::fs::write(&corpus_path, &corpus_bytes).expect("write corpus");

        let baseline_path = dir.join("base.manifest");
        let gen_cli = parse_args(&[
            "generate".into(),
            "--corpus".into(),
            corpus_path.to_string_lossy().into_owned(),
            "--out".into(),
            baseline_path.to_string_lossy().into_owned(),
            "--waves".into(),
            "32".into(),
            "--jobs".into(),
            "1".into(),
        ])
        .expect("parse generate");
        assert_eq!(execute(&gen_cli).expect("generate"), ExitCode::SUCCESS);
        let baseline_bytes = std::fs::read(&baseline_path).expect("read baseline");

        let allow_path = dir.join("allow.txt");
        let allow_bytes = b"# allow sentinel\n".to_vec();
        std::fs::write(&allow_path, &allow_bytes).expect("write allow");

        let bench_path = dir.join("bench.json");
        let digest_path = dir.join("digest.tsv");
        let dump_path = dir.join("dump.manifest");
        let nested_file = dir.join("nested_overlap");
        let nested_child = nested_file.join("child.tsv");

        let run_case = |extra: &[(&str, &Path)]| {
            let mut argv: Vec<String> = vec![
                "check".into(),
                "--corpus".into(),
                corpus_path.to_string_lossy().into_owned(),
                "--baseline".into(),
                baseline_path.to_string_lossy().into_owned(),
                "--allow".into(),
                allow_path.to_string_lossy().into_owned(),
                "--waves".into(),
                "32".into(),
                "--jobs".into(),
                "1".into(),
            ];
            for (flag, path) in extra {
                argv.push((*flag).into());
                argv.push(path.to_string_lossy().into_owned());
            }
            let cli = parse_args(&argv).expect("parse collision case");
            execute(&cli)
        };

        for (name, extra) in [
            ("bench == digest", vec![("--decompile-bench-json", bench_path.as_path()), ("--digest-out", bench_path.as_path())]),
            ("bench == dump", vec![("--decompile-bench-json", bench_path.as_path()), ("--dump", bench_path.as_path())]),
            ("digest == dump", vec![("--digest-out", digest_path.as_path()), ("--dump", digest_path.as_path())]),
            ("bench == corpus", vec![("--decompile-bench-json", corpus_path.as_path())]),
            ("bench == baseline", vec![("--decompile-bench-json", baseline_path.as_path())]),
            ("bench == allow", vec![("--decompile-bench-json", allow_path.as_path())]),
            ("file vs ancestor", vec![("--decompile-bench-json", nested_file.as_path()), ("--digest-out", nested_child.as_path())]),
        ] {
            assert!(run_case(&extra).is_err(), "expected collision error for {name}");
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let sym_base = dir.join("sym-base.json");
            symlink(&baseline_path, &sym_base).expect("symlink base");
            assert!(
                run_case(&[("--decompile-bench-json", sym_base.as_path())]).is_err(),
                "symlink alias to --baseline must be rejected"
            );

            let sym_digest = dir.join("sym-digest.json");
            symlink(&digest_path, &sym_digest).expect("symlink digest");
            assert!(
                run_case(&[("--decompile-bench-json", sym_digest.as_path()), ("--digest-out", digest_path.as_path())]).is_err(),
                "symlink alias between outputs must be rejected"
            );

            let hard_allow = dir.join("hard-allow.json");
            std::fs::hard_link(&allow_path, &hard_allow).expect("hardlink allow");
            assert!(
                run_case(&[("--decompile-bench-json", hard_allow.as_path())]).is_err(),
                "hardlink alias to --allow must be rejected"
            );
        }

        assert_eq!(std::fs::read(&corpus_path).expect("corpus intact"), corpus_bytes);
        assert_eq!(std::fs::read(&baseline_path).expect("baseline intact"), baseline_bytes);
        assert_eq!(std::fs::read(&allow_path).expect("allow intact"), allow_bytes);
        assert!(!bench_path.exists());
        assert!(!digest_path.exists());
        assert!(!dump_path.exists());
        assert!(!nested_file.exists());

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
