//! Translation speed bench: per-shader minimum thread CPU time plus BLAKE3 of the SPIR-V words and of the reflected ABI.
//!
//! `cargo run --release --example translate_bench -- <corpus> <out.tsv> <profile> <float-contract> <robust on|off> <width> <jobs> <iters> [targets-file]`
//!
//! Thread CPU time comes from `/proc/thread-self/schedstat`, so rows stay comparable on a loaded host. Two TSVs of the
//! same corpus prove byte identity by comparing every column but `cpu_us`.
use vesuvite_corpus_gate::digest::hash_spirv_words;
use vesuvite_corpus_gate::parity::{CliProfile, ParityBaselineConfig, ProfileOverrides, ShaderId, format_hex64};
use vesuvite_corpus_gate::run::{parse_corpus, parse_float_contract, parse_robust_ssbo_loads, selected_options};
use vesuvite_shader::emit_spirv::SpirvOptions;
use vesuvite_shader::{CompilerProvenance, Validation, translate_selected_with};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;

const WORKER_STACK: usize = 256 << 20;

fn thread_cpu_us() -> u64 {
    let text = std::fs::read_to_string("/proc/thread-self/schedstat").expect("schedstat");
    text.split(' ').next().and_then(|ns| ns.parse::<u64>().ok()).expect("schedstat run time") / 1000
}

fn options(profile: &str, contract: &str, robust: &str, width: u32) -> Result<SpirvOptions, String> {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/baselines/parity-v1.json")).map_err(|e| e.to_string())?;
    let config: ParityBaselineConfig = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let feature = config.profile_for_wave(width).ok_or("no parity profile for this width")?;
    let base = ProfileOverrides::from_cli(CliProfile::parse("profile", profile)?, false).apply(feature.spirv_options());
    let float_contract = parse_float_contract("float-contract", contract)?;
    let robust_ssbo_loads = parse_robust_ssbo_loads("robust", robust)?;
    selected_options(SpirvOptions { float_contract, robust_ssbo_loads, ..base }, CompilerProvenance::V2, width)
}

fn measure(id: ShaderId, container: &[u8], opts: &SpirvOptions, iters: usize) -> (ShaderId, u64, String) {
    let mut best = u64::MAX;
    let mut row = String::new();
    for _ in 0..iters {
        let before = thread_cpu_us();
        let result = translate_selected_with(container, opts, Validation::Skip);
        best = best.min(thread_cpu_us() - before);
        let now = match result {
            Ok(s) => {
                let abi = format!("{:?}{:?}", s.loop_caps, vesuvite_shader::emit_spirv::SpirvShader { spirv: Vec::new(), ..s.translated.shader.clone() });
                format!("OK\t{}\t{}", hash_spirv_words(&s.translated.shader.spirv), blake3::hash(abi.as_bytes()).to_hex())
            }
            Err(e) => format!("ERR\t{}\t-", blake3::hash(format!("{e:?}").as_bytes()).to_hex()),
        };
        assert!(row.is_empty() || row == now, "nondeterministic translation of {}", format_hex64(id.title_be));
        row = now;
    }
    (id, best, row)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [corpus, out, profile, contract, robust, width, jobs, iters, rest @ ..] = &args[..] else {
        return Err("see the module comment for usage".to_string());
    };
    let number = |s: &String| s.parse::<usize>().map_err(|e| format!("{s}: {e}"));
    let (width, jobs, iters) = (number(width)? as u32, number(jobs)?, number(iters)?);
    let opts = options(profile, contract, robust, width)?;
    let data = std::fs::read(corpus).map_err(|e| format!("{corpus}: {e}"))?;
    let parsed = parse_corpus(&data, None)?;
    let targets: Option<BTreeSet<String>> = match rest {
        [] => None,
        [file, ..] => Some(std::fs::read_to_string(file).map_err(|e| e.to_string())?.split_whitespace().map(str::to_string).collect()),
    };
    let mut work = Vec::new();
    for (_, container) in &parsed.shaders {
        let id = ShaderId::from_container_bytes(container)?;
        if targets.as_ref().is_none_or(|t| t.contains(&format_hex64(id.title_be))) {
            work.push((id, *container));
        }
    }
    if let Some(t) = &targets
        && t.len() != work.len()
    {
        return Err(format!("{} of {} targets found", work.len(), t.len()));
    }
    let started = std::time::Instant::now();
    let (next, rows) = (AtomicUsize::new(0), Mutex::new(Vec::with_capacity(work.len())));
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            std::thread::Builder::new()
                .stack_size(WORKER_STACK)
                .spawn_scoped(scope, || {
                    while let Some(&(id, container)) = work.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let row = measure(id, container, &opts, iters);
                        rows.lock().expect("rows").push(row);
                    }
                })
                .expect("spawn worker");
        }
    });
    let wall = started.elapsed();
    let mut rows = rows.into_inner().expect("rows");
    rows.sort_by_key(|r| r.0);
    let mut text = String::from("title_be\tcpu_us\tstatus\tspirv\tabi\n");
    for (id, us, row) in &rows {
        writeln!(text, "{}\t{us}\t{row}", format_hex64(id.title_be)).expect("string write");
    }
    std::fs::write(out, text).map_err(|e| format!("{out}: {e}"))?;
    let mut times: Vec<u64> = rows.iter().map(|r| r.1).collect();
    times.sort_unstable();
    let at = |q: usize| times.get((times.len() * q / 100).min(times.len().saturating_sub(1))).copied().unwrap_or(0) as f64 / 1e3;
    println!(
        "shaders={} (duplicates={} unparsable={}) ok={} wall={:.1}s cpu={:.1}s p50={:.1}ms p95={:.1}ms p99={:.1}ms max={:.1}ms",
        rows.len(),
        parsed.duplicates,
        parsed.unparsable,
        rows.iter().filter(|r| r.2.starts_with("OK")).count(),
        wall.as_secs_f64(),
        times.iter().sum::<u64>() as f64 / 1e6,
        at(50),
        at(95),
        at(99),
        at(100),
    );
    Ok(())
}
