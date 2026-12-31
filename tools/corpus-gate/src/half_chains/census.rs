//! `check --half-chains <file>`: the half chains of every variant of every program, one line a program and kind, and how much was looked at.
use super::{HalfScan, Through, scan};
use crate::digest::write_atomic;
use crate::full_digest::Variant;
use crate::parity::{PartialSelection, format_hex64};
use crate::run::{self, RunOptions};
use vesuvite_shader::emit_spirv::quad_mask_ps_under;
use vesuvite_shader::{Validation, translate_selected_with};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;

const COLUMNS: &str = "title_be\twave\tvariant\tthrough\tchains\trounded>widened";

/// Pairs of result ids written for one module and kind.
const MAX_PAIRS: usize = 1000;

enum Seen {
    Scanned(HalfScan),
    /// Not translated: nothing of it reaches a driver.
    Refused,
    Failed(String),
}

fn look(container: &[u8], variant: Variant, base: &vesuvite_shader::emit_spirv::SpirvOptions) -> (Seen, bool) {
    let words = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match variant.options(base) {
        Some(options) => translate_selected_with(container, &options, Validation::Skip).map(|s| s.translated.shader.spirv).map_err(|_| ()),
        None => quad_mask_ps_under(container, base.interface).map(|s| s.spirv).map_err(|_| ()),
    }));
    match words {
        Ok(Ok(words)) => (scan(&words).map_or_else(Seen::Failed, Seen::Scanned), false),
        Ok(Err(())) => (Seen::Refused, false),
        Err(panic) => (Seen::Failed(run::panic_text(panic)), true),
    }
}

/// Writes every chain to `out`; fails when a driver may follow one, or when a module could not be read.
pub fn execute(out: &Path, corpus: &[u8], opts: &RunOptions, selection: &PartialSelection) -> Result<ExitCode, String> {
    let parsed = run::parse_corpus_strict(corpus).map_err(|r| format!("corpus: {}", r.errors.join("; ")))?;
    let records = run::select_corpus_records(&parsed.records, selection)?;
    let _quiet = run::QuietPanicHook::install();
    let mut text = format!("{COLUMNS}\n");
    let (mut modules, mut refused, mut failed) = (0usize, 0usize, 0usize);
    let (mut with_roundings, mut with_both, mut guards) = (0usize, 0usize, 0usize);
    let mut open: BTreeMap<Through, [usize; 2]> = BTreeMap::new();
    for &wave in &opts.waves {
        let base = opts.wave_options(wave)?;
        let work: Vec<_> = records.iter().flat_map(|r| Variant::of_stage(r.stage).iter().map(move |&v| (r, v))).collect();
        let (done, _) = run::run_isolated_pool(opts.jobs, work.len(), run::WORKER_STACK, |i| {
            let (seen, panicked) = look(work[i].0.bytes, work[i].1, &base);
            ((i, seen), panicked)
        });
        let mut done: Vec<_> = done.into_iter().collect();
        done.sort_unstable_by_key(|d| d.0);
        if done.len() != work.len() {
            return Err(format!("{} of {} variants of wave {wave} were never worked on", work.len() - done.len(), work.len()));
        }
        for (i, seen) in done {
            let title = format_hex64(work[i].0.id.title_be);
            let label = work[i].1.label();
            let found = match seen {
                Seen::Scanned(found) => found,
                Seen::Refused => {
                    refused += 1;
                    continue;
                }
                Seen::Failed(why) => {
                    failed += 1;
                    println!("NOT READ {title} w{wave} {label}: {why}");
                    continue;
                }
            };
            modules += 1;
            with_roundings += usize::from(found.roundings > 0);
            with_both += usize::from(found.roundings > 0 && found.widenings > 0);
            guards += found.guards;
            for through in Through::ALL {
                let of: Vec<_> = found.chains.iter().filter(|c| c.through == through).collect();
                if !of.is_empty() {
                    let n = open.entry(through).or_default();
                    n[0] += 1;
                    n[1] += of.len();
                    let pairs: Vec<_> = of.iter().take(MAX_PAIRS).map(|c| format!("{}>{}", c.rounded, c.widened)).collect();
                    writeln!(text, "{title}\t{wave}\t{label}\t{}\t{}\t{}", through.label(), of.len(), pairs.join(" ")).expect("string write");
                }
            }
        }
    }
    write_atomic(out, text.as_bytes())?;
    println!(
        "half chains: {} programs, {modules} modules read, {refused} refused by the compiler, {failed} not read; {with_roundings} modules round to halves, {with_both} also widen halves on the card, {guards} guards",
        records.len()
    );
    for through in Through::ALL {
        let [modules, chains] = open.get(&through).copied().unwrap_or_default();
        println!("  through {:<7} {chains:>6} chains in {modules:>5} modules", through.label());
    }
    Ok(if failed == 0 && open.keys().all(|&k| k == Through::Memory) { ExitCode::SUCCESS } else { ExitCode::from(1) })
}
