//! `check --barrier-order <file>`: the group barriers of every compute and mesh program against the accesses on their two sides.
use super::{BarrierScan, scan};
use crate::digest::write_atomic;
use crate::parity::{PartialSelection, format_hex64};
use crate::run::{self, RunOptions};
use vesuvite_shader::v2::source_map::{MappedModule, Part, Row};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;

const COLUMNS: &str = "title_be\twave\tshared\tgroup\tdevice\tcoherent\texcused\tfaults";

/// Faults written for one module.
const MAX_FAULTS: usize = 200;

const CONTROL_BARRIER: u16 = 224;

enum Seen {
    Scanned(BarrierScan),
    /// Not translated: nothing of it reaches a driver.
    Refused,
    Failed(String),
}

/// The barriers of `made` that owe the console's order: its own, and the fences that keep split halves of a wave in order.
fn check(made: &MappedModule) -> Result<BarrierScan, String> {
    let first_op = |r: &Row| r.values.first().and_then(|&v| made.map.of_value(v)).map_or("", |v| v.op.as_str());
    let row = |word: u32| made.map.at_word(word).filter(|r| r.part == Part::Value);
    let owes = |word: u32| {
        let op = row(word).map_or("", first_op);
        (op.contains("Io(") && op.contains("Barrier {")) || (op.contains("WorkgroupBarrier {") && op.contains("scope: Device"))
    };
    let named = made.map.rows.iter().filter(|r| r.opcode == CONTROL_BARRIER && owes(r.word)).count();
    let expected = made.map.guest.iter().any(|g| g.text.starts_with("s_barrier"));
    let kept = made.map.values.iter().any(|v| v.op.contains("Io(") && v.op.contains("Barrier {"));
    if expected && kept && named == 0 {
        return Err("no barrier of the module is known as the console's".into());
    }
    // The engine's own tables, declared constants, and scalar loads the console never waits for a write with.
    let unwritten = |word: u32| {
        row(word).is_some_and(|r| {
            let op = first_op(r);
            // A read of the title's stays `Mem`; what a host op loads is a table of ours.
            op.contains(" Host(") || op.contains("unsynced: true") || r.values.first().is_some_and(|v| made.constants.binary_search(v).is_ok())
        })
    };
    scan(&made.words, owes, unwritten)
}

fn look(container: &[u8], base: &vesuvite_shader::emit_spirv::SpirvOptions) -> (Seen, bool) {
    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| vesuvite_shader::v2_source_map(container, base).map(|made| check(&made))));
    match made {
        Ok(Ok(found)) => (found.map_or_else(Seen::Failed, Seen::Scanned), false),
        Ok(Err(_)) => (Seen::Refused, false),
        Err(panic) => (Seen::Failed(run::panic_text(panic)), true),
    }
}

/// Writes a line for every module with such a barrier; fails on any fault, or when a module could not be read.
pub fn execute(out: &Path, corpus: &[u8], opts: &RunOptions, selection: &PartialSelection) -> Result<ExitCode, String> {
    let parsed = run::parse_corpus_strict(corpus).map_err(|r| format!("corpus: {}", r.errors.join("; ")))?;
    let records = run::select_corpus_records(&parsed.records, selection)?;
    let grouped: Vec<_> = records.iter().filter(|r| matches!(r.stage, vesuvite_shader::HwStage::Cs | vesuvite_shader::HwStage::Ms)).collect();
    let _quiet = run::QuietPanicHook::install();
    let mut text = format!("{COLUMNS}\n");
    let (mut modules, mut refused, mut failed, mut with_barriers, mut coherent, mut excused) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut forms = [0usize; 3];
    let mut faults: BTreeMap<super::Fault, [usize; 2]> = BTreeMap::new();
    for &wave in &opts.waves {
        let base = opts.wave_options(wave)?;
        let (done, _) = run::run_isolated_pool(opts.jobs, grouped.len(), run::WORKER_STACK, |i| {
            let (seen, panicked) = look(grouped[i].bytes, &base);
            ((i, seen), panicked)
        });
        let mut done: Vec<_> = done.into_iter().collect();
        done.sort_unstable_by_key(|d| d.0);
        if done.len() != grouped.len() {
            return Err(format!("{} of {} programs of wave {wave} were never worked on", grouped.len() - done.len(), grouped.len()));
        }
        for (i, seen) in done {
            let title = format_hex64(grouped[i].id.title_be);
            let found = match seen {
                Seen::Scanned(found) => found,
                Seen::Refused => {
                    refused += 1;
                    continue;
                }
                Seen::Failed(why) => {
                    failed += 1;
                    println!("NOT READ {title} w{wave}: {why}");
                    continue;
                }
            };
            modules += 1;
            let counts = [found.shared, found.group, found.device];
            if counts == [0; 3] {
                continue;
            }
            with_barriers += 1;
            coherent += usize::from(found.coherent > 0);
            excused += found.excused;
            forms.iter_mut().zip(counts).for_each(|(all, n)| *all += n);
            for fault in [super::Fault::Unordered, super::Fault::Unseen, super::Fault::TakenApart] {
                let n = found.faults.iter().filter(|f| f.fault == fault).count();
                if n > 0 {
                    let all = faults.entry(fault).or_default();
                    all[0] += 1;
                    all[1] += n;
                }
            }
            let named: Vec<_> = found.faults.iter().take(MAX_FAULTS).map(|f| format!("{:?}@{}:{}>{}", f.fault, f.barrier, f.before, f.after)).collect();
            writeln!(text, "{title}\t{wave}\t{}\t{}\t{}\t{}\t{}\t{}", counts[0], counts[1], counts[2], found.coherent, found.excused, named.join(" ")).expect("string write");
        }
    }
    write_atomic(out, text.as_bytes())?;
    println!(
        "barrier order: {} compute and mesh programs, {modules} modules read, {refused} refused by the compiler, {failed} not read; {with_barriers} modules with barriers that owe an order: {} for shared memory alone, {} for the group, {} for the card; {coherent} modules with coherent views, {excused} loads of tables, constants or without a wait left out",
        grouped.len(),
        forms[0],
        forms[1],
        forms[2]
    );
    for (fault, [modules, pairs]) in &faults {
        println!("  {fault:?}: {pairs} pairs in {modules} modules");
    }
    Ok(if failed == 0 && faults.is_empty() { ExitCode::SUCCESS } else { ExitCode::from(1) })
}
