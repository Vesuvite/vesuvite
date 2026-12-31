//! Runs every program of the corpus over made-up worlds: which ones the evaluator follows to their end, and why not.
use super::eval::{Steps, run};
use super::made_up::MadeUp;
use super::module::parse;
use crate::digest::write_atomic;
use crate::parity::{PartialSelection, format_hex64, parse_hex64_strict, stage_name};
use crate::run::{self, CorpusRecord, RunOptions};
use vesuvite_shader::{HwStage, Validation, translate_selected_with};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const DEFAULT_RUNS: u32 = 16;
/// Past this a loop is one the made-up data does not end.
const LIMIT: Steps = Steps(2_000_000);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Every run came to its end.
    Followed,
    /// Some runs did.
    Partly { ended: u32, why: String },
    NotFollowed(String),
    /// The compiler refuses the program.
    Untranslated(String),
}

#[derive(Clone, Debug)]
pub struct Row {
    pub title_be: u64,
    pub stage: HwStage,
    pub wave: u32,
    pub verdict: Verdict,
    /// The id the last stop was about.
    pub id: u32,
    /// Instructions of all runs.
    pub steps: u64,
    /// Instructions that reach the outside, and how many of them ran at least once.
    pub accesses: usize,
    pub ran: usize,
    pub micros: u64,
}

/// What a panic of the evaluator itself is reported as; it is a fault of the tool.
const PANIC: &str = "THE EVALUATOR PANICKED: ";

fn evaluate(words: &[u32], runs: u32) -> (Verdict, u32, u64, usize, usize) {
    let module = match parse(words) {
        Ok(module) => module,
        Err(e) => return (Verdict::NotFollowed(e.what), e.id, 0, 0, 0),
    };
    let accesses = module.accesses().count();
    let (mut ran, mut steps, mut ended, mut why, mut id) = (BTreeSet::new(), 0, 0, None, 0);
    for seed in 0..runs {
        let mut world = MadeUp::new(u64::from(seed));
        let input = world.input(&module);
        match run(&module, &mut world, &input, LIMIT) {
            Ok(outcome) => (ended, steps) = (ended + 1, steps + outcome.steps),
            Err(e) => (why, id) = (Some(e.what), e.id),
        }
        ran.append(&mut world.ran);
    }
    let verdict = match why {
        None => Verdict::Followed,
        Some(why) if ended > 0 => Verdict::Partly { ended, why },
        Some(why) => Verdict::NotFollowed(why),
    };
    (verdict, id, steps, accesses, ran.len())
}

/// One row per program and wave.
pub fn sweep(records: &[CorpusRecord<'_>], opts: &RunOptions, runs: u32) -> Result<Vec<Row>, String> {
    let _quiet = run::QuietPanicHook::install();
    let mut rows = Vec::new();
    for &wave in &opts.waves {
        let options = opts.wave_options(wave)?;
        let (done, _) = run::run_isolated_pool(opts.jobs, records.len(), run::WORKER_STACK, |index| {
            let record = &records[index];
            let row = |(verdict, id, steps, accesses, ran), micros| Row {
                title_be: record.id.title_be,
                stage: record.stage,
                wave,
                verdict,
                id,
                steps,
                accesses,
                ran,
                micros,
            };
            let made = catch_unwind(AssertUnwindSafe(|| {
                let selected = match translate_selected_with(record.bytes, &options, Validation::Skip) {
                    Ok(selected) => selected,
                    Err(e) => return row((Verdict::Untranslated(e.to_string()), 0, 0, 0, 0), 0),
                };
                let started = Instant::now();
                let result = evaluate(&selected.translated.shader.spirv, runs);
                row(result, started.elapsed().as_micros() as u64)
            }));
            match made {
                Ok(row) => (row, false),
                Err(panic) => (row((Verdict::NotFollowed(format!("{PANIC}{}", run::panic_text(panic))), 0, 0, 0, 0), 0), true),
            }
        });
        if done.len() != records.len() {
            return Err(format!("{} of {} programs were worked on", done.len(), records.len()));
        }
        rows.extend(done);
    }
    rows.sort_by_key(|r| (r.title_be, r.wave));
    Ok(rows)
}

#[derive(Deserialize)]
struct Pipeline {
    drawn: bool,
    s: Vec<(String, String)>,
}

/// The programs of the drawn pipelines of a file with one JSON object a line.
pub fn drawn_programs(text: &str) -> Result<BTreeSet<u64>, String> {
    let mut drawn = BTreeSet::new();
    for (index, line) in text.lines().enumerate() {
        let pipeline: Pipeline = serde_json::from_str(line).map_err(|e| format!("line {}: {e}", index + 1))?;
        if pipeline.drawn {
            for (_, program) in &pipeline.s {
                drawn.insert(parse_hex64_strict(program).map_err(|e| format!("line {}: {e}", index + 1))?);
            }
        }
    }
    Ok(drawn)
}

fn verdict_columns(verdict: &Verdict) -> (&'static str, String) {
    match verdict {
        Verdict::Followed => ("followed", String::new()),
        Verdict::Partly { ended, why } => ("partly", format!("{ended} runs ended, others: {why}")),
        Verdict::NotFollowed(why) => ("not followed", why.clone()),
        Verdict::Untranslated(why) => ("untranslated", why.clone()),
    }
}

fn render(rows: &[Row], drawn: &BTreeSet<u64>) -> String {
    let mut out = "title_be\twave\tstage\tdrawn\tverdict\twhy\tid\tsteps\taccesses\tran\tmicros\n".to_string();
    for r in rows {
        let (verdict, why) = verdict_columns(&r.verdict);
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{verdict}\t{}\t{}\t{}\t{}\t{}\t{}",
            format_hex64(r.title_be),
            r.wave,
            stage_name(r.stage),
            drawn.contains(&r.title_be),
            why.replace(['\t', '\n'], " "),
            r.id,
            r.steps,
            r.accesses,
            r.ran,
            r.micros
        )
        .expect("string write");
    }
    out
}

/// Counts by stage and verdict, then the reasons by count; each with the drawn programs beside all.
fn summary(rows: &[Row], drawn: &BTreeSet<u64>) -> String {
    let mut verdicts: BTreeMap<(&str, &str), [usize; 2]> = BTreeMap::new();
    let mut reasons: BTreeMap<String, [usize; 2]> = BTreeMap::new();
    for r in rows {
        let is_drawn = usize::from(drawn.contains(&r.title_be));
        let (verdict, _) = verdict_columns(&r.verdict);
        let count = |at: &mut [usize; 2]| *at = [at[0] + 1, at[1] + is_drawn];
        count(verdicts.entry((stage_name(r.stage), verdict)).or_default());
        match &r.verdict {
            Verdict::Followed => {}
            Verdict::Partly { why, .. } | Verdict::NotFollowed(why) | Verdict::Untranslated(why) => {
                count(reasons.entry(format!("{verdict}: {why}")).or_default());
            }
        }
    }
    let mut out = String::from("stage and verdict: all, drawn\n");
    for ((stage, verdict), [all, drawn]) in verdicts {
        writeln!(out, "  {stage:<3} {verdict:<13} {all:>6} {drawn:>6}").expect("string write");
    }
    let mut reasons: Vec<_> = reasons.into_iter().collect();
    reasons.sort_by_key(|(why, [all, drawn])| (std::cmp::Reverse((*drawn, *all)), why.clone()));
    for (why, [all, drawn]) in reasons {
        writeln!(out, "  {all:>6} {drawn:>6} {why}").expect("string write");
    }
    let mut times: Vec<u64> = rows.iter().map(|r| r.micros).collect();
    times.sort_unstable();
    let at = |q: usize| times.get(times.len() * q / 100).or(times.last()).copied().unwrap_or(0) as f64 / 1e3;
    let (accesses, ran) = rows.iter().fold((0, 0), |(a, r), row| (a + row.accesses, r + row.ran));
    writeln!(
        out,
        "time a program: median {:.1} ms, 95% {:.1} ms, longest {:.1} ms; accesses that ran at least once: {ran} of {accesses}",
        at(50),
        at(95),
        at(100)
    )
    .expect("string write");
    out
}

/// The options of `check --evaluate`.
#[derive(Clone, Debug, Default)]
pub struct Args {
    out: Option<PathBuf>,
    pipelines: Option<PathBuf>,
    runs: Option<u32>,
}

impl Args {
    /// Takes `flag`, one of `--evaluate`, `--pipelines` and `--runs`.
    pub fn set(&mut self, flag: &str, value: String) -> Result<(), String> {
        match flag {
            "--runs" => self.runs = Some(value.parse().ok().filter(|&n| n > 0).ok_or_else(|| format!("{flag} needs a count, got {value:?}"))?),
            _ if value.is_empty() || value == "-" => return Err(format!("{flag} needs a file path")),
            "--pipelines" => self.pipelines = Some(value.into()),
            _ => self.out = Some(value.into()),
        }
        Ok(())
    }

    pub fn wanted(&self) -> bool {
        self.out.is_some() || self.pipelines.is_some() || self.runs.is_some()
    }

    pub fn execute(&self, corpus: &[u8], opts: &RunOptions, selection: &PartialSelection) -> Result<ExitCode, String> {
        let (Some(out), Some(pipelines)) = (&self.out, &self.pipelines) else {
            return Err("--evaluate <out.tsv> and --pipelines <pipelines.jsonl> go together".to_string());
        };
        let drawn = read(pipelines).and_then(|text| drawn_programs(&text).map_err(|e| format!("{}: {e}", pipelines.display())))?;
        let parsed = run::parse_corpus_strict(corpus).map_err(|r| format!("corpus: {}", r.errors.join("; ")))?;
        let records = run::select_corpus_records(&parsed.records, selection)?;
        let known: BTreeSet<u64> = parsed.records.iter().map(|r| r.id.title_be).collect();
        let strangers = drawn.difference(&known).count();
        let started = Instant::now();
        let rows = sweep(&records, opts, self.runs.unwrap_or(DEFAULT_RUNS))?;
        write_atomic(out, render(&rows, &drawn).as_bytes())?;
        print!("{}", summary(&rows, &drawn));
        println!(
            "evaluated {} programs of {} in {:.1} s; {} drawn programs, {strangers} of them not in the corpus; wrote {}",
            records.len(),
            parsed.records.len(),
            started.elapsed().as_secs_f64(),
            drawn.len(),
            out.display()
        );
        let panicked = rows.iter().any(|r| matches!(&r.verdict, Verdict::NotFollowed(why) if why.starts_with(PANIC)));
        Ok(if panicked { ExitCode::from(1) } else { ExitCode::SUCCESS })
    }
}

fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))
}
