//! Digests of every variant the host asks for, the code apart from what the host reads beside it.
//!
//! `check --full-digest-out <file>` writes one row per program, host wave, float profile and variant;
//! `check --full-digest-against <file>` names every row that differs from such a file and exits 1.
//! The rows of `--digest-out` see the words of the plain variant alone.
use crate::digest::{DigestRow, NON_OK_DIGEST, hash_spirv_words, write_atomic};
use crate::parity::{PARITY_WAVES, PartialSelection, format_hex64, parse_hex64_strict};
use crate::run::{self, CorpusRecord, RunOptions};
use vesuvite_shader::emit_spirv::{SpirvOptions, quad_mask_ps_under};
use vesuvite_shader::{HwStage, SelectError, Validation, translate_selected_with};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

mod reflection;
#[cfg(test)]
mod tests;

pub const SCHEMA: &str = "vesuvite-full-digest/1";
const COLUMNS: &str = "title_be\twave\tprofile\tvariant\tstatus\tcode\treflection";

/// What the host asks of one program (`vesuvite-gpu` `spirv_cache_id`, `quad_mask_stage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Variant {
    Plain,
    QuadMask,
    DualSource,
    QuadMaskDualSource,
    /// The pixel stage generated for a first stage drawn with a quad mask and no pixel shader.
    QuadStage,
}

impl Variant {
    pub const ALL: [Self; 5] =
        [Self::Plain, Self::QuadMask, Self::DualSource, Self::QuadMaskDualSource, Self::QuadStage];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::QuadMask => "quad-mask",
            Self::DualSource => "dual-source",
            Self::QuadMaskDualSource => "quad-mask-dual-source",
            Self::QuadStage => "quad-stage",
        }
    }

    pub const fn of_stage(stage: HwStage) -> &'static [Self] {
        match stage {
            HwStage::Ps => &[Self::Plain, Self::QuadMask, Self::DualSource, Self::QuadMaskDualSource],
            HwStage::Vs | HwStage::Ms => &[Self::Plain, Self::QuadStage],
            HwStage::Cs | HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs => &[Self::Plain],
        }
    }

    /// The translation options of this variant; none for a generated stage.
    pub(crate) fn options(self, base: &SpirvOptions) -> Option<SpirvOptions> {
        let (quad_mask, dual_src_blend) = match self {
            Self::Plain => (false, false),
            Self::QuadMask => (true, false),
            Self::DualSource => (false, true),
            Self::QuadMaskDualSource => (true, true),
            Self::QuadStage => return None,
        };
        Some(SpirvOptions { quad_mask, dual_src_blend, ..*base })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Key {
    pub title_be: u64,
    pub wave: u32,
    pub profile: String,
    pub variant: Variant,
}

impl std::fmt::Display for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} w{} {} {}", format_hex64(self.title_be), self.wave, self.profile, self.variant.label())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Row {
    Made { code: String, reflection: String },
    /// `REFUSED:...` or `ERROR:...`, as [`DigestRow`] writes them.
    Failed(String),
}

pub type Rows = BTreeMap<Key, Row>;

fn digest_one(container: &[u8], key: &Key, base: &SpirvOptions) -> (Row, bool) {
    let made = catch_unwind(AssertUnwindSafe(|| match key.variant.options(base) {
        Some(options) => match translate_selected_with(container, &options, Validation::Skip) {
            Ok(selected) => match run::check_selected_options_provenance(&selected, &options) {
                Ok(()) => match run::driver_keeps_halves(&selected.translated.shader.spirv, &options) {
                    Ok(()) => Row::Made {
                        code: hash_spirv_words(&selected.translated.shader.spirv),
                        reflection: reflection::of_selected(&selected),
                    },
                    Err(e) => Row::Failed(DigestRow::error(key.title_be, key.wave, &format!("half-chain:{e}")).status),
                },
                Err(e) => Row::Failed(DigestRow::error(key.title_be, key.wave, &format!("provenance:{e}")).status),
            },
            Err(e) => Row::Failed(DigestRow::from_select_error(key.title_be, key.wave, &e).status),
        },
        None => match quad_mask_ps_under(container, base.interface) {
            Ok(shader) => Row::Made { code: hash_spirv_words(&shader.spirv), reflection: reflection::of_shader(&shader) },
            Err(error) => Row::Failed(DigestRow::from_select_error(key.title_be, key.wave, &SelectError { compiler: base.compiler, error }).status),
        },
    }));
    match made {
        Ok(row) => (row, false),
        Err(panic) => (Row::Failed(DigestRow::error(key.title_be, key.wave, &run::panic_text(panic)).status), true),
    }
}

/// Every row of `records` under `opts`; a variant whose worker died is an error row, never a missing one.
pub fn collect(records: &[CorpusRecord<'_>], opts: &RunOptions, profile: &str) -> Result<Rows, String> {
    let _quiet = run::QuietPanicHook::install();
    let mut rows = Rows::new();
    for &wave in &opts.waves {
        let base = opts.wave_options(wave)?;
        let work: Vec<(Key, &[u8])> = records
            .iter()
            .flat_map(|r| {
                Variant::of_stage(r.stage).iter().map(|&variant| {
                    (Key { title_be: r.id.title_be, wave, profile: profile.to_string(), variant }, r.bytes)
                })
            })
            .collect();
        let (done, _) = run::run_isolated_pool(opts.jobs, work.len(), run::WORKER_STACK, |index| {
            let (key, container) = &work[index];
            let (row, panicked) = digest_one(container, key, &base);
            ((index, row), panicked)
        });
        for (index, row) in done {
            rows.insert(work[index].0.clone(), row);
        }
        let missing = work.iter().filter(|(key, _)| !rows.contains_key(key)).count();
        if missing > 0 {
            return Err(format!("{missing} of {} variants of wave {wave} were never worked on", work.len()));
        }
    }
    Ok(rows)
}

pub fn render(rows: &Rows, notes: &[String]) -> String {
    let mut out = format!("# {SCHEMA}\n");
    for note in notes {
        writeln!(out, "# {note}").expect("string write");
    }
    writeln!(out, "{COLUMNS}").expect("string write");
    for (key, row) in rows {
        let (status, code, reflection) = match row {
            Row::Made { code, reflection } => ("OK", code.as_str(), reflection.as_str()),
            Row::Failed(status) => (status.as_str(), NON_OK_DIGEST, NON_OK_DIGEST),
        };
        let Key { title_be, wave, profile, variant } = key;
        writeln!(out, "{}\t{wave}\t{profile}\t{}\t{status}\t{code}\t{reflection}", format_hex64(*title_be), variant.label())
            .expect("string write");
    }
    out
}

fn parse_row(line: &str) -> Result<(Key, Row), String> {
    let cols: Vec<&str> = line.split('\t').collect();
    let [title, wave, profile, variant, status, code, reflection] = cols[..] else {
        return Err(format!("expected 7 columns, got {}", cols.len()));
    };
    let variant = Variant::ALL
        .into_iter()
        .find(|v| v.label() == variant)
        .ok_or_else(|| format!("unknown variant {variant:?}"))?;
    let wave = wave.parse::<u32>().ok().filter(|w| PARITY_WAVES.contains(w)).ok_or_else(|| format!("bad wave {wave:?}"))?;
    let digest = |s: &str| s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    let row = if status == "OK" && digest(code) && digest(reflection) {
        Row::Made { code: code.to_string(), reflection: reflection.to_string() }
    } else if (status.starts_with("REFUSED:") || status.starts_with("ERROR:")) && code == NON_OK_DIGEST && reflection == NON_OK_DIGEST {
        Row::Failed(status.to_string())
    } else {
        return Err(format!("status {status:?} does not go with digests {code:?} and {reflection:?}"));
    };
    Ok((Key { title_be: parse_hex64_strict(title)?, wave, profile: profile.to_string(), variant }, row))
}

/// The rows and the notes of a file [`render`] wrote; anything else in it is an error.
pub fn parse(text: &str) -> Result<(Rows, Vec<String>), String> {
    let mut lines = text.lines().enumerate();
    if lines.next().map(|(_, l)| l) != Some(format!("# {SCHEMA}").as_str()) {
        return Err(format!("not a {SCHEMA} file"));
    }
    let (mut notes, mut rows) = (Vec::new(), Rows::new());
    for (_, line) in lines.by_ref() {
        match line.strip_prefix("# ") {
            Some(note) => notes.push(note.to_string()),
            None if line == COLUMNS => break,
            None => return Err(format!("unexpected header line {line:?}")),
        }
    }
    for (index, line) in lines {
        let (key, row) = parse_row(line).map_err(|e| format!("line {}: {e}", index + 1))?;
        if rows.last_key_value().is_some_and(|(last, _)| *last >= key) {
            return Err(format!("line {}: {key} is doubled or out of order", index + 1));
        }
        rows.insert(key, row);
    }
    if rows.is_empty() {
        return Err("no rows".to_string());
    }
    Ok((rows, notes))
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Comparison {
    /// Rows both sides translated.
    pub compared: usize,
    /// Rows both sides fail in the same words.
    pub refused_alike: usize,
    /// Rows of the file whose program was not selected for this run.
    pub not_selected: usize,
    pub missing: usize,
    pub differing: Vec<(Key, String)>,
}

/// `before` against `now`; `selected` holds the programs of a partial run.
pub fn compare(before: &Rows, now: &Rows, selected: Option<&BTreeSet<u64>>) -> Comparison {
    let mut c = Comparison::default();
    let keys: BTreeSet<&Key> = before.keys().chain(now.keys()).collect();
    for key in keys {
        if !now.contains_key(key) && selected.is_some_and(|s| !s.contains(&key.title_be)) {
            c.not_selected += 1;
            continue;
        }
        let what = match (before.get(key), now.get(key)) {
            (Some(Row::Made { code: c0, reflection: r0 }), Some(Row::Made { code: c1, reflection: r1 })) => {
                c.compared += 1;
                match (c0 == c1, r0 == r1) {
                    (true, true) => continue,
                    (false, true) => "code".to_string(),
                    (true, false) => "reflection".to_string(),
                    (false, false) => "code and reflection".to_string(),
                }
            }
            (Some(Row::Failed(a)), Some(Row::Failed(b))) if a == b => {
                c.refused_alike += 1;
                continue;
            }
            (Some(a), Some(b)) => {
                let status = |row: &Row| match row {
                    Row::Made { .. } => "OK".to_string(),
                    Row::Failed(status) => status.clone(),
                };
                format!("status {} -> {}", status(a), status(b))
            }
            (Some(_), None) => {
                c.missing += 1;
                "only in the file".to_string()
            }
            (None, _) => {
                c.missing += 1;
                "only in this run".to_string()
            }
        };
        c.differing.push((key.clone(), what));
    }
    c
}

/// The two options of `check`.
#[derive(Clone, Debug, Default)]
pub struct Args {
    pub out: Option<PathBuf>,
    pub against: Option<PathBuf>,
}

impl Args {
    /// Takes `flag` if it is one of ours.
    pub fn set(&mut self, flag: &str, value: String) -> Result<(), String> {
        let slot = if flag == "--full-digest-out" { &mut self.out } else { &mut self.against };
        if value.is_empty() || value == "-" {
            return Err(format!("{flag} needs a file path"));
        }
        *slot = Some(value.into());
        Ok(())
    }

    pub fn wanted(&self) -> bool {
        self.out.is_some() || self.against.is_some()
    }

    /// Runs the sweep instead of the baseline gate; `profile` is the label of the float profile.
    pub fn execute(&self, corpus: &[u8], opts: &RunOptions, selection: &PartialSelection, profile: &str) -> Result<ExitCode, String> {
        let before = self.against.as_deref().map(read).transpose()?;
        if let (Some(out), Some(against)) = (&self.out, &self.against)
            && out.canonicalize().is_ok_and(|o| against.canonicalize().is_ok_and(|a| a == o))
        {
            return Err("--full-digest-out would overwrite the file of --full-digest-against".to_string());
        }
        let profile = profile_label(profile, opts);
        if let Some((rows, _)) = &before {
            same_scope(rows, &opts.waves, &profile)?;
        }
        let parsed = run::parse_corpus_strict(corpus).map_err(|r| format!("corpus: {}", r.errors.join("; ")))?;
        let records = run::select_corpus_records(&parsed.records, selection)?;
        let started = Instant::now();
        let rows = collect(&records, opts, &profile)?;
        print!("{}", census(&rows));
        println!("full digest: {} programs of {}, {} rows in {:.1} s", records.len(), parsed.records.len(), rows.len(), started.elapsed().as_secs_f64());
        let notes = [format!("translator {}", translator()), format!("corpus {}", parsed.report.digest)];
        if let Some(out) = &self.out {
            write_atomic(out, render(&rows, &notes).as_bytes())?;
            println!("wrote {}", out.display());
        }
        let Some((before, before_notes)) = before else { return Ok(ExitCode::SUCCESS) };
        println!("before: {}\nnow:    {}", before_notes.join(", "), notes.join(", "));
        let selected: Option<BTreeSet<u64>> = selection.is_partial().then(|| records.iter().map(|r| r.id.title_be).collect());
        let c = compare(&before, &rows, selected.as_ref());
        for (key, what) in &c.differing {
            println!("DIFFERS {key}: {what}");
        }
        println!(
            "full digest: {} compared, {} refused alike, {} missing on one side, {} not selected, {} differing",
            c.compared, c.refused_alike, c.missing, c.not_selected, c.differing.len()
        );
        Ok(if c.differing.is_empty() { ExitCode::SUCCESS } else { ExitCode::from(1) })
    }
}

fn read(path: &Path) -> Result<(Rows, Vec<String>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    parse(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn profile_label(profile: &str, opts: &RunOptions) -> String {
    let mut label = format!("{profile}+{}", run::float_contract_label(opts.float_contract));
    for (on, name) in [(opts.robust_ssbo_loads, "+robust"), (opts.profile_overrides.host_isa_rdna2_aco, "+aco")] {
        if on {
            label.push_str(name);
        }
    }
    label
}

/// A file of other waves or another profile is a mistake of the caller, not tens of thousands of differences.
fn same_scope(rows: &Rows, waves: &[u32], profile: &str) -> Result<(), String> {
    let theirs: BTreeSet<(u32, &str)> = rows.keys().map(|k| (k.wave, k.profile.as_str())).collect();
    let ours: BTreeSet<(u32, &str)> = waves.iter().map(|&w| (w, profile)).collect();
    if theirs == ours { Ok(()) } else { Err(format!("the file holds {theirs:?}, this run would make {ours:?}")) }
}

/// The compiler's sources, as `vesuvite_shader::sources` lists them.
fn translator() -> String {
    let mut hash = blake3::Hasher::new();
    for source in vesuvite_shader::sources() {
        hash.update(&(source.len() as u64).to_le_bytes());
        hash.update(source.as_bytes());
    }
    hash.finalize().to_hex()[..16].to_string()
}

fn census(rows: &Rows) -> String {
    let mut by: BTreeMap<(u32, Variant), [usize; 3]> = BTreeMap::new();
    for (key, row) in rows {
        let at = match row {
            Row::Made { .. } => 0,
            Row::Failed(status) => 1 + usize::from(status.starts_with("ERROR:")),
        };
        by.entry((key.wave, key.variant)).or_default()[at] += 1;
    }
    let mut out = String::new();
    for ((wave, variant), [made, refused, errors]) in by {
        writeln!(out, "  w{wave} {:<22} {made:>6} made {refused:>5} refused {errors:>5} errors", variant.label()).expect("string write");
    }
    out
}
