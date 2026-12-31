//! Offline SPIR-V translation batch and failure tally.
//!
//! The run is frozen first: a pre-pass walks the tree and records every input and every failure to read it,
//! the workers then translate exactly that set, and the merged provenance is reconciled against it.
//!
//! Every program translates through the V2 compiler; environment:
//! `VSV_TRANSLATE_PROFILE` (two hex digits, v2 profile bits), `VSV_HOST_MAX_WAVE` (32 or 64),
//! `VSV_TRANSLATE_ENTRIES=<file>` (lines `<dxil hash> <program index> <stage>`, `#` comments),
//! `VSV_TRANSLATE_PROVENANCE_OUT=<file>` (JSON report of every entry row, written even when the run fails).

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, anyhow, bail};
use vesuvite_shader::emit;
use vesuvite_shader::emit_spirv;
use vesuvite_shader::v2::ir::Width;
use vesuvite_shader::{
    CompilerProvenance, Container, FourCC, HwStage, NativeProgram, V2Profile, native_programs,
};

use crate::shader::{MAX_FILE, Source, sources};
pub mod prepare;
mod prepare_shards;
pub(crate) use prepare_shards::EXIT_NO_ROOM;
mod program;
mod spirv;
mod tally;
use program::*;
use spirv::*;
use tally::*;

type Digest = [u8; 32];

const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn hex(d: &Digest) -> String {
    blake3::Hash::from_bytes(*d).to_hex().to_string()
}

/// One translated program: the container's DXIL hash, the program's index in it and its stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct EntryKey {
    dxil: Digest,
    program: u32,
    stage: HwStage,
}

impl std::fmt::Display for EntryKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}:{:?}", &hex(&self.dxil)[..16], self.program, self.stage)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Outcome {
    Failed(String),
    Emitted,
    Validated,
}

/// The provenance of one entry: the compiler that ran (or failed) for it and what came of it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Row {
    compiler: CompilerProvenance,
    outcome: Outcome,
}

/// The v2 profile and host wave of this run, read once; the compiler is always V2.
#[derive(Clone, Copy, Debug)]
struct Selector {
    profile: V2Profile,
    wave: Width,
}

impl Selector {
    fn from_env() -> Result<Self> {
        Self::parse(
            std::env::var_os("VSV_TRANSLATE_PROFILE").as_deref(),
            std::env::var_os("VSV_HOST_MAX_WAVE").as_deref(),
        )
    }

    /// Every invalid value is an error; an unset wave is 64.
    fn parse(profile: Option<&OsStr>, wave: Option<&OsStr>) -> Result<Self> {
        let profile = match profile.map(|p| p.to_str()) {
            None => V2Profile::default(),
            Some(Some(p)) if p.len() == 2 && p.bytes().all(|b| b.is_ascii_hexdigit()) => {
                let bits = u8::from_str_radix(p, 16).expect("two hex digits");
                V2Profile::from_bits(bits)
                    .ok_or_else(|| anyhow!("VSV_TRANSLATE_PROFILE {p}: not a canonical profile (below 0x40, quad needs maximal)"))?
            }
            Some(other) => bail!("VSV_TRANSLATE_PROFILE must be two hex digits, got {other:?}"),
        };
        let wave = match wave.map(|w| w.to_str()) {
            None => Width::W64,
            Some(Some("32")) => Width::W32,
            Some(Some("64")) => Width::W64,
            Some(other) => bail!("VSV_HOST_MAX_WAVE must be 32 or 64, got {other:?}"),
        };
        Ok(Self { profile, wave })
    }

    /// V2 never reads a global: the wave is always `Some`.
    fn options(&self) -> emit_spirv::SpirvOptions {
        emit_spirv::SpirvOptions {
            compiler: CompilerProvenance::V2,
            host_wave: Some(self.wave),
            maximal_reconvergence: self.profile.maximal_reconvergence(),
            heap_image_dims: self.profile.heap_image_dims(),
            quad_control: self.profile.quad_control(),
            native_half: self.profile.native_half(),
            ftz32: self.profile.ftz32(),
            preserve32: self.profile.preserve32(),
            // Every corpus-gate profile and supported host enables linear compute derivative groups.
            compute_derivative_group_linear: true,
            interface: Some(vesuvite_shader::ShaderInterface::Records { k_high: 0 }),
            ..emit_spirv::SpirvOptions::default()
        }
    }

    fn lanes(&self) -> u32 {
        self.wave.lanes()
    }
}

#[derive(Default)]
struct Tally {
    containers: usize,
    duplicates: usize,
    programs: usize,
    emit_programs: usize,
    emitted: usize,
    validated: usize,
    cs_programs: usize,
    cs_emitted: usize,
    cs_validated: usize,
    ms_programs: usize,
    ms_emitted: usize,
    ms_validated: usize,
    failed: BTreeMap<String, (usize, String)>,
    /// V2 never retries; any nonzero count is reported as a verdict problem.
    retried: usize,
    /// Entries recorded, by outcome: `attempted == entry_emitted + entry_failed`, `entry_validated <= entry_emitted`.
    attempted: usize,
    entry_emitted: usize,
    entry_validated: usize,
    entry_failed: usize,
    entries: BTreeMap<EntryKey, Row>,
    /// Entry keys recorded twice (the first row is kept).
    merge_conflicts: usize,
    list: bool,
    lines: Vec<String>,
}

impl Tally {
    fn fail(&mut self, reason: String, example: impl FnOnce() -> String) {
        if self.list {
            let e = example();
            self.lines.push(format!("{e}  {reason}"));
            self.failed.entry(reason).or_insert((0, e)).0 += 1;
            return;
        }
        self.failed
            .entry(reason)
            .or_insert_with(|| (0, example()))
            .0 += 1;
    }

    fn record(&mut self, key: EntryKey, row: Row) {
        use std::collections::btree_map::Entry;
        self.attempted += 1;
        match row.outcome {
            Outcome::Failed(_) => self.entry_failed += 1,
            Outcome::Emitted => self.entry_emitted += 1,
            Outcome::Validated => {
                self.entry_emitted += 1;
                self.entry_validated += 1;
            }
        }
        match self.entries.entry(key) {
            Entry::Vacant(v) => {
                v.insert(row);
            }
            Entry::Occupied(_) => self.merge_conflicts += 1,
        }
    }

    fn merge(&mut self, other: Tally) {
        self.containers += other.containers;
        self.duplicates += other.duplicates;
        self.programs += other.programs;
        self.emit_programs += other.emit_programs;
        self.emitted += other.emitted;
        self.validated += other.validated;
        self.cs_programs += other.cs_programs;
        self.cs_emitted += other.cs_emitted;
        self.cs_validated += other.cs_validated;
        self.ms_programs += other.ms_programs;
        self.ms_emitted += other.ms_emitted;
        self.ms_validated += other.ms_validated;
        self.retried += other.retried;
        self.lines.extend(other.lines);
        for (reason, (n, example)) in other.failed {
            self.failed.entry(reason).or_insert((0, example)).0 += n;
        }
        self.attempted += other.attempted;
        self.entry_emitted += other.entry_emitted;
        self.entry_validated += other.entry_validated;
        self.entry_failed += other.entry_failed;
        self.merge_conflicts += other.merge_conflicts;
        for (key, row) in other.entries {
            if self.entries.contains_key(&key) {
                self.merge_conflicts += 1;
            } else {
                self.entries.insert(key, row);
            }
        }
    }
}

struct Checks {
    spirv_val: Option<PathBuf>,
}

fn find_spirv_val() -> PathBuf {
    if let Some(named) = std::env::var_os("SPIRV_VAL").filter(|p| !p.is_empty()) {
        return named.into();
    }
    #[cfg(not(windows))]
    {
        let system = Path::new("/usr/bin/spirv-val");
        if system.is_file() {
            return system.to_path_buf();
        }
    }
    PathBuf::from("spirv-val")
}

/// What a source holds, as the pre-pass saw it.
struct SourceScan {
    source: usize,
    label: String,
    result: std::result::Result<(Digest, Vec<(u32, HwStage)>), String>,
}

struct FileScan {
    path: PathBuf,
    digest: Digest,
    sources: Vec<SourceScan>,
}

/// One container to translate again: only `programs` are run; a duplicate is re-verified and counted.
struct FrozenJob {
    source: usize,
    dxil: Digest,
    programs: Vec<(u32, HwStage)>,
    duplicate: bool,
}

struct FrozenFile {
    path: PathBuf,
    digest: Digest,
    jobs: Vec<FrozenJob>,
}

/// The exact input set of a run and every failure to build it.
#[derive(Default)]
struct Frozen {
    files: Vec<FrozenFile>,
    failures: Vec<(String, String)>,
    expected: BTreeSet<EntryKey>,
    containers: usize,
    duplicates: usize,
    no_native: usize,
    filtered: usize,
    linked_dirs: usize,
    digest: Digest,
}

fn scan_source(source: usize, s: &Source) -> SourceScan {
    let label = s.label();
    let result: std::result::Result<_, String> = (|| {
        let bytes = s.bytes().ok_or("corrupt record")?;
        let container = Container::parse(&bytes).map_err(|e| format!("container parse: {e}"))?;
        let dxil = container
            .part(FourCC::DXIL)
            .ok_or("no DXIL part (SM5 or older)")?
            .data;
        let programs = native_programs(dxil).map_err(|e| e.to_string())?;
        let keys = programs.iter().enumerate().map(|(i, p)| (i as u32, p.stage)).collect();
        Ok((*blake3::hash(dxil).as_bytes(), keys))
    })();
    SourceScan { source, label, result }
}

/// Reads one file and scans each of its containers (on `threads` threads); the result is in source order.
fn scan_file(path: &Path, threads: usize) -> std::result::Result<FileScan, String> {
    let data = std::fs::read(path).map_err(|e| format!("read: {e}"))?;
    let digest = *blake3::hash(&data).as_bytes();
    let found = sources(&data);
    let next = AtomicUsize::new(0);
    let mut scanned: Vec<SourceScan> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.min(found.len()).max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(source) = found.get(i) else { break };
                        mine.push(scan_source(i, source));
                    }
                    mine
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    scanned.sort_by_key(|s| s.source);
    Ok(FileScan { path: path.to_path_buf(), digest, sources: scanned })
}

/// Every regular file under the roots in a fixed order; nothing is dropped without a failure or a count.
fn walk(roots: &[PathBuf], failures: &mut Vec<(String, String)>, linked_dirs: &mut usize) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for root in roots {
        for entry in walkdir::WalkDir::new(root).sort_by_file_name() {
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    let at = e.path().unwrap_or(root).display().to_string();
                    failures.push((at, format!("walk: {e}")));
                    continue;
                }
            };
            let path = entry.path();
            let kind = entry.file_type();
            let (is_file, is_dir) = if kind.is_symlink() {
                match std::fs::metadata(path) {
                    Ok(m) => (m.is_file(), m.is_dir()),
                    Err(e) => {
                        failures.push((path.display().to_string(), format!("metadata (symlink target): {e}")));
                        continue;
                    }
                }
            } else {
                (kind.is_file(), kind.is_dir())
            };
            if is_dir {
                *linked_dirs += usize::from(kind.is_symlink());
                continue;
            }
            if !is_file {
                failures.push((path.display().to_string(), "not a regular file".into()));
                continue;
            }
            match std::fs::metadata(path) {
                Ok(m) if m.len() > MAX_FILE => failures.push((
                    path.display().to_string(),
                    format!("oversize: {} B exceeds {MAX_FILE} B", m.len()),
                )),
                Ok(_) => files.push(path.to_path_buf()),
                Err(e) => failures.push((path.display().to_string(), format!("metadata: {e}"))),
            }
        }
    }
    files
}

/// The pre-pass: walk, read, parse and decode everything the main loop would, before any worker runs.
fn freeze(roots: &[PathBuf], entries: Option<&BTreeSet<EntryKey>>, threads: usize) -> Frozen {
    let mut failures = Vec::new();
    let mut linked_dirs = 0;
    let mut scans = Vec::new();
    for path in walk(roots, &mut failures, &mut linked_dirs) {
        match scan_file(&path, threads) {
            Ok(scan) => scans.push(scan),
            Err(reason) => failures.push((path.display().to_string(), reason)),
        }
    }
    let mut frozen = freeze_scans(scans, failures, entries);
    frozen.linked_dirs = linked_dirs;
    frozen
}

/// Declares duplicates (a later container with an earlier DXIL hash), applies the entry list and fixes the input digest.
fn freeze_scans(
    scans: Vec<FileScan>,
    mut failures: Vec<(String, String)>,
    entries: Option<&BTreeSet<EntryKey>>,
) -> Frozen {
    let mut frozen = Frozen::default();
    let mut seen = HashSet::new();
    let mut found = BTreeSet::new();
    let mut digests = Vec::new();
    for scan in scans {
        digests.push(scan.digest);
        let mut jobs = Vec::new();
        for s in scan.sources {
            let (dxil, programs) = match s.result {
                Ok(ok) => ok,
                Err(reason) => {
                    failures.push((format!("{}{}", scan.path.display(), s.label), reason));
                    continue;
                }
            };
            if !seen.insert(dxil) {
                frozen.duplicates += 1;
                jobs.push(FrozenJob { source: s.source, dxil, programs: Vec::new(), duplicate: true });
                continue;
            }
            let key = |&(program, stage): &(u32, HwStage)| EntryKey { dxil, program, stage };
            found.extend(programs.iter().map(key));
            let kept: Vec<_> = programs
                .iter()
                .filter(|p| entries.is_none_or(|e| e.contains(&key(*p))))
                .copied()
                .collect();
            if kept.is_empty() {
                if programs.is_empty() {
                    frozen.no_native += 1;
                } else {
                    frozen.filtered += 1;
                }
                continue;
            }
            frozen.expected.extend(kept.iter().map(key));
            jobs.push(FrozenJob { source: s.source, dxil, programs: kept, duplicate: false });
        }
        if !jobs.is_empty() {
            frozen.containers += jobs.len();
            frozen.files.push(FrozenFile { path: scan.path, digest: scan.digest, jobs });
        }
    }
    for key in entries.into_iter().flatten().filter(|k| !found.contains(k)) {
        failures.push((key.to_string(), "listed entry is not in the tree".into()));
    }
    frozen.failures = failures;
    let mut hash = blake3::Hasher::new();
    for key in &frozen.expected {
        hash.update(&key.dxil);
        hash.update(&key.program.to_le_bytes());
        hash.update(format!("{:?}\0", key.stage).as_bytes());
    }
    digests.sort();
    for d in &digests {
        hash.update(d);
    }
    frozen.digest = *hash.finalize().as_bytes();
    frozen
}

fn parse_entries(text: &str) -> Result<BTreeSet<EntryKey>> {
    let mut keys = BTreeSet::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let at = |why: &str| anyhow!("entries line {}: {why}", n + 1);
        let fields: Vec<_> = line.split_whitespace().collect();
        let [dxil, program, stage] = fields[..] else {
            return Err(at("expected `<dxil hash> <program index> <stage>`"));
        };
        let dxil = *blake3::Hash::from_hex(dxil).map_err(|e| at(&format!("dxil hash: {e}")))?.as_bytes();
        let program = program.parse().map_err(|e| at(&format!("program index: {e}")))?;
        let stage = *STAGES
            .iter()
            .find(|s| format!("{s:?}") == stage)
            .ok_or_else(|| at(&format!("unknown stage {stage}")))?;
        if !keys.insert(EntryKey { dxil, program, stage }) {
            return Err(at("entry listed twice"));
        }
    }
    anyhow::ensure!(!keys.is_empty(), "the entries file lists no entries");
    Ok(keys)
}

/// The container of a frozen job, only if its DXIL is the one the pre-pass hashed.
fn open_container<'a>(bytes: &'a [u8], expect: &Digest) -> std::result::Result<Container<'a>, String> {
    let container = Container::parse(bytes).map_err(|e| format!("input changed: container parse: {e}"))?;
    let hash = container
        .part(FourCC::DXIL)
        .map(|p| *blake3::hash(p.data).as_bytes())
        .ok_or("input changed: no DXIL part")?;
    if hash != *expect {
        return Err("input changed: DXIL hash differs from the pre-pass".into());
    }
    Ok(container)
}

fn fail_job(path: &Path, job: &FrozenJob, reason: &str, t: &mut Tally) {
    let example = || format!("{} @source {}", path.display(), job.source);
    if job.duplicate {
        return t.fail(reason.to_owned(), example);
    }
    for &(program, stage) in &job.programs {
        let key = EntryKey { dxil: job.dxil, program, stage };
        fail_entry(t, key, reason.to_owned(), || format!("{} {stage:?} #{program}", example()));
    }
}

fn translate_job(
    path: &Path,
    sources: &[Source],
    job: &FrozenJob,
    selector: &Selector,
    t: &mut Tally,
    checks: &Checks,
) {
    t.containers += 1;
    let Some(source) = sources.get(job.source) else {
        return fail_job(path, job, "input changed: source is gone", t);
    };
    let Some(bytes) = source.bytes() else {
        return fail_job(path, job, "input changed: corrupt record", t);
    };
    let container = match open_container(&bytes, &job.dxil) {
        Ok(c) => c,
        Err(reason) => return fail_job(path, job, &reason, t),
    };
    let code8 = hex(&job.dxil)[..8].to_owned();
    let _zone = vesuvite_tracy::zone!("translate (offline)", "{code8}");
    let example = || format!("{}{} ~{code8}", path.display(), source.label());
    if job.duplicate {
        t.duplicates += 1;
        if t.list {
            t.lines.push(format!("{}  duplicate", example()));
        }
        return;
    }
    let dxil = container.part(FourCC::DXIL).map_or(&[][..], |p| p.data);
    match native_programs(dxil) {
        Ok(programs) => translate_frozen(container.raw, &programs, &job.programs, &job.dxil, selector, &example, t, checks),
        Err(e) => fail_job(path, job, &format!("input changed: {e}"), t),
    }
}

/// Runs the frozen work only, file by file; a changed file fails every entry of its jobs.
fn execute(frozen: &Frozen, selector: &Selector, list: bool, spirv_val: &Option<PathBuf>, threads: usize) -> Tally {
    let total = Mutex::new(Tally::default());
    for file in &frozen.files {
        let data = match std::fs::read(&file.path) {
            Ok(d) if *blake3::hash(&d).as_bytes() == file.digest => d,
            Ok(_) => {
                fail_file(file, "input changed: file digest differs from the pre-pass", list, &total);
                continue;
            }
            Err(e) => {
                fail_file(file, &format!("input changed: read: {e}"), list, &total);
                continue;
            }
        };
        let found = sources(&data);
        let next = AtomicUsize::new(0);
        let named = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads.min(file.jobs.len()).max(1) {
                s.spawn(|| {
                    if vesuvite_tracy::ON {
                        let n = named.fetch_add(1, Ordering::Relaxed);
                        vesuvite_tracy::thread_name(&format!("vesuvite-translate-{n}"));
                    }
                    let mut t = Tally { list, ..Tally::default() };
                    let checks = Checks { spirv_val: spirv_val.clone() };
                    while let Some(job) = file.jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        translate_job(&file.path, &found, job, selector, &mut t, &checks);
                    }
                    lock(&total).merge(t);
                });
            }
        });
    }
    total.into_inner().unwrap_or_else(|e| e.into_inner())
}

fn fail_file(file: &FrozenFile, reason: &str, list: bool, total: &Mutex<Tally>) {
    let mut t = Tally { list, ..Tally::default() };
    for job in &file.jobs {
        t.containers += 1;
        fail_job(&file.path, job, reason, &mut t);
    }
    lock(total).merge(t);
}

fn sample<T: std::fmt::Display>(items: impl IntoIterator<Item = T>) -> String {
    let all: Vec<_> = items.into_iter().collect();
    let shown: Vec<_> = all.iter().take(3).map(ToString::to_string).collect();
    format!("{} (e.g. {})", all.len(), shown.join(", "))
}

/// Reconciles the merged tally with the frozen set; every entry is a reason the run must not pass.
fn verdict(frozen: &Frozen, t: &Tally, validating: bool) -> Vec<String> {
    let mut problems = Vec::new();
    if !frozen.failures.is_empty() {
        problems.push(format!(
            "{} input failures before translation: {}",
            frozen.failures.len(),
            sample(frozen.failures.iter().map(|(at, why)| format!("{at}: {why}")))
        ));
    }
    if frozen.expected.is_empty() || t.entries.is_empty() || t.attempted == 0 {
        problems.push("empty run: no program was frozen or translated".into());
    }
    let rows: BTreeSet<_> = t.entries.keys().copied().collect();
    let missing: Vec<_> = frozen.expected.difference(&rows).collect();
    if !missing.is_empty() {
        problems.push(format!("missing rows {}", sample(missing)));
    }
    let extra: Vec<_> = rows.difference(&frozen.expected).collect();
    if !extra.is_empty() {
        problems.push(format!("extra rows {}", sample(extra)));
    }
    let (emitted, validated, failed) = t.entries.values().fold((0, 0, 0), |(e, v, f), r| match r.outcome {
        Outcome::Failed(_) => (e, v, f + 1),
        Outcome::Emitted => (e + 1, v, f),
        Outcome::Validated => (e + 1, v + 1, f),
    });
    if t.attempted != frozen.expected.len()
        || t.attempted != t.entry_emitted + t.entry_failed
        || t.entry_validated > t.entry_emitted
        || t.attempted != t.entries.len() + t.merge_conflicts
        || (emitted, validated, failed) != (t.entry_emitted, t.entry_validated, t.entry_failed)
    {
        problems.push(format!(
            "inconsistent totals: frozen {}, attempted {}, emitted {}, validated {}, failed {}, rows {} (+{} conflicts; \
             by row {emitted}/{validated}/{failed})",
            frozen.expected.len(),
            t.attempted,
            t.entry_emitted,
            t.entry_validated,
            t.entry_failed,
            t.entries.len(),
            t.merge_conflicts
        ));
    }
    if t.merge_conflicts > 0 {
        problems.push(format!("{} entry keys were recorded twice", t.merge_conflicts));
    }
    if t.duplicates != frozen.duplicates || t.containers != frozen.containers {
        problems.push(format!(
            "duplicates/containers differ from the pre-pass: {}/{} against {}/{}",
            t.duplicates, t.containers, frozen.duplicates, frozen.containers
        ));
    }
    let wrong: Vec<_> = t.entries.iter().filter(|(_, r)| r.compiler != CompilerProvenance::V2).map(|(k, _)| k).collect();
    if !wrong.is_empty() {
        problems.push(format!("rows from an unexpected compiler {}", sample(wrong)));
    }
    let failures: Vec<_> = t
        .entries
        .iter()
        .filter_map(|(k, r)| match &r.outcome {
            Outcome::Failed(why) => Some(format!("{k}: {why}")),
            _ => None,
        })
        .collect();
    if !failures.is_empty() {
        problems.push(format!("failed entries {}", sample(failures)));
    }
    if validating {
        let unvalidated: Vec<_> = t.entries.iter().filter(|(_, r)| r.outcome == Outcome::Emitted).map(|(k, _)| k).collect();
        if !unvalidated.is_empty() {
            problems.push(format!("emitted without validation {}", sample(unvalidated)));
        }
    }
    if t.entry_failed == 0 && !t.failed.is_empty() {
        problems.push(format!(
            "{} failures outside any entry row: {}",
            t.failed.values().map(|f| f.0).sum::<usize>(),
            sample(t.failed.iter().map(|(why, (_, e))| format!("{e}: {why}")))
        ));
    }
    if t.retried > 0 {
        problems.push(format!("{} retries under v2, which never retries", t.retried));
    }
    problems
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The provenance report: the run's settings, the frozen input digest, the problems and one row per entry.
fn provenance_json(
    selector: &Selector,
    frozen: &Frozen,
    t: &Tally,
    validating: bool,
    problems: &[String],
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"compiler\": {},", json_str("V2"));
    let _ = writeln!(out, "  \"profile\": {},", selector.profile.bits());
    let _ = writeln!(out, "  \"host_wave\": {},", selector.lanes());
    let _ = writeln!(out, "  \"validating\": {validating},");
    let _ = writeln!(out, "  \"input_digest\": \"{}\",", hex(&frozen.digest));
    let _ = writeln!(
        out,
        "  \"counts\": {{\"expected\": {}, \"attempted\": {}, \"emitted\": {}, \"validated\": {}, \"failed\": {}, \
         \"retried\": {}, \"containers\": {}, \"duplicates\": {}, \"input_failures\": {}}},",
        frozen.expected.len(),
        t.attempted,
        t.entry_emitted,
        t.entry_validated,
        t.entry_failed,
        t.retried,
        t.containers,
        t.duplicates,
        frozen.failures.len()
    );
    let list = |items: Vec<String>| items.join(",\n    ");
    let _ = writeln!(
        out,
        "  \"problems\": [\n    {}\n  ],",
        list(problems.iter().map(|p| json_str(p)).collect())
    );
    let _ = writeln!(
        out,
        "  \"input_failures\": [\n    {}\n  ],",
        list(frozen.failures.iter().map(|(at, why)| format!("[{}, {}]", json_str(at), json_str(why))).collect())
    );
    let rows = t.entries.iter().map(|(k, r)| {
        let (outcome, reason) = match &r.outcome {
            Outcome::Failed(why) => ("failed", json_str(why)),
            Outcome::Emitted => ("emitted", "null".into()),
            Outcome::Validated => ("validated", "null".into()),
        };
        format!(
            "{{\"dxil\": \"{}\", \"program\": {}, \"stage\": \"{:?}\", \"compiler\": \"{:?}\", \"outcome\": \"{outcome}\", \"reason\": {reason}}}",
            hex(&k.dxil),
            k.program,
            k.stage,
            r.compiler
        )
    });
    let _ = writeln!(out, "  \"entries\": [\n    {}\n  ]\n}}", list(rows.collect()));
    out
}

pub fn run(
    paths: Vec<PathBuf>,
    validate: bool,
    pipelines: bool,
    _spirv: bool,
    list: bool,
    jobs: Option<usize>,
) -> Result<()> {
    if pipelines {
        anyhow::bail!("--pipelines was removed with the D3D12 DXIL backend");
    }
    let selector = Selector::from_env()?;
    let entries = match std::env::var_os("VSV_TRANSLATE_ENTRIES").filter(|p| !p.is_empty()) {
        Some(file) => {
            let text = std::fs::read_to_string(&file)
                .map_err(|e| anyhow!("VSV_TRANSLATE_ENTRIES {}: {e}", Path::new(&file).display()))?;
            Some(parse_entries(&text).map_err(|e| anyhow!("VSV_TRANSLATE_ENTRIES {}: {e}", Path::new(&file).display()))?)
        }
        None => None,
    };
    let report_to = std::env::var_os("VSV_TRANSLATE_PROVENANCE_OUT").filter(|p| !p.is_empty()).map(PathBuf::from);
    let paths = crate::default_paths(paths)?;
    println!(
        "compiler     V2, profile {:#04x}, host wave {}",
        selector.profile.bits(),
        selector.lanes()
    );
    let spirv_val = if validate {
        let bin = find_spirv_val();
        let status = Command::new(&bin)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map_err(|e| anyhow::anyhow!("spirv-val ({}) did not start: {e}", bin.display()))?;
        anyhow::ensure!(status.success(), "spirv-val ({}) failed --version", bin.display());
        println!("validator    {}", bin.display());
        Some(bin)
    } else {
        None
    };
    let threads =
        jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let frozen = freeze(&paths, entries.as_ref(), threads);
    println!(
        "frozen       {} programs in {} containers of {} files ({} duplicates declared, {} without native programs, \
         {} not listed, {} linked directories not followed, {} input failures), input {}",
        frozen.expected.len(),
        frozen.containers,
        frozen.files.len(),
        frozen.duplicates,
        frozen.no_native,
        frozen.filtered,
        frozen.linked_dirs,
        frozen.failures.len(),
        hex(&frozen.digest)
    );
    let t = execute(&frozen, &selector, list, &spirv_val, threads);
    println!(
        "containers   {} ({} duplicates skipped)",
        t.containers, t.duplicates
    );
    for line in summary(&t) {
        println!("{line}");
    }
    let problems = verdict(&frozen, &t, spirv_val.is_some());
    let report = report_to.as_ref().map(|out| {
        std::fs::write(out, provenance_json(&selector, &frozen, &t, spirv_val.is_some(), &problems))
            .map_err(|e| anyhow!("VSV_TRANSLATE_PROVENANCE_OUT {}: {e}", out.display()))
    });
    let mut lines = t.lines;
    lines.sort();
    for l in lines {
        println!("{l}");
    }
    let mut failed: Vec<_> = t.failed.into_iter().collect();
    failed.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    for (reason, (n, example)) in failed {
        println!("  {n:>7}  {reason}  (e.g. {example})");
    }
    for (at, why) in frozen.failures.iter().take(50) {
        println!("  input failure  {at}: {why}");
    }
    if frozen.failures.len() > 50 {
        println!("  ... and {} more input failures", frozen.failures.len() - 50);
    }
    report.transpose()?;
    if !problems.is_empty() {
        for p in &problems {
            eprintln!("verdict: {p}");
        }
        bail!("translate verdict: {} problems", problems.len());
    }
    println!("verdict      V2: all {} frozen programs reconciled", frozen.expected.len());
    Ok(())
}

/// The summary lines; v2 counts its reconciled entries and has none of v1's IR, resource, I/O or retry statistics.
fn summary(t: &Tally) -> Vec<String> {
    let mut out = Vec::new();
    out.push(format!(
        "programs     {} translated of {} (entries emitted)",
        t.entry_emitted, t.programs
    ));
    out.push(format!(
        "SPIR-V       {} emitted of {} vertex and pixel programs; {} validated",
        t.emitted, t.emit_programs, t.validated
    ));
    out.push(format!(
        "             {} emitted of {} compute programs; {} validated",
        t.cs_emitted, t.cs_programs, t.cs_validated
    ));
    out.push(format!(
        "             {} emitted of {} mesh programs; {} validated",
        t.ms_emitted, t.ms_programs, t.ms_validated
    ));
    out.push(format!(
        "entries      {} attempted: {} emitted ({} validated), {} failed",
        t.attempted, t.entry_emitted, t.entry_validated, t.entry_failed
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_shader::native::StageIo;

    fn key(n: u8, program: u32, stage: HwStage) -> EntryKey {
        EntryKey { dxil: [n; 32], program, stage }
    }

    fn row(compiler: CompilerProvenance, outcome: Outcome) -> Row {
        Row { compiler, outcome }
    }

    fn native(stage: HwStage) -> NativeProgram {
        NativeProgram {
            stage,
            wave64: false,
            vgprs: 0,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::None,
            code: Vec::new(),
        }
    }

    fn v2() -> Selector {
        Selector::parse(Some(OsStr::new("00")), Some(OsStr::new("32"))).unwrap()
    }

    /// A container with the given parts (fourcc, body).
    fn container(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut bodies = Vec::new();
        let mut at = 0x20 + 4 * parts.len();
        let mut offsets = Vec::new();
        for (fourcc, body) in parts {
            offsets.push(at as u32);
            bodies.extend_from_slice(*fourcc);
            bodies.extend_from_slice(&(body.len() as u32).to_le_bytes());
            bodies.extend_from_slice(body);
            at += 8 + body.len();
        }
        let mut out = b"DXBC".to_vec();
        out.extend_from_slice(&[0; 16]);
        out.extend_from_slice(&[1, 0, 0, 0]);
        out.extend_from_slice(&(at as u32).to_le_bytes());
        out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        for o in offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        out.extend(bodies);
        out
    }

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("vesuvite-translate-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Dir(dir)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn scanned(path: &str, digest: u8, sources: Vec<(usize, std::result::Result<(Digest, Vec<(u32, HwStage)>), String>)>) -> FileScan {
        FileScan {
            path: PathBuf::from(path),
            digest: [digest; 32],
            sources: sources
                .into_iter()
                .map(|(source, result)| SourceScan { source, label: format!("@{source}"), result })
                .collect(),
        }
    }

    /// A frozen set of `keys` and a tally with a passing row for each, as a successful run leaves them.
    fn passing(compiler: CompilerProvenance, keys: &[EntryKey]) -> (Frozen, Tally) {
        let frozen = Frozen {
            expected: keys.iter().copied().collect(),
            containers: 1,
            ..Frozen::default()
        };
        let mut t = Tally { containers: 1, ..Tally::default() };
        for &k in keys {
            t.record(k, row(compiler, Outcome::Validated));
        }
        (frozen, t)
    }

    #[test]
    fn merge_sums_counts_and_flags_duplicate_entry_keys() {
        let (a, b, c) = (key(1, 0, HwStage::Cs), key(1, 1, HwStage::Ps), key(2, 0, HwStage::Vs));
        let mut left = Tally::default();
        left.record(a, row(CompilerProvenance::V2, Outcome::Validated));
        left.record(b, row(CompilerProvenance::V2, Outcome::Failed("refused".into())));
        left.retried = 2;
        left.containers = 1;
        let mut right = Tally::default();
        right.record(c, row(CompilerProvenance::V2, Outcome::Emitted));
        right.retried = 1;
        right.containers = 3;
        left.merge(right);
        assert_eq!((left.attempted, left.entry_emitted, left.entry_validated, left.entry_failed), (3, 2, 1, 1));
        assert_eq!((left.retried, left.containers, left.entries.len(), left.merge_conflicts), (3, 4, 3, 0));

        let mut again = Tally::default();
        again.record(a, row(CompilerProvenance::V2, Outcome::Emitted));
        left.merge(again);
        assert_eq!((left.attempted, left.entries.len(), left.merge_conflicts), (4, 3, 1));
        assert_eq!(left.entries[&a].outcome, Outcome::Validated, "the first row is kept");

        let mut twice = Tally::default();
        twice.record(b, row(CompilerProvenance::V2, Outcome::Emitted));
        twice.record(b, row(CompilerProvenance::V2, Outcome::Emitted));
        assert_eq!((twice.attempted, twice.entries.len(), twice.merge_conflicts), (2, 1, 1));
    }

    #[test]
    fn verdict_rejects_missing_extra_wrong_compiler_retry_empty_and_failures() {
        use CompilerProvenance::V2;
        let keys = [key(1, 0, HwStage::Cs), key(1, 1, HwStage::Ps)];
        let (frozen, t) = passing(V2, &keys);
        assert_eq!(verdict(&frozen, &t, true), Vec::<String>::new(), "control");

        let has = |problems: Vec<String>, what: &str| {
            assert!(problems.iter().any(|p| p.contains(what)), "{what} not in {problems:?}");
        };

        let (frozen, mut t) = passing(V2, &keys);
        t.entries.remove(&keys[1]);
        has(verdict(&frozen, &t, true), "missing rows");

        let (frozen, mut t) = passing(V2, &keys);
        t.record(key(9, 0, HwStage::Ms), row(V2, Outcome::Validated));
        has(verdict(&frozen, &t, true), "extra rows");

        let (frozen, mut t) = passing(V2, &keys);
        t.retried = 1;
        has(verdict(&frozen, &t, true), "retries under v2");

        let (frozen, mut t) = passing(V2, &keys);
        t.attempted += 1;
        has(verdict(&frozen, &t, true), "inconsistent totals");
        let (frozen, mut t) = passing(V2, &keys);
        t.entry_validated += 1;
        has(verdict(&frozen, &t, true), "inconsistent totals");

        let (frozen, mut t) = passing(V2, &keys);
        t.merge_conflicts = 1;
        has(verdict(&frozen, &t, true), "recorded twice");

        let (frozen, mut t) = passing(V2, &keys);
        t.duplicates = 1;
        has(verdict(&frozen, &t, true), "duplicates/containers");

        let (frozen, t) = passing(V2, &[]);
        has(verdict(&frozen, &t, true), "empty run");

        let (mut frozen, t) = passing(V2, &keys);
        frozen.failures.push(("/x/y".into(), "read: denied".into()));
        has(verdict(&frozen, &t, true), "input failures");

        let mut failing = Tally::default();
        failing.record(keys[0], row(V2, Outcome::Failed("V2 compiler: refused".into())));
        failing.record(keys[1], row(V2, Outcome::Validated));
        failing.containers = 1;
        let (frozen, _) = passing(V2, &keys);
        has(verdict(&frozen, &failing, true), "failed entries");

        let (frozen, mut t) = passing(V2, &keys);
        t.entries.get_mut(&keys[0]).unwrap().outcome = Outcome::Emitted;
        t.entry_validated -= 1;
        has(verdict(&frozen, &t, true), "without validation");
        assert_eq!(verdict(&frozen, &t, false), Vec::<String>::new(), "unvalidated runs pass without a validator");

        let (frozen, mut t) = passing(V2, &keys);
        t.fail("stray".into(), || "e".into());
        has(verdict(&frozen, &t, true), "outside any entry row");
    }

    #[test]
    fn frozen_set_counts_declared_duplicates_once() {
        let (a, b) = ([1; 32], [2; 32]);
        let scans = vec![
            scanned("/t/one", 10, vec![(0, Ok((a, vec![(0, HwStage::Cs), (1, HwStage::Ps)]))), (1, Ok((a, vec![(0, HwStage::Cs), (1, HwStage::Ps)])))]),
            scanned("/t/two", 11, vec![(0, Ok((b, vec![(0, HwStage::Vs)]))), (1, Ok((a, vec![]))), (2, Ok(([3; 32], vec![])))]),
        ];
        let frozen = freeze_scans(scans, Vec::new(), None);
        assert_eq!((frozen.duplicates, frozen.no_native, frozen.containers), (2, 1, 4));
        assert_eq!(frozen.expected.len(), 3, "the duplicates add no programs");
        assert!(frozen.failures.is_empty());
        let first = &frozen.files[0].jobs;
        assert!(!first[0].duplicate && first[1].duplicate && first[1].programs.is_empty());

        let again = freeze_scans(
            vec![scanned("/t/one", 10, vec![(0, Ok((a, vec![(0, HwStage::Cs)])))])],
            Vec::new(),
            None,
        );
        let other = freeze_scans(
            vec![scanned("/t/one", 12, vec![(0, Ok((a, vec![(0, HwStage::Cs)])))])],
            Vec::new(),
            None,
        );
        assert_ne!(again.digest, other.digest, "the file digests are part of the input digest");
    }

    #[test]
    fn entries_file_freezes_only_listed_programs_and_requires_every_listed_key() {
        let a = [1; 32];
        let listed = BTreeSet::from([EntryKey { dxil: a, program: 1, stage: HwStage::Ps }]);
        let scans = vec![scanned("/t/one", 10, vec![(0, Ok((a, vec![(0, HwStage::Cs), (1, HwStage::Ps)]))), (1, Ok(([2; 32], vec![(0, HwStage::Vs)])))])];
        let frozen = freeze_scans(scans, Vec::new(), Some(&listed));
        assert_eq!(frozen.expected, listed);
        assert_eq!(frozen.files[0].jobs[0].programs, vec![(1, HwStage::Ps)]);
        assert_eq!((frozen.filtered, frozen.containers, frozen.failures.len()), (1, 1, 0));

        let wrong_stage = BTreeSet::from([EntryKey { dxil: a, program: 1, stage: HwStage::Cs }]);
        let frozen = freeze_scans(vec![scanned("/t/one", 10, vec![(0, Ok((a, vec![(1, HwStage::Ps)])))])], Vec::new(), Some(&wrong_stage));
        assert_eq!(frozen.failures.len(), 1);
        assert!(frozen.failures[0].1.contains("not in the tree"));

        let text = format!("# frozen\n{} 1 Ps\n\n", hex(&a));
        assert_eq!(parse_entries(&text).unwrap(), listed);
        for bad in ["", "# only\n", "zz 1 Ps", &format!("{} x Ps", hex(&a)), &format!("{} 1 Xs", hex(&a)), &format!("{0} 1 Ps\n{0} 1 Ps", hex(&a))] {
            assert!(parse_entries(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn walk_read_parse_and_dxil_failures_are_recorded_not_skipped() {
        let dir = Dir::new("failures");
        let root = &dir.0;
        std::fs::write(root.join("no_dxil.bin"), container(&[(b"ABCD", b"junk")])).unwrap();
        std::fs::write(root.join("junk_dxil.bin"), container(&[(b"DXIL", b"no native table")])).unwrap();
        // SGD5 record with an undecodable stream: name NUL, kind, n, marker, n, unpacked size, 4 bad bytes.
        let mut corrupt = b"SGD5\0\x32".to_vec();
        corrupt.extend_from_slice(&16u32.to_le_bytes());
        corrupt.extend_from_slice(&0x000D_DCE7u32.to_le_bytes());
        corrupt.extend_from_slice(&16u32.to_le_bytes());
        corrupt.extend_from_slice(&100u32.to_le_bytes());
        corrupt.extend_from_slice(&[0xFF; 4]);
        std::fs::write(root.join("corrupt.sgd5"), corrupt).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::os::unix::fs::symlink(root.join("missing"), root.join("dangling")).unwrap();
            let secret = root.join("unreadable.bin");
            std::fs::write(&secret, b"x").unwrap();
            std::fs::set_permissions(&secret, std::fs::Permissions::from_mode(0)).unwrap();
        }
        let frozen = freeze(&[root.clone()], None, 2);
        let why = |what: &str| frozen.failures.iter().any(|(_, w)| w.contains(what));
        assert!(frozen.failures.iter().any(|(at, w)| at.contains("no_dxil.bin") && w.contains("no DXIL part")), "{:?}", frozen.failures);
        assert!(frozen.failures.iter().any(|(at, w)| at.contains("corrupt.sgd5") && w == "corrupt record"), "{:?}", frozen.failures);
        assert_eq!(frozen.no_native, 1, "a DXIL part without programs is counted, not dropped");
        #[cfg(unix)]
        {
            assert!(frozen.failures.iter().any(|(at, _)| at.contains("dangling")), "{:?}", frozen.failures);
            let root_user = std::fs::read("/proc/self/status")
                .map(|s| String::from_utf8_lossy(&s).lines().any(|l| l.starts_with("Uid:") && l.split_whitespace().nth(1) == Some("0")))
                .unwrap_or(false);
            if !root_user {
                assert!(why("read:"), "{:?}", frozen.failures);
            }
        }
        let problems = verdict(&frozen, &Tally::default(), false);
        assert!(problems.iter().any(|p| p.contains("input failures")));
    }

    #[test]
    fn only_frozen_program_indices_are_translated() {
        let programs = [native(HwStage::Cs), native(HwStage::Cs), native(HwStage::Ps)];
        let bytes = container(&[(b"DXIL", b"x")]);
        let dxil = [7; 32];
        let mut t = Tally::default();
        translate_frozen(&bytes, &programs, &[(1, HwStage::Cs)], &dxil, &v2(), &|| "t".into(), &mut t, &Checks { spirv_val: None });
        assert_eq!(t.attempted, 1);
        assert_eq!(t.entries.keys().copied().collect::<Vec<_>>(), vec![EntryKey { dxil, program: 1, stage: HwStage::Cs }]);

        let mut t = Tally::default();
        translate_frozen(&bytes, &programs, &[(2, HwStage::Cs), (9, HwStage::Ps)], &dxil, &v2(), &|| "t".into(), &mut t, &Checks { spirv_val: None });
        assert_eq!((t.attempted, t.entry_failed), (2, 2), "a stage or index that moved is a failed row");
        assert!(t.entries.values().all(|r| matches!(&r.outcome, Outcome::Failed(w) if w.contains("input changed"))));
    }

    #[test]
    fn input_changed_between_prepass_and_run_fails() {
        let dir = Dir::new("changed");
        let path = dir.0.join("one.bin");
        let first = container(&[(b"DXIL", b"first body")]);
        std::fs::write(&path, &first).unwrap();
        let dxil = *blake3::hash(b"first body").as_bytes();
        let job = |dxil| FrozenJob { source: 0, dxil, programs: vec![(0, HwStage::Cs), (1, HwStage::Ps)], duplicate: false };
        let file = |dxil| FrozenFile { path: path.clone(), digest: *blake3::hash(&first).as_bytes(), jobs: vec![job(dxil)] };
        let frozen = |f: FrozenFile| Frozen {
            expected: f.jobs[0].programs.iter().map(|&(program, stage)| EntryKey { dxil: f.jobs[0].dxil, program, stage }).collect(),
            containers: 1,
            files: vec![f],
            ..Frozen::default()
        };

        let unchanged = frozen(file(dxil));
        let t = execute(&unchanged, &v2(), false, &None, 2);
        assert_eq!(t.attempted, 2, "unchanged input reaches the translator: {:?}", t.entries);
        assert!(t.entries.values().all(|r| matches!(&r.outcome, Outcome::Failed(w) if w.contains("is no"))), "{:?}", t.entries);

        let wrong_dxil = frozen(file([9; 32]));
        let t = execute(&wrong_dxil, &v2(), false, &None, 2);
        assert!(t.entries.values().all(|r| matches!(&r.outcome, Outcome::Failed(w) if w.contains("DXIL hash differs"))), "{:?}", t.entries);
        assert!(!verdict(&wrong_dxil, &t, false).is_empty());

        std::fs::write(&path, container(&[(b"DXIL", b"second body")])).unwrap();
        let t = execute(&unchanged, &v2(), false, &None, 2);
        assert_eq!((t.attempted, t.entry_failed), (2, 2));
        assert!(t.entries.values().all(|r| matches!(&r.outcome, Outcome::Failed(w) if w.contains("file digest differs"))));

        std::fs::remove_file(&path).unwrap();
        let t = execute(&unchanged, &v2(), false, &None, 2);
        assert!(t.entries.values().all(|r| matches!(&r.outcome, Outcome::Failed(w) if w.contains("read:"))));
    }

    #[test]
    fn f375_v2_summary_reports_reconciled_entries_without_legacy_stats() {
        let mut t = Tally { programs: 3, ..Tally::default() };
        t.record(key(1, 0, HwStage::Cs), row(CompilerProvenance::V2, Outcome::Validated));
        t.record(key(1, 1, HwStage::Ps), row(CompilerProvenance::V2, Outcome::Emitted));
        t.record(key(1, 2, HwStage::Vs), row(CompilerProvenance::V2, Outcome::Failed("refused".into())));
        let v2 = summary(&t);
        assert!(v2.iter().any(|l| l == "programs     2 translated of 3 (entries emitted)"), "{v2:#?}");
        for legacy in ["IR instructions", "structured", "resources", "used-resource", "I/O", "live quads", "LDS meetings"] {
            assert!(!v2.iter().any(|l| l.contains(legacy)), "{legacy} is v1-only: {v2:#?}");
        }
        assert!(v2.iter().any(|l| l.starts_with("entries      3 attempted: 2 emitted (1 validated), 1 failed")));
    }

    #[test]
    fn v2_branch_never_calls_the_legacy_program_loop() {
        let programs = [native(HwStage::Ps)];
        let bytes = container(&[(b"DXIL", b"x")]);
        let dxil = [5; 32];
        let k = EntryKey { dxil, program: 0, stage: HwStage::Ps };

        let mut t = Tally::default();
        translate_frozen(&bytes, &programs, &[(0, HwStage::Ps)], &dxil, &v2(), &|| "t".into(), &mut t, &Checks { spirv_val: None });
        let Outcome::Failed(why) = &t.entries[&k].outcome else { panic!("an empty program cannot emit") };
        assert!(why.starts_with("V2 compiler:"), "{why}");
        assert_eq!(t.entries[&k].compiler, CompilerProvenance::V2);
        assert_eq!((t.retried, t.programs), (0, 1), "no weaker-quad retry, no legacy build");
        assert_eq!(t.failed.keys().collect::<Vec<_>>(), vec![why], "one failure, no second compiler's");
        assert!(!verdict(&Frozen { expected: BTreeSet::from([k]), containers: 1, ..Frozen::default() }, &t, false).is_empty());
    }

    #[test]
    fn selector_fails_closed_and_always_sets_the_host_wave() {
        let parse = |profile: Option<&str>, wave: Option<&str>| {
            Selector::parse(profile.map(OsStr::new), wave.map(OsStr::new))
        };
        for bad in ["0", "1", "zz", "400", "40", "04", "-1"] {
            assert!(parse(Some(bad), None).is_err(), "profile {bad}");
        }
        assert_eq!(parse(Some("3f"), None).unwrap().profile.bits(), 0x3f);
        assert_eq!(parse(None, None).unwrap().profile.bits(), 0);
        for bad in ["16", "0", "x"] {
            assert!(parse(None, Some(bad)).is_err(), "wave {bad}");
        }
        let sel = parse(Some("0b"), Some("32")).unwrap();
        let opts = sel.options();
        assert_eq!((opts.compiler, opts.host_wave), (CompilerProvenance::V2, Some(Width::W32)));
        assert_eq!((opts.maximal_reconvergence, opts.heap_image_dims, opts.quad_control, opts.native_half), (true, true, false, true));
        assert_eq!(parse(None, None).unwrap().options().host_wave, Some(Width::W64));
        assert!(opts.compute_derivative_group_linear, "v2 matches the corpus-gate derivative profile");
    }

    #[test]
    fn provenance_report_keeps_every_row_and_the_problems() {
        let keys = [key(1, 0, HwStage::Cs), key(1, 1, HwStage::Ps)];
        let (mut frozen, mut t) = passing(CompilerProvenance::V2, &keys);
        t.entries.get_mut(&keys[1]).unwrap().outcome = Outcome::Failed("V2 compiler: \"refused\"\n".into());
        frozen.failures.push(("/a".into(), "read: denied".into()));
        let json = provenance_json(&v2(), &frozen, &t, true, &["a problem".into()]);
        for needle in ["\"compiler\": \"V2\"", "\"host_wave\": 32", "\"a problem\"", "\"outcome\": \"validated\"", "\\\"refused\\\"\\n", "[\"/a\", \"read: denied\"]"] {
            assert!(json.contains(needle), "{needle} not in {json}");
        }
        assert_eq!(json.matches("\"dxil\":").count(), 2);
    }
}
