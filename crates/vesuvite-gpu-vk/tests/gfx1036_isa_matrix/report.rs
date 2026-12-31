use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::accounting::{Ledger, TARGETS, passed};
use super::drm_bo::DeviceIdentity;
use super::manifest::{MANIFEST_SHA256, manifest};
use super::selector;
use super::types::*;
use super::vk_runner::{FpEnvReport, VkComputeSet, VkDeviceMeta};

const OUT: &str = "/opt/vesuvite-lab/gfx1036-isa-matrix/";
const MISMATCH_HEADER: &str = "cell_id\tencoding\topcode\tmodifier\tguest_wave\tvariant\ttarget\tfield\tlane\tcomponent\traw_ref_hex\tactual_hex\tulp_delta\toutcome\twitness_hash\twitness_pc\tgen_digest\treason\n";
const COVERAGE_HEADER: &str = "cell_id\tencoding\topcode\tmodifier\troute\tstage_or_reason\tRawGfx1036\tRadv64\tRadv32\tRtx4090_32\tstatus\tcoverage_kind\trepresentative\n";

#[derive(Default)]
pub struct ReportData {
    pub corpus_sha256: String,
    pub executable_blake3: String,
    pub git_commit: String,
    pub git_dirty: bool,
    pub sources_blake3: String,
    pub raw_device: Option<DeviceIdentity>,
    pub devices: BTreeMap<Target, VkDeviceMeta>,
    pub stage_pins: BTreeMap<(Target, HwStage), StagePinStatus>,
    pub fp_env_report: FpEnvReport,
    pub cases: BTreeMap<CaseId, (String, Representative)>,
    pub failure: Option<Failure>,
    /// The compiler the harness requested; every recorded Vulkan readback must carry it.
    pub compiler: vesuvite_shader::CompilerProvenance,
}

fn error(detail: impl std::fmt::Display) -> Failure {
    Failure {
        phase: FailurePhase::Report,
        target: None,
        case: None,
        detail: detail.to_string(),
        is_gpu_fault: false,
    }
}

fn collect_dir_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), Failure> {
    for entry in fs::read_dir(dir).map_err(error)? {
        let entry = entry.map_err(error)?;
        let path = entry.path();
        let meta = fs::metadata(&path).map_err(error)?;
        if meta.is_file() {
            out.push(path);
        } else if meta.is_dir() {
            collect_dir_files(&path, out)?;
        }
    }
    Ok(())
}

fn compute_sources_blake3(tests_dir: &Path) -> Result<String, Failure> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(tests_dir).map_err(error)? {
        let entry = entry.map_err(error)?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with("gfx1036_isa_matrix") {
            continue;
        }
        let path = entry.path();
        let meta = fs::metadata(&path).map_err(error)?;
        if meta.is_file() {
            paths.push(path);
        } else if meta.is_dir() {
            collect_dir_files(&path, &mut paths)?;
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err(error(format!(
            "no gfx1036_isa_matrix* sources found in {}",
            tests_dir.display()
        )));
    }
    let mut hasher = blake3::Hasher::new();
    for path in paths {
        let rel = path.strip_prefix(tests_dir).map_err(error)?;
        let rel_str = rel.to_str().ok_or_else(|| error("non-UTF-8 source path"))?;
        let bytes = fs::read(&path).map_err(error)?;
        hasher.update(&(rel_str.len() as u64).to_le_bytes());
        hasher.update(rel_str.as_bytes());
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    Ok(hex(hasher.finalize().as_bytes()))
}

fn compute_executable_blake3() -> Result<String, Failure> {
    let file = fs::File::open("/proc/self/exe").map_err(error)?;
    let mut reader = io::BufReader::new(file);
    let mut hasher = blake3::Hasher::new();
    io::copy(&mut reader, &mut hasher).map_err(error)?;
    Ok(hex(hasher.finalize().as_bytes()))
}

fn git_is_dirty() -> Result<bool, Failure> {
    let output = Command::new("git")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["status", "--porcelain"])
        .output()
        .map_err(error)?;
    if !output.status.success() {
        return Err(error(String::from_utf8_lossy(&output.stderr)));
    }
    Ok(!output.stdout.is_empty())
}

impl ReportData {
    pub fn new(corpus: &Path) -> Result<Self, Failure> {
        fn digest(cmd: &mut Command) -> Result<String, Failure> {
            let output = cmd.output().map_err(error)?;
            if !output.status.success() {
                return Err(error(String::from_utf8_lossy(&output.stderr)));
            }
            let text = String::from_utf8(output.stdout).map_err(error)?;
            let word = text
                .split_whitespace()
                .next()
                .ok_or_else(|| error("missing digest"))?;
            if !matches!(word.len(), 40 | 64) || !word.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(error("invalid digest"));
            }
            Ok(word.to_owned())
        }
        let tests_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
        Ok(Self {
            corpus_sha256: digest(Command::new("sha256sum").arg("--").arg(corpus))?,
            executable_blake3: compute_executable_blake3()?,
            git_commit: digest(
                Command::new("git")
                    .current_dir(env!("CARGO_MANIFEST_DIR"))
                    .args(["rev-parse", "HEAD"]),
            )?,
            git_dirty: git_is_dirty()?,
            sources_blake3: compute_sources_blake3(&tests_dir)?,
            compiler: selector::selected_compiler(),
            ..Default::default()
        })
    }

    pub fn record_devices(&mut self, raw: &DeviceIdentity, vk: &VkComputeSet) {
        self.raw_device = Some(raw.clone());
        self.devices = BTreeMap::from([
            (Target::Radv64, vk.radv64.meta.clone()),
            (Target::Radv32, vk.radv32.meta.clone()),
            (Target::Rtx4090_32, vk.rtx4090_32.meta.clone()),
        ]);
    }

    pub fn record_pins(&mut self, target: Target, data: &Readback) -> Result<(), Failure> {
        if data.compiler != Some(self.compiler) {
            return Err(error(format!(
                "{target:?} readback compiler {:?}, requested {:?}",
                data.compiler, self.compiler
            )));
        }
        for (&stage, pin) in &data.stage_pins {
            if let Some(previous) = self.stage_pins.get(&(target, stage)) {
                if (previous.requested, previous.supported, previous.applied)
                    != (pin.requested, pin.supported, pin.applied)
                {
                    return Err(error(format!(
                        "inconsistent stage pin {target:?} {stage:?}: {previous:?} vs {pin:?}"
                    )));
                }
            } else {
                self.stage_pins.insert((target, stage), pin.clone());
            }
        }
        Ok(())
    }
}

fn tsv(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\r', "\\r")
        .replace('\n', "\\n")
}
fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(2 * bytes.len());
    for b in bytes {
        write!(&mut out, "{b:02x}").unwrap();
    }
    out
}

fn cell_prefix(e: &ManifestEntry) -> String {
    let mods = if e.key.modifiers.is_empty() {
        "-".into()
    } else {
        e.key.modifiers.join(",")
    };
    format!(
        "{}\t{}\t{}\t{}",
        e.id.0,
        e.key.encoding.as_str(),
        tsv(&e.key.name),
        tsv(&mods)
    )
}

fn outcome(row: &Outcome) -> (&str, &str) {
    match row {
        Outcome::Pending => ("Pending", "mandatory execution missing"),
        Outcome::PinnedExcluded(_) => ("PinnedExcluded", "unexpected exclusion"),
        Outcome::RawIsaUnsupported(s) => ("RawIsaUnsupported", s),
        Outcome::Executed => ("Executed", "missing comparison"),
        Outcome::Compared => ("Compared", ""),
        Outcome::DispatchedReadbackFailed(s) => ("DispatchedReadbackFailed", s),
        Outcome::Mismatch(s) => ("Mismatch", s),
        Outcome::TranslationRefused(s) => ("TranslationRefused", s),
        Outcome::GpuFault(s) => ("GpuFault", s),
        Outcome::FpEnvironmentMismatch(s) => ("FpEnvironmentMismatch", s),
        Outcome::Unhandled(s) => ("Unhandled", s),
        Outcome::UnexpectedSkip(s) => ("UnexpectedSkip", s),
    }
}

fn mismatch_tsv(ledger: &Ledger, data: &ReportData, generation_id: &str) -> (String, usize) {
    let mut text = format!("# generation_id={generation_id}\n{MISMATCH_HEADER}");
    let mut count = 0;
    for (&key, row) in ledger.rows() {
        if passed(key, row) {
            continue;
        }
        let e = manifest().by_id(key.cell).unwrap();
        let prefix = cell_prefix(e);
        let (status, detail) = outcome(row);
        let witness = data.cases.get(&key.case_id()).map_or_else(
            || "\t\t".into(),
            |(_, r)| {
                format!(
                    "{:016x}\t{:#x}\t{}",
                    r.witness_hash,
                    r.witness_pc,
                    hex(&r.generated_words_digest)
                )
            },
        );
        let start = format!(
            "{prefix}\t{}\t{:?}\t{:?}",
            key.guest.lanes(),
            key.variant,
            key.target
        );
        let mut records: Vec<_> = ledger.mismatches(key).iter().collect();
        records.sort_by(|a, b| {
            (&a.field, a.lane, a.component, a.ref_bits, a.actual_bits).cmp(&(
                &b.field,
                b.lane,
                b.component,
                b.ref_bits,
                b.actual_bits,
            ))
        });
        if records.is_empty() {
            writeln!(
                text,
                "{start}\t\t\t\t\t\t\t{status}\t{witness}\t{}",
                tsv(detail)
            )
            .unwrap();
            count += 1;
        }
        for r in records {
            let bits = |x: Option<u64>| x.map_or_else(String::new, |b| format!("0x{b:016x}"));
            let delta = r.ulp_delta.map(|v| v.to_string()).unwrap_or_default();
            writeln!(
                text,
                "{start}\t{}\t{}\t{}\t{}\t{}\t{delta}\t{status}\t{witness}\t{:?} {}",
                tsv(&r.field),
                r.lane,
                r.component,
                bits(r.ref_bits),
                bits(r.actual_bits),
                r.rule,
                tsv(&r.reason)
            )
            .unwrap();
            count += 1;
        }
    }
    (text, count)
}

fn coverage_tsv(ledger: &Ledger, data: &ReportData, generation_id: &str) -> String {
    let mut text = format!("# generation_id={generation_id}\n{COVERAGE_HEADER}");
    let mut statuses = BTreeMap::<(CellId, Target), BTreeSet<&str>>::new();
    for (&key, row) in ledger.rows() {
        let label = match row {
            Outcome::RawIsaUnsupported(_) => "RawIsaUnsupported",
            Outcome::FpEnvironmentMismatch(_) => "FP_DIAGNOSTIC",
            _ if passed(key, row) => "PASS",
            _ => outcome(row).0,
        };
        statuses
            .entry((key.cell, key.target))
            .or_default()
            .insert(label);
    }
    let cells = ledger.cell_passes();
    for e in manifest().entries() {
        let (route, reason) = match e.route {
            Route::Compute => ("compute", "CS"),
            Route::Graphics(stage) => (
                "graphics",
                match stage {
                    HwStage::Vs => "VS",
                    HwStage::Ps => "PS",
                    HwStage::Ms => "MS",
                    HwStage::Cs => "CS",
                },
            ),
            Route::Excluded(Exclusion::HeaderVnop) => ("excluded", "header_vnop"),
            Route::Excluded(Exclusion::Bvh) => ("excluded", "bvh"),
        };
        let status = if ledger.exclusions().contains_key(&e.id) {
            "PinnedExcluded"
        } else if cells.get(&e.id) == Some(&true) {
            "PASS"
        } else {
            "FAIL"
        };
        let mut kinds = BTreeSet::new();
        let mut reps = Vec::new();
        let start = CaseId {
            cell: e.id,
            guest: Wave::W32,
            variant: VariantId::Baseline,
        };
        for (id, (kind, r)) in data
            .cases
            .range(start..)
            .take_while(|(id, _)| id.cell == e.id)
        {
            kinds.insert(tsv(kind));
            reps.push(format!("{}-{:?} hash={:016x} pc={:#x} opcode={:#x} src={:?} dst={:?} modifiers={:?} digest={}",
                id.guest.lanes(),id.variant,r.witness_hash,r.witness_pc,r.opcode,r.sources,r.destinations,r.modifier_values,hex(&r.generated_words_digest)));
        }
        write!(text, "{}\t{route}\t{reason}", cell_prefix(e)).unwrap();
        for target in TARGETS {
            let state = statuses.get(&(e.id, target)).map_or_else(
                || "-".into(),
                |s| s.iter().copied().collect::<Vec<_>>().join(","),
            );
            write!(text, "\t{state}").unwrap();
        }
        writeln!(
            text,
            "\t{status}\t{}\t{}",
            kinds.into_iter().collect::<Vec<_>>().join(","),
            tsv(&reps.join(" | "))
        )
        .unwrap();
    }
    text
}

fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

fn object(entries: impl IntoIterator<Item = (String, String)>) -> String {
    let members = entries
        .into_iter()
        .map(|(k, v)| format!("{}:{v}", quote(&k)))
        .collect::<Vec<_>>();
    format!("{{{}}}", members.join(","))
}

fn fp_json(fp: &FpEnvReport) -> String {
    let bits = object(fp.bits.iter().map(|(target, probes)| {
        let values = object(probes.iter().map(|(name, lanes)| {
            let values = lanes
                .iter()
                .map(|b| format!("\"0x{b:016x}\""))
                .collect::<Vec<_>>()
                .join(",");
            (name.clone(), format!("[{values}]"))
        }));
        (format!("{target:?}"), values)
    }));
    let controls = object(fp.spirv.iter().map(|(target, c)| {
        (
            format!("{target:?}"),
            format!(
                "{{\"execution_modes\":{:?},\"capabilities\":{:?},\"decorations\":{:?}}}",
                c.execution_modes, c.capabilities, c.decorations
            ),
        )
    }));
    let per_target = object(fp.per_target_status.iter().map(|(target, status)| {
        let value = match status {
            Ok(()) => "{\"ok\":true}".to_owned(),
            Err(reason) => format!("{{\"ok\":false,\"error\":{}}}", quote(reason)),
        };
        (format!("{target:?}"), value)
    }));
    format!(
        "{{\"passed\":{},\"float_mode\":{},\"ieee_mode\":{},\"dx10_clamp\":{},\"per_target_status\":{per_target},\"bits\":{bits},\"spirv\":{controls}}}",
        fp.passed, RAW_FLOAT_MODE, RAW_IEEE_MODE, RAW_DX10_CLAMP
    )
}

fn devices(data: &ReportData) -> String {
    let mut identities = Vec::new();
    if let Some(raw) = &data.raw_device {
        identities.push(("RawGfx1036".to_owned(),format!("{{\"render_node\":{},\"pci_bdf\":{},\"device_id\":{},\"driver_major\":{},\"driver_minor\":{},\"family\":{},\"external_rev\":{},\"ring\":{}}}",
            quote(&raw.render_node.to_string_lossy()),quote(&raw.pci_bdf),raw.device_id,raw.driver_major,raw.driver_minor,raw.family,raw.external_rev,raw.ring)));
    }
    for (target, m) in &data.devices {
        let bdf = m
            .pci_bdf
            .as_deref()
            .map_or_else(|| "null".to_owned(), quote);
        identities.push((format!("{target:?}"),format!("{{\"name\":{},\"uuid\":\"{}\",\"pci_bdf\":{bdf},\"vendor_id\":{},\"device_id\":{},\"driver_id\":{},\"driver_version\":{},\"requiredSubgroupSizeStages\":{},\"min_subgroup_size\":{},\"max_subgroup_size\":{}}}",
            quote(&m.name),hex(&m.uuid),m.vendor_id,m.device_id,quote(&format!("{:?}",m.driver_id)),m.driver_version,m.required_subgroup_size_stages.as_raw(),m.min_subgroup_size,m.max_subgroup_size)));
    }
    object(identities)
}

fn summary_json(
    ledger: &Ledger,
    data: &ReportData,
    mismatches: usize,
    generation_id: &str,
) -> String {
    let counts = object(ledger.target_counts().into_iter().map(|(target, c)| {
        (
            format!("{target:?}"),
            format!(
                "{{\"expected\":{},\"executed\":{},\"compared\":{},\"raw_unsupported\":{},\"skipped\":{},\"failed\":{},\"tolerated_nonzero_ulps\":{},\"max_tolerated_ulp\":{}}}",
                c.expected,
                c.executed,
                c.compared,
                c.raw_unsupported,
                c.skipped,
                c.failed,
                c.tolerated_nonzero_ulps,
                c.max_tolerated_ulp
            ),
        )
    }));
    let opt = |n: Option<u32>| n.map_or_else(|| "null".to_owned(), |n| n.to_string());
    let pins = object(data.stage_pins.iter().map(|((target, stage), p)| {
        (
            format!("{target:?}.{stage:?}"),
            format!(
                "{{\"requested\":{},\"supported\":{},\"applied\":{},\"note\":{}}}",
                opt(p.requested),
                p.supported,
                opt(p.applied),
                quote(&p.note)
            ),
        )
    }));
    let faults = object(
        TARGETS
            .into_iter()
            .filter_map(|t| ledger.target_fault(t).map(|s| (format!("{t:?}"), quote(s)))),
    );
    let entries = manifest().entries();
    let compute = entries.iter().filter(|e| e.route == Route::Compute).count();
    let graphics: Vec<_> = entries
        .iter()
        .filter(|e| matches!(e.route, Route::Graphics(_)))
        .collect();
    let names: BTreeSet<_> = graphics.iter().map(|e| e.key.name.as_str()).collect();
    let status = if ledger.finish().is_ok() && data.failure.is_none() && data.fp_env_report.passed {
        "PASS"
    } else {
        "FAIL"
    };
    let failure = data
        .failure
        .as_ref()
        .map_or_else(|| "null".to_owned(), |e| quote(&e.to_string()));
    let summary = object([
        ("generation_id".into(), quote(generation_id)),
        ("status".into(), quote(status)),
        (
            "compiler".into(),
            quote(selector::compiler_name(data.compiler)),
        ),
        ("manifest_sha256".into(), quote(MANIFEST_SHA256)),
        ("corpus_sha256".into(), quote(&data.corpus_sha256)),
        ("executable_blake3".into(), quote(&data.executable_blake3)),
        ("git_commit".into(), quote(&data.git_commit)),
        ("git_dirty".into(), data.git_dirty.to_string()),
        ("sources_blake3".into(), quote(&data.sources_blake3)),
        ("device_identities".into(), devices(data)),
        ("stage_pins".into(), pins),
        ("fp_env_report".into(), fp_json(&data.fp_env_report)),
        ("counts_per_target".into(), counts),
        ("compute_cells".into(), compute.to_string()),
        ("graphics_cells".into(), graphics.len().to_string()),
        ("graphics_names".into(), names.len().to_string()),
        (
            "pinned_exclusions".into(),
            ledger.exclusions().len().to_string(),
        ),
        ("total_executions".into(), ledger.rows().len().to_string()),
        ("mismatches_count".into(), mismatches.to_string()),
        ("target_faults".into(), faults),
        ("failure".into(), failure),
    ]);
    format!("{summary}\n")
}

struct PublishLock(fs::File);

impl PublishLock {
    fn acquire(dir: &Path) -> io::Result<Self> {
        let file = fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(dir.join(".publish.lock"))?;
        loop {
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
            if rc == 0 {
                return Ok(Self(file));
            }
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::Interrupted {
                return Err(err);
            }
        }
    }
}

impl Drop for PublishLock {
    fn drop(&mut self) {
        unsafe {
            libc::flock(self.0.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

struct StagingDir {
    path: PathBuf,
    active: bool,
}

impl StagingDir {
    fn create(dir: &Path) -> io::Result<(String, Self)> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let pid = std::process::id();
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let generation_id = format!("gen-{pid}-{nanos}-{seq}");
        let path = dir.join(format!(".staging-{pid}-{seq}"));
        fs::create_dir(&path)?;
        Ok((generation_id, Self { path, active: true }))
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn finish(mut self) -> io::Result<()> {
        fs::remove_dir(&self.path)?;
        self.active = false;
        Ok(())
    }
}

impl Drop for StagingDir {
    fn drop(&mut self) {
        if self.active {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn stage_file(staging: &Path, name: &str, text: &str) -> io::Result<()> {
    let mut file = fs::File::create_new(staging.join(name))?;
    file.write_all(text.as_bytes())?;
    file.sync_all()
}

fn sync_dir(path: &Path) -> io::Result<()> {
    fs::File::open(path)?.sync_all()
}

fn write_to(dir: &Path, ledger: &Ledger, data: &ReportData) -> Result<(), Failure> {
    fs::create_dir_all(dir).map_err(error)?;
    let _lock = PublishLock::acquire(dir).map_err(error)?;
    let (generation_id, staging) = StagingDir::create(dir).map_err(error)?;
    let (rows, n) = mismatch_tsv(ledger, data, &generation_id);
    let coverage = coverage_tsv(ledger, data, &generation_id);
    let summary = summary_json(ledger, data, n, &generation_id);
    stage_file(staging.path(), "mismatches.tsv", &rows).map_err(error)?;
    stage_file(staging.path(), "coverage.tsv", &coverage).map_err(error)?;
    stage_file(staging.path(), "summary.json", &summary).map_err(error)?;
    sync_dir(staging.path()).map_err(error)?;
    // Drop any previous summary.json before moving TSVs so a stale PASS cannot survive a partial write.
    match fs::remove_file(dir.join("summary.json")) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(error(e)),
    }
    for name in ["mismatches.tsv", "coverage.tsv", "summary.json"] {
        fs::rename(staging.path().join(name), dir.join(name)).map_err(error)?;
    }
    staging.finish().map_err(error)?;
    sync_dir(dir).map_err(error)?;
    Ok(())
}

pub fn write_reports(ledger: &Ledger, data: &ReportData) -> Result<(), Failure> {
    let dir = std::env::var_os("VSV_ISA_MATRIX_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(OUT));
    write_to(&dir, ledger, data)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::compare::{CompareResult, MismatchRecord};
    use std::os::unix::fs::MetadataExt;

    #[test]
    fn reports_are_atomic_sorted_complete_and_escaped() {
        let dir = std::env::temp_dir().join(format!(
            "gfx1036-report-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut ledger = Ledger::new(manifest());
        let keys: Vec<_> = ledger.rows().keys().copied().collect();
        let key = keys[1];
        for &k in keys.iter().rev() {
            if k != key {
                ledger.record_outcome(k, Outcome::Compared).unwrap();
            }
        }
        let mismatch = |lane| MismatchRecord {
            field: "result\tline".into(),
            lane,
            component: 0,
            ref_bits: Some(1),
            actual_bits: Some(3),
            ulp_delta: None,
            rule: PrecisionRule::ExactBits,
            reason: "bad\nvalue".into(),
        };
        ledger
            .record_comparison(
                key,
                &CompareResult {
                    mismatches: vec![mismatch(4), mismatch(2)],
                    ..Default::default()
                },
            )
            .unwrap();
        let mut data = ReportData {
            git_dirty: true,
            sources_blake3: "a".repeat(64),
            failure: Some(error("a\"b\\c\n\t\u{0001}Ω")),
            compiler: vesuvite_shader::CompilerProvenance::V2,
            ..Default::default()
        };
        data.cases
            .insert(key.case_id(), ("exact".into(), Representative::default()));
        data.fp_env_report.bits.insert(
            Target::RawGfx1036,
            [("signed_zero".into(), vec![0x8000_0000])].into(),
        );
        data.fp_env_report
            .per_target_status
            .insert(Target::RawGfx1036, Ok(()));
        write_to(&dir, &ledger, &data).unwrap();
        let path = dir.join("summary.json");
        let original = fs::File::open(&path).unwrap();
        let first = fs::read_to_string(&path).unwrap();
        let first_mismatches = fs::read_to_string(dir.join("mismatches.tsv")).unwrap();
        let first_gen = first_mismatches
            .lines()
            .next()
            .unwrap()
            .strip_prefix("# generation_id=")
            .unwrap()
            .to_owned();
        assert!(first.contains(&format!("\"generation_id\":\"{first_gen}\"")));
        write_to(&dir, &ledger, &data).unwrap();
        assert_ne!(
            original.metadata().unwrap().ino(),
            fs::metadata(&path).unwrap().ino()
        );
        let second = fs::read_to_string(&path).unwrap();
        let rows = fs::read_to_string(dir.join("mismatches.tsv")).unwrap();
        let coverage = fs::read_to_string(dir.join("coverage.tsv")).unwrap();
        let second_gen = rows
            .lines()
            .next()
            .unwrap()
            .strip_prefix("# generation_id=")
            .unwrap()
            .to_owned();
        assert_ne!(first_gen, second_gen);
        assert!(second.contains(&format!("\"generation_id\":\"{second_gen}\"")));
        assert_eq!(
            coverage.lines().next().unwrap(),
            format!("# generation_id={second_gen}")
        );
        assert!(
            second.contains("\"status\":\"FAIL\"") && second.contains("\"mismatches_count\":2")
        );
        assert!(second.contains("\"compiler\":\"v2\""));
        assert!(
            second.contains("\"git_dirty\":true")
                && second.contains(&format!("\"sources_blake3\":\"{}\"", "a".repeat(64)))
        );
        assert!(second.contains("a\\\"b\\\\c\\n\\t\\u0001Ω"));
        assert!(
            second.contains("\"graphics_names\":20")
                && second.contains("\"total_executions\":17762")
        );
        assert!(
            Command::new("python3")
                .args(["-m", "json.tool"])
                .arg(&path)
                .stdout(std::process::Stdio::null())
                .status()
                .unwrap()
                .success()
        );
        assert_eq!(rows.lines().count(), 4);
        assert!(
            rows.lines()
                .skip(1)
                .all(|line| line.split('\t').count() == 18)
        );
        assert!(rows.lines().nth(2).unwrap().contains("result\\tline\t2\t0"));
        assert_eq!(coverage.lines().count(), 1273);
        assert_eq!(coverage.matches("\tPinnedExcluded\t").count(), 10);
        assert!(
            coverage
                .lines()
                .skip(2)
                .enumerate()
                .all(|(id, row)| row.starts_with(&format!("{id}\t"))
                    && row.split('\t').count() == 13)
        );
        let entries: BTreeSet<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            entries,
            BTreeSet::from([
                ".publish.lock".into(),
                "coverage.tsv".into(),
                "mismatches.tsv".into(),
                "summary.json".into(),
            ])
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn recorded_readbacks_must_carry_the_requested_compiler() {
        use vesuvite_shader::CompilerProvenance::V2;
        let pins = |compiler| Readback {
            compiler,
            stage_pins: BTreeMap::from([(
                HwStage::Cs,
                StagePinStatus {
                    requested: Some(32),
                    supported: true,
                    applied: Some(32),
                    note: String::new(),
                },
            )]),
            ..Default::default()
        };
        let mut data = ReportData {
            compiler: V2,
            ..Default::default()
        };
        for wrong in [None] {
            let err = data.record_pins(Target::Radv32, &pins(wrong)).unwrap_err();
            assert!(err.detail.contains("requested V2"), "{err}");
        }
        assert!(data.stage_pins.is_empty());
        data.record_pins(Target::Radv32, &pins(Some(V2))).unwrap();
        assert_eq!(data.stage_pins.len(), 1);
    }

    #[test]
    fn pending_rows_are_explicit_in_failure_reports() {
        let ledger = Ledger::new(manifest());
        let data = ReportData::default();
        let (rows, count) = mismatch_tsv(&ledger, &data, "gen-test");
        assert_eq!(count, 17762);
        assert_eq!(rows.lines().next().unwrap(), "# generation_id=gen-test");
        assert!(
            rows.lines()
                .skip(2)
                .all(|line| line.split('\t').count() == 18 && line.contains("\tPending\t"))
        );
        assert!(summary_json(&ledger, &data, count, "gen-test").contains("\"status\":\"FAIL\""));
    }

    #[test]
    fn fp_diagnostic_raw_unsupported_and_sources_blake3_render_cleanly() {
        let m = manifest();
        let mut ledger = Ledger::new(m);
        let removed_entry = m
            .entries()
            .iter()
            .find(|e| raw_isa_unsupported_on_gfx1036(&e.key).is_some())
            .unwrap();
        let raw_key = ExecutionKey {
            cell: removed_entry.id,
            guest: Wave::W64,
            variant: VariantId::Baseline,
            target: Target::RawGfx1036,
        };
        let fp_key = ExecutionKey {
            cell: removed_entry.id,
            guest: Wave::W64,
            variant: VariantId::Baseline,
            target: Target::Rtx4090_32,
        };
        ledger
            .record_outcome(raw_key, Outcome::RawIsaUnsupported("removed".into()))
            .unwrap();
        ledger
            .record_fp_diagnostic_comparison(
                fp_key,
                "f32 subnormal diff",
                &CompareResult::default(),
            )
            .unwrap();
        let mut data = ReportData::default();
        let exe_digest = compute_executable_blake3().unwrap();
        assert_eq!(exe_digest.len(), 64);
        assert_eq!(exe_digest, compute_executable_blake3().unwrap());
        data.executable_blake3 = exe_digest.clone();
        let cov = coverage_tsv(&ledger, &data, "gen-fp");
        let row = cov
            .lines()
            .skip(2)
            .nth(usize::from(removed_entry.id.0))
            .unwrap();
        let cols: Vec<_> = row.split('\t').collect();
        assert!(cols[6].contains("RawIsaUnsupported"));
        assert!(cols[9].contains("FP_DIAGNOSTIC"));
        assert!(!cols[9].contains("PASS"));
        let summary = summary_json(&ledger, &data, 0, "gen-fp");
        assert!(summary.contains("\"raw_unsupported\":1"));
        assert!(summary.contains(&format!("\"executable_blake3\":\"{exe_digest}\"")));

        let tests_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
        let digest1 = compute_sources_blake3(&tests_dir).unwrap();
        let digest2 = compute_sources_blake3(&tests_dir).unwrap();
        assert_eq!(digest1.len(), 64);
        assert_eq!(digest1, digest2);
    }
}
